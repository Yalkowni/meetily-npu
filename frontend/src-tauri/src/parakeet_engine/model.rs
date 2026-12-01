use ndarray::{Array, Array1, Array2, Array3, ArrayD, ArrayViewD, IxDyn};
use once_cell::sync::Lazy;
use ort::execution_providers::CPUExecutionProvider;
use ort::inputs;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use regex::Regex;
use serde::{Deserialize, Serialize};

use std::fs;
use std::path::Path;

#[cfg(parakeet_accel)]
use super::accel::{self, AccelDevice};
#[cfg(parakeet_accel)]
use std::path::PathBuf;

pub type DecoderState = (Array3<f32>, Array3<f32>);

const SUBSAMPLING_FACTOR: usize = 8;
const WINDOW_SIZE: f32 = 0.01;
const MAX_TOKENS_PER_STEP: usize = 3;
const TDT_DURATIONS: [usize; 5] = [0, 1, 2, 3, 4];

static DECODE_SPACE_RE: Lazy<Result<Regex, regex::Error>> =
    Lazy::new(|| Regex::new(r"\A\s|\s\B|(\s)\b"));

/// Where the user wants the Parakeet encoder to run. `Auto` and `Npu` both try the NPU,
/// then the integrated GPU, then CPU; `Auto` stays quiet when the loaded model has no
/// encoder the accelerators can use.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DevicePreference {
    #[default]
    Auto,
    Npu,
    Cpu,
}

/// Where the encoder is actually running.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EncoderDevice {
    Cpu,
    Npu,
    Gpu,
}

#[cfg(parakeet_accel)]
impl From<AccelDevice> for EncoderDevice {
    fn from(device: AccelDevice) -> Self {
        match device {
            AccelDevice::Npu => EncoderDevice::Npu,
            AccelDevice::Gpu => EncoderDevice::Gpu,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TimestampedResult {
    pub text: String,
    pub timestamps: Vec<f32>,
    pub tokens: Vec<String>,
}

#[derive(thiserror::Error, Debug)]
pub enum ParakeetError {
    #[error("ORT error: {0}")]
    Ort(#[from] ort::Error),
    #[error("I/O error")]
    Io(#[from] std::io::Error),
    #[error("ndarray shape error")]
    Shape(#[from] ndarray::ShapeError),
    #[error("Model input not found: {0}")]
    InputNotFound(String),
    #[error("Model output not found: {0}")]
    OutputNotFound(String),
    #[error("Failed to get tensor shape for input: {0}")]
    TensorShape(String),
    #[error("ONNX Runtime unavailable: {0}")]
    RuntimeUnavailable(String),
    /// The accelerator is not ready yet (e.g. a one-time background compile); the message is
    /// shown to the user as the reason the CPU is used.
    #[cfg_attr(not(parakeet_openvino), allow(dead_code))]
    #[error("{0}")]
    AcceleratorNotReady(String),
}

pub struct ParakeetModel {
    encoder: Session,
    encoder_device: EncoderDevice,
    /// CPU encoder for segments longer than the accelerator's static window; created on
    /// first use when `encoder` runs on an accelerator.
    #[cfg(parakeet_accel)]
    long_input_encoder: Option<Session>,
    /// Why the encoder is on CPU although an accelerator was requested.
    fallback_reason: Option<String>,
    #[cfg(parakeet_accel)]
    model_dir: PathBuf,
    #[cfg(parakeet_accel)]
    quantized: bool,
    decoder_joint: Session,
    preprocessor: Session,
    vocab: Vec<String>,
    blank_idx: i32,
    vocab_size: usize,
}

impl Drop for ParakeetModel {
    fn drop(&mut self) {
        log::debug!("Dropping ParakeetModel with {} vocab tokens", self.vocab.len());
    }
}

impl ParakeetModel {
    pub fn new<P: AsRef<Path>>(
        model_dir: P,
        quantized: bool,
        preference: DevicePreference,
    ) -> Result<Self, ParakeetError> {
        let (encoder, encoder_device, fallback_reason) =
            Self::init_encoder(model_dir.as_ref(), quantized, preference)?;
        // The decoder and preprocessor always stay on CPU: the decoder runs one small call
        // per encoder frame, where accelerator dispatch overhead would dominate.
        // The decoder's int8 file is used whenever present, even for FP16/FP32 encoders.
        // With the encoder offloaded, they become the only CPU work, so they get sessions
        // tuned for small sequential calls instead of spinning thread pools.
        let light = encoder_device != EncoderDevice::Cpu;
        let decoder_joint = Self::init_session(&model_dir, "decoder_joint-model", None, true, light)?;
        let preprocessor = Self::init_session(&model_dir, "nemo128", None, false, light)?;

        let (vocab, blank_idx) = Self::load_vocab(&model_dir)?;
        let vocab_size = vocab.len();

        log::info!(
            "Loaded Parakeet vocabulary with {} tokens, blank_idx={}",
            vocab_size,
            blank_idx
        );

        Ok(Self {
            encoder,
            encoder_device,
            #[cfg(parakeet_accel)]
            long_input_encoder: None,
            fallback_reason,
            #[cfg(parakeet_accel)]
            model_dir: model_dir.as_ref().to_path_buf(),
            #[cfg(parakeet_accel)]
            quantized,
            decoder_joint,
            preprocessor,
            vocab,
            blank_idx,
            vocab_size,
        })
    }

    pub fn encoder_device(&self) -> EncoderDevice {
        self.encoder_device
    }

    pub fn fallback_reason(&self) -> Option<&str> {
        self.fallback_reason.as_deref()
    }

    /// Pick the encoder device: the backend's accelerators in order (Intel: NPU, then GPU;
    /// Snapdragon: NPU), then CPU. Never fails because of an accelerator; only a CPU
    /// session failure is an error.
    #[cfg_attr(not(parakeet_accel), allow(unused_variables))]
    fn init_encoder(
        model_dir: &Path,
        quantized: bool,
        preference: DevicePreference,
    ) -> Result<(Session, EncoderDevice, Option<String>), ParakeetError> {
        #[cfg(parakeet_accel)]
        if preference != DevicePreference::Cpu {
            crate::ensure_onnx_runtime_available()
                .map_err(|error| ParakeetError::RuntimeUnavailable(error.to_string()))?;
            let hardware = accel::hardware_check();
            match accel::find_encoder(model_dir) {
                None if preference == DevicePreference::Auto => {}
                None => {
                    #[cfg(parakeet_openvino)]
                    let reason = "this model has no FP16/FP32 encoder for the NPU; \
                                  download the Intel NPU model";
                    #[cfg(parakeet_qnn)]
                    let reason = "this model has no FP16/FP32 encoder for the NPU; \
                                  download the NPU model";
                    // On a chip that must not try the NPU, say so rather than blame the model.
                    let reason = hardware.err().unwrap_or_else(|| reason.to_string());
                    log::warn!("Parakeet encoder falling back to CPU: {}", reason);
                    let session = Self::init_cpu_encoder(model_dir, quantized)?;
                    return Ok((session, EncoderDevice::Cpu, Some(reason)));
                }
                Some(_) if hardware.is_err() => {
                    let reason = hardware.err().unwrap_or_default();
                    log::warn!("Parakeet encoder falling back to CPU: {}", reason);
                    let session = Self::init_cpu_encoder(model_dir, quantized)?;
                    return Ok((session, EncoderDevice::Cpu, Some(reason)));
                }
                Some(encoder_path) => {
                    let cache_dir = accel::cache_dir(model_dir);
                    let mut failures = Vec::new();
                    for &device in accel::devices() {
                        match accel::create_encoder_session(device, &encoder_path, &cache_dir) {
                            Ok(session) => {
                                log::info!("Parakeet encoder running on {:?}", device);
                                return Ok((session, device.into(), None));
                            }
                            Err(error) => {
                                log::warn!("Parakeet encoder unavailable on {:?}: {}", device, error);
                                failures.push(format!("{:?}: {}", device, error));
                            }
                        }
                    }
                    let reason = failures.join("; ");
                    log::warn!("Parakeet encoder falling back to CPU after: {}", reason);
                    let session = Self::init_cpu_encoder(model_dir, quantized)?;
                    return Ok((session, EncoderDevice::Cpu, Some(reason)));
                }
            }
        }

        let session = Self::init_cpu_encoder(model_dir, quantized)?;
        log::info!("Parakeet encoder running on CPU");
        Ok((session, EncoderDevice::Cpu, None))
    }

    /// CPU encoder: int8 when requested and present, else FP32, else the FP16 file an
    /// NPU-only model ships with.
    fn init_cpu_encoder(model_dir: &Path, quantized: bool) -> Result<Session, ParakeetError> {
        let has_fp32 = model_dir.join("encoder-model.onnx").exists();
        let has_int8 = model_dir.join("encoder-model.int8.onnx").exists();
        if !has_fp32 && !(quantized && has_int8) && model_dir.join("encoder-model.fp16.onnx").exists() {
            return Self::init_session(model_dir, "encoder-model.fp16", None, false, false);
        }
        Self::init_session(model_dir, "encoder-model", None, quantized, false)
    }

    /// Switch the encoder to CPU after the accelerator failed at run time.
    #[cfg(parakeet_accel)]
    fn fall_back_to_cpu(&mut self, reason: String) -> Result<(), ParakeetError> {
        log::error!(
            "Parakeet encoder on {:?} failed, switching to CPU: {}",
            self.encoder_device,
            reason
        );
        self.encoder = match self.long_input_encoder.take() {
            Some(session) => session,
            None => Self::init_cpu_encoder(&self.model_dir, self.quantized)?,
        };
        self.encoder_device = EncoderDevice::Cpu;
        self.fallback_reason = Some(reason);
        Ok(())
    }

    /// `light`: tune for many tiny sequential calls (one thread, sequential executor, no
    /// spin-waiting), where thread-pool coordination costs more than the work itself.
    fn init_session<P: AsRef<Path>>(
        model_dir: P,
        model_name: &str,
        intra_threads: Option<usize>,
        try_quantized: bool,
        light: bool,
    ) -> Result<Session, ParakeetError> {
        crate::ensure_onnx_runtime_available()
            .map_err(|error| ParakeetError::RuntimeUnavailable(error.to_string()))?;

        let providers = vec![CPUExecutionProvider::default().build()];

        // Try quantized version first if requested, fallback to regular version
        let model_filename = if try_quantized {
            let quantized_name = format!("{}.int8.onnx", model_name);
            let quantized_path = model_dir.as_ref().join(&quantized_name);
            if quantized_path.exists() {
                log::info!("Loading quantized Parakeet model from {}...", quantized_name);
                quantized_name
            } else {
                let regular_name = format!("{}.onnx", model_name);
                log::info!(
                    "Quantized model not found, loading regular Parakeet model from {}...",
                    regular_name
                );
                regular_name
            }
        } else {
            let regular_name = format!("{}.onnx", model_name);
            log::info!("Loading Parakeet model from {}...", regular_name);
            regular_name
        };

        let mut builder = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_execution_providers(providers)?
            .with_parallel_execution(!light)?;

        if light {
            builder = builder
                .with_intra_threads(1)?
                .with_inter_threads(1)?
                .with_config_entry("session.intra_op.allow_spinning", "0")?
                .with_config_entry("session.inter_op.allow_spinning", "0")?;
        } else if let Some(threads) = intra_threads {
            builder = builder
                .with_intra_threads(threads)?
                .with_inter_threads(threads)?;
        }

        let session = builder.commit_from_file(model_dir.as_ref().join(&model_filename))?;

        for input in &session.inputs {
            log::info!(
                "Parakeet Model '{}' input: name={}, type={:?}",
                model_filename,
                input.name,
                input.input_type
            );
        }

        Ok(session)
    }

    fn load_vocab<P: AsRef<Path>>(model_dir: P) -> Result<(Vec<String>, i32), ParakeetError> {
        let vocab_path = model_dir.as_ref().join("vocab.txt");
        let content = fs::read_to_string(vocab_path)?;

        let mut max_id = 0;
        let mut tokens_with_ids: Vec<(String, usize)> = Vec::new();
        let mut blank_idx: Option<usize> = None;

        for line in content.lines() {
            let parts: Vec<&str> = line.trim_end().split(' ').collect();
            if parts.len() >= 2 {
                let token = parts[0].to_string();
                if let Ok(id) = parts[1].parse::<usize>() {
                    if token == "<blk>" {
                        blank_idx = Some(id);
                    }
                    tokens_with_ids.push((token, id));
                    max_id = max_id.max(id);
                }
            }
        }

        // Create vocab vector with \u2581 replaced with space
        let mut vocab = vec![String::new(); max_id + 1];
        for (token, id) in tokens_with_ids {
            vocab[id] = token.replace('\u{2581}', " ");
        }

        let blank_idx = blank_idx.ok_or_else(|| {
            ParakeetError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Missing <blk> token in vocabulary",
            ))
        })? as i32;

        Ok((vocab, blank_idx))
    }

    pub fn preprocess(
        &mut self,
        waveforms: &ArrayViewD<f32>,
        waveforms_lens: &ArrayViewD<i64>,
    ) -> Result<(ArrayD<f32>, ArrayD<i64>), ParakeetError> {
        let inputs = inputs![
            "waveforms" => TensorRef::from_array_view(waveforms.view())?,
            "waveforms_lens" => TensorRef::from_array_view(waveforms_lens.view())?,
        ];
        let outputs = self.preprocessor.run(inputs)?;

        let features = outputs
            .get("features")
            .ok_or_else(|| ParakeetError::OutputNotFound("features".to_string()))?
            .try_extract_array()?;
        let features_lens = outputs
            .get("features_lens")
            .ok_or_else(|| ParakeetError::OutputNotFound("features_lens".to_string()))?
            .try_extract_array()?;

        Ok((features.to_owned(), features_lens.to_owned()))
    }

    pub fn encode(
        &mut self,
        audio_signal: &ArrayViewD<f32>,
        length: &ArrayViewD<i64>,
    ) -> Result<(ArrayD<f32>, ArrayD<i64>), ParakeetError> {
        #[cfg(parakeet_accel)]
        if self.encoder_device != EncoderDevice::Cpu {
            if audio_signal.shape().get(2).copied().unwrap_or(0) <= accel::WINDOW_FRAMES {
                match self.encode_padded(audio_signal, length) {
                    Ok(result) => return Ok(result),
                    Err(error) => self.fall_back_to_cpu(error.to_string())?,
                }
            } else {
                log::debug!(
                    "Parakeet segment of {} frames exceeds the {} window; encoding on CPU",
                    audio_signal.shape()[2],
                    accel::WINDOW_FRAMES
                );
            }
        }

        let inputs = inputs![
            "audio_signal" => TensorRef::from_array_view(audio_signal.view())?,
            "length" => TensorRef::from_array_view(length.view())?,
        ];
        #[cfg(parakeet_accel)]
        let encoder = if self.encoder_device == EncoderDevice::Cpu {
            &mut self.encoder
        } else {
            if self.long_input_encoder.is_none() {
                self.long_input_encoder = Some(Self::init_cpu_encoder(&self.model_dir, self.quantized)?);
            }
            self.long_input_encoder.as_mut().expect("CPU encoder was just created")
        };
        #[cfg(not(parakeet_accel))]
        let encoder = &mut self.encoder;
        let outputs = encoder.run(inputs)?;

        let encoder_output = outputs
            .get("outputs")
            .ok_or_else(|| ParakeetError::OutputNotFound("outputs".to_string()))?
            .try_extract_array()?;
        let encoded_lengths = outputs
            .get("encoded_lengths")
            .ok_or_else(|| ParakeetError::OutputNotFound("encoded_lengths".to_string()))?
            .try_extract_array()?;

        let encoder_output = encoder_output.permuted_axes(IxDyn(&[0, 2, 1]));

        Ok((encoder_output.to_owned(), encoded_lengths.to_owned()))
    }

    /// Run the static-shape accelerator encoder on one window: the features are zero-padded
    /// to `WINDOW_FRAMES` and the true `length` is passed so the encoder masks the padding.
    /// The output is cut back to the true encoded length, giving the CPU path's layout.
    #[cfg(parakeet_accel)]
    fn encode_padded(
        &mut self,
        audio_signal: &ArrayViewD<f32>,
        length: &ArrayViewD<i64>,
    ) -> Result<(ArrayD<f32>, ArrayD<i64>), ParakeetError> {
        let features = audio_signal.view().into_dimensionality::<ndarray::Ix3>()?;
        let frames = features.shape()[2];
        let mut window = Array3::<f32>::zeros((1, features.shape()[1], accel::WINDOW_FRAMES));
        window
            .slice_mut(ndarray::s![.., .., ..frames])
            .assign(&features);

        let outputs = self.encoder.run(inputs![
            "audio_signal" => TensorRef::from_array_view(window.view())?,
            "length" => TensorRef::from_array_view(length.view())?,
        ])?;
        let encoder_output = outputs
            .get("outputs")
            .ok_or_else(|| ParakeetError::OutputNotFound("outputs".to_string()))?
            .try_extract_array::<f32>()?;
        // Compute the valid length exactly instead of trusting the accelerator's
        // `encoded_lengths`: NPUs run the graph in FP16, and the Snapdragon HTP rounds 374 up to
        // 375 for a full window, which would decode one frame of padding.
        let input_frames = length.iter().next().copied().unwrap_or(frames as i64);
        let valid = subsampled_length(input_frames).clamp(0, encoder_output.shape()[2] as i64) as usize;
        let encoded_lengths = ndarray::arr1(&[valid as i64]).into_dyn();

        let encoder_output = encoder_output
            .slice(ndarray::s![.., .., ..valid])
            .into_dyn()
            .permuted_axes(IxDyn(&[0, 2, 1]))
            .to_owned();
        Ok((encoder_output, encoded_lengths))
    }

    pub fn create_decoder_state(&self) -> Result<DecoderState, ParakeetError> {
        // Get input shapes from decoder model
        let inputs = &self.decoder_joint.inputs;

        let state1_shape = inputs
            .iter()
            .find(|input| input.name == "input_states_1")
            .ok_or_else(|| ParakeetError::InputNotFound("input_states_1".to_string()))?
            .input_type
            .tensor_shape()
            .ok_or_else(|| ParakeetError::TensorShape("input_states_1".to_string()))?;

        let state2_shape = inputs
            .iter()
            .find(|input| input.name == "input_states_2")
            .ok_or_else(|| ParakeetError::InputNotFound("input_states_2".to_string()))?
            .input_type
            .tensor_shape()
            .ok_or_else(|| ParakeetError::TensorShape("input_states_2".to_string()))?;

        // Create zero states with batch_size=1
        // Shape is [2, -1, 640] so we use [2, 1, 640] for batch_size=1
        let state1 = Array::zeros((
            state1_shape[0] as usize,
            1, // batch_size = 1
            state1_shape[2] as usize,
        ));

        let state2 = Array::zeros((
            state2_shape[0] as usize,
            1, // batch_size = 1
            state2_shape[2] as usize,
        ));

        Ok((state1, state2))
    }

    pub fn decode_step(
        &mut self,
        prev_tokens: &[i32],
        prev_state: &DecoderState,
        encoder_out: &ArrayViewD<f32>, // [time_steps, 1024]
    ) -> Result<(ArrayD<f32>, DecoderState), ParakeetError> {

        // Get last token or blank_idx if empty
        let target_token = prev_tokens.last().copied().unwrap_or(self.blank_idx);

        // Prepare inputs matching Python: encoder_out[None, :, None] -> [1, time_steps, 1]
        let encoder_outputs = encoder_out
            .to_owned()
            .insert_axis(ndarray::Axis(0))
            .insert_axis(ndarray::Axis(2));
        let targets = Array2::from_shape_vec((1, 1), vec![target_token])?;
        let target_length = Array1::from_vec(vec![1]);

        let inputs = inputs![
            "encoder_outputs" => TensorRef::from_array_view(encoder_outputs.view())?,
            "targets" => TensorRef::from_array_view(targets.view())?,
            "target_length" => TensorRef::from_array_view(target_length.view())?,
            "input_states_1" => TensorRef::from_array_view(prev_state.0.view())?,
            "input_states_2" => TensorRef::from_array_view(prev_state.1.view())?,
        ];

        let outputs = self.decoder_joint.run(inputs)?;

        let logits = outputs
            .get("outputs")
            .ok_or_else(|| ParakeetError::OutputNotFound("outputs".to_string()))?
            .try_extract_array()?;
        let state1 = outputs
            .get("output_states_1")
            .ok_or_else(|| ParakeetError::OutputNotFound("output_states_1".to_string()))?
            .try_extract_array()?;
        let state2 = outputs
            .get("output_states_2")
            .ok_or_else(|| ParakeetError::OutputNotFound("output_states_2".to_string()))?
            .try_extract_array()?;

        // Squeeze outputs like Python (remove batch dimension)
        let logits = logits.remove_axis(ndarray::Axis(0));

        // Convert ArrayD back to Array3 to match expected return type
        let state1_3d = state1.to_owned().into_dimensionality::<ndarray::Ix3>()?;
        let state2_3d = state2.to_owned().into_dimensionality::<ndarray::Ix3>()?;

        Ok((logits.to_owned(), (state1_3d, state2_3d)))
    }

    pub fn recognize_batch(
        &mut self,
        waveforms: &ArrayViewD<f32>,
        waveforms_len: &ArrayViewD<i64>,
    ) -> Result<Vec<TimestampedResult>, ParakeetError> {
        // Preprocess and encode
        let (features, features_lens) = self.preprocess(waveforms, waveforms_len)?;
        let (encoder_out, encoder_out_lens) =
            self.encode(&features.view(), &features_lens.view())?;

        // Decode for each batch item
        let mut results = Vec::new();
        for (encodings, &encodings_len) in encoder_out.outer_iter().zip(encoder_out_lens.iter()) {
            let (tokens, timestamps) =
                self.decode_sequence(&encodings.view(), encodings_len as usize)?;
            let result = self.decode_tokens(tokens, timestamps);
            results.push(result);
        }

        Ok(results)
    }

    fn decode_sequence(
        &mut self,
        encodings: &ArrayViewD<f32>, // [time_steps, 1024]
        encodings_len: usize,
    ) -> Result<(Vec<i32>, Vec<usize>), ParakeetError> {
        let mut prev_state = self.create_decoder_state()?;
        let mut tokens = Vec::new();
        let mut timestamps = Vec::new();

        let mut t = 0;
        let mut emitted_tokens = 0;

        while t < encodings_len {
            let encoder_step = encodings.slice(ndarray::s![t, ..]);
            // Convert to dynamic dimension to match decode_step parameter type
            let encoder_step_dyn = encoder_step.to_owned().into_dyn();
            let (probs, new_state) =
                self.decode_step(&tokens, &prev_state, &encoder_step_dyn.view())?;

            // For TDT models, split output into vocab logits and duration logits
            // output[:vocab_size] = vocabulary logits
            // output[vocab_size:] = duration logits
            let vocab_logits_slice = probs.as_slice().ok_or_else(|| {
                ParakeetError::Shape(ndarray::ShapeError::from_kind(
                    ndarray::ErrorKind::IncompatibleShape,
                ))
            })?;

            let is_tdt = probs.len() > self.vocab_size;
            let (vocab_logits, duration_logits) = if is_tdt {
                let (v, d) = vocab_logits_slice.split_at(self.vocab_size);
                (v, Some(d))
            } else {
                (vocab_logits_slice, None)
            };

            // Get argmax token from vocabulary logits only
            let token = vocab_logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                .map(|(idx, _)| idx as i32)
                .unwrap_or(self.blank_idx);

            if token != self.blank_idx {
                prev_state = new_state;
                tokens.push(token);
                timestamps.push(t);
                emitted_tokens += 1;
            }

            if let Some(duration_logits) = duration_logits {
                // TDT: advance by the model's predicted duration (frames to skip).
                let dur_idx = duration_logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                let mut skip = TDT_DURATIONS.get(dur_idx).copied().unwrap_or(1);

                // Ensure forward progress on blank-with-zero-duration, and cap
                // same-frame emissions to avoid runaway repetition.
                if skip == 0 && (token == self.blank_idx || emitted_tokens >= MAX_TOKENS_PER_STEP) {
                    skip = 1;
                }
                if skip > 0 {
                    t += skip;
                    emitted_tokens = 0;
                }
            } else {
                // RNN-T greedy: advance one frame on blank or after emission cap.
                if token == self.blank_idx || emitted_tokens >= MAX_TOKENS_PER_STEP {
                    t += 1;
                    emitted_tokens = 0;
                }
            }
        }


        Ok((tokens, timestamps))
    }

    fn decode_tokens(&self, ids: Vec<i32>, timestamps: Vec<usize>) -> TimestampedResult {
        let tokens: Vec<String> = ids
            .iter()
            .filter_map(|&id| {
                let idx = id as usize;
                if idx < self.vocab.len() {
                    Some(self.vocab[idx].clone())
                } else {
                    None
                }
            })
            .collect();

        let text = match &*DECODE_SPACE_RE {
            Ok(regex) => regex
                .replace_all(&tokens.join(""), |caps: &regex::Captures| {
                    if caps.get(1).is_some() {
                        " "
                    } else {
                        ""
                    }
                })
                .to_string(),
            Err(_) => tokens.join(""), // Fallback if regex failed to compile
        };

        let float_timestamps: Vec<f32> = timestamps
            .iter()
            .map(|&t| WINDOW_SIZE * SUBSAMPLING_FACTOR as f32 * t as f32)
            .collect();

        TimestampedResult {
            text,
            timestamps: float_timestamps,
            tokens,
        }
    }

    pub fn transcribe_samples(
        &mut self,
        samples: Vec<f32>,
    ) -> Result<TimestampedResult, ParakeetError> {
        let batch_size = 1;
        let samples_len = samples.len();

        // Create waveforms array [batch_size, samples_len]
        let waveforms = Array2::from_shape_vec((batch_size, samples_len), samples)?.into_dyn();

        // Create waveforms_lens array [batch_size] with the actual length
        let waveforms_lens = Array1::from_vec(vec![samples_len as i64]).into_dyn();

        // Run recognition to get detailed results
        let results = self.recognize_batch(&waveforms.view(), &waveforms_lens.view())?;

        // Extract the first (and only) result
        let timestamped_result = results.into_iter().next().ok_or_else(|| {
            ParakeetError::Io(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "No transcription result returned",
            ))
        })?;

        Ok(timestamped_result)
    }
}

/// Manual NPU/CPU benchmark over the real model code (not run by default):
///
/// ```text
/// $env:PARAKEET_MODEL_DIR="...\parakeet-tdt-0.6b-v3-npu"; $env:PARAKEET_AUDIO="clip.wav"
/// $env:PARAKEET_DEVICE="npu"   # or "cpu" / "auto"
/// cargo test --release --features openvino parakeet_device_benchmark -- --ignored --nocapture
/// # Snapdragon (ARM64): --features qnn instead of --features openvino
/// ```
///
/// Audio is split with the import path's VAD settings, then each segment is transcribed
/// like the app does. `PARAKEET_ORT_DLL` overrides the runtime (e.g. a copy with the NPU
/// plugin removed, to exercise the fallback).
#[cfg(all(test, parakeet_accel))]
mod device_benchmark {
    use super::*;
    use std::time::{Duration, Instant};

    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(
            process: isize,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }

    fn process_cpu_time() -> Duration {
        let (mut c, mut e, mut k, mut u) = Default::default();
        unsafe { GetProcessTimes(GetCurrentProcess(), &mut c, &mut e, &mut k, &mut u) };
        let ticks = |t: &FileTime| ((t.high as u64) << 32) | t.low as u64;
        Duration::from_nanos((ticks(&k) + ticks(&u)) * 100)
    }

    #[test]
    #[ignore = "needs a downloaded model, an audio file and the staged ONNX Runtime"]
    fn parakeet_device_benchmark() {
        let model_dir = std::env::var("PARAKEET_MODEL_DIR").expect("set PARAKEET_MODEL_DIR");
        let audio = std::env::var("PARAKEET_AUDIO").expect("set PARAKEET_AUDIO");
        let preference = match std::env::var("PARAKEET_DEVICE").as_deref() {
            Ok("cpu") => DevicePreference::Cpu,
            Ok("npu") => DevicePreference::Npu,
            _ => DevicePreference::Auto,
        };
        let runtime = std::env::var("PARAKEET_ORT_DLL").unwrap_or_else(|_| {
            concat!(env!("CARGO_MANIFEST_DIR"), "\\binaries\\onnxruntime\\onnxruntime.dll").to_string()
        });
        #[cfg(parakeet_qnn)]
        if let Some(dir) = Path::new(&runtime).parent() {
            super::super::qnn::set_runtime_dir(dir.to_path_buf());
        }
        // Same runtime choice as the app (AMD's ONNX Runtime on a Ryzen AI laptop with Ryzen AI
        // Software; MEETILY_NPU_VENDOR/MEETILY_RYZENAI_DIR simulate one).
        #[cfg(parakeet_openvino)]
        let runtime = crate::npu_platform::select_onnx_runtime(Path::new(&runtime)).to_string_lossy().into_owned();
        println!("RESULT runtime={}", runtime);
        ort::init_from(runtime).with_telemetry(false).commit().expect("load ONNX Runtime");

        let samples = crate::audio::decoder::decode_audio_file(Path::new(&audio))
            .expect("decode audio")
            .to_whisper_format();
        let duration = samples.len() as f64 / 16_000.0;
        // "live" mirrors the recording pipeline's VAD; "import" mirrors file import and
        // retranscription (longer redemption, then 25 s splits at the quietest point).
        let import_mode = std::env::var("PARAKEET_MODE").as_deref() == Ok("import");
        let vad_ms = if import_mode { 2000 } else { 500 };
        let mut segments = crate::audio::vad::get_speech_chunks(&samples, vad_ms).expect("VAD");
        if import_mode {
            segments = segments
                .iter()
                .flat_map(|s| crate::audio::common::split_segment_at_silence(s, 25 * 16_000))
                .collect();
        }
        let over_window = segments
            .iter()
            .filter(|s| s.samples.len() / 160 + 1 > accel::WINDOW_FRAMES)
            .count();

        let started = Instant::now();
        let quantized = model_dir.contains("int8");
        let mut model = ParakeetModel::new(&model_dir, quantized, preference).expect("load model");
        let load = started.elapsed();

        let cpu_before = process_cpu_time();
        let started = Instant::now();
        let verbose = std::env::var_os("PARAKEET_BENCH_VERBOSE").is_some();
        let mut text = Vec::new();
        for segment in &segments {
            let (seg_cpu, seg_started) = (process_cpu_time(), Instant::now());
            let result = model.transcribe_samples(segment.samples.clone()).expect("transcribe");
            if verbose {
                println!(
                    "SEGMENT {:6.2}s wall={:7.1}ms cpu={:8.1}ms words={:3} device={:?}",
                    segment.samples.len() as f64 / 16_000.0,
                    seg_started.elapsed().as_secs_f64() * 1000.0,
                    (process_cpu_time() - seg_cpu).as_secs_f64() * 1000.0,
                    result.text.split_whitespace().count(),
                    model.encoder_device()
                );
            }
            text.push(result.text);
        }
        let wall = started.elapsed();
        let cpu = process_cpu_time() - cpu_before;

        println!("RESULT device={:?} fallback={:?}", model.encoder_device(), model.fallback_reason());
        println!(
            "RESULT audio={:.1}s segments={} over_window={} load={:.2}s transcribe={:.2}s \
             speed={:.1}x cpu_time={:.2}s cpu_per_audio_min={:.2}s",
            duration,
            segments.len(),
            over_window,
            load.as_secs_f64(),
            wall.as_secs_f64(),
            duration / wall.as_secs_f64(),
            cpu.as_secs_f64(),
            cpu.as_secs_f64() * 60.0 / duration
        );
        println!("TEXT {}", text.join(" "));
    }
}

/// Encoder output frames for `frames` mel frames: Parakeet's subsampling is three stride-2
/// convolutions (kernel 3, padding 1), each mapping L to floor((L - 1) / 2) + 1.
#[cfg_attr(not(parakeet_accel), allow(dead_code))]
pub(crate) fn subsampled_length(frames: i64) -> i64 {
    if frames <= 0 {
        return 0;
    }
    (0..3).fold(frames, |l, _| (l - 1).div_euclid(2) + 1)
}

#[cfg(test)]
mod subsampling_tests {
    #[test]
    fn matches_the_cpu_encoder() {
        // Values reported by the CPU encoder's `encoded_lengths`.
        assert_eq!(super::subsampled_length(2992), 374);
        assert_eq!(super::subsampled_length(8), 1);
        assert_eq!(super::subsampled_length(9), 2);
        assert_eq!(super::subsampled_length(1), 1);
        assert_eq!(super::subsampled_length(0), 0);
    }
}
