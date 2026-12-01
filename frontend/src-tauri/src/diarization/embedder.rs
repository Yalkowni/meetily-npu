//! Speaker embeddings ("voiceprints") from a WeSpeaker ONNX model.
//!
//! Every segment is fitted to one fixed length (short segments tiled, long ones center-cropped)
//! so the same static-shape model runs on the Intel NPU and the CPU, and embeddings from both
//! are comparable. The model has no length input, so zero padding would leak into its
//! statistics pooling; tiling does not. On synthetic LibriSpeech meetings this fixed-length
//! input clustered as accurately as variable-length input, at 4.5 ms per segment on the NPU
//! versus 120-200 ms on CPU.

use std::path::Path;

use anyhow::{anyhow, Result};
use ndarray::Array3;
use ort::execution_providers::CPUExecutionProvider;
use ort::inputs;
use ort::session::Session;
use ort::value::TensorRef;

use super::fbank::{Fbank, NUM_BINS};
use crate::parakeet_engine::EncoderDevice;

/// Fixed model input: 598 frames = 6 s of audio with `snip_edges` framing.
pub const EMBED_FRAMES: usize = 598;
/// Segments shorter than this give unreliable voiceprints and are left unlabeled.
pub const MIN_SAMPLES: usize = 16_000 * 4 / 5;

pub struct SpeakerEmbedder {
    session: Session,
    fbank: Fbank,
    device: EncoderDevice,
}

impl SpeakerEmbedder {
    pub fn new(model_path: &Path, prefer_accelerator: bool) -> Result<Self> {
        crate::ensure_onnx_runtime_available()?;

        // On AMD's ONNX Runtime (Ryzen AI laptops) there is no OpenVINO, and AMD's NPU runs one
        // model at a time (the speech encoder), so the speaker model stays on the CPU.
        #[cfg(all(windows, feature = "openvino"))]
        if prefer_accelerator && crate::npu_platform::amd_npu_runtime().is_none() {
            match Self::accelerated_session(model_path) {
                Ok(session) => {
                    log::info!("Speaker embedding model running on NPU");
                    return Ok(Self { session, fbank: Fbank::new(), device: EncoderDevice::Npu });
                }
                Err(error) => log::warn!("Speaker embedding model unavailable on NPU, using CPU: {}", error),
            }
        }
        #[cfg(not(all(windows, feature = "openvino")))]
        let _ = prefer_accelerator;

        let session = Session::builder()?
            .with_execution_providers([CPUExecutionProvider::default().build()])?
            .with_intra_threads(1)?
            .with_inter_threads(1)?
            .with_config_entry("session.intra_op.allow_spinning", "0")?
            .commit_from_file(model_path)?;
        log::info!("Speaker embedding model running on CPU");
        Ok(Self { session, fbank: Fbank::new(), device: EncoderDevice::Cpu })
    }

    #[cfg(all(windows, feature = "openvino"))]
    fn accelerated_session(model_path: &Path) -> Result<Session> {
        use ort::execution_providers::{
            ArbitrarilyConfigurableExecutionProvider, OpenVINOExecutionProvider,
        };

        // The model is small enough (25 MB) that OpenVINO's own model cache keeps reloads fast.
        let cache_dir = model_path.with_file_name("openvino-cache");
        std::fs::create_dir_all(&cache_dir)?;
        let provider = OpenVINOExecutionProvider::default()
            .with_device_type("NPU")
            .with_cache_dir(cache_dir.to_string_lossy())
            .with_arbitrary_config("reshape_input", format!("feats[1,{EMBED_FRAMES},{NUM_BINS}]"));
        let mut session = Session::builder()?
            .with_config_entry("session.disable_cpu_ep_fallback", "1")?
            .with_execution_providers([provider.build().error_on_failure()])?
            .commit_from_file(model_path)?;
        let warmup = Array3::<f32>::zeros((1, EMBED_FRAMES, NUM_BINS));
        session.run(inputs!["feats" => TensorRef::from_array_view(warmup.view())?])?;
        Ok(session)
    }

    pub fn device(&self) -> EncoderDevice {
        self.device
    }

    /// Unit-length voiceprint for 16 kHz mono audio, or `None` if the segment is too short.
    pub fn embed(&mut self, samples: &[f32]) -> Result<Option<Vec<f32>>> {
        if samples.len() < MIN_SAMPLES {
            return Ok(None);
        }
        let features = self.fbank.compute(samples);
        if features.is_empty() {
            return Ok(None);
        }

        let mut input = Array3::<f32>::zeros((1, EMBED_FRAMES, NUM_BINS));
        let offset = features.len().saturating_sub(EMBED_FRAMES) / 2;
        for frame in 0..EMBED_FRAMES {
            let source = if features.len() >= EMBED_FRAMES {
                &features[offset + frame]
            } else {
                &features[frame % features.len()]
            };
            for (bin, value) in source.iter().enumerate() {
                input[[0, frame, bin]] = *value;
            }
        }

        let outputs = self
            .session
            .run(inputs!["feats" => TensorRef::from_array_view(input.view())?])?;
        let embedding = outputs
            .get("embs")
            .ok_or_else(|| anyhow!("speaker model output `embs` not found"))?
            .try_extract_array::<f32>()?;
        let norm = embedding.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm == 0.0 {
            return Ok(None);
        }
        Ok(Some(embedding.iter().map(|x| x / norm).collect()))
    }
}
