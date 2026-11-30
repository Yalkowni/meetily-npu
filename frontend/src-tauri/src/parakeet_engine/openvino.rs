//! Parakeet encoder on Intel NPU/GPU through ONNX Runtime's OpenVINO execution provider.
//!
//! Only the encoder is accelerated. The preprocessor is tiny and the decoder runs thousands
//! of small calls per utterance, so per-call dispatch overhead would make both slower off-CPU.
//!
//! The NPU only runs static shapes, so the encoder is compiled for one fixed window of mel
//! frames; shorter segments are zero-padded and given their true length. Segments longer
//! than the window run on the CPU encoder instead of being cut: Parakeet v3 proved fragile
//! at arbitrary cuts in continuous speech (whole windows decoding to nothing, words lost at
//! seams), while a single padded window matches CPU accuracy. The window covers the 25 s
//! segment cap used by import/retranscription and nearly all live VAD segments.
//! The GPU uses the same static window so both devices share one code path and one cache.
//!
//! Compiling the encoder for the NPU takes over a minute, and even OpenVINO's model cache
//! still re-parses the multi-GB ONNX file on every launch (~30 s). Instead the compiled
//! model is saved once as an ORT "EP context" model (a small ONNX that references the
//! compiled blob), which later loads in well under a second.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

use ndarray::{Array1, Array3};
use ort::execution_providers::{
    ArbitrarilyConfigurableExecutionProvider, OpenVINOExecutionProvider,
};
use ort::inputs;
use ort::session::Session;
use ort::value::TensorRef;
use serde::Serialize;

use super::model::ParakeetError;

/// Fixed encoder input length in mel frames (10 ms hop): ~29.9 s of audio, a multiple of
/// the encoder's 8x subsampling.
pub const WINDOW_FRAMES: usize = 2992;

/// Bump when the bundled ONNX Runtime/OpenVINO versions change so stale compiled blobs are
/// never reused (they are tied to the exact runtime that produced them).
const RUNTIME_TAG: &str = "ort1.24.1-ov2025.4.1";

/// Hardware the encoder is running on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AccelDevice {
    Npu,
    Gpu,
}

impl AccelDevice {
    fn openvino_name(self) -> &'static str {
        match self {
            AccelDevice::Npu => "NPU",
            AccelDevice::Gpu => "GPU",
        }
    }
}

/// Encoder model files the accelerated path can use, best first. FP16 is what the NPU
/// computes in anyway; FP32 is compiled down to FP16. The int8 model is not usable: its
/// DynamicQuantizeLinear ops do not compile for static NPU graphs.
const ENCODER_CANDIDATES: [&str; 2] = ["encoder-model.fp16.onnx", "encoder-model.onnx"];

pub fn find_encoder(model_dir: &Path) -> Option<PathBuf> {
    ENCODER_CANDIDATES
        .iter()
        .map(|name| model_dir.join(name))
        .find(|path| path.exists())
}

/// Create an encoder session on `device`, loading or creating the compiled EP-context
/// model under `cache_dir`. Runs one inference before returning, so a device that
/// registers but cannot execute the model is caught here rather than mid-meeting.
pub fn create_encoder_session(
    device: AccelDevice,
    encoder_path: &Path,
    cache_dir: &Path,
) -> Result<Session, ParakeetError> {
    fs::create_dir_all(cache_dir)?;
    let context_path = cache_dir.join(context_file_name(device, encoder_path)?);

    if context_path.exists() {
        let started = Instant::now();
        match load_context(device, &context_path) {
            Ok(session) => {
                log::info!(
                    "Loaded compiled Parakeet encoder for {} from {} in {:.2}s",
                    device.openvino_name(),
                    context_path.display(),
                    started.elapsed().as_secs_f32()
                );
                return Ok(session);
            }
            Err(error) => {
                // Usually a driver update that invalidated the blob: recompile.
                log::warn!(
                    "Compiled Parakeet encoder at {} is unusable ({}); recompiling",
                    context_path.display(),
                    error
                );
            }
        }
    }

    remove_stale_contexts(cache_dir, device);
    let started = Instant::now();
    log::info!(
        "Compiling Parakeet encoder {} for {} (one-time, may take a minute or more)...",
        encoder_path.display(),
        device.openvino_name()
    );
    {
        let builder = session_builder(device, true)?
            .with_config_entry("ep.context_enable", "1")?
            .with_config_entry("ep.context_file_path", context_path.to_string_lossy())?
            .with_config_entry("ep.context_embed_mode", "0")?;
        // The compiling session holds the full source graph; drop it and reload the
        // compiled context, which is much lighter.
        drop(builder.commit_from_file(encoder_path)?);
    }
    log::info!(
        "Compiled Parakeet encoder for {} in {:.1}s",
        device.openvino_name(),
        started.elapsed().as_secs_f32()
    );
    load_context(device, &context_path)
}

fn session_builder(
    device: AccelDevice,
    reshape: bool,
) -> Result<ort::session::builder::SessionBuilder, ParakeetError> {
    let mut provider = OpenVINOExecutionProvider::default().with_device_type(device.openvino_name());
    if reshape {
        provider = provider.with_arbitrary_config(
            "reshape_input",
            format!("audio_signal[1,128,{WINDOW_FRAMES}],length[1]"),
        );
    }
    Ok(Session::builder()?
        // Any node the EP cannot take must fail the session, not silently run on CPU.
        .with_config_entry("session.disable_cpu_ep_fallback", "1")?
        .with_execution_providers([provider.build().error_on_failure()])?)
}

fn load_context(device: AccelDevice, context_path: &Path) -> Result<Session, ParakeetError> {
    let mut session = session_builder(device, false)?.commit_from_file(context_path)?;
    let audio = Array3::<f32>::zeros((1, 128, WINDOW_FRAMES));
    let length = Array1::<i64>::from_vec(vec![WINDOW_FRAMES as i64]);
    session.run(inputs![
        "audio_signal" => TensorRef::from_array_view(audio.view())?,
        "length" => TensorRef::from_array_view(length.view())?,
    ])?;
    Ok(session)
}

/// The context name encodes everything the compiled blob depends on except the driver,
/// whose changes are caught by the load failing (see `create_encoder_session`).
fn context_file_name(device: AccelDevice, encoder_path: &Path) -> Result<String, ParakeetError> {
    let metadata = fs::metadata(encoder_path)?;
    let modified = metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |duration| duration.as_secs());
    let stem = encoder_path
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_default();
    Ok(format!(
        "{}-{}-t{}-{}-{}-{}_ctx.onnx",
        stem,
        device.openvino_name().to_lowercase(),
        WINDOW_FRAMES,
        RUNTIME_TAG,
        metadata.len(),
        modified
    ))
}

/// Remove earlier compiled contexts for `device` (each is ~1.2 GB) before writing a new one.
fn remove_stale_contexts(cache_dir: &Path, device: AccelDevice) {
    let marker = format!("-{}-t", device.openvino_name().to_lowercase());
    let Ok(entries) = fs::read_dir(cache_dir) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().into_owned();
        if name.contains(&marker) {
            if let Err(error) = fs::remove_file(entry.path()) {
                log::warn!("Failed to remove stale compiled encoder {}: {}", name, error);
            }
        }
    }
}
