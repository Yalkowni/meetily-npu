//! Backend-independent part of running the Parakeet encoder on an accelerator (NPU/GPU).
//!
//! Only the encoder is accelerated. The preprocessor is tiny and the decoder runs thousands
//! of small calls per utterance, so per-call dispatch overhead would make both slower off-CPU.
//!
//! NPUs only run static shapes, so the encoder is compiled for one fixed window of mel
//! frames; shorter segments are zero-padded and given their true length. Segments longer
//! than the window run on the CPU encoder instead of being cut: Parakeet v3 proved fragile
//! at arbitrary cuts in continuous speech (whole windows decoding to nothing, words lost at
//! seams), while a single padded window matches CPU accuracy. The window covers the 25 s
//! segment cap used by import/retranscription and nearly all live VAD segments.
//!
//! Compiling the encoder for an NPU takes a minute or more, so the compiled model is saved
//! once as an ORT "EP context" model (a small ONNX that references the compiled blob),
//! which later loads in about a second.
//!
//! Exactly one backend is compiled in (`backend` below); it supplies the execution
//! provider, the devices to try, the cache directory and the runtime tag:
//! - `openvino` (x64 Windows, `openvino` feature): Intel NPU, then Intel GPU.
//! - `qnn` (ARM64 Windows, `qnn` feature): Qualcomm Hexagon NPU (HTP backend), Snapdragon X
//!   and X2 only (older chips are skipped by `hardware_check`).

use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};

use ndarray::{Array1, Array3};
use ort::inputs;
use ort::session::Session;
use ort::value::TensorRef;
use serde::Serialize;

use super::model::ParakeetError;

#[cfg(all(parakeet_openvino, parakeet_qnn))]
compile_error!("the `openvino` and `qnn` Parakeet backends are mutually exclusive");

#[cfg(parakeet_openvino)]
pub use super::openvino as backend;
#[cfg(parakeet_qnn)]
pub use super::qnn as backend;

/// Fixed encoder input length in mel frames (10 ms hop): ~29.9 s of audio, a multiple of
/// the encoder's 8x subsampling.
pub const WINDOW_FRAMES: usize = 2992;

/// Hardware the encoder is running on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AccelDevice {
    Npu,
    #[cfg_attr(not(parakeet_openvino), allow(dead_code))]
    Gpu,
}

/// Accelerators to try, best first.
pub fn devices() -> &'static [AccelDevice] {
    backend::DEVICES
}

/// `Err(reason)` when this machine must not try the accelerator at all (Snapdragon builds
/// on pre-2024 chips); the caller goes straight to the CPU encoder.
pub fn hardware_check() -> Result<(), String> {
    backend::hardware_check()
}

/// Subdirectory of the model directory holding compiled encoders, so deleting the model
/// removes them too.
pub fn cache_dir(model_dir: &Path) -> PathBuf {
    model_dir.join(backend::CACHE_DIR)
}

pub fn find_encoder(model_dir: &Path) -> Option<PathBuf> {
    backend::ENCODER_CANDIDATES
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
                    backend::device_name(device),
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
        backend::device_name(device)
    );
    {
        let builder = backend::session_builder(device, true)?
            .with_config_entry("ep.context_enable", "1")?
            .with_config_entry("ep.context_file_path", context_path.to_string_lossy())?
            .with_config_entry("ep.context_embed_mode", "0")?;
        // The compiling session holds the full source graph; drop it and reload the
        // compiled context, which is much lighter.
        drop(builder.commit_from_file(encoder_path)?);
    }
    log::info!(
        "Compiled Parakeet encoder for {} in {:.1}s",
        backend::device_name(device),
        started.elapsed().as_secs_f32()
    );
    load_context(device, &context_path)
}

fn load_context(device: AccelDevice, context_path: &Path) -> Result<Session, ParakeetError> {
    let mut session = backend::session_builder(device, false)?.commit_from_file(context_path)?;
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
        backend::device_name(device).to_lowercase(),
        WINDOW_FRAMES,
        backend::RUNTIME_TAG,
        metadata.len(),
        modified
    ))
}

/// Remove earlier compiled contexts for `device` (each is ~1.2 GB) before writing a new one.
/// The compiled blob next to the context model is named after it, so it matches too.
fn remove_stale_contexts(cache_dir: &Path, device: AccelDevice) {
    let marker = format!("-{}-t", backend::device_name(device).to_lowercase());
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
