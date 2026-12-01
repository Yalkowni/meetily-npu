//! Accelerator backend of the x64 Windows build (`openvino` feature), chosen at run time: one
//! installer serves Intel and AMD laptops.
//!
//! - Intel (and anything not running AMD's runtime): OpenVINO, see `openvino.rs`.
//! - AMD Ryzen AI with AMD Ryzen AI Software installed: VitisAI, see `vitis.rs`
//!   (EXPERIMENTAL, UNTESTED ON AMD HARDWARE).

use std::path::{Path, PathBuf};

use ort::session::Session;

use super::accel::AccelDevice;
use super::model::ParakeetError;
use super::{openvino, vitis};

fn amd() -> bool {
    crate::npu_platform::amd_npu_runtime().is_some()
}

pub fn devices() -> &'static [AccelDevice] {
    if amd() { vitis::DEVICES } else { openvino::DEVICES }
}

pub fn hardware_check() -> Result<(), String> {
    if amd() {
        return vitis::hardware_check();
    }
    // A Ryzen AI laptop without AMD's software: OpenVINO cannot use the AMD NPU, so say what helps.
    if crate::npu_platform::npu_vendor() == crate::npu_platform::NpuVendor::Amd {
        return Err("the AMD NPU (experimental) needs AMD Ryzen AI Software 1.9; install it from AMD \
                    and restart Meetily"
            .into());
    }
    openvino::hardware_check()
}

/// Vendor shown in the transcription settings.
pub fn vendor() -> &'static str {
    if crate::npu_platform::npu_vendor() == crate::npu_platform::NpuVendor::Amd { "amd" } else { "intel" }
}

pub fn cache_dir_name() -> &'static str {
    if amd() { vitis::CACHE_DIR } else { openvino::CACHE_DIR }
}

pub fn find_encoder(model_dir: &Path) -> Option<PathBuf> {
    if amd() {
        return vitis::find_encoder(model_dir);
    }
    openvino::ENCODER_CANDIDATES.iter().map(|name| model_dir.join(name)).find(|path| path.exists())
}

pub fn device_name(device: AccelDevice) -> &'static str {
    if amd() { vitis::device_name(device) } else { openvino::device_name(device) }
}

pub fn runtime_tag() -> &'static str {
    openvino::RUNTIME_TAG
}

/// `Some` when the backend manages its own compiled cache instead of ORT EP-context files.
pub fn create_session_directly(
    _device: AccelDevice,
    encoder_path: &Path,
    cache_dir: &Path,
) -> Option<Result<Session, ParakeetError>> {
    amd().then(|| vitis::create_session(encoder_path, cache_dir))
}

pub fn session_builder(
    device: AccelDevice,
    compile: bool,
) -> Result<ort::session::builder::SessionBuilder, ParakeetError> {
    openvino::session_builder(device, compile)
}
