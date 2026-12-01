//! Intel NPU/GPU backend for the accelerated Parakeet encoder (see `accel`), through ONNX
//! Runtime's OpenVINO execution provider.
//!
//! The GPU uses the same static window as the NPU so both devices share one code path.
//! OpenVINO's own model cache still re-parses the multi-GB ONNX file on every launch
//! (~30 s), which is why `accel` caches an EP-context model instead.

use ort::execution_providers::{
    ArbitrarilyConfigurableExecutionProvider, OpenVINOExecutionProvider,
};
use ort::session::Session;

use super::accel::{AccelDevice, WINDOW_FRAMES};
use super::model::ParakeetError;

/// Bump when the bundled ONNX Runtime/OpenVINO versions change so stale compiled blobs are
/// never reused (they are tied to the exact runtime that produced them).
pub const RUNTIME_TAG: &str = "ort1.24.1-ov2025.4.1";

pub const CACHE_DIR: &str = "openvino-cache";

pub const DEVICES: &[AccelDevice] = &[AccelDevice::Npu, AccelDevice::Gpu];

/// Encoder model files the accelerated path can use, best first. FP16 is what the NPU
/// computes in anyway; FP32 is compiled down to FP16. The int8 model is not usable: its
/// DynamicQuantizeLinear ops do not compile for static NPU graphs.
pub const ENCODER_CANDIDATES: &[&str] = &["encoder-model.fp16.onnx", "encoder-model.onnx"];

/// Any machine may try: a missing Intel NPU/GPU simply fails to register and falls back.
pub fn hardware_check() -> Result<(), String> {
    Ok(())
}

pub fn device_name(device: AccelDevice) -> &'static str {
    match device {
        AccelDevice::Npu => "NPU",
        AccelDevice::Gpu => "GPU",
    }
}

/// `compile`: building from the source ONNX (fix the input shapes) rather than loading a
/// compiled EP context.
pub fn session_builder(
    device: AccelDevice,
    compile: bool,
) -> Result<ort::session::builder::SessionBuilder, ParakeetError> {
    let mut provider = OpenVINOExecutionProvider::default().with_device_type(device_name(device));
    if compile {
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
