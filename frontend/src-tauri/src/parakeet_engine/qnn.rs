//! Qualcomm Hexagon NPU backend for the accelerated Parakeet encoder (see `accel`), through
//! ONNX Runtime's QNN execution provider with the HTP backend (Snapdragon X on Windows ARM64).
//!
//! Unlike the OpenVINO EP, the QNN EP has no option to reshape inputs, so the encoder's
//! symbolic dimensions are pinned with session free-dimension overrides while compiling.
//! The compiled EP context then carries the static shapes. FP32 (and FP16) encoders run on
//! the HTP in FP16 precision (`enable_htp_fp16_precision`); the int8 encoder's
//! DynamicQuantizeLinear/MatMulInteger ops are not supported by the HTP.

use std::path::PathBuf;
use std::sync::OnceLock;

use ort::execution_providers::qnn::QNNPerformanceMode;
use ort::execution_providers::QNNExecutionProvider;
use ort::session::Session;

use super::accel::{AccelDevice, WINDOW_FRAMES};
use super::model::ParakeetError;

/// Bump when the bundled ONNX Runtime/QNN SDK versions change: a compiled HTP context is
/// tied to the QNN SDK that produced it.
pub const RUNTIME_TAG: &str = "ort1.24.4-qnn2.42.0";

pub const CACHE_DIR: &str = "qnn-cache";

pub const DEVICES: &[AccelDevice] = &[AccelDevice::Npu];

/// Encoder files the HTP can run, best first. A QDQ-quantized encoder (if one is produced,
/// see the Snapdragon design notes) would go first; FP16/FP32 run in FP16 on the HTP.
pub const ENCODER_CANDIDATES: &[&str] = &[
    "encoder-model.qdq.onnx",
    "encoder-model.fp16.onnx",
    "encoder-model.onnx",
];

/// Symbolic input dimensions of the Parakeet encoder export, and their static values.
/// Both the istupakov FP32 and the ysdede FP16 exports use these names.
const DIMENSION_OVERRIDES: [(&str, i64); 3] = [
    ("audio_signal_dynamic_axes_1", 1),
    ("audio_signal_dynamic_axes_2", WINDOW_FRAMES as i64),
    ("length_dynamic_axes_1", 1),
];

/// Directory holding onnxruntime.dll and the QNN libraries (QnnHtp.dll, the HTP stub/skel,
/// QnnSystem.dll). Set once ONNX Runtime has been initialized.
static RUNTIME_DIR: OnceLock<PathBuf> = OnceLock::new();

pub fn set_runtime_dir(dir: PathBuf) {
    let _ = RUNTIME_DIR.set(dir);
}

pub fn device_name(device: AccelDevice) -> &'static str {
    match device {
        AccelDevice::Npu => "NPU",
        AccelDevice::Gpu => "GPU",
    }
}

/// Absolute path of the HTP backend library, so it is never resolved through the DLL
/// search path (another app's QNN SDK on PATH must not be picked up).
fn backend_path() -> String {
    match RUNTIME_DIR.get() {
        Some(dir) => dir.join("QnnHtp.dll").to_string_lossy().into_owned(),
        None => "QnnHtp.dll".to_string(),
    }
}

/// HTP power/performance profile. `burst` gives the lowest latency per segment; the NPU is
/// idle between segments, so the average power cost is small. Overridable for benchmarking
/// with MEETILY_QNN_PERF_MODE (e.g. `balanced`, `high_performance`, `power_saver`).
fn performance_mode() -> QNNPerformanceMode {
    match std::env::var("MEETILY_QNN_PERF_MODE").as_deref() {
        Ok("default") => QNNPerformanceMode::Default,
        Ok("balanced") => QNNPerformanceMode::Balanced,
        Ok("high_performance") => QNNPerformanceMode::HighPerformance,
        Ok("sustained_high_performance") => QNNPerformanceMode::SustainedHighPerformance,
        Ok("power_saver") => QNNPerformanceMode::PowerSaver,
        Ok("low_balanced") => QNNPerformanceMode::LowBalanced,
        _ => QNNPerformanceMode::Burst,
    }
}

/// Whether nodes the HTP cannot take may run on the CPU EP. Off by default so an encoder
/// that does not fully map to the NPU fails loudly and falls back to the CPU encoder with a
/// logged reason. MEETILY_QNN_ALLOW_CPU_NODES=1 allows a partitioned graph (for testing
/// whether e.g. the length-masking subgraph is what the HTP rejects).
fn allow_cpu_nodes() -> bool {
    std::env::var_os("MEETILY_QNN_ALLOW_CPU_NODES").is_some_and(|value| value == "1")
}

/// `compile`: building from the source ONNX (pin the input shapes) rather than loading a
/// compiled EP context.
pub fn session_builder(
    device: AccelDevice,
    compile: bool,
) -> Result<ort::session::builder::SessionBuilder, ParakeetError> {
    debug_assert_eq!(device, AccelDevice::Npu, "the QNN backend only drives the HTP (NPU)");
    let provider = QNNExecutionProvider::default()
        .with_backend_path(backend_path())
        .with_performance_mode(performance_mode())
        // FP32/FP16 models: run on the HTP in FP16 instead of requiring a quantized model.
        .with_htp_fp16_precision(true)
        // 3 = most thorough graph finalization: slower compile, faster inference; the
        // compile happens once and is cached as an EP context.
        .with_htp_graph_finalization_optimization_mode(3);

    let mut builder = Session::builder()?;
    if !allow_cpu_nodes() {
        // Any node the EP cannot take must fail the session, not silently run on CPU.
        builder = builder.with_config_entry("session.disable_cpu_ep_fallback", "1")?;
    }
    if compile {
        for (name, value) in DIMENSION_OVERRIDES {
            builder = builder.with_dimension_override(name, value)?;
        }
    }
    Ok(builder.with_execution_providers([provider.build().error_on_failure()])?)
}
