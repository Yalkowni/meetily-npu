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

/// Snapdragon generations whose Hexagon NPU this backend targets. Both HTP architectures
/// have their stub/skel in the bundled runtime (V73 for X, V81 for X2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SocGeneration {
    /// Snapdragon X Elite / X Plus / X (2024; X1E/X1P/X1 parts, Hexagon v73).
    X,
    /// Snapdragon X2 Elite / X2 Elite Extreme / X2 Plus (X2E/X2P parts, Hexagon v81).
    X2,
}

/// Classify a Windows processor name (registry `ProcessorNameString`) by its Snapdragon part
/// number. Only the X and X2 generations qualify; older Windows-on-ARM chips (8cx Gen 1-3,
/// 7c, 8c, Microsoft SQ1-SQ3) carry older Hexagon DSPs that the bundled HTP libraries do
/// not target, and anything unrecognized is treated the same way.
///
/// HTP architectures (Qualcomm QNN "Supported Snapdragon devices" table, docs.qualcomm.com
/// 80-63442-10): SC8380XP (X Elite/Plus) = V73, SC8480XP (X2) = V81, SC8280X (8cx Gen 3,
/// SQ3) = V68; 8cx Gen 1/2, 8c, 7c, SQ1/SQ2 have no HTP. The bundled runtime ships the V73 and
/// V81 stub/skel only. ORT's QNN EP exposes no SoC/arch query (QnnDevice_getPlatformInfo is
/// internal to it), hence the processor-name allowlist; a misdetected chip still falls back
/// to CPU when the session fails.
///
/// Known formats: "Snapdragon(R) X Elite - X1E78100 - Qualcomm(R) Oryon(TM) CPU",
/// "Snapdragon(R) X 12-core X1E80100 @ 3.40 GHz" (Surface), "Snapdragon(R) X Plus -
/// X1P64100 - ...", "Snapdragon(R) X2 Elite Extreme - X2E96100 - ...". Part numbers are
/// matched with or without dashes (X1E-78-100).
pub fn classify_processor(name: &str) -> Option<SocGeneration> {
    let upper = name.to_uppercase();
    let compact: String = upper.chars().filter(|c| *c != '-').collect();
    let tokens = compact.split(|c: char| !c.is_ascii_alphanumeric()).filter(|t| !t.is_empty());

    // Older Windows-on-ARM chips never qualify, whatever else the string contains.
    let older = ["8CX", "SQ1", "SQ2", "SQ3", "7C", "8C"];
    if compact
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| older.contains(&token))
    {
        return None;
    }

    for token in tokens {
        let rest_is_part = |prefix: &str| {
            token
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.len() >= 3 && rest.starts_with(|c: char| c.is_ascii_digit()))
        };
        if rest_is_part("X2E") || rest_is_part("X2P") {
            return Some(SocGeneration::X2);
        }
        // X1E78100, X1P64100, and the plain Snapdragon X part X1-26-100 -> X126100.
        if rest_is_part("X1E") || rest_is_part("X1P") || (token.len() >= 6 && rest_is_part("X1")) {
            return Some(SocGeneration::X);
        }
    }

    // No part number: fall back to the marketing name.
    if upper.contains("SNAPDRAGON") {
        if upper.contains("X2 ELITE") || upper.contains("X2 PLUS") {
            return Some(SocGeneration::X2);
        }
        if upper.contains("X ELITE") || upper.contains("X PLUS") {
            return Some(SocGeneration::X);
        }
    }
    None
}

/// Windows processor name, e.g. "Snapdragon(R) X Elite - X1E78100 - Qualcomm(R) Oryon(TM) CPU".
fn processor_name() -> Option<String> {
    #[link(name = "advapi32")]
    extern "system" {
        fn RegGetValueW(
            key: isize,
            sub_key: *const u16,
            value: *const u16,
            flags: u32,
            value_type: *mut u32,
            data: *mut core::ffi::c_void,
            data_len: *mut u32,
        ) -> i32;
    }
    // HKEY_LOCAL_MACHINE is the sign-extended 0x80000002.
    const HKEY_LOCAL_MACHINE: isize = 0x8000_0002_u32 as i32 as isize;
    const RRF_RT_REG_SZ: u32 = 0x0000_0002;

    let wide = |s: &str| s.encode_utf16().chain(Some(0)).collect::<Vec<u16>>();
    let sub_key = wide(r"HARDWARE\DESCRIPTION\System\CentralProcessor\0");
    let value = wide("ProcessorNameString");
    let mut buffer = [0_u16; 256];
    let mut len = (buffer.len() * 2) as u32;
    // SAFETY: valid NUL-terminated strings; `len` is the buffer size in bytes.
    let status = unsafe {
        RegGetValueW(
            HKEY_LOCAL_MACHINE,
            sub_key.as_ptr(),
            value.as_ptr(),
            RRF_RT_REG_SZ,
            std::ptr::null_mut(),
            buffer.as_mut_ptr().cast(),
            &mut len,
        )
    };
    if status != 0 {
        return None;
    }
    let chars = (len as usize / 2).min(buffer.len());
    let name = String::from_utf16_lossy(&buffer[..chars]);
    Some(name.trim_end_matches('\0').trim().to_string())
}

/// This machine's Snapdragon generation, if it is one the NPU paths support (cached).
pub fn soc_generation() -> Option<SocGeneration> {
    static GENERATION: OnceLock<Option<SocGeneration>> = OnceLock::new();
    *GENERATION.get_or_init(|| processor_name().as_deref().and_then(classify_processor))
}

/// Whether this machine's NPU may be tried at all. Pre-2024 Snapdragon chips (and anything
/// unrecognized) go straight to the CPU encoder with the reason logged; they never attempt
/// the HTP. MEETILY_QNN_SKIP_SOC_CHECK=1 bypasses the check (e.g. for a newer chip that is
/// not in the list yet); a failure then still falls back to CPU.
pub fn hardware_check() -> Result<(), String> {
    static RESULT: OnceLock<Result<(), String>> = OnceLock::new();
    RESULT
        .get_or_init(|| {
            let name = processor_name();
            let generation = name.as_deref().and_then(classify_processor);
            log::info!(
                "Snapdragon NPU check: processor {:?} -> {:?}",
                name.as_deref().unwrap_or("<unknown>"),
                generation
            );
            if generation.is_some() {
                return Ok(());
            }
            if std::env::var_os("MEETILY_QNN_SKIP_SOC_CHECK").is_some_and(|value| value == "1") {
                log::warn!("MEETILY_QNN_SKIP_SOC_CHECK=1: trying the NPU on an unlisted processor");
                return Ok(());
            }
            Err(format!(
                "the NPU path supports Snapdragon X and X2 processors only; this is {}",
                name.as_deref().unwrap_or("an unidentified processor")
            ))
        })
        .clone()
}

#[cfg(test)]
mod tests {
    use super::{classify_processor, SocGeneration};

    #[test]
    fn classifies_snapdragon_generations() {
        let x = Some(SocGeneration::X);
        let x2 = Some(SocGeneration::X2);
        for (name, expected) in [
            ("Snapdragon(R) X Elite - X1E78100 - Qualcomm(R) Oryon(TM) CPU", x),
            ("Snapdragon(R) X 12-core X1E80100 @ 3.40 GHz", x),
            ("Snapdragon(R) X 10-core X1P64100 @ 3.40 GHz", x),
            ("Snapdragon(R) X Plus - X1P42100 - Qualcomm(R) Oryon(TM) CPU", x),
            ("Snapdragon(R) X Elite - X1E-00-1DE", x),
            ("Snapdragon(R) X - X1-26-100 - Qualcomm(R) Oryon(TM) CPU", x),
            ("Snapdragon(R) X Elite", x),
            ("Snapdragon(R) X2 Elite Extreme - X2E96100 - Qualcomm(R) Oryon(TM) CPU", x2),
            ("Snapdragon(R) X2 Elite - X2E-88-100", x2),
            ("Snapdragon(R) X2 Plus - X2P64100", x2),
            ("Snapdragon(R) X2 Elite", x2),
            // Real strings (PassMark / Novabench listings, some truncated by the site).
            ("Snapdragon(R) X Plus - X1P64100 - Qualcomm(R) Oryon(TM) CPU", x),
            ("Snapdragon X - X126100 - Qualcomm Oryon", x),
            ("Snapdragon(R) X2 Elite - X2E88100 - Qualcomm Oryo", x2),
            ("Snapdragon(R) X2 Elite - X2E80100 - Qualcomm Oryo", x2),
            ("Snapdragon (TM) 8cx @ 2.84 GHz", None),
            ("Snapdragon (TM) 8cx Gen 3 @ 3.0 GHz", None),
            ("Snapdragon(TM) 8cx Gen 2 @ 3.15 GHz", None),
            ("Microsoft SQ3 @ 3.0 GHz", None),
            ("Microsoft SQ1 @ 3.0 GHz", None),
            ("Snapdragon(TM) 7c Gen 2 @ 2.55 GHz", None),
            ("Snapdragon (TM) 8c @ 2.46 GHz", None),
            ("Intel(R) Core(TM) Ultra 7 258V", None),
            ("", None),
        ] {
            assert_eq!(classify_processor(name), expected, "{name}");
        }
    }
}
