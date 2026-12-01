//! AMD Ryzen AI NPU backend for the accelerated Parakeet encoder (see `accel`), through AMD's
//! VitisAI execution provider (BF16 compilation by AMD's VAIML compiler).
//!
//! **EXPERIMENTAL AND UNTESTED ON AMD HARDWARE.** Written without access to a Ryzen AI laptop,
//! following AMD's own Parakeet-TDT demo (RyzenAI-SW/Demos/ASR/Parakeet-TDT, 26-43x realtime on
//! Strix). What was verified on an Intel machine: the AMD encoder graph (below) gives the same
//! output as the original on the CPU (max difference 2.8e-6), and this code compiles. Not
//! verified: AMD's runtime, the VAIML compile, NPU accuracy (BF16), speed and memory.
//!
//! Used only when the app runs on AMD's ONNX Runtime (`npu_platform::amd_npu_runtime`), which
//! needs AMD Ryzen AI Software installed by the user.
//!
//! The encoder graph is AMD's recipe applied to the same FP32 encoder the Intel/Snapdragon NPU
//! model downloads: the 24 depthwise-conv `Pad` ops folded into their `Conv` (VAIML rejects
//! standalone zero padding) and the input fixed to Meetily's window, [1, 128, 2992]. It is a 42 MB
//! graph file that reads the weights from the existing `encoder-model.onnx.data`, published on the
//! fork's release and downloaded with a SHA-256 check.
//!
//! AMD's first compile takes ~15-30 minutes, far too long to block a recording, so it runs on a
//! background thread while the CPU transcribes; a marker file records success, and later model
//! loads (next recording or app start) use the NPU, loading AMD's compiled cache in ~5 s.

use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use ort::execution_providers::VitisAIExecutionProvider;
use ort::session::Session;
use sha2::{Digest, Sha256};

use super::accel::AccelDevice;
use super::model::ParakeetError;

pub const CACHE_DIR: &str = "ryzenai-cache";

pub const DEVICES: &[AccelDevice] = &[AccelDevice::Npu];

/// The AMD-prepared encoder graph (weights stay in `encoder-model.onnx.data`).
pub const ENCODER_FILE: &str = "encoder-model.amd-npu.onnx";
pub const ENCODER_CANDIDATES: &[&str] = &[ENCODER_FILE];
/// Where the graph is published; `MEETILY_AMD_ENCODER_URL` overrides it.
const ENCODER_URL: &str =
    "https://github.com/FORK_OWNER/meetily/releases/download/npu-summary-model-v1/encoder-model.amd-npu.onnx";
const ENCODER_BYTES: u64 = 41_765_960;
const ENCODER_SHA256: &str = "64d4f6eab9c18c43d688cb1e47c379e48a52f290287eb6af1affd68726c9d608";

/// AMD's VAIML settings from its Parakeet demo (optimize_level 3 was its fastest; SiLU in BF16
/// is kept off the NPU kernel list as in the demo).
const VAI_EP_CONFIG: &str = r#"{
  "passes": [
    { "name": "init", "plugin": "vaip-pass_init" },
    {
      "name": "vaiml_partition",
      "plugin": "vaip-pass_vaiml_partition",
      "vaiml_config": {
        "optimize_level": 3,
        "preferred_data_storage": "auto",
        "fe_experiment": "ops-blocklist=SiLUBf16"
      }
    }
  ],
  "target": "VAIML",
  "targets": [ { "name": "VAIML", "pass": ["init", "vaiml_partition"] } ]
}
"#;

/// Written into the cache folder after a successful background compile.
const READY_MARKER: &str = "compiled.ok";

static COMPILING: AtomicBool = AtomicBool::new(false);

pub fn hardware_check() -> Result<(), String> {
    match crate::npu_platform::amd_npu_runtime() {
        Some(_) => Ok(()),
        None => Err("AMD Ryzen AI Software is not installed".into()),
    }
}

pub fn device_name(device: AccelDevice) -> &'static str {
    match device {
        AccelDevice::Npu => "NPU",
        AccelDevice::Gpu => "GPU",
    }
}

/// The encoder graph lives in the model folder; it is fetched in the background step if missing,
/// so report the model folder's FP32 encoder as the candidate until then.
pub fn find_encoder(model_dir: &Path) -> Option<PathBuf> {
    model_dir.join("encoder-model.onnx.data").exists().then(|| model_dir.join(ENCODER_FILE))
}

/// Identifies what the compiled cache depends on: AMD's runtime folder (its version changes with
/// a Ryzen AI Software update) and the graph.
fn cache_key() -> String {
    let runtime = crate::npu_platform::amd_npu_runtime()
        .map(|dir| dir.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut hasher = Sha256::new();
    hasher.update(runtime.as_bytes());
    hasher.update(ENCODER_SHA256.as_bytes());
    let digest = format!("{:x}", hasher.finalize());
    format!("parakeet-v3-t2992-{}", &digest[..12])
}

fn session_builder(cache_dir: &Path) -> Result<ort::session::builder::SessionBuilder, ParakeetError> {
    fs::create_dir_all(cache_dir)?;
    let config = cache_dir.join("vai_ep_config.json");
    if fs::read_to_string(&config).ok().as_deref() != Some(VAI_EP_CONFIG) {
        fs::write(&config, VAI_EP_CONFIG)?;
    }
    let provider = VitisAIExecutionProvider::default()
        .with_config_file(config.to_string_lossy())
        .with_cache_dir(cache_dir.to_string_lossy())
        .with_cache_key(cache_key());
    // CPU fallback stays enabled: AMD's profile shows a few trivial ops (Transpose, Add, Cast) on
    // the CPU around the single NPU kernel.
    Ok(Session::builder()?.with_execution_providers([provider.build().error_on_failure()])?)
}

/// Create the encoder session on the AMD NPU, or start the one-time background preparation and
/// report why the CPU is used meanwhile.
pub fn create_session(encoder_path: &Path, cache_dir: &Path) -> Result<Session, ParakeetError> {
    let ready = cache_dir.join(READY_MARKER);
    if fs::read_to_string(&ready).ok().as_deref() == Some(cache_key().as_str()) && encoder_path.exists() {
        let started = Instant::now();
        match session_builder(cache_dir).and_then(|b| Ok(b.commit_from_file(encoder_path)?)) {
            Ok(session) => {
                log::info!("Loaded the AMD NPU Parakeet encoder in {:.1}s (experimental)", started.elapsed().as_secs_f32());
                return Ok(session);
            }
            Err(error) => {
                // Usually a Ryzen AI Software or driver update: prepare again.
                log::warn!("Compiled AMD NPU encoder unusable ({}); preparing again", error);
                let _ = fs::remove_file(&ready);
            }
        }
    }
    start_background_preparation(encoder_path.to_path_buf(), cache_dir.to_path_buf());
    Err(ParakeetError::AcceleratorNotReady(
        "preparing the AMD NPU (experimental) in the background: one-time, about 15-30 minutes; \
         using the CPU until it is ready"
            .into(),
    ))
}

fn start_background_preparation(encoder_path: PathBuf, cache_dir: PathBuf) {
    if COMPILING.swap(true, Ordering::SeqCst) {
        return;
    }
    let spawned = std::thread::Builder::new().name("amd-npu-compile".into()).spawn(move || {
        let started = Instant::now();
        let result = prepare(&encoder_path, &cache_dir);
        match result {
            Ok(()) => log::info!(
                "AMD NPU encoder ready after {:.0} s; it is used from the next recording (experimental)",
                started.elapsed().as_secs_f32()
            ),
            Err(error) => log::warn!("Preparing the AMD NPU encoder failed; staying on the CPU: {}", error),
        }
        COMPILING.store(false, Ordering::SeqCst);
    });
    if let Err(error) = spawned {
        log::warn!("Could not start the AMD NPU preparation: {}", error);
        COMPILING.store(false, Ordering::SeqCst);
    }
}

/// Download the graph if needed, compile it (filling AMD's cache), run it once, mark it ready.
fn prepare(encoder_path: &Path, cache_dir: &Path) -> Result<(), String> {
    if !verified(encoder_path) {
        download_encoder(encoder_path)?;
    }
    log::info!("Compiling the Parakeet encoder for the AMD NPU (one-time, may take 15-30 minutes)...");
    let mut session = session_builder(cache_dir)
        .and_then(|b| Ok(b.commit_from_file(encoder_path)?))
        .map_err(|e| e.to_string())?;
    super::accel::smoke_test(&mut session).map_err(|e| e.to_string())?;
    fs::write(cache_dir.join(READY_MARKER), cache_key()).map_err(|e| e.to_string())?;
    Ok(())
}

fn verified(path: &Path) -> bool {
    let Ok(mut file) = fs::File::open(path) else { return false };
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        match file.read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => hasher.update(&buffer[..n]),
            Err(_) => return false,
        }
    }
    format!("{:x}", hasher.finalize()) == ENCODER_SHA256
}

fn download_encoder(path: &Path) -> Result<(), String> {
    let url = std::env::var("MEETILY_AMD_ENCODER_URL").unwrap_or_else(|_| ENCODER_URL.to_string());
    log::info!("Downloading the AMD NPU encoder graph from {}", url);
    let mut response = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()
        .and_then(|c| c.get(&url).send())
        .and_then(|r| r.error_for_status())
        .map_err(|e| format!("download failed: {}", e))?;
    let partial = path.with_extension("onnx.part");
    let mut file = fs::File::create(&partial).map_err(|e| e.to_string())?;
    let mut hasher = Sha256::new();
    let mut received = 0u64;
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let n = response.read(&mut buffer).map_err(|e| format!("download failed: {}", e))?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
        file.write_all(&buffer[..n]).map_err(|e| e.to_string())?;
        received += n as u64;
    }
    drop(file);
    let digest = format!("{:x}", hasher.finalize());
    if received != ENCODER_BYTES || digest != ENCODER_SHA256 {
        let _ = fs::remove_file(&partial);
        return Err(format!("downloaded graph failed verification ({} bytes, sha256 {})", received, digest));
    }
    fs::rename(&partial, path).map_err(|e| e.to_string())
}
