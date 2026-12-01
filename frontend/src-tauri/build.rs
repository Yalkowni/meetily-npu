#[path = "build/ffmpeg.rs"]
mod ffmpeg;
#[path = "build/onnxruntime.rs"]
mod onnxruntime;
#[path = "build/ov_genai.rs"]
mod ov_genai;

fn main() {
    emit_parakeet_backend_cfgs();

    // GPU Acceleration Detection and Build Guidance
    detect_and_report_gpu_capabilities();

    #[cfg(target_os = "macos")]
    {
        println!("cargo:rustc-link-lib=framework=AVFoundation");
        println!("cargo:rustc-link-lib=framework=Cocoa");
        println!("cargo:rustc-link-lib=framework=Foundation");

        // Let the enhanced_macos crate handle its own Swift compilation
        // The swift-rs crate build will be handled in the enhanced_macos crate's build.rs
    }

    // Download and bundle FFmpeg binary at build-time to eliminate runtime download delays
    ffmpeg::ensure_ffmpeg_binary();
    onnxruntime::ensure_onnxruntime_runtime();
    ov_genai::ensure_ov_genai_runtime();

    tauri_build::build()
}

/// Parakeet encoder accelerator backend, as cfgs for the crate:
/// - `parakeet_openvino`: Windows with the `openvino` feature (Intel NPU/GPU).
/// - `parakeet_qnn`: Windows ARM64 with the `qnn` feature (Snapdragon Hexagon NPU).
/// - `parakeet_accel`: either of them.
///
/// MEETILY_QNN_TYPECHECK=1 also sets `parakeet_qnn` on x64 (without the `qnn` feature, so
/// the x64 CPU runtime is still bundled). It only exists so the QNN code can be
/// type-checked on machines without the MSVC ARM64 toolchain; such a build cannot use QNN.
fn emit_parakeet_backend_cfgs() {
    println!("cargo:rustc-check-cfg=cfg(parakeet_openvino)");
    println!("cargo:rustc-check-cfg=cfg(parakeet_qnn)");
    println!("cargo:rustc-check-cfg=cfg(parakeet_accel)");
    println!("cargo:rerun-if-env-changed=MEETILY_QNN_TYPECHECK");

    let env = |name: &str| std::env::var(name).unwrap_or_default();
    let windows = env("CARGO_CFG_TARGET_OS") == "windows";
    let openvino = windows && std::env::var_os("CARGO_FEATURE_OPENVINO").is_some();
    let qnn_feature = windows && std::env::var_os("CARGO_FEATURE_QNN").is_some();
    let qnn = (qnn_feature && env("CARGO_CFG_TARGET_ARCH") == "aarch64")
        || (windows && env("MEETILY_QNN_TYPECHECK") == "1");

    if openvino && qnn {
        panic!("The `openvino` and `qnn` features are mutually exclusive");
    }
    if openvino {
        println!("cargo:rustc-cfg=parakeet_openvino");
    }
    if qnn {
        println!("cargo:rustc-cfg=parakeet_qnn");
    }
    if openvino || qnn {
        println!("cargo:rustc-cfg=parakeet_accel");
    }
}

/// Detects GPU acceleration capabilities and provides build guidance
fn detect_and_report_gpu_capabilities() {
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();

    println!("cargo:warning=🚀 Building Meetily for: {}", target_os);

    match target_os.as_str() {
        "macos" => {
            println!("cargo:warning=✅ macOS: Metal GPU acceleration ENABLED by default");
            #[cfg(feature = "coreml")]
            println!("cargo:warning=✅ CoreML acceleration ENABLED");
        }
        "windows" => {
            if cfg!(feature = "cuda") {
                println!("cargo:warning=✅ Windows: CUDA GPU acceleration ENABLED");
            } else if cfg!(feature = "vulkan") {
                println!("cargo:warning=✅ Windows: Vulkan GPU acceleration ENABLED");
            } else if cfg!(feature = "openblas") {
                println!("cargo:warning=✅ Windows: OpenBLAS CPU optimization ENABLED");
            } else {
                println!("cargo:warning=⚠️  Windows: Using CPU-only mode (no GPU or BLAS acceleration)");
                println!("cargo:warning=💡 For NVIDIA GPU: cargo build --release --features cuda");
                println!("cargo:warning=💡 For AMD/Intel GPU: cargo build --release --features vulkan");
                println!("cargo:warning=💡 For CPU optimization: cargo build --release --features openblas");

                // Try to detect NVIDIA GPU
                if which::which("nvidia-smi").is_ok() {
                    println!("cargo:warning=🎯 NVIDIA GPU detected! Consider rebuilding with --features cuda");
                }
            }
        }
        "linux" => {
            if cfg!(feature = "cuda") {
                println!("cargo:warning=✅ Linux: CUDA GPU acceleration ENABLED");
            } else if cfg!(feature = "vulkan") {
                println!("cargo:warning=✅ Linux: Vulkan GPU acceleration ENABLED");
            } else if cfg!(feature = "hipblas") {
                println!("cargo:warning=✅ Linux: AMD ROCm (HIP) acceleration ENABLED");
            } else if cfg!(feature = "openblas") {
                println!("cargo:warning=✅ Linux: OpenBLAS CPU optimization ENABLED");
            } else {
                println!("cargo:warning=⚠️  Linux: Using CPU-only mode (no GPU or BLAS acceleration)");
                println!("cargo:warning=💡 For NVIDIA GPU: cargo build --release --features cuda");
                println!("cargo:warning=💡 For AMD GPU: cargo build --release --features hipblas");
                println!("cargo:warning=💡 For other GPUs: cargo build --release --features vulkan");
                println!("cargo:warning=💡 For CPU optimization: cargo build --release --features openblas");

                // Try to detect NVIDIA GPU
                if which::which("nvidia-smi").is_ok() {
                    println!("cargo:warning=🎯 NVIDIA GPU detected! Consider rebuilding with --features cuda");
                }

                // Try to detect AMD GPU
                if which::which("rocm-smi").is_ok() {
                    println!("cargo:warning=🎯 AMD GPU detected! Consider rebuilding with --features hipblas");
                }
            }
        }
        _ => {
            println!("cargo:warning=ℹ️  Unknown platform: {}", target_os);
        }
    }

    // Performance guidance
    if !cfg!(feature = "cuda") && !cfg!(feature = "vulkan") && !cfg!(feature = "hipblas") && !cfg!(feature = "openblas") && target_os != "macos" {
        println!("cargo:warning=📊 Performance: CPU-only builds are significantly slower than GPU/BLAS builds");
        println!("cargo:warning=📚 See README.md for GPU/BLAS setup instructions");
    }
}
