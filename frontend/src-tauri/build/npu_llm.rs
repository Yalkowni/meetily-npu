// NPU summary helper runtimes (staged into binaries/npu-llm, bundled as the npu-llm folder).
//
// `openvino` feature: OpenVINO GenAI 2026.5 runtime for the NPU summary helper
// (`npu-llm-helper`, built from the workspace crate of that name and copied into the same folder
// by `scripts/build-npu-llm-helper.ps1`).
//
// It lives in its own resource folder, `npu-llm/`, because the speech engine's ONNX Runtime
// OpenVINO EP next to the main executable is ABI-bound to OpenVINO 2025.4.1. The helper loads
// these DLLs with LOAD_WITH_ALTERED_SEARCH_PATH, so the two OpenVINO versions never mix.
//
// Only what an NPU LLM pipeline needs is staged (~186 MB): the GenAI C/C++ libraries, OpenVINO
// core, the IR and GGUF frontends, tokenizers, TBB, the NPU plugin with its own compiler, and
// the CPU plugin (the tokenizer models always run on the CPU). The plugin's compiler is
// required: without it the NPU plugin falls back to the driver's built-in compiler, whose graph
// for Qwen3 1.7B ran ~40x slower (308 s instead of 8 s per summary on a Core Ultra 9 386H).

use super::onnxruntime::{stage_archive, verify_file, Archive, Artifact};
use std::{env, fs, path::Path, process};


macro_rules! artifact {
    ($path:literal, $name:literal, $size:literal, $sha:literal) => {
        Artifact {
            archive_path: concat!("openvino_genai_windows_2026.5.0.0_x86_64/", $path),
            output_name: $name,
            size: $size,
            sha256: $sha,
        }
    };
}

const GENAI_RUNTIME: &[Archive] = &[Archive {
    url: "https://storage.openvinotoolkit.org/repositories/openvino_genai/packages/2026.5/windows/openvino_genai_windows_2026.5.0.0_x86_64.zip",
    size: 263_333_673,
    sha256: "08315b3a2d94b2aa32a9d8bbf9e06cc2f745c87b01e2155878f790f2c2881514",
    artifacts: &[
        artifact!("runtime/bin/intel64/Release/openvino_genai_c.dll", "openvino_genai_c.dll", 211_728, "67df79dd0c8191bae3a968aec5d64de8fe6b9a1a87c39acfcfd45b57a4fe83e9"),
        artifact!("runtime/bin/intel64/Release/openvino_c.dll", "openvino_c.dll", 234_248, "c43bb6fa240b240e1ae293cb114592e165216b8fe5196ac380c11ff21947b639"),
        artifact!("runtime/bin/intel64/Release/openvino_genai.dll", "openvino_genai.dll", 8_776_464, "961127e7b9d1d5e5359843432a83d9713fd27c58d3f4830d3e64353a75810dc6"),
        artifact!("runtime/bin/intel64/Release/openvino_gguf_frontend.dll", "openvino_gguf_frontend.dll", 2_728_720, "9099947225162b2a5dc3fc8885fa85cff3ad94dd747711bf33ad3fd9a2c88053"),
        artifact!("runtime/bin/intel64/Release/openvino.dll", "openvino.dll", 16_975_624, "42d47ad41020dab7cff4193693087ecc1dcd5e3f59e31cf2628223d87e275f35"),
        artifact!("runtime/bin/intel64/Release/openvino_tokenizers.dll", "openvino_tokenizers.dll", 3_493_136, "feee3966f39d1c123867e7160af4c2dd75cdebbde8f5e7477cfca086d476663d"),
        artifact!("runtime/bin/intel64/Release/openvino_ir_frontend.dll", "openvino_ir_frontend.dll", 508_688, "249ffc1e8580cd155cba951cd7ff7ca67c812c77a80fb0c7906a601b1a70e8a1"),
        artifact!("runtime/bin/intel64/Release/openvino_intel_npu_plugin.dll", "openvino_intel_npu_plugin.dll", 8_748_304, "947de71398b9e4216a4e95b87a45cc65f4a90a452e0bd46dc2fea43aedc0e3fd"),
        artifact!("runtime/bin/intel64/Release/openvino_intel_npu_compiler.dll", "openvino_intel_npu_compiler.dll", 100_582_664, "37c07a47e877c74fdf6b6f173e989fefb6b49b0bd1ca66eaacd2efad17041268"),
        artifact!("runtime/bin/intel64/Release/openvino_intel_npu_compiler_loader.dll", "openvino_intel_npu_compiler_loader.dll", 576_784, "854df3d1ba8fcf1bd5d2f04298b93f8ef6d62545d127c3eab49e7451d2c7aa59"),
        artifact!("runtime/bin/intel64/Release/openvino_intel_npu_vm_runtime.dll", "openvino_intel_npu_vm_runtime.dll", 561_928, "a79b794c73d66311ce7888c8ac7da63720f5e3978d647c04ecbfbd3893acb9bf"),
        artifact!("runtime/bin/intel64/Release/openvino_intel_cpu_plugin.dll", "openvino_intel_cpu_plugin.dll", 46_911_240, "99951db0eb9ae1177313a557c8f4f0435fc8bd5e666c92db5eab42eb416ca01b"),
        artifact!("runtime/3rdparty/tbb/bin/tbb12.dll", "tbb12.dll", 337_160, "6f3bfbd21b5893310c9221cca65cd4aad531f0d20b44f406300f4b9b1b2239a1"),
        artifact!("docs/licensing/LICENSE-GENAI", "openvino-genai-LICENSE.txt", 11_357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
        artifact!("docs/licensing/runtime-third-party-programs.txt", "openvino-genai-third-party-programs.txt", 118_919, "21ccba6916a7f99278d7b111ce2ce448377750362341f638e24fc336aaf85806"),
        artifact!("docs/licensing/onetbb_third-party-programs.txt", "openvino-genai-onetbb-third-party-programs.txt", 46_979, "b10997cc50652ba6ab365e3bc43e13057681cd4a56533b46171529bd249749f3"),
    ],
}];

// `qnn` feature (Snapdragon X, aarch64-pc-windows-msvc): ONNX Runtime GenAI for QNN. It runs on
// the ONNX Runtime 1.24.4 QNN build the speech engine already bundles next to the main exe, which
// is exactly what GenAI-QNN 0.13.1 is built against, so only the GenAI library itself is staged.
const GENAI_QNN_RUNTIME: &[Archive] = &[Archive {
    url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntimegenai.qnn/0.13.1/microsoft.ml.onnxruntimegenai.qnn.0.13.1.nupkg",
    size: 2_353_463,
    sha256: "4662f68b51ea96da94536d40288ad3a89122225329c28fc19d33d2a660b43ad1",
    artifacts: &[
        Artifact {
            archive_path: "runtimes/win-arm64/native/onnxruntime-genai.dll",
            output_name: "onnxruntime-genai.dll",
            size: 5_809_224,
            sha256: "ee2f589014e90ed185624e1fa8dfca5685acfbfb2a7bd0a38cacba1828f5f40a",
        },
        Artifact {
            archive_path: "LICENSE",
            output_name: "onnxruntime-genai-LICENSE.txt",
            size: 1_162,
            sha256: "9906940f61b1f0b533fa7d99baf55178b2808fbe113ea51dfbfad8572ccd5f2b",
        },
    ],
}];

const PLACEHOLDER: &str = "README.txt";

/// Stage `binaries/npu-llm` for the NPU summary helper. Without the `openvino` or `qnn` feature
/// the folder only holds a README, so the resource mapping in tauri.windows.conf.json stays valid.
pub fn ensure_npu_llm_runtime() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    println!("cargo:rerun-if-changed=binaries/npu-llm");
    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR not set");
    let destination = Path::new(&manifest_dir).join("binaries").join("npu-llm");
    fs::create_dir_all(&destination).expect("Failed to create binaries/npu-llm");

    let (runtime, name) = if env::var_os("CARGO_FEATURE_OPENVINO").is_some() {
        (GENAI_RUNTIME, "OpenVINO GenAI")
    } else if env::var_os("CARGO_FEATURE_QNN").is_some() {
        (GENAI_QNN_RUNTIME, "ONNX Runtime GenAI (QNN)")
    } else {
        let _ = fs::write(
            destination.join(PLACEHOLDER),
            "The NPU summary runtime is included only in builds with the `openvino` or `qnn` feature.\n",
        );
        return;
    };
    let _ = fs::remove_file(destination.join(PLACEHOLDER));

    let missing_or_bad = runtime[0].artifacts.iter().any(|artifact| {
        verify_file(&destination.join(artifact.output_name), artifact.output_name, artifact.size, artifact.sha256).is_err()
    });
    if missing_or_bad {
        let archive_path = env::temp_dir().join(format!("meetily-npu-llm-{}.zip", process::id()));
        let result = stage_archive(&runtime[0], &archive_path, &destination);
        let _ = fs::remove_file(&archive_path);
        if let Err(error) = result {
            panic!("Failed to stage the {name} runtime: {error}");
        }
        println!("cargo:warning=Bundled verified {name} runtime at {}", destination.display());
    }
    if !destination.join("npu-llm-helper.exe").exists() {
        println!(
            "cargo:warning=binaries/npu-llm/npu-llm-helper.exe is missing; run frontend/scripts/build-npu-llm-helper.ps1 (the NPU summary model will not work without it)"
        );
    }
}
