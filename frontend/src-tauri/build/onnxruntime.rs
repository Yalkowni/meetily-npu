use sha2::{Digest, Sha256};
use std::{
    env,
    fs::{self, File},
    io::{Read, Write},
    path::Path,
    process,
};

#[cfg(windows)]
use std::os::windows::fs::MetadataExt;

const WINDOWS_X64_TARGET: &str = "x86_64-pc-windows-msvc";
const WINDOWS_ARM64_TARGET: &str = "aarch64-pc-windows-msvc";

pub(crate) struct Archive {
    pub(crate) url: &'static str,
    pub(crate) size: u64,
    pub(crate) sha256: &'static str,
    pub(crate) artifacts: &'static [Artifact],
}

pub(crate) struct Artifact {
    pub(crate) archive_path: &'static str,
    pub(crate) output_name: &'static str,
    pub(crate) size: u64,
    pub(crate) sha256: &'static str,
}

// The GitHub release asset for 1.22.0 is no longer published; the official NuGet package
// carries byte-identical DLLs (same sizes and SHA-256 as below).
const CPU_RUNTIME: &[Archive] = &[Archive {
    url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.22.0/microsoft.ml.onnxruntime.1.22.0.nupkg",
    size: 121_402_697,
    sha256: "d571e63a2329baacb713f441e65ad75284de354db6e1ac435fe4bebbb417986a",
    artifacts: &[
        Artifact {
            archive_path: "runtimes/win-x64/native/onnxruntime.dll",
            output_name: "onnxruntime.dll",
            size: 12_418_080,
            sha256: "579b636403983254346a5c1d80bd28f1519cd1e284cd204f8d4ff41f8d711559",
        },
        Artifact {
            archive_path: "runtimes/win-x64/native/onnxruntime_providers_shared.dll",
            output_name: "onnxruntime_providers_shared.dll",
            size: 22_064,
            sha256: "ba00ea1ef846c9b909c7854bc56c51051a20f9773b3e1153dda118d4b85d0b93",
        },
        Artifact {
            archive_path: "LICENSE",
            output_name: "onnxruntime-LICENSE.txt",
            size: 1_094,
            sha256: "c250d6278f0b47a6439fb7592b08b58a55eb9f535aa49a1db63211c3f982b674",
        },
    ],
}];

// `openvino` feature: ONNX Runtime with the OpenVINO execution provider (Intel NPU/GPU).
// The EP is ABI-bound to the OpenVINO release it was built against: onnxruntime-openvino
// 1.24.1 loads only with OpenVINO 2025.4.x (2025.3 and 2026.x fail with missing symbols),
// so both wheels are pinned together. Only the DLLs needed for the NPU and GPU devices are
// staged; the CPU plugin and non-ONNX frontends are left out.
const OPENVINO_RUNTIME: &[Archive] = &[
    Archive {
        url: "https://files.pythonhosted.org/packages/59/37/d301f2c68b19a9485ed5db3047e0fb52478f3e73eb08c7d2a7c61be7cc1c/onnxruntime_openvino-1.24.1-cp312-cp312-win_amd64.whl",
        size: 13_658_075,
        sha256: "f186335a9c9b255633275290da7521d3d4d14c7773fee3127bfa040234d3fa5a",
        artifacts: &[
            Artifact {
                archive_path: "onnxruntime/capi/onnxruntime.dll",
                output_name: "onnxruntime.dll",
                size: 16_161_648,
                sha256: "66e62f7bebf65b048ff1a93c40a73df93c36f93ce5bb085076de92b1a1e754fd",
            },
            Artifact {
                archive_path: "onnxruntime/capi/onnxruntime_providers_shared.dll",
                output_name: "onnxruntime_providers_shared.dll",
                size: 22_384,
                sha256: "5cb1ffe332a2bca0f3957d0a484394d505b0cfdc048daee7a8d0568f86c697d3",
            },
            Artifact {
                archive_path: "onnxruntime/capi/onnxruntime_providers_openvino.dll",
                output_name: "onnxruntime_providers_openvino.dll",
                size: 1_351_024,
                sha256: "85bddbff00fb464d3fe2669993845769d42a8c570ddd947d20ad1aebe4096ef1",
            },
            Artifact {
                archive_path: "onnxruntime/LICENSE",
                output_name: "onnxruntime-LICENSE.txt",
                size: 1_094,
                sha256: "c250d6278f0b47a6439fb7592b08b58a55eb9f535aa49a1db63211c3f982b674",
            },
            Artifact {
                archive_path: "onnxruntime/ThirdPartyNotices.txt",
                output_name: "onnxruntime-ThirdPartyNotices.txt",
                size: 331_175,
                sha256: "fb0af774b4d7cffc5b9d046f2aaeade2f37df2f80abf8033c95dfffcc77a8866",
            },
        ],
    },
    Archive {
        url: "https://files.pythonhosted.org/packages/64/c2/582bd6d01fc6588bfe35c0f363d294a54daa4587cafe30e932fa51420d04/openvino-2025.4.1-20426-cp312-cp312-win_amd64.whl",
        size: 41_791_284,
        sha256: "c50293d1463698012eaa526dcc83f841b85a3f4952eea4c9445c83e0346f8e80",
        artifacts: &[
            Artifact {
                archive_path: "openvino/libs/openvino.dll",
                output_name: "openvino.dll",
                size: 15_156_080,
                sha256: "28fc34988e653d3710a75c654be1a8a18f26c00c35809db3846ebe5083335082",
            },
            Artifact {
                archive_path: "openvino/libs/openvino_intel_npu_plugin.dll",
                output_name: "openvino_intel_npu_plugin.dll",
                size: 4_593_520,
                sha256: "d550e983c7f993c643a4908b6e41369ff57fe1ee0fbef9e227aab5e4dd4fa5a7",
            },
            Artifact {
                archive_path: "openvino/libs/openvino_intel_gpu_plugin.dll",
                output_name: "openvino_intel_gpu_plugin.dll",
                size: 32_447_856,
                sha256: "41da8f28ca387aca0c3198060c322f3affb9a4bf51773af6a07b526daf680f23",
            },
            Artifact {
                archive_path: "openvino/libs/openvino_onnx_frontend.dll",
                output_name: "openvino_onnx_frontend.dll",
                size: 4_309_872,
                sha256: "287080fd413711e645667f4a3a56172a639fd999dd10ca700ce4c2a82d1449b7",
            },
            Artifact {
                archive_path: "openvino/libs/tbb12.dll",
                output_name: "tbb12.dll",
                size: 192_880,
                sha256: "18866358d94d8657feabf3cd05e205904b6cee2da99a00a5e08f82eb7c41ad02",
            },
            Artifact {
                archive_path: "openvino-2025.4.1.dist-info/licenses/LICENSE",
                output_name: "openvino-LICENSE.txt",
                size: 11_357,
                sha256: "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
            },
            Artifact {
                archive_path: "openvino-2025.4.1.dist-info/licenses/licensing/runtime-third-party-programs.txt",
                output_name: "openvino-runtime-third-party-programs.txt",
                size: 98_131,
                sha256: "7a8dce1367db91f163881aac0476e6e565dd47a22601ce58f4dc883c78cdb8e5",
            },
            Artifact {
                archive_path: "openvino-2025.4.1.dist-info/licenses/licensing/onetbb_third-party-programs.txt",
                output_name: "openvino-onetbb-third-party-programs.txt",
                size: 46_979,
                sha256: "b10997cc50652ba6ab365e3bc43e13057681cd4a56533b46171529bd249749f3",
            },
            Artifact {
                archive_path: "openvino-2025.4.1.dist-info/licenses/licensing/onednn_third-party-programs.txt",
                output_name: "openvino-onednn-third-party-programs.txt",
                size: 28_475,
                sha256: "f1b16991dfe8488f3f5f07cccba575c31c91175a9f2c8d9e1569665f86e0b2f6",
            },
        ],
    },
];

// Windows ARM64 without the `qnn` feature: the same official 1.22.0 package as x64.
const CPU_RUNTIME_ARM64: &[Archive] = &[Archive {
    url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.22.0/microsoft.ml.onnxruntime.1.22.0.nupkg",
    size: 121_402_697,
    sha256: "d571e63a2329baacb713f441e65ad75284de354db6e1ac435fe4bebbb417986a",
    artifacts: &[
        Artifact {
            archive_path: "runtimes/win-arm64/native/onnxruntime.dll",
            output_name: "onnxruntime.dll",
            size: 12_679_728,
            sha256: "79281671a386ed1baab9dbdbb09fe55f99577011472e9526cf9d0b468bb6bcc7",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/onnxruntime_providers_shared.dll",
            output_name: "onnxruntime_providers_shared.dll",
            size: 21_048,
            sha256: "e80bf226d099fc040f4f18b5d65aa1ae33bcb3f5821f9570b866c4a64e410c83",
        },
        Artifact {
            archive_path: "LICENSE",
            output_name: "onnxruntime-LICENSE.txt",
            size: 1_094,
            sha256: "c250d6278f0b47a6439fb7592b08b58a55eb9f535aa49a1db63211c3f982b674",
        },
    ],
}];

// `qnn` feature (Windows ARM64): ONNX Runtime with the QNN execution provider (Qualcomm
// Hexagon NPU). The official package bundles the matching QNN SDK libraries (QNN 2.42.0
// for ORT 1.24.4); a compiled HTP context is tied to that SDK, so bump RUNTIME_TAG in
// src/parakeet_engine/qnn.rs together with this pin. Staged: the HTP backend, its graph
// compiler (QnnHtpPrepare, needed for the one-time on-device compile), QnnSystem (context
// binaries), and the stub/skel/catalog for Hexagon v73 (Snapdragon X Elite/Plus) and v81
// (Snapdragon X2). The QNN CPU/GPU backends are left out.
const QNN_RUNTIME: &[Archive] = &[Archive {
    url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.qnn/1.24.4/microsoft.ml.onnxruntime.qnn.1.24.4.nupkg",
    size: 96_584_324,
    sha256: "e4d6eabb9e503d4f3c78494fc9400f02509b2ee315d9f707644a174ece8da17f",
    artifacts: &[
        // Qualcomm's "AI Stack License" for the QNN libraries, shipped with the app (redistribution
        // is allowed only as part of an application, with its notices).
        Artifact {
            archive_path: "Qualcomm_LICENSE.pdf",
            output_name: "Qualcomm-AI-Stack-License.pdf",
            size: 147_577,
            sha256: "ec1dccfdcba5c6e64126e84199b8362bf4999107bfa567ebe831dbb4c461692b",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/onnxruntime.dll",
            output_name: "onnxruntime.dll",
            size: 31_656_984,
            sha256: "b9cd2d115383d964e9842f4e2ba54fa15acee01aa9b2cac5d384523b81328a58",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/onnxruntime_providers_shared.dll",
            output_name: "onnxruntime_providers_shared.dll",
            size: 41_504,
            sha256: "e6609e50306d9395dfae4f0c3e616bb8152da7211b0048dde4dd7f188690d358",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/onnxruntime_providers_qnn.dll",
            output_name: "onnxruntime_providers_qnn.dll",
            size: 5_099_592,
            sha256: "43029629bb3b35fe98d92fa32e8fcd9960510f3a64ff11e706101b57590734f0",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/QnnHtp.dll",
            output_name: "QnnHtp.dll",
            size: 4_564_672,
            sha256: "ba47c8b3830991099f4977a9bc0acb45df82a218306b9240ea5d4060f7d9262d",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/QnnHtpPrepare.dll",
            output_name: "QnnHtpPrepare.dll",
            size: 176_059_072,
            sha256: "54e4d0a48538c1701e458a4320fa4423634ad8fdd695f522d4f52f29061283bc",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/QnnSystem.dll",
            output_name: "QnnSystem.dll",
            size: 4_522_176,
            sha256: "6b5fab5dd874e6ec16978894161c4d40a32bdc9b876f6743d6ac09b098474976",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/QnnHtpV73Stub.dll",
            output_name: "QnnHtpV73Stub.dll",
            size: 1_021_120,
            sha256: "778828b7331a4eb7b120dbdff263a5bf03fc7691d9b6e9afd7efbfa3935cdb98",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/libQnnHtpV73Skel.so",
            output_name: "libQnnHtpV73Skel.so",
            size: 10_249_464,
            sha256: "b1f0c26b1722a220742802f57647ed70ce89f574f115e5789baa27a81b9def7a",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/libqnnhtpv73.cat",
            output_name: "libqnnhtpv73.cat",
            size: 12_216,
            sha256: "c42e151d507d4dfb383638638a5a94623742bda3db973e06f6c3039f5b12a166",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/QnnHtpV81Stub.dll",
            output_name: "QnnHtpV81Stub.dll",
            size: 1_021_120,
            sha256: "ab9994db8317cac4d0063d655b0220366fcb156e8facc7fc21a0a0b5da86812c",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/libQnnHtpV81Skel.so",
            output_name: "libQnnHtpV81Skel.so",
            size: 11_271_968,
            sha256: "a3e62af7044227804bc229437107cb54425e05f43d57cc26a876dd94d54a0cfc",
        },
        Artifact {
            archive_path: "runtimes/win-arm64/native/libqnnhtpv81.cat",
            output_name: "libqnnhtpv81.cat",
            size: 12_216,
            sha256: "8a676539af68eaf902f371829c5c5704c7d6de1fd3be7485a4bc32a41d0b605c",
        },
        Artifact {
            archive_path: "LICENSE",
            output_name: "onnxruntime-LICENSE.txt",
            size: 1_094,
            sha256: "c250d6278f0b47a6439fb7592b08b58a55eb9f535aa49a1db63211c3f982b674",
        },
        Artifact {
            archive_path: "ThirdPartyNotices.txt",
            output_name: "onnxruntime-ThirdPartyNotices.txt",
            size: 331_175,
            sha256: "fb0af774b4d7cffc5b9d046f2aaeade2f37df2f80abf8033c95dfffcc77a8866",
        },
        Artifact {
            archive_path: "Qualcomm_LICENSE.pdf",
            output_name: "Qualcomm-QNN-LICENSE.pdf",
            size: 147_577,
            sha256: "ec1dccfdcba5c6e64126e84199b8362bf4999107bfa567ebe831dbb4c461692b",
        },
    ],
}];

/// The runtime for this target and feature set. Each target has its own CPU runtime and
/// at most one accelerator runtime: OpenVINO for x64, QNN for ARM64.
fn selected_runtime() -> Result<&'static [Archive], String> {
    let target = env::var("TARGET").expect("TARGET environment variable not set");
    let openvino = env::var_os("CARGO_FEATURE_OPENVINO").is_some();
    let qnn = env::var_os("CARGO_FEATURE_QNN").is_some();
    match target.as_str() {
        WINDOWS_X64_TARGET if qnn => Err(format!(
            "the `qnn` feature needs {WINDOWS_ARM64_TARGET} (Snapdragon); got {target}"
        )),
        WINDOWS_X64_TARGET if openvino => Ok(OPENVINO_RUNTIME),
        WINDOWS_X64_TARGET => Ok(CPU_RUNTIME),
        WINDOWS_ARM64_TARGET if openvino => Err(format!(
            "the `openvino` feature needs {WINDOWS_X64_TARGET} (Intel); got {target}"
        )),
        WINDOWS_ARM64_TARGET if qnn => Ok(QNN_RUNTIME),
        WINDOWS_ARM64_TARGET => Ok(CPU_RUNTIME_ARM64),
        _ => Err(format!(
            "ONNX Runtime is bundled only for {WINDOWS_X64_TARGET} and {WINDOWS_ARM64_TARGET}; got {target}"
        )),
    }
}

fn artifacts(runtime: &'static [Archive]) -> impl Iterator<Item = &'static Artifact> {
    runtime.iter().flat_map(|archive| archive.artifacts.iter())
}

pub fn ensure_onnxruntime_runtime() {
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    println!("cargo:rerun-if-changed=binaries/onnxruntime");

    let target = env::var("TARGET").expect("TARGET environment variable not set");
    let runtime = selected_runtime().unwrap_or_else(|error| panic!("{error}"));

    let manifest_dir =
        env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR environment variable not set");
    let destination = Path::new(&manifest_dir)
        .join("binaries")
        .join("onnxruntime");

    match verify_staged_runtime(runtime, &destination) {
        Ok(()) => {
            println!(
                "cargo:warning=Using verified bundled ONNX Runtime from {}",
                destination.display()
            );
            return;
        }
        Err(verification_error) => match fs::symlink_metadata(&destination) {
            Ok(metadata) if is_link_or_reparse_point(&metadata) => {
                panic!(
                    "Refusing to replace linked or reparse-point ONNX Runtime stage at {}: {verification_error}",
                    destination.display()
                );
            }
            Ok(metadata) if metadata.is_dir() => {
                println!(
                    "cargo:warning=Replacing invalid bundled ONNX Runtime: {verification_error}"
                );
                fs::remove_dir_all(&destination).unwrap_or_else(|remove_error| {
                    panic!(
                        "Failed to remove invalid ONNX Runtime directory at {}: {remove_error}",
                        destination.display()
                    )
                });
            }
            Ok(metadata) if metadata.is_file() => {
                println!(
                    "cargo:warning=Replacing invalid bundled ONNX Runtime: {verification_error}"
                );
                fs::remove_file(&destination).unwrap_or_else(|remove_error| {
                    panic!(
                        "Failed to remove invalid ONNX Runtime file at {}: {remove_error}",
                        destination.display()
                    )
                });
            }
            Ok(_) => {
                panic!(
                    "Refusing to replace special ONNX Runtime stage at {}: {verification_error}",
                    destination.display()
                );
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                panic!(
                    "Failed to inspect invalid ONNX Runtime stage at {}: {error}",
                    destination.display()
                );
            }
        },
    }

    fs::create_dir_all(
        destination
            .parent()
            .expect("ONNX Runtime destination has no parent"),
    )
    .expect("Failed to create ONNX Runtime binaries directory");

    let temporary_archive = env::temp_dir().join(format!(
        "meetily-onnxruntime-{}-{}.zip",
        process::id(),
        target
    ));
    let temporary_destination =
        destination.with_file_name(format!(".onnxruntime-{}-{}", process::id(), target));
    let _ = fs::remove_file(&temporary_archive);
    let _ = fs::remove_dir_all(&temporary_destination);

    let result = runtime
        .iter()
        .try_for_each(|archive| stage_archive(archive, &temporary_archive, &temporary_destination));
    let _ = fs::remove_file(&temporary_archive);

    if let Err(error) = result {
        let _ = fs::remove_dir_all(&temporary_destination);
        panic!("Failed to stage bundled ONNX Runtime: {error}");
    }

    fs::rename(&temporary_destination, &destination).unwrap_or_else(|error| {
        let _ = fs::remove_dir_all(&temporary_destination);
        panic!(
            "Failed to finalize bundled ONNX Runtime at {}: {error}",
            destination.display()
        );
    });

    verify_staged_runtime(runtime, &destination).unwrap_or_else(|error| {
        panic!("Bundled ONNX Runtime verification failed after staging: {error}")
    });
    println!(
        "cargo:warning=Bundled verified ONNX Runtime at {}",
        destination.display()
    );
}

pub(crate) fn stage_archive(archive: &Archive, archive_path: &Path, destination: &Path) -> Result<(), String> {
    download_archive(archive, archive_path)?;
    verify_file(archive_path, archive.url, archive.size, archive.sha256)?;

    fs::create_dir_all(destination)
        .map_err(|error| format!("failed to create {}: {error}", destination.display()))?;

    let archive_file = File::open(archive_path)
        .map_err(|error| format!("failed to open {}: {error}", archive_path.display()))?;
    let mut zip = zip::ZipArchive::new(archive_file)
        .map_err(|error| format!("failed to read ONNX Runtime archive: {error}"))?;

    for artifact in archive.artifacts {
        let mut source = zip.by_name(artifact.archive_path).map_err(|error| {
            format!(
                "missing {} in ONNX Runtime archive: {error}",
                artifact.archive_path
            )
        })?;
        let output = destination.join(artifact.output_name);
        if let Some(parent) = output.parent() {
            fs::create_dir_all(parent).map_err(|error| format!("failed to create {}: {error}", parent.display()))?;
        }
        let mut file = File::create(&output)
            .map_err(|error| format!("failed to create {}: {error}", output.display()))?;
        std::io::copy(&mut source, &mut file)
            .map_err(|error| format!("failed to extract {}: {error}", artifact.archive_path))?;
        verify_file(
            &output,
            artifact.output_name,
            artifact.size,
            artifact.sha256,
        )?;
    }

    Ok(())
}

fn download_archive(archive: &Archive, destination: &Path) -> Result<(), String> {
    let client = reqwest::blocking::Client::builder()
        .timeout(std::time::Duration::from_secs(600))
        .build()
        .map_err(|error| format!("failed to create download client: {error}"))?;
    let mut response = client
        .get(archive.url)
        .send()
        .map_err(|error| format!("failed to download ONNX Runtime: {error}"))?
        .error_for_status()
        .map_err(|error| format!("ONNX Runtime download failed: {error}"))?;
    let mut file = File::create(destination)
        .map_err(|error| format!("failed to create {}: {error}", destination.display()))?;
    copy_exact(&mut response, &mut file, archive.size)
}

fn copy_exact<R: Read, W: Write>(
    source: &mut R,
    destination: &mut W,
    expected_size: u64,
) -> Result<(), String> {
    let copied = std::io::copy(
        &mut source.by_ref().take(expected_size),
        destination,
    )
    .map_err(|error| format!("failed to copy ONNX Runtime download: {error}"))?;
    if copied != expected_size {
        return Err(format!(
            "downloaded ONNX Runtime archive has size {copied}, expected {expected_size}"
        ));
    }

    let mut probe = [0_u8; 1];
    if source
        .read(&mut probe)
        .map_err(|error| format!("failed to copy ONNX Runtime download: {error}"))?
        != 0
    {
        return Err(format!(
            "downloaded ONNX Runtime archive exceeds expected size {expected_size}"
        ));
    }

    Ok(())
}

fn is_link_or_reparse_point(metadata: &fs::Metadata) -> bool {
    if metadata.file_type().is_symlink() {
        return true;
    }

    #[cfg(windows)]
    {
        return metadata.file_attributes() & 0x0000_0400 != 0;
    }

    #[cfg(not(windows))]
    false
}

fn verify_staged_runtime(runtime: &'static [Archive], destination: &Path) -> Result<(), String> {
    let metadata = fs::symlink_metadata(destination)
        .map_err(|error| format!("failed to inspect runtime stage: {error}"))?;
    if is_link_or_reparse_point(&metadata) {
        return Err("runtime stage is a link or reparse point".to_string());
    }
    if !metadata.file_type().is_dir() {
        return Err("runtime stage is not a directory".to_string());
    }

    let entries = fs::read_dir(destination)
        .map_err(|error| format!("failed to enumerate runtime stage: {error}"))?;
    for entry in entries {
        let entry =
            entry.map_err(|error| format!("failed to enumerate runtime stage entry: {error}"))?;
        let entry_metadata = fs::symlink_metadata(entry.path()).map_err(|error| {
            format!(
                "failed to inspect runtime stage entry {}: {error}",
                entry.path().display()
            )
        })?;
        if is_link_or_reparse_point(&entry_metadata) {
            return Err(format!(
                "runtime stage entry {} is a link or reparse point",
                entry.path().display()
            ));
        }
        if !entry_metadata.file_type().is_file() {
            return Err(format!(
                "runtime stage entry {} is not a regular file",
                entry.path().display()
            ));
        }

        let name = entry.file_name();
        if !artifacts(runtime).any(|artifact| name.as_os_str() == artifact.output_name)
        {
            return Err(format!(
                "runtime stage contains undeclared entry {}",
                entry.path().display()
            ));
        }
    }

    for artifact in artifacts(runtime) {
        verify_file(
            &destination.join(artifact.output_name),
            artifact.output_name,
            artifact.size,
            artifact.sha256,
        )?;
    }
    Ok(())
}

pub(crate) fn verify_file(
    path: &Path,
    name: &str,
    expected_size: u64,
    expected_sha256: &str,
) -> Result<(), String> {
    let metadata =
        fs::metadata(path).map_err(|error| format!("failed to inspect {name}: {error}"))?;
    if metadata.len() != expected_size {
        return Err(format!(
            "{name} has size {}, expected {expected_size}",
            metadata.len()
        ));
    }

    let mut file = File::open(path).map_err(|error| format!("failed to open {name}: {error}"))?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 64 * 1024];
    loop {
        let read = file
            .read(&mut buffer)
            .map_err(|error| format!("failed to hash {name}: {error}"))?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }

    let actual_sha256 = format!("{:x}", hasher.finalize());
    if actual_sha256 != expected_sha256 {
        return Err(format!(
            "{name} has SHA-256 {actual_sha256}, expected {expected_sha256}"
        ));
    }

    Ok(())
}
