# Parakeet on the NPU (Intel Core Ultra, Snapdragon X)

Meetily can run the Parakeet speech-recognition encoder, which is about 95% of the work, on the
laptop's neural processing unit (NPU) instead of the CPU. A meeting transcribes 15–45× faster
while the CPU stays almost idle. Accuracy is the same as the CPU. If anything is missing, the
app falls back to the GPU and then the CPU on its own.

| | Status |
|---|---|
| Intel Core Ultra (Meteor Lake, Lunar Lake, Arrow Lake, Panther Lake) | Working: OpenVINO execution provider, `--features openvino` |
| Snapdragon X Elite / X Plus (2024, Hexagon HTP v73) | Encoder verified on an X Elite (X1E80100); QNN execution provider, `--features qnn` (separate branch) |
| Snapdragon X2 (HTP v81) | Expected to work (the bundled QNN SDK ships the V81 libraries); not tested |
| Other machines | Unchanged: CPU path exactly as before |

## Why

Meetily's default Parakeet path runs the int8 encoder on every CPU core. On a 7-minute meeting
on a Core Ultra 9 386H, live transcription used **2,052 CPU-seconds**. That is about 5 cores
busy for the whole meeting: fans spin up, battery drains, and the PC slows down during a
call. The NPU exists for exactly this sustained, low-power inference.

## Results

### Intel Core Ultra 9 386H (Panther Lake), NPU driver 32.0.100.5600

ONNX Runtime 1.24.1 with OpenVINO 2025.4.1. All runs use the same Rust code path as the app
(`parakeet_device_benchmark`).

**7.2-minute meeting recording**

| Mode | Device | Speed | CPU time | WER |
|---|---|---|---|---|
| Live (500 ms VAD) | stock CPU (int8) | 2.6× realtime | 2,052 CPU-s | 3.19% |
| Live | **NPU (FP16)** | **45–53× realtime** | **2.2–2.6 CPU-s** | **2.06%** |
| Import (25 s segments) | stock CPU (int8) | 3.6× | 1,754 CPU-s | 3.49% |
| Import | **NPU** | **119×** | **1.4 CPU-s** | **2.06%** |

**LibriSpeech test-clean, 200 utterances (WER)**: CPU int8 1.63%, CPU FP32 1.70%, NPU
1.67%. The NPU matches the FP32 CPU model; the int8-vs-FP32 difference is within noise.

**Fallback**: with the NPU plugin removed, the encoder ran on the Intel GPU (31.7× realtime).
With no accelerators, it ran on the CPU and logged why. The transcript was correct in both
cases.

**Start-up**: the first use compiles the encoder for the NPU (76–190 s, once per model and
driver). After that it loads from an EP-context cache in under 1 s.

### Snapdragon X Elite (X1E80100), Hexagon NPU driver 30.0.219

ONNX Runtime 1.24.4 with the QNN execution provider (QNN SDK 2.42.0), FP32 encoder compiled
with FP16 precision:

| | Hexagon NPU | Oryon CPU (FP32) |
|---|---|---|
| One 29.9 s window | **250 ms** (120× realtime) | 6,109 ms |
| CPU time for that window | **17 ms** | 18,984 ms |
| Output vs CPU | cosine 0.99998, identical transcript | |
| First compile / cached load | 249 s / 1.9 s | |

The one-time compile briefly used all 16 GB of RAM on this laptop.

The app's own Rust code on the same 7.2-minute meeting:

| Mode | Device | Speed | CPU time |
|---|---|---|---|
| Live | Hexagon NPU | 23.5× realtime | **1.95 CPU-s** |
| Live | Oryon CPU, int8 (stock) | 27.1× | 46 CPU-s |
| Live | Oryon CPU, FP32 | 15.3× | 101 CPU-s |
| Import | **Hexagon NPU** | **64.7×** | **1.41 CPU-s** |
| Import | Oryon CPU, int8 (stock) | 25.2× | 52 CPU-s |

The cached NPU model loads in 1.9 s; the first run's compile took 242 s. In live mode the
Snapdragon's fast CPU cores keep up with the NPU on wall-clock time, but they use about 24× more
CPU, which means battery and heat.

Building natively on ARM64 needed these build-environment additions:
- Visual Studio's ARM64 `clang` on PATH (used by `ring`).
- Visual Studio's `cmake` on PATH (used by whisper.cpp).
- With Rust 1.100's build-dir layout, `ort-sys` copies DLLs into `target\release\build\examples`
  and `\deps`. Create those folders first.

## Meeting summaries on the NPU (Intel)

The built-in summarizer can also run on the NPU: **"Qwen3 1.7B on NPU"** in the built-in
model list, in `openvino` builds only.

| | 7-min meeting (1.2k tokens) | ~50-min meeting (7k tokens) |
|---|---|---|
| Time to first word | 1.1 s | 4.5 s |
| Writing speed | 43 tokens/s | 32 tokens/s |
| Whole summary | **~8 s** | **~14 s** |
| CPU time | **2.3 CPU-s** | 4.5 CPU-s |

**Model bake-off** on a product-meeting transcript with planted decisions, owners and deadlines:

| Model / device | Size | Time | CPU | Quality |
|---|---|---|---|---|
| **Qwen3 1.7B, NPU, INT4 sym g128** | **1.0 GB** | **7.8 s** | **2.3 s** | Best: every decision, owner and deadline |
| Phi-3.5-mini, NPU (Intel's `-cw` build) | 2.0 GB | 26 s | 7.3 s | Good, a few wrong details |
| Qwen3 1.7B, Arc GPU | 1.2 GB | 8.8 s | 9.0 s | Good |
| Qwen3 1.7B, CPU | 1.2 GB | 19 s | 65 s | Good |
| Qwen3 1.7B, NPU, INT4 channel-wise | 1.0 GB | n/a | n/a | Repetition loop |

**How it works**

- **A separate helper process.** `ov-llm-helper` speaks the existing `llama-helper` protocol,
  so prompts, templates and chunking are unchanged. It drives OpenVINO GenAI's
  `LLMPipeline` through its C API. Order of devices: NPU → GPU → CPU (CPU: 11–22 s per
  summary).
- **Its own OpenVINO.** The helper and its OpenVINO GenAI 2026.5 runtime live in their own
  `ov-genai\` folder, because the speech engine needs OpenVINO 2025.4.1 next to the main
  executable.
- **One download file.** The model ships as a single `.ovnpu.tar` so Meetily's existing
  downloader works. The helper unpacks it on first use.

**Findings**

- **The 4-bit format matters.** NPUs reject the usual group-wise asymmetric INT4. Intel's
  NPU-ready channel-wise builds compile, but a 1.7B model loses too much accuracy that way
  and loops. Symmetric INT4 with group size 128 (`optimum-cli export openvino --weight-format
  int4 --sym --group-size 128`) compiles on the NPU and was the most accurate option.
- **Ship OpenVINO's NPU compiler.** Without `openvino_intel_npu_compiler.dll` the plugin falls
  back to the compiler in the NPU driver. Its graph for this model ran 40× slower: 308 s
  instead of 8 s per summary.
- **Use fixed sizes.** NPU graphs have fixed shapes: 8,192 prompt tokens + 1,024 response
  tokens. Meetily chunks transcripts at 6,144 tokens to stay inside that.
- **Leave the chat template out of the tokenizer.** Meetily formats prompts itself, and
  GenAI's C API can't switch template application off.
- **Qwen3 thinking.** The model is used in non-thinking mode (an empty `<think>` block in the
  template).

## AMD Ryzen AI (experimental, NOT tested on AMD hardware)

Written without a Ryzen AI laptop; see the README for what was and was not verified. Design:

- **Runtime choice (x64 build, one installer for Intel and AMD).** `npu_platform.rs` classifies
  the processor ("AMD Ryzen AI ..." = XDNA 2). On such a laptop with AMD Ryzen AI Software
  installed (`%RYZEN_AI_INSTALLATION_PATH%\deployment`, or `MEETILY_RYZENAI_DIR`), the app loads
  AMD's `onnxruntime.dll` instead of the bundled one, because AMD's VitisAI provider only works
  with AMD's ONNX Runtime build. It first loads the DLL and checks for ONNX Runtime API 22 (the
  `ort` crate's requirement); otherwise it keeps the bundled runtime. `MEETILY_AMD_NPU=0`
  disables this.
- **Speech (`parakeet_engine/vitis.rs`).** It follows AMD's Parakeet-TDT demo
  (RyzenAI-SW/Demos/ASR/Parakeet-TDT; AMD reports 26-43x realtime on Strix):
  - **Model:** the same FP32 encoder, with the 24 depthwise-conv `Pad` ops folded into their
    `Conv` and the input fixed to `[1, 128, 2992]`. That is a 41.8 MB graph file
    (`encoder-model.amd-npu.onnx`, sha256 `64d4f6ea...d608`) that reads the existing
    `encoder-model.onnx.data`. It is made by `scripts/amd/make_amd_encoder.py`.
  - **Check:** on the CPU it matches the original (max |diff| 2.8e-6 on a full window, 3.5e-7 on
    a padded short input; identical lengths).
  - **Compiler settings:** VAIML `optimize_level` 3, as in AMD's config.
  - **Background compile:** AMD's first compile takes ~15-30 min, so it runs on a background
    thread while the CPU transcribes. A marker keyed to the runtime folder records success.
- **Summaries (`npu-llm-helper/src/oga.rs`).**
  - **Runtime:** ONNX Runtime GenAI through its C API, using only functions present in 0.6-0.18.
  - **Model:** AMD's `amd/Qwen3-1.7B_rai_1.9.0_npu` (AWQ UINT4, BFP16 activations, NPU-only),
    repackaged unchanged as `.rainpu.tar`.
  - **Check:** the helper's backend ran end to end with the CPU builds of ONNX Runtime GenAI
    0.14.1, 0.18.0 and 0.20.0 and a CPU Qwen3-1.7B INT4 model.
  - **Packaging:** the packed AMD model (2.66 GB, PAX tar with `cache/`) unpacks correctly.
  - **AMD's own runtime is required:** the public releases 0.14-0.20 all reject the AMD model's
    `genai_config.json` (for example the `kv_cache_block_size` key). So the model needs the
    ONNX Runtime GenAI build that ships with Ryzen AI Software, which is the one the helper loads.
- **Speaker identification** stays on the CPU on AMD: the NPU runs one model at a time.
- **Open questions only an AMD laptop can answer:**
  - Does the 30 s window compile (AMD's demo uses 15 s)?
  - BF16 accuracy (WER) against FP16 on Intel.
  - Compile time and memory.
  - Speed of speech and summaries.
  - Whether a 3,072-token summary prompt fits AMD's limits.
  - Whether Strix Halo works (AMD lists "compatibility issues").

## How it works

- **One static window.** The NPU needs fixed tensor shapes. Every speech segment is
  zero-padded into one 2,992-frame (29.9 s) window, and its true length is passed in so the
  encoder masks the padding. Meetily already caps segments at 25 s for imports and
  retranscription. Anything longer goes to a lazily created CPU encoder.
- **FP32/FP16 encoder, not int8.** The NPU compiler turns the FP32 export into FP16. The int8
  export uses `DynamicQuantizeLinear`, which the Intel NPU cannot compile.
- **EP-context cache.** The compiled blob is saved next to the model and named after the
  model's size and modification time, the window size and the runtime versions. It is
  rebuilt automatically when any of these change, or when loading it fails.
- **Light CPU sessions.** With the encoder on the NPU, the small preprocessor and decoder
  sessions use one thread with spinning disabled. Otherwise ONNX Runtime's idle worker threads
  burn more CPU than the whole NPU pipeline.
- **Exact encoded length.** The valid output length is computed on the CPU (three stride-2
  convolutions: L → ⌊(L−1)/2⌋+1). Accelerators running in FP16 can round it: the Snapdragon
  HTP returns 375 instead of 374 for a full window.
- **Device setting.** Settings → Transcription → Parakeet offers Auto (NPU → GPU → CPU), NPU
  or CPU, and shows where the encoder is actually running and why it fell back.

## What did not work

These are worth knowing before changing the windowing:

- **Short or overlapping windows with stitching.** Parakeet v3 is fragile at cuts in
  continuous speech:
  - Feature slices carry global normalization, and windows that start mid-word can return
    nothing.
  - The decoder state carried across a seam is sensitive to a single frame.

  Every stitching variant lost words that the single 30 s window keeps.
- **The int8 encoder on the Intel NPU.** It does not compile (`DynamicQuantizeLinear`).
- **Other ONNX Runtime / OpenVINO pairs.** onnxruntime-openvino 1.24.1 is ABI-bound to
  OpenVINO 2025.4.1. 2025.3 and 2026.x fail to load with Windows error 127.

## Building

```powershell
cd frontend
pnpm run tauri:build:openvino     # Intel NPU build (stages ORT 1.24.1 + OpenVINO 2025.4.1)
pnpm run tauri:build              # stock build, unchanged
```

The build script downloads the runtime wheels from PyPI and verifies the SHA-256 of every
staged file. Other notes:

- **The stock ONNX Runtime 1.22.0 download from the GitHub release now returns 404.** The
  build uses the byte-identical NuGet package instead.
- **whisper-rs needs libclang 18.** Its bindgen (0.69) generates opaque structs with
  libclang 19 and newer. `pip install libclang==18.1.1` and point `LIBCLANG_PATH` at its
  `clang\native` folder.
- **Tests that load ONNX Runtime need `ORT_DYLIB_PATH`.** Windows ships an old
  `System32\onnxruntime.dll` (1.17), so set
  `ORT_DYLIB_PATH=frontend\src-tauri\binaries\onnxruntime\onnxruntime.dll` when running them.

Benchmark it yourself (ignored test, needs a model and an audio file):

```powershell
$env:PARAKEET_MODEL_DIR = "$env:APPDATA\com.meetily.ai\models\parakeet\parakeet-tdt-0.6b-v3-npu"
$env:PARAKEET_AUDIO = "meeting.wav"; $env:PARAKEET_DEVICE = "npu"; $env:PARAKEET_MODE = "live"
cargo test --release --features openvino --lib parakeet_device_benchmark -- --ignored --nocapture
```

### Windows ARM64 (Snapdragon) installer

Build it on a Windows ARM64 machine, with native ARM64 Rust and Visual Studio 2022 Build Tools.
The Build Tools need the ARM64 C++ tools, the "C++ Clang tools" component and Node.js. Most of
the app builds normally. The CPU summary helper (`llama-helper`, llama.cpp) needs extra steps:

1. **Compiler:** llama.cpp refuses MSVC on ARM ("MSVC is not supported for ARM, use clang").
2. **Build system:** the Visual Studio CMake generator can't combine the ClangCL toolset with the
   `-Thost=x64` that `cmake-rs` adds. So build it with Ninja and Visual Studio's ARM64 `clang-cl`,
   inside the ARM64 MSVC environment.
3. **Exceptions flag:** `clang-cl` needs `/EHsc` for llama.cpp's C++ wrapper.
4. **No OpenMP:** clang's OpenMP runtime is not part of the MSVC toolchain, so `llama-helper`
   turns off llama-cpp-2's `openmp` feature on Windows ARM64 (in `llama-helper/Cargo.toml`).
   llama.cpp uses its own thread pool instead.

```powershell
$vs = 'C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools'
# ARM64 MSVC environment (PATH, INCLUDE, LIB, ...) for this shell
cmd /c "`"$vs\VC\Auxiliary\Build\vcvarsall.bat`" arm64 && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2]) } }
$env:PATH = "$vs\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;$vs\VC\Tools\Llvm\ARM64\bin;$env:PATH"
$env:CMAKE_GENERATOR = 'Ninja'
$env:CC_aarch64_pc_windows_msvc  = "$vs\VC\Tools\Llvm\ARM64\bin\clang-cl.exe"
$env:CXX_aarch64_pc_windows_msvc = "$vs\VC\Tools\Llvm\ARM64\bin\clang-cl.exe"
$env:CXXFLAGS_aarch64_pc_windows_msvc = '/EHsc'
$env:CMAKE_DISABLE_FIND_PACKAGE_OpenSSL = 'TRUE'
cargo build --release -p llama-helper
Copy-Item target\release\llama-helper.exe frontend\src-tauri\binaries\llama-helper-aarch64-pc-windows-msvc.exe
```

Then, in a fresh shell (so the variables above don't leak into the app build), from `frontend\`:

```powershell
pnpm install --frozen-lockfile        # pnpm 9.15.9
pnpm run tauri:build:qnn              # stages ORT+QNN, GenieX/QAIRT, the NPU summary helper; builds the NSIS installer
```

If an earlier attempt configured llama.cpp with the Visual Studio generator, delete
`target\release\build\llama-cpp-sys-2*` first. CMake reuses that cache and fails otherwise.

**Licences:** the ARM64 installer redistributes Qualcomm's QNN/QAIRT libraries as part of the
app, under Qualcomm's "AI Stack License". The build stages it as
`Qualcomm-AI-Stack-License.pdf` next to `onnxruntime.dll`. GenieX is BSD-3.
