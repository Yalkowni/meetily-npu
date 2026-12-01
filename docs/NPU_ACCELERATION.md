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
