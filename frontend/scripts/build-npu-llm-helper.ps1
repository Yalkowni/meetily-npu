# Build the NPU summary helper (workspace crate `npu-llm-helper`) and place it next to the NPU LLM
# runtime that build.rs stages in src-tauri/binaries/npu-llm:
#   x64 (openvino feature): OpenVINO GenAI 2026.5
#   ARM64 (qnn feature):    ONNX Runtime GenAI 0.13.1 for QNN (uses the app's ONNX Runtime 1.24.4 QNN)
$ErrorActionPreference = 'Stop'
$root = Resolve-Path (Join-Path $PSScriptRoot '..\..')
Push-Location $root
try {
    cargo build --release -p npu-llm-helper
    if ($LASTEXITCODE -ne 0) { throw "cargo build -p npu-llm-helper failed" }
    $dest = Join-Path $root 'frontend\src-tauri\binaries\npu-llm'
    New-Item -ItemType Directory -Force $dest | Out-Null
    $target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $root 'target' }
    Copy-Item (Join-Path $target 'release\npu-llm-helper.exe') $dest -Force
    Write-Host "npu-llm-helper.exe -> $dest"
} finally {
    Pop-Location
}
