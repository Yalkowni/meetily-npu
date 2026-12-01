# Build the NPU summary helper (workspace crate `ov-llm-helper`) and place it next to the
# OpenVINO GenAI runtime that build.rs stages in src-tauri/binaries/ov-genai (openvino feature).
$ErrorActionPreference = 'Stop'
$root = Resolve-Path (Join-Path $PSScriptRoot '..\..')
Push-Location $root
try {
    cargo build --release -p ov-llm-helper
    if ($LASTEXITCODE -ne 0) { throw "cargo build -p ov-llm-helper failed" }
    $dest = Join-Path $root 'frontend\src-tauri\binaries\ov-genai'
    New-Item -ItemType Directory -Force $dest | Out-Null
    $target = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { Join-Path $root 'target' }
    Copy-Item (Join-Path $target 'release\ov-llm-helper.exe') $dest -Force
    Write-Host "ov-llm-helper.exe -> $dest"
} finally {
    Pop-Location
}
