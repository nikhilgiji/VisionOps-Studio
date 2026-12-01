# VisionOps Studio - Windows Post-Install Bootstrap Script (Pure ASCII for PowerShell 5.1)
# Installs isolated Python 3.12 + PyTorch + Ultralytics + Transformers + ONNX + OpenCV + Default Models
param(
    [string]$InstallDir = "$PSScriptRoot"
)

$ErrorActionPreference = "Continue"
New-Item -ItemType Directory -Force -Path "$InstallDir\var\state" | Out-Null
Start-Transcript -Path "$InstallDir\var\state\bootstrap_install.log" -Append

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "  VisionOps Studio V2.0 - Installing AI Runtime and Models" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

Set-Location $InstallDir

# 1. Ensure uv (fast Python and package manager) is available
$uvCmd = Get-Command uv -ErrorAction SilentlyContinue
if ($uvCmd) {
    $uvExe = $uvCmd.Source
} elseif (Test-Path "$env:USERPROFILE\.local\bin\uv.exe") {
    $uvExe = "$env:USERPROFILE\.local\bin\uv.exe"
} else {
    Write-Host "[1/4] Installing uv package manager..." -ForegroundColor Yellow
    irm https://astral.sh/uv/install.ps1 | iex
    $uvExe = "$env:USERPROFILE\.local\bin\uv.exe"
    if (-not (Test-Path $uvExe)) { $uvExe = "$env:USERPROFILE\.cargo\bin\uv.exe" }
}

# 2. Create isolated Python 3.12 virtual environment
if (-not (Test-Path "$InstallDir\.venv\Scripts\python.exe")) {
    Write-Host "[2/4] Creating isolated Python 3.12 environment..." -ForegroundColor Yellow
    & $uvExe venv --python 3.12 "$InstallDir\.venv"
}

# 3. Install VisionOps Studio + full AI stack (pure wheels - no git or C++ compiler needed)
Write-Host "[3/4] Installing PyTorch, Ultralytics, Transformers, ONNX Runtime, OpenCV, Safetensors..." -ForegroundColor Yellow
& $uvExe pip install --python "$InstallDir\.venv\Scripts\python.exe" `
    "$InstallDir" `
    torch torchvision `
    ultralytics `
    transformers `
    safetensors `
    huggingface-hub `
    onnx onnxruntime `
    opencv-python-headless

# 4. Pre-download FFmpeg and ffprobe permanently into .venv
Write-Host "[4/5] Installing FFmpeg and ffprobe..." -ForegroundColor Yellow
& "$InstallDir\.venv\Scripts\python.exe" -c "import static_ffmpeg; static_ffmpeg.add_paths()"

# 5. Download default open-source models into ./models/
Write-Host "[5/5] Downloading default open-source models (SAM 2, Depth Anything V2, Grounding DINO, RT-DETR-Large)..." -ForegroundColor Yellow
& "$InstallDir\.venv\Scripts\python.exe" -m visionops.download_models --models-dir "$InstallDir\models" --only all

New-Item -ItemType File -Force -Path "$InstallDir\var\state\.bootstrap_complete" | Out-Null
Write-Host ""
Write-Host "VisionOps Studio installation complete! Log saved to var\state\bootstrap_install.log" -ForegroundColor Green
Stop-Transcript
