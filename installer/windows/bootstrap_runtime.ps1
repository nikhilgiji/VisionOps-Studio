# VisionOps Studio - Windows Post-Install Bootstrap Script (Pure ASCII for PowerShell 5.1)
# Installs isolated Python 3.12 + PyTorch + Ultralytics + Transformers + ONNX + OpenCV + Default Models
param(
    [string]$InstallDir = "$PSScriptRoot",
    [switch]$EnableGpu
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

# 3. Install VisionOps Studio + full AI stack (CUDA 12.4 GPU if NVIDIA GPU detected, else CPU)
$hasNvidia = $false
$nv = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nv) { $hasNvidia = $true }

if ($hasNvidia) {
    Write-Host "[3/5] NVIDIA GPU detected - installing CUDA 12.4 PyTorch and GPU AI stack..." -ForegroundColor Yellow
    & $uvExe pip install --python "$InstallDir\.venv\Scripts\python.exe" `
        --index-url https://download.pytorch.org/whl/cu124 `
        torch torchvision
    & $uvExe pip install --python "$InstallDir\.venv\Scripts\python.exe" `
        "$InstallDir" `
        ultralytics `
        transformers `
        safetensors `
        huggingface-hub `
        onnx onnxruntime-gpu `
        opencv-python-headless
} else {
    Write-Host "[3/5] Installing PyTorch (CPU), Ultralytics, Transformers, ONNX Runtime, OpenCV, Safetensors..." -ForegroundColor Yellow
    & $uvExe pip install --python "$InstallDir\.venv\Scripts\python.exe" `
        "$InstallDir" `
        torch torchvision `
        ultralytics `
        transformers `
        safetensors `
        huggingface-hub `
        onnx onnxruntime `
        opencv-python-headless
}
# Always refresh the local visionops-studio package files on upgrade
& $uvExe pip install --python "$InstallDir\.venv\Scripts\python.exe" --reinstall --no-deps "$InstallDir"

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
