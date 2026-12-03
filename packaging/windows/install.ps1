# VisionOps Studio - Developer Source Install Script (Windows PowerShell, Pure ASCII)
# Fixes WIN-012: resolves repo root, checks exit codes, supports AI/GPU options, provisions FFmpeg,
# builds frontend, and prints the complete desktop launch command (API + Worker + UI).
param(
    [switch]$InstallAi,
    [switch]$EnableGpu
)

$ErrorActionPreference = "Stop"
$RepoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot "..\.."))
Set-Location $RepoRoot

function Invoke-Checked {
    param([string]$Label, [string]$Exe, [string[]]$ArgsList)
    Write-Host ">>> $Label" -ForegroundColor Cyan
    & $Exe @ArgsList
    if ($LASTEXITCODE -ne 0) {
        throw "Step '$Label' failed with exit code $LASTEXITCODE"
    }
}

Write-Host "Installing VisionOps Studio from source in $RepoRoot ..." -ForegroundColor Cyan
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Invoke-Checked "Creating Python virtual environment" "python" @("-m", "venv", ".venv")
}
$venvPy = Join-Path $RepoRoot ".venv\Scripts\python.exe"
Invoke-Checked "Upgrading pip" $venvPy @("-m", "pip", "install", "--upgrade", "pip")

if ($InstallAi) {
    if ($EnableGpu) {
        Invoke-Checked "Installing CUDA 12.4 PyTorch" $venvPy @("-m", "pip", "install", "--index-url", "https://download.pytorch.org/whl/cu124", "torch", "torchvision")
        Invoke-Checked "Installing VisionOps Studio [gpu]" $venvPy @("-m", "pip", "install", "-e", ".[gpu]")
    } else {
        Invoke-Checked "Installing VisionOps Studio [ai]" $venvPy @("-m", "pip", "install", "-e", ".[ai]")
    }
} else {
    Invoke-Checked "Installing VisionOps Studio base package" $venvPy @("-m", "pip", "install", "-e", ".")
}

Invoke-Checked "Provisioning FFmpeg/ffprobe via static-ffmpeg" $venvPy @("-c", "import static_ffmpeg; static_ffmpeg.add_paths()")
Invoke-Checked "Installing frontend dependencies" "npm" @("--prefix", "frontend", "install")
Invoke-Checked "Building React frontend" "npm" @("--prefix", "frontend", "run", "build")

Write-Host ""
Write-Host "Done! Launch API + Durable Worker + UI together with:" -ForegroundColor Green
Write-Host "  .\.venv\Scripts\python.exe -m visionops.desktop" -ForegroundColor Yellow
