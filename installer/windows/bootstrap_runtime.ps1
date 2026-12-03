# VisionOps Studio - Windows Post-Install Bootstrap Script (Pure ASCII for PowerShell 5.1)
# Fixes WIN-002..WIN-005, PowerShell 5.1 stderr handling, and NVIDIA cu124 atomic install
param(
    [string]$InstallDir = "$PSScriptRoot",
    [switch]$InstallAi,
    [switch]$EnableGpu,
    [switch]$SkipModels
)

# Keep Continue so native tools writing progress to stderr (uv, pip, python) do not throw
# false NativeCommandError in Windows PowerShell 5.1; check $LASTEXITCODE strictly instead.
$ErrorActionPreference = "Continue"
$InstallDir = [System.IO.Path]::GetFullPath($InstallDir)
$StateDir = Join-Path $InstallDir "var\state"
$LogPath = Join-Path $StateDir "bootstrap_install.log"
$MarkerPath = Join-Path $StateDir ".bootstrap_complete"
$StateJsonPath = Join-Path $StateDir "install_state.json"

# Pre-flight write check (WIN-R03)
try {
    New-Item -ItemType Directory -Force -Path $StateDir -ErrorAction Stop | Out-Null
    $probeFile = Join-Path $StateDir ".write_probe"
    Set-Content -Path $probeFile -Value "ok" -Encoding Ascii -ErrorAction Stop
    Remove-Item -Force -Path $probeFile -ErrorAction SilentlyContinue
} catch {
    Write-Error "Install directory '$InstallDir' is not writable: $($_.Exception.Message). Choose a user-writable folder such as %LOCALAPPDATA%\VisionOpsStudio."
    exit 1
}

# Remove any stale completion markers before starting (WIN-002)
if (Test-Path $MarkerPath) { Remove-Item -Force -Path $MarkerPath -ErrorAction SilentlyContinue }
if (Test-Path $StateJsonPath) { Remove-Item -Force -Path $StateJsonPath -ErrorAction SilentlyContinue }

Start-Transcript -Path $LogPath -Append | Out-Null

function Invoke-Checked {
    param(
        [string]$StepName,
        [string]$Executable,
        [string[]]$Arguments
    )
    Write-Host ">>> $StepName" -ForegroundColor Cyan
    & $Executable @Arguments
    $code = $LASTEXITCODE
    if ($code -ne 0) {
        throw "Step '$StepName' failed with exit code $code (command: $Executable $($Arguments -join ' '))"
    }
}

$overallExit = 0
$gpuRequested = [bool]($InstallAi -and $EnableGpu)
$gpuValidated = $false
$gpuNote = "CPU mode selected"
$modelsStatus = "skipped"

try {
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  VisionOps Studio V2.0 - Windows Runtime Bootstrap" -ForegroundColor Cyan
    Write-Host "  InstallDir: $InstallDir" -ForegroundColor Cyan
    Write-Host "  InstallAi:  $InstallAi | EnableGpu: $EnableGpu" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan

    Set-Location $InstallDir

    # Stop any running VisionOps delegated Python processes inside this install dir before upgrading (WIN-R06)
    $venvPrefix = (Join-Path $InstallDir ".venv").ToLowerInvariant()
    Get-Process -Name "python", "pythonw" -ErrorAction SilentlyContinue | ForEach-Object {
        try {
            if ($_.Path -and $_.Path.ToLowerInvariant().StartsWith($venvPrefix)) {
                Write-Host "Stopping running VisionOps process (PID $($_.Id)) before upgrade..." -ForegroundColor Yellow
                Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
            }
        } catch { }
    }

    # 1. Ensure uv.exe is available (direct .NET download of official release zip - avoids PS5.1 irm|iex module errors)
    $toolsDir = Join-Path $InstallDir "tools"
    $localUv = Join-Path $toolsDir "uv.exe"
    $uvCmd = Get-Command uv -ErrorAction SilentlyContinue
    if (Test-Path $localUv) {
        $uvExe = $localUv
    } elseif ($uvCmd) {
        $uvExe = $uvCmd.Source
    } elseif (Test-Path "$env:USERPROFILE\.local\bin\uv.exe") {
        $uvExe = "$env:USERPROFILE\.local\bin\uv.exe"
    } elseif (Test-Path "$env:USERPROFILE\.cargo\bin\uv.exe") {
        $uvExe = "$env:USERPROFILE\.cargo\bin\uv.exe"
    } else {
        Write-Host "[1/6] Downloading uv.exe directly into $toolsDir ..." -ForegroundColor Yellow
        New-Item -ItemType Directory -Force -Path $toolsDir -ErrorAction Stop | Out-Null
        [System.Net.ServicePointManager]::SecurityProtocol = [System.Net.SecurityProtocolType]::Tls12
        $uvZip = Join-Path $toolsDir "uv-win64.zip"
        $uvUrl = "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip"
        $wc = New-Object System.Net.WebClient
        try {
            $wc.DownloadFile($uvUrl, $uvZip)
        } finally {
            $wc.Dispose()
        }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        $extractDir = Join-Path $toolsDir "uv_extract"
        if (Test-Path $extractDir) { Remove-Item -Recurse -Force $extractDir }
        [System.IO.Compression.ZipFile]::ExtractToDirectory($uvZip, $extractDir)
        $foundUv = Get-ChildItem -Path $extractDir -Filter "uv.exe" -Recurse | Select-Object -First 1
        if (-not $foundUv) {
            throw "uv.exe not found inside downloaded archive $uvUrl"
        }
        Copy-Item -Force -Path $foundUv.FullName -Destination $localUv
        Remove-Item -Force -Path $uvZip -ErrorAction SilentlyContinue
        Remove-Item -Recurse -Force -Path $extractDir -ErrorAction SilentlyContinue
        $uvExe = $localUv
    }
    if (-not $uvExe -or -not (Test-Path $uvExe)) {
        throw "Failed to install or locate uv.exe. Check network access and retry."
    }

    # 2. Provision isolated Python 3.12 virtual environment
    $venvPy = Join-Path $InstallDir ".venv\Scripts\python.exe"
    if (-not (Test-Path $venvPy)) {
        Invoke-Checked "[2/6] Creating isolated Python 3.12 virtual environment" $uvExe @("venv", "--python", "3.12", (Join-Path $InstallDir ".venv"))
    }
    if (-not (Test-Path $venvPy)) {
        throw "Isolated Python 3.12 interpreter was not created at $venvPy."
    }

    # 3. Install core VisionOps Studio package (always required)
    Invoke-Checked "[3/6] Installing VisionOps Studio core runtime" $uvExe @("pip", "install", "--python", $venvPy, $InstallDir)
    Invoke-Checked "[3/6] Refreshing local visionops-studio code" $uvExe @("pip", "install", "--python", $venvPy, "--reinstall", "--no-deps", $InstallDir)

    # 4. Optional AI stack & validated GPU/CPU selection (WIN-003, WIN-004, WIN-005)
    if ($InstallAi) {
        $driverReady = $false
        if ($EnableGpu) {
            $nvCmd = Get-Command nvidia-smi -ErrorAction SilentlyContinue
            if ($nvCmd) {
                $nvOut = & $nvCmd.Source --query-gpu=name,driver_version --format=csv,noheader 2>&1
                if ($LASTEXITCODE -eq 0 -and $nvOut) {
                    $driverReady = $true
                    $gpuNote = "NVIDIA driver detected: $($nvOut -join '; ')"
                    Write-Host "[4/6] $gpuNote" -ForegroundColor Green
                } else {
                    $gpuNote = "nvidia-smi failed (exit $LASTEXITCODE); falling back to CPU"
                    Write-Host "[4/6] $gpuNote" -ForegroundColor Yellow
                }
            } else {
                $gpuNote = "No NVIDIA GPU driver (nvidia-smi) detected; installing CPU stack"
                Write-Host "[4/6] $gpuNote" -ForegroundColor Yellow
            }
        }

        if ($driverReady) {
            try {
                # Single atomic install with cu124 + PyPI fallback so transitive deps resolve cleanly
                # and ultralytics never overwrites torch+cu124 with a conflicting wheel.
                Invoke-Checked "[4/6] Installing CUDA 12.4 PyTorch + GPU AI stack" $uvExe @(
                    "pip", "install", "--python", $venvPy,
                    "--index-url", "https://download.pytorch.org/whl/cu124",
                    "--extra-index-url", "https://pypi.org/simple",
                    "--index-strategy", "unsafe-best-match",
                    "torch>=2.4.0,<2.7.0",
                    "torchvision>=0.19.0,<0.22.0",
                    "ultralytics>=8.3.0,<9.0.0",
                    "transformers>=4.46.0,<5.0.0",
                    "safetensors>=0.4.0,<1.0.0",
                    "huggingface-hub>=0.25.0,<1.0.0",
                    "onnx>=1.16.0,<2.0.0",
                    "onnxruntime-gpu>=1.18.0,<2.0.0",
                    "opencv-python-headless>=4.9.0,<5.0.0"
                )
                # Real post-install CUDA tensor & ONNX Runtime GPU validation (WIN-005)
                $cudaCheck = "import torch, onnxruntime as ort; assert torch.cuda.is_available(), 'CUDA unavailable'; x=(torch.zeros(2, device='cuda')+1).sum().item(); assert x==2.0; provs=ort.get_available_providers(); assert 'CUDAExecutionProvider' in provs, f'ORT providers={provs}'; print('GPU_OK', torch.__version__, torch.cuda.get_device_name(0))"
                $checkOut = & $venvPy -c $cudaCheck 2>&1
                if ($LASTEXITCODE -eq 0) {
                    $gpuValidated = $true
                    $gpuNote = "Validated CUDA + ONNX GPU: $($checkOut -join ' ')"
                    Write-Host "[4/6] $gpuNote" -ForegroundColor Green
                } else {
                    throw "Post-install GPU validation failed: $($checkOut -join ' ')"
                }
            } catch {
                Write-Host "[4/6] GPU stack failed ($($_.Exception.Message)); falling back to validated CPU stack..." -ForegroundColor Yellow
                $gpuNote = "GPU stack failed; fell back to CPU ($($_.Exception.Message))"
                $gpuValidated = $false
                & $uvExe pip uninstall --python $venvPy torch torchvision onnxruntime-gpu 2>&1 | Out-Null
                Invoke-Checked "[4/6] Installing CPU fallback AI stack" $uvExe @(
                    "pip", "install", "--python", $venvPy,
                    "--index-url", "https://pypi.org/simple",
                    "torch>=2.4.0,<2.7.0", "torchvision>=0.19.0,<0.22.0",
                    "ultralytics>=8.3.0,<9.0.0",
                    "transformers>=4.46.0,<5.0.0",
                    "safetensors>=0.4.0,<1.0.0",
                    "huggingface-hub>=0.25.0,<1.0.0",
                    "onnx>=1.16.0,<2.0.0",
                    "onnxruntime>=1.18.0,<2.0.0",
                    "opencv-python-headless>=4.9.0,<5.0.0"
                )
            }
        } else {
            Invoke-Checked "[4/6] Installing CPU AI stack" $uvExe @(
                "pip", "install", "--python", $venvPy,
                "--index-url", "https://pypi.org/simple",
                "torch>=2.4.0,<2.7.0", "torchvision>=0.19.0,<0.22.0",
                "ultralytics>=8.3.0,<9.0.0",
                "transformers>=4.46.0,<5.0.0",
                "safetensors>=0.4.0,<1.0.0",
                "huggingface-hub>=0.25.0,<1.0.0",
                "onnx>=1.16.0,<2.0.0",
                "onnxruntime>=1.18.0,<2.0.0",
                "opencv-python-headless>=4.9.0,<5.0.0"
            )
        }

        # Verify AI imports (torch, transformers, ultralytics, onnxruntime) actually succeed
        Invoke-Checked "[4/6] Verifying installed PyTorch and AI libraries" $venvPy @(
            "-c",
            "import torch, torchvision, transformers, safetensors, ultralytics, onnx, onnxruntime, cv2; print('AI_OK', 'torch=' + torch.__version__, 'cuda=' + str(torch.cuda.is_available()))"
        )
    } else {
        Write-Host "[4/6] AI runtime option disabled - installed lightweight base runtime only." -ForegroundColor Yellow
    }

    # 5. Provision & verify FFmpeg/ffprobe inside .venv
    Invoke-Checked "[5/6] Provisioning FFmpeg and ffprobe" $venvPy @(
        "-c",
        "import shutil, static_ffmpeg; static_ffmpeg.add_paths(); assert shutil.which('ffmpeg'), 'ffmpeg missing'; assert shutil.which('ffprobe'), 'ffprobe missing'; print('FFMPEG_OK', shutil.which('ffmpeg'))"
    )

    # 6. Verify core runtime imports and record resolved package versions (WIN-R04)
    Invoke-Checked "[6/6] Verifying core application imports" $venvPy @(
        "-c",
        "import visionops, fastapi, uvicorn, pydantic, sqlalchemy, PIL; from visionops.api.app import create_app; print('CORE_OK', visionops.__version__)"
    )
    $versionsPath = Join-Path $StateDir "installed_versions.txt"
    & $uvExe pip freeze --python $venvPy | Out-File -FilePath $versionsPath -Encoding Ascii

    # Optional default model downloads (tracked separately from core runtime readiness - WIN-002)
    if ($InstallAi -and -not $SkipModels) {
        Write-Host "[Models] Downloading default open-source models into $InstallDir\models ..." -ForegroundColor Yellow
        & $venvPy -m visionops.download_models --models-dir (Join-Path $InstallDir "models") --only all
        if ($LASTEXITCODE -eq 0) {
            $modelsStatus = "ready"
        } else {
            $modelsStatus = "partial"
            Write-Host "[Models] Some model downloads did not finish (exit $LASTEXITCODE). Core runtime is ready; retry models later." -ForegroundColor Yellow
        }
    }

    # Write validated completion state ONLY after all required stages succeed (WIN-002)
    $stateObj = @{
        runtime_ready = $true
        install_ai = [bool]$InstallAi
        gpu_requested = $gpuRequested
        gpu_validated = $gpuValidated
        gpu_note = $gpuNote
        models_status = $modelsStatus
        completed_utc = (Get-Date).ToUniversalTime().ToString("o")
    }
    $stateObj | ConvertTo-Json -Depth 4 | Set-Content -Path $StateJsonPath -Encoding Ascii
    if ($modelsStatus -eq "ready" -or -not $InstallAi) {
        Set-Content -Path $MarkerPath -Value "ok" -Encoding Ascii
    }

    Write-Host ""
    Write-Host "VisionOps Studio runtime setup completed successfully! Log: $LogPath" -ForegroundColor Green
} catch {
    $overallExit = 1
    Write-Host ""
    Write-Host "ERROR: VisionOps Studio setup failed: $($_.Exception.Message)" -ForegroundColor Red
    Write-Host "See diagnostic log: $LogPath" -ForegroundColor Red
    $failObj = @{
        runtime_ready = $false
        install_ai = [bool]$InstallAi
        gpu_requested = $gpuRequested
        error = $_.Exception.Message
        failed_utc = (Get-Date).ToUniversalTime().ToString("o")
    }
    $failObj | ConvertTo-Json -Depth 4 | Set-Content -Path $StateJsonPath -Encoding Ascii
} finally {
    Stop-Transcript | Out-Null
}

exit $overallExit
