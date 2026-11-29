$ErrorActionPreference = "Stop"
Write-Host "Installing VisionOps Studio (Windows)..."
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
npm --prefix frontend install
npm --prefix frontend run build
Write-Host "Done! Start with: uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080"
