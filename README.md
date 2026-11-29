# VisionOps Studio (`R0` Vertical Slice)

Browser-controlled internal computer vision engineering workspace.

## Current Status
- **Scope:** `R0` CPU data-engineering vertical slice (safe mounted input roots, video probe & deterministic frame extraction, safe naming, atomic output & manifest, durable SQLite job queue with separate worker, and clean React UI).
- **Planned / Unverified:** GPU segmentation adapters, Label Studio export, ONNX/TensorRT conversion, NAS benchmarks, and native Windows/Linux/macOS installers.

## Quick Start (Build from Source)

### 1. Backend & Worker
```bash
source .venv/bin/activate
uv pip install -e ".[dev]"

# Generate a synthetic 10s 30fps test video into ./data/input
python scripts/generate_fixtures.py

# Terminal 1: API server (serves UI if built)
uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080 --reload

# Terminal 2: Durable background worker
visionops worker
```

### 2. Frontend (Dev Mode)
```bash
cd frontend
npm install
npm run dev
```

### 3. Tests
```bash
pytest
```

## Docker (Primary Deployment Target)
```bash
docker compose up --build
```
*(Note: Docker execution is not yet verified on macOS dev host without Docker Desktop.)*
