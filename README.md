# VisionOps Studio

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Documentation Status](https://readthedocs.org/projects/visionops-studio/badge/?version=latest)](https://visionops-studio.readthedocs.io/en/latest/?badge=latest)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-indigo.svg)](https://www.python.org/)
[![Frontend](https://img.shields.io/badge/UI-React_%2B_TypeScript_%2B_Vite-violet.svg)](frontend/)
[![Status](https://img.shields.io/badge/release-v1.0.0-emerald.svg)](CHANGELOG.md)

**VisionOps Studio** is an open-source, self-hosted, performance-first computer vision engineering workspace. It replaces fragile one-off scripts with a clean browser studio, durable background worker, CLI, and lightweight Python SDK for **video frame extraction, batch image transforms, dataset splitting & QC, inference-only segmentation export (Label Studio), and post-training model conversion (PyTorch → ONNX → TensorRT)**.

> **Scope Boundary:** VisionOps Studio is strictly for **data engineering, inference-only annotation, evaluation, and post-training conversion**. It does **not** perform model training or fine-tuning.

---

## Key Features (`v1.0.0`)

| Module | Capabilities |
|---|---|
| **Video Studio** | Streaming multi-file browser upload (UTF-8 safe, configurable size cap), subfolder path scanning, `ffprobe` stream inspection, deterministic `Every Nth Frame` & `Target FPS` extraction, safe filename sanitization, live naming preview, and atomic `manifest.json` / `manifest.csv` / `COMPLETE.json`. |
| **Image Studio** | Visual thumbnail asset grid, EXIF orientation handling, Resize (`exact`, `fit`, `letterbox`), Rotate (`0°/90°/180°/270°`), Flip H/V, Color (`keep`/`RGB`/`grayscale`), Format (`JPG`/`PNG`/`WEBP`), and exact inverse-coordinate provenance. |
| **Dataset Builder & QC** | Zero-copy deterministic source-grouped `train`/`val`/`test` manifest splits (preventing frame leakage) + automated unreadable/corrupt checks, exact SHA-256 duplicate detection, and edge-variance sharpness/blur scoring. |
| **Pipelines & File Manager** | Deterministic 4-stage sequential pipeline (`Extract → Transform → QC → Split`) + dry-run batch rename plans with collision detection and two-phase atomic execution. |
| **Segmentation & Export** | Inference-only `SegmentationAdapter` protocol, `SAM2Adapter` (optional `[gpu]` extra), honest runtime capability registry, and normalized `[0, 100]` Label Studio `polygonlabels` JSON exporter. |
| **Conversion Studio** | Post-training PyTorch → ONNX exporter with ONNX Runtime numerical parity checks and live capability detection (`torch`, `onnx`, `onnxruntime`, `tensorrt`, `cuda`). |
| **Durable Jobs & Storage** | SQLite (default) or PostgreSQL (`VISIONOPS_DATABASE_URL`), transactional worker leases, cancel/retry/recovery, root-scoped safe I/O (local/NAS), optional S3/MinIO connector, and stage-by-stage CLI benchmark harness. |
| **Python SDK & Copy as Python** | Lightweight `httpx` client (`VisionOps`) with zero PyTorch/TensorRT client dependencies + 1-click **Copy as Python** in Video Studio. |

---

## Quick Start (3 Ways to Run)

### Option 1: Standalone Executables (Windows, macOS, Linux — No Python/Node Needed)
1. Go to [**GitHub Releases**](../../releases) and download the binary for your OS:
   - `visionops-studio-windows.exe` (Windows)
   - `visionops-studio-macos` (macOS)
   - `visionops-studio-linux` (Linux)
2. Ensure `ffmpeg` and `ffprobe` are installed on your system `PATH`.
3. Run the executable—it starts the API, durable worker, and opens **http://127.0.0.1:8080** automatically.

### Option 2: Docker Compose (Recommended for Servers)
```bash
# Default (local SQLite durable job store)
docker compose up --build

# Shared PostgreSQL profile (set POSTGRES_PASSWORD in .env first)
cp .env.example .env
echo "POSTGRES_PASSWORD=change-me-strong-password" >> .env
docker compose --profile postgres up --build
```

### Option 3: Build from Source (Developers)
**Prerequisites:** Python 3.12+, Node.js 20+, and `ffmpeg`/`ffprobe`.

```bash
# 1. Create & activate virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# 2. Build the React UI (served directly by FastAPI)
npm --prefix frontend install
npm --prefix frontend run build

# 3. (Optional) Generate a synthetic 10s 30fps test video into data/input/
python scripts/generate_fixtures.py

# 4. Start API + Dashboard (Terminal 1) and Worker (Terminal 2)
uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080
visionops worker
```

Open **http://127.0.0.1:8080** in your browser (or interactive Swagger API docs at **http://127.0.0.1:8080/docs**).

---

## Python SDK Example

```python
from visionops.sdk.client import VisionOps

with VisionOps(base_url="http://127.0.0.1:8080") as client:
    sources = client.video.list_sources()
    job = client.video.extract_frames(
        source_paths=[sources[0]["relative_path"]],
        output_relative_dir="sdk_run_01",
        mode="every_nth",
        every_nth=10,
        image_format="jpg",
    )
    result = job.wait()
    print(result["result"])
```

## CLI & Benchmarks

```bash
# Run automated acceptance & security test suite
pytest -v

# Run reproducible stage-by-stage local benchmark
visionops benchmark data/input/sample_10s_30fps.mp4 --warmup 1 --runs 3

# Standalone CLI extraction (no server required)
visionops extract data/input/sample_10s_30fps.mp4 data/output/cli_run --mode every_nth --every-nth 10
```

---

## Configuration (`.env`)

Copy `.env.example` to `.env` to customize roots, ports, or database:

| Variable | Default | Description |
|---|---|---|
| `VISIONOPS_HOST` | `127.0.0.1` | Bind host (keep localhost unless behind authenticated reverse proxy) |
| `VISIONOPS_PORT` | `8080` | HTTP port for API & UI |
| `VISIONOPS_INPUT_ROOT` | `./data/input` | Approved input media directory (or mounted NAS path) |
| `VISIONOPS_OUTPUT_ROOT` | `./data/output` | Approved writable output directory |
| `VISIONOPS_STATE_DIR` | `./var/state` | Local directory for SQLite DB & benchmark reports |
| `VISIONOPS_DATABASE_URL` | *(SQLite)* | Optional PostgreSQL URL (`postgresql+psycopg://...`) |
| `VISIONOPS_MAX_UPLOAD_BYTES` | `524288000` | Max streaming video upload size (500 MB default) |

---

## Documentation & Project Health

- **User & Developer Docs:** [Getting Started](docs/getting-started.md) · [Workflows Guide](docs/workflows.md) · [Python SDK](docs/sdk.md) · [REST API & CLI](docs/api-and-cli.md)
- **Architecture & Compatibility:** [ARCHITECTURE.md](ARCHITECTURE.md) · [MODEL_COMPATIBILITY.md](MODEL_COMPATIBILITY.md) · [HARDWARE_COMPATIBILITY.md](HARDWARE_COMPATIBILITY.md) · [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
- **Security & Governance:** [SECURITY.md](SECURITY.md) · [THREAT_MODEL.md](THREAT_MODEL.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)
- **Roadmap:** [Engineering Feature Matrix](docs/engineering/FEATURE_MATRIX_BY_VERSION.md) · [Product Roadmap & Ship Criteria](docs/product/PRODUCT_ROADMAP_AND_SHIP_CRITERIA.md)

## License

Licensed under the [Apache License 2.0](LICENSE).
