# VisionOps Studio

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Documentation Status](https://readthedocs.org/projects/visionops-studio/badge/?version=latest)](https://visionops-studio.readthedocs.io/en/latest/?badge=latest)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-indigo.svg)](https://www.python.org/)
[![Frontend](https://img.shields.io/badge/UI-React_%2B_TypeScript_%2B_Vite-violet.svg)](frontend/)
[![Status](https://img.shields.io/badge/release-v2.0.0-emerald.svg)](CHANGELOG.md)
[![Medium](https://img.shields.io/badge/Medium-Architecture_Deep_Dive-000000?logo=medium&logoColor=white)](https://medium.com/@nikhilfrancisgiji/inside-visionops-studio-building-a-self-hosted-mcp-native-computer-vision-workspace-with-safe-c1abae9925bb)

**VisionOps Studio** is an open-source, self-hosted, performance-first computer vision engineering workspace. It replaces fragile one-off scripts with a modern dark/light browser studio, durable background worker, CLI, and Python SDK (`VisionOps` / `AsyncVisionOps`) for **video & image data engineering, Auto Segment (SAM 2 / SAM 3 / DINOv3), Auto Depth (Depth Anything V2), Auto Detect (Grounding DINO / RT-DETR-Large), Live Video Inference & MLflow-style Metrics, TIDE Model Evaluation, Integrations Hub (MinIO/S3, Label Studio, MLflow, SQL), VisionOps Agent & MCP, and Conversion Studio (ONNX / PyTorch JIT / CoreML)**.

> **Scope Boundary:** VisionOps Studio is strictly for **data engineering, inference-only auto-labeling, live video evaluation, and post-training conversion**. It does **not** perform model training or fine-tuning.

![VisionOps Studio Dashboard](docs/assets/dashboard-ui.png)

---

## Key Features (`v2.0.0`)

| Module | Capabilities |
|---|---|
| **Video Studio** | Streaming multi-file browser upload, `ffprobe` inspection, `Every Nth Frame` & `Target FPS` extraction, **Side-by-Side Video Compare & Hard-Frame Extractor** (`VO-048`), live preview player, and atomic manifests. |
| **Image Studio** | Visual thumbnail asset grid, Resize (`exact`, `fit`, `letterbox`), Rotate, Flip, Color, Format (`JPG`/`PNG`/`WEBP`), **Tiling & Seeded Augmentation** (`VO-021`), and exact inverse-coordinate provenance. |
| **Dataset & QC** | User-configurable source-grouped `train`/`val`/`test` splits, corruption/duplicate/blur QC, **Dataset Doctor** (`VO-034`), **Visual Similarity Search**, **SQL-Like Query** (`VO-038`), and **SQL Metadata Sink** (`VO-047`). |
| **Auto Segment** | **SAM 2.1 (`.pt` & Hugging Face `.safetensors`)**, SAM 3 & DINOv3 routing, video frame loader, polygon/point simplification controls, H.264 overlay video export + optional individual frames toggle, and real Label Studio `polygonlabels` download. |
| **Auto Depth** | **Real Depth Anything V2 (Relative & Metric HF)** + **Custom ONNX Depth (`*depth*.onnx`)**, 16-bit lossless PNG + colorized previews (`Inferno`, `Viridis`, `Plasma`, `Magma`, `Grayscale`), overlay MP4 export, and optional frame saving. |
| **Auto Detect** | **Grounding DINO Tiny** (quoted comma-separated zero-shot prompts), **RT-DETR-Large**, & custom Ultralytics models, overlay MP4 video export + optional individual frames toggle, and real COCO / YOLO / Label Studio download. |
| **Live Inference & Metrics** | Load any trained weight (`.pt`, `.onnx`, `.jit`, `.safetensors`, `.gguf`, HF Depth snapshots, etc.) + optional YAML/JSON/TOML config, strict vs. auto-resize handling, real Ultralytics boxes+masks & real Depth Anything V2 playback, per-frame **CSV/JSON export**, and **Interactive Plotly Dashboard** (`VO-049`). |
| **Model Evaluation (TIDE) & Self-Optimizer** | Dedicated **TIDE** error diagnostics (`Cls`, `Loc`, `Both`, `Dupe`, `Bg`, `Miss`) + **Deterministic Self-Optimizing Auto-Labeling Loop** that tunes thresholds, box caps, and prompt guidance via monotonic F1 gating and saves winning configs as versioned Presets (`VO-040`). |
| **Conversion Studio** | Post-training PyTorch → **ONNX / PyTorch JIT (`.jit.pt`) / TorchScript / CoreML** with **FP32 / FP16 / INT8** precision and automatic **ONNX Runtime** verification (`VO-011`). |
| **Integrations Hub** | 1-click **MinIO / S3** browser (download to `input/`, upload from `output/`), **Label Studio Direct Push**, **MLflow Tracking Server** sync, and **SQL** connector + `sdk.integrations.*`. |
| **VisionOps Agent & MCP** | BYOM local/cloud LLM planner (**Ollama**, **vLLM**, **OpenAI**, **Gemini**) with mandatory approval gate, MCP `streamable-http` discovery, **Agent Eval Arena**, **Model Advisor**, and **Active Learning** (`VO-032`–`035`). |
| **Auto Model Bootstrap** | Zero weights packaged in git or executables — setup installs the AI runtime, FFmpeg, and downloads default open-source models into `./models/` (`visionops-download-models --only all`). |

---

## Quick Start (4 Ways to Run)

### Option 1: Windows Desktop Installer (Recommended for Windows — Auto GPU/CPU)
1. Download **`VisionOpsStudio-Setup.exe`** from [**GitHub Releases**](../../releases).
2. Run the installer — inside the setup window it automatically creates an isolated Python 3.12 environment, detects **NVIDIA CUDA GPUs (`nvidia-smi`)** (installing CUDA 12.4 PyTorch + `onnxruntime-gpu`, or CPU wheels automatically), installs FFmpeg, and downloads the default open-source models.
3. Launch **VisionOps Studio** from your Desktop or Start Menu — it opens directly as a native desktop window (no terminal popup).

### Option 2: Docker & Docker Compose (CPU or NVIDIA CUDA GPU)

#### A. Run on CPU
```bash
# Default (local SQLite durable job store)
docker compose up --build

# Shared PostgreSQL profile (set POSTGRES_PASSWORD in .env first)
cp .env.example .env
echo "POSTGRES_PASSWORD=change-me-strong-password" >> .env
docker compose --profile postgres up --build
```

#### B. Run with NVIDIA GPU (CUDA 12.4 + ONNX Runtime GPU)
**Prerequisites on the host machine:**
1. An NVIDIA GPU with up-to-date NVIDIA drivers (`nvidia-smi` works on the host).
2. [**Docker Engine**](https://docs.docker.com/engine/install/) + [**Docker Compose v2**](https://docs.docker.com/compose/install/).
3. [**NVIDIA Container Toolkit**](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed and configured (`sudo nvidia-ctk runtime configure --runtime=docker && sudo systemctl restart docker`).

Verify Docker can access your NVIDIA GPU:
```bash
docker run --rm --gpus all nvidia/cuda:12.4.1-base-ubuntu22.04 nvidia-smi
```

Launch VisionOps Studio with full GPU acceleration (`docker/Dockerfile.gpu` builds the React UI, installs FFmpeg, CUDA 12.4 PyTorch, Ultralytics, Transformers, and `onnxruntime-gpu`):
```bash
# 1. (Optional) Pre-download default open-source models into ./models/ on your host
docker compose -f compose.yaml -f compose.gpu.yaml run --rm api \
  visionops-download-models --models-dir /app/models --only all

# 2. Start API + GPU Worker + Built UI on http://127.0.0.1:8080
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

**Customizing host directories (videos, outputs, models):**
```bash
VISIONOPS_INPUT_HOST=/mnt/nas/videos \
VISIONOPS_OUTPUT_HOST=/mnt/nas/visionops_out \
VISIONOPS_MODELS_HOST=/mnt/fast_ssd/models \
docker compose -f compose.yaml -f compose.gpu.yaml up --build
```

Confirm GPU acceleration is active in the running container:
```bash
curl http://127.0.0.1:8080/api/v1/devices
# Expected: {"gpu_available": true, "mode": "cuda", "devices": ["cuda:0"], "note": "NVIDIA CUDA GPU detected."}
```

### Option 3: Linux & macOS 1-Command Local Installer (Auto CUDA / Apple Silicon MPS)
```bash
./scripts/install_local.sh        # Auto-detects NVIDIA CUDA (Linux), Apple Silicon MPS (macOS), or CPU
./scripts/install_local.sh --gpu  # Force CUDA 12.4 PyTorch + onnxruntime-gpu
./scripts/install_local.sh --cpu  # Force CPU-only stack

# Launch desktop studio (API + worker + UI)
.venv/bin/python -m visionops.desktop
```

### Option 4: Build from Source (Developers)
**Prerequisites:** Python 3.12+, Node.js 20+, and `ffmpeg`/`ffprobe`.

```bash
# 1. Create & activate virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev,ai]"         # Use ".[dev,gpu]" for onnxruntime-gpu

# 2. Build the React UI (served directly by FastAPI)
npm --prefix frontend install
npm --prefix frontend run build

# 3. Download default models (SAM 2, Depth Anything V2, Grounding DINO, RT-DETR)
visionops-download-models --only all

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

- **Medium Deep Dive:** [Inside VisionOps Studio: Building a Self-Hosted, MCP-Native Computer Vision Workspace with Safe Recursive Self-Improvement](https://medium.com/@nikhilfrancisgiji/inside-visionops-studio-building-a-self-hosted-mcp-native-computer-vision-workspace-with-safe-c1abae9925bb)
- **User & Developer Docs:** [Getting Started](docs/getting-started.md) · [Workflows Guide](docs/workflows.md) · [Python SDK](docs/sdk.md) · [REST API & CLI](docs/api-and-cli.md)
- **Architecture & Deep Dive:** [Architecture & Technical Deep Dive (Medium-Ready)](docs/ARCHITECTURE_AND_DEEP_DIVE.md) · [ARCHITECTURE.md](ARCHITECTURE.md) · [MODEL_COMPATIBILITY.md](MODEL_COMPATIBILITY.md) · [HARDWARE_COMPATIBILITY.md](HARDWARE_COMPATIBILITY.md) · [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
- **Security & Governance:** [SECURITY.md](SECURITY.md) · [THREAT_MODEL.md](THREAT_MODEL.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md)
- **Roadmap:** [Engineering Feature Matrix](docs/engineering/FEATURE_MATRIX_BY_VERSION.md) · [Product Roadmap & Ship Criteria](docs/product/PRODUCT_ROADMAP_AND_SHIP_CRITERIA.md)

## Auto-Labeling Models & Citations

VisionOps Studio integrates open-source foundation models for inference-only auto-labeling and diagnostics. **No model weights are packaged in this repository or its release binaries**; weights are downloaded directly from their official upstream repositories subject to each model's respective license:

| Studio | Model / Method | Upstream Checkpoint / Repo | Citation | License |
|---|---|---|---|---|
| **Auto Segment** | **SAM 2** (Hiera Large) | [`facebook/sam2-hiera-large`](https://huggingface.co/facebook/sam2-hiera-large) | Ravi et al., *"SAM 2: Segment Anything in Images and Videos"*, Meta AI (2024) | Apache-2.0 |
| **Auto Segment** *(Optional · Gated)* | **SAM 3** | [`facebook/sam3`](https://huggingface.co/facebook/sam3) | Meta AI *(requires Hugging Face access approval & `HF_TOKEN`)* | Upstream Meta License |
| **Auto Segment** *(Optional · Gated)* | **DINOv3** (ViT-L/16) | [`facebook/dinov3-vitl16-pretrain-lvd1689m`](https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m) | Meta AI *(requires Hugging Face access approval & `HF_TOKEN`)* | Upstream Meta License |
| **Auto Depth & Live Depth** | **Depth Anything V2** (Small Relative & Metric Large) | [`depth-anything/Depth-Anything-V2-Small-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) · [`Depth-Anything-V2-Metric-Outdoor-Large-hf`](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf) | Yang et al., *"Depth Anything V2"*, NeurIPS 2024 | Apache-2.0 *(Small)* / CC-BY-NC-4.0 *(Large/Metric — check upstream card)* |
| **Auto Detect** | **Grounding DINO** (Tiny) | [`IDEA-Research/grounding-dino-tiny`](https://huggingface.co/IDEA-Research/grounding-dino-tiny) | Liu et al., *"Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection"*, ECCV 2024 | Apache-2.0 |
| **Auto Detect** | **RT-DETR** (Large) | [`ultralytics/assets` (`rtdetr-l.pt`)](https://github.com/ultralytics/assets) | Zhao et al., *"DETRs Beat YOLOs on Real-time Object Detection"*, CVPR 2024 | Apache-2.0 *(weights via Ultralytics runtime — verify AGPL/commercial terms)* |
| **Model Evaluation & Self-Optimizer** | **TIDE** Error Diagnostics | [TIDE Methodology](https://arxiv.org/abs/2008.08115) | Bolya et al., *"TIDE: A General Toolbox for Identifying Object Detection Errors"*, ECCV 2020 | MIT |

## License

Licensed under the [Apache License 2.0](LICENSE).
