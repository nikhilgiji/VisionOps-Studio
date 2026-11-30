# Getting Started & Configuration (`V2.0`)

VisionOps Studio is a **self-hosted, open-source (Apache-2.0)** computer vision engineering workspace for data engineering, automatic labeling, inference evaluation, and model conversion.

!!! note "Hard Scope Boundary"
    VisionOps Studio **never trains or fine-tunes models**. Train your models externally (PyTorch, Ultralytics, Hugging Face, etc.) and bring your saved weights (`.pt`, `.onnx`, `.safetensors`, `.jit`, `.gguf`, etc.) into VisionOps Studio for data prep, auto-labeling, live video inference, TIDE evaluation, and conversion.

---

## 1. Quickstart: Desktop Executable (macOS / Windows / Linux)

1. Download the latest executable from [GitHub Releases](https://github.com/nikhilgiji/visionops-studio/releases).
2. Double-click or run the executable. It starts the FastAPI backend, durable background worker, and opens `http://127.0.0.1:8080` in your browser.
3. **Automatic First-Run Model Bootstrap:**
   - Model weights are **never packaged** inside the executable or git repository.
   - On first launch, VisionOps Studio automatically downloads the default open-source models into `./models/` in a background thread while the UI opens immediately:
     - **Auto Segment:** `sam2.1_hiera_large.pt`
     - **Auto Depth:** `depth_anything_v2_vits.pth` & `depth_anything_v2_metric_vkitti_vitl.pth`
     - **Auto Detect:** `grounding-dino-tiny/` & `rtdetr-l.pt`
   - To **opt out** of automatic model downloads on startup, set:
     ```bash
     export VISIONOPS_SKIP_DEFAULT_MODEL_DOWNLOAD=true
     ```

---

## 2. Quickstart: Running from Source (Developers)

### Prerequisites
- **Python 3.12+** (with `uv` or `venv`)
- **Node.js 20+** (for building the React/TypeScript frontend)
- **FFmpeg** (`brew install ffmpeg` on macOS, `apt install ffmpeg` on Ubuntu)

### Install & Launch
```bash
git clone https://github.com/nikhilgiji/visionops-studio.git
cd visionops-studio

# 1. Create virtualenv & install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Download default open-source models into ./models/ (optional)
python -m visionops.download_models --all

# 3. Build the React frontend
npm --prefix frontend install
npm --prefix frontend run build

# 4. Start the API + UI server (terminal 1)
uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080 --reload

# 5. Start the durable background worker (terminal 2)
python -m visionops.jobs.worker
```

Open `http://127.0.0.1:8080` in your browser.

---

## 3. Downloading Default Models Manually

You can download all default models or a single model family at any time:

```bash
# Download all public default models
python -m visionops.download_models --all

# Download only a specific model
python -m visionops.download_models --only sam2
python -m visionops.download_models --only depth
python -m visionops.download_models --only depth-metric
python -m visionops.download_models --only grounding-dino
python -m visionops.download_models --only rtdetr
```

### Gated Meta Models (`SAM 3` & `DINOv3`)
`facebook/sam3` and `facebook/dinov3-vitl16-pretrain-lvd1689m` are gated on Hugging Face. After accepting Meta's license on Hugging Face, set `HF_TOKEN` before running the downloader:

```bash
export HF_TOKEN=hf_your_token_here
python -m visionops.download_models --only sam3
python -m visionops.download_models --only dinov3
```

---

## 4. Environment Variables Reference (`.env`)

Create a `.env` file in the project root (gitignored) to customize paths, security boundaries, and model defaults:

| Variable | Default | Description |
|---|---|---|
| `VISIONOPS_HOST` | `127.0.0.1` | Bind host for FastAPI server |
| `VISIONOPS_PORT` | `8080` | Bind port for FastAPI server |
| `VISIONOPS_INPUT_ROOT` | `./data/input` | Approved read-only input root for videos & images |
| `VISIONOPS_OUTPUT_ROOT` | `./data/output` | Approved writable output root for extracted frames, overlays, & exports |
| `VISIONOPS_STATE_DIR` | `./var/state` | Durable SQLite job queue & MLflow-style run store directory |
| `VISIONOPS_ALLOW_LOCAL_ABSOLUTE_PATHS` | `false` | Set `true` on your local desktop to allow pasting full output paths like `/Users/you/Downloads/out` in any Output Folder box. Keep `false` on multi-user servers. |
| `VISIONOPS_MAX_UPLOAD_BYTES` | `524288000` (500 MB) | Maximum streaming video upload size |
| `VISIONOPS_SAM2_CHECKPOINT` | `./models/sam2.1_hiera_large.pt` | Override default SAM 2 checkpoint path |
| `VISIONOPS_SAM2_CONFIG` | `sam2_hiera_l.yaml` | Override SAM 2 Hydra config name |
| `VISIONOPS_SKIP_DEFAULT_MODEL_DOWNLOAD` | `false` | Set `true` to disable automatic first-run model download in desktop executable |
| `HF_TOKEN` | *(unset)* | Hugging Face token for downloading gated models (`SAM 3`, `DINOv3`) |
| `POSTGRES_PASSWORD` | *(required in compose)* | Password for PostgreSQL when using `compose.yaml` |
