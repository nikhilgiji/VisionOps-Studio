# VisionOps Studio

**VisionOps Studio** is an open-source, self-hosted computer vision engineering workspace for fast video frame extraction, batch image transforms, dataset splitting & QC, inference-only segmentation export (Label Studio), and post-training model conversion (PyTorch → ONNX → TensorRT).

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Terminal 1: API + Built UI
uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080

# Terminal 2: Durable Background Worker
visionops worker
```

Open **http://127.0.0.1:8080** in your browser, or browse the interactive OpenAPI Swagger docs at **http://127.0.0.1:8080/docs**.
