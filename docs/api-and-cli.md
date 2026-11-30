# REST API & CLI Reference (`V2.0`)

Interactive OpenAPI / Swagger docs are always available at `http://127.0.0.1:8080/docs` while VisionOps Studio is running.

---

## CLI Commands

| Command | Purpose |
|---|---|
| `uvicorn visionops.api.app:create_app --factory --host 127.0.0.1 --port 8080` | Start FastAPI backend + React UI |
| `python -m visionops.jobs.worker` | Start durable background job worker |
| `python -m visionops.download_models --all` | Download all default open-source models into `./models/` |
| `python -m visionops.download_models --only <name>` | Download a single model (`sam2`, `sam3`, `dinov3`, `depth`, `depth-metric`, `grounding-dino`, `rtdetr`) |
| `python -m visionops.desktop` | Launch all-in-one desktop mode (API + worker + browser + auto model bootstrap) |

---

## REST API Endpoints

### Health, Devices & Storage
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/api/v1/health/ready` | Readiness check (FFmpeg + roots mounted) |
| `GET` | `/api/v1/devices` | Compute device summary (CUDA / Apple MPS / CPU) |
| `GET` | `/api/v1/sources` | List videos in `input/` |
| `POST` | `/api/v1/videos/uploads?filename=...` | Streaming video upload to `input/` |
| `GET` | `/api/v1/images` | List indexed images in `output/` or `input/` |
| `GET` | `/api/v1/media/preview` | Safe root-scoped image/video preview stream |

### Data Engine (Video, Image, Dataset, QC, Pipelines)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/videos/probe` | Probe video FPS, resolution, duration, codec |
| `POST` | `/api/v1/videos/compare/extract-hard-frame` | Synced dual-video hard-frame extraction (`VO-048`) |
| `POST` | `/api/v1/images/tile` | Tile large images with overlap (`VO-021`) |
| `POST` | `/api/v1/images/augment` | Deterministic seeded augmentations (`VO-021`) |
| `POST` | `/api/v1/datasets/split` | Source-grouped train/val/test split (`VO-005`) |
| `POST` | `/api/v1/datasets/qc` | Corruption, duplicate, & blur QC (`VO-006`) |
| `POST` | `/api/v1/datasets/doctor` | Dataset Doctor diagnostics (`VO-034`) |
| `POST` | `/api/v1/datasets/query` | SQL-like dataset metadata filter (`VO-038`) |
| `POST` | `/api/v1/pipelines/run` | Sequential 4-stage pipeline runner (`VO-017`) |
| `POST` | `/api/v1/jobs` | Submit durable background job |
| `GET` | `/api/v1/jobs/{job_id}/artifacts` | List generated images & manifests for a job |

### AI Studios (Auto Segment, Auto Depth, Auto Detect, Live Inference, TIDE, Conversion)
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/segmentation/predict` | Run SAM 2 auto-segmentation + overlay frames + Label Studio polygons |
| `GET` | `/api/v1/depth/models` | Depth model capability registry (auto-scans `./models/`) |
| `POST` | `/api/v1/depth/predict` | Generate 16-bit depth PNGs + colorized previews |
| `GET` | `/api/v1/detection/models` | Object detection model capability registry |
| `POST` | `/api/v1/detection/predict` | Run Grounding DINO or RT-DETR-Large auto bounding boxes |
| `GET` | `/api/v1/inference/models` | List uploaded models & YAML/JSON configs in `./models/` |
| `POST` | `/api/v1/inference/models/upload?filename=...` | Atomic upload of model weights to `./models/` |
| `POST` | `/api/v1/inference/configs/upload?filename=...` | Atomic upload of YAML/JSON/TOML configs to `./models/` |
| `POST` | `/api/v1/inference/run` | Run Live Video Inference (single video or folder) with input-size validation/auto-resize |
| `GET` | `/api/v1/inference/runs` | List MLflow-style tracked inference runs |
| `GET` | `/api/v1/inference/runs/{run_id}/export?fmt=csv\|json\|html` | Export per-frame CSV, JSON, or Interactive Plotly HTML dashboard |
| `POST` | `/api/v1/evaluation/tide` | Run TIDE object detection error diagnostics (`VO-040`) |
| `GET` | `/api/v1/conversion/capabilities` | Honest runtime check (`torch`, `onnx`, `onnxruntime`, `tensorrt`, `cuda`) |
| `POST` | `/api/v1/conversion/convert` | Convert `.pt` → ONNX / PyTorch JIT / TorchScript / CoreML (`fp32`/`fp16`/`int8`) |

### Integrations Hub, Agent & Advisors
| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/integrations/s3/list` | List objects in MinIO / S3 bucket |
| `POST` | `/api/v1/integrations/s3/download` | Download S3 object into `input/` |
| `POST` | `/api/v1/integrations/s3/upload` | Upload local file to MinIO / S3 |
| `POST` | `/api/v1/integrations/label-studio/push` | Push tasks & polygon predictions to Label Studio |
| `POST` | `/api/v1/integrations/mlflow/push` | Sync tracked inference run to external MLflow server |
| `POST` | `/api/v1/sql/export-manifest` | Export manifests & predictions to SQLite / PostgreSQL / MySQL |
| `GET` | `/api/v1/mcp/manifest` | MCP tool & resource manifest discovery |
| `POST` | `/api/v1/agent/plan` | Generate VisionOps Agent plan (BYOM Ollama/vLLM/OpenAI/Gemini) |
| `POST` | `/api/v1/agent/execute` | Execute approved VisionOps Agent plan |
| `POST` | `/api/v1/advisors/eval-arena` | Run Agent Eval Arena safety suite (`VO-035`) |
| `POST` | `/api/v1/active-learning/prioritize` | Prioritize uncertain predictions for review (`VO-035`) |
