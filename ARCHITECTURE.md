# Architecture (`ARCHITECTURE.md`)

VisionOps Studio separates the **control plane** (browser UI, REST API, Python SDK) from the **data plane** (mounted local/NAS/S3 storage and background workers).

```text
Browser UI (React/Vite) / Python SDK (httpx)
        │  JSON configs, paginated metadata, thumbnails
        ▼
FastAPI Server (/api/v1)
  ├── SafeRootManager (allowlisted input RO / output RW)
  ├── JobStore (SQLite default or PostgreSQL via VISIONOPS_DATABASE_URL)
  └── StaticFiles (serves built frontend/dist)
        │
        ▼
Durable Background Worker (`visionops worker`)
  ├── Video Studio (ffprobe + ffmpeg deterministic extraction)
  ├── Image Studio (Pillow EXIF/resize/letterbox + coordinate provenance)
  ├── Dataset Builder & QC (source-grouped splits, SHA-256 dupes, sharpness)
  ├── Sequential Pipeline Runner (multi-stage deterministic execution)
  └── Optional AI & Conversion (SAM 2 adapter, Label Studio export, ONNX parity)
```

## Key Design Principles
1. **No Model Training:** Strictly data engineering, inference-only segmentation, evaluation, and post-training conversion.
2. **Atomic Outputs:** Staging directories + `manifest.json`, `manifest.csv`, and `COMPLETE.json` markers prevent partial/corrupt datasets.
3. **Pure Core Libraries:** `backend/src/visionops/core/` has zero FastAPI/UI imports and can be invoked via CLI, worker, or tests.
