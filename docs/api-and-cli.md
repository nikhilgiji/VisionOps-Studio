# REST API & CLI Reference

Interactive OpenAPI / Swagger documentation is available live at **`http://127.0.0.1:8080/docs`** whenever the server is running.

## Key REST Endpoints (`/api/v1`)

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/v1/health/live`, `/health/ready` | Liveness and FFmpeg/root/DB readiness checks |
| `GET` | `/api/v1/roots`, `/sources`, `/images` | List approved roots and scan videos/images |
| `POST` | `/api/v1/videos/uploads?filename=...` | Streaming video upload with size cap (`413` on overflow) |
| `POST` | `/api/v1/videos/probe` | Inspect video stream metadata via `ffprobe` |
| `POST` | `/api/v1/preview/names` | Live filename preview using shared naming logic |
| `POST` | `/api/v1/jobs` | Submit durable `video.extract` or `image.transform` job (`Idempotency-Key`) |
| `GET` | `/api/v1/jobs`, `/jobs/{id}` | List jobs or inspect durable job state & timings |
| `POST` | `/api/v1/jobs/{id}/cancel`, `/retry` | Cooperative cancel or explicit retry |
| `GET` | `/api/v1/jobs/{id}/artifacts`, `/files/{path}` | Root-scoped artifact listing and safe file download |
| `GET/POST/DELETE` | `/api/v1/presets` | Built-in and custom versioned workflow presets |
| `POST` | `/api/v1/datasets/split`, `/datasets/qc` | Source-grouped splits and corruption/duplicate/blur QC |
| `POST` | `/api/v1/files/rename/preview`, `/execute` | Dry-run batch rename plan and two-phase execution |
| `POST` | `/api/v1/pipelines/run` | Execute deterministic multi-stage sequential pipeline |
| `GET` | `/api/v1/models`, `/conversion/capabilities` | Honest segmentation model & conversion runtime registries |
| `POST` | `/api/v1/exports/label-studio` | Export canonical polygons to Label Studio JSON |

## CLI Commands

```bash
# Start durable background worker
visionops worker

# Standalone video frame extraction
visionops extract <source_video> <output_dir> --mode every_nth --every-nth 10 --format jpg

# Repeatable stage-by-stage benchmark
visionops benchmark <source_video> --warmup 1 --runs 3
```
