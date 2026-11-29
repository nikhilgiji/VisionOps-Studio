# Changelog

All notable changes to **VisionOps Studio** are documented in this file.

## [1.0.0] - 2026-11-29

### Added
- **Enterprise Studio UI:** Dark-slate sidebar, Overview Dashboard with KPI cards, 2-column split-pane studios, visual thumbnail picker, and expandable artifact gallery.
- **Video Studio (`VO-002`):** Streaming multi-file browser upload (with configurable size cap & UTF-8 filename support), subfolder scanning, `ffprobe` inspection, deterministic `every_nth` and `fps` extraction, live filename preview, and atomic manifests (`manifest.json`, `manifest.csv`, `COMPLETE.json`).
- **Image Studio (`VO-003`):** Batch EXIF-aware resize (`exact`/`fit`/`letterbox`), rotate, flip, color conversion, format export (`JPG`/`PNG`/`WEBP`), and inverse-coordinate provenance.
- **Safe File Manager (`VO-004`):** Dry-run batch rename plans with collision detection and two-phase atomic execution.
- **Dataset Builder & QC (`VO-005`, `VO-006`):** Zero-copy source-grouped `train`/`val`/`test` manifest splits and automated corruption, exact SHA-256 duplicate, and sharpness/blur QC.
- **Sequential Pipeline Runner (`VO-017`):** Deterministic 4-stage pipeline (`Extract → Transform → QC → Split`).
- **Versioned Presets (`JOB-008`):** Built-in and custom reusable presets via `/api/v1/presets`.
- **Segmentation & Label Studio Export (`VO-007`–`010`):** `SegmentationAdapter` protocol, `SAM2Adapter`, capability registry, and normalized `[0, 100]` `polygonlabels` JSON exporter.
- **Conversion Studio (`VO-011`):** PyTorch → ONNX exporter with ONNX Runtime parity check and live capability detection.
- **Durable Jobs, Storage & Python SDK (`VO-014`, `VO-016`, `VO-044`):** SQLite + PostgreSQL support, optional S3/MinIO connector, CLI benchmark harness, lightweight `VisionOps` Python SDK, and **Copy as Python**.
- **Open-Source Packaging (`VO-028`):** Apache-2.0 `LICENSE`, GitHub Actions CI, Docker Compose (SQLite & PostgreSQL profiles), and macOS/Linux/Windows install scripts.
