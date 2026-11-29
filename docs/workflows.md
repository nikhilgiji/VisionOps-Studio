# Workflows Guide

## Video Studio
- **Inputs:** Browse any subfolder inside `VISIONOPS_INPUT_ROOT` or upload videos directly via `+ Upload Video(s)`.
- **Sampling Modes:**
  - `every_nth`: Extracts every Nth decoded frame with configurable offset.
  - `fps`: Presentation-time sampling at a target frames-per-second rate.
- **Outputs:** Every run writes atomically via a staging folder and produces `manifest.json`, `manifest.csv`, and `COMPLETE.json`.

## Image Studio
- **Visual Selection:** Displays lazy-loaded thumbnails from `output` or `input`.
- **Transforms:** EXIF auto-orientation, Resize (`none`, `exact`, `fit`, `letterbox`), Rotate (`0°/90°/180°/270°`), Flip H/V, Color (`keep`/`RGB`/`grayscale`), and Format (`JPG`/`PNG`/`WEBP`).
- **Coordinate Provenance:** Records `orig_width`, `orig_height`, `scale_x`, `scale_y`, `pad_left`, and `pad_top` per image in `manifest.json` so downstream annotations map cleanly back to original coordinates.

## Dataset Builder & QC
- **Source-Grouped Splits:** Groups frames by source video stem (e.g., `vidA_0001.jpg`, `vidA_0002.jpg`) so frames from the same video never leak across `train`, `val`, and `test`. Writes `split_manifest.json` and `split_manifest.csv` without duplicating image files.
- **Dataset QC:** Checks every image for unreadable/corrupt bytes, exact SHA-256 duplicates, and low edge-variance sharpness/blur.

## Pipelines & Safe File Manager
- **4-Stage Pipeline:** Chains `video.extract → image.transform → dataset.qc → dataset.split` deterministically and saves `pipeline_manifest.json`.
- **Safe Batch Rename:** Always generates a dry-run preview plan first, blocks execution if any filename collision exists, and performs two-phase atomic renames.

## Segmentation & Label Studio Export
- Exposes an honest runtime capability registry (`GET /api/v1/models`) and exports canonical polygon predictions to Label Studio's normalized `[0, 100]` `polygonlabels` JSON format (`POST /api/v1/exports/label-studio`).

## Conversion Studio
- Detects installed `torch`, `onnx`, `onnxruntime`, `tensorrt`, and `cuda` runtimes (`GET /api/v1/conversion/capabilities`) and provides `export_torch_to_onnx_and_verify(...)` for numerical parity checks.
