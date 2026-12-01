"""Versioned sequential Pipeline Runner (VO-017 / AT-13)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from visionops import __version__
from visionops.core.datasets.builder import build_dataset_split
from visionops.core.datasets.qc import run_dataset_qc
from visionops.core.image.transform import ImageTransformConfig, transform_image_batch
from visionops.core.video.extract import ExtractionConfig, extract_frames
from visionops.core.video.naming import NamingConfig
from visionops.storage.roots import SafeRootManager


def run_sequential_pipeline(
    roots: SafeRootManager,
    *,
    name: str,
    input_root_alias: str,
    source_video_path: str,
    output_root_alias: str,
    output_relative_dir: str,
    stages: list[dict[str, Any]],
    output_absolute_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute a deterministic multi-stage pipeline without calling an LLM."""
    started = time.perf_counter()
    if output_absolute_dir is not None:
        base_out = output_absolute_dir.expanduser().resolve()
        out_root_path = base_out
    else:
        base_out = roots.resolve(output_root_alias, output_relative_dir, require_writable=True)
        out_root_path = roots.resolve(output_root_alias, "", require_writable=True)
    base_out.mkdir(parents=True, exist_ok=True)

    stage_results: list[dict[str, Any]] = []
    current_image_paths: list[tuple[Path, str]] = []

    for idx, stage in enumerate(stages):
        op = stage["operation"]
        params = stage.get("params", {})
        t0 = time.perf_counter()

        if op == "video.extract":
            src = roots.resolve(input_root_alias, source_video_path, require_writable=False)
            stage_dir = base_out / f"stage_{idx:02d}_extract"
            cfg = ExtractionConfig(
                mode=params.get("mode", "every_nth"),
                every_nth=int(params.get("every_nth", 10)),
                target_fps=float(params.get("target_fps", 2.0)),
                naming=NamingConfig(image_format=params.get("image_format", "jpg")),
            )
            res = extract_frames(src, source_video_path, stage_dir, cfg)
            current_image_paths = [
                (p, p.relative_to(out_root_path).as_posix() if p.is_relative_to(out_root_path) else str(p))
                for p in sorted(stage_dir.glob(f"*.{cfg.naming.image_format}"))
            ]
            stage_results.append(
                {
                    "stage_index": idx,
                    "operation": op,
                    "status": "completed",
                    "frames_extracted": res.frames_extracted,
                    "elapsed_seconds": round(time.perf_counter() - t0, 4),
                }
            )

        elif op == "image.transform":
            if not current_image_paths:
                raise ValueError("image.transform requires images from a previous stage")
            stage_dir = base_out / f"stage_{idx:02d}_transform"
            t_cfg = ImageTransformConfig(
                resize_mode=params.get("resize_mode", "letterbox"),
                width=params.get("width", 640),
                height=params.get("height", 640),
                rotate_deg=int(params.get("rotate_deg", 0)),
                color_mode=params.get("color_mode", "keep"),
                output_format=params.get("output_format", "jpg"),
            )
            res = transform_image_batch(current_image_paths, stage_dir, t_cfg)
            current_image_paths = [
                (p, p.relative_to(out_root_path).as_posix() if p.is_relative_to(out_root_path) else str(p))
                for p in sorted(stage_dir.glob(f"*.{t_cfg.output_format}"))
            ]
            stage_results.append(
                {
                    "stage_index": idx,
                    "operation": op,
                    "status": "completed",
                    "images_processed": res["total_images_processed"],
                    "elapsed_seconds": round(time.perf_counter() - t0, 4),
                }
            )

        elif op == "dataset.qc":
            if not current_image_paths:
                raise ValueError("dataset.qc requires images from a previous stage")
            stage_dir = base_out / f"stage_{idx:02d}_qc"
            qc = run_dataset_qc(
                current_image_paths,
                output_dir=stage_dir,
                blur_threshold=float(params.get("blur_threshold", 15.0)),
            )
            stage_results.append(
                {
                    "stage_index": idx,
                    "operation": op,
                    "status": "completed",
                    "summary": qc["summary"],
                    "elapsed_seconds": round(time.perf_counter() - t0, 4),
                }
            )

        elif op == "dataset.split":
            if not current_image_paths:
                raise ValueError("dataset.split requires images from a previous stage")
            stage_dir = base_out / f"stage_{idx:02d}_split"
            split = build_dataset_split(
                [rel for _, rel in current_image_paths],
                stage_dir,
                train_ratio=float(params.get("train_ratio", 0.7)),
                val_ratio=float(params.get("val_ratio", 0.2)),
                test_ratio=float(params.get("test_ratio", 0.1)),
                seed=int(params.get("seed", 42)),
                group_by_source=bool(params.get("group_by_source", False)),
            )
            stage_results.append(
                {
                    "stage_index": idx,
                    "operation": op,
                    "status": "completed",
                    "counts": split["counts"],
                    "elapsed_seconds": round(time.perf_counter() - t0, 4),
                }
            )
        else:
            raise ValueError(f"Unsupported pipeline stage operation: {op!r}")

    report = {
        "schema_version": 1,
        "app_version": __version__,
        "pipeline_name": name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_elapsed_seconds": round(time.perf_counter() - started, 4),
        "stages": stage_results,
    }
    (base_out / "pipeline_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
