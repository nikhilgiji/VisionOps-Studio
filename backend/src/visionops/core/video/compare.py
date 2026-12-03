"""Side-by-Side Video Comparison & Hard-Frame Extractor (VO-048)."""

from __future__ import annotations

import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from visionops.core.video.naming import bound_assembled_filename, sanitize_filename_component


def _ffmpeg_extract_single(video_path: Path, timestamp_seconds: float, dest: Path) -> None:
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg was not found on PATH. Ensure VisionOps Studio FFmpeg provisioning completed.")
    cmd = [
        "ffmpeg",
        "-y",
        "-v", "error",
        "-ss", f"{timestamp_seconds:.4f}",
        "-i", str(video_path),
        "-frames:v", "1",
        str(dest),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not dest.exists():
        raise RuntimeError(f"Failed to extract frame at {timestamp_seconds}s: {proc.stderr.strip() or 'no frame output'}")


def extract_hard_frame_at_timestamp(
    raw_video_path: Path,
    raw_relative_path: str,
    output_dir: Path,
    *,
    timestamp_seconds: float,
    prefix: str = "hard",
    image_format: str = "jpg",
    pred_video_path: Path | None = None,
    pred_relative_path: str | None = None,
    pred_output_dir: Path | None = None,
    failure_reason: str = "unspecified",
) -> dict:
    """Extract synced full-resolution frames at an exact timestamp from raw (and optionally predicted) videos."""
    if timestamp_seconds < 0:
        raise ValueError("timestamp_seconds must be >= 0")

    output_dir.mkdir(parents=True, exist_ok=True)
    ext = image_format.lower().lstrip(".")
    if ext not in {"jpg", "jpeg", "png", "webp"}:
        ext = "jpg"

    safe_prefix = sanitize_filename_component(prefix, fallback="hard") if prefix else ""
    safe_stem = sanitize_filename_component(raw_video_path.stem, fallback="video")
    ts_ms = int(round(timestamp_seconds * 1000))
    ts_token = f"t{ts_ms:08d}ms"
    filename = bound_assembled_filename([safe_prefix, safe_stem], ts_token, ext, output_dir=output_dir)
    dest = output_dir / filename

    counter = 1
    while dest.exists():
        filename = bound_assembled_filename([safe_prefix, safe_stem], f"{ts_token}_{counter:02d}", ext, output_dir=output_dir)
        dest = output_dir / filename
        counter += 1

    _ffmpeg_extract_single(raw_video_path, timestamp_seconds, dest)

    pred_filename: str | None = None
    if pred_video_path is not None and pred_video_path.exists() and pred_output_dir is not None:
        pred_output_dir.mkdir(parents=True, exist_ok=True)
        pred_dest = pred_output_dir / filename
        _ffmpeg_extract_single(pred_video_path, timestamp_seconds, pred_dest)
        pred_filename = filename

    record = {
        "extracted_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_video": raw_relative_path,
        "predicted_video": pred_relative_path,
        "timestamp_seconds": round(timestamp_seconds, 4),
        "failure_reason": failure_reason,
        "output_filename": filename,
        "pred_output_filename": pred_filename,
        "size_bytes": dest.stat().st_size,
    }

    manifest_path = output_dir / "hard_frames_manifest.json"
    existing: list[dict] = []
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8")).get("frames", [])
        except Exception:  # noqa: BLE001
            existing = []
    existing.append(record)
    manifest_path.write_text(
        json.dumps({"schema_version": 1, "count": len(existing), "frames": existing}, indent=2),
        encoding="utf-8",
    )

    return record
