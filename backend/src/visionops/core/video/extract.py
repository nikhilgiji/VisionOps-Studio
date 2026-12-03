"""Safe ffprobe metadata extraction and deterministic ffmpeg frame extraction."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from visionops import __version__
from visionops.core.video.naming import NamingConfig, format_frame_filename


@dataclass(frozen=True)
class VideoMetadata:
    width: int | None
    height: int | None
    duration_seconds: float | None
    avg_fps: float | None
    codec: str | None
    pixel_format: str | None
    nb_frames: int | None
    size_bytes: int


@dataclass(frozen=True)
class ExtractionConfig:
    mode: str = "every_nth"  # "every_nth" | "fps"
    every_nth: int = 10
    target_fps: float = 2.0
    offset: int = 0
    naming: NamingConfig = NamingConfig()


@dataclass(frozen=True)
class ExtractionResult:
    source_relative_path: str
    output_dir: str
    frames_extracted: int
    elapsed_seconds: float
    manifest_json: str
    manifest_csv: str
    complete_marker: str


def _parse_rational(value: str | None) -> float | None:
    if not value or value == "0/0":
        return None
    if "/" in value:
        num_s, den_s = value.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return num / den if den != 0 else None
        except ValueError:
            return None
    try:
        return float(value)
    except ValueError:
        return None


def probe_video(path: Path, timeout_seconds: int = 20) -> VideoMetadata:
    cmd = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,codec_name,pix_fmt,avg_frame_rate,nb_frames,duration",
        "-show_entries", "format=duration,size",
        "-of", "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_seconds, check=False)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "FFmpeg/ffprobe not found on system PATH. Install FFmpeg "
            "(Windows: 'winget install Gyan.FFmpeg', macOS: 'brew install ffmpeg', Linux: 'sudo apt install ffmpeg') "
            "and restart VisionOps Studio."
        ) from exc
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {proc.stderr.strip() or 'unknown error'}")

    payload = json.loads(proc.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError("No video stream found in file")

    stream = streams[0]
    fmt = payload.get("format") or {}

    duration_raw = stream.get("duration") or fmt.get("duration")
    duration = float(duration_raw) if duration_raw not in (None, "N/A") else None
    nb_frames_raw = stream.get("nb_frames")
    nb_frames = int(nb_frames_raw) if nb_frames_raw not in (None, "N/A") else None

    return VideoMetadata(
        width=int(stream["width"]) if stream.get("width") is not None else None,
        height=int(stream["height"]) if stream.get("height") is not None else None,
        duration_seconds=duration,
        avg_fps=_parse_rational(stream.get("avg_frame_rate")),
        codec=stream.get("codec_name"),
        pixel_format=stream.get("pix_fmt"),
        nb_frames=nb_frames,
        size_bytes=path.stat().st_size,
    )


def extract_frames(
    source_path: Path,
    source_relative_path: str,
    output_dir: Path,
    config: ExtractionConfig,
    *,
    is_cancelled: Callable[[], bool] | None = None,
) -> ExtractionResult:
    started = time.perf_counter()
    meta = probe_video(source_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = output_dir / f".staging_{int(time.time() * 1000)}"
    staging_dir.mkdir(parents=True, exist_ok=True)

    ext = config.naming.image_format.lower().lstrip(".")
    if ext not in {"jpg", "jpeg", "png", "webp"}:
        ext = "jpg"

    if config.mode == "every_nth":
        step = max(1, int(config.every_nth))
        offset = max(0, int(config.offset))
        vf = f"select='gte(n,{offset})*not(mod(n-{offset},{step}))'"
        vsync_args = ["-vsync", "vfr"]
    elif config.mode == "fps":
        fps_val = max(0.01, float(config.target_fps))
        vf = f"fps={fps_val}"
        vsync_args = []
    else:
        raise ValueError(f"Unsupported sampling mode: {config.mode!r}")

    raw_pattern = str(staging_dir / f"raw_%08d.{ext}")
    cmd = [
        "ffmpeg",
        "-y",
        "-v", "error",
        "-i", str(source_path),
        "-vf", vf,
        *vsync_args,
        raw_pattern,
    ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        while proc.poll() is None:
            if is_cancelled and is_cancelled():
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                shutil.rmtree(staging_dir, ignore_errors=True)
                raise InterruptedError("Extraction cancelled by user")
            time.sleep(0.1)

        _, stderr = proc.communicate()
        if proc.returncode != 0:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise RuntimeError(f"ffmpeg failed: {stderr.strip() or 'unknown error'}")

        raw_files = sorted(staging_dir.glob(f"raw_*.{ext}"))
        records: list[dict] = []
        for idx, raw_file in enumerate(raw_files):
            final_name = format_frame_filename(source_path.stem, idx, config.naming, output_dir=output_dir)
            final_path = output_dir / final_name
            raw_file.replace(final_path)
            records.append(
                {
                    "sequence_index": idx,
                    "source_relative_path": source_relative_path,
                    "output_filename": final_name,
                    "size_bytes": final_path.stat().st_size,
                    "format": ext,
                }
            )

        elapsed = round(time.perf_counter() - started, 4)
        now_utc = datetime.now(timezone.utc).isoformat()

        manifest = {
            "schema_version": 1,
            "app_version": __version__,
            "created_at_utc": now_utc,
            "hash_policy": "fast_metadata_r0_no_sha256",
            "source_relative_path": source_relative_path,
            "source_metadata": asdict(meta),
            "config": asdict(config),
            "frames_extracted": len(records),
            "elapsed_seconds": elapsed,
            "frames": records,
        }

        manifest_json_path = output_dir / "manifest.json"
        tmp_json = staging_dir / "manifest.json"
        tmp_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        tmp_json.replace(manifest_json_path)

        manifest_csv_path = output_dir / "manifest.csv"
        tmp_csv = staging_dir / "manifest.csv"
        with tmp_csv.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=["sequence_index", "source_relative_path", "output_filename", "size_bytes", "format"],
            )
            writer.writeheader()
            writer.writerows(records)
        tmp_csv.replace(manifest_csv_path)

        complete_path = output_dir / "COMPLETE.json"
        tmp_complete = staging_dir / "COMPLETE.json"
        tmp_complete.write_text(
            json.dumps({"completed_at_utc": now_utc, "frames_extracted": len(records)}, indent=2),
            encoding="utf-8",
        )
        tmp_complete.replace(complete_path)

        return ExtractionResult(
            source_relative_path=source_relative_path,
            output_dir=str(output_dir),
            frames_extracted=len(records),
            elapsed_seconds=elapsed,
            manifest_json=str(manifest_json_path),
            manifest_csv=str(manifest_csv_path),
            complete_marker=str(complete_path),
        )
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)
