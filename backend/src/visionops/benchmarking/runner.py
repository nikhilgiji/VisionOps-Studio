"""Reproducible stage-by-stage benchmark harness (VO-014 / AT-11)."""

from __future__ import annotations

import json
import os
import platform
import shutil
import statistics
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from visionops import __version__
from visionops.core.video.extract import ExtractionConfig, extract_frames, probe_video


@dataclass(frozen=True)
class TrialMeasurement:
    trial_index: int
    is_warmup: bool
    probe_seconds: float
    extract_and_write_seconds: float
    total_e2e_seconds: float
    frames_extracted: int
    frames_per_second: float
    output_bytes: int


def _ffmpeg_version() -> str:
    try:
        out = subprocess.check_output(["ffmpeg", "-version"], text=True, stderr=subprocess.STDOUT)
        return out.splitlines()[0].strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def run_benchmark(
    source_path: Path,
    output_root: Path,
    config: ExtractionConfig,
    *,
    warmup_runs: int = 1,
    measured_runs: int = 3,
    keep_outputs: bool = False,
) -> dict:
    if not source_path.exists() or not source_path.is_file():
        raise FileNotFoundError(f"Benchmark source not found: {source_path}")

    run_id = f"bench_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    bench_dir = output_root / ".benchmarks" / run_id
    bench_dir.mkdir(parents=True, exist_ok=True)

    meta = probe_video(source_path)
    trials: list[TrialMeasurement] = []

    try:
        total_runs = warmup_runs + measured_runs
        for i in range(total_runs):
            is_warmup = i < warmup_runs
            trial_dir = bench_dir / f"trial_{i:02d}"

            t_start = time.perf_counter()
            t_probe_0 = time.perf_counter()
            _ = probe_video(source_path)
            probe_s = time.perf_counter() - t_probe_0

            t_ext_0 = time.perf_counter()
            res = extract_frames(
                source_path=source_path,
                source_relative_path=source_path.name,
                output_dir=trial_dir,
                config=config,
            )
            ext_s = time.perf_counter() - t_ext_0
            total_s = time.perf_counter() - t_start

            out_bytes = _dir_size_bytes(trial_dir)
            fps_rate = res.frames_extracted / total_s if total_s > 0 else 0.0

            trials.append(
                TrialMeasurement(
                    trial_index=i,
                    is_warmup=is_warmup,
                    probe_seconds=round(probe_s, 4),
                    extract_and_write_seconds=round(ext_s, 4),
                    total_e2e_seconds=round(total_s, 4),
                    frames_extracted=res.frames_extracted,
                    frames_per_second=round(fps_rate, 2),
                    output_bytes=out_bytes,
                )
            )
    finally:
        if not keep_outputs:
            shutil.rmtree(bench_dir, ignore_errors=True)

    measured = [t for t in trials if not t.is_warmup]
    e2e_values = [t.total_e2e_seconds for t in measured]
    fps_values = [t.frames_per_second for t in measured]

    return {
        "schema_version": 1,
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "app_version": __version__,
            "os": platform.platform(),
            "machine": platform.machine(),
            "python_version": platform.python_version(),
            "cpu_count": os.cpu_count(),
            "gpu_available": False,
            "ffmpeg_version": _ffmpeg_version(),
            "storage_context": "local_filesystem_not_company_nas",
            "cache_note": "OS page cache warm after warmup_runs; shared NAS cache not applicable.",
        },
        "workload": {
            "source_name": source_path.name,
            "source_metadata": asdict(meta),
            "config": asdict(config),
            "warmup_runs": warmup_runs,
            "measured_runs": measured_runs,
        },
        "summary": {
            "sample_count": len(measured),
            "frames_extracted_per_run": measured[0].frames_extracted if measured else 0,
            "e2e_median_seconds": round(statistics.median(e2e_values), 4) if e2e_values else None,
            "e2e_min_seconds": round(min(e2e_values), 4) if e2e_values else None,
            "e2e_max_seconds": round(max(e2e_values), 4) if e2e_values else None,
            "throughput_median_fps": round(statistics.median(fps_values), 2) if fps_values else None,
        },
        "trials": [asdict(t) for t in trials],
    }


def save_benchmark_report(report: dict, report_path: Path) -> Path:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path
