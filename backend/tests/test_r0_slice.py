"""R0 acceptance tests covering AT-02, AT-03, AT-04, and AT-05."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.video.naming import NamingConfig, format_frame_filename, sanitize_filename_component
from visionops.jobs.store import JobStore
from visionops.jobs.worker import process_one_job
from visionops.storage.roots import PathSafetyError, SafeRootManager


def _make_clip(path: Path, duration: int = 10, fps: int = 30) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "error",
            "-f", "lavfi", "-i", f"testsrc2=size=320x180:rate={fps}:duration={duration}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path


def test_at03_safe_roots_and_filename_sanitization(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    roots = SafeRootManager(settings.get_roots())

    with pytest.raises(PathSafetyError):
        roots.resolve("input", "../secret.txt")
    with pytest.raises(PathSafetyError):
        roots.resolve("input", "/etc/passwd")
    with pytest.raises(PathSafetyError):
        roots.resolve("input", "file.mp4", require_writable=True)

    assert sanitize_filename_component("CON") == "_CON"
    assert sanitize_filename_component("bad/name:here?.") == "bad_name_here_"
    name = format_frame_filename("clip01", 3, NamingConfig(prefix="camA", zero_pad=4, image_format="png"))
    assert name == "camA_clip01_0003.png"


def test_at02_at04_at05_end_to_end_extraction_and_durable_jobs(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    _make_clip(settings.input_root / "sample_10s_30fps.mp4", duration=10, fps=30)

    app = create_app(settings)
    client = TestClient(app)

    # Health & roots
    assert client.get("/api/v1/health/ready").json()["ready"] is True
    sources = client.get("/api/v1/sources").json()
    assert sources["count"] == 1
    rel_path = sources["items"][0]["relative_path"]

    # Probe
    probe = client.post("/api/v1/videos/probe", json={"root_alias": "input", "relative_path": rel_path})
    assert probe.status_code == 200
    assert probe.json()["metadata"]["width"] == 320

    # Submit job with idempotency key
    payload = {
        "operation": "video.extract",
        "input_root_alias": "input",
        "output_root_alias": "output",
        "output_relative_dir": "run_every_10",
        "source_paths": [rel_path],
        "mode": "every_nth",
        "every_nth": 10,
        "offset": 0,
        "naming": {"prefix": "test", "zero_pad": 4, "image_format": "jpg"},
    }
    r1 = client.post("/api/v1/jobs", json=payload, headers={"Idempotency-Key": "idem-1"})
    assert r1.status_code == 202
    assert r1.json()["created"] is True
    job_id = r1.json()["job"]["id"]

    # Reusing same idempotency key returns same job
    r2 = client.post("/api/v1/jobs", json=payload, headers={"Idempotency-Key": "idem-1"})
    assert r2.status_code == 202
    assert r2.json()["created"] is False
    assert r2.json()["job"]["id"] == job_id

    # Process job via worker
    store = JobStore(settings.db_path)
    assert process_one_job(settings, store, worker_id="test-worker") is True

    # Verify completion, 30 frames (300 frames / every 10th), manifest, and COMPLETE.json
    job = client.get(f"/api/v1/jobs/{job_id}").json()["job"]
    assert job["status"] == "completed"
    assert job["result"]["total_frames_extracted"] == 30

    out_dir = settings.output_root / "run_every_10"
    assert (out_dir / "manifest.json").exists()
    assert (out_dir / "manifest.csv").exists()
    assert (out_dir / "COMPLETE.json").exists()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["frames_extracted"] == 30

    # Safe artifact listing & traversal block
    art = client.get(f"/api/v1/jobs/{job_id}/artifacts").json()
    assert len(art["images"]) == 30
    assert "manifest.json" in art["manifests"]
    assert client.get(f"/api/v1/jobs/{job_id}/files/manifest.json").status_code == 200
    assert client.get(f"/api/v1/jobs/{job_id}/files/../secret.txt").status_code in {400, 404}


def test_at02_fps_mode_and_at04_cancel_and_lease_recovery(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    _make_clip(settings.input_root / "clip_fps.mp4", duration=5, fps=30)

    app = create_app(settings)
    client = TestClient(app)
    store = JobStore(settings.db_path)

    # 1. Cancel a queued job
    r_cancel = client.post(
        "/api/v1/jobs",
        json={
            "operation": "video.extract",
            "output_relative_dir": "run_cancelled",
            "source_paths": ["clip_fps.mp4"],
            "mode": "fps",
            "target_fps": 2.0,
        },
    )
    cancel_id = r_cancel.json()["job"]["id"]
    cancelled = client.post(f"/api/v1/jobs/{cancel_id}/cancel").json()["job"]
    assert cancelled["status"] == "cancelled"

    # 2. Simulate expired worker lease -> reconcile -> retry -> complete (2 FPS * 5s = 10 frames)
    r_rec = client.post(
        "/api/v1/jobs",
        json={
            "operation": "video.extract",
            "output_relative_dir": "run_fps_2",
            "source_paths": ["clip_fps.mp4"],
            "mode": "fps",
            "target_fps": 2.0,
        },
    )
    rec_id = r_rec.json()["job"]["id"]
    claimed = store.claim_next_job(worker_id="crashed-worker", lease_seconds=-5)
    assert claimed is not None and claimed["id"] == rec_id

    reconciled = store.reconcile_expired_leases()
    assert reconciled == 1
    assert store.get_job(rec_id)["status"] == "interrupted"

    retried = client.post(f"/api/v1/jobs/{rec_id}/retry").json()["job"]
    assert retried["status"] == "queued"
    assert retried["attempt"] == 2

    assert process_one_job(settings, store, worker_id="healthy-worker") is True
    done = client.get(f"/api/v1/jobs/{rec_id}").json()["job"]
    assert done["status"] == "completed"
    assert done["result"]["total_frames_extracted"] == 10


def test_at11_benchmark_harness_and_cleanup(tmp_path: Path) -> None:
    from visionops.benchmarking.runner import run_benchmark
    from visionops.core.video.extract import ExtractionConfig

    clip = _make_clip(tmp_path / "input" / "bench.mp4", duration=4, fps=30)
    out_root = tmp_path / "output"
    out_root.mkdir(parents=True, exist_ok=True)

    report = run_benchmark(
        source_path=clip,
        output_root=out_root,
        config=ExtractionConfig(mode="every_nth", every_nth=10),
        warmup_runs=1,
        measured_runs=2,
        keep_outputs=False,
    )
    assert report["summary"]["sample_count"] == 2
    assert report["summary"]["frames_extracted_per_run"] == 12
    assert report["summary"]["e2e_median_seconds"] > 0
    assert len(report["trials"]) == 3
    # Temporary benchmark directory cleaned up
    assert not (out_root / ".benchmarks" / report["run_id"]).exists()
