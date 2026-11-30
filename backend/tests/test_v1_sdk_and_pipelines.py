"""V1.0 acceptance tests for Python SDK (VO-044 / DX-002–004) and Pipeline Runner (VO-017 / AT-13)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.jobs.store import JobStore
from visionops.jobs.worker import process_one_job
from visionops.sdk.client import VisionOps


def _make_clip(path: Path, duration: int = 4, fps: int = 30) -> Path:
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


def test_dx002_python_sdk_parity_with_api(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    _make_clip(settings.input_root / "sdk_clip.mp4", duration=4, fps=30)

    app = create_app(settings)
    transport = httpx.ASGITransport(app=app)
    # Use TestClient's WSGI/ASGI bridge via httpx.Client? TestClient itself is an httpx.Client!
    # Verify VisionOps SDK with a custom transport forwarding to FastAPI TestClient.
    tc = TestClient(app)

    class _BridgeTransport(httpx.BaseTransport):
        def handle_request(self, request: httpx.Request) -> httpx.Response:
            r = tc.request(
                request.method,
                str(request.url.raw_path.decode("utf-8")),
                content=request.content,
                headers=dict(request.headers),
            )
            return httpx.Response(status_code=r.status_code, headers=dict(r.headers), content=r.content)

    with VisionOps(base_url="http://testserver", transport=_BridgeTransport()) as sdk:
        assert sdk.health()["ready"] is True
        sources = sdk.video.list_sources()
        assert len(sources) == 1
        meta = sdk.video.probe(sources[0]["relative_path"])
        assert meta["width"] == 320

        job = sdk.video.extract_frames(
            source_paths=[sources[0]["relative_path"]],
            output_relative_dir="sdk_run_01",
            mode="every_nth",
            every_nth=10,
        )
        assert job.status == "queued"

        store = JobStore(settings.db_path)
        assert process_one_job(settings, store, worker_id="sdk-worker") is True

        done = job.wait(poll_interval=0.05, timeout=5.0)
        assert done["status"] == "completed"
        assert done["result"]["total_frames_extracted"] == 12


def test_at13_sequential_pipeline_runner(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    _make_clip(settings.input_root / "pipe_clip.mp4", duration=4, fps=30)

    client = TestClient(create_app(settings))
    res = client.post(
        "/api/v1/pipelines/run",
        json={
            "name": "e2e_industrial_prep",
            "input_root_alias": "input",
            "source_video_path": "pipe_clip.mp4",
            "output_root_alias": "output",
            "output_relative_dir": "pipeline_run_01",
            "stages": [
                {"operation": "video.extract", "params": {"mode": "every_nth", "every_nth": 10}},
                {"operation": "image.transform", "params": {"resize_mode": "letterbox", "width": 160, "height": 160}},
                {"operation": "dataset.qc", "params": {"blur_threshold": 5.0}},
                {"operation": "dataset.split", "params": {"train_ratio": 0.7, "val_ratio": 0.2, "test_ratio": 0.1}},
            ],
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert len(body["stages"]) == 4
    assert body["stages"][0]["frames_extracted"] == 12
    assert body["stages"][1]["images_processed"] == 12
    assert body["stages"][2]["summary"]["total_images"] == 12
    assert (settings.output_root / "pipeline_run_01" / "pipeline_manifest.json").exists()
