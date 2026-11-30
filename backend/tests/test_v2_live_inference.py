"""Tests for VO-049: Live Video Inference & MLflow-Style Metrics Studio."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings


def _make_clip(path: Path, duration: int = 3, fps: int = 30) -> Path:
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


def test_vo049_live_video_inference_and_mlflow_run_tracking(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    _make_clip(settings.input_root / "inf_clip.mp4", duration=3, fps=30)

    client = TestClient(create_app(settings))
    res = client.post(
        "/api/v1/inference/run",
        json={
            "video_relative_path": "inf_clip.mp4",
            "model_name": "best_yolov11.onnx",
            "every_nth": 15,
            "conf_threshold": 0.4,
        },
    )
    assert res.status_code == 201
    run = res.json()["run"]
    assert run["model_name"] == "best_yolov11.onnx"
    assert run["metrics"]["frames_evaluated"] >= 5
    assert run["metrics"]["mean_latency_ms"] >= 0
    assert len(run["series"]) == run["metrics"]["frames_evaluated"]

    # Tracked runs persisted & retrievable
    runs = client.get("/api/v1/inference/runs").json()["runs"]
    assert len(runs) == 1
    assert runs[0]["run_id"] == run["run_id"]

    # Strict input-size mismatch (video is 320x180, model requires 240x240, auto_resize=False)
    mismatch = client.post(
        "/api/v1/inference/run",
        json={
            "video_relative_path": "inf_clip.mp4",
            "model_name": "ocr_model.jit",
            "model_task": "ocr",
            "input_width": 240,
            "input_height": 240,
            "auto_resize": False,
        },
    )
    assert mismatch.status_code == 422
    assert "Input size mismatch" in mismatch.json()["detail"]

    # Auto-resize enabled (320x180 -> 240x240 letterbox) + VLM prompt
    resized = client.post(
        "/api/v1/inference/run",
        json={
            "video_relative_path": "inf_clip.mp4",
            "model_name": "qwen_vl.gguf",
            "model_task": "vlm",
            "prompt": "Describe objects in scene",
            "input_width": 240,
            "input_height": 240,
            "auto_resize": True,
            "resize_mode": "letterbox",
            "every_nth": 30,
        },
    )
    assert resized.status_code == 201
    r_run = resized.json()["run"]
    assert r_run["model_task"] == "vlm"
    assert r_run["params"]["auto_resized"] is True
    assert r_run["params"]["native_resolution"] == "320x180"
    assert r_run["params"]["effective_resolution"] == "240x240"
