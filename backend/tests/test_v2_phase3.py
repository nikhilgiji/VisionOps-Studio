"""V2.0 Phase 3 acceptance tests: Depth Calculation (VO-029), Object Detection Box Exports (VO-031), and AsyncVisionOps SDK (DX-007)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.depth.estimator import save_depth_map_artifacts
from visionops.sdk.async_client import AsyncVisionOps


def test_vo029_depth_registry_and_16bit_artifact_export(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    client = TestClient(create_app(settings))
    models = client.get("/api/v1/depth/models").json()["models"]
    assert len(models) >= 3
    assert any(m["model_id"] == "depth-anything-v2-large" for m in models)

    grid = [[0.1, 0.5, 1.0], [0.2, 0.6, 0.9]]
    manifest = save_depth_map_artifacts(grid, tmp_path / "depth_out", "frame_001", model_id="depth-anything-v2-large")
    assert manifest["width"] == 3
    assert manifest["height"] == 2
    assert (tmp_path / "depth_out" / "frame_001_depth16.png").exists()
    assert (tmp_path / "depth_out" / "frame_001_depth_manifest.json").exists()


def test_vo031_detection_registry_and_coco_yolo_ls_exports(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    client = TestClient(create_app(settings))
    assert len(client.get("/api/v1/detection/models").json()["models"]) >= 2

    tasks = [
        {
            "image_url": "img_01.jpg",
            "original_width": 200,
            "original_height": 100,
            "detections": [{"label": "bolt", "box_xyxy": [20, 10, 100, 50], "score": 0.92}],
        }
    ]

    coco = client.post("/api/v1/exports/boxes", json={"format": "coco", "tasks": tasks}).json()["data"]
    assert coco["annotations"][0]["bbox"] == [20.0, 10.0, 80.0, 40.0]

    yolo = client.post("/api/v1/exports/boxes", json={"format": "yolo", "tasks": tasks}).json()["data"]
    assert yolo["classes"] == ["bolt"]
    assert yolo["files"]["img_01.jpg"][0].startswith("0 0.300000 0.300000 0.400000 0.400000")

    ls = client.post("/api/v1/exports/boxes", json={"format": "label_studio", "tasks": tasks}).json()["data"]
    val = ls[0]["predictions"][0]["result"][0]["value"]
    assert val["x"] == 10.0 and val["width"] == 40.0 and val["rectanglelabels"] == ["bolt"]


def test_dx007_async_visionops_client(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    app = create_app(settings)

    async def _run() -> dict:
        transport = httpx.ASGITransport(app=app)
        async with AsyncVisionOps(base_url="http://testserver", transport=transport) as sdk:
            return await sdk.health()

    health = asyncio.run(_run())
    assert health["ready"] is True
