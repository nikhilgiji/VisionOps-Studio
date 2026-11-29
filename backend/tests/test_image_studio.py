"""AT-06 acceptance tests for Image Studio (VO-003)."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.image.transform import ImageTransformConfig, map_point_to_original, transform_single_image
from visionops.jobs.store import JobStore
from visionops.jobs.worker import process_one_job


def test_at06_letterbox_coordinate_inverse_mapping() -> None:
    im = Image.new("RGB", (200, 100), color=(255, 0, 0))
    out_im, prov = transform_single_image(
        im,
        ImageTransformConfig(resize_mode="letterbox", width=100, height=100),
    )
    assert out_im.size == (100, 100)
    assert prov.scale_x == 0.5
    assert prov.scale_y == 0.5
    assert prov.pad_left == 0
    assert prov.pad_top == 25

    # Center of letterboxed image (50, 50) maps back to (100, 50) in original 200x100 image
    assert map_point_to_original(50.0, 50.0, prov) == (100.0, 50.0)


def test_at06_image_transform_end_to_end_job(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()

    img1 = settings.input_root / "sample_a.png"
    img2 = settings.input_root / "sample_b.png"
    Image.new("RGB", (160, 120), color=(10, 200, 30)).save(img1)
    Image.new("RGB", (160, 120), color=(30, 20, 200)).save(img2)

    app = create_app(settings)
    client = TestClient(app)

    listed = client.get("/api/v1/images?root_alias=input").json()
    assert listed["count"] == 2
    paths = [item["relative_path"] for item in listed["items"]]

    r = client.post(
        "/api/v1/jobs",
        json={
            "operation": "image.transform",
            "input_root_alias": "input",
            "output_root_alias": "output",
            "output_relative_dir": "img_batch_01",
            "source_paths": paths,
            "resize_mode": "fit",
            "width": 80,
            "height": 80,
            "rotate_deg": 90,
            "color_mode": "grayscale",
            "output_format": "webp",
            "quality": 85,
        },
    )
    assert r.status_code == 202
    job_id = r.json()["job"]["id"]

    store = JobStore(settings.db_path)
    assert process_one_job(settings, store, worker_id="img-worker") is True

    job = client.get(f"/api/v1/jobs/{job_id}").json()["job"]
    assert job["status"] == "completed"
    assert job["result"]["total_images_processed"] == 2

    out_dir = settings.output_root / "img_batch_01"
    assert (out_dir / "COMPLETE.json").exists()
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["images_processed"] == 2
    assert manifest["images"][0]["format"] == "webp"
    # 160x120 rotated 90deg -> 120x160 -> fit into 80x80 -> 60x80
    assert manifest["images"][0]["out_width"] == 60
    assert manifest["images"][0]["out_height"] == 80
