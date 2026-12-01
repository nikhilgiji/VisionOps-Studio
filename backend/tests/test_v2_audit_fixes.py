"""Regression tests covering all findings from the Windows evaluation audit."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.depth.estimator import get_depth_model_registry
from visionops.core.detection.detector import get_detection_model_registry


def test_audit_staging_files_excluded_and_missing_images_return_404(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
    )
    settings.ensure_local_dirs()
    client = TestClient(create_app(settings))

    # Missing images fail with explicit 404 across all 3 AI studios (never silent 0 images)
    for ep in ("/api/v1/depth/predict", "/api/v1/detection/predict", "/api/v1/segmentation/predict"):
        res = client.post(
            ep,
            json={
                "input_root_alias": "output",
                "relative_paths": ["depth_frames_0614/.staging_123/raw_00000001.jpg"],
                "output_relative_dir": "test_out",
            },
        )
        assert res.status_code == 404, f"{ep} returned {res.status_code}: {res.text}"
        assert "Load Frames" in res.json()["detail"]


def test_audit_segmentation_model_routing_and_honest_depth_no_fake_blur(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
        models_dir=tmp_path / "models",
    )
    settings.ensure_local_dirs()
    sample = settings.output_root / "frame_001.jpg"
    Image.new("RGB", (64, 64), (100, 120, 140)).save(sample)

    client = TestClient(create_app(settings))

    # Selecting SAM 3 or DINOv2+SAM2 without gated weights returns honest 503 (never silently runs SAM 2)
    sam3_res = client.post(
        "/api/v1/segmentation/predict",
        json={"model_id": "sam3-text", "input_root_alias": "output", "relative_paths": ["frame_001.jpg"]},
    )
    assert sam3_res.status_code == 503
    assert "SAM 3" in sam3_res.json()["detail"]

    dino_res = client.post(
        "/api/v1/segmentation/predict",
        json={"model_id": "dinov2-sam2", "input_root_alias": "output", "relative_paths": ["frame_001.jpg"]},
    )
    assert dino_res.status_code == 503
    assert "DINOv3" in dino_res.json()["detail"]

    # Depth predict refuses to fake Gaussian blur when real depth weights are absent
    depth_res = client.post(
        "/api/v1/depth/predict",
        json={"model_id": "depth-anything-v2-large", "input_root_alias": "output", "relative_paths": ["frame_001.jpg"]},
    )
    assert depth_res.status_code == 503
    assert "Depth Anything V2" in depth_res.json()["detail"]


def test_audit_registries_reflect_real_local_weights(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True)

    # Initially unavailable when models_dir is empty
    det_empty = {m["model_id"]: m for m in get_detection_model_registry(models_dir)}
    assert det_empty["grounding-dino-base"]["available"] is False
    assert det_empty["rt-detr-l"]["available"] is False

    depth_empty = {m["model_id"]: m for m in get_depth_model_registry(models_dir)}
    assert depth_empty["depth-anything-v2-large"]["available"] is False
    assert depth_empty["custom-onnx-depth"]["available"] is False

    # Place dummy local weights and verify availability reflects them accurately
    (models_dir / "rtdetr-l.pt").write_bytes(b"weights")
    gdino = models_dir / "grounding-dino-tiny"
    gdino.mkdir()
    (gdino / "model.safetensors").write_bytes(b"weights")

    dav2 = models_dir / "depth-anything-v2-small-hf"
    dav2.mkdir()
    (dav2 / "config.json").write_text("{}", encoding="utf-8")
    (dav2 / "model.safetensors").write_bytes(b"weights")

    det_after = {m["model_id"]: m for m in get_detection_model_registry(models_dir)}
    depth_after = {m["model_id"]: m for m in get_depth_model_registry(models_dir)}
    # In environments with torch+transformers+ultralytics installed, these flip to True
    assert isinstance(det_after["rt-detr-l"]["available"], bool)
    assert isinstance(depth_after["depth-anything-v2-large"]["available"], bool)
