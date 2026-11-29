"""Acceptance tests for V0.1 completion: VO-004 (File Manager), VO-005 (Dataset Split), VO-006 (QC), VO-007-010 (Segmentation & LS Export)."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.segmentation.adapters import (
    PolygonPrediction,
    export_label_studio_predictions,
    validate_segmentation_request,
)


def test_vo004_safe_file_rename_plan_and_execution(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    batch_dir = settings.output_root / "batch"
    batch_dir.mkdir(parents=True)
    (batch_dir / "img_a.jpg").write_bytes(b"a")
    (batch_dir / "img_b.jpg").write_bytes(b"b")

    client = TestClient(create_app(settings))
    payload = {
        "root_alias": "output",
        "relative_paths": ["batch/img_a.jpg", "batch/img_b.jpg"],
        "prefix": "clean_",
        "sequential": True,
        "zero_pad": 3,
        "start_index": 1,
    }
    preview = client.post("/api/v1/files/rename/preview", json=payload)
    assert preview.status_code == 200
    assert preview.json()["has_collisions"] is False
    assert preview.json()["operations"][0]["target_relative"] == "batch/clean_001.jpg"

    executed = client.post("/api/v1/files/rename/execute", json=payload)
    assert executed.status_code == 200
    assert executed.json()["renamed"] == 2
    assert (batch_dir / "clean_001.jpg").exists()
    assert (batch_dir / "clean_002.jpg").exists()


def test_at07_source_grouped_dataset_split_and_qc(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    ds = settings.output_root / "frames"
    ds.mkdir(parents=True)

    # Create sharp image, exact duplicate, flat/blurry image, and corrupt file
    sharp = Image.new("RGB", (100, 100), color=(0, 0, 0))
    draw = ImageDraw.Draw(sharp)
    for i in range(0, 100, 4):
        draw.line([(i, 0), (i, 99)], fill=(255, 255, 255), width=2)
    sharp.save(ds / "vidA_0001.png")
    sharp.save(ds / "vidA_0002.png")  # exact duplicate of vidA_0001.png

    flat = Image.new("RGB", (100, 100), color=(128, 128, 128))
    flat.save(ds / "vidB_0001.png")  # sharpness = 0.0 -> blurry

    (ds / "vidC_0001.png").write_bytes(b"not-a-valid-image")

    client = TestClient(create_app(settings))

    # 1. QC
    qc_res = client.post(
        "/api/v1/datasets/qc",
        json={
            "input_root_alias": "output",
            "relative_paths": [
                "frames/vidA_0001.png",
                "frames/vidA_0002.png",
                "frames/vidB_0001.png",
                "frames/vidC_0001.png",
            ],
            "blur_threshold": 15.0,
            "save_report_dir": "qc_out",
        },
    )
    assert qc_res.status_code == 200
    summary = qc_res.json()["summary"]
    assert summary["duplicate_count"] == 1
    assert summary["blurry_count"] == 1
    assert summary["corrupt_count"] == 1
    assert (settings.output_root / "qc_out" / "qc_report.json").exists()

    # 2. Deterministic source-grouped split (vidA frames must stay in the same split)
    split_res = client.post(
        "/api/v1/datasets/split",
        json={
            "input_root_alias": "output",
            "output_root_alias": "output",
            "output_relative_dir": "split_v1",
            "relative_paths": [
                "frames/vidA_0001.png",
                "frames/vidA_0002.png",
                "frames/vidB_0001.png",
                "frames/vidC_0001.png",
            ],
            "train_ratio": 0.7,
            "val_ratio": 0.2,
            "test_ratio": 0.1,
            "seed": 42,
            "group_by_source": True,
        },
    )
    assert split_res.status_code == 200
    splits = split_res.json()["splits"]
    in_same_split = any(
        "frames/vidA_0001.png" in bucket and "frames/vidA_0002.png" in bucket
        for bucket in splits.values()
    )
    assert in_same_split is True
    assert (settings.output_root / "split_v1" / "split_manifest.json").exists()
    assert (settings.output_root / "split_v1" / "COMPLETE.json").exists()


def test_at08_at09_model_registry_and_label_studio_export(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    client = TestClient(create_app(settings))

    models = client.get("/api/v1/models").json()["models"]
    assert len(models) >= 3
    assert all(m["available"] is False for m in models)

    with pytest.raises(ValueError, match="does not support mode"):
        validate_segmentation_request("sam2-hiera-large", "text_prompt", 0)
    with pytest.raises(ValueError, match="exactly 1 reference"):
        validate_segmentation_request("dinov3-sam2-fewshot", "one_shot", 0)

    ls_json = export_label_studio_predictions(
        [
            {
                "image_url": "/data/local-files/?d=input/sample.jpg",
                "original_width": 200,
                "original_height": 100,
                "predictions": [
                    PolygonPrediction(
                        label="Defect",
                        points_xy=[(20, 10), (100, 10), (100, 50), (20, 50)],
                        score=0.92,
                    )
                ],
            }
        ],
        model_version="sam2-test-v1",
    )
    assert len(ls_json) == 1
    res = ls_json[0]["predictions"][0]["result"][0]
    assert res["type"] == "polygonlabels"
    assert res["value"]["polygonlabels"] == ["Defect"]
    assert res["value"]["points"] == [[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]]
