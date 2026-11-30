"""V2.0 Phase 2 acceptance tests: Dataset Doctor (DOC-001), Incremental Visual Search (SEARCH-001/002), and TIDE Diagnostics (VO-040)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings


def test_doc001_dataset_doctor_detects_leakage_dupes_and_imbalance(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    ds = settings.output_root / "ds"
    ds.mkdir(parents=True)

    im = Image.new("RGB", (64, 64), color=(100, 150, 200))
    im.save(ds / "vid1_0001.png")
    im.save(ds / "vid1_0002.png")  # exact duplicate + same source group

    client = TestClient(create_app(settings))
    res = client.post(
        "/api/v1/datasets/doctor",
        json={
            "input_root_alias": "output",
            "relative_paths": ["ds/vid1_0001.png", "ds/vid1_0002.png"],
            "splits": {"train": ["ds/vid1_0001.png"], "val": ["ds/vid1_0002.png"]},
            "class_counts": {"screw": 100, "crack": 5},
        },
    )
    assert res.status_code == 200
    codes = {d["code"] for d in res.json()["diagnostics"]}
    assert "DOC_EXACT_DUPLICATES" in codes
    assert "DOC_SOURCE_GROUP_LEAKAGE" in codes
    assert "DOC_CLASS_IMBALANCE" in codes
    assert res.json()["analytics"]["resolution_distribution"] == {"64x64": 2}


def test_search001_002_incremental_visual_search(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    ds = settings.output_root / "imgs"
    ds.mkdir(parents=True)

    Image.new("RGB", (64, 64), color=(250, 10, 10)).save(ds / "red1.png")
    Image.new("RGB", (64, 64), color=(240, 20, 15)).save(ds / "red2.png")
    Image.new("RGB", (64, 64), color=(10, 20, 250)).save(ds / "blue1.png")

    client = TestClient(create_app(settings))
    payload = {
        "input_root_alias": "output",
        "index_paths": ["imgs/red1.png", "imgs/red2.png", "imgs/blue1.png"],
        "query_relative_path": "imgs/red1.png",
        "top_k": 2,
    }
    r1 = client.post("/api/v1/search/similar", json=payload)
    assert r1.status_code == 200
    assert r1.json()["index_stats"]["computed"] == 3
    top_paths = [m["relative_path"] for m in r1.json()["matches"]]
    assert top_paths[0] == "imgs/red1.png"
    assert top_paths[1] == "imgs/red2.png"

    # Second call reuses cached embeddings without recomputing
    r2 = client.post("/api/v1/search/similar", json=payload)
    assert r2.json()["index_stats"]["computed"] == 0
    assert r2.json()["index_stats"]["reused"] == 3


def test_vo040_tide_error_diagnostics(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    client = TestClient(create_app(settings))
    res = client.post(
        "/api/v1/evaluation/tide",
        json={
            "ground_truth": [
                {"label": "screw", "box_xyxy": [0, 0, 100, 100]},
                {"label": "bolt", "box_xyxy": [200, 200, 300, 300]},
            ],
            "predictions": [
                {"label": "screw", "box_xyxy": [0, 0, 100, 100], "score": 0.95},      # TP
                {"label": "screw", "box_xyxy": [5, 5, 100, 100], "score": 0.80},      # Duplicate
                {"label": "nut", "box_xyxy": [200, 200, 300, 300], "score": 0.75},    # Classification error
                {"label": "screw", "box_xyxy": [400, 400, 450, 450], "score": 0.60},  # Background FP
            ],
        },
    )
    assert res.status_code == 200
    c = res.json()["counts"]
    assert c["true_positive"] == 1
    assert c["duplicate_error"] == 1
    assert c["classification_error"] == 1
    assert c["background_error"] == 1
    assert c["missed_gt"] == 1
