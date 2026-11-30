"""V2.0 Phase 1 acceptance tests: VO-048 (Hard-Frame Compare), VO-047 (SQL Sink), VO-021 (Tiling/Augment), VO-038 (SQL-like Query)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from visionops.api.app import create_app
from visionops.config import Settings
from visionops.core.image.tiling_augment import stitch_tiles_from_dir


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


def test_vo048_hard_frame_extraction_with_prefix_and_folder(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    _make_clip(settings.input_root / "raw_cam01.mp4", duration=4, fps=30)

    client = TestClient(create_app(settings))
    res = client.post(
        "/api/v1/videos/extract-hard-frame",
        json={
            "raw_root_alias": "input",
            "raw_relative_path": "raw_cam01.mp4",
            "pred_relative_path": "pred_cam01.mp4",
            "timestamp_seconds": 1.5,
            "output_root_alias": "output",
            "output_folder_name": "bad_frames_batch1",
            "prefix": "miss",
            "image_format": "png",
            "failure_reason": "missed_object",
        },
    )
    assert res.status_code == 201
    rec = res.json()["record"]
    assert rec["output_filename"].startswith("miss_raw_cam01_")
    assert rec["output_filename"].endswith(".png")
    out_dir = settings.output_root / "bad_frames_batch1"
    assert (out_dir / rec["output_filename"]).exists()
    assert (out_dir / "hard_frames_manifest.json").exists()


def test_vo047_sql_metadata_sink_export(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    client = TestClient(create_app(settings))

    res = client.post(
        "/api/v1/sql/export-manifest",
        json={
            "run_name": "run_001",
            "output_relative_dir": "sql_out",
            "frame_records": [{"source_relative_path": "v.mp4", "output_filename": "f_0001.jpg", "size_bytes": 1024, "format": "jpg"}],
            "qc_findings": [{"relative_path": "f_0001.jpg", "status": "ok", "sharpness": 42.5, "reasons": []}],
            "predictions": [{"image_path": "f_0001.jpg", "label": "Defect", "score": 0.91, "geometry": [[10, 10], [50, 50]]}],
            "model_version": "sam2-v1",
        },
    )
    assert res.status_code == 201
    assert res.json()["written"] == {"frame_records": 1, "qc_findings": 1, "inference_predictions": 1}
    assert (settings.output_root / "sql_out" / "metadata.sqlite").exists()


def test_vo021_tiling_stitching_and_seeded_augmentation(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    img_path = settings.output_root / "highres.png"
    Image.new("RGB", (300, 200), color=(40, 120, 200)).save(img_path)

    client = TestClient(create_app(settings))

    # 1. Tile & stitch round-trip
    tile_res = client.post(
        "/api/v1/images/tile",
        json={"input_root_alias": "output", "relative_path": "highres.png", "output_relative_dir": "tiles_01", "tile_size": 128, "overlap": 16},
    )
    assert tile_res.status_code == 201
    assert tile_res.json()["tile_count"] >= 4
    stitched_size = stitch_tiles_from_dir(settings.output_root / "tiles_01", tmp_path / "stitched.png")
    assert stitched_size == (300, 200)

    # 2. Seeded deterministic augmentation
    aug_res = client.post(
        "/api/v1/images/augment",
        json={"input_root_alias": "output", "relative_path": "highres.png", "output_relative_dir": "aug_01", "seed": 123, "copies": 3},
    )
    assert aug_res.status_code == 201
    assert aug_res.json()["count"] == 3


def test_vo038_sql_like_dataset_query(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    settings.ensure_local_dirs()
    client = TestClient(create_app(settings))

    records = [
        {"filename": "a.jpg", "status": "ok", "sharpness": 50.0, "tags": ["screw"]},
        {"filename": "b.jpg", "status": "flagged", "sharpness": 8.0, "tags": ["blur"]},
        {"filename": "c.png", "status": "flagged", "sharpness": 30.0, "tags": ["dupe"]},
    ]
    res = client.post(
        "/api/v1/datasets/query",
        json={"records": records, "query": "status = 'flagged' AND sharpness < 15"},
    )
    assert res.status_code == 200
    assert res.json()["matched_count"] == 1
    assert res.json()["items"][0]["filename"] == "b.jpg"
