"""P0 Security regression tests (upload size cap, extension allowlist, path traversal)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings


def test_p0_streaming_upload_size_cap_and_extension_allowlist(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
        max_upload_bytes=16,
    )
    client = TestClient(create_app(settings))

    # 1. Disallowed extension rejected
    r_ext = client.post("/api/v1/videos/uploads?filename=evil.sh", content=b"echo hi")
    assert r_ext.status_code == 400

    # 2. Oversized upload rejected with 413 and no partial file left behind
    r_big = client.post("/api/v1/videos/uploads?filename=big.mp4", content=b"x" * 32)
    assert r_big.status_code == 413
    uploads_dir = settings.input_root / "uploads"
    assert list(uploads_dir.glob("*")) == []

    # 3. Valid UTF-8 filename within cap succeeds
    r_ok = client.post(
        "/api/v1/videos/uploads?filename=Screen%20Recording%2010.40%E2%80%AFAM.mov",
        content=b"0123456789",
    )
    assert r_ok.status_code == 201
    assert r_ok.json()["size_bytes"] == 10


def test_p0_media_preview_blocks_path_traversal(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    client = TestClient(create_app(settings))

    assert client.get("/api/v1/media/preview?root_alias=output&relative_path=../../etc/passwd").status_code == 400
    assert client.get("/api/v1/sources?root_alias=input&relative_dir=../output").status_code == 400
