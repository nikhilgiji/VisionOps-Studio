"""Tests for Versioned Presets (JOB-008 / UI-010) and PostgreSQL-ready database_url (VO-016)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings


def test_versioned_presets_crud_and_builtins(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    assert settings.effective_database_url.startswith("sqlite:///")
    client = TestClient(create_app(settings))

    # Built-in presets seeded automatically
    builtins = client.get("/api/v1/presets").json()["items"]
    assert len(builtins) >= 3
    assert any(p["is_builtin"] is True for p in builtins)

    # Create custom preset
    created = client.post(
        "/api/v1/presets",
        json={
            "name": "My Fast 5fps PNG",
            "operation": "video.extract",
            "config": {"mode": "fps", "target_fps": 5.0, "image_format": "png"},
        },
    )
    assert created.status_code == 201
    preset_id = created.json()["preset"]["id"]
    assert created.json()["preset"]["schema_version"] == 1

    # Duplicate name rejected
    dup = client.post(
        "/api/v1/presets",
        json={"name": "My Fast 5fps PNG", "operation": "video.extract", "config": {}},
    )
    assert dup.status_code == 409

    # Built-in cannot be deleted
    builtin_id = builtins[0]["id"]
    assert client.delete(f"/api/v1/presets/{builtin_id}").status_code == 400

    # Custom preset can be deleted
    assert client.delete(f"/api/v1/presets/{preset_id}").status_code == 200
