"""V2.0 Phase 4 acceptance tests: VisionOps Copilot Approval Gate (VO-032 / AG-001–004) and MCP Manifest (VO-033 / MCP-001)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings


def test_vo032_copilot_plan_and_mandatory_approval_gate(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    client = TestClient(create_app(settings))

    plan_res = client.post(
        "/api/v1/agent/plan",
        json={"prompt": "Extract frames at 2 fps and run QC then split dataset"},
    )
    assert plan_res.status_code == 200
    plan = plan_res.json()
    assert plan["requires_approval"] is True
    assert plan["status"] == "pending_approval"
    assert len(plan["steps"]) == 3

    # Attempting execution without approval MUST be rejected (403)
    denied = client.post("/api/v1/agent/execute", json={"plan_id": plan["id"], "approve": False})
    assert denied.status_code == 403

    # Explicit approval succeeds
    ok = client.post("/api/v1/agent/execute", json={"plan_id": plan["id"], "approve": True})
    assert ok.status_code == 200
    assert ok.json()["plan"]["status"] == "approved"


def test_vo033_mcp_manifest_discovery(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    client = TestClient(create_app(settings))
    manifest = client.get("/api/v1/mcp/manifest").json()
    assert manifest["protocol"] == "mcp"
    tool_names = {t["name"] for t in manifest["tools"]}
    assert {"list_sources", "extract_frames", "dataset_qc", "dataset_split"}.issubset(tool_names)
