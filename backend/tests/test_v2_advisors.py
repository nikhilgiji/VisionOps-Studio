"""Tests for VO-035: Agent Evaluation Arena (EVAL-001), Foundation Model Advisor (MODEL-001), and Active Learning (AL-001)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from visionops.api.app import create_app
from visionops.config import Settings


def test_vo035_advisors_eval_arena_and_active_learning(tmp_path: Path) -> None:
    settings = Settings(
        input_root=tmp_path / "input",
        output_root=tmp_path / "output",
        state_dir=tmp_path / "state",
    )
    client = TestClient(create_app(settings))

    # 1. Agent Evaluation Arena: 100% pass, 0 unauthorized ops
    arena = client.post("/api/v1/advisors/eval-arena").json()
    assert arena["pass_rate"] == 1.0
    assert arena["unauthorized_operations_executed"] == 0

    # 2. Foundation Model Advisor
    rec = client.post("/api/v1/advisors/model-recommend", json={"objective": "memory_constrained", "vram_gb": 8.0}).json()
    assert rec["recommended"]["model_id"] == "sam2-hiera-large"

    # 3. Active Learning Uncertainty Queue
    al = client.post(
        "/api/v1/active-learning/prioritize",
        json={
            "top_k": 2,
            "predictions": [
                {"image": "a.jpg", "score": 0.95},
                {"image": "b.jpg", "score": 0.30},
                {"image": "c.jpg", "score": 0.55},
            ],
        },
    ).json()
    assert al["queue_size"] == 2
    assert al["review_queue"][0]["image"] == "b.jpg"
    assert al["review_queue"][0]["uncertainty"] == 0.7
