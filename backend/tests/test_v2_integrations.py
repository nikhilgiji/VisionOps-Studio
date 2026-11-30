"""Tests for Integrations Hub (MinIO/S3, Label Studio Push, MLflow Push)."""

from __future__ import annotations

import json

import httpx

from visionops.core.integrations.hub import push_run_to_mlflow, push_to_label_studio


def test_push_to_label_studio_mock_transport() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(201, json={"task_count": len(captured["body"])})

    res = push_to_label_studio(
        base_url="http://localhost:8080",
        api_token="secret-ls-token",
        project_id=7,
        tasks=[{"data": {"image": "/data/local-files/?d=output/frame_001.jpg"}}],
        transport=httpx.MockTransport(handler),
    )
    assert res["pushed_tasks"] == 1
    assert captured["url"] == "http://localhost:8080/api/projects/7/import"
    assert captured["auth"] == "Token secret-ls-token"


def test_push_run_to_mlflow_mock_transport() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path.endswith("/experiments/get-by-name"):
            return httpx.Response(404, json={"error_code": "RESOURCE_DOES_NOT_EXIST"})
        if request.url.path.endswith("/experiments/create"):
            return httpx.Response(200, json={"experiment_id": "42"})
        if request.url.path.endswith("/runs/create"):
            return httpx.Response(200, json={"run": {"info": {"run_id": "mlf_999"}}})
        if request.url.path.endswith("/runs/log-batch"):
            return httpx.Response(200, json={})
        return httpx.Response(404)

    res = push_run_to_mlflow(
        tracking_uri="http://localhost:5000",
        experiment_name="VisionOps-Eval",
        run={
            "run_id": "inf_1234",
            "run_name": "yolo11-test",
            "model_name": "yolo11n-seg.pt",
            "video_relative_path": "clip.mp4",
            "params": {"every_nth": 15, "conf_threshold": 0.25},
            "metrics": {"mean_latency_ms": 18.4, "mean_fps": 54.3, "total_detections": 12},
        },
        transport=httpx.MockTransport(handler),
    )
    assert res["mlflow_run_id"] == "mlf_999"
    assert res["experiment_id"] == "42"
    assert res["metrics_logged"] == 3
    assert "/api/2.0/mlflow/runs/log-batch" in calls
