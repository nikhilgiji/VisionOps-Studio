"""External Integrations Hub: Label Studio & MLflow REST Connectors."""

from __future__ import annotations

import time
from typing import Any

import httpx


def push_to_label_studio(
    *,
    base_url: str,
    api_token: str,
    project_id: int,
    tasks: list[dict[str, Any]],
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Push Label Studio tasks (including polygon/box predictions) to a Label Studio project."""
    clean_url = base_url.rstrip("/")
    if not clean_url:
        raise ValueError("Label Studio base_url is required")
    if not tasks:
        raise ValueError("No tasks provided to push to Label Studio")

    endpoint = f"{clean_url}/api/projects/{project_id}/import"
    headers = {"Content-Type": "application/json"}
    if api_token.strip():
        headers["Authorization"] = f"Token {api_token.strip()}"

    with httpx.Client(timeout=30.0, transport=transport) as client:
        resp = client.post(endpoint, headers=headers, json=tasks)
        if resp.status_code >= 400:
            raise RuntimeError(f"Label Studio import failed ({resp.status_code}): {resp.text[:300]}")
        body = resp.json() if resp.content else {}
    return {
        "pushed_tasks": len(tasks),
        "project_id": project_id,
        "endpoint": endpoint,
        "response": body,
    }


def push_run_to_mlflow(
    *,
    tracking_uri: str,
    experiment_name: str,
    run: dict[str, Any],
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Push a tracked VisionOps inference run to an MLflow Tracking Server via MLflow REST API 2.0."""
    base = tracking_uri.rstrip("/")
    if not base:
        raise ValueError("MLflow tracking_uri is required")
    exp_name = experiment_name.strip() or "VisionOps-Studio"

    with httpx.Client(timeout=30.0, transport=transport) as client:
        # 1. Get or create experiment
        exp_resp = client.get(f"{base}/api/2.0/mlflow/experiments/get-by-name", params={"experiment_name": exp_name})
        if exp_resp.status_code == 200 and exp_resp.json().get("experiment"):
            exp_id = exp_resp.json()["experiment"]["experiment_id"]
        else:
            create_exp = client.post(f"{base}/api/2.0/mlflow/experiments/create", json={"name": exp_name})
            if create_exp.status_code >= 400:
                raise RuntimeError(f"MLflow create experiment failed ({create_exp.status_code}): {create_exp.text[:300]}")
            exp_id = create_exp.json()["experiment_id"]

        # 2. Create MLflow run
        now_ms = int(time.time() * 1000)
        run_name = str(run.get("run_name") or run.get("run_id") or "visionops-run")
        create_run = client.post(
            f"{base}/api/2.0/mlflow/runs/create",
            json={
                "experiment_id": str(exp_id),
                "run_name": run_name,
                "start_time": now_ms,
                "tags": [
                    {"key": "mlflow.runName", "value": run_name},
                    {"key": "visionops.run_id", "value": str(run.get("run_id", ""))},
                    {"key": "visionops.model_name", "value": str(run.get("model_name", ""))},
                ],
            },
        )
        if create_run.status_code >= 400:
            raise RuntimeError(f"MLflow create run failed ({create_run.status_code}): {create_run.text[:300]}")
        mlflow_run_id = create_run.json()["run"]["info"]["run_id"]

        # 3. Log params and metrics in a single batch
        params_list = [
            {"key": str(k), "value": str(v)[:250]}
            for k, v in (run.get("params") or {}).items()
            if v is not None
        ]
        params_list.append({"key": "model_name", "value": str(run.get("model_name", ""))})
        params_list.append({"key": "video_relative_path", "value": str(run.get("video_relative_path", ""))})

        metrics_list = []
        for k, v in (run.get("metrics") or {}).items():
            if isinstance(v, (int, float)):
                metrics_list.append({"key": str(k), "value": float(v), "timestamp": now_ms, "step": 0})

        batch_resp = client.post(
            f"{base}/api/2.0/mlflow/runs/log-batch",
            json={"run_id": mlflow_run_id, "params": params_list, "metrics": metrics_list},
        )
        if batch_resp.status_code >= 400:
            raise RuntimeError(f"MLflow log-batch failed ({batch_resp.status_code}): {batch_resp.text[:300]}")

    return {
        "mlflow_run_id": mlflow_run_id,
        "experiment_id": str(exp_id),
        "experiment_name": exp_name,
        "tracking_uri": base,
        "params_logged": len(params_list),
        "metrics_logged": len(metrics_list),
    }
