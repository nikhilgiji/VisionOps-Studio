"""Lightweight synchronous Python SDK for VisionOps Studio (VO-044 / DX-001–DX-004).

Requires only httpx (no PyTorch, TensorRT, or heavy ML dependencies).
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any

import httpx


class JobHandle:
    """Handle to a server-side durable VisionOps job."""

    def __init__(self, client: VisionOps, job_data: dict[str, Any]) -> None:
        self._client = client
        self.id: str = job_data["id"]
        self.data: dict[str, Any] = job_data

    @property
    def status(self) -> str:
        return str(self.data["status"])

    def refresh(self) -> dict[str, Any]:
        self.data = self._client.jobs.get(self.id)
        return self.data

    def cancel(self) -> dict[str, Any]:
        self.data = self._client.jobs.cancel(self.id)
        return self.data

    def wait(self, *, poll_interval: float = 0.25, timeout: float = 300.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        terminal = {"completed", "failed", "cancelled", "interrupted"}
        while True:
            self.refresh()
            if self.status in terminal:
                if self.status == "failed":
                    raise RuntimeError(f"Job {self.id} failed: {self.data.get('error_message')}")
                return self.data
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for job {self.id} (last status: {self.status})")
            time.sleep(poll_interval)


class _VideoNamespace:
    def __init__(self, client: VisionOps) -> None:
        self._client = client

    def list_sources(self, root_alias: str = "input", relative_dir: str = "") -> list[dict[str, Any]]:
        res = self._client._request("GET", "/api/v1/sources", params={"root_alias": root_alias, "relative_dir": relative_dir})
        return res["items"]

    def probe(self, relative_path: str, root_alias: str = "input") -> dict[str, Any]:
        res = self._client._request("POST", "/api/v1/videos/probe", json={"root_alias": root_alias, "relative_path": relative_path})
        return res["metadata"]

    def extract_frames(
        self,
        source_paths: list[str],
        output_relative_dir: str,
        *,
        mode: str = "every_nth",
        every_nth: int = 10,
        target_fps: float = 2.0,
        prefix: str = "",
        image_format: str = "jpg",
        input_root_alias: str = "input",
        output_root_alias: str = "output",
        idempotency_key: str | None = None,
    ) -> JobHandle:
        payload = {
            "operation": "video.extract",
            "input_root_alias": input_root_alias,
            "output_root_alias": output_root_alias,
            "output_relative_dir": output_relative_dir,
            "source_paths": source_paths,
            "mode": mode,
            "every_nth": every_nth,
            "target_fps": target_fps,
            "offset": 0,
            "naming": {
                "prefix": prefix,
                "suffix": "",
                "zero_pad": 5,
                "start_index": 0,
                "include_source_stem": True,
                "image_format": image_format,
            },
        }
        headers = {"Idempotency-Key": idempotency_key or str(uuid.uuid4())}
        res = self._client._request("POST", "/api/v1/jobs", json=payload, headers=headers)
        return JobHandle(self._client, res["job"])


class _ImagesNamespace:
    def __init__(self, client: VisionOps) -> None:
        self._client = client

    def transform(
        self,
        source_paths: list[str],
        output_relative_dir: str,
        *,
        resize_mode: str = "none",
        width: int | None = None,
        height: int | None = None,
        rotate_deg: int = 0,
        color_mode: str = "keep",
        output_format: str = "jpg",
        input_root_alias: str = "output",
        output_root_alias: str = "output",
    ) -> JobHandle:
        payload = {
            "operation": "image.transform",
            "input_root_alias": input_root_alias,
            "output_root_alias": output_root_alias,
            "output_relative_dir": output_relative_dir,
            "source_paths": source_paths,
            "resize_mode": resize_mode,
            "width": width,
            "height": height,
            "rotate_deg": rotate_deg,
            "color_mode": color_mode,
            "output_format": output_format,
        }
        res = self._client._request("POST", "/api/v1/jobs", json=payload, headers={"Idempotency-Key": str(uuid.uuid4())})
        return JobHandle(self._client, res["job"])


class _DatasetsNamespace:
    def __init__(self, client: VisionOps) -> None:
        self._client = client

    def split(
        self,
        relative_paths: list[str],
        output_relative_dir: str,
        *,
        input_root_alias: str = "output",
        train_ratio: float = 0.7,
        val_ratio: float = 0.2,
        test_ratio: float = 0.1,
        seed: int = 42,
        group_by_source: bool = True,
    ) -> dict[str, Any]:
        return self._client._request(
            "POST",
            "/api/v1/datasets/split",
            json={
                "input_root_alias": input_root_alias,
                "output_root_alias": "output",
                "output_relative_dir": output_relative_dir,
                "relative_paths": relative_paths,
                "train_ratio": train_ratio,
                "val_ratio": val_ratio,
                "test_ratio": test_ratio,
                "seed": seed,
                "group_by_source": group_by_source,
            },
        )

    def qc(
        self,
        relative_paths: list[str],
        *,
        input_root_alias: str = "output",
        blur_threshold: float = 15.0,
        save_report_dir: str | None = None,
    ) -> dict[str, Any]:
        return self._client._request(
            "POST",
            "/api/v1/datasets/qc",
            json={
                "input_root_alias": input_root_alias,
                "relative_paths": relative_paths,
                "blur_threshold": blur_threshold,
                "save_report_dir": save_report_dir,
            },
        )


class _JobsNamespace:
    def __init__(self, client: VisionOps) -> None:
        self._client = client

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        return self._client._request("GET", "/api/v1/jobs", params={"limit": limit})["items"]

    def get(self, job_id: str) -> dict[str, Any]:
        return self._client._request("GET", f"/api/v1/jobs/{job_id}")["job"]

    def cancel(self, job_id: str) -> dict[str, Any]:
        return self._client._request("POST", f"/api/v1/jobs/{job_id}/cancel")["job"]

    def retry(self, job_id: str) -> dict[str, Any]:
        return self._client._request("POST", f"/api/v1/jobs/{job_id}/retry")["job"]


class _IntegrationsNamespace:
    def __init__(self, client: VisionOps) -> None:
        self._client = client

    def s3_list(self, *, bucket: str, endpoint_url: str | None = None, access_key: str | None = None, secret_key: str | None = None, prefix: str = "") -> dict[str, Any]:
        return self._client._request(
            "POST",
            "/api/v1/integrations/s3/list",
            json={"bucket": bucket, "endpoint_url": endpoint_url, "access_key": access_key, "secret_key": secret_key, "prefix": prefix},
        )

    def s3_download(self, *, bucket: str, key: str, target_root_alias: str = "input", target_relative_path: str | None = None, endpoint_url: str | None = None, access_key: str | None = None, secret_key: str | None = None) -> dict[str, Any]:
        return self._client._request(
            "POST",
            "/api/v1/integrations/s3/download",
            json={"bucket": bucket, "key": key, "target_root_alias": target_root_alias, "target_relative_path": target_relative_path, "endpoint_url": endpoint_url, "access_key": access_key, "secret_key": secret_key},
        )

    def s3_upload(self, *, bucket: str, source_relative_path: str, key: str | None = None, source_root_alias: str = "output", endpoint_url: str | None = None, access_key: str | None = None, secret_key: str | None = None) -> dict[str, Any]:
        return self._client._request(
            "POST",
            "/api/v1/integrations/s3/upload",
            json={"bucket": bucket, "source_root_alias": source_root_alias, "source_relative_path": source_relative_path, "key": key, "endpoint_url": endpoint_url, "access_key": access_key, "secret_key": secret_key},
        )

    def push_label_studio(self, *, base_url: str, api_token: str, project_id: int, predictions_relative_path: str | None = None, tasks: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return self._client._request(
            "POST",
            "/api/v1/integrations/label-studio/push",
            json={"base_url": base_url, "api_token": api_token, "project_id": project_id, "predictions_relative_path": predictions_relative_path, "tasks": tasks},
        )

    def push_mlflow(self, *, tracking_uri: str, run_id: str, experiment_name: str = "VisionOps-Studio") -> dict[str, Any]:
        return self._client._request(
            "POST",
            "/api/v1/integrations/mlflow/push",
            json={"tracking_uri": tracking_uri, "experiment_name": experiment_name, "run_id": run_id},
        )

    def export_sql(self, *, run_name: str, output_relative_dir: str = "sql_export", connection_url: str | None = None, frame_records: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        return self._client._request(
            "POST",
            "/api/v1/sql/export-manifest",
            json={"run_name": run_name, "output_relative_dir": output_relative_dir, "connection_url": connection_url, "frame_records": frame_records or []},
        )


class VisionOps:
    """Synchronous client for VisionOps Studio REST API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport)
        self.video = _VideoNamespace(self)
        self.images = _ImagesNamespace(self)
        self.datasets = _DatasetsNamespace(self)
        self.jobs = _JobsNamespace(self)
        self.integrations = _IntegrationsNamespace(self)

    @classmethod
    def from_env(cls) -> VisionOps:
        return cls(
            base_url=os.environ.get("VISIONOPS_BASE_URL", "http://127.0.0.1:8080"),
            api_key=os.environ.get("VISIONOPS_API_KEY"),
        )

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        resp = self._http.request(method, path, **kwargs)
        resp.raise_for_status()
        return resp.json()

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/api/v1/health/ready")

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> VisionOps:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
