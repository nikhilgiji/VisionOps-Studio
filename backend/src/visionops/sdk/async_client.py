"""Asynchronous Python SDK for VisionOps Studio (VO-044 / DX-007)."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from typing import Any

import httpx


class AsyncJobHandle:
    def __init__(self, client: AsyncVisionOps, job_data: dict[str, Any]) -> None:
        self._client = client
        self.id: str = job_data["id"]
        self.data: dict[str, Any] = job_data

    @property
    def status(self) -> str:
        return str(self.data["status"])

    async def refresh(self) -> dict[str, Any]:
        self.data = await self._client.jobs.get(self.id)
        return self.data

    async def cancel(self) -> dict[str, Any]:
        self.data = await self._client.jobs.cancel(self.id)
        return self.data

    async def wait(self, *, poll_interval: float = 0.25, timeout: float = 300.0) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        terminal = {"completed", "failed", "cancelled", "interrupted"}
        while True:
            await self.refresh()
            if self.status in terminal:
                if self.status == "failed":
                    raise RuntimeError(f"Job {self.id} failed: {self.data.get('error_message')}")
                return self.data
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Timed out waiting for job {self.id} (last status: {self.status})")
            await asyncio.sleep(poll_interval)


class _AsyncVideoNamespace:
    def __init__(self, client: AsyncVisionOps) -> None:
        self._client = client

    async def list_sources(self, root_alias: str = "input", relative_dir: str = "") -> list[dict[str, Any]]:
        res = await self._client._request("GET", "/api/v1/sources", params={"root_alias": root_alias, "relative_dir": relative_dir})
        return res["items"]

    async def extract_frames(
        self,
        source_paths: list[str],
        output_relative_dir: str,
        *,
        mode: str = "every_nth",
        every_nth: int = 10,
        target_fps: float = 2.0,
        image_format: str = "jpg",
    ) -> AsyncJobHandle:
        payload = {
            "operation": "video.extract",
            "input_root_alias": "input",
            "output_root_alias": "output",
            "output_relative_dir": output_relative_dir,
            "source_paths": source_paths,
            "mode": mode,
            "every_nth": every_nth,
            "target_fps": target_fps,
            "offset": 0,
            "naming": {
                "prefix": "",
                "suffix": "",
                "zero_pad": 5,
                "start_index": 0,
                "include_source_stem": True,
                "image_format": image_format,
            },
        }
        res = await self._client._request("POST", "/api/v1/jobs", json=payload, headers={"Idempotency-Key": str(uuid.uuid4())})
        return AsyncJobHandle(self._client, res["job"])


class _AsyncJobsNamespace:
    def __init__(self, client: AsyncVisionOps) -> None:
        self._client = client

    async def get(self, job_id: str) -> dict[str, Any]:
        return (await self._client._request("GET", f"/api/v1/jobs/{job_id}"))["job"]

    async def cancel(self, job_id: str) -> dict[str, Any]:
        return (await self._client._request("POST", f"/api/v1/jobs/{job_id}/cancel"))["job"]


class AsyncVisionOps:
    """Non-blocking async client for VisionOps Studio REST API."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8080",
        *,
        api_key: str | None = None,
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.AsyncClient(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout, transport=transport)
        self.video = _AsyncVideoNamespace(self)
        self.jobs = _AsyncJobsNamespace(self)

    @classmethod
    def from_env(cls) -> AsyncVisionOps:
        return cls(
            base_url=os.environ.get("VISIONOPS_BASE_URL", "http://127.0.0.1:8080"),
            api_key=os.environ.get("VISIONOPS_API_KEY"),
        )

    async def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        resp = await self._http.request(method, path, **kwargs)
        resp.raise_for_status()
        return resp.json()

    async def health(self) -> dict[str, Any]:
        return await self._request("GET", "/api/v1/health/ready")

    async def aclose(self) -> None:
        await self._http.aclose()

    async def __aenter__(self) -> AsyncVisionOps:
        return self

    async def __aexit__(self, *args: object) -> None:
        await self.aclose()
