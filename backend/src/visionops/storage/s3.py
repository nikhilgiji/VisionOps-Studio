"""Optional S3 / S3-compatible (MinIO, R2, GCS-interop) storage connector (OUT-014)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class S3Config:
    bucket: str
    prefix: str = ""
    endpoint_url: str | None = None
    region_name: str | None = None


def is_boto3_available() -> bool:
    try:
        import boto3  # noqa: F401
        return True
    except ImportError:
        return False


class S3StorageConnector:
    """Thin wrapper over boto3 S3 client; raises a clear error if optional [s3] extra is not installed."""

    def __init__(self, config: S3Config, *, client: Any | None = None) -> None:
        self.config = config
        if client is not None:
            self._client = client
        else:
            try:
                import boto3
            except ImportError as exc:
                raise RuntimeError(
                    "S3 connector requires optional dependency 'boto3'. Install with: uv pip install boto3"
                ) from exc
            self._client = boto3.client(
                "s3",
                endpoint_url=config.endpoint_url,
                region_name=config.region_name,
            )

    def list_objects(self, sub_prefix: str = "", *, max_keys: int = 200) -> list[dict[str, Any]]:
        full_prefix = "/".join(p.strip("/") for p in (self.config.prefix, sub_prefix) if p.strip("/"))
        resp = self._client.list_objects_v2(
            Bucket=self.config.bucket,
            Prefix=full_prefix,
            MaxKeys=max_keys,
        )
        return [
            {
                "key": obj["Key"],
                "size_bytes": obj.get("Size", 0),
                "last_modified": str(obj.get("LastModified", "")),
            }
            for obj in resp.get("Contents", [])
        ]

    def download_file(self, key: str, destination: Path) -> Path:
        destination.parent.mkdir(parents=True, exist_ok=True)
        self._client.download_file(self.config.bucket, key, str(destination))
        return destination

    def upload_file(self, source: Path, key: str) -> str:
        self._client.upload_file(str(source), self.config.bucket, key)
        return f"s3://{self.config.bucket}/{key}"
