"""Tests for S3 storage connector (OUT-014) and Conversion Studio capabilities (VO-011)."""

from __future__ import annotations

from pathlib import Path

from visionops.core.conversion.onnx_export import get_conversion_capabilities
from visionops.storage.s3 import S3Config, S3StorageConnector


class _FakeS3Client:
    def __init__(self) -> None:
        self.uploaded: list[tuple[str, str, str]] = []

    def list_objects_v2(self, Bucket: str, Prefix: str, MaxKeys: int) -> dict:
        return {
            "Contents": [
                {"Key": f"{Prefix}/clip_01.mp4", "Size": 1024, "LastModified": "2026-11-28T00:00:00Z"},
            ]
        }

    def download_file(self, bucket: str, key: str, dest: str) -> None:
        Path(dest).write_bytes(b"fake-s3-data")

    def upload_file(self, src: str, bucket: str, key: str) -> None:
        self.uploaded.append((src, bucket, key))


def test_out014_s3_connector_list_download_upload(tmp_path: Path) -> None:
    fake = _FakeS3Client()
    s3 = S3StorageConnector(S3Config(bucket="visionops-demo", prefix="raw"), client=fake)

    objs = s3.list_objects("videos")
    assert len(objs) == 1
    assert objs[0]["key"] == "raw/videos/clip_01.mp4"

    dl = s3.download_file("raw/videos/clip_01.mp4", tmp_path / "dl.mp4")
    assert dl.read_bytes() == b"fake-s3-data"

    uri = s3.upload_file(dl, "processed/clip_01.mp4")
    assert uri == "s3://visionops-demo/processed/clip_01.mp4"
    assert len(fake.uploaded) == 1


def test_vo011_conversion_capabilities_honest_reporting() -> None:
    caps = get_conversion_capabilities()
    assert set(caps.keys()) == {
        "torch_available",
        "onnx_available",
        "onnxruntime_available",
        "tensorrt_available",
        "cuda_available",
    }
