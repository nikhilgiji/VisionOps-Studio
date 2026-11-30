# Python SDK (`V2.0`)

VisionOps Studio ships both a synchronous (`VisionOps`) and asynchronous (`AsyncVisionOps`) Python client with full parity across Data Engine, Durable Jobs, and the Integrations Hub.

## Quickstart

```python
from visionops.sdk.client import VisionOps

with VisionOps(base_url="http://127.0.0.1:8080") as sdk:
    print(sdk.health())

    # 1. List & probe input videos
    sources = sdk.video.list_sources()
    meta = sdk.video.probe(sources[0]["relative_path"])

    # 2. Submit a durable frame-extraction job
    job = sdk.video.extract_frames(
        sources=[sources[0]["relative_path"]],
        output_relative_dir="sdk_frames_01",
        mode="every_nth",
        every_nth=15,
    )
    print("Submitted job:", job["id"])
```

---

## Integrations Hub SDK (`sdk.integrations`)

```python
with VisionOps(base_url="http://127.0.0.1:8080") as sdk:
    # MinIO / S3: list, download to input/, upload from output/
    objs = sdk.integrations.s3_list(
        bucket="visionops",
        endpoint_url="http://localhost:9000",
        access_key="minioadmin",
        secret_key="minioadmin",
    )
    sdk.integrations.s3_download(
        bucket="visionops",
        key="raw/clip_01.mp4",
        target_root_alias="input",
        endpoint_url="http://localhost:9000",
        access_key="minioadmin",
        secret_key="minioadmin",
    )
    sdk.integrations.s3_upload(
        bucket="visionops",
        source_root_alias="output",
        source_relative_path="sam2_polygons/label_studio_predictions.json",
        endpoint_url="http://localhost:9000",
        access_key="minioadmin",
        secret_key="minioadmin",
    )

    # Label Studio: push SAM 2 polygon predictions directly
    sdk.integrations.push_label_studio(
        base_url="http://localhost:8080",
        api_token="YOUR_LS_TOKEN",
        project_id=1,
        predictions_relative_path="sam2_polygons/label_studio_predictions.json",
    )

    # MLflow: sync a tracked Live Inference run
    sdk.integrations.push_mlflow(
        tracking_uri="http://localhost:5000",
        experiment_name="VisionOps-Studio",
        run_id="inf_1234abcd",
    )

    # SQL Database: export metadata to SQLite or PostgreSQL/MySQL
    sdk.integrations.export_sql(
        run_name="dataset_v2",
        output_relative_dir="sql_export",
        connection_url=None,  # or "postgresql://user:pass@localhost:5432/visionops"
        frame_records=[{"relative_path": "sdk_frames_01/frame_00001.jpg", "frame_index": 0}],
    )
```

---

## Async Client (`AsyncVisionOps`)

```python
import asyncio
from visionops.sdk.async_client import AsyncVisionOps

async def main():
    async with AsyncVisionOps(base_url="http://127.0.0.1:8080") as sdk:
        print(await sdk.health())

asyncio.run(main())
```
