# Python SDK (`VisionOps`)

The VisionOps Python SDK is a lightweight `httpx` client over the versioned FastAPI REST API—no PyTorch or TensorRT required on the client machine.

## Example

```python
from visionops.sdk.client import VisionOps

with VisionOps(base_url="http://127.0.0.1:8080") as client:
    # 1. Inspect available videos
    sources = client.video.list_sources()
    print(sources)

    # 2. Submit a durable frame extraction job
    job = client.video.extract_frames(
        source_paths=[sources[0]["relative_path"]],
        output_relative_dir="sdk_dataset_01",
        mode="every_nth",
        every_nth=10,
        image_format="jpg",
    )

    # 3. Wait for completion
    result = job.wait()
    print(result["result"])
```
