# Model Compatibility & Licensing (`MODEL_COMPATIBILITY.md`)

VisionOps Studio **does not redistribute any model weights or proprietary binaries**. Users acquire checkpoints separately under their respective upstream licenses.

| Model / Runtime | Supported Modes | License (Upstream) | Verification Status in `v1.0.0` |
|---|---|---|---|
| **SAM 2** (`sam2-hiera-large`) | `automatic`, `point_box` | Apache-2.0 | Adapter implemented; requires optional `torch` + `sam2` + local checkpoint |
| **SAM 3** (`sam3-text`) | `automatic`, `text_prompt`, `point_box` | Check upstream terms | Registered in capability manifest; adapter planned |
| **DINOv3 + SAM 2** | `one_shot`, `few_shot` | Check upstream terms | Registered in capability manifest; pipeline planned |
| **ONNX / ONNX Runtime** | Export + numerical parity | MIT / Apache-2.0 | Exporter implemented; requires optional `torch`, `onnx`, `onnxruntime` |
| **TensorRT** | FP32 / FP16 (CUDA only) | NVIDIA EULA | Target-specific CUDA host required (not supported on macOS) |
