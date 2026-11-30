# Model Compatibility & Licensing (`MODEL_COMPATIBILITY.md`)

VisionOps Studio **does not redistribute any model weights or proprietary binaries**. Users acquire checkpoints separately under their respective upstream licenses.

| Model / Runtime | Supported Modes | License (Upstream) | Verification Status in `v1.0.0` |
|---|---|---|---|
| **SAM 2** (`sam2-hiera-large`) | `automatic`, `point_box` | Apache-2.0 | Adapter implemented; requires optional `torch` + `sam2` + local checkpoint |
| **SAM 3** (`sam3-text`) | `automatic`, `text_prompt`, `point_box` | Check upstream terms | Registered in capability manifest; adapter planned |
| **DINOv3 + SAM 2** | `one_shot`, `few_shot` | Check upstream terms | Registered in capability manifest; pipeline planned |
| **ONNX / ONNX Runtime** | Export + numerical parity | MIT / Apache-2.0 | Exporter implemented; requires optional `torch`, `onnx`, `onnxruntime` |
| **TensorRT** | FP32 / FP16 (CUDA only) | NVIDIA EULA | Target-specific CUDA host required (not supported on macOS) |
| **Ultralytics YOLO (`.pt`/`.onnx`)** | Detection & Instance Segmentation (`boxes + masks`) | AGPL-3.0 / Enterprise | Verified live in `VO-049` Live Video Inference & Metrics Studio |

---

## Quickstart: SAM 2 Automatic Segmentation & Polygon Extraction

1. **Download SAM 2.1 Hiera Large (`.pt`)** into the untracked `./models/` directory (or upload it directly via the **Upload SAM 2 Weight** button in the **Segmentation** tab):
   ```bash
   mkdir -p models
   curl -L -o models/sam2.1_hiera_large.pt \
     https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt
   ```
   *(Optionally, set `VISIONOPS_SAM2_CHECKPOINT=/absolute/path/to/sam2.1_hiera_large.pt` in `.env` if you store weights outside `./models/`.)*
2. **Select Images / Extracted Video Frames:**
   - Extract frames from your video in **Video Studio**, then open **Image Studio** and select the frames you want to segment.
3. **Run Automatic Segmentation & Export Polygons:**
   - Open the **Segmentation** tab in the Dashboard.
   - Set **Class Label**, **Max Polygons / Image**, **Max Points / Polygon** (Douglas–Peucker simplification), and **Output Folder**.
   - Click **Run SAM 2 Auto-Segmentation** to generate normalized Label Studio `polygonlabels` JSON (`label_studio_polygons.json`) ready for direct import into Label Studio.
