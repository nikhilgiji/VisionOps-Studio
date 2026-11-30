# AI & Deployment Studios (`V2.0`)

VisionOps Studio provides dedicated, consistent UI workspaces for **Auto Segment**, **Auto Depth**, **Auto Detect**, **Live Inference & Metrics**, **Model Evaluation (TIDE)**, and **Conversion Studio**.

---

## 1. Auto Segment (SAM 2 / SAM 3 / DINOv3 + SAM 2)

Automatically segment extracted video frames or images, export simplified **Label Studio `polygonlabels` JSON**, and save **colored polygon overlay frames**.

### Default Models
- **SAM 2.1 Hiera Large (`models/sam2.1_hiera_large.pt`)** — Default, runs on CUDA, Apple Silicon MPS, or CPU.
- **Hugging Face `.safetensors` (`models/model.safetensors`)** — Supported natively via `transformers.Sam2Model`.
- **SAM 3** & **DINOv3 + SAM 2** — Selectable in the **Segmentation Model** dropdown (requires `HF_TOKEN` or uploaded weights).

### Workflow
1. Select a video from `input/` (or click **Upload Video**), choose **Sample Every Nth Frame**, and click **Load Frames**.
2. Choose **Segmentation Model**, **Class Label**, **Max Polygons / Image**, **Max Points / Polygon** (Douglas–Peucker simplification), and **Output Folder** (relative under `output/` or a full local path when `VISIONOPS_ALLOW_LOCAL_ABSOLUTE_PATHS=true`).
3. Click **Run Automatic SAM 2 Segmentation**.
4. Outputs saved:
   - `<output_folder>/label_studio_predictions.json` (normalized `polygonlabels` ready for Label Studio)
   - `<output_folder>/overlays/<frame>_overlay.jpg` (semi-transparent colored polygon overlays)

---

## 2. Auto Depth (Depth Anything V2)

Generate **16-bit lossless depth PNGs** and **colorized depth previews** from video frames or images.

### Default Models
- **Depth Anything V2 Small (Relative)** — `models/depth_anything_v2_vits.pth`
- **Depth Anything V2 Metric VKITTI Large** — `models/depth_anything_v2_metric_vkitti_vitl.pth`
- **Custom Depth Models** — Click **Upload Custom Depth Model (`./models/`)** to use your own `.pth`, `.pt`, `.safetensors`, or `.onnx` weight.

### Workflow
1. Select a video (or upload one) and click **Load Frames**.
2. Choose **Depth Model**, **Depth Map Colormap** (`Inferno`, `Viridis`, `Plasma`, `Magma`, `Grayscale`), and **Output Folder**.
3. Click **Run Automatic Depth Estimation**.
4. Outputs saved:
   - `<output_folder>/<frame>_depth_16bit.png` (16-bit lossless depth map)
   - `<output_folder>/<frame>_depth_color.jpg` (colorized preview)
   - `<output_folder>/depth_manifest.json`

---

## 3. Auto Detect (Grounding DINO & RT-DETR-Large)

Run automatic bounding-box detection with zero-shot text prompts or fast real-time COCO detection.

### Default Models
- **Grounding DINO Tiny (`models/grounding-dino-tiny/`)** — Default zero-shot detector. Enter class labels in quotes separated by commas (e.g., `"person", "car", "cup"`).
- **RT-DETR-Large (`models/rtdetr-l.pt`)** — Fast real-time transformer detector (80 COCO classes).
- **Custom Models** — Upload any `.pt`, `.pth`, `.safetensors`, or `.onnx` detector via **Upload Detection Weight (`./models/`)**.

### Workflow
1. Select a video (or upload one) and click **Load Frames**.
2. Choose **Detection Model**, enter **Class Labels** (for Grounding DINO), set **Max Boxes / Confidence**, and set **Output Folder**.
3. Click **Run Automatic Detection**.
4. Outputs saved:
   - `<output_folder>/overlays/<frame>_boxes.jpg` (annotated bounding-box overlays)
   - `<output_folder>/grounding_dino_detections.json` or `rtdetr_detections.json`
   - Use the **COCO / YOLO / Label Studio Export** card below to export in your preferred annotation format.

---

## 4. Live Inference & Metrics (`VO-049`)

Evaluate your own externally trained vision models on a **single video** or an **entire folder of videos**, inspect real-time annotated playback, and compare runs in an **MLflow-style tracking table**.

### Supported Formats & Model Types
- **Extensions:** `.pt`, `.pth`, `.onnx`, `.safetensors`, `.torchscript`, `.jit`, `.engine`, `.plan`, `.tflite`, `.mlpackage`, `.mlmodel`, `.gguf`, `.bin`, `.h5`, `.pb`.
- **Tasks:** Object Detection, Segmentation (boxes + masks), Classification, OCR, Vision-Language Model (VLM with custom prompt), Depth, Custom.
- **Ultralytics `.pt` / `.onnx` Live Execution:** Automatically loads on `cuda` / `mps` / `cpu`, draws real bounding boxes + segmentation masks, and stitches an H.264 annotated preview video (`annotated_preview.mp4`).

### Model Config Files (YAML / JSON / TOML)
Click **Upload Config (YAML/JSON)** to upload an inference config into `./models/`. Any key present in the config overrides the UI defaults (`conf`, `iou`, `classes`, `names`, `imgsz`, `auto_resize`, `resize_mode`, `boxes`, `masks`, `every_nth`, `max_frames`, `prompt`). If no config is selected, UI defaults are used.

### Input Size Validation & Auto-Resize
- Enter **Model Input Width × Height** (e.g. `240 × 240`) if your model was trained at a fixed resolution.
- **Auto-Resize ON:** Mismatched videos are automatically resized via **Letterbox (Preserve Aspect)** or **Stretch (Exact W×H)**.
- **Auto-Resize OFF (Strict):** Fails fast with HTTP `422` and a clear resolution mismatch warning.

### Exports & Interactive Plotly Dashboard
- Every run automatically saves `per_frame_results.csv` and `per_frame_results.json` in its output folder.
- Click **Export CSV**, **Export JSON**, or **Open Interactive Plotly Dashboard** (zoomable Plotly charts for Latency, Confidence, Detections/Frame, and Class Distribution).

---

## 5. Model Evaluation (TIDE Diagnostics · `VO-040`)

**TIDE (Toolbox for Identifying Object Detection Errors)** breaks down *why* a detector lost accuracy into 6 actionable error buckets:
- **Cls** (wrong class), **Loc** (inaccurate box), **Both**, **Dupe** (duplicate boxes → tune NMS), **Bg** (background false positive), and **Miss** (missed object).

Upload your **Ground Truth (`.json`)** and **Predictions (`.json`)** files (or edit the built-in sample), choose your **IoU Threshold** (default `0.50`), and click **Run TIDE Evaluation** to inspect Precision, Recall, True Positives, and the visual error breakdown with remediation tips.

---

## 6. Conversion Studio (`VO-011`)

Convert PyTorch `.pt` models in `./models/` to deployment formats with automatic **ONNX Runtime** verification:
- **Target Formats:** `ONNX (.onnx)`, `PyTorch JIT (.jit.pt)`, `TorchScript (.torchscript)`, `CoreML (.mlpackage)`.
- **Precision:** `FP32 (Full)`, `FP16 (Half)`, `INT8 (Quantized)` (uses `onnxruntime.quantization.quantize_dynamic` for ONNX on CPU/Mac).
- **Hardware Honesty:** TensorRT and CUDA are honestly reported as `Not Installed` on macOS / non-NVIDIA hosts.
