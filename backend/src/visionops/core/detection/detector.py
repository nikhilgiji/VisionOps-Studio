"""Inference-only Object Detection Module & COCO/YOLO/Label Studio Box Exporters (VO-031)."""

from __future__ import annotations

import importlib.util
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class DetectionModelCapability:
    model_id: str
    display_name: str
    supported_modes: list[str]
    available: bool
    unavailable_reason: str | None = None
    license: str = "Apache-2.0"


def get_detection_model_registry(models_dir: Path | None = None) -> list[dict]:
    mdir = (models_dir or Path("./models")).resolve()
    torch_ok = importlib.util.find_spec("torch") is not None
    transformers_ok = importlib.util.find_spec("transformers") is not None
    ultralytics_ok = importlib.util.find_spec("ultralytics") is not None

    gdino_dir = mdir / "grounding-dino-tiny"
    gdino_weights = gdino_dir.is_dir() and (
        any(gdino_dir.glob("*.safetensors")) or any(gdino_dir.glob("*.bin"))
    )
    gdino_ok = torch_ok and transformers_ok and gdino_weights
    if not (torch_ok and transformers_ok):
        gdino_reason: str | None = "Requires PyTorch and transformers (install .[ai] extra)."
    elif not gdino_weights:
        gdino_reason = "Run `visionops-download-models --only grounding-dino` to download weights into ./models/."
    else:
        gdino_reason = None

    rtdetr_file = mdir / "rtdetr-l.pt"
    rtdetr_ok = torch_ok and ultralytics_ok and rtdetr_file.is_file()
    if not (torch_ok and ultralytics_ok):
        rtdetr_reason: str | None = "Requires PyTorch and ultralytics (install .[ai] extra)."
    elif not rtdetr_file.is_file():
        rtdetr_reason = "Run `visionops-download-models --only rtdetr` to download rtdetr-l.pt into ./models/."
    else:
        rtdetr_reason = None

    models = [
        DetectionModelCapability(
            model_id="grounding-dino-base",
            display_name="Grounding DINO (Text-Prompted)",
            supported_modes=["text_prompt"],
            available=gdino_ok,
            unavailable_reason=gdino_reason,
            license="Apache-2.0",
        ),
        DetectionModelCapability(
            model_id="rt-detr-l",
            display_name="RT-DETR Large (ONNX / PyTorch)",
            supported_modes=["automatic"],
            available=rtdetr_ok,
            unavailable_reason=rtdetr_reason,
            license="Apache-2.0",
        ),
    ]
    return [asdict(m) for m in models]


def export_boxes_coco(tasks: list[dict]) -> dict:
    """Export bounding-box predictions to standard COCO JSON format."""
    categories: dict[str, int] = {}
    images_out: list[dict] = []
    annotations_out: list[dict] = []
    ann_id = 1

    for img_id, task in enumerate(tasks, start=1):
        w, h = int(task["original_width"]), int(task["original_height"])
        images_out.append({"id": img_id, "file_name": task["image_url"], "width": w, "height": h})
        for det in task.get("detections", []):
            label = str(det["label"])
            if label not in categories:
                categories[label] = len(categories) + 1
            x1, y1, x2, y2 = [float(v) for v in det["box_xyxy"]]
            bw, bh = max(0.0, x2 - x1), max(0.0, y2 - y1)
            annotations_out.append(
                {
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": categories[label],
                    "bbox": [round(x1, 2), round(y1, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "score": det.get("score"),
                    "iscrowd": 0,
                }
            )
            ann_id += 1

    return {
        "images": images_out,
        "annotations": annotations_out,
        "categories": [{"id": cid, "name": name} for name, cid in categories.items()],
    }


def export_boxes_yolo(tasks: list[dict]) -> dict:
    """Export bounding-box predictions to normalized YOLO txt lines per image."""
    class_to_id: dict[str, int] = {}
    files: dict[str, list[str]] = {}

    for task in tasks:
        w, h = float(task["original_width"]), float(task["original_height"])
        lines: list[str] = []
        for det in task.get("detections", []):
            label = str(det["label"])
            if label not in class_to_id:
                class_to_id[label] = len(class_to_id)
            x1, y1, x2, y2 = [float(v) for v in det["box_xyxy"]]
            cx = ((x1 + x2) / 2.0) / w
            cy = ((y1 + y2) / 2.0) / h
            bw = max(0.0, x2 - x1) / w
            bh = max(0.0, y2 - y1) / h
            lines.append(f"{class_to_id[label]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
        files[task["image_url"]] = lines

    return {"classes": list(class_to_id.keys()), "files": files}


def export_boxes_label_studio(tasks: list[dict], *, model_version: str = "visionops-det-v2") -> list[dict]:
    """Export bounding-box predictions to Label Studio rectanglelabels JSON ([0, 100] coordinates)."""
    exported: list[dict] = []
    for task in tasks:
        w, h = float(task["original_width"]), float(task["original_height"])
        results: list[dict] = []
        for det in task.get("detections", []):
            x1, y1, x2, y2 = [float(v) for v in det["box_xyxy"]]
            item: dict = {
                "id": f"box-{uuid.uuid4().hex[:8]}",
                "from_name": "label",
                "to_name": "image",
                "type": "rectanglelabels",
                "original_width": int(w),
                "original_height": int(h),
                "image_rotation": 0,
                "value": {
                    "x": round((x1 / w) * 100.0, 4),
                    "y": round((y1 / h) * 100.0, 4),
                    "width": round(((x2 - x1) / w) * 100.0, 4),
                    "height": round(((y2 - y1) / h) * 100.0, 4),
                    "rectanglelabels": [det["label"]],
                },
            }
            if det.get("score") is not None:
                item["score"] = round(float(det["score"]), 4)
            results.append(item)
        exported.append({"data": {"image": task["image_url"]}, "predictions": [{"model_version": model_version, "result": results}]})
    return exported
