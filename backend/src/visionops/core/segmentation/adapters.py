"""SegmentationAdapter protocol, capability registry, and Label Studio exporter (VO-007–VO-010 / AT-08 / AT-09)."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass
from typing import Protocol


@dataclass(frozen=True)
class CapabilityManifest:
    model_id: str
    display_name: str
    supported_modes: list[str]  # e.g., ["automatic", "point_box", "text_prompt", "one_shot", "few_shot"]
    backends: list[str]
    requires_gpu: bool
    available: bool
    unavailable_reason: str | None = None
    license: str = "unknown"


@dataclass(frozen=True)
class PolygonPrediction:
    label: str
    points_xy: list[tuple[float, float]]  # Pixel coordinates in original image space
    score: float | None = None
    has_holes_disclosed: bool = False


class SegmentationAdapter(Protocol):
    def capabilities(self) -> CapabilityManifest: ...


def get_model_registry() -> list[dict]:
    """Honest capability registry: GPU models remain unavailable on CPU-only hosts."""
    manifests = [
        CapabilityManifest(
            model_id="sam2-hiera-large",
            display_name="SAM 2 (Hiera Large)",
            supported_modes=["automatic", "point_box"],
            backends=["pytorch"],
            requires_gpu=True,
            available=False,
            unavailable_reason="Requires qualified CUDA GPU and approved local checkpoint.",
            license="Apache-2.0",
        ),
        CapabilityManifest(
            model_id="sam3-text",
            display_name="SAM 3 (Text / Exemplar)",
            supported_modes=["automatic", "text_prompt", "point_box"],
            backends=["pytorch"],
            requires_gpu=True,
            available=False,
            unavailable_reason="Requires qualified CUDA GPU and approved SAM 3 checkpoint.",
            license="Check upstream license",
        ),
        CapabilityManifest(
            model_id="dinov3-sam2-fewshot",
            display_name="DINOv3 + SAM 2 (One/Few-Shot)",
            supported_modes=["one_shot", "few_shot"],
            backends=["pytorch"],
            requires_gpu=True,
            available=False,
            unavailable_reason="Requires qualified CUDA GPU and approved DINOv3 + SAM 2 checkpoints.",
            license="Check upstream licenses",
        ),
    ]
    return [asdict(m) for m in manifests]


def validate_segmentation_request(model_id: str, mode: str, reference_count: int) -> None:
    registry = {m["model_id"]: m for m in get_model_registry()}
    if model_id not in registry:
        raise ValueError(f"Unknown model_id: {model_id!r}")
    cap = registry[model_id]
    if mode not in cap["supported_modes"]:
        raise ValueError(f"Model {model_id!r} does not support mode {mode!r}")
    if mode == "one_shot" and reference_count != 1:
        raise ValueError("one_shot mode requires exactly 1 reference example")
    if mode == "few_shot" and reference_count < 2:
        raise ValueError("few_shot mode requires at least 2 reference examples")
    if not cap["available"]:
        raise RuntimeError(cap["unavailable_reason"] or "Model is not available on this host")


def export_label_studio_predictions(
    tasks: list[dict],
    *,
    model_version: str,
    from_name: str = "label",
    to_name: str = "image",
) -> list[dict]:
    """Export canonical polygon predictions to Label Studio prediction import JSON ([0, 100] coordinates)."""
    exported: list[dict] = []
    for task in tasks:
        width = float(task["original_width"])
        height = float(task["original_height"])
        if width <= 0 or height <= 0:
            raise ValueError("original_width and original_height must be positive")

        results: list[dict] = []
        for pred in task.get("predictions", []):
            pts_pct = [
                [
                    round(max(0.0, min(100.0, (x / width) * 100.0)), 4),
                    round(max(0.0, min(100.0, (y / height) * 100.0)), 4),
                ]
                for x, y in pred.points_xy
            ]
            item: dict = {
                "id": f"inst-{uuid.uuid4().hex[:8]}",
                "from_name": from_name,
                "to_name": to_name,
                "type": "polygonlabels",
                "original_width": int(width),
                "original_height": int(height),
                "image_rotation": 0,
                "value": {
                    "points": pts_pct,
                    "polygonlabels": [pred.label],
                },
            }
            if pred.score is not None:
                item["score"] = round(float(pred.score), 4)
            results.append(item)

        exported.append(
            {
                "data": {"image": task["image_url"]},
                "predictions": [
                    {
                        "model_version": model_version,
                        "result": results,
                    }
                ],
            }
        )
    return exported
