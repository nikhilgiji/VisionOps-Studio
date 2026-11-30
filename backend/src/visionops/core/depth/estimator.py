"""Inference-only Depth Calculation Module (VO-029)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from PIL import Image


@dataclass(frozen=True)
class DepthModelCapability:
    model_id: str
    display_name: str
    depth_type: str  # "relative" | "metric"
    available: bool
    unavailable_reason: str | None = None
    license: str = "Apache-2.0"


class DepthAdapter(Protocol):
    def capabilities(self) -> DepthModelCapability: ...


def get_depth_model_registry() -> list[dict]:
    """Honest runtime registry for SOTA and custom depth estimation models."""
    torch_ok = False
    try:
        import torch  # type: ignore[import-not-found]  # noqa: F401
        torch_ok = True
    except ImportError:
        pass

    models_dir = Path("./models").resolve()
    local_depth_files: list[Path] = []
    if models_dir.exists() and models_dir.is_dir():
        for p in models_dir.iterdir():
            try:
                if "depth" in p.name.lower() and (p.is_file() or p.is_symlink()):
                    local_depth_files.append(p)
            except OSError:
                continue
    has_dav2_rel = torch_ok and any("depth" in p.name.lower() and "metric" not in p.name.lower() for p in local_depth_files)
    has_dav2_metric = torch_ok and any("depth" in p.name.lower() and "metric" in p.name.lower() for p in local_depth_files)
    has_onnx_depth = any(p.suffix.lower() == ".onnx" and "depth" in p.name.lower() for p in local_depth_files)

    reason = None if torch_ok else "Requires optional PyTorch/transformers dependencies and local weights."
    models = [
        DepthModelCapability(
            model_id="depth-anything-v2-large",
            display_name="Depth Anything V2 (Large)",
            depth_type="relative",
            available=has_dav2_rel,
            unavailable_reason=None if has_dav2_rel else (reason or "Place Depth Anything V2 weights (e.g. depth_anything_v2_vitl.pth) in ./models/ to enable."),
            license="Apache-2.0",
        ),
        DepthModelCapability(
            model_id="depth-anything-v2-metric",
            display_name="Depth Anything V2 (Metric)",
            depth_type="metric",
            available=has_dav2_metric,
            unavailable_reason=None if has_dav2_metric else (reason or "Place Depth Anything V2 metric weights (e.g. depth_anything_v2_metric_*.pth) in ./models/ to enable."),
            license="Apache-2.0",
        ),
        DepthModelCapability(
            model_id="custom-onnx-depth",
            display_name="Custom ONNX Depth Model",
            depth_type="relative",
            available=has_onnx_depth,
            unavailable_reason=None if has_onnx_depth else "Place a *depth*.onnx model in ./models/ to enable.",
            license="User-defined",
        ),
    ]
    return [asdict(m) for m in models]


def save_depth_map_artifacts(
    depth_values_2d: list[list[float]],
    output_dir: Path,
    stem: str,
    *,
    model_id: str,
    depth_type: str = "relative",
) -> dict:
    """Save a normalized 16-bit grayscale depth PNG and provenance manifest."""
    if not depth_values_2d or not depth_values_2d[0]:
        raise ValueError("depth_values_2d must be a non-empty 2D grid")

    output_dir.mkdir(parents=True, exist_ok=True)
    height = len(depth_values_2d)
    width = len(depth_values_2d[0])
    flat = [float(v) for row in depth_values_2d for v in row]
    d_min, d_max = min(flat), max(flat)
    span = (d_max - d_min) or 1.0

    scaled = [int(round(((v - d_min) / span) * 65535.0)) for v in flat]
    img_16 = Image.new("I;16", (width, height))
    img_16.putdata(scaled)
    png_path = output_dir / f"{stem}_depth16.png"
    img_16.save(png_path, format="PNG")

    manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "depth_type": depth_type,
        "width": width,
        "height": height,
        "min_depth": round(d_min, 6),
        "max_depth": round(d_max, 6),
        "output_file": png_path.name,
    }
    (output_dir / f"{stem}_depth_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
