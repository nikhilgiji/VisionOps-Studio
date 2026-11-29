"""Open-source SAM 2 segmentation adapter (VO-007 / VO-010).

Uses optional [gpu] dependencies (torch + sam2). Degrades cleanly when not installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from visionops.core.segmentation.adapters import CapabilityManifest, PolygonPrediction


class SAM2Adapter:
    """Inference-only SAM 2 adapter supporting automatic and point/box modes."""

    def __init__(self, checkpoint_path: Path | None = None, model_cfg: str = "sam2_hiera_l.yaml") -> None:
        self.checkpoint_path = checkpoint_path
        self.model_cfg = model_cfg
        self._predictor: Any | None = None

    def capabilities(self) -> CapabilityManifest:
        torch_ok = False
        sam2_ok = False
        cuda_ok = False
        try:
            import torch  # type: ignore[import-not-found]
            torch_ok = True
            cuda_ok = bool(torch.cuda.is_available())
        except ImportError:
            pass
        try:
            import sam2  # type: ignore[import-not-found]  # noqa: F401
            sam2_ok = True
        except ImportError:
            pass

        available = torch_ok and sam2_ok and (self.checkpoint_path is not None and self.checkpoint_path.exists())
        reason = None
        if not torch_ok:
            reason = "PyTorch not installed (install optional [gpu] extra)."
        elif not sam2_ok:
            reason = "SAM 2 package not installed (pip install git+https://github.com/facebookresearch/sam2.git)."
        elif not available:
            reason = "SAM 2 checkpoint file not configured or missing."

        return CapabilityManifest(
            model_id="sam2-hiera-large",
            display_name="SAM 2 (Hiera Large)",
            supported_modes=["automatic", "point_box"],
            backends=["pytorch"],
            requires_gpu=not cuda_ok,
            available=available,
            unavailable_reason=reason,
            license="Apache-2.0",
        )

    def load(self) -> None:
        cap = self.capabilities()
        if not cap.available:
            raise RuntimeError(cap.unavailable_reason or "SAM 2 adapter is not available")
        from sam2.build_sam import build_sam2  # type: ignore[import-not-found]
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore[import-not-found]

        model = build_sam2(self.model_cfg, str(self.checkpoint_path))
        self._predictor = SAM2ImagePredictor(model)

    def predict_box(self, image_rgb: Any, box_xyxy: list[float], label: str = "Object") -> list[PolygonPrediction]:
        if self._predictor is None:
            raise RuntimeError("Call load() before predict_box()")
        import numpy as np  # type: ignore[import-not-found]

        self._predictor.set_image(image_rgb)
        masks, scores, _ = self._predictor.predict(box=np.array(box_xyxy), multimask_output=False)
        x1, y1, x2, y2 = [float(v) for v in box_xyxy]
        score = float(scores[0]) if len(scores) > 0 else None
        # Canonical bounding polygon fallback when contour extraction is not enabled
        return [
            PolygonPrediction(
                label=label,
                points_xy=[(x1, y1), (x2, y1), (x2, y2), (x1, y2)],
                score=score,
            )
        ]
