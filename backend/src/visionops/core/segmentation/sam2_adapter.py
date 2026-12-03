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
        self._auto_generator: Any | None = None
        self._hf_model: Any | None = None
        self._hf_device: str = "cpu"

    def capabilities(self) -> CapabilityManifest:
        torch_ok = False
        torch_load_err: str | None = None
        sam2_ok = False
        hf_sam2_ok = False
        cuda_ok = False
        try:
            import torch  # type: ignore[import-not-found]
            torch_ok = True
            cuda_ok = bool(torch.cuda.is_available())
        except ImportError:
            pass
        except OSError as exc:
            torch_load_err = (
                f"PyTorch is installed but its native DLL failed to load ({exc}). "
                "On Windows, install Microsoft Visual C++ Redistributable (x64) or re-run setup in CPU mode."
            )
        try:
            import sam2  # type: ignore[import-not-found]  # noqa: F401
            sam2_ok = True
        except ImportError:
            pass
        try:
            import safetensors  # type: ignore[import-not-found]  # noqa: F401
            from transformers import Sam2Model  # type: ignore[import-not-found]  # noqa: F401
            hf_sam2_ok = True
        except ImportError:
            pass

        ckpt_ok = self.checkpoint_path is not None and self.checkpoint_path.exists()
        suffix = self.checkpoint_path.suffix.lower() if (self.checkpoint_path is not None) else ""
        is_safetensors = ckpt_ok and suffix == ".safetensors"
        is_pt = ckpt_ok and suffix in {".pt", ".pth"}

        # Strict format-to-backend parity (WIN-015): .pt requires Meta 'sam2'; .safetensors requires transformers+safetensors
        if is_safetensors:
            backend_ok = hf_sam2_ok
        elif is_pt:
            backend_ok = sam2_ok
        else:
            backend_ok = hf_sam2_ok or sam2_ok

        available = torch_ok and backend_ok and ckpt_ok
        reason = None
        if not torch_ok:
            reason = torch_load_err or "PyTorch not installed (install optional [ai] or [gpu] extra)."
        elif not ckpt_ok:
            reason = "SAM 2 checkpoint file not configured or missing."
        elif not backend_ok:
            if is_pt:
                reason = (
                    "Custom SAM 2 .pt checkpoints require the separate Meta 'sam2' package, which is not installed. "
                    "Use the default Hugging Face model.safetensors checkpoint (supported via transformers) or install 'sam2'."
                )
            else:
                reason = "Install transformers and safetensors (optional [ai] extra) for Hugging Face SAM 2 .safetensors checkpoints."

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
        import torch  # type: ignore[import-not-found]

        device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        if self.checkpoint_path is not None and self.checkpoint_path.suffix.lower() == ".safetensors":
            from safetensors.torch import load_file  # type: ignore[import-not-found]
            from transformers import Sam2Config, Sam2HieraDetConfig, Sam2Model, Sam2VisionConfig  # type: ignore[import-not-found]

            sd = load_file(str(self.checkpoint_path), device="cpu")
            # Auto-detect Hiera Large (144) vs Base+/Small/Tiny (112/96) from patch_embed
            hidden_dim = int(sd["vision_encoder.backbone.patch_embed.projection.weight"].shape[0]) if "vision_encoder.backbone.patch_embed.projection.weight" in sd else 144
            if hidden_dim == 144:
                backbone_cfg = Sam2HieraDetConfig(
                    hidden_size=144,
                    num_attention_heads=2,
                    blocks_per_stage=[2, 6, 36, 4],
                    embed_dim_per_stage=[144, 288, 576, 1152],
                    num_attention_heads_per_stage=[2, 4, 8, 16],
                    global_attention_blocks=[23, 33, 43],
                    window_positional_embedding_background_size=[7, 7],
                    window_size_per_stage=[8, 4, 16, 8],
                )
                channel_list = [1152, 576, 288, 144]
            else:
                backbone_cfg = Sam2HieraDetConfig(hidden_size=hidden_dim)
                channel_list = [hidden_dim * 8, hidden_dim * 4, hidden_dim * 2, hidden_dim]

            hf_cfg = Sam2Config(vision_config=Sam2VisionConfig(backbone_config=backbone_cfg, backbone_channel_list=channel_list))
            hf_model = Sam2Model(hf_cfg)
            hf_model.load_state_dict(sd, strict=False)
            hf_model.eval().to(device)
            self._hf_model = hf_model
            self._hf_device = device
            return

        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator  # type: ignore[import-not-found]
        from sam2.build_sam import build_sam2  # type: ignore[import-not-found]
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore[import-not-found]

        cfg_name = self.model_cfg
        if self.checkpoint_path is not None and "sam2.1" in self.checkpoint_path.name.lower() and "sam2.1" not in cfg_name:
            cfg_name = "configs/sam2.1/sam2.1_hiera_l.yaml"
        model = build_sam2(cfg_name, str(self.checkpoint_path), device=device)
        self._predictor = SAM2ImagePredictor(model)
        self._auto_generator = SAM2AutomaticMaskGenerator(model)

    def predict_automatic(
        self,
        image_path: Path,
        label: str = "Object",
        *,
        max_polygons: int = 20,
        max_points_per_polygon: int = 24,
    ) -> list[PolygonPrediction]:
        if getattr(self, "_auto_generator", None) is None and getattr(self, "_hf_model", None) is None:
            self.load()
        import numpy as np  # type: ignore[import-not-found]
        from PIL import Image

        with Image.open(image_path) as im:
            rgb = np.array(im.convert("RGB"))

        if getattr(self, "_hf_model", None) is not None:
            import cv2  # type: ignore[import-not-found]
            import torch  # type: ignore[import-not-found]
            import torch.nn.functional as F  # type: ignore[import-not-found]

            h, w = rgb.shape[:2]
            resized = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            norm = (resized - mean) / std
            pixel_values = torch.from_numpy(norm).permute(2, 0, 1).unsqueeze(0).to(self._hf_device)

            grid_pts = [[[float(gx), float(gy)]] for gy in np.linspace(128, 896, 6) for gx in np.linspace(128, 896, 6)]
            input_points = torch.tensor([grid_pts], dtype=torch.float32, device=self._hf_device)
            input_labels = torch.ones((1, len(grid_pts), 1), dtype=torch.long, device=self._hf_device)

            with torch.no_grad():
                outputs = self._hf_model(pixel_values=pixel_values, input_points=input_points, input_labels=input_labels, multimask_output=False)
                pred_masks = outputs.pred_masks[0, :, 0]
                iou_scores = outputs.iou_scores[0, :, 0].detach().cpu().tolist()
                up_masks = F.interpolate(pred_masks.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False).squeeze(1)
                bin_masks = (up_masks > 0.0).detach().cpu().numpy()

            masks = [
                {"segmentation": m_arr, "area": int(m_arr.sum()), "predicted_iou": float(sc)}
                for m_arr, sc in zip(bin_masks, iou_scores)
                if int(m_arr.sum()) > 100 and float(sc) >= 0.5
            ]
        else:
            masks = self._auto_generator.generate(rgb)
        masks_sorted = sorted(masks, key=lambda m: float(m.get("predicted_iou", 0.0)), reverse=True)[: max(1, max_polygons)]

        preds: list[PolygonPrediction] = []
        for m in masks_sorted:
            score = float(m.get("predicted_iou", 0.0))
            seg = m.get("segmentation")
            pts: list[tuple[float, float]] = []

            if seg is not None:
                try:
                    import cv2  # type: ignore[import-not-found]
                    contours, _ = cv2.findContours(seg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        largest = max(contours, key=cv2.contourArea)
                        peri = cv2.arcLength(largest, True)
                        approx = cv2.approxPolyDP(largest, 0.005 * peri, True).reshape(-1, 2)
                        if len(approx) > max_points_per_polygon:
                            idxs = np.linspace(0, len(approx) - 1, max_points_per_polygon, dtype=int)
                            approx = approx[idxs]
                        pts = [(float(p[0]), float(p[1])) for p in approx]
                except ImportError:
                    pass

            if len(pts) < 3:
                x, y, w, h = [float(v) for v in m["bbox"]]
                pts = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]

            preds.append(PolygonPrediction(label=label, points_xy=pts, score=score))
        return preds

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
