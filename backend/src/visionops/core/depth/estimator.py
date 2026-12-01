"""Inference-only Depth Calculation Module (VO-029) — Real Depth Anything V2 & ONNX Depth."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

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


def _is_hf_depth_snapshot(path: Path) -> bool:
    try:
        return path.is_dir() and (path / "config.json").exists() and (
            any(path.glob("*.safetensors")) or any(path.glob("*.bin"))
        )
    except OSError:
        return False


def _find_depth_hf_dir(models_dir: Path, *, metric: bool) -> Path | None:
    if not models_dir.exists():
        return None
    preferred = (
        ("depth-anything-v2-metric-large-hf", "depth-anything-v2-metric-small-hf", "depth-anything-v2-metric-indoor-large-hf")
        if metric
        else ("depth-anything-v2-small-hf", "depth-anything-v2-base-hf", "depth-anything-v2-large-hf")
    )
    for name in preferred:
        cand = models_dir / name
        if _is_hf_depth_snapshot(cand):
            return cand
    for entry in sorted(models_dir.iterdir()):
        lname = entry.name.lower()
        if "depth" in lname and (("metric" in lname) == metric) and _is_hf_depth_snapshot(entry):
            return entry
    return None


def _find_onnx_depth_files(models_dir: Path) -> list[Path]:
    if not models_dir.exists():
        return []
    out: list[Path] = []
    for p in sorted(models_dir.iterdir()):
        try:
            if p.is_file() and p.suffix.lower() == ".onnx" and any(k in p.name.lower() for k in ("depth", "dpt", "midas")):
                out.append(p)
        except OSError:
            continue
    return out


def get_depth_model_registry(models_dir: Path | None = None) -> list[dict]:
    """Honest runtime registry for SOTA and custom depth estimation models."""
    mdir = (models_dir or Path("./models")).resolve()
    torch_ok = importlib.util.find_spec("torch") is not None
    transformers_ok = importlib.util.find_spec("transformers") is not None
    ort_ok = importlib.util.find_spec("onnxruntime") is not None

    rel_dir = _find_depth_hf_dir(mdir, metric=False)
    metric_dir = _find_depth_hf_dir(mdir, metric=True)
    onnx_files = _find_onnx_depth_files(mdir)

    has_dav2_rel = torch_ok and transformers_ok and rel_dir is not None
    has_dav2_metric = torch_ok and transformers_ok and metric_dir is not None
    has_onnx_depth = ort_ok and len(onnx_files) > 0

    rt_reason = None if (torch_ok and transformers_ok) else "Requires PyTorch and transformers (install .[ai] extra)."
    models = [
        DepthModelCapability(
            model_id="depth-anything-v2-large",
            display_name="Depth Anything V2 (Relative)",
            depth_type="relative",
            available=has_dav2_rel,
            unavailable_reason=None if has_dav2_rel else (rt_reason or "Run `visionops-download-models --only depth` to download Depth Anything V2 into ./models/."),
            license="Apache-2.0",
        ),
        DepthModelCapability(
            model_id="depth-anything-v2-metric",
            display_name="Depth Anything V2 (Metric)",
            depth_type="metric",
            available=has_dav2_metric,
            unavailable_reason=None if has_dav2_metric else (rt_reason or "Run `visionops-download-models --only depth-metric` to download Depth Anything V2 Metric into ./models/."),
            license="Apache-2.0",
        ),
        DepthModelCapability(
            model_id="custom-onnx-depth",
            display_name="Custom ONNX Depth Model",
            depth_type="relative",
            available=has_onnx_depth,
            unavailable_reason=None if has_onnx_depth else (
                "Requires onnxruntime." if not ort_ok else "Place a *depth*.onnx model in ./models/ to enable."
            ),
            license="User-defined",
        ),
    ]
    return [asdict(m) for m in models]


class DepthPredictor:
    """Real neural depth estimator supporting Depth Anything V2 (Transformers) and custom ONNX depth models."""

    def __init__(self, model_id: str, models_dir: Path) -> None:
        self.model_id = model_id
        self.models_dir = models_dir.resolve()
        self._backend: str = ""
        self._processor: Any = None
        self._hf_model: Any = None
        self._device: str = "cpu"
        self._ort_session: Any = None
        self._load()

    def _load(self) -> None:
        choice = self.model_id.strip()
        # 1. Explicit ONNX file or custom-onnx-depth
        onnx_candidate: Path | None = None
        if choice.lower().endswith(".onnx"):
            cand = (self.models_dir / Path(choice).name).resolve()
            if not cand.exists():
                raise RuntimeError(f"ONNX depth model '{choice}' not found in {self.models_dir}.")
            onnx_candidate = cand
        elif choice == "custom-onnx-depth":
            onnx_files = _find_onnx_depth_files(self.models_dir)
            if not onnx_files:
                raise RuntimeError(f"No *depth*.onnx model found in {self.models_dir}.")
            onnx_candidate = onnx_files[0]

        if onnx_candidate is not None:
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError("onnxruntime is not installed (install .[ai] extra).") from exc
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in ort.get_available_providers() else ["CPUExecutionProvider"]
            self._ort_session = ort.InferenceSession(str(onnx_candidate), providers=providers)
            self._backend = f"onnxruntime ({onnx_candidate.name})"
            return

        # 2. Hugging Face Transformers Depth Anything V2 (Relative or Metric)
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("PyTorch and transformers are required for Depth Anything V2 (install .[ai] extra).") from exc

        is_metric = "metric" in choice.lower()
        hf_dir = (self.models_dir / choice) if _is_hf_depth_snapshot(self.models_dir / choice) else _find_depth_hf_dir(self.models_dir, metric=is_metric)
        if hf_dir is None:
            only_flag = "depth-metric" if is_metric else "depth"
            raise RuntimeError(
                f"Depth Anything V2 ({'Metric' if is_metric else 'Relative'}) Hugging Face weights not found in {self.models_dir}. "
                f"Run: visionops-download-models --models-dir \"{self.models_dir}\" --only {only_flag}"
            )

        self._device = "cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        self._processor = AutoImageProcessor.from_pretrained(str(hf_dir))
        self._hf_model = AutoModelForDepthEstimation.from_pretrained(str(hf_dir)).to(self._device)
        self._hf_model.eval()
        self._backend = f"depth_anything_v2 ({hf_dir.name} · {self._device})"

    @property
    def backend_name(self) -> str:
        return self._backend

    def predict(self, pil_rgb: Image.Image) -> Any:
        """Return a 2D float32 numpy array of shape (H, W) matching pil_rgb."""
        import numpy as np  # type: ignore[import-not-found]

        orig_w, orig_h = pil_rgb.size
        if self._ort_session is not None:
            import cv2  # type: ignore[import-not-found]

            inp = self._ort_session.get_inputs()[0]
            shape = inp.shape
            in_h = int(shape[2]) if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0 else 518
            in_w = int(shape[3]) if len(shape) >= 4 and isinstance(shape[3], int) and shape[3] > 0 else 518
            arr = np.array(pil_rgb.resize((in_w, in_h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            arr = (arr - mean) / std
            tensor = np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)
            out = self._ort_session.run(None, {inp.name: tensor})[0]
            pred = np.squeeze(out).astype(np.float32)
            if pred.ndim == 3:
                pred = pred[0]
            return cv2.resize(pred, (orig_w, orig_h), interpolation=cv2.INTER_CUBIC).astype(np.float32)

        import torch  # type: ignore[import-not-found]

        inputs = self._processor(images=pil_rgb, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = self._hf_model(**inputs)
            predicted_depth = outputs.predicted_depth
        resized = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(orig_h, orig_w),
            mode="bicubic",
            align_corners=False,
        )
        return resized.squeeze().detach().cpu().numpy().astype(np.float32)


def save_depth_visuals(
    depth_f32: Any,
    output_dir: Path,
    stem: str,
    *,
    colormap_name: str = "inferno",
) -> tuple[Path, Path, float, float]:
    """Save 16-bit lossless depth PNG and colorized JPG preview from a float32 depth map."""
    import cv2  # type: ignore[import-not-found]
    import numpy as np  # type: ignore[import-not-found]

    output_dir.mkdir(parents=True, exist_ok=True)
    d_min, d_max = float(np.min(depth_f32)), float(np.max(depth_f32))
    norm = (depth_f32 - d_min) / (d_max - d_min + 1e-6)
    depth_16 = np.clip(norm * 65535.0, 0, 65535).astype(np.uint16)
    depth_8 = np.clip(norm * 255.0, 0, 255).astype(np.uint8)

    raw_16_path = output_dir / f"{stem}_depth_16bit.png"
    cv2.imwrite(str(raw_16_path), depth_16)

    cmap_lookup = {
        "inferno": cv2.COLORMAP_INFERNO,
        "viridis": cv2.COLORMAP_VIRIDIS,
        "plasma": cv2.COLORMAP_PLASMA,
        "magma": cv2.COLORMAP_MAGMA,
    }
    cv_cmap = cmap_lookup.get(colormap_name.lower())
    colored = cv2.applyColorMap(depth_8, cv_cmap) if cv_cmap is not None else cv2.cvtColor(depth_8, cv2.COLOR_GRAY2BGR)
    color_path = output_dir / f"{stem}_depth_color.jpg"
    cv2.imwrite(str(color_path), colored)
    return raw_16_path, color_path, d_min, d_max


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
