"""Live Video Inference & MLflow-Style Metrics Tracking Studio (VO-049)."""

from __future__ import annotations

import csv
import io
import json
import statistics
import subprocess
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageStat

from visionops.core.video.extract import ExtractionConfig, extract_frames
from visionops.core.video.naming import NamingConfig

SUPPORTED_MODEL_EXTENSIONS = {
    ".onnx",
    ".pt",
    ".pth",
    ".safetensors",
    ".torchscript",
    ".jit",
    ".engine",
    ".plan",
    ".tflite",
    ".mlpackage",
    ".mlmodel",
    ".gguf",
    ".bin",
    ".h5",
    ".pb",
}

SUPPORTED_MODEL_TASKS = {
    "detection",
    "segmentation",
    "classification",
    "ocr",
    "vlm",
    "depth",
    "custom",
}

SUPPORTED_CONFIG_EXTENSIONS = {".yaml", ".yml", ".json", ".toml", ".cfg", ".ini"}


def list_local_config_files(models_dir: Path) -> list[dict[str, Any]]:
    if not models_dir.exists() or not models_dir.is_dir():
        return []
    items = []
    for p in sorted(models_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_CONFIG_EXTENSIONS:
            items.append({"name": p.name, "size_bytes": p.stat().st_size, "format": p.suffix.lower().lstrip(".")})
    return items


def parse_inference_config(config_path: Path) -> dict[str, Any]:
    """Parse a YAML, JSON, or TOML model config file into normalized inference overrides."""
    ext = config_path.suffix.lower()
    raw_text = config_path.read_text(encoding="utf-8")
    data: Any = {}
    if ext == ".json":
        data = json.loads(raw_text)
    elif ext in {".yaml", ".yml"}:
        import yaml

        data = yaml.safe_load(raw_text) or {}
    elif ext == ".toml":
        import tomllib

        data = tomllib.loads(raw_text)
    else:
        # Attempt JSON then YAML fallback for .cfg/.ini
        try:
            data = json.loads(raw_text)
        except Exception:  # noqa: BLE001
            import yaml

            data = yaml.safe_load(raw_text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config file '{config_path.name}' must parse to a key-value mapping.")
    return data


def list_local_weight_files(models_dir: Path) -> list[dict[str, Any]]:
    if not models_dir.exists() or not models_dir.is_dir():
        return []
    items = []
    for p in sorted(models_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in SUPPORTED_MODEL_EXTENSIONS:
            size_bytes = p.stat().st_size
            items.append(
                {
                    "name": p.name,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 2),
                    "format": p.suffix.lower().lstrip("."),
                }
            )
        elif p.is_dir() and "depth" in p.name.lower() and (p / "config.json").exists():
            size_bytes = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            items.append(
                {
                    "name": p.name,
                    "size_bytes": size_bytes,
                    "size_mb": round(size_bytes / (1024 * 1024), 2),
                    "format": "hf",
                }
            )
    return items


class InferenceRunStore:
    """Lightweight local MLflow-style run logger stored as JSON under var/state/."""

    def __init__(self, store_path: Path) -> None:
        self.store_path = store_path
        self.store_path.parent.mkdir(parents=True, exist_ok=True)

    def list_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        if not self.store_path.exists():
            return []
        try:
            runs = json.loads(self.store_path.read_text(encoding="utf-8")).get("runs", [])
            return runs[:limit]
        except Exception:  # noqa: BLE001
            return []

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        for r in self.list_runs(limit=200):
            if r.get("run_id") == run_id:
                return r
        return None

    def append_run(self, run: dict[str, Any]) -> None:
        runs = self.list_runs(limit=200)
        runs.insert(0, run)
        self.store_path.write_text(json.dumps({"schema_version": 1, "runs": runs[:200]}, indent=2), encoding="utf-8")


def _resize_frame(im: Image.Image, target_w: int, target_h: int, mode: str) -> Image.Image:
    if mode == "stretch":
        return im.resize((target_w, target_h), Image.Resampling.BILINEAR)
    return ImageOps.pad(im, (target_w, target_h), method=Image.Resampling.BILINEAR, color=(0, 0, 0))


def _stitch_annotated_video(annotated_dir: Path, out_mp4: Path, fps: int = 8) -> bool:
    frames = sorted(annotated_dir.glob("ann_*.jpg"))
    if not frames:
        return False
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-framerate",
                str(max(1, fps)),
                "-i",
                str(annotated_dir / "ann_%05d.jpg"),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(out_mp4),
            ],
            check=True,
        )
        return out_mp4.exists()
    except Exception:  # noqa: BLE001
        return False


def _try_load_ultralytics(model_path: Path) -> tuple[Any | None, str | None, str | None]:
    if not model_path.exists() or model_path.suffix.lower() not in {".pt", ".onnx", ".torchscript", ".engine", ".tflite", ".mlpackage"}:
        return None, None, None
    try:
        import torch
        from ultralytics import YOLO

        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        model = YOLO(str(model_path))
        return model, device, None
    except Exception as exc:  # noqa: BLE001
        return None, None, str(exc)


def export_run_csv(run: dict[str, Any]) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["run_id", "model_name", "video_relative_path", "frame_index", "filename", "latency_ms", "fps", "detections", "avg_confidence"],
    )
    writer.writeheader()
    for row in run.get("series", []):
        writer.writerow(
            {
                "run_id": run.get("run_id", ""),
                "model_name": run.get("model_name", ""),
                "video_relative_path": run.get("video_relative_path", ""),
                "frame_index": row.get("frame_index", 0),
                "filename": row.get("filename", ""),
                "latency_ms": row.get("latency_ms", 0.0),
                "fps": row.get("fps", 0.0),
                "detections": row.get("detections", 0),
                "avg_confidence": row.get("avg_confidence", 0.0),
            }
        )
    return buf.getvalue()


def export_run_plotly_html(run: dict[str, Any]) -> str:
    """Generate a self-contained interactive Plotly dashboard HTML for a tracked inference run."""
    series = run.get("series", [])
    frames = [r.get("frame_index", i) for i, r in enumerate(series)]
    latencies = [r.get("latency_ms", 0.0) for r in series]
    confs = [r.get("avg_confidence", 0.0) for r in series]
    dets = [r.get("detections", 0) for r in series]
    classes = run.get("class_counts") or {}
    title = f"{run.get('run_name') or run.get('run_id')} — {run.get('model_name')} ({run.get('video_relative_path')})"
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>VisionOps Interactive Plotly Dashboard — {title}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 24px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 20px; margin-top: 20px; }}
    .card {{ background: #1e293b; border-radius: 14px; padding: 16px; border: 1px solid #334155; }}
    h1 {{ font-size: 18px; margin: 0 0 6px 0; }}
    p {{ font-size: 12px; color: #94a3b8; margin: 0; }}
  </style>
</head>
<body>
  <h1>VisionOps Studio · Interactive Plotly Inference Dashboard</h1>
  <p>{title}</p>
  <div class="grid">
    <div class="card"><div id="lat"></div></div>
    <div class="card"><div id="conf"></div></div>
    <div class="card"><div id="dets"></div></div>
    <div class="card"><div id="cls"></div></div>
  </div>
  <script>
    const frames = {json.dumps(frames)};
    const dark = {{ paper_bgcolor: '#1e293b', plot_bgcolor: '#0f172a', font: {{ color: '#e2e8f0' }}, margin: {{ t: 40, r: 20, b: 40, l: 50 }} }};
    Plotly.newPlot('lat', [{{ x: frames, y: {json.dumps(latencies)}, type: 'scatter', mode: 'lines+markers', name: 'Latency (ms)', line: {{ color: '#818cf8' }} }}], {{ ...dark, title: 'Per-Frame Latency (ms)', xaxis: {{ title: 'Frame' }}, yaxis: {{ title: 'ms' }} }});
    Plotly.newPlot('conf', [{{ x: frames, y: {json.dumps(confs)}, type: 'scatter', mode: 'lines+markers', name: 'Confidence', line: {{ color: '#34d399' }} }}], {{ ...dark, title: 'Mean Confidence Over Time', xaxis: {{ title: 'Frame' }}, yaxis: {{ title: 'Confidence', range: [0, 1] }} }});
    Plotly.newPlot('dets', [{{ x: frames, y: {json.dumps(dets)}, type: 'bar', name: 'Detections', marker: {{ color: '#38bdf8' }} }}], {{ ...dark, title: 'Detections Per Frame', xaxis: {{ title: 'Frame' }}, yaxis: {{ title: 'Count' }} }});
    Plotly.newPlot('cls', [{{ x: {json.dumps(list(classes.keys()))}, y: {json.dumps(list(classes.values()))}, type: 'bar', marker: {{ color: '#f472b6' }} }}], {{ ...dark, title: 'Detected Class Distribution', xaxis: {{ title: 'Class' }}, yaxis: {{ title: 'Total Detections' }} }});
  </script>
</body>
</html>"""


def run_video_inference_session(
    video_path: Path,
    video_relative_path: str,
    work_dir: Path,
    *,
    output_relative_dir: str = ".inference_runs",
    models_dir: Path | None = None,
    model_name: str = "builtin_telemetry_probe",
    config_name: str | None = None,
    run_name: str = "",
    model_task: str = "detection",
    prompt: str = "",
    every_nth: int = 15,
    conf_threshold: float = 0.5,
    max_frames: int = 40,
    input_width: int | None = None,
    input_height: int | None = None,
    auto_resize: bool = False,
    resize_mode: str = "letterbox",
    save_frames: bool = False,
) -> dict[str, Any]:
    """Run frame-by-frame inference on a video and return MLflow-style metrics + annotated preview."""
    applied_config: dict[str, Any] = {}
    filter_classes: list[int] | None = None
    iou_threshold: float | None = None
    plot_boxes = True
    plot_masks = True

    if config_name and models_dir is not None:
        cfg_path = (models_dir / Path(config_name).name).resolve()
        if cfg_path.exists() and cfg_path.is_file() and cfg_path.parent == models_dir.resolve():
            applied_config = parse_inference_config(cfg_path)
            if "conf" in applied_config or "conf_threshold" in applied_config or "confidence" in applied_config:
                conf_threshold = float(applied_config.get("conf_threshold", applied_config.get("conf", applied_config.get("confidence", conf_threshold))))
            if "iou" in applied_config or "iou_threshold" in applied_config:
                iou_threshold = float(applied_config.get("iou_threshold", applied_config.get("iou")))
            if "every_nth" in applied_config:
                every_nth = int(applied_config["every_nth"])
            if "max_frames" in applied_config:
                max_frames = int(applied_config["max_frames"])
            if "model_task" in applied_config or "task" in applied_config:
                model_task = str(applied_config.get("model_task", applied_config.get("task", model_task)))
            if "prompt" in applied_config:
                prompt = str(applied_config["prompt"])
            if "classes" in applied_config and isinstance(applied_config["classes"], list):
                filter_classes = [int(c) for c in applied_config["classes"]]
            if "boxes" in applied_config:
                plot_boxes = bool(applied_config["boxes"])
            if "masks" in applied_config:
                plot_masks = bool(applied_config["masks"])
            if "auto_resize" in applied_config:
                auto_resize = bool(applied_config["auto_resize"])
            if "resize_mode" in applied_config:
                resize_mode = str(applied_config["resize_mode"])
            if "imgsz" in applied_config:
                imgsz = applied_config["imgsz"]
                if isinstance(imgsz, int) and imgsz > 0:
                    input_width, input_height = imgsz, imgsz
                elif isinstance(imgsz, list) and len(imgsz) == 2:
                    input_width, input_height = int(imgsz[0]), int(imgsz[1])
            if "input_width" in applied_config:
                input_width = int(applied_config["input_width"])
            if "input_height" in applied_config:
                input_height = int(applied_config["input_height"])

    task = model_task if model_task in SUPPORTED_MODEL_TASKS else "custom"
    run_id = f"inf_{uuid.uuid4().hex[:8]}"
    effective_run_name = run_name.strip() or run_id
    run_dir = work_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Extract sampled frames cleanly via FFmpeg
    ext_res = extract_frames(
        source_path=video_path,
        source_relative_path=video_relative_path,
        output_dir=run_dir,
        config=ExtractionConfig(mode="every_nth", every_nth=max(1, every_nth), naming=NamingConfig(image_format="jpg")),
    )
    frame_files = sorted(run_dir.glob("*.jpg"))[:max_frames]

    native_w, native_h = 0, 0
    if frame_files:
        with Image.open(frame_files[0]) as first_im:
            native_w, native_h = first_im.size

    needs_resize = False
    target_w = input_width if (input_width and input_width > 0) else None
    target_h = input_height if (input_height and input_height > 0) else None
    if target_w and target_h and (native_w, native_h) != (0, 0) and (native_w != target_w or native_h != target_h):
        if not auto_resize:
            raise ValueError(
                f"Input size mismatch: video is {native_w}x{native_h}, but model requires {target_w}x{target_h}. "
                "Enable 'Auto-Resize to Model Input Size' or provide a matching video."
            )
        needs_resize = True

    effective_w = target_w if needs_resize and target_w else native_w
    effective_h = target_h if needs_resize and target_h else native_h

    # Attempt to load real Ultralytics YOLO or DepthPredictor when a local weight/model is selected
    yolo_model = None
    yolo_device = None
    depth_predictor = None
    runtime_backend = "builtin_telemetry_probe"
    runtime_note: str | None = None
    is_depth_run = task == "depth" or "depth" in model_name.lower()
    if is_depth_run:
        from visionops.core.depth.estimator import DepthPredictor, save_depth_visuals

        try:
            depth_predictor = DepthPredictor(model_name, models_dir or Path("./models"))
            runtime_backend = depth_predictor.backend_name
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"Depth model '{model_name}' failed to load: {exc}") from exc
    elif model_name != "builtin_telemetry_probe" and models_dir is not None:
        candidate = models_dir / model_name
        yolo_model, yolo_device, load_err = _try_load_ultralytics(candidate)
        if yolo_model is not None:
            runtime_backend = f"ultralytics_yolo ({yolo_device})"
        elif candidate.exists() and candidate.is_file():
            raise ValueError(
                load_err or f"Weight '{model_name}' exists in {models_dir} but could not be loaded by Ultralytics/PyTorch."
            )
        else:
            runtime_backend = "telemetry_probe_fallback"
            runtime_note = load_err or f"Weight '{model_name}' not found locally; running telemetry probe."

    annotated_dir = run_dir / "annotated"
    depth_16_dir = run_dir / "depth_16bit"
    if yolo_model is not None or depth_predictor is not None:
        annotated_dir.mkdir(parents=True, exist_ok=True)
    if depth_predictor is not None:
        depth_16_dir.mkdir(parents=True, exist_ok=True)

    series: list[dict[str, Any]] = []
    latencies: list[float] = []
    confs: list[float] = []
    class_counts: Counter[str] = Counter()
    total_detections = 0

    for idx, fpath in enumerate(frame_files):
        t0 = time.perf_counter()
        if yolo_model is not None:
            import cv2
            import numpy as np

            with Image.open(fpath) as im:
                proc_im = _resize_frame(im.convert("RGB"), target_w, target_h, resize_mode) if (needs_resize and target_w and target_h) else im.convert("RGB")
                frame_bgr = cv2.cvtColor(np.array(proc_im), cv2.COLOR_RGB2BGR)

            predict_kwargs: dict[str, Any] = {
                "source": frame_bgr,
                "conf": conf_threshold,
                "device": yolo_device,
                "verbose": False,
            }
            if filter_classes is not None:
                predict_kwargs["classes"] = filter_classes
            if iou_threshold is not None:
                predict_kwargs["iou"] = iou_threshold
            results = yolo_model.predict(**predict_kwargs)
            r0 = results[0]
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            boxes = r0.boxes
            dets = len(boxes) if boxes is not None else 0
            if boxes is not None and len(boxes) > 0:
                box_confs = boxes.conf.detach().cpu().tolist()
                box_cls = boxes.cls.detach().cpu().tolist()
                names = applied_config.get("names") if isinstance(applied_config.get("names"), dict) else (r0.names or {})
                for c_id in box_cls:
                    class_counts[str(names.get(int(c_id), names.get(str(int(c_id)), int(c_id))))] += 1
                est_conf = round(float(statistics.mean(box_confs)), 3)
            else:
                est_conf = 0.0

            # Render bounding boxes & segmentation masks according to config (default: both True)
            ann_bgr = r0.plot(boxes=plot_boxes, masks=plot_masks)
            cv2.imwrite(str(annotated_dir / f"ann_{idx:05d}.jpg"), ann_bgr)
        elif depth_predictor is not None:
            import shutil

            with Image.open(fpath) as im:
                proc_im = _resize_frame(im.convert("RGB"), target_w, target_h, resize_mode) if (needs_resize and target_w and target_h) else im.convert("RGB")
            depth_f32 = depth_predictor.predict(proc_im)
            raw_16_path, color_path, d_min, d_max = save_depth_visuals(
                depth_f32, depth_16_dir, f"depth_{idx:05d}", colormap_name="inferno"
            )
            shutil.copy2(color_path, annotated_dir / f"ann_{idx:05d}.jpg")
            color_path.unlink(missing_ok=True)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            est_conf = round(float(d_max - d_min), 3)
            dets = 1
            class_counts["depth_map"] += 1
        else:
            with Image.open(fpath) as im:
                proc_im = _resize_frame(im, target_w, target_h, resize_mode) if (needs_resize and target_w and target_h) else im
                gray = proc_im.convert("L")
                stat = ImageStat.Stat(gray)
                mean_val = float(stat.mean[0])
                std_val = float(stat.stddev[0])
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            est_conf = round(min(0.99, max(0.15, (std_val / 80.0))), 3)
            dets = 1 if est_conf >= conf_threshold else 0
            if mean_val > 140 and est_conf >= conf_threshold:
                dets += 1

        latencies.append(latency_ms)
        confs.append(est_conf)
        total_detections += dets
        series.append(
            {
                "frame_index": idx,
                "filename": fpath.name,
                "latency_ms": latency_ms,
                "fps": round(1000.0 / latency_ms, 1) if latency_ms > 0 else 0.0,
                "detections": dets,
                "avg_confidence": est_conf,
            }
        )

    annotated_video_rel: str | None = None
    if yolo_model is not None or depth_predictor is not None:
        out_mp4 = run_dir / "annotated_preview.mp4"
        if _stitch_annotated_video(annotated_dir, out_mp4, fps=8):
            if not Path(output_relative_dir).is_absolute():
                annotated_video_rel = f"{output_relative_dir.strip('/')}/{run_id}/annotated_preview.mp4"
            if not save_frames:
                import shutil

                shutil.rmtree(frames_dir, ignore_errors=True)
                shutil.rmtree(annotated_dir, ignore_errors=True)
                shutil.rmtree(depth_16_dir, ignore_errors=True)

    sorted_lat = sorted(latencies)
    p95_idx = min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95)) if sorted_lat else 0
    mean_lat = round(statistics.mean(latencies), 2) if latencies else 0.0
    p95_lat = round(sorted_lat[p95_idx], 2) if sorted_lat else 0.0
    non_zero_confs = [c for c in confs if c > 0]
    mean_conf = round(statistics.mean(non_zero_confs), 3) if non_zero_confs else 0.0

    run_payload = {
        "run_id": run_id,
        "run_name": effective_run_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "model_task": task,
        "runtime_backend": runtime_backend,
        "runtime_note": runtime_note,
        "video_relative_path": video_relative_path,
        "annotated_video_relative_path": annotated_video_rel,
        "class_counts": dict(class_counts.most_common(20)),
        "params": {
            "config_name": config_name or None,
            "every_nth": every_nth,
            "conf_threshold": conf_threshold,
            "max_frames": max_frames,
            "model_task": task,
            "prompt": prompt or None,
            "native_resolution": f"{native_w}x{native_h}" if native_w and native_h else None,
            "effective_resolution": f"{effective_w}x{effective_h}" if effective_w and effective_h else None,
            "auto_resized": needs_resize,
            "resize_mode": resize_mode if needs_resize else None,
        },
        "metrics": {
            "frames_evaluated": len(series),
            "extract_seconds": ext_res.elapsed_seconds,
            "mean_latency_ms": mean_lat,
            "p95_latency_ms": p95_lat,
            "mean_fps": round(1000.0 / mean_lat, 1) if mean_lat > 0 else 0.0,
            "mean_confidence": mean_conf,
            "total_detections": total_detections,
        },
        "series": series,
    }
    # Persist per-frame CSV & JSON directly inside the run output folder
    (run_dir / "per_frame_results.json").write_text(json.dumps(run_payload, indent=2), encoding="utf-8")
    (run_dir / "per_frame_results.csv").write_text(export_run_csv(run_payload), encoding="utf-8")
    return run_payload
