"""Bootstrap CLI to download VisionOps Studio's default open-source foundation models into ./models/.

Weights are NEVER packaged into the repository or release binaries; users run:
    visionops-download-models
or:
    python -m visionops.download_models --only all
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request
from pathlib import Path

DEFAULT_MODELS = {
    "sam2": {
        "filename": "model.safetensors",
        "url": "https://huggingface.co/facebook/sam2-hiera-large/resolve/main/model.safetensors",
        "description": "SAM 2 Hiera Large (.safetensors · Auto Segment · Default)",
    },
    "sam3": {
        "hf_repo": "facebook/sam3",
        "local_dir": "sam3",
        "gated": True,
        "description": "SAM 3 (Auto Segment · Text/Exemplar · requires HF_TOKEN)",
    },
    "dinov3": {
        "hf_repo": "facebook/dinov3-vitl16-pretrain-lvd1689m",
        "local_dir": "dinov3",
        "gated": True,
        "description": "DINOv3 ViT-L/16 (Auto Segment · DINOv3 + SAM 2 · requires HF_TOKEN)",
    },
    "depth": {
        "hf_repo": "depth-anything/Depth-Anything-V2-Small-hf",
        "local_dir": "depth-anything-v2-small-hf",
        "required_files": ["config.json", "preprocessor_config.json"],
        "description": "Depth Anything V2 Small HF (Auto Depth & Live Depth · Relative)",
    },
    "depth-metric": {
        "hf_repo": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
        "local_dir": "depth-anything-v2-metric-large-hf",
        "required_files": ["config.json", "preprocessor_config.json"],
        "description": "Depth Anything V2 Metric Outdoor Large HF (Auto Depth · Metric)",
    },
    "grounding-dino": {
        "hf_repo": "IDEA-Research/grounding-dino-tiny",
        "local_dir": "grounding-dino-tiny",
        "required_files": ["config.json", "preprocessor_config.json"],
        "description": "Grounding DINO Tiny (Auto Detect · Zero-Shot)",
    },
    "rtdetr": {
        "filename": "rtdetr-l.pt",
        "url": "https://github.com/ultralytics/assets/releases/download/v8.3.0/rtdetr-l.pt",
        "description": "RT-DETR-Large (Auto Detect · Fast Transformer)",
    },
}


def _download_file(url: str, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"[skip] {dest.name} already exists ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
        return "ready"
    print(f"[download] {url} -> {dest}")
    tmp = dest.with_name(f".{dest.name}.downloading")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)
        print(f"[done] {dest.name} ({dest.stat().st_size / (1024 * 1024):.1f} MB)")
        return "ready"
    except Exception as exc:  # noqa: BLE001
        print(f"[error] Failed to download {dest.name}: {exc}")
        return "failed"
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def is_snapshot_complete(dest_dir: Path, required_files: list[str] | None = None) -> bool:
    """Validate that a Hugging Face snapshot contains weights, required config files, and completion metadata (WIN-011)."""
    if not dest_dir.exists() or not dest_dir.is_dir():
        return False
    has_weights = any(
        p.is_file() and p.stat().st_size > 0
        for pattern in ("*.safetensors", "*.bin", "*.pt")
        for p in dest_dir.glob(pattern)
    )
    if not has_weights:
        return False
    for req in (required_files or ["config.json"]):
        req_path = dest_dir / req
        if not req_path.is_file() or req_path.stat().st_size == 0:
            return False
    marker = dest_dir / ".snapshot_complete.json"
    return marker.is_file() and marker.stat().st_size > 0


def _download_hf_snapshot(
    repo_id: str,
    dest_dir: Path,
    *,
    gated: bool = False,
    required_files: list[str] | None = None,
) -> str:
    if is_snapshot_complete(dest_dir, required_files=required_files):
        print(f"[skip] {dest_dir.name}/ verified complete")
        return "ready"
    if dest_dir.exists():
        print(f"[repair] {dest_dir.name}/ is incomplete (missing required config/marker); resuming download...")
    token = os.environ.get("HF_TOKEN") or None
    if gated and not token:
        print(f"[skip] {repo_id} is gated on Hugging Face. Set HF_TOKEN (after accepting license) or upload weights via UI.")
        return "skipped_gated"
    print(f"[download] Hugging Face snapshot {repo_id} -> {dest_dir}")
    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError as exc:
        print(f"[error] huggingface-hub is not installed: {exc}")
        return "failed"

    dest_dir.mkdir(parents=True, exist_ok=True)
    marker = dest_dir / ".snapshot_complete.json"
    marker.unlink(missing_ok=True)
    try:
        snapshot_download(repo_id=repo_id, local_dir=str(dest_dir), token=token)
        # Validate required files before writing completion marker
        import json as _json
        from datetime import datetime, timezone

        missing = [r for r in (required_files or ["config.json"]) if not (dest_dir / r).is_file()]
        has_weights = any(
            p.is_file() and p.stat().st_size > 0
            for pattern in ("*.safetensors", "*.bin", "*.pt")
            for p in dest_dir.glob(pattern)
        )
        if not has_weights or missing:
            print(f"[error] Snapshot {repo_id} incomplete after download (has_weights={has_weights}, missing={missing})")
            return "failed"
        marker.write_text(
            _json.dumps({"repo_id": repo_id, "verified_utc": datetime.now(timezone.utc).isoformat()}, indent=2),
            encoding="utf-8",
        )
        print(f"[done] {dest_dir.name}/ verified ready")
        return "ready"
    except Exception as exc:  # noqa: BLE001
        print(f"[error] Could not download {repo_id}: {exc}")
        return "failed"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="visionops-download-models",
        description="Download default open-source VisionOps Studio models into ./models/ (never packaged in git/binaries).",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("./models"),
        help="Target directory for downloaded models (default: ./models)",
    )
    parser.add_argument(
        "--only",
        choices=["all", "sam2", "sam3", "dinov3", "depth", "depth-metric", "grounding-dino", "rtdetr"],
        default="all",
        help="Download all default models or a single model family (default: all)",
    )
    args = parser.parse_args(argv)
    models_dir = args.models_dir.resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    targets = ["sam2", "sam3", "dinov3", "depth", "depth-metric", "grounding-dino", "rtdetr"] if args.only == "all" else [args.only]
    ready: list[str] = []
    skipped_gated: list[str] = []
    failed: list[str] = []

    for key in targets:
        spec = DEFAULT_MODELS[key]
        print(f"\n==> {spec['description']}")
        if "url" in spec:
            status = _download_file(spec["url"], models_dir / spec["filename"])
        else:
            status = _download_hf_snapshot(
                spec["hf_repo"],
                models_dir / spec["local_dir"],
                gated=bool(spec.get("gated", False)),
                required_files=spec.get("required_files"),
            )
        if status == "ready":
            ready.append(key)
        elif status == "skipped_gated":
            skipped_gated.append(key)
        else:
            failed.append(key)

    print(
        f"\nModel download summary ({models_dir}): "
        f"{len(ready)} ready ({', '.join(ready) or 'none'}), "
        f"{len(skipped_gated)} gated/skipped ({', '.join(skipped_gated) or 'none'}), "
        f"{len(failed)} failed ({', '.join(failed) or 'none'})."
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
