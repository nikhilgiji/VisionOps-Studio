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
        "description": "Depth Anything V2 Small HF (Auto Depth & Live Depth · Relative)",
    },
    "depth-metric": {
        "hf_repo": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf",
        "local_dir": "depth-anything-v2-metric-large-hf",
        "description": "Depth Anything V2 Metric Outdoor Large HF (Auto Depth · Metric)",
    },
    "grounding-dino": {
        "hf_repo": "IDEA-Research/grounding-dino-tiny",
        "local_dir": "grounding-dino-tiny",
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


def _download_hf_snapshot(repo_id: str, dest_dir: Path, *, gated: bool = False) -> str:
    if dest_dir.exists() and (any(dest_dir.glob("*.safetensors")) or any(dest_dir.glob("*.bin")) or any(dest_dir.glob("*.pt"))):
        print(f"[skip] {dest_dir.name}/ already exists")
        return "ready"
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
    try:
        snapshot_download(repo_id=repo_id, local_dir=str(dest_dir), token=token)
        print(f"[done] {dest_dir.name}/ ready")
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
            status = _download_hf_snapshot(spec["hf_repo"], models_dir / spec["local_dir"], gated=bool(spec.get("gated", False)))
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
