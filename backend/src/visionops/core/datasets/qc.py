"""Deterministic Dataset QC: corruption, exact SHA-256 duplicates, blur/sharpness (VO-006 / AT-07)."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageFilter, ImageStat

from visionops import __version__


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sharpness_score(img: Image.Image) -> float:
    """Fast edge-energy sharpness proxy using Pillow FIND_EDGES variance (higher = sharper)."""
    gray = img.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    w, h = edges.size
    if w > 2 and h > 2:
        edges = edges.crop((1, 1, w - 1, h - 1))
    stat = ImageStat.Stat(edges)
    return round(float(stat.var[0]), 2)


def run_dataset_qc(
    sources: list[tuple[Path, str]],
    output_dir: Path | None = None,
    *,
    blur_threshold: float = 15.0,
) -> dict:
    findings: list[dict] = []
    seen_hashes: dict[str, str] = {}
    corrupt_count = 0
    duplicate_count = 0
    blurry_count = 0

    for path, rel in sources:
        entry: dict = {
            "relative_path": rel,
            "status": "ok",
            "reasons": [],
            "width": None,
            "height": None,
            "sharpness": None,
            "sha256": None,
        }
        try:
            file_hash = _sha256_file(path)
            entry["sha256"] = file_hash
            if file_hash in seen_hashes:
                duplicate_count += 1
                entry["status"] = "flagged"
                entry["reasons"].append(f"exact_duplicate_of:{seen_hashes[file_hash]}")
            else:
                seen_hashes[file_hash] = rel

            with Image.open(path) as im:
                im.load()
                entry["width"], entry["height"] = im.size
                sharpness = _sharpness_score(im)
                entry["sharpness"] = sharpness
                if sharpness < blur_threshold:
                    blurry_count += 1
                    entry["status"] = "flagged"
                    entry["reasons"].append(f"low_sharpness:{sharpness}<{blur_threshold}")
        except Exception as exc:  # noqa: BLE001
            corrupt_count += 1
            entry["status"] = "corrupt"
            entry["reasons"].append(f"unreadable_image:{exc.__class__.__name__}")

        findings.append(entry)

    report = {
        "schema_version": 1,
        "app_version": __version__,
        "operation": "dataset.qc",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "blur_threshold": blur_threshold,
        "summary": {
            "total_images": len(sources),
            "ok_count": sum(1 for f in findings if f["status"] == "ok"),
            "flagged_count": sum(1 for f in findings if f["status"] == "flagged"),
            "corrupt_count": corrupt_count,
            "duplicate_count": duplicate_count,
            "blurry_count": blurry_count,
        },
        "findings": findings,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "qc_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report
