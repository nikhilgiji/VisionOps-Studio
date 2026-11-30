"""Deterministic Dataset Doctor (VO-034 / DOC-001) & Dataset Analytics (VO-019)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from visionops.core.datasets.builder import infer_source_group
from visionops.core.datasets.qc import run_dataset_qc


def run_dataset_doctor(
    sources: list[tuple[Path, str]],
    *,
    splits: dict[str, list[str]] | None = None,
    class_counts: dict[str, int] | None = None,
    blur_threshold: float = 15.0,
) -> dict:
    """Run deterministic diagnostics with evidence, severity, and non-destructive remediation."""
    qc = run_dataset_qc(sources, blur_threshold=blur_threshold)
    findings: list[dict] = []

    # 1. Corrupt files
    corrupt = [f["relative_path"] for f in qc["findings"] if f["status"] == "corrupt"]
    if corrupt:
        findings.append(
            {
                "code": "DOC_CORRUPT_IMAGES",
                "severity": "critical",
                "count": len(corrupt),
                "affected_samples": corrupt[:50],
                "remediation": "Quarantine unreadable files before training or inference.",
            }
        )

    # 2. Exact duplicates
    dupes = [f["relative_path"] for f in qc["findings"] if any(r.startswith("exact_duplicate_of:") for r in f["reasons"])]
    if dupes:
        findings.append(
            {
                "code": "DOC_EXACT_DUPLICATES",
                "severity": "warning",
                "count": len(dupes),
                "affected_samples": dupes[:50],
                "remediation": "Deduplicate exact SHA-256 matches to prevent split leakage and bias.",
            }
        )

    # 3. Blurry / low-sharpness frames
    blurry = [f["relative_path"] for f in qc["findings"] if any(r.startswith("low_sharpness:") for r in f["reasons"])]
    if blurry:
        findings.append(
            {
                "code": "DOC_LOW_SHARPNESS",
                "severity": "warning",
                "count": len(blurry),
                "affected_samples": blurry[:50],
                "remediation": f"Review frames below sharpness threshold ({blur_threshold}) and quarantine if unusable.",
            }
        )

    # 4. Source-group leakage across splits
    if splits:
        group_to_splits: dict[str, set[str]] = {}
        for split_name, paths in splits.items():
            for p in paths:
                g = infer_source_group(p)
                group_to_splits.setdefault(g, set()).add(split_name)
        leaked = [g for g, s_set in group_to_splits.items() if len(s_set) > 1]
        if leaked:
            findings.append(
                {
                    "code": "DOC_SOURCE_GROUP_LEAKAGE",
                    "severity": "critical",
                    "count": len(leaked),
                    "affected_samples": leaked[:50],
                    "remediation": "Re-run Dataset Builder with group_by_source=True to eliminate train/val/test leakage.",
                }
            )

    # 5. Class imbalance
    if class_counts and len(class_counts) >= 2:
        max_c = max(class_counts.values())
        min_c = max(1, min(class_counts.values()))
        ratio = round(max_c / min_c, 2)
        if ratio >= 5.0:
            findings.append(
                {
                    "code": "DOC_CLASS_IMBALANCE",
                    "severity": "warning",
                    "count": len(class_counts),
                    "affected_samples": [f"{k}:{v}" for k, v in sorted(class_counts.items())],
                    "remediation": f"Max/min class ratio is {ratio}x; consider targeted sampling or augmentation.",
                }
            )

    # Analytics summary (VO-019)
    resolutions = Counter(
        f"{f['width']}x{f['height']}" for f in qc["findings"] if f["width"] and f["height"]
    )
    return {
        "schema_version": 1,
        "qc_summary": qc["summary"],
        "diagnostics_count": len(findings),
        "diagnostics": findings,
        "analytics": {
            "total_images": len(sources),
            "resolution_distribution": dict(resolutions),
        },
    }
