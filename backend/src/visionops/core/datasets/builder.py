"""Deterministic source-grouped Dataset Builder (VO-005 / DS-008 / AT-07)."""

from __future__ import annotations

import csv
import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

from visionops import __version__

_TRAILING_INDEX_RE = re.compile(r"[_-]\d+$")


def infer_source_group(relative_path: str) -> str:
    """Group frames by parent folder + stem without trailing frame index to prevent leakage."""
    p = Path(relative_path)
    stem_group = _TRAILING_INDEX_RE.sub("", p.stem)
    parent = p.parent.as_posix()
    return f"{parent}/{stem_group}" if parent and parent != "." else stem_group


def build_dataset_split(
    relative_paths: list[str],
    output_dir: Path,
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.2,
    test_ratio: float = 0.1,
    seed: int = 42,
    group_by_source: bool = True,
) -> dict:
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")
    if not relative_paths:
        raise ValueError("At least one image is required to build a split")

    rng = random.Random(seed)
    items = sorted(set(relative_paths))

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    group_assignments: dict[str, str] = {}

    if group_by_source:
        groups: dict[str, list[str]] = {}
        for item in items:
            g = infer_source_group(item)
            groups.setdefault(g, []).append(item)

        group_keys = sorted(groups.keys())
        rng.shuffle(group_keys)

        n_groups = len(group_keys)
        if n_groups == 1:
            # Single source group: keep together in train to preserve strict non-leakage
            g = group_keys[0]
            splits["train"].extend(groups[g])
            group_assignments[g] = "train"
        else:
            n_train = max(1, round(n_groups * train_ratio))
            n_val = round(n_groups * val_ratio)
            for idx, g in enumerate(group_keys):
                if idx < n_train:
                    bucket = "train"
                elif idx < n_train + n_val:
                    bucket = "val"
                else:
                    bucket = "test"
                splits[bucket].extend(groups[g])
                group_assignments[g] = bucket
    else:
        shuffled = list(items)
        rng.shuffle(shuffled)
        n = len(shuffled)
        n_train = round(n * train_ratio)
        n_val = round(n * val_ratio)
        splits["train"] = shuffled[:n_train]
        splits["val"] = shuffled[n_train : n_train + n_val]
        splits["test"] = shuffled[n_train + n_val :]

    output_dir.mkdir(parents=True, exist_ok=True)
    now_utc = datetime.now(timezone.utc).isoformat()

    manifest = {
        "schema_version": 1,
        "app_version": __version__,
        "operation": "dataset.split",
        "created_at_utc": now_utc,
        "seed": seed,
        "group_by_source": group_by_source,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "counts": {k: len(v) for k, v in splits.items()},
        "group_count": len(group_assignments) if group_by_source else None,
        "splits": splits,
    }
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    with (output_dir / "split_manifest.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["split", "relative_path", "source_group"])
        writer.writeheader()
        for split_name, paths in splits.items():
            for rel in paths:
                writer.writerow(
                    {
                        "split": split_name,
                        "relative_path": rel,
                        "source_group": infer_source_group(rel) if group_by_source else "",
                    }
                )

    (output_dir / "COMPLETE.json").write_text(
        json.dumps({"completed_at_utc": now_utc, "counts": manifest["counts"]}, indent=2),
        encoding="utf-8",
    )
    return manifest
