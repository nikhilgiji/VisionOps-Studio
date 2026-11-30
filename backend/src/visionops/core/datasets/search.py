"""Incremental Visual Embedding Index & Similarity Search (VO-034 / SEARCH-001–002).

Uses a lightweight deterministic RGB histogram descriptor by default (zero heavy
ML deps) and persists embeddings to a local JSON index with mtime/size fingerprinting
so unchanged files are never recomputed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from PIL import Image


def compute_visual_embedding(image_path: Path, bins_per_channel: int = 16) -> list[float]:
    """Compute an L2-normalized 48-dim RGB histogram embedding."""
    with Image.open(image_path) as im:
        rgb = im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR)
        hist = rgb.histogram()  # 768 values (256 * 3)
    step = 256 // bins_per_channel
    vec: list[float] = []
    for ch in range(3):
        offset = ch * 256
        for b in range(bins_per_channel):
            vec.append(float(sum(hist[offset + b * step : offset + (b + 1) * step])))
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [round(v / norm, 6) for v in vec]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class IncrementalVisualIndex:
    def __init__(self, index_path: Path) -> None:
        self.index_path = index_path
        self.entries: dict[str, dict] = {}
        if index_path.exists():
            try:
                self.entries = json.loads(index_path.read_text(encoding="utf-8")).get("entries", {})
            except Exception:  # noqa: BLE001
                self.entries = {}

    def sync_images(self, sources: list[tuple[Path, str]]) -> dict:
        """Incrementally index new/changed files and prune deleted entries."""
        current_keys = {rel for _, rel in sources}
        removed = [k for k in list(self.entries.keys()) if k not in current_keys]
        for k in removed:
            del self.entries[k]

        computed = 0
        reused = 0
        for path, rel in sources:
            st = path.stat()
            fp = f"{st.st_size}:{int(st.st_mtime)}"
            existing = self.entries.get(rel)
            if existing and existing.get("fingerprint") == fp:
                reused += 1
                continue
            vec = compute_visual_embedding(path)
            self.entries[rel] = {"fingerprint": fp, "embedding": vec}
            computed += 1

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps({"schema_version": 1, "model": "rgb_hist_48d", "entries": self.entries}),
            encoding="utf-8",
        )
        return {"total_indexed": len(self.entries), "computed": computed, "reused": reused, "removed": len(removed)}

    def search_similar(self, query_image_path: Path, *, top_k: int = 5) -> list[dict]:
        q_vec = compute_visual_embedding(query_image_path)
        scored = [
            {"relative_path": rel, "score": round(_cosine_sim(q_vec, data["embedding"]), 5)}
            for rel, data in self.entries.items()
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]
