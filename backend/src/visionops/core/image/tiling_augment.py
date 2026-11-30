"""Image Tiling/Stitching & Seeded Deterministic Augmentation (VO-003 / VO-021)."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps


@dataclass(frozen=True)
class TileRecord:
    filename: str
    x: int
    y: int
    width: int
    height: int


def tile_image_to_dir(
    image_path: Path,
    output_dir: Path,
    *,
    tile_size: int = 256,
    overlap: int = 32,
    image_format: str = "jpg",
) -> dict:
    if tile_size <= 0 or overlap < 0 or overlap >= tile_size:
        raise ValueError("overlap must be >= 0 and < tile_size")

    output_dir.mkdir(parents=True, exist_ok=True)
    ext = image_format.lower().lstrip(".")
    if ext not in {"jpg", "jpeg", "png", "webp"}:
        ext = "jpg"
    pil_fmt = "JPEG" if ext in {"jpg", "jpeg"} else ext.upper()

    tiles: list[TileRecord] = []
    with Image.open(image_path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        orig_w, orig_h = im.size
        step = tile_size - overlap

        idx = 0
        for y in range(0, orig_h, step):
            for x in range(0, orig_w, step):
                x2 = min(orig_w, x + tile_size)
                y2 = min(orig_h, y + tile_size)
                crop = im.crop((x, y, x2, y2))
                fname = f"{image_path.stem}_tile_{idx:04d}_x{x}_y{y}.{ext}"
                crop.save(output_dir / fname, format=pil_fmt)
                tiles.append(TileRecord(filename=fname, x=x, y=y, width=x2 - x, height=y2 - y))
                idx += 1
                if x2 >= orig_w:
                    break
            if y + tile_size >= orig_h:
                break

    manifest = {
        "schema_version": 1,
        "source_name": image_path.name,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "tile_size": tile_size,
        "overlap": overlap,
        "tile_count": len(tiles),
        "tiles": [asdict(t) for t in tiles],
    }
    (output_dir / "tiles_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def stitch_tiles_from_dir(tiles_dir: Path, output_path: Path) -> tuple[int, int]:
    manifest = json.loads((tiles_dir / "tiles_manifest.json").read_text(encoding="utf-8"))
    orig_w, orig_h = int(manifest["orig_width"]), int(manifest["orig_height"])
    canvas = Image.new("RGB", (orig_w, orig_h))
    for t in manifest["tiles"]:
        with Image.open(tiles_dir / t["filename"]) as tile_im:
            canvas.paste(tile_im.convert("RGB"), (int(t["x"]), int(t["y"])))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path)
    return (orig_w, orig_h)


def augment_image_deterministic(
    image_path: Path,
    output_dir: Path,
    *,
    seed: int = 42,
    copies: int = 2,
    allow_flip_h: bool = True,
    brightness_range: tuple[float, float] = (0.85, 1.15),
    contrast_range: tuple[float, float] = (0.85, 1.15),
) -> dict:
    """Generate deterministic seeded augmented images with recorded transform parameters."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    records: list[dict] = []

    with Image.open(image_path) as base:
        base_rgb = ImageOps.exif_transpose(base).convert("RGB")
        for i in range(copies):
            work = base_rgb.copy()
            flipped_h = allow_flip_h and rng.choice([True, False])
            if flipped_h:
                work = ImageOps.mirror(work)
            b_factor = round(rng.uniform(*brightness_range), 3)
            c_factor = round(rng.uniform(*contrast_range), 3)
            work = ImageEnhance.Brightness(work).enhance(b_factor)
            work = ImageEnhance.Contrast(work).enhance(c_factor)

            fname = f"{image_path.stem}_aug{i:02d}_s{seed}.jpg"
            work.save(output_dir / fname, format="JPEG", quality=92)
            records.append(
                {
                    "filename": fname,
                    "seed": seed,
                    "copy_index": i,
                    "flip_horizontal": flipped_h,
                    "brightness": b_factor,
                    "contrast": c_factor,
                }
            )

    manifest = {
        "schema_version": 1,
        "source_name": image_path.name,
        "seed": seed,
        "count": len(records),
        "augmentations": records,
    }
    (output_dir / "augment_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
