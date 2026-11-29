"""Safe filename sanitization and shared preview/execution naming."""

from __future__ import annotations

import re
from dataclasses import dataclass

_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_UNSAFE_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def sanitize_filename_component(value: str, fallback: str = "item") -> str:
    cleaned = _UNSAFE_CHARS_RE.sub("_", value).strip(" .")
    if not cleaned:
        return fallback
    if cleaned.upper() in _WINDOWS_RESERVED:
        cleaned = f"_{cleaned}"
    return cleaned[:120]


@dataclass(frozen=True)
class NamingConfig:
    prefix: str = ""
    suffix: str = ""
    zero_pad: int = 5
    start_index: int = 0
    include_source_stem: bool = True
    image_format: str = "jpg"


def format_frame_filename(
    source_stem: str,
    sequence_index: int,
    config: NamingConfig,
) -> str:
    stem = sanitize_filename_component(source_stem, fallback="video")
    prefix = sanitize_filename_component(config.prefix, fallback="") if config.prefix else ""
    suffix = sanitize_filename_component(config.suffix, fallback="") if config.suffix else ""
    idx_str = str(config.start_index + sequence_index).zfill(max(1, min(config.zero_pad, 10)))

    parts: list[str] = []
    if prefix:
        parts.append(prefix)
    if config.include_source_stem:
        parts.append(stem)
    parts.append(idx_str)
    if suffix:
        parts.append(suffix)

    ext = config.image_format.lower().lstrip(".")
    if ext not in {"jpg", "jpeg", "png", "webp"}:
        ext = "jpg"
    return f"{'_'.join(parts)}.{ext}"
