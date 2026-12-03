"""Safe filename sanitization and shared preview/execution naming (WIN-008)."""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path

_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}
_UNSAFE_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
DEFAULT_MAX_FILENAME_LEN = 180
WINDOWS_SAFE_PATH_BUDGET = 240


def sanitize_filename_component(value: str, fallback: str = "item", *, max_length: int = 120) -> str:
    cleaned = _UNSAFE_CHARS_RE.sub("_", value).strip(" .")
    if not cleaned:
        return fallback
    if cleaned.upper() in _WINDOWS_RESERVED:
        cleaned = f"_{cleaned}"
    return cleaned[:max(1, max_length)]


@dataclass(frozen=True)
class NamingConfig:
    prefix: str = ""
    suffix: str = ""
    zero_pad: int = 5
    start_index: int = 0
    include_source_stem: bool = True
    image_format: str = "jpg"


def bound_assembled_filename(
    variable_parts: list[str],
    fixed_tail: str,
    ext: str,
    *,
    max_filename_len: int = DEFAULT_MAX_FILENAME_LEN,
    output_dir: Path | None = None,
) -> str:
    """Assemble a filename guaranteed to stay within safe Windows/POSIX component and path limits.

    Always preserves *fixed_tail* (e.g. sequence index or timestamp) and *ext*.
    When truncation is required, appends an 8-char SHA-256 digest of the full untruncated name
    so distinct long inputs never collide.
    """
    clean_ext = ext.lower().lstrip(".") or "jpg"
    budget = max(24, min(int(max_filename_len), 240))

    if output_dir is not None:
        dir_len = len(str(output_dir.resolve())) + 1  # +1 for path separator
        # On Windows (or whenever a deep path approaches MAX_PATH=260), keep full path <= 240 chars
        path_cap = WINDOWS_SAFE_PATH_BUDGET if os.name == "nt" else 4000
        remaining = path_cap - dir_len
        if remaining < len(fixed_tail) + len(clean_ext) + 12:
            raise ValueError(
                f"Output directory path is too long ({dir_len} chars) to write safe filenames: {output_dir}. "
                "Choose a shorter output folder path."
            )
        budget = min(budget, remaining)

    non_empty = [p for p in variable_parts if p]
    full_parts = [*non_empty, fixed_tail] if fixed_tail else non_empty
    candidate = f"{'_'.join(full_parts)}.{clean_ext}"
    if len(candidate) <= budget:
        return candidate

    digest = hashlib.sha256(candidate.encode("utf-8")).hexdigest()[:8]
    # Reserve space for: _<digest>_<fixed_tail>.<ext>
    tail_block = f"_{digest}_{fixed_tail}.{clean_ext}" if fixed_tail else f"_{digest}.{clean_ext}"
    avail_for_vars = budget - len(tail_block)
    if avail_for_vars <= 4 or not non_empty:
        # Only digest + fixed_tail + ext fit
        short = f"f_{digest}_{fixed_tail}.{clean_ext}" if fixed_tail else f"f_{digest}.{clean_ext}"
        if len(short) > budget:
            raise ValueError(f"Filename cannot fit within {budget}-character budget")
        return short

    # Distribute available characters proportionally across variable parts
    sep_overhead = max(0, len(non_empty) - 1)
    char_pool = max(1, avail_for_vars - sep_overhead)
    total_len = sum(len(p) for p in non_empty)
    trimmed: list[str] = []
    used = 0
    for idx, part in enumerate(non_empty):
        remaining_slots = len(non_empty) - idx - 1
        share = max(1, int((len(part) / total_len) * char_pool))
        share = min(share, char_pool - used - remaining_slots)
        seg = part[: max(1, share)].rstrip(" ._") or part[:1]
        trimmed.append(seg)
        used += len(seg)

    assembled = f"{'_'.join(trimmed)}{tail_block}"
    if len(assembled) > budget:
        # Final defensive clamp on the variable prefix only
        excess = len(assembled) - budget
        prefix_str = "_".join(trimmed)
        prefix_str = prefix_str[: max(1, len(prefix_str) - excess)].rstrip(" ._") or "f"
        assembled = f"{prefix_str}{tail_block}"
    return assembled


def format_frame_filename(
    source_stem: str,
    sequence_index: int,
    config: NamingConfig,
    *,
    output_dir: Path | None = None,
    max_filename_len: int = DEFAULT_MAX_FILENAME_LEN,
) -> str:
    stem = sanitize_filename_component(source_stem, fallback="video")
    prefix = sanitize_filename_component(config.prefix, fallback="") if config.prefix else ""
    suffix = sanitize_filename_component(config.suffix, fallback="") if config.suffix else ""
    idx_str = str(config.start_index + sequence_index).zfill(max(1, min(config.zero_pad, 10)))

    ext = config.image_format.lower().lstrip(".")
    if ext not in {"jpg", "jpeg", "png", "webp"}:
        ext = "jpg"

    parts: list[str] = []
    if prefix:
        parts.append(prefix)
    if config.include_source_stem:
        parts.append(stem)
    parts.append(idx_str)
    if suffix:
        parts.append(suffix)

    direct = f"{'_'.join(parts)}.{ext}"
    if output_dir is None and len(direct) <= max_filename_len:
        return direct

    # Keep index + suffix order intact when short, or preserve index_str + hash when bounding long names
    var_parts = [p for p in (prefix, stem if config.include_source_stem else "", suffix) if p]
    return bound_assembled_filename(
        var_parts,
        idx_str,
        ext,
        max_filename_len=max_filename_len,
        output_dir=output_dir,
    )
