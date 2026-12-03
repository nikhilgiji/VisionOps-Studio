"""Safe File/Folder Manager with immutable dry-run rename plans (VO-004 / AT-03 / WIN-001)."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path

from visionops.core.video.naming import sanitize_filename_component


@dataclass(frozen=True)
class RenameOperation:
    source_relative: str
    target_relative: str
    collision: bool
    reason: str | None = None


@dataclass(frozen=True)
class RenamePlan:
    plan_id: str
    root_alias: str
    operations: list[RenameOperation]
    has_collisions: bool


def is_case_insensitive_fs(directory: Path) -> bool:
    """Detect whether *directory* resides on a case-insensitive filesystem."""
    if os.name == "nt":
        return True
    try:
        probe_dir = directory.resolve()
        if probe_dir.exists() and probe_dir.is_dir():
            token = uuid.uuid4().hex[:10]
            lower_p = probe_dir / f".vo_case_probe_{token}_a"
            upper_p = probe_dir / f".vo_case_probe_{token}_A"
            try:
                lower_p.write_text("", encoding="utf-8")
                return upper_p.exists() and os.path.samefile(lower_p, upper_p)
            finally:
                lower_p.unlink(missing_ok=True)
    except OSError:
        pass
    return sys.platform == "darwin"


def _identity_key(rel_path: str, case_insensitive: bool) -> str:
    norm = Path(rel_path).as_posix().lstrip("./")
    return norm.casefold() if case_insensitive else norm


def _existing_dir_identities(directory: Path, case_insensitive: bool) -> set[str]:
    if not directory.exists() or not directory.is_dir():
        return set()
    try:
        return {entry.name.casefold() if case_insensitive else entry.name for entry in directory.iterdir()}
    except OSError:
        return set()


def build_rename_plan(
    root_alias: str,
    root_dir: Path,
    relative_paths: list[str],
    *,
    prefix: str = "",
    suffix: str = "",
    remove_text: str = "",
    replace_with: str = "",
    sequential: bool = False,
    zero_pad: int = 5,
    start_index: int = 0,
    case_insensitive: bool | None = None,
) -> RenamePlan:
    ci = is_case_insensitive_fs(root_dir) if case_insensitive is None else bool(case_insensitive)
    ops: list[RenameOperation] = []
    seen_targets: set[str] = set()
    seen_sources: set[str] = set()
    source_identities = {_identity_key(r, ci) for r in relative_paths}
    dir_cache: dict[Path, set[str]] = {}

    for idx, rel in enumerate(relative_paths):
        p = Path(rel)
        stem = p.stem
        ext = p.suffix

        if remove_text:
            stem = stem.replace(remove_text, replace_with)
        if sequential:
            new_stem = f"{prefix}{str(start_index + idx).zfill(max(1, min(zero_pad, 10)))}{suffix}"
        else:
            new_stem = f"{prefix}{stem}{suffix}"

        safe_stem = sanitize_filename_component(new_stem, fallback=f"file_{idx:05d}")
        target_name = f"{safe_stem}{ext}"
        target_rel = (p.parent / target_name).as_posix()

        src_key = _identity_key(rel, ci)
        dst_key = _identity_key(target_rel, ci)
        parent_dir = (root_dir / p.parent).resolve()
        if parent_dir not in dir_cache:
            dir_cache[parent_dir] = _existing_dir_identities(parent_dir, ci)
        target_name_key = target_name.casefold() if ci else target_name

        collision = False
        reason: str | None = None
        if src_key in seen_sources:
            collision = True
            reason = "Duplicate source path in rename plan"
        elif dst_key in seen_targets:
            collision = True
            reason = "Duplicate target filename in plan (case-insensitive collision)" if ci else "Duplicate target filename in plan"
        elif dst_key != src_key and dst_key not in source_identities:
            if target_name_key in dir_cache[parent_dir] or (root_dir / target_rel).exists():
                collision = True
                reason = "Target file already exists on disk"

        seen_sources.add(src_key)
        seen_targets.add(dst_key)
        ops.append(RenameOperation(source_relative=rel, target_relative=target_rel, collision=collision, reason=reason))

    payload = json.dumps([asdict(o) for o in ops], sort_keys=True).encode("utf-8")
    plan_id = hashlib.sha256(payload).hexdigest()[:16]
    return RenamePlan(
        plan_id=plan_id,
        root_alias=root_alias,
        operations=ops,
        has_collisions=any(o.collision for o in ops),
    )


def execute_rename_plan(
    root_dir: Path,
    plan: RenamePlan,
    *,
    case_insensitive: bool | None = None,
) -> dict:
    if plan.has_collisions:
        raise ValueError("Cannot execute rename plan with unresolved collisions")

    root_real = root_dir.resolve()
    ci = is_case_insensitive_fs(root_real) if case_insensitive is None else bool(case_insensitive)

    # Re-validate target identity collisions and filesystem state before modifying anything
    source_keys: set[str] = set()
    target_keys: set[str] = set()
    dir_cache: dict[Path, set[str]] = {}
    validated_ops: list[tuple[Path, Path, str, str]] = []

    for op in plan.operations:
        src_key = _identity_key(op.source_relative, ci)
        dst_key = _identity_key(op.target_relative, ci)
        if dst_key in target_keys:
            raise ValueError(f"Collision detected before execution for target: {op.target_relative}")
        target_keys.add(dst_key)
        source_keys.add(src_key)

    skipped = 0
    for op in plan.operations:
        if op.source_relative == op.target_relative:
            skipped += 1
            continue
        src = (root_real / op.source_relative).resolve()
        dst = (root_real / op.target_relative).resolve()
        src.relative_to(root_real)
        dst.relative_to(root_real)
        if not src.exists():
            raise FileNotFoundError(f"Plan drift: source missing ({op.source_relative})")

        src_key = _identity_key(op.source_relative, ci)
        dst_key = _identity_key(op.target_relative, ci)
        if dst_key != src_key and dst_key not in source_keys:
            if dst.parent not in dir_cache:
                dir_cache[dst.parent] = _existing_dir_identities(dst.parent, ci)
            dst_name_key = dst.name.casefold() if ci else dst.name
            if dst_name_key in dir_cache[dst.parent] or dst.exists():
                raise FileExistsError(f"Plan drift: target already exists ({op.target_relative})")

        validated_ops.append((src, dst, op.source_relative, op.target_relative))

    # Two-phase rename via unique temporary staging names with rollback on any error
    staged: list[tuple[Path, Path, Path]] = []  # (orig_src, tmp, final_dst)
    placed: list[tuple[Path, Path, Path]] = []  # (orig_src, tmp, final_dst)
    token = uuid.uuid4().hex[:8]

    try:
        for idx, (src, dst, _srel, _drel) in enumerate(validated_ops):
            tmp = src.with_name(f".vo_rename_{plan.plan_id}_{token}_{idx:05d}{src.suffix}")
            src.replace(tmp)
            staged.append((src, tmp, dst))

        for orig_src, tmp, dst in staged:
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp.replace(dst)
            placed.append((orig_src, tmp, dst))
    except Exception:
        # Roll back already-placed files to tmp, then restore all staged files to original paths
        for _orig_src, tmp, dst in reversed(placed):
            try:
                if dst.exists():
                    dst.replace(tmp)
            except OSError:
                pass
        for orig_src, tmp, _dst in reversed(staged):
            try:
                if tmp.exists():
                    tmp.replace(orig_src)
            except OSError:
                pass
        raise

    return {"plan_id": plan.plan_id, "renamed": len(placed), "skipped": skipped}
