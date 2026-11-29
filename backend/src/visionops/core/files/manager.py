"""Safe File/Folder Manager with immutable dry-run rename plans (VO-004 / AT-03)."""

from __future__ import annotations

import hashlib
import json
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
) -> RenamePlan:
    ops: list[RenameOperation] = []
    seen_targets: set[str] = set()
    existing_sources = set(relative_paths)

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
        target_rel = (p.parent / f"{safe_stem}{ext}").as_posix()

        collision = False
        reason: str | None = None
        if target_rel in seen_targets:
            collision = True
            reason = "Duplicate target filename in plan"
        elif target_rel != rel and (root_dir / target_rel).exists() and target_rel not in existing_sources:
            collision = True
            reason = "Target file already exists on disk"

        seen_targets.add(target_rel)
        ops.append(RenameOperation(source_relative=rel, target_relative=target_rel, collision=collision, reason=reason))

    payload = json.dumps([asdict(o) for o in ops], sort_keys=True).encode("utf-8")
    plan_id = hashlib.sha256(payload).hexdigest()[:16]
    return RenamePlan(
        plan_id=plan_id,
        root_alias=root_alias,
        operations=ops,
        has_collisions=any(o.collision for o in ops),
    )


def execute_rename_plan(root_dir: Path, plan: RenamePlan) -> dict:
    if plan.has_collisions:
        raise ValueError("Cannot execute rename plan with unresolved collisions")

    root_real = root_dir.resolve()
    renamed = 0
    skipped = 0

    # Two-phase rename via temporary names to safely handle cycles/swaps
    staged: list[tuple[Path, Path]] = []
    for idx, op in enumerate(plan.operations):
        if op.source_relative == op.target_relative:
            skipped += 1
            continue
        src = (root_real / op.source_relative).resolve()
        dst = (root_real / op.target_relative).resolve()
        src.relative_to(root_real)
        dst.relative_to(root_real)
        if not src.exists():
            raise FileNotFoundError(f"Plan drift: source missing ({op.source_relative})")
        tmp = src.with_name(f".vo_rename_{plan.plan_id}_{idx}_{src.name}")
        src.replace(tmp)
        staged.append((tmp, dst))

    for tmp, dst in staged:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp.replace(dst)
        renamed += 1

    return {"plan_id": plan.plan_id, "renamed": renamed, "skipped": skipped}
