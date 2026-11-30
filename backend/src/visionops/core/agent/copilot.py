"""VisionOps Copilot: BYOM Planner, Structured Tool Registry & Approval Gate (VO-032 / AG-001–AG-005)."""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from visionops.core.video.naming import sanitize_filename_component


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    requires_approval: bool
    parameters_schema: dict[str, Any]


SHARED_TOOL_REGISTRY: list[ToolDefinition] = [
    ToolDefinition(
        name="list_sources",
        description="List available videos inside the approved input root.",
        requires_approval=False,
        parameters_schema={"type": "object", "properties": {"relative_dir": {"type": "string"}}},
    ),
    ToolDefinition(
        name="extract_frames",
        description="Extract frames from one or more videos into output root.",
        requires_approval=True,
        parameters_schema={
            "type": "object",
            "required": ["source_paths", "output_relative_dir"],
            "properties": {
                "source_paths": {"type": "array", "items": {"type": "string"}},
                "output_relative_dir": {"type": "string"},
                "mode": {"type": "string", "enum": ["every_nth", "fps"]},
                "every_nth": {"type": "integer", "minimum": 1},
                "target_fps": {"type": "number", "minimum": 0.1},
            },
        },
    ),
    ToolDefinition(
        name="dataset_qc",
        description="Run corruption, SHA-256 duplicate, and blur/sharpness QC on images.",
        requires_approval=False,
        parameters_schema={
            "type": "object",
            "required": ["relative_paths"],
            "properties": {
                "relative_paths": {"type": "array", "items": {"type": "string"}},
                "blur_threshold": {"type": "number", "minimum": 0},
            },
        },
    ),
    ToolDefinition(
        name="dataset_split",
        description="Create deterministic source-grouped train/val/test manifest splits.",
        requires_approval=True,
        parameters_schema={
            "type": "object",
            "required": ["relative_paths", "output_relative_dir"],
            "properties": {
                "relative_paths": {"type": "array", "items": {"type": "string"}},
                "output_relative_dir": {"type": "string"},
                "train_ratio": {"type": "number"},
                "val_ratio": {"type": "number"},
                "test_ratio": {"type": "number"},
            },
        },
    ),
]


def list_registered_tools() -> list[dict[str, Any]]:
    return [asdict(t) for t in SHARED_TOOL_REGISTRY]


class CopilotPlanner:
    """Deterministic + BYOM-ready planner enforcing explicit approval before execution."""

    def __init__(self) -> None:
        self._plans: dict[str, dict[str, Any]] = {}

    def create_plan(
        self,
        prompt: str,
        *,
        provider: str = "deterministic_local",
        model: str = "rule-planner-v1",
        available_sources: list[str] | None = None,
    ) -> dict[str, Any]:
        text = prompt.lower()
        steps: list[dict[str, Any]] = []
        src_list = available_sources or ["sample_10s_30fps.mp4"]

        # Optional "from folder <name>" source folder extraction
        src_folder_match = re.search(r"from\s+(?:the\s+)?folder\s+([a-zA-Z0-9_\-/]+)", prompt, flags=re.IGNORECASE)
        src_folder = src_folder_match.group(1).strip() if src_folder_match else None

        # Extract custom output folder name or absolute path if mentioned
        folder_match = re.search(
            r"(?:folder\s+called|folder\s+named|save\s+(?:it\s+)?to(?:\s+a\s+new\s+folder\s+called|\s+folder)?)\s+([/a-zA-Z0-9_.\-\\: ]+?)(?:\s+with|\s+and|\s+at|$)",
            prompt,
            flags=re.IGNORECASE,
        )
        raw_target = folder_match.group(1).strip() if folder_match else ""
        is_abs = raw_target.startswith("/") or (len(raw_target) >= 3 and raw_target[1] == ":")
        out_abs = raw_target if is_abs else None
        out_folder = (
            sanitize_filename_component(raw_target.replace(" ", "_"), fallback="agent_run_01")
            if raw_target and not is_abs
            else "agent_run_01"
        )
        fps_match = re.search(r"(\d+(?:\.\d+)?)\s*fps", text)
        nth_match = re.search(r"every\s+(\d+)", text)
        split_match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
        train_r, val_r, test_r = 0.7, 0.2, 0.1
        if split_match:
            a, b, c = float(split_match.group(1)), float(split_match.group(2)), float(split_match.group(3))
            if a + b + c > 1.5:
                a, b, c = a / 100.0, b / 100.0, c / 100.0
            train_r, val_r, test_r = round(a, 4), round(b, 4), round(c, 4)

        if any(k in text for k in ("extract", "frame", "video", "fps")):
            steps.append(
                {
                    "tool": "extract_frames",
                    "requires_approval": True,
                    "arguments": {
                        "source_paths": src_list,
                        "source_folder": src_folder,
                        "output_relative_dir": out_folder,
                        "output_absolute_dir": out_abs,
                        "mode": "fps" if fps_match or "fps" in text else "every_nth",
                        "every_nth": int(nth_match.group(1)) if nth_match else 10,
                        "target_fps": float(fps_match.group(1)) if fps_match else 2.0,
                    },
                }
            )
        if any(k in text for k in ("qc", "blur", "duplicate", "quality", "doctor")):
            steps.append(
                {
                    "tool": "dataset_qc",
                    "requires_approval": False,
                    "arguments": {"relative_paths": [], "blur_threshold": 15.0},
                }
            )
        if any(k in text for k in ("split", "train/val", "train val")) or split_match:
            steps.append(
                {
                    "tool": "dataset_split",
                    "requires_approval": True,
                    "arguments": {
                        "relative_paths": [],
                        "output_relative_dir": f"{out_folder}_split",
                        "train_ratio": train_r,
                        "val_ratio": val_r,
                        "test_ratio": test_r,
                    },
                }
            )
        if not steps:
            steps.append({"tool": "list_sources", "requires_approval": False, "arguments": {"relative_dir": ""}})

        plan_id = f"plan_{uuid.uuid4().hex[:10]}"
        normalized = json.dumps(steps, sort_keys=True)
        plan_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
        requires_approval = any(s["requires_approval"] for s in steps)

        plan = {
            "id": plan_id,
            "plan_hash": plan_hash,
            "prompt": prompt,
            "provider": provider,
            "model": model,
            "status": "pending_approval" if requires_approval else "ready",
            "requires_approval": requires_approval,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "steps": steps,
        }
        self._plans[plan_id] = plan
        return plan

    def approve_and_get(self, plan_id: str, *, approve: bool) -> dict[str, Any]:
        plan = self._plans.get(plan_id)
        if not plan:
            raise KeyError(f"Unknown plan_id: {plan_id!r}")
        if plan["requires_approval"] and not approve:
            raise PermissionError("Explicit approval (approve=True) is required before executing this plan")
        plan["status"] = "approved"
        return plan
