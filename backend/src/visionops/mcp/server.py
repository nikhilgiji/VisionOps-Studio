"""MCP-Native Tool Discovery & Dispatch Bridge (VO-033 / MCP-001–MCP-004)."""

from __future__ import annotations

from typing import Any

from visionops.core.agent.copilot import list_registered_tools


def get_mcp_server_manifest() -> dict[str, Any]:
    """Return MCP-compatible tool, resource, and prompt discovery metadata."""
    return {
        "protocol": "mcp",
        "server_name": "visionops-studio",
        "transport": "streamable-http",
        "tools": list_registered_tools(),
        "resources": [
            {"uri": "visionops://roots", "description": "Approved storage root aliases"},
            {"uri": "visionops://models", "description": "Segmentation, depth, and detection model capabilities"},
        ],
        "prompts": [
            {
                "name": "prepare_industrial_dataset",
                "description": "Extract frames, run Dataset QC, and create a source-grouped train/val/test split.",
            }
        ],
    }
