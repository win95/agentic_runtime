"""Skill scoping: a mission loads only the skills it declares, and every
tool a declared skill's flow names resolves to a registered tool."""

from __future__ import annotations

import json
import pathlib


from runtime.skills import load_skills
from seeds import load_missions

BASE = pathlib.Path(load_missions.__file__).parent
ENV_EXAMPLE = BASE.parent / ".env.example"


def _lark_mission() -> dict:
    mission = load_missions.load_mission_file(
        BASE / "missions" / "agent_lark_me_mission.yaml"
    )
    return mission


def test_load_skills_only_returns_just_the_named_skills():
    assert [s.name for s in load_skills(only=["session-memory"])] == ["session-memory"]
    assert load_skills(only=["no-such-skill"]) == []


def _lark_mcp_tool_names() -> set[str]:
    """Registry names the live LARK_MCP_TOOL_CAPABILITIES map serves."""
    for line in ENV_EXAMPLE.read_text(encoding="utf-8").splitlines():
        if line.startswith("LARK_MCP_TOOL_CAPABILITIES="):
            mapping = json.loads(line.split("=", 1)[1])
            return {
                v.get("as", k) if isinstance(v, dict) else k
                for k, v in mapping.items()
            }
    return set()


