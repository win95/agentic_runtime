"""Skill scoping: a mission loads only the skills it declares, and every
tool a declared skill's flow names resolves to a registered tool."""

from __future__ import annotations

import json
import logging
import pathlib

import pytest

from runtime.skills import load_skills, select_skills
from seeds import load_missions

BASE = pathlib.Path(load_missions.__file__).parent
ENV_EXAMPLE = BASE.parent / ".env.example"


def _lark_mission() -> dict:
    mission = load_missions.load_mission_file(
        BASE / "missions" / "agent_lark_me_mission.yaml"
    )
    return mission


def test_declared_skills_are_explicit_in_the_mission_seed():
    mission = _lark_mission()
    assert mission["execution_config"]["skills"] == ["agent-lark", "session-memory"]


def test_declared_skills_do_not_parse_or_warn_about_others(caplog):
    mission = {"mission_id": "m", "skills": ["agent-lark"]}
    with caplog.at_level(logging.WARNING):
        selected = select_skills(mission, {})
    assert [s.name for s in selected] == ["agent-lark"]
    noisy = [r.getMessage() for r in caplog.records if "data-access" in r.getMessage()]
    assert noisy == []


def test_load_skills_only_returns_just_the_named_skills():
    assert [s.name for s in load_skills(only=["session-memory"])] == ["session-memory"]
    assert load_skills(only=["no-such-skill"]) == []


def test_load_skills_without_filter_still_loads_all():
    names = {s.name for s in load_skills()}
    # data-access left skills/ with the fault tools (PR #20).
    assert {
        "admin-operations", "agent-lark", "agent-lark-worker",
        "report-writing", "session-memory",
    } <= names


def test_precondition_catalog_does_not_validate_other_skills(caplog):
    from runtime import tool_preconditions

    tool_preconditions.reset_precondition_catalog_for_tests()
    try:
        with caplog.at_level(logging.WARNING):
            tool_preconditions.precondition_catalog()
    finally:
        tool_preconditions.reset_precondition_catalog_for_tests()
    assert not [r for r in caplog.records if "names unknown tool" in r.getMessage()]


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


def test_every_declared_skill_node_tool_resolves_to_a_registered_tool(
    lark_mcp_read_tools,
):
    """Each tool a node of a declared skill names exists in the registry
    (in-process tools, or MCP-served ones from the configured map) AND is
    allowed for the agent — a node can never name a tool it cannot call."""
    import runtime.tools  # noqa: F401 — registers the in-process tools
    from runtime.tools.registry import registry

    mission = _lark_mission()
    agent = load_missions.load_agent_file(BASE / "agents" / "agent_lark_me.yaml")
    allowed = set(agent["allowed_tools"])
    registered = {e.name for e in registry.list()}
    # The MCP-served reads must be exactly what the env map declares.
    assert _lark_mcp_tool_names() <= registered
    assert _lark_mcp_tool_names() <= allowed

    skills = select_skills(
        {"mission_id": mission["id"], "skills": mission["execution_config"]["skills"]}
    )
    problems = []
    for skill in skills:
        if skill.map is None:
            continue
        for node in skill.map.nodes:
            for tool in node.tools:
                if tool not in registered:
                    problems.append(f"{skill.name}.{node.id}: {tool} not registered")
                elif tool not in allowed:
                    problems.append(f"{skill.name}.{node.id}: {tool} not in allowed_tools")
    assert problems == []


@pytest.mark.parametrize("name", ["agent-lark"])
def test_declared_skill_maps_keep_all_their_tools(name, lark_mcp_read_tools):
    """With the tools registered, map parsing drops none of a node's tools."""
    import yaml

    raw = (BASE.parent / "skills" / name / "SKILL.md").read_text(encoding="utf-8")
    front = yaml.safe_load(raw.split("---", 2)[1])
    declared = {t for n in front["map"]["nodes"] for t in n.get("tools", [])}
    parsed = {s.name: s for s in load_skills(only=[name])}[name]
    kept = {t for n in parsed.map.nodes for t in n.tools}
    assert kept == declared
