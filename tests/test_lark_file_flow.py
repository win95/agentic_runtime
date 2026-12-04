"""AR-25: the `file` flow of agent-lark may call `task` (lark-worker)
while every other flow keeps `task` hidden. No live calls."""

from __future__ import annotations

import pathlib

import yaml

import runtime.deep_agent as deep_agent_module
from runtime.agents import resolve_agent
from runtime.builtin_tools import BUILTIN_TOOL_NAMES
from runtime.harness.schema import MissionHarness
from runtime.skills.map_plan import parse_skill_map
from runtime.subgraph.flow import derive_flows, flow_builtin_exclusion

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _lark_map(known_tools=None):
    text = (ROOT / "skills/agent-lark/SKILL.md").read_text(encoding="utf-8")
    front = yaml.safe_load(text.split("---")[1])
    return parse_skill_map(front, "agent-lark", known_tools=known_tools)


def test_parser_keeps_builtin_tools_but_drops_unknown_ones():
    front = {"map": {"start": "a", "nodes": [
        {"id": "a", "goal": "g", "tools": ["task", "lark_reply_message", "no_such_tool"]},
    ]}}
    parsed = parse_skill_map(front, "s", known_tools={"lark_reply_message"})
    assert parsed.nodes[0].tools == ["task", "lark_reply_message"]


def test_only_the_file_flow_lists_task():
    skill_map = _lark_map(known_tools={"lark_reply_message"})
    flows = {f.id: f for f in derive_flows(skill_map)}
    assert "file" in flows
    assert set(flows["file"].tools) == {"task", "lark_reply_message"}
    for fid, flow in flows.items():
        if fid != "file":
            assert "task" not in flow.tools, fid
    route = skill_map.node_by_id("route")
    assert "file" in [b.goto for b in route.branches]
    # The file branch comes before the generic answer catch-all.
    gotos = [b.goto for b in route.branches]
    assert gotos.index("file") < gotos.index("answer")


def _lark_exclusion():
    lark = resolve_agent("agent_lark_me", {}, None)
    return deep_agent_module.builtin_tools_exclusion(
        "agent_lark_me_mission", harness=MissionHarness(), agent=lark
    )


def test_flow_unhides_listed_builtin_only_for_that_flow():
    exclusion = _lark_exclusion()
    assert exclusion.agent_class_default is True
    assert "task" in exclusion._excluded
    hook = object()
    middleware = [hook, exclusion]
    narrowed = flow_builtin_exclusion(middleware, frozenset({"task"}))
    assert narrowed[0] is hook
    assert "task" not in narrowed[1]._excluded
    assert narrowed[1]._excluded == exclusion._excluded - {"task"}
    # The run's middleware itself is untouched — other flows keep task hidden.
    assert "task" in exclusion._excluded
    assert flow_builtin_exclusion(middleware, frozenset()) == middleware


def test_harness_deny_is_never_narrowed():
    other = resolve_agent("some_other_agent", {}, None)
    denying = MissionHarness(
        builtin_tools={"deny": True, "deny_message_template": "{tool_name} is not available"}
    )
    deny_all = deep_agent_module.builtin_tools_exclusion("m", harness=denying, agent=other)
    assert deny_all.agent_class_default is False
    out = flow_builtin_exclusion([deny_all], frozenset({"task"}))
    assert out == [deny_all]
    assert set(out[0]._excluded) == BUILTIN_TOOL_NAMES


def test_exclusion_dropped_when_everything_is_unhidden():
    exclusion = _lark_exclusion()
    out = flow_builtin_exclusion([exclusion], frozenset(exclusion._excluded))
    assert out == []


def test_router_catalog_keeps_file_flow_under_allowed_tools_gate():
    from runtime.router.catalog import build_router_catalog

    from tests.test_router_prompt import _mission_dict

    mission = _mission_dict()
    catalog = build_router_catalog(mission, {}, ["lark_reply_message"])
    ids = [f["id"] for f in catalog["flows"]]
    assert "file" in ids
    # A non-builtin tool outside allowed_tools still drops its flow.
    assert "card" not in ids
