"""Declarative session-history budgets in a skill map (context reduction).

``route_history_tokens`` (map) caps the history the ROUTER sees next to
the flow catalog; ``history_tokens`` (entry node) caps what a flow's
agent sees. Both are map data — no flow or keyword is special-cased in
the compiler.
"""

from __future__ import annotations

import json

from langchain_core.messages import AIMessage

from runtime.skills.map_plan import MapBranch, MapNode, SkillMap, parse_skill_map
from runtime.subgraph.flow import (
    ROUTE_TOOL_NAME,
    build_flow_subgraph,
    build_route_instruction,
    derive_flows,
    run_flow_subgraph,
)

HISTORY = "\n".join(f"Turn {i}: " + "word " * 40 for i in range(60))


def _map(route_tokens=None, task_tokens=None, answer_tokens=None) -> SkillMap:
    return SkillMap(
        skill_name="budget-skill",
        start="route",
        route_history_tokens=route_tokens,
        nodes=[
            MapNode(
                id="route",
                branches=[
                    MapBranch(when="task question", goto="task-query"),
                    MapBranch(when="general chat", goto="answer"),
                ],
            ),
            MapNode(id="task-query", goal="Query", tools=[], terminal=True,
                    history_tokens=task_tokens),
            MapNode(id="answer", goal="Answer", tools=[], terminal=True,
                    history_tokens=answer_tokens),
        ],
    )


def _route_text(map_: SkillMap) -> str:
    flows = derive_flows(map_)
    when = {b.goto: b.when for b in map_.nodes[0].branches}
    return build_route_instruction(
        {"input_data": {"message": "hi"}, "history_block": HISTORY},
        flows,
        when,
        history_tokens=map_.route_history_tokens,
    )


def test_route_sees_history_by_default():
    assert "Session history (prior turns)" in _route_text(_map())


def test_route_history_zero_leaves_only_catalog_and_input():
    text = _route_text(_map(route_tokens=0))
    assert "Session history" not in text and "Turn 59" not in text
    assert "- task-query:" in text and "- answer:" in text
    assert '"message": "hi"' in text


def test_route_history_budget_keeps_most_recent_lines():
    text = _route_text(_map(route_tokens=200))
    assert "Turn 59" in text and "Turn 0:" not in text
    assert len(text) < len(_route_text(_map()))


def _run(map_: SkillMap, flow_id: str) -> dict:
    seen: dict = {}

    def route_invoker(messages, tool_spec, config):  # noqa: ARG001
        seen["route_text"] = messages[-1].content
        return AIMessage(
            content="",
            tool_calls=[{"id": "r", "name": ROUTE_TOOL_NAME,
                         "args": {"flow_id": flow_id}, "type": "tool_call"}],
        )

    def flow_executor(flow, state, messages):  # noqa: ARG001
        seen["flow_text"] = messages[-1].content
        return messages + [AIMessage(content="done")]

    compiled = build_flow_subgraph(
        map_, tools=[], system_prompt="sys",
        flow_executor=flow_executor, route_invoker=route_invoker,
    )
    run_flow_subgraph(
        compiled, {"mission_id": "m", "objective": "o"}, {"message": "hi"},
        history_block=HISTORY, skill_maps=[map_],
    )
    return seen


def test_flow_history_budget_per_entry_node():
    m = _map(task_tokens=0, answer_tokens=300)
    task = _run(m, "task-query")["flow_text"]
    assert "Session history" not in task and "Turn 59" not in task
    answer = _run(m, "answer")["flow_text"]
    assert "Turn 59" in answer and "Turn 0:" not in answer


def test_flow_history_unset_keeps_whole_block():
    text = _run(_map(), "answer")["flow_text"]
    assert "Turn 0:" in text and "Turn 59" in text


def test_route_budget_applies_in_a_real_run():
    seen = _run(_map(route_tokens=0), "answer")
    assert "Session history" not in seen["route_text"]


def test_parse_budget_keys():
    fm = {
        "map": {
            "start": "route",
            "route_history_tokens": 0,
            "nodes": [
                {"id": "route", "branches": [{"when": "x", "goto": "a"}]},
                {"id": "a", "goal": "g", "history_tokens": 1500, "terminal": True},
            ],
        }
    }
    parsed = parse_skill_map(fm, "s")
    assert parsed.route_history_tokens == 0
    assert parsed.node_by_id("a").history_tokens == 1500
    assert parsed.node_by_id("route").history_tokens is None


def test_parse_budget_rejects_bad_values():
    fm = {
        "map": {
            "start": "route",
            "route_history_tokens": -5,
            "nodes": [
                {"id": "route", "branches": [{"when": "x", "goto": "a"}]},
                {"id": "a", "goal": "g", "history_tokens": "lots", "terminal": True},
            ],
        }
    }
    parsed = parse_skill_map(fm, "s")
    assert parsed.route_history_tokens is None
    assert parsed.node_by_id("a").history_tokens is None


def test_agent_lark_skill_declares_budgets():
    from runtime.skills import load_skills

    skill_map = {s.name: s for s in load_skills()}["agent-lark"].map
    assert skill_map.route_history_tokens == 0
    for flow in derive_flows(skill_map):
        assert flow.history_tokens is not None, flow.id
    assert json.dumps(skill_map.route_history_tokens) == "0"
