"""Structured flow router — selection, budget, reprompt, error surfacing.

No live LLM: exercises ``runtime/subgraph/flow.py`` helpers and the
compiled graph through the ``route_invoker`` seam.
"""

from __future__ import annotations
import asyncio

import json

from langchain_core.messages import AIMessage

from runtime.mission_graph import _errors_explain_empty_evidence, validate_results
from runtime.skills.map_plan import MapBranch, MapNode, SkillMap
from runtime.subgraph.flow import ROUTE_TOOL_NAME, append_unique_errors, build_route_instruction, derive_flows, eligible_flow_ids, parse_route_declaration, route_tool_spec


def _map(nodes, start="route"):
    return SkillMap(
        skill_name="test-flow",
        start=start,
        nodes=[
            MapNode(
                id=n["id"],
                goal=n.get("goal", n["id"]),
                tools=n.get("tools", []),
                branches=[
                    MapBranch(when=b["when"], goto=b["goto"]) for b in n.get("branches", [])
                ],
                terminal=bool(n.get("terminal", False)),
                resume=bool(n.get("resume", False)),
            )
            for n in nodes
        ],
    )


FLOW_MAP = _map(
    [
        {
            "id": "route",
            "branches": [
                {"when": "guest wants to book", "goto": "check"},
                {"when": "guest wants a task", "goto": "find"},
            ],
        },
        {"id": "check", "goal": "Collect stay dates", "tools": ["t_check"], "terminal": True},
        {"id": "find", "goal": "Collect task details", "tools": ["t_find"], "terminal": True},
        {
            "id": "create",
            "goal": "Create after confirm",
            "tools": ["t_create"],
            "terminal": True,
            "resume": True,
        },
    ]
)


def _tool_call(flow_id: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": "call-1",
                "name": ROUTE_TOOL_NAME,
                "args": {"flow_id": flow_id},
                "type": "tool_call",
            }
        ],
    )


def test_eligible_flow_ids_excludes_visited():
    flows = derive_flows(FLOW_MAP)
    state = {"visited": ["check"]}
    assert eligible_flow_ids(flows, state) == ["find", "create"]


def test_append_unique_errors_dedupes():
    errors = ["Router declared flow 'x' already visited this turn; ending turn"]
    append_unique_errors(errors, [errors[0]])
    assert len(errors) == 1


def test_route_tool_spec_enum_from_map():
    spec = route_tool_spec(["check", "find"])
    enum = spec["function"]["parameters"]["properties"]["flow_id"]["enum"]
    assert set(enum) == {"check", "find", "END", "WAIT"}


def test_parse_route_declaration_prefers_tool_over_text():
    msg = _tool_call("check")
    assert parse_route_declaration(msg, frozenset({"check", "END", "WAIT"})) == "check"
    text_msg = AIMessage(content="prose\nFLOW: find")
    assert parse_route_declaration(
        text_msg, frozenset({"check", "find", "END", "WAIT"})
    ) == "find"


def test_parse_route_declaration_rejects_unknown_tool_enum():
    msg = _tool_call("not-a-flow")
    assert parse_route_declaration(msg, frozenset({"check", "END", "WAIT"})) is None


def test_validate_results_skips_no_evidence_when_router_failed():
    state = {
        "errors": ["Router declared no flow (no FLOW: line); ending turn"],
        "evidence": [],
        "result": {},
        "mission": {"output_schema": {"properties": {"answer": {}}}},
    }
    assert _errors_explain_empty_evidence(state["errors"])
    out = asyncio.run(validate_results(state))
    assert "No evidence collected" not in out["errors"]
    assert "Router declared no flow" in out["errors"][0]


def test_validate_results_still_flags_no_evidence_without_router_errors():
    out = asyncio.run(validate_results(
        {
            "errors": [],
            "evidence": [],
            "result": {},
            "mission": {"output_schema": {"properties": {"answer": {}}}},
        }
    ))
    assert "No evidence collected" in out["errors"]


def test_build_route_instruction_compact_lines():
    from runtime.subgraph.flow import derive_flows

    flows = derive_flows(FLOW_MAP)
    when = {b.goto: b.when for b in FLOW_MAP.node_by_id("route").branches}
    text = build_route_instruction(
        {"input_data": {}, "visited": []},
        flows,
        when,
    )
    assert "select_flow" in text
    assert "- check:" in text or "- check\n" in text or "- check:" in text
    assert json.dumps(when)[:20] not in text  # not dumping raw map JSON


