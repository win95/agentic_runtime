"""Flow limits in harness config (``harness.flow_subgraph.*``).

The four absolute flow caps used to be hard-coded constants
(``MAX_FLOW_STEPS`` / ``MAX_TOOL_CALLS_PER_FLOW`` /
``MAX_INTERRUPTS_PER_RUN`` / one route reprompt). They now live in
the mission harness with the old values as defaults, so a mission
can tighten them without a code change. No live LLM: the flow graph
runs through the ``route_invoker`` / ``build_deep_agent`` seams and
the interrupt loop through a stubbed agent runner.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from runtime import deep_agent as deep_agent_module
from runtime.harness.loader import (
    load_mission_harness_from_file,
    parse_mission_harness,
)
from runtime.harness.registry import (
    effective_harness,
    reset_harness_cache_for_tests,
)
from runtime.harness.schema import MissionHarness
from runtime.mission_graph import run_mission
from runtime.skills.map_plan import MapBranch, MapNode, SkillMap
from runtime.subgraph.common import (
    ToolCallBudgetExceededError,
    ToolCallCap,
)
from runtime.subgraph.flow import (
    ROUTE_TOOL_NAME,
    ROUTER_CLARIFICATION_REPLY,
    build_flow_subgraph,
    run_flow_subgraph,
)

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _fresh_harness_cache():
    reset_harness_cache_for_tests()
    yield
    reset_harness_cache_for_tests()


def _map(nodes, start="route"):
    return SkillMap(
        skill_name="test-flow",
        start=start,
        nodes=[
            MapNode(
                id=n["id"],
                goal=n.get("goal", n["id"]),
                tools=n.get("tools", []),
                branches=[MapBranch(when=b["when"], goto=b["goto"]) for b in n.get("branches", [])],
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


def _run_with_route_replies(replies, **build_kwargs):
    """Run FLOW_MAP with a scripted route invoker; return (outcome, calls)."""
    calls = {"n": 0}
    script = iter(replies)

    def route_invoker(messages, tool_spec, config):  # noqa: ARG001
        calls["n"] += 1
        return next(script)

    def flow_executor(flow, state, messages):  # noqa: ARG001
        return messages + [AIMessage(content=f"ran {flow.id}")]

    compiled = build_flow_subgraph(
        FLOW_MAP,
        tools=[],
        system_prompt="base",
        flow_executor=flow_executor,
        route_invoker=route_invoker,
        **build_kwargs,
    )
    out = run_flow_subgraph(
        compiled,
        {"mission_id": "test", "objective": "test"},
        {"message": "book"},
        skill_maps=[FLOW_MAP],
    )
    return out, calls["n"]


# --- Schema + defaults ------------------------------------------------


def test_flow_subgraph_defaults_match_old_constants():
    flow = MissionHarness().flow_subgraph
    assert flow.enabled is False
    assert flow.max_steps == 12
    assert flow.max_tool_calls_per_flow == 10
    assert flow.max_interrupts_per_run == 10
    assert flow.max_route_attempts == 2


def test_flow_subgraph_defaults_match_defaults_yaml():
    # parse_mission_harness(None) merges defaults.yaml over the schema:
    # the shared file must pin the same four values.
    flow = parse_mission_harness(None).flow_subgraph
    assert flow.max_steps == 12
    assert flow.max_tool_calls_per_flow == 10
    assert flow.max_interrupts_per_run == 10
    assert flow.max_route_attempts == 2


@pytest.mark.parametrize(
    "override",
    [
        {"max_steps": 0},
        {"max_tool_calls_per_flow": -1},
        {"max_interrupts_per_run": -1},
        {"max_route_attempts": 0},
    ],
)
def test_flow_subgraph_rejects_out_of_range(override):
    with pytest.raises(ValueError):
        parse_mission_harness({"flow_subgraph": override})


def test_lark_me_mission_yaml_pins_flow_limits():
    harness = load_mission_harness_from_file(
        BASE / "seeds" / "missions" / "agent_lark_me_mission.yaml"
    )
    flow = harness.flow_subgraph
    assert flow.enabled is True
    assert flow.max_steps == 12
    assert flow.max_tool_calls_per_flow == 10
    assert flow.max_interrupts_per_run == 10
    assert flow.max_route_attempts == 2


def test_execution_snapshot_override_reaches_runtime():
    # A value set in a mission YAML / execution snapshot is what the
    # Mission Graph reads via effective_harness — not the default.
    harness = effective_harness(
        "test_mission",
        {"harness": {"flow_subgraph": {"max_steps": 3, "max_route_attempts": 1}}},
    )
    assert harness.flow_subgraph.max_steps == 3
    assert harness.flow_subgraph.max_route_attempts == 1
    # Unset keys keep the default, they do not fall to zero.
    assert harness.flow_subgraph.max_tool_calls_per_flow == 10
    assert harness.flow_subgraph.max_interrupts_per_run == 10


# --- max_steps --------------------------------------------------------


def test_max_steps_one_stops_at_first_route():
    out, _ = _run_with_route_replies([_tool_call("check")], max_steps=1)
    assert out.get("visited_nodes") == []
    assert any("Plan step cap (1 nodes)" in e for e in out.get("errors") or [])


# --- max_route_attempts ------------------------------------------------


def test_max_route_attempts_one_never_reprompts():
    bad = AIMessage(content="no route here")
    out, calls = _run_with_route_replies([bad, bad], max_route_attempts=1)
    assert calls == 1
    assert out.get("summary") == ROUTER_CLARIFICATION_REPLY
    assert any("Router declared no flow" in e for e in out.get("errors") or [])


def test_max_route_attempts_two_reprompts_once_by_default():
    bad = AIMessage(content="no route here")
    out, calls = _run_with_route_replies([bad, bad])
    assert calls == 2
    assert out.get("summary") == ROUTER_CLARIFICATION_REPLY


def test_max_route_attempts_three_reprompts_twice():
    bad = AIMessage(content="no route here")
    out, calls = _run_with_route_replies([bad, bad, bad], max_route_attempts=3)
    assert calls == 3
    assert out.get("summary") == ROUTER_CLARIFICATION_REPLY


# --- max_tool_calls_per_flow -------------------------------------------


def test_tool_call_cap_blocks_second_call_at_one():
    cap = ToolCallCap(max_calls=1)

    def handler(_request):
        return ToolMessage(content="ok", tool_call_id="c1")

    first = cap.wrap_tool_call(
        SimpleNamespace(tool_call={"name": "t", "args": {}, "id": "c1"}),
        handler,
    )
    assert isinstance(first, ToolMessage)
    with pytest.raises(ToolCallBudgetExceededError):
        cap.wrap_tool_call(
            SimpleNamespace(tool_call={"name": "t", "args": {}, "id": "c2"}),
            handler,
        )


def test_build_flow_subgraph_threads_tool_call_cap(monkeypatch):
    """The configured cap — not the module default — reaches ToolCallCap."""
    seen: list = []

    class RecordingCap(ToolCallCap):
        def __init__(self, *args, **kwargs):
            seen.append(kwargs.get("max_calls"))
            super().__init__(*args, **kwargs)

    class FakeAgent:
        async def ainvoke(self, payload, config=None):  # noqa: ARG002
            return {"messages": list(payload["messages"]) + [AIMessage(content="done")]}

    monkeypatch.setattr("runtime.subgraph.flow.ToolCallCap", RecordingCap)
    monkeypatch.setattr(
        "runtime.subgraph.flow.build_deep_agent",
        lambda *args, **kwargs: FakeAgent(),
    )

    def route_invoker(messages, tool_spec, config):  # noqa: ARG001
        return next(script)

    script = iter([_tool_call("check"), _tool_call("END")])
    compiled = build_flow_subgraph(
        FLOW_MAP,
        tools=[],
        system_prompt="base",
        route_invoker=route_invoker,
        max_tool_calls_per_flow=1,
    )
    out = run_flow_subgraph(
        compiled,
        {"mission_id": "test", "objective": "test"},
        {"message": "book"},
        skill_maps=[FLOW_MAP],
    )
    assert "check" in (out.get("visited_nodes") or [])
    assert seen == [1]


# --- max_interrupts_per_run ---------------------------------------------


def test_max_interrupts_zero_fails_on_first_pause(monkeypatch):
    """A mission with max_interrupts_per_run=0 refuses the first pause."""
    mission = {
        "mission_id": "fault_analysis",
        "agent_id": "fault_investigator",
        "objective": "Test interrupt cap",
        "capabilities": ["fault_analysis"],
        "execution": {
            "mode": "autonomous",
            "interrupt_on": {"wipe_cache": True},
            "harness": {"flow_subgraph": {"max_interrupts_per_run": 0}},
        },
        "output_schema": {"properties": {"summary": {}, "answer": {}}},
    }

    def fake_build(*args, **kwargs):
        return object()

    def fake_run(agent, mission_arg, input_data, callbacks=None, files=None, **kwargs):
        return {
            "summary": "",
            "evidence": [],
            "actions_taken": [],
            "errors": [],
            "interrupted": True,
            "interrupt_requests": [{"tool": "wipe_cache", "args": {"path": "/tmp/x"}}],
        }

    monkeypatch.setattr(deep_agent_module, "build_deep_agent", fake_build)
    monkeypatch.setattr(deep_agent_module, "run_deep_agent", fake_run)
    final = run_mission(mission, {"asset_id": "O21"}, "exec_interrupt_cap_zero")
    assert final["status"] == "FAILED"
    assert any("Too many human-in-the-loop pauses (0)" in e for e in final.get("errors") or [])
