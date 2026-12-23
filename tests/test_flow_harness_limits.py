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

import pytest
from langchain_core.messages import AIMessage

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
from runtime.subgraph.flow import ROUTE_TOOL_NAME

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


# --- max_route_attempts ------------------------------------------------


# --- max_tool_calls_per_flow -------------------------------------------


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
