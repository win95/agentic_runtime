"""Skill-map tests — map parsing, plan rendering, deterministic tracing.

No LLM, no live services: the plan trace is computed from recorded
tool calls, and the Mission Graph runs are driven with mocked agent
factories like the other graph tests.
"""

from types import SimpleNamespace

from langchain_core.messages import ToolMessage

import runtime.deep_agent as deep_agent_module
import seeds.load_missions as load_missions
from app.services import mission_service
from runtime.deep_agent import run_deep_agent
from runtime.mission_graph import run_mission

KNOWN = {"search_fault_history", "get_sensor_data", "query_asset_relationships"}

BASE_MAP = {
    "start": "identify",
    "nodes": [
        {"id": "identify", "goal": "Parse the input.", "tools": []},
        {
            "id": "postgres-faults",
            "goal": "Search fault history.",
            "tools": ["search_fault_history"],
            "branches": [{"when": "no faults found", "goto": "postgres-maintenance"}],
        },
        {"id": "postgres-maintenance", "goal": "Get maintenance records.", "tools": []},
        {
            "id": "postgres-sensors",
            "goal": "Get sensor readings.",
            "tools": ["get_sensor_data", "no-such-tool"],
            "branches": [{"when": "nothing to correlate", "goto": "graph-relations"}],
        },
        {
            "id": "graph-relations",
            "goal": "Query relations.",
            "tools": ["query_asset_relationships"],
        },
        {
            "id": "synthesize",
            "goal": "Draft findings.",
            "tools": [],
            "stop_when": "enough evidence",
        },
    ],
}


def _frontmatter(map_value):
    return {"name": "x", "description": "X skill", "map": map_value}


# --- Parsing ---


def test_parse_skill_map_reads_terminal_flag():
    """A node may declare `terminal: true` (the router honors END only
    there); anything else is not terminal, including a non-boolean."""
    from runtime.skills.map_plan import parse_skill_map

    parsed = parse_skill_map(_frontmatter({
        "start": "a",
        "nodes": [
            {"id": "a", "goal": "start"},
            {"id": "b", "goal": "end", "terminal": True},
            {"id": "c", "goal": "not a bool", "terminal": "yes"},
        ],
    }), "x")
    assert parsed is not None
    assert parsed.node_by_id("a").terminal is False
    assert parsed.node_by_id("b").terminal is True
    assert parsed.node_by_id("c").terminal is False


# --- Loader: pilot skill + map-less skills unchanged ---


# --- Rendering ---


# --- Trace computation ---


# --- run_deep_agent computes the trace from real tool calls ---
class _ToolCallAgent:
    """Recording agent returning canned tool calls + ToolMessages."""

    def __init__(self, calls):
        # calls: list of (tool name, ok: bool)
        self.calls = calls

    def invoke(self, state, config=None):
        messages = []
        for i, (name, ok) in enumerate(self.calls):
            messages.append(
                SimpleNamespace(
                    content="",
                    tool_calls=[{"name": name, "id": f"c{i}", "args": {}}],
                )
            )
            content = "{}" if ok else '{"error": "boom"}'
            messages.append(ToolMessage(content=content, tool_call_id=f"c{i}"))
        messages.append(SimpleNamespace(content="done"))
        return {"messages": messages}


def test_run_deep_agent_no_maps_no_trace_key():
    agent = _ToolCallAgent([("search_fault_history", True)])
    outcome = run_deep_agent(
        agent,
        {"mission_id": "fault_analysis", "objective": "Analyze faults."},
        {"asset_id": "O21"},
    )
    assert "plan_trace" not in outcome


# --- deep_agent_node: plan injection + trace merge + old-double fallback ---
def _fake_outcome_with_trace():
    return {
        "summary": "Done.",
        "evidence": [
            {"source": "deep_agent", "kind": "summary", "summary": "Done.", "stub": False}
        ],
        "actions_taken": ["search_fault_history", "query_asset_relationships"],
        "errors": [],
        "plan_trace": {
            "data-access": {
                "visited": ["postgres-faults", "graph-relations"],
                "tools_by_node": {
                    "postgres-faults": ["search_fault_history"],
                    "graph-relations": ["query_asset_relationships"],
                },
                "skipped": ["identify", "postgres-maintenance", "postgres-sensors",
                            "qdrant-documents", "synthesize"],
                "deviations": [],
            }
        },
    }


# --- Mission-level branch traces for the edge-case assets ---
#
# The mock eval harness's fake model makes NO tool calls, so plan_trace
# is empty there and asserting visited nodes in eval is meaningless —
# these tests assert the branches with the recording fake model
# instead. The tool sequences below are the ones the data-access map
# prescribes for each asset (see skills/data-access/SKILL.md):
# O23 (healthy): faults empty -> maintenance, then faults+maintenance
# both empty -> skip sensors, go to graph-relations.
# O24 (maintenance-only): faults empty -> maintenance (non-empty),
# so sensors stay on the path.
def _run_with_tool_sequence(db_session, monkeypatch, asset_id, calls):
    load_missions.main()
    mission = mission_service.get_mission(db_session, "fault_analysis")
    mission_dict = mission_service.mission_to_dict(mission)
    # Autonomous mode guarantees deep_agent_node runs (see the test above).
    mission_dict["execution"]["mode"] = "autonomous"
    monkeypatch.setattr(
        deep_agent_module,
        "build_deep_agent",
        lambda tools, system_prompt=None, skills=None, model_config=None,
        middleware=None, backend=None: _ToolCallAgent(calls),
    )
    return run_mission(
        mission_dict,
        {"asset_id": asset_id, "start_date": "2026-10-01", "end_date": "2026-10-31"},
        f"exec-plan-{asset_id.lower()}",
    )


