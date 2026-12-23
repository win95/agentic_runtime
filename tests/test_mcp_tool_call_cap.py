"""Per-call caps (tool_budget.max_calls) apply to MCP-origin tools.

Mechanism (reused, nothing MCP-specific was invented): a mission lists
a cap under ``tool_budget.max_calls`` keyed by tool name; the hook
middleware's pre-call gate (``runtime/hooks/middleware.py``,
``wrap_tool_call``) admits MCP tools via the registry origin
(``is_mcp_tool``) rather than the YAML ``tools`` list, looks the name
up in ``max_calls``, and reserves one slot per call in
``SharedRunCounters`` — a call past the cap is refused with a
``ToolMessage`` error instead of running. A mission with no entry for
a tool keeps the old behaviour (uncapped).

The fake below stands in for the Lark MCP-served read tool
``lark_list_tasklists``: at execution time the MCP adapter registers
the real one with origin ``mcp:lark``; at test time the registry only
holds builtins, so the test registers an equivalent entry and removes
it afterwards.
"""

from __future__ import annotations

import pathlib

import pytest
import yaml
from langchain.agents.middleware import ToolCallRequest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool as langchain_tool

from runtime.harness.loader import parse_mission_harness
from runtime.hooks.middleware import HookMiddleware, SharedRunCounters
from runtime.hooks.registry import HookRegistry
from runtime.tools.registry import registry as tool_registry

MCP_TOOL = "lark_list_tasklists"
MCP_TOOL_B = "lark_get_task"
MISSION_YAML = pathlib.Path("seeds/missions/agent_lark_me_mission.yaml")

# Every MCP tool name in the capability maps, in the order they appear
# in the mission YAML (Lark server first, then RAG server).
ALL_MCP_TOOLS = [
    "lark_list_tasklists",
    "lark_list_tasklist_tasks",
    "lark_get_task",
    "lark_get_group",
    "lark_get_history",
    "lark_list_base_tables",
    "lark_search_base_records",
    "search_worker_documents",
    "rag_hybrid_search",
    "rag_vector_search",
]


@langchain_tool
def lark_list_tasklists() -> str:
    """Fake Lark MCP read tool (stand-in for the MCP-served tool)."""
    return "[]"


@langchain_tool
def lark_get_task() -> str:
    """Second fake Lark MCP read tool (stand-in, for per-tool tests)."""
    return "{}"


@pytest.fixture()
def mcp_tool():
    """Register the fake as an MCP-origin tool; restore prior state."""
    previous = tool_registry.get(MCP_TOOL)
    tool_registry.register(
        lark_list_tasklists, capability="lark", origin="mcp:lark"
    )
    assert tool_registry.is_mcp_tool(MCP_TOOL)
    yield
    if previous is None:
        tool_registry._tools.pop(MCP_TOOL, None)
    else:
        tool_registry._tools[MCP_TOOL] = previous


@pytest.fixture()
def mcp_tools_pair(mcp_tool):
    """Register both fakes as MCP-origin tools; restore prior state."""
    previous_b = tool_registry.get(MCP_TOOL_B)
    tool_registry.register(lark_get_task, capability="lark", origin="mcp:lark")
    assert tool_registry.is_mcp_tool(MCP_TOOL_B)
    yield
    if previous_b is None:
        tool_registry._tools.pop(MCP_TOOL_B, None)
    else:
        tool_registry._tools[MCP_TOOL_B] = previous_b


def _req(name: str, call_id: str) -> ToolCallRequest:
    ai = AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {}, "id": call_id}],
    )
    return ToolCallRequest(
        tool_call={"name": name, "args": {}, "id": call_id},
        tool=None,
        state={"messages": [AIMessage(content="hi"), ai]},
        runtime=None,
    )


def _middleware(*, tools, max_calls, max_result_tokens=6000):
    shared = SharedRunCounters()
    mw = HookMiddleware(
        HookRegistry(),
        execution_id="e1",
        mission_id="m",
        tool_budget_tools=frozenset(tools),
        tool_budget_max_result_tokens=max_result_tokens,
        tool_budget_max_calls=max_calls,
        shared_counters=shared,
    )
    return mw, shared


def test_harness_accepts_mcp_tool_names_in_max_calls():
    """Seed-time parsing keeps MCP names in max_calls (no builtin check).

    ``tool_budget.max_calls`` keys are validated only for non-empty
    names and caps >= 0 (runtime/harness/schema.py); unlike
    ``tool_budget.tools`` they are never checked against the builtin
    registry, so MCP names pass the seed untouched.
    """
    harness = parse_mission_harness(
        {
            "tool_budget": {
                "tools": ["lark_send_message"],
                "max_calls": {
                    "lark_list_tasklists": 10,
                    "lark_search_base_records": 20,
                    "search_worker_documents": 15,
                },
            }
        }
    )
    assert harness.tool_budget.max_calls == {
        "lark_list_tasklists": 10,
        "lark_search_base_records": 20,
        "search_worker_documents": 15,
    }
    with pytest.raises(ValueError):
        parse_mission_harness(
            {"tool_budget": {"max_calls": {"lark_list_tasklists": -1}}}
        )


def test_lark_me_mission_caps_all_mcp_tools_at_ten():
    """The shipped mission YAML caps every MCP tool name at 10.

    Grounds the YAML edit (not a hand-written dict): the file must
    parse through parse_mission_harness, carry all 10 MCP names at
    exactly 10, and keep the 7 builtin caps untouched.
    """
    data = yaml.safe_load(MISSION_YAML.read_text(encoding="utf-8"))
    harness = parse_mission_harness(data["harness"])
    max_calls = harness.tool_budget.max_calls
    assert max_calls == {
        # Builtin caps, unchanged.
        "lark_send_message": 5,
        "lark_send_card": 2,
        "lark_reply_message": 3,
        "lark_create_group": 2,
        "lark_add_members": 3,
        "lark_update_group": 2,
        "lark_sync_tasklist_members": 50,
        # MCP caps, all 10 (tran 2026-12-08: "đặt 10 hết").
        **{name: 10 for name in ALL_MCP_TOOLS},
    }
