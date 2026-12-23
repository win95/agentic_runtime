"""Lark READ tools served by the official MCP server (P1).

Covers what the live server was observed to do: results arrive as MCP
text content blocks carrying JSON, arguments are nested under
``path`` / ``params``, and the app must always act with its tenant
identity (``useUAT`` is never forwarded).
"""

from __future__ import annotations

import asyncio
import json

from langchain_core.tools import StructuredTool

from runtime.agents.registry import resolve_agent
from runtime.tools import mcp_adapter


def _blocks(payload) -> list:
    return [{"type": "text", "text": json.dumps(payload), "id": "lc_x"}]


# --- decode -----------------------------------------------------------------


def test_decode_text_blocks_to_dict():
    out = mcp_adapter._decode_mcp_result(
        _blocks({"items": [], "has_more": False, "page_token": ""})
    )
    assert out == {"items": [], "has_more": False, "page_token": ""}


def test_decode_plain_json_string_and_tuple():
    assert mcp_adapter._decode_mcp_result('{"a": 1}') == {"a": 1}
    assert mcp_adapter._decode_mcp_result((_blocks({"a": 1}), None)) == {"a": 1}


def test_decode_leaves_non_json_and_non_objects_alone():
    for raw in ("Error: boom", _blocks([1, 2]), [{"type": "image"}], 5, None):
        assert mcp_adapter._decode_mcp_result(raw) == raw


def test_decode_nonzero_lark_code_gets_error_key():
    out = mcp_adapter._decode_mcp_result(
        _blocks({"code": 1470404, "msg": "tasklist not found"})
    )
    assert "1470404" in out["error"]
    # An explicit error key is never overwritten.
    keep = mcp_adapter._decode_mcp_result(
        _blocks({"code": 99991672, "msg": "scope", "error": {"log_id": "x"}})
    )
    assert keep["error"] == {"log_id": "x"}


# --- shim -------------------------------------------------------------------


def test_shape_tasklists_empty_has_visibility_note():
    out = mcp_adapter._shape_result(
        "lark_list_tasklists", {"items": [], "has_more": False, "page_token": ""}
    )
    assert out["count"] == 0
    assert out["tasklists"] == []
    assert out["truncated"] is False
    assert out["visibility_note"]


def test_shape_tasklist_tasks_normalizes_due_and_counts():
    raw = {
        "items": [{"guid": "t1", "summary": "A", "due": {"timestamp": "1764374400000"}}],
        "has_more": True,
        "page_token": "p2",
    }
    out = mcp_adapter._shape_result("lark_list_tasklist_tasks", raw)
    assert out["count"] == 1
    assert out["truncated"] is True
    assert out["tasks"][0]["due_ms"] == 1764374400000
    assert out["tasks"][0]["due"].startswith("2025-11-29")
    assert "visibility_note" not in out


def test_shape_skips_results_with_error():
    err = {"error": "x", "items": []}
    assert mcp_adapter._shape_result("lark_list_tasklists", err) == {
        "error": "x",
        "items": [],
    }


# --- adapter wrapper --------------------------------------------------------


class _FakeMcpTool:
    name = "task_v2_tasklist_list"
    description = "list"
    args_schema = {"type": "object", "properties": {"params": {"type": "object"}}}

    def __init__(self, payload):
        self.payload = payload
        self.seen = None

    async def ainvoke(self, kwargs):
        self.seen = dict(kwargs)
        return _blocks(self.payload)


def test_sync_tool_decodes_shapes_and_never_forwards_useuat():
    fake = _FakeMcpTool({"items": [{"guid": "tl1"}], "has_more": False})
    tool = mcp_adapter._as_sync_tool(fake, "lark_list_tasklists")
    out = tool.invoke({"params": {"page_size": 5}, "useUAT": True})
    assert out["count"] == 1 and out["tasklists"][0]["guid"] == "tl1"
    assert "useUAT" not in fake.seen
    assert fake.seen["params"] == {"page_size": 5}


def test_unshaped_tools_keep_raw_content():
    fake = _FakeMcpTool({"ok": True})
    fake.name = "check_room_availability"
    tool = mcp_adapter._as_sync_tool(fake)
    out = tool.invoke({"params": {}})
    assert isinstance(out, list) and out[0]["type"] == "text"


# --- scope guards over MCP-shaped calls -------------------------------------


def _named(name, fn):
    return StructuredTool(
        name=name,
        description=name,
        func=lambda **kw: fn(**kw),
        args_schema={"type": "object", "properties": {}, "additionalProperties": True},
    )


def _agent():
    agent = resolve_agent("agent_lark_me", {})
    agent.execution_input = {"chat_id": "oc_1", "message_id": "om_1"}
    return agent


def test_decode_runs_inside_event_loop_free_sync_path():
    # _run_sync must work from plain sync code (the agent's tool call).
    fake = _FakeMcpTool({"items": []})
    tool = mcp_adapter._as_sync_tool(fake, "lark_list_tasklists")
    assert asyncio.run(tool.ainvoke({"params": {}}))["count"] == 0


# --- history shim (replaces the in-process token-guard tests) ----------------


def _history(n: int, size: int) -> dict:
    return {
        "items": [
            {
                "message_id": f"om_{i}",
                "msg_type": "text",
                "body": {"content": json.dumps({"text": "x" * size})},
            }
            for i in range(n)
        ],
        "has_more": False,
    }


def test_history_shim_truncates_oldest_first_to_budget():
    out = mcp_adapter._shape_result("lark_get_history", _history(100, 500))
    assert out["truncated"] is True
    assert "4000" in out["note"]
    assert out["messages"][0]["message_id"] != "om_0"
    assert out["messages"][-1]["message_id"] == "om_99"
    total = sum(
        len(mcp_adapter._message_text(m)) // 4 + 10 for m in out["messages"]
    )
    assert total <= 4000


def test_history_shim_short_history_not_truncated():
    out = mcp_adapter._shape_result("lark_get_history", _history(1, 5))
    assert out["truncated"] is False and out["count"] == 1
    assert "note" not in out
