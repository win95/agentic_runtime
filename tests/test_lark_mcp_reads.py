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


def test_object_mapping_renames_and_marks_read_only(monkeypatch):
    from runtime.tools.registry import registry

    fake = _FakeMcpTool({"items": []})

    async def _load(server):
        return [fake] if server == "lark" else []

    monkeypatch.setattr(mcp_adapter, "aload_mcp_tools", _load)
    monkeypatch.setattr(mcp_adapter.settings, "lark_mcp_server_url", "http://mcp.test")
    monkeypatch.setattr(
        mcp_adapter.settings,
        "lark_mcp_tool_capabilities",
        json.dumps(
            {
                "task_v2_tasklist_list": {
                    "capability": "lark_tasks",
                    "as": "lark_list_tasklists",
                    "read_only": True,
                    "requires_approval": False,
                }
            }
        ),
    )
    try:
        tools = mcp_adapter.load_mcp_tools(["lark_tasks"])
        assert [t.name for t in tools] == ["lark_list_tasklists"]
        entry = registry.get("lark_list_tasklists")
        assert entry.read_only is True and entry.capability == "lark_tasks"
    finally:
        registry._tools.pop("lark_list_tasklists", None)


def test_load_mcp_tools_skips_server_without_matching_capability(monkeypatch):
    called = []

    async def _load(server):
        called.append(server)
        return []

    monkeypatch.setattr(mcp_adapter, "aload_mcp_tools", _load)
    monkeypatch.setattr(mcp_adapter.settings, "lark_mcp_server_url", "http://l")
    monkeypatch.setattr(
        mcp_adapter.settings,
        "lark_mcp_tool_capabilities",
        '{"x": {"capability": "lark_tasks"}}',
    )
    monkeypatch.setattr(mcp_adapter.settings, "hotel_mcp_server_url", "http://h")
    monkeypatch.setattr(
        mcp_adapter.settings, "hotel_mcp_tool_capabilities", '{"y": "hotel_reception"}'
    )
    mcp_adapter.load_mcp_tools(["hotel_reception"])
    assert called == ["hotel"]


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


def test_tasklist_guid_scope_accepts_nested_path_after_list():
    agent = _agent()
    lists = agent.scope_tool(
        _named("lark_list_tasklists", lambda **kw: {"tasklists": [{"guid": "tl_ok"}], "count": 1}),
        "",
    )
    tasks = agent.scope_tool(
        _named("lark_list_tasklist_tasks", lambda **kw: {"tasks": [], "count": 0}), ""
    )
    blocked_first = tasks.invoke({"path": {"tasklist_guid": "tl_ok"}})
    assert "refused" in blocked_first.get("error", "")
    lists.invoke({"params": {"page_size": 10}})
    assert "error" not in tasks.invoke({"path": {"tasklist_guid": "tl_ok"}})
    assert "refused" in tasks.invoke({"path": {"tasklist_guid": "tl_other"}}).get("error", "")
    assert "refused" in tasks.invoke({"params": {"page_size": 5}}).get("error", "")


def test_history_scope_accepts_container_chat_of_this_run_only():
    agent = _agent()
    hist = agent.scope_tool(_named("lark_get_history", lambda **kw: {"messages": []}), "")
    ok = hist.invoke({"params": {"container_id_type": "chat", "container_id": "oc_1"}})
    assert "error" not in ok
    other = hist.invoke({"params": {"container_id_type": "chat", "container_id": "oc_2"}})
    assert "refused" in other.get("error", "")
    thread = hist.invoke({"params": {"container_id_type": "thread", "container_id": "oc_1"}})
    assert "refused" in thread.get("error", "")


def test_get_group_scope_reads_path_chat_id():
    agent = _agent()
    grp = agent.scope_tool(_named("lark_get_group", lambda **kw: {"chat": {}}), "")
    assert "error" not in grp.invoke({"path": {"chat_id": "oc_1"}})
    assert "refused" in grp.invoke({"path": {"chat_id": "oc_x"}}).get("error", "")


def test_end_to_end_decode_shape_harvest_locks_tasklist_guid():
    """The full MCP chain, not just its pieces: content blocks →
    ``_decode_mcp_result`` → ``_shape_result`` (aliases the list to
    top-level ``tasklists``) → ``scope_tool`` harvests the guid, so a
    later ``lark_list_tasklist_tasks`` with that guid is allowed and
    any other guid is refused.

    This is the integration that P1 broke silently: each piece tested
    alone was green while the shim was a no-op on real results, so no
    guid was ever harvested. The list payload deliberately carries the
    tasklists nested under ``data.items`` — the real server's shape —
    so without the shim aliasing them to top-level ``tasklists``,
    harvest finds nothing and the tasks call below is refused.
    """
    agent = _agent()
    lists = agent.scope_tool(
        mcp_adapter._as_sync_tool(
            _FakeMcpTool(
                {"data": {"items": [{"guid": "tl_ok"}]}, "has_more": False}
            ),
            "lark_list_tasklists",
        ),
        "",
    )
    tasks = agent.scope_tool(
        mcp_adapter._as_sync_tool(
            _FakeMcpTool(
                {"items": [{"guid": "t1", "summary": "A"}], "has_more": False}
            ),
            "lark_list_tasklist_tasks",
        ),
        "",
    )
    out = lists.invoke({"params": {"page_size": 10}})
    assert out["tasklists"][0]["guid"] == "tl_ok"
    assert agent._lark_allowed_tasklist_guids == {"tl_ok"}
    assert "error" not in tasks.invoke({"path": {"tasklist_guid": "tl_ok"}})
    refused = tasks.invoke({"path": {"tasklist_guid": "tl_other"}})
    assert "refused" in refused.get("error", "")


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
