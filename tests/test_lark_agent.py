"""LarkAgent scope — a Lark tool may only touch this run's own chat.

The agent instance is fresh per run; ``execution_input`` carries the
run's input (chat_id, sender, message/root ids). The wrapper refuses
with a structured error dict — the agent sees it as a tool result,
not a crash.
"""

import pytest

import runtime.tools.lark_calendar_tools  # noqa: F401
import runtime.tools.lark_tools  # noqa: F401 — registers the tools
from runtime.agents.registry import resolve_agent
from runtime.integrations import lark_client
from runtime.tools.registry import registry

INPUT = {
    "message": "ping",
    "chat_id": "oc_home",
    "chat_type": "p2p",
    "sender_id": {"union_id": "on_1", "user_id": "u_1", "open_id": "ou_1"},
    "message_id": "om_in",
    "root_id": "om_root",
}


@pytest.fixture
def agent():
    obj = resolve_agent("agent_lark_me", {})
    obj.execution_input = dict(INPUT)
    return obj


@pytest.fixture
def stub_client(monkeypatch):
    monkeypatch.setattr(
        lark_client,
        "send_message",
        lambda **kw: {"message_id": "om_sent", "chat_id": kw["receive_id"]},
    )
    monkeypatch.setattr(
        lark_client,
        "reply_message",
        lambda **kw: {"message_id": "om_reply", "root_id": "om_root"},
    )
    monkeypatch.setattr(
        lark_client,
        "create_group",
        lambda **kw: {"chat_id": "oc_new", "name": kw["name"]},
    )
    monkeypatch.setattr(
        lark_client,
        "get_group",
        lambda **kw: {"chat_id": kw["chat_id"], "name": "G"},
    )
    monkeypatch.setattr(
        lark_client,
        "update_group",
        lambda **kw: {"chat_id": kw["chat_id"], "ok": True},
    )
    monkeypatch.setattr(
        lark_client,
        "add_members",
        lambda **kw: {"chat_id": kw["chat_id"], "invalid_id_list": []},
    )
    monkeypatch.setattr(
        lark_client,
        "list_messages",
        lambda **kw: {"messages": [], "count": 0, "truncated": False},
    )


def _scoped(agent, name):
    entry = registry.get(name)
    assert entry is not None, name
    return agent.scope_tool(entry.tool, "lark-abc", "agent_lark_me_mission")


def test_non_lark_tool_passes_through_unchanged(agent):
    entry = registry.get("tavily_search")
    assert agent.scope_tool(entry.tool, "lark-abc") is entry.tool


def test_send_to_own_chat_allowed(agent, stub_client):
    tool = _scoped(agent, "lark_send_message")
    out = tool.invoke({"receive_id": "oc_home", "text": "hi"})
    assert out["message_id"] == "om_sent"


def test_send_to_other_chat_refused(agent, stub_client):
    tool = _scoped(agent, "lark_send_message")
    out = tool.invoke({"receive_id": "oc_elsewhere", "text": "hi"})
    assert "error" in out and "outside this run" in out["error"]


def test_dm_to_sender_allowed_other_user_refused(agent, stub_client):
    tool = _scoped(agent, "lark_send_message")
    out = tool.invoke(
        {"receive_id": "ou_1", "receive_id_type": "open_id", "text": "hi"}
    )
    assert "message_id" in out
    out = tool.invoke(
        {"receive_id": "ou_stranger", "receive_id_type": "open_id", "text": "hi"}
    )
    assert "error" in out


def test_created_group_becomes_allowed(agent, stub_client, lark_mcp_read_tools):
    create = _scoped(agent, "lark_create_group")
    out = create.invoke({"name": "incident"})
    assert out["chat_id"] == "oc_new"
    send = _scoped(agent, "lark_send_message")
    out = send.invoke({"receive_id": "oc_new", "text": "alert"})
    assert out["message_id"] == "om_sent"
    get = _scoped(agent, "lark_get_history")
    # History is an MCP-served read: the chat sits in params.container_id.
    out = get.invoke(
        {"params": {"container_id_type": "chat", "container_id": "oc_new"}}
    )
    assert out["count"] == 0
    refused = get.invoke(
        {"params": {"container_id_type": "chat", "container_id": "oc_other"}}
    )
    assert "refused" in refused.get("error", "")


def test_update_group_only_for_own_chat_and_created_groups(agent, stub_client):
    # The run's own chat IS the incident group: the resolve flow renames
    # it to mark the incident resolved (module docstring, code comment
    # and skill §"What NOT to Do" all agree) — so it is allowed, as is
    # any group this run created. Any other chat is refused.
    update = _scoped(agent, "lark_update_group")
    out = update.invoke({"chat_id": "oc_home", "name": "resolved"})
    assert out["ok"] is True
    out = update.invoke({"chat_id": "oc_elsewhere", "name": "renamed"})
    assert "error" in out and "not created by this run" in out["error"]
    _scoped(agent, "lark_create_group").invoke({"name": "incident"})
    out = update.invoke({"chat_id": "oc_new", "name": "resolved"})
    assert out["ok"] is True


# --- M1: flat + nested conflict must refuse (fail-closed) -------------------
# The MCP server only reads the nested shape (path/params); a flat key
# alongside a nested one naming a different target is ambiguous — the
# guard must refuse instead of judging the flat value.


def test_history_scope_refuses_flat_chat_conflicting_with_nested_container(
    agent, stub_client, lark_mcp_read_tools
):
    get = _scoped(agent, "lark_get_history")
    # Flat chat_id is this run's chat, but the server reads
    # params.container_id — a different chat.
    out = get.invoke(
        {
            "chat_id": "oc_home",
            "params": {"container_id_type": "chat", "container_id": "oc_other"},
        }
    )
    assert "refused" in out.get("error", "")
    # Both shapes naming the same chat agree — allowed.
    out = get.invoke(
        {
            "chat_id": "oc_home",
            "params": {"container_id_type": "chat", "container_id": "oc_home"},
        }
    )
    assert "error" not in out


def _fake_lark_tool(name, result):
    """StructuredTool returning a canned result (no registry needed)."""
    from langchain_core.tools import StructuredTool

    return StructuredTool(
        name=name,
        description=name,
        func=lambda **kw: result,
        args_schema={"type": "object", "properties": {}, "additionalProperties": True},
    )


def test_tasklist_scope_refuses_flat_guid_conflicting_with_nested_path(agent):
    lists = agent.scope_tool(
        _fake_lark_tool("lark_list_tasklists", {"tasklists": [{"guid": "tl_1"}], "count": 1}),
        "lark-abc",
        "agent_lark_me_mission",
    )
    tasks = agent.scope_tool(
        _fake_lark_tool("lark_list_tasklist_tasks", {"tasks": [], "count": 0}),
        "lark-abc",
        "agent_lark_me_mission",
    )
    lists.invoke({"params": {"page_size": 10}})
    # Flat guid was harvested, but the server reads path.tasklist_guid —
    # a different tasklist.
    out = tasks.invoke({"tasklist_guid": "tl_1", "path": {"tasklist_guid": "tl_other"}})
    assert "refused" in out.get("error", "")
    # Both shapes naming the same guid agree — allowed.
    out = tasks.invoke({"tasklist_guid": "tl_1", "path": {"tasklist_guid": "tl_1"}})
    assert "error" not in out


def test_reply_only_in_own_threads(agent, stub_client):
    reply = _scoped(agent, "lark_reply_message")
    out = reply.invoke({"message_id": "om_in", "text": "hi"})
    assert out["message_id"] == "om_reply"
    out = reply.invoke({"message_id": "om_root", "text": "hi"})
    assert out["message_id"] == "om_reply"
    out = reply.invoke({"message_id": "om_other", "text": "hi"})
    assert "error" in out


def test_calendar_freebusy_uses_sender_only(agent, monkeypatch):
    seen = {}

    def _fake_get_freebusy(**kw):
        seen.update(kw)
        return {"busy_intervals": [], "count": 0}

    monkeypatch.setattr(lark_client, "get_freebusy", _fake_get_freebusy)
    entry = registry.get("lark_calendar_freebusy")
    tool = agent.scope_tool(entry.tool, "lark-abc", "agent_lark_me_mission")
    out = tool.invoke({"range": "today"})
    assert out["count"] == 0
    assert seen["user_open_id"] == "ou_1"
    # A model-supplied user_open_id is ignored: the guard always
    # queries the sender's own calendar. Delivered via ``tool.func``
    # (not ``invoke``): langchain strips unknown args before the guard
    # sees them, so only a direct call proves the guard itself ignores
    # the key — the guard is the security boundary, not the arg filter.
    out = tool.func(range="today", user_open_id="ou_VICTIM")
    assert out["count"] == 0
    assert seen["user_open_id"] == "ou_1"

    bare = registry.get("lark_calendar_freebusy").tool
    out = bare.invoke({"range": "today"})
    assert "error" in out


def test_calendar_freebusy_refused_without_sender(stub_client):
    obj = resolve_agent("agent_lark_me", {})
    obj.execution_input = {"chat_id": "oc_home"}
    entry = registry.get("lark_calendar_freebusy")
    tool = obj.scope_tool(entry.tool, "lark-abc")
    out = tool.invoke({"range": "today"})
    assert "error" in out and "open_id" in out["error"]


def test_empty_input_is_fail_closed(stub_client):
    obj = resolve_agent("agent_lark_me", {})
    obj.execution_input = {}
    entry = registry.get("lark_send_message")
    tool = obj.scope_tool(entry.tool, "lark-abc")
    out = tool.invoke({"receive_id": "oc_home", "text": "hi"})
    assert "error" in out


# --- lark_reply_message: no suppression, sent list (tran 2026-12-10) ------
# The per-run "input-thread" single-reply suppression is gone (user
# decision 2026-12-10): every reply is sent, and every reply result
# lists the replies already sent this run so the agent judges.


def _count_replies(monkeypatch, *, fail_first=False):
    sent = []

    def _reply(**kw):
        sent.append(kw)
        if fail_first and len(sent) == 1:
            return {"error": "lark reply_message raised: boom"}
        return {"message_id": f"om_reply_{len(sent)}", "root_id": "om_root"}

    monkeypatch.setattr(lark_client, "reply_message", _reply)
    return sent


def test_second_reply_in_one_run_is_sent(agent, monkeypatch):
    sent = _count_replies(monkeypatch)
    reply = _scoped(agent, "lark_reply_message")
    first = reply.invoke({"message_id": "om_in", "text": "một"})
    second = reply.invoke({"message_id": "om_in", "text": "hai"})
    assert [kw["text"] for kw in sent] == ["một", "hai"]
    assert first["message_id"] == "om_reply_1"
    assert second["message_id"] == "om_reply_2"
    assert "duplicate_suppressed" not in second
    assert "error" not in second


def test_reply_results_list_replies_sent_this_run(agent, monkeypatch):
    _count_replies(monkeypatch)
    reply = _scoped(agent, "lark_reply_message")
    first = reply.invoke({"message_id": "om_in", "text": "Đã nhận, đang giao worker"})
    assert first["replies_sent_this_run"] == [
        {"message_id": "om_reply_1", "preview": "Đã nhận, đang giao worker"}
    ]
    second = reply.invoke({"message_id": "om_root", "text": "x" * 200})
    listed = second["replies_sent_this_run"]
    assert [r["message_id"] for r in listed] == ["om_reply_1", "om_reply_2"]
    assert len(listed[1]["preview"]) <= 80 and listed[1]["preview"].endswith("…")


def test_parallel_replies_all_send_and_log_in_order(agent, monkeypatch):
    import threading
    import time

    sent = []

    def _slow_reply(**kw):
        time.sleep(0.02)
        sent.append(kw)
        return {"message_id": f"om_reply_{len(sent)}", "root_id": "om_root"}

    monkeypatch.setattr(lark_client, "reply_message", _slow_reply)
    reply = _scoped(agent, "lark_reply_message")
    results = []

    def _call(text):
        results.append(reply.invoke({"message_id": "om_in", "text": text}))

    threads = [threading.Thread(target=_call, args=(f"t{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(sent) == 4
    assert sorted(len(r["replies_sent_this_run"]) for r in results) == [1, 2, 3, 4]


def test_failed_reply_is_not_recorded_so_a_retry_still_sends(agent, monkeypatch):
    sent = _count_replies(monkeypatch, fail_first=True)
    reply = _scoped(agent, "lark_reply_message")
    out = reply.invoke({"message_id": "om_in", "text": "a"})
    assert "error" in out
    out = reply.invoke({"message_id": "om_in", "text": "a"})
    assert out["message_id"] == "om_reply_2"
    assert len(sent) == 2


def test_reply_log_is_per_run_instance(monkeypatch):
    sent = _count_replies(monkeypatch)
    for _ in range(2):
        obj = resolve_agent("agent_lark_me", {})
        obj.execution_input = dict(INPUT)
        _scoped(obj, "lark_reply_message").invoke({"message_id": "om_in", "text": "x"})
    assert len(sent) == 2  # a new run may reply again


def test_foreign_thread_is_still_refused_after_a_reply(agent, monkeypatch):
    _count_replies(monkeypatch)
    reply = _scoped(agent, "lark_reply_message")
    reply.invoke({"message_id": "om_in", "text": "a"})
    out = reply.invoke({"message_id": "om_other", "text": "b"})
    assert "error" in out and "not a thread" in out["error"]
