"""Lark tools — registration + behaviour with a stubbed client.

The Lark client is stubbed (no credentials, no network); the tests
cover the registry contract (capability, read-only flags, destructive
target) and the tools' error passthrough.
"""

import runtime.tools.lark_tools as lark_tools
from runtime.integrations import lark_client
from runtime.tools.registry import registry

# In-process tools. The two reads (lark_get_group / lark_get_history)
# moved to the official Lark MCP server in P1 — see
# tests/test_lark_mcp_reads.py.
ALL_LARK_TOOLS = {
    "lark_create_group",
    "lark_send_message",
    "lark_send_card",
    "lark_upload_image",
    "lark_add_members",
    "lark_reply_message",
    "lark_update_group",
}

READ_ONLY: set[str] = set()


def test_all_in_process_lark_tools_registered():
    entries = {
        e.name: e
        for e in registry._tools.values()
        if e.capability == "lark_messaging"
    }
    assert set(entries) == ALL_LARK_TOOLS
    for name, entry in entries.items():
        assert entry.read_only is (name in READ_ONLY), name


def test_update_group_carries_destructive_target():
    entry = registry.get("lark_update_group")
    assert entry is not None
    assert entry.destructive_target_args == ("chat_id",)


def test_send_message_returns_client_result(monkeypatch):
    monkeypatch.setattr(
        lark_client,
        "send_message",
        lambda **kw: {"message_id": "om_1", "chat_id": "oc_1", "root_id": "om_1"},
    )
    out = lark_tools.lark_send_message.invoke(
        {"receive_id": "oc_1", "text": "hello"}
    )
    assert out["message_id"] == "om_1"
    assert out["provenance"] == "lark:send_message"


def test_send_message_passes_client_error_through(monkeypatch):
    monkeypatch.setattr(
        lark_client, "send_message", lambda **kw: {"error": "lark boom"}
    )
    out = lark_tools.lark_send_message.invoke(
        {"receive_id": "oc_1", "text": "hello"}
    )
    assert out["error"] == "lark boom"


def test_send_message_rejects_overlong_text():
    out = lark_tools.lark_send_message.invoke(
        {"receive_id": "oc_1", "text": "x" * 4001}
    )
    assert "error" in out and "too long" in out["error"]


def test_client_list_messages_caps_at_100(monkeypatch):
    # The cap lives in the client (D-LARK-20): a 500-limit request
    # still pages at most 100 messages.
    monkeypatch.setattr(lark_client, "get_client", lambda: _FakeClient(pages=3))
    out = lark_client.list_messages(chat_id="oc_1", limit=500)
    assert out["count"] == 100
    assert out["truncated"] is True


class _FakeMessage:
    def __init__(self, i):
        self.message_id = f"om_{i}"
        self.create_time = 1000 + i
        self.msg_type = "text"
        self.sender = type("S", (), {"id": "ou_1"})()
        self.body = type("B", (), {"content": "hi"})()


class _FakeListData:
    def __init__(self, items, has_more, page_token):
        self.items = items
        self.has_more = has_more
        self.page_token = page_token


class _FakeListResp:
    def __init__(self, data):
        self.code = 0
        self.msg = "ok"
        self.data = data


class _FakeMessageAPI:
    def __init__(self, pages):
        self.pages = pages
        self.calls = 0

    def list(self, req):
        self.calls += 1
        start = (self.calls - 1) * 50
        items = [_FakeMessage(i) for i in range(start, start + 50)]
        has_more = self.calls < self.pages
        return _FakeListResp(
            _FakeListData(items, has_more, f"tok{self.calls}" if has_more else None)
        )


class _FakeClient:
    def __init__(self, pages=3):
        self.im = type("IM", (), {})()
        self.im.v1 = type("V1", (), {})()
        self.im.v1.message = _FakeMessageAPI(pages)
