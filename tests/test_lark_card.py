"""lark_send_card — structured card build + scope (stubbed client)."""

import json

import pytest

import runtime.tools.lark_tools as lark_tools
from runtime.agents.registry import resolve_agent
from runtime.integrations import lark_card, lark_client
from runtime.tools.registry import registry

INPUT = {
    "message": "gửi tôi một card",
    "chat_id": "oc_home",
    "chat_type": "p2p",
    "sender_id": {"open_id": "ou_me", "user_id": "u_1"},
    "message_id": "om_in",
}


def test_build_card_structure():
    card_json, err = lark_card.build_card(
        "Tiêu đề", "**đậm** nội dung", "green", [{"text": "Mở", "url": "https://x.test/a"}]
    )
    assert err is None
    card = json.loads(card_json)
    assert card["header"]["title"]["content"] == "Tiêu đề"
    assert card["header"]["template"] == "green"
    assert card["elements"][0]["text"]["tag"] == "lark_md"
    button = card["elements"][1]["actions"][0]
    assert button["url"] == "https://x.test/a" and button["tag"] == "button"


@pytest.mark.parametrize(
    "args",
    [
        ("", "b", "blue", None),
        ("t", "", "blue", None),
        ("t", "b", "neon", None),
        ("t", "b", "blue", [{"text": "x", "url": "http://insecure"}]),
        ("t", "b", "blue", [{"text": "x", "url": "javascript:alert(1)"}]),
        ("t", "b", "blue", [{"text": "x", "url": "https://a"}] * 5),
        ("t" * 101, "b", "blue", None),
    ],
)
def test_build_card_rejects_bad_input(args):
    card_json, err = lark_card.build_card(*args)
    assert card_json is None and err


def test_card_tool_registered_as_write():
    entry = registry.get("lark_send_card")
    assert entry is not None
    assert entry.capability == "lark_messaging" and entry.read_only is False


def test_card_tool_sends_interactive(monkeypatch):
    seen = {}

    def fake_send(**kw):
        seen.update(kw)
        return {"message_id": "om_card", "chat_id": "oc_dm", "root_id": "om_card"}

    monkeypatch.setattr(lark_client, "send_message", fake_send)
    out = lark_tools.lark_send_card.invoke(
        {"title": "T", "body": "B", "receive_id": "ou_me"}
    )
    assert out["message_id"] == "om_card"
    assert seen["msg_type"] == "interactive" and json.loads(seen["text"])["header"]


def _agent():
    agent = resolve_agent("agent_lark_me", {})
    agent.execution_input = dict(INPUT)
    return agent


def test_card_defaults_to_sender_and_refuses_others(monkeypatch):
    seen = []
    monkeypatch.setattr(
        lark_client,
        "send_message",
        lambda **kw: seen.append(kw) or {"message_id": "om_c", "chat_id": "oc_dm"},
    )
    agent = _agent()
    tool = agent.scope_tool(registry.get("lark_send_card").tool, "")
    out = tool.invoke({"title": "T", "body": "B"})
    assert out["message_id"] == "om_c"
    assert seen[-1]["receive_id"] == "ou_me" and seen[-1]["receive_id_type"] == "open_id"
    refused = tool.invoke({"title": "T", "body": "B", "receive_id": "ou_stranger"})
    assert "refused" in refused.get("error", "")
    refused_chat = tool.invoke(
        {"title": "T", "body": "B", "receive_id": "oc_other", "receive_id_type": "chat_id"}
    )
    assert "refused" in refused_chat.get("error", "")
    assert len(seen) == 1


def test_card_without_known_sender_is_fail_closed(monkeypatch):
    monkeypatch.setattr(lark_client, "send_message", lambda **kw: {"message_id": "x"})
    agent = resolve_agent("agent_lark_me", {})
    agent.execution_input = {"message": "m", "chat_id": "oc_home"}
    tool = agent.scope_tool(registry.get("lark_send_card").tool, "")
    out = tool.invoke({"title": "T", "body": "B"})
    assert "refused" in out.get("error", "")
