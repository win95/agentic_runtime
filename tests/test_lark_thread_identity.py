"""AR-24: Lark threading, router held-turn replies, flow history and
user identity enrichment. No live calls — every Lark / user-service
call is monkeypatched."""

from __future__ import annotations

import json
import logging
import pathlib
from types import SimpleNamespace

import pytest
import yaml

from services.lark_frame import platform as lark_platform
from services.lark_frame.channel import normalize_channel_message
from services.lark_frame.routing import NormalizedMessage, RouteDecision
from services.lark_frame.webhook import (
    FrameConfig,
    FrameState,
    _route_via_router,
    handle_routed_message,
    normalize_message_event,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]
_REAL_FETCH_CONTACT = lark_platform.fetch_lark_contact


@pytest.fixture(autouse=True)
def _no_live_contact(monkeypatch):
    monkeypatch.setattr(
        lark_platform, "fetch_lark_contact",
        lambda *a, **k: {"error": "stubbed", "code": None, "permission": False},
    )


# --- inbound thread mapping -------------------------------------------------

def _sdk_msg(raw: dict, *, thread_id=None, reply_to=None):
    return SimpleNamespace(
        message_id="om_cur",
        conversation=SimpleNamespace(chat_id="oc_1", chat_type="p2p", thread_id=thread_id),
        sender=SimpleNamespace(open_id="ou_1", union_id="on_1", user_id="u1", is_bot=False),
        mentions=[],
        raw_content_type="text",
        content_text="hi",
        raw=raw,
        reply_to_message_id=reply_to,
    )


def test_channel_keeps_thread_fields_for_plain_in_thread_message():
    # Posted in the thread box: parent == root, so the SDK sets no
    # ``reply`` — the thread must still be known from the raw event.
    msg = normalize_channel_message(
        _sdk_msg({"root_id": "om_root", "parent_id": "om_root", "thread_id": "omt_1"},
                 thread_id="omt_1")
    )
    assert msg.root_id == "om_root"
    assert msg.parent_id == "om_root"
    assert msg.thread_id == "omt_1"


def test_channel_quoted_reply_keeps_real_root():
    msg = normalize_channel_message(
        _sdk_msg({"root_id": "om_root", "parent_id": "om_bot"}, reply_to="om_bot")
    )
    assert msg.root_id == "om_root"
    assert msg.parent_id == "om_bot"
    assert msg.thread_id is None


def test_channel_top_level_message_has_no_thread():
    msg = normalize_channel_message(_sdk_msg({}))
    assert (msg.root_id, msg.parent_id, msg.thread_id) == (None, None, None)


def test_webhook_event_maps_thread_fields():
    msg = normalize_message_event({
        "message": {
            "message_id": "om_cur", "chat_id": "oc_1", "chat_type": "group",
            "root_id": "om_root", "parent_id": "om_p", "thread_id": "omt_9",
            "message_type": "text", "content": json.dumps({"text": "x"}),
        },
        "sender": {"sender_type": "user", "sender_id": {"open_id": "ou_1"}},
    })
    assert (msg.root_id, msg.parent_id, msg.thread_id) == ("om_root", "om_p", "omt_9")


# --- frame outbound: reply in thread -----------------------------------------

def _state():
    return FrameState(FrameConfig(
        app_id="cli_t", app_secret="s", verification_token="vt",
        platform_base_url="http://127.0.0.1:9", platform_api_key="k",
        allowlist={"ou_1"}, bot_open_id="ou_bot", host="127.0.0.1", port=0,
    ))


def _msg(**kw):
    base = dict(
        message_id="om_cur", root_id="om_root", chat_id="oc_1", chat_type="p2p",
        sender_type="user", sender_id={"open_id": "ou_1", "union_id": "on_1"},
        text="hi", parent_id="om_bot", thread_id="omt_1",
    )
    base.update(kw)
    return NormalizedMessage(**base)


def test_route_request_carries_thread_fields(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        lark_platform, "route_via_router",
        lambda *a, **k: seen.update(k) or (200, {"action": "hold"}),
    )
    _route_via_router(_state(), _msg(), "lark-x", "u-1")
    assert seen["message"]["root_id"] == "om_root"
    assert seen["message"]["parent_id"] == "om_bot"
    assert seen["message"]["thread_id"] == "omt_1"


def test_fast_answer_replies_in_thread_to_asker(monkeypatch, caplog):
    monkeypatch.setattr(lark_platform, "sync_user", lambda *a, **k: {"user_id": "u-1"})
    monkeypatch.setattr(
        lark_platform, "route_via_router",
        lambda *a, **k: (200, {"action": "fast_answer", "reply": "Bạn cần Base nào?"}),
    )
    replies, sends = [], []
    monkeypatch.setattr(
        lark_platform, "reply_lark_text",
        lambda *a, **k: replies.append(k) or True,
    )
    monkeypatch.setattr(
        lark_platform, "send_lark_text", lambda *a, **k: sends.append(k) or True
    )
    status = handle_routed_message(_state(), _msg(), RouteDecision(action="route", reason="dm"))
    assert status == 200
    assert replies == [{"message_id": "om_cur", "text": "Bạn cần Base nào?"}]
    assert sends == []


def test_fast_answer_falls_back_to_chat_when_reply_fails(monkeypatch):
    monkeypatch.setattr(lark_platform, "sync_user", lambda *a, **k: {"user_id": "u-1"})
    monkeypatch.setattr(
        lark_platform, "route_via_router",
        lambda *a, **k: (200, {"action": "fast_answer", "reply": "ok"}),
    )
    monkeypatch.setattr(lark_platform, "reply_lark_text", lambda *a, **k: False)
    sends = []
    monkeypatch.setattr(
        lark_platform, "send_lark_text", lambda *a, **k: sends.append(k) or True
    )
    assert handle_routed_message(_state(), _msg(), RouteDecision(action="route", reason="dm")) == 200
    assert sends == [{"chat_id": "oc_1", "text": "ok"}]


def test_reply_lark_text_uses_reply_api_in_thread(monkeypatch):
    captured = {}

    def fake_post(url, payload, headers, timeout):
        captured.update(url=url, payload=payload)
        return 200, {"code": 0}

    monkeypatch.setattr(lark_platform, "_tenant_access_token", lambda *a: "t")
    monkeypatch.setattr(lark_platform, "_post_json", fake_post)
    assert lark_platform.reply_lark_text("a", "s", message_id="om_cur", text="hi") is True
    assert captured["url"].endswith("/open-apis/im/v1/messages/om_cur/reply")
    assert captured["payload"]["reply_in_thread"] is True
    assert json.loads(captured["payload"]["content"]) == {"text": "hi"}


def test_inbound_log_line_is_content_free(monkeypatch, caplog):
    from services.lark_frame.webhook import handle_message_event

    state = _state()
    monkeypatch.setattr(lark_platform, "sync_user", lambda *a, **k: {"user_id": "u-1"})
    monkeypatch.setattr(
        lark_platform, "route_via_router", lambda *a, **k: (200, {"action": "hold"})
    )
    caplog.set_level(logging.INFO, logger="services.lark_frame.webhook")
    handle_message_event(state, {
        "message": {
            "message_id": "om_cur", "chat_id": "oc_1", "chat_type": "p2p",
            "root_id": "om_root", "parent_id": "om_root", "thread_id": "omt_1",
            "message_type": "text", "content": json.dumps({"text": "bí mật"}),
        },
        "sender": {"sender_type": "user", "sender_id": {"open_id": "ou_1"}},
    })
    inbound = [r.getMessage() for r in caplog.records if "decision=inbound" in r.getMessage()]
    assert len(inbound) == 1
    line = inbound[0]
    assert "root_id=om_root" in line and "thread_id=omt_1" in line
    assert "parent_id=om_root" in line and "chat_type=p2p" in line
    assert "bí mật" not in line and "ou_1" not in line


# --- router: thread fields + held-turn replies -------------------------------

def test_router_execution_input_carries_thread_fields():
    from app.routers.fast_router import RouteRequest, _execution_input

    req = RouteRequest(
        mission_id="m", channel="lark", session_id="lark-1",
        message={"text": "x", "chat_id": "oc_1", "message_id": "om_cur",
                 "root_id": "om_root", "parent_id": "om_p", "thread_id": "omt_1"},
    )
    data = _execution_input(req)
    assert (data["root_id"], data["parent_id"], data["thread_id"]) == ("om_root", "om_p", "omt_1")


def test_merged_input_thread_from_state_and_flush_record():
    from runtime.router.nodes import build_merged_input
    from runtime.router.pending import turn_record

    live = build_merged_input(
        {"root_id": "om_root", "thread_id": "omt_1"}, "x", "om_cur", "oc_1", None, []
    )
    assert live["root_id"] == "om_root" and live["thread_id"] == "omt_1"
    rec = turn_record(kind="held", text="x", message_id="om_h", chat_id="oc_1",
                      flow_id=None, skill=None, at="t", thread={"root_id": "om_r2"})
    assert rec["thread"] == {"root_id": "om_r2"}
    flushed = build_merged_input({}, "x", "om_h", "oc_1", None, [], thread=rec["thread"])
    assert flushed["root_id"] == "om_r2" and "thread_id" not in flushed


def test_router_prompt_renders_previous_assistant_reply():
    from runtime.router.catalog import build_router_catalog
    from runtime.router.prompt import build_router_instruction
    from tests.test_router_prompt import _mission_dict

    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    messages = build_router_instruction(
        mission_id="agent_lark_me_mission",
        mission_objective="bot",
        catalog=catalog,
        message_text="Base id: DCE0abc",
        chat_id="oc_1",
        chat_type="p2p",
        pending_turns=[
            {"kind": "fast", "text": "đọc dữ liệu base", "at": "t1",
             "reply": "Bạn cần tôi đọc dữ liệu từ Base nào?"},
            {"kind": "held", "text": "còn nữa", "at": "t2"},
        ],
    )
    text = messages[1].content
    assert "đọc dữ liệu base" in text
    assert "you replied" in text
    assert "Bạn cần tôi đọc dữ liệu từ Base nào?" in text
    # Only fast turns carry a reply.
    assert text.count("you replied:") == 1


# --- flow history ------------------------------------------------------------

def _lark_skill_map():
    from runtime.skills.map_plan import parse_skill_map

    text = (ROOT / "skills/agent-lark/SKILL.md").read_text(encoding="utf-8")
    front = yaml.safe_load(text.split("---")[1])
    return parse_skill_map(front, "agent-lark")


def test_every_agent_lark_flow_node_gets_history():
    skill_map = _lark_skill_map()
    assert skill_map is not None
    assert skill_map.route_history_tokens and skill_map.route_history_tokens > 0
    for node in skill_map.nodes:
        if node.id == "route":
            continue
        assert isinstance(node.history_tokens, int), node.id
        assert 0 < node.history_tokens <= 4096, node.id


# --- identity enrichment -----------------------------------------------------

def test_sync_stores_profile_sent_by_frame(client, monkeypatch):
    import app.routers.lark as lark_router

    monkeypatch.setattr(
        lark_router, "_user_service_get_by_identity",
        lambda p, e: {"id": "u-1", "email": "lark-ou_e@lark.local"},
    )
    stored = {}

    def fake_update(user_id, name, email):
        stored.update(user_id=user_id, name=name, email=email)
        return {"id": user_id, "email": "lark-ou_e@lark.local",
                "display_name": name, "contact_email": email}

    monkeypatch.setattr(lark_router, "_user_service_update_profile", fake_update)
    resp = client.post("/lark/users/sync", json={
        "provider": "lark", "external_id": "ou_e",
        "display_name": "Trần  Đức", "contact_email": "Duc@Corp.VN",
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["display_name"] == "Trần Đức"
    assert body["contact_email"] == "duc@corp.vn"
    assert stored == {"user_id": "u-1", "name": "Trần Đức", "email": "duc@corp.vn"}


def test_sync_unchanged_profile_is_not_rewritten(client, monkeypatch):
    import app.routers.lark as lark_router

    monkeypatch.setattr(
        lark_router, "_user_service_get_by_identity",
        lambda p, e: {"id": "u-1", "email": "a@b.c", "display_name": "Trần Đức"},
    )
    monkeypatch.setattr(
        lark_router, "_user_service_update_profile",
        lambda *a: (_ for _ in ()).throw(AssertionError("must not store")),
    )
    resp = client.post("/lark/users/sync", json={
        "provider": "lark", "external_id": "ou_e", "display_name": "Trần Đức",
    })
    assert resp.json()["display_name"] == "Trần Đức"


def test_sync_without_profile_keeps_old_response(client, monkeypatch):
    import app.routers.lark as lark_router

    monkeypatch.setattr(
        lark_router, "_user_service_get_by_identity",
        lambda p, e: {"id": "u-1", "email": "a@b.c"},
    )
    monkeypatch.setattr(
        lark_router, "_user_service_update_profile",
        lambda *a: (_ for _ in ()).throw(AssertionError("must not store")),
    )
    resp = client.post("/lark/users/sync", json={"provider": "lark", "external_id": "ou_s"})
    assert resp.json() == {"user_id": "u-1", "email": "a@b.c", "created": False}


def test_frame_contact_lookup_maps_fields(monkeypatch):
    captured = {}

    def fake_get(url, headers, timeout):
        captured["url"] = url
        return 200, {"code": 0, "data": {"user": {
            "name": "Trần Đức", "en_name": "Duc", "email": "p@x.vn",
            "enterprise_email": "duc@corp.vn"}}}

    monkeypatch.setattr(lark_platform, "fetch_lark_contact", _REAL_FETCH_CONTACT)
    monkeypatch.setattr(lark_platform, "_tenant_access_token", lambda *a: "t")
    monkeypatch.setattr(lark_platform, "_get_json", fake_get)
    assert lark_platform.fetch_lark_contact("a", "s", open_id="ou_1") == {
        "name": "Trần Đức", "email": "duc@corp.vn",
    }
    assert captured["url"].endswith("/open-apis/contact/v3/users/ou_1?user_id_type=open_id")


def test_frame_contact_scope_missing_warns_once_and_degrades(monkeypatch, caplog):
    calls = []

    def denied(*a, **k):
        calls.append(k)
        raise lark_platform.PlatformError(
            "contact -> HTTP 400: {'code': 99991672, 'msg': 'Access denied'}"
        )

    monkeypatch.setattr(lark_platform, "fetch_lark_contact", _REAL_FETCH_CONTACT)
    monkeypatch.setattr(lark_platform, "_tenant_access_token", lambda *a: "t")
    monkeypatch.setattr(lark_platform, "_get_json", denied)
    state = _state()
    caplog.set_level(logging.WARNING, logger="services.lark_frame.webhook")
    assert state.sender_profile("ou_1") == {}
    assert state.sender_profile("ou_1") == {}  # cached failure, no retry
    assert len(calls) == 1
    warnings = [r.getMessage() for r in caplog.records if "contact lookup refused" in r.getMessage()]
    assert len(warnings) == 1
    assert "contact:user.base:readonly" in warnings[0]
    assert "contact:user.email:readonly" in warnings[0]


def test_frame_sends_profile_with_sync(monkeypatch):
    seen = {}
    monkeypatch.setattr(
        lark_platform, "fetch_lark_contact",
        lambda *a, **k: {"name": "Trần Đức", "email": "duc@corp.vn"},
    )
    monkeypatch.setattr(
        lark_platform, "sync_user",
        lambda *a, **k: seen.update(k) or {"user_id": "u-1"},
    )
    monkeypatch.setattr(
        lark_platform, "route_via_router", lambda *a, **k: (200, {"action": "hold"})
    )
    handle_routed_message(_state(), _msg(), RouteDecision(action="route", reason="dm"))
    assert seen["display_name"] == "Trần Đức"
    assert seen["contact_email"] == "duc@corp.vn"


def test_identity_line_readable_and_fallback():
    from runtime.user_identity import render_identity_line

    line = render_identity_line("9b99", {
        "display_name": "Trần\nĐức", "contact_email": "duc@corp.vn", "role": "user",
        "identities": [
            {"provider": "lark", "external_id": "ou_5e"},
            {"provider": "lark", "external_id": "union:on_f2"},
        ],
    })
    assert line.startswith("Current user: Trần Đức (")
    assert "email: duc@corp.vn" in line and "role: user" in line
    assert "Lark open_id: ou_5e" in line and "union:" not in line
    assert "user_id: 9b99" in line
    assert render_identity_line("9b99", None) == (
        "Current user: 9b99 (the authenticated user talking to you)."
    )


def test_identity_lookup_skipped_without_service_key():
    from runtime.user_identity import identity_line

    # conftest neutralizes USER_SERVICE_API_KEY — no HTTP attempted.
    assert identity_line("u-x") == "Current user: u-x (the authenticated user talking to you)."
