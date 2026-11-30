"""Fast router frame integration — handle_routed_message branches (§7.2).

Local only (NOT pushed, per the no-test-push rule). A live HTTP frame
server (same pattern as tests/test_lark_frame.py) with platform calls
mocked; ``route_via_router`` is controlled per test. Requests are
signed with the test encrypt key (verify_signature fails closed
without one — see the pre-existing test_lark_frame 401 failures).
"""

import hashlib
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from services.lark_frame.platform import PlatformError
from services.lark_frame.routing import ROUTER_ERROR_TEXT, SeenSet
from services.lark_frame.webhook import FrameConfig, FrameState, make_handler

BOT = "ou_bot"
ENCRYPT_KEY = "ek_test"


def _signed_headers(body: bytes) -> dict:
    ts = str(int(time.time()))
    nonce = "n1"
    signature = hashlib.sha256(
        (ts + nonce + ENCRYPT_KEY).encode("utf-8") + body
    ).hexdigest()
    return {
        "X-Lark-Request-Timestamp": ts,
        "X-Lark-Request-Nonce": nonce,
        "X-Lark-Signature": signature,
    }


@pytest.fixture
def server(monkeypatch):
    calls = {"sync": [], "route": [], "enqueue": [], "send": []}
    router_response = {"status": 200, "body": {"action": "execute", "execution_id": "exec_1"}}

    def fake_sync_user(*a, **k):
        calls["sync"].append(a)
        return {"user_id": "u-1", "email": "lark-ou_1@lark.local", "created": True}

    def fake_route(*a, **k):
        calls["route"].append(k)
        if isinstance(router_response.get("raise"), Exception):
            raise router_response["raise"]
        return router_response["status"], router_response["body"]

    def fake_enqueue(*a, **k):
        calls["enqueue"].append(k)
        return {"execution_id": "exec_fallback"}

    def fake_send(*a, **k):
        calls["send"].append((a, k))
        return router_response.get("send_ok", True)

    monkeypatch.setattr("services.lark_frame.platform.sync_user", fake_sync_user)
    monkeypatch.setattr("services.lark_frame.platform.route_via_router", fake_route)
    monkeypatch.setattr("services.lark_frame.platform.enqueue", fake_enqueue)
    monkeypatch.setattr("services.lark_frame.platform.send_lark_text", fake_send)
    state = FrameState(
        FrameConfig(
            app_id="cli_smoke",
            app_secret="s",
            verification_token="vt",
            encrypt_key=ENCRYPT_KEY,
            platform_base_url="http://127.0.0.1:9",
            platform_api_key="k",
            allowlist={"ou_1"},
            bot_open_id=BOT,
            host="127.0.0.1",
            port=0,
        )
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    port = httpd.server_address[1]
    yield port, state, calls, router_response
    httpd.shutdown()


def _req(port, method, path, body=None, headers=None):
    raw = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=raw,
        headers={
            "Content-Type": "application/json",
            **(_signed_headers(raw) if raw else {}),
            **(headers or {}),
        },
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def _event(message_id="om_1", text="ping"):
    return {
        "type": "event_callback",
        "header": {
            "event_id": "e1",
            "event_type": "im.message.receive_v1",
            "app_id": "cli_smoke",
            "token": "vt",
        },
        "event": {
            "sender": {
                "sender_type": "user",
                "sender_id": {"open_id": "ou_1", "user_id": "u_1", "union_id": "on_1"},
            },
            "message": {
                "message_id": message_id,
                "chat_id": "oc_dm",
                "chat_type": "p2p",
                "message_type": "text",
                "content": json.dumps({"text": text}),
                "root_id": "",
                "mentions": [],
            },
        },
    }


def test_router_fast_answer_sends_reply_no_enqueue(server):
    port, state, calls, router_response = server
    router_response["body"] = {"action": "fast_answer", "reply": "Chào bạn!"}
    status, _ = _req(port, "POST", "/lark/events", _event())
    assert status == 200
    assert len(calls["route"]) == 1
    assert calls["enqueue"] == []
    assert len(calls["send"]) == 1
    assert calls["send"][0][1].get("text") == "Chào bạn!" or "Chào bạn!" in str(
        calls["send"][0]
    )
    assert state.seen.contains("om_1")


def test_router_hold_sends_nothing(server):
    port, state, calls, router_response = server
    router_response["body"] = {
        "action": "hold",
        "pending_turns": 2,
        "flush_in_seconds": 20,
    }
    status, _ = _req(port, "POST", "/lark/events", _event())
    assert status == 200
    assert calls["enqueue"] == [] and calls["send"] == []
    assert state.seen.contains("om_1")


def test_router_execute_no_send_no_enqueue(server):
    port, state, calls, router_response = server
    status, _ = _req(port, "POST", "/lark/events", _event())
    assert status == 200
    assert calls["enqueue"] == [] and calls["send"] == []
    assert state.seen.contains("om_1")


def test_router_422_sends_notice_no_enqueue(server):
    port, state, calls, router_response = server
    router_response["status"] = 422
    router_response["body"] = {"detail": "Invalid execution input: ['x']"}
    status, _ = _req(port, "POST", "/lark/events", _event())
    assert status == 200
    assert calls["enqueue"] == []
    assert len(calls["send"]) == 1
    assert ROUTER_ERROR_TEXT in str(calls["send"][0])
    assert state.seen.contains("om_1")


def test_router_5xx_falls_back_to_enqueue(server):
    port, state, calls, router_response = server
    router_response["raise"] = PlatformError("router down")
    status, _ = _req(port, "POST", "/lark/events", _event())
    assert status == 200
    assert len(calls["enqueue"]) == 1
    assert state.seen.contains("om_1")


def test_router_5xx_with_exec_marker_skips_enqueue(server, monkeypatch):
    port, state, calls, router_response = server
    router_response["raise"] = PlatformError("router down")
    monkeypatch.setattr(state.seen, "contains_key", lambda key: True)
    status, _ = _req(port, "POST", "/lark/events", _event())
    assert status == 200
    assert calls["enqueue"] == []
    assert state.seen.contains("om_1")


def test_router_fast_answer_send_failure_returns_500_and_retries(server):
    port, state, calls, router_response = server
    router_response["body"] = {"action": "fast_answer", "reply": "Chào bạn!"}
    router_response["send_ok"] = False
    status, _ = _req(port, "POST", "/lark/events", _event())
    assert status == 500
    assert not state.seen.contains("om_1")
    # Lark retries: the turn is routed again (not deduped away).
    router_response["send_ok"] = True
    status, _ = _req(port, "POST", "/lark/events", _event())
    assert status == 200
    assert len(calls["route"]) == 2


def test_router_unknown_action_falls_back_to_enqueue(server):
    port, state, calls, router_response = server
    router_response["body"] = {"action": "teleport"}
    status, _ = _req(port, "POST", "/lark/events", _event())
    assert status == 200
    assert len(calls["enqueue"]) == 1


# --- SeenSet.contains_key (§7.3) ---


class _FakeRedis:
    def __init__(self, keys):
        self.keys = keys

    def exists(self, *keys):
        return sum(1 for key in keys if key in self.keys)


def test_seen_set_contains_key_reads_broker_key():
    """#2: the router marker lives in the broker DB (DB 0), not the frame's."""
    seen = SeenSet()
    assert seen.contains_key("router:exec:om_1") is False
    seen._broker = _FakeRedis({"router:exec:om_1"})
    assert seen.contains_key("router:exec:om_1") is True
    assert seen.contains_key("router:exec:om_other") is False


def test_seen_set_router_marker_ignores_frame_db():
    """#2 regression: a marker in the frame's own DB (DB 2) must NOT
    satisfy the router check — that was the double-processing bug."""
    seen = SeenSet()
    seen._redis = _FakeRedis({"router:exec:om_1"})
    seen._broker = _FakeRedis(set())
    assert seen.contains_key("router:exec:om_1") is False
    seen._broker = _FakeRedis({"router:exec:om_1"})
    assert seen.contains_key("router:exec:om_1") is True


def test_seen_set_broker_url_derives_db0():
    from services.lark_frame.routing import _broker_url

    assert _broker_url("redis://redis:6379/2", None) == "redis://redis:6379/0"
    assert (
        _broker_url("redis://redis:6379/2", "redis://other:6379/0")
        == "redis://other:6379/0"
    )
    assert _broker_url(None, None) is None
    assert _broker_url("redis://redis:6379", None) == "redis://redis:6379"


def test_seen_set_contains_key_redis_down_is_false():
    seen = SeenSet()

    class _DownRedis:
        def exists(self, *keys):
            raise ConnectionError("down")

    seen._broker = _DownRedis()
    assert seen.contains_key("router:exec:om_1") is False
