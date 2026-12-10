"""Worker failure notifier (D-LARK-16) — one short Lark message on FAILED."""

from runtime.integrations import lark_client, lark_notify


def test_notify_sends_reply_in_thread(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(
        lark_client,
        "reply_message",
        lambda **kw: calls.update(kw) or {"message_id": "om_n"},
    )
    lark_notify.notify_lark_execution_failed(
        mission_id="agent_lark_me_mission",
        execution_input={
            "chat_id": "oc_1",
            "message_id": "om_in",
            "root_id": "om_root",
        },
        status="FAILED",
        lark_failure_notice=True,
    )
    # The asker's own message is the reply target (reply_in_thread keeps
    # the notice in the thread that message is in).
    assert calls["message_id"] == "om_in"
    assert calls["reply_in_thread"] is True
    assert "lỗi" in calls["text"]


def test_notify_falls_back_to_root_without_message_id(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(
        lark_client,
        "reply_message",
        lambda **kw: calls.update(kw) or {"message_id": "om_n"},
    )
    lark_notify.notify_lark_execution_failed(
        mission_id="agent_lark_me_mission",
        execution_input={"chat_id": "oc_1", "root_id": "om_root"},
        status="FAILED",
        lark_failure_notice=True,
    )
    assert calls["message_id"] == "om_root"


def test_notify_falls_back_to_send_without_thread(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(
        lark_client,
        "send_message",
        lambda **kw: calls.update(kw) or {"message_id": "om_n"},
    )
    lark_notify.notify_lark_execution_failed(
        mission_id="agent_lark_me_mission",
        execution_input={"chat_id": "oc_1"},
        status="FAILED",
        lark_failure_notice=True,
    )
    assert calls["receive_id"] == "oc_1"


def test_notify_ignores_other_missions_and_statuses(monkeypatch):
    called = []
    monkeypatch.setattr(
        lark_client, "send_message", lambda **kw: called.append(kw)
    )
    monkeypatch.setattr(
        lark_client, "reply_message", lambda **kw: called.append(kw)
    )
    lark_notify.notify_lark_execution_failed(
        mission_id="hotel_reception",
        execution_input={"chat_id": "oc_1"},
        status="FAILED",
    )
    lark_notify.notify_lark_execution_failed(
        mission_id="agent_lark_me_mission",
        execution_input={"chat_id": "oc_1"},
        status="SUCCEEDED",
    )
    lark_notify.notify_lark_execution_failed(
        mission_id="agent_lark_me_mission",
        execution_input={"chat_id": "oc_1"},
        status="CANCELLED",
    )
    assert called == []


def test_notify_never_raises(monkeypatch):
    def boom(**kw):
        raise RuntimeError("lark down")

    monkeypatch.setattr(lark_client, "send_message", boom)
    # Must not raise even when the client raises.
    lark_notify.notify_lark_execution_failed(
        mission_id="agent_lark_me_mission",
        execution_input={"chat_id": "oc_1"},
        status="FAILED",
    )


def test_notify_skips_system_initiated_active_rounds(monkeypatch):
    """A failed mission-runtime round is not a user message: no notice,
    even though the round input carries the chat_id as context."""
    called = []
    monkeypatch.setattr(lark_client, "send_message", lambda **kw: called.append(kw))
    monkeypatch.setattr(lark_client, "reply_message", lambda **kw: called.append(kw))
    lark_notify.notify_lark_execution_failed(
        mission_id="agent_lark_me_mission",
        execution_input={
            "mode": "active_round",
            "target_todo_id": 47,
            "chat_id": "oc_1",
            "message_id": "om_in",
        },
        status="FAILED",
        lark_failure_notice=True,
    )
    assert called == []


def test_notify_still_sends_for_regular_turn_with_mode_field(monkeypatch):
    calls: dict = {}
    monkeypatch.setattr(
        lark_client, "reply_message", lambda **kw: calls.update(kw) or {"message_id": "om_n"}
    )
    lark_notify.notify_lark_execution_failed(
        mission_id="agent_lark_me_mission",
        execution_input={"mode": "chat", "chat_id": "oc_1", "message_id": "om_in"},
        status="FAILED",
        lark_failure_notice=True,
    )
    assert calls["message_id"] == "om_in"
