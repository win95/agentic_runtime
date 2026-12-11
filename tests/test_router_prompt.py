"""Compact router prompt (AR-21): schema, catalog, history budget, size.

No LLM, no DB, no Redis: the model is a recording stub
(``RouterDeps.invoke_model``) and history is monkeypatched.
"""

from __future__ import annotations

import json
import pathlib

import pytest
import yaml
from langchain_core.messages import AIMessage

from runtime.context_budget import estimate_tokens
from runtime.harness.schema import RouterHarness
from runtime.router import RouterDeps, initial_state
from runtime.router.catalog import build_router_catalog
from runtime.router.prompt import (
    ROUTER_SYSTEM,
    build_router_instruction,
    parse_router_decision,
    render_router_history,
    select_decision_tool_spec,
)
from runtime.router.understand import understand_node

MISSION_YAML = pathlib.Path("seeds/missions/agent_lark_me_mission.yaml")


def _mission_dict():
    data = yaml.safe_load(MISSION_YAML.read_text(encoding="utf-8"))
    return {
        "mission_id": data["mission_id"],
        "name": data.get("name", ""),
        "version": data.get("version", 1),
        "objective": data.get("objective", ""),
        "input_schema": data.get("input_schema") or {},
        "output_schema": data.get("output_schema") or {},
        "execution": data.get("execution") or {},
        "capabilities": data.get("capabilities") or [],
        "agent_id": (data.get("execution") or {}).get("agent_id"),
    }


def _router_config(**overrides):
    return RouterHarness(**{"enabled": True, **overrides})


def _state(**overrides):
    base = initial_state(
        mission_id="agent_lark_me_mission",
        mission=_mission_dict(),
        router_config=_router_config(),
        session_id="lark-abc123",
        message_text="chào bot",
        chat_id="oc_test",
    )
    base.update(overrides)
    return base


class _EmptyRedis:
    """Pending store with no held turns."""

    def lrange(self, key, start, end):
        return []

    def llen(self, key):
        return 0


def _tool_call_message(**args):
    return AIMessage(
        content="",
        tool_calls=[{"name": "select_decision", "args": args, "id": "call_1", "type": "tool_call"}],
    )


def _recording_invoker(answer):
    calls: list[dict] = []

    def invoker(messages, tool_spec, timeout_seconds):
        calls.append({"messages": messages, "tool_spec": tool_spec})
        return answer

    return invoker, calls


def _history_turn(message: str, summary: str, status: str = "SUCCEEDED") -> dict:
    return {
        "execution_id": f"exec_{abs(hash(message)) % 10**8}",
        "status": status,
        "input": json.dumps(
            {"message": message, "chat_id": "oc_x", "sender_id": {"open_id": "ou_x"}},
            ensure_ascii=False,
        ),
        "summary": summary,
        "error": None,
    }


def test_decision_tool_spec_is_compact():
    spec = select_decision_tool_spec()
    params = spec["function"]["parameters"]
    assert spec["function"]["name"] == "select_decision"
    # Only the decision is required; no intent / missing_info / skill.
    assert params["required"] == ["decision"]
    assert set(params["properties"]) == {"decision", "flow_id", "reply"}
    assert "enum" not in params["properties"]["flow_id"]
    keyed = select_decision_tool_spec(["greeting"], ["task-query", "answer"])
    props = keyed["function"]["parameters"]["properties"]
    assert props["reply_key"]["enum"] == ["greeting", "none"]
    assert props["flow_id"]["enum"] == ["task-query", "answer", "none"]


def test_router_history_is_compact_and_capped():

    turns = [_history_turn(f"tin nhắn {i}", f"trả lời {i}") for i in range(6)]
    block = render_router_history(turns, max_turns=3, max_tokens=300)
    assert "tin nhắn 5" in block and "tin nhắn 3" in block
    assert "tin nhắn 2" not in block  # only the last 3 turns
    assert "ou_x" not in block and "sender_id" not in block  # user words only
    assert "trả lời 5" in block and "succeeded" in block
    failed = render_router_history(
        [_history_turn("lỗi gì", '{"errors": ["429"]}', status="FAILED")], 3, 300
    )
    assert "lỗi gì → failed" in failed and "429" not in failed
    assert render_router_history(turns, max_turns=0, max_tokens=300) == ""
    assert render_router_history(turns, max_turns=3, max_tokens=0) == ""
    tight = render_router_history(turns, max_turns=3, max_tokens=40)
    assert estimate_tokens(tight) <= 40 and "tin nhắn 5" in tight  # oldest dropped first


def test_router_history_budget_comes_from_config(monkeypatch):
    from runtime.router import understand as understand_mod

    turns = [_history_turn(f"câu hỏi số {i}", "ok") for i in range(5)]
    monkeypatch.setattr(understand_mod, "_load_history", lambda deps, state: ({"turns": turns}, ""))
    for history_turns, expect_present, expect_absent in (
        (1, "câu hỏi số 4", "câu hỏi số 3"),
        (0, None, "câu hỏi số 4"),
    ):
        config = _router_config(history_turns=history_turns)
        invoker, calls = _recording_invoker(_tool_call_message(decision="execute", flow_id=None))
        deps = RouterDeps(db=None, redis_client=_EmptyRedis(), invoke_model=invoker)
        understand_node(_state(message_text="cái đó", router_config=config), deps)
        prompt = calls[0]["messages"][1].content
        if expect_present:
            assert expect_present in prompt
        assert expect_absent not in prompt


def test_router_config_rejects_bad_history_budget():
    with pytest.raises(ValueError):
        RouterHarness(enabled=True, history_turns=-1)
    with pytest.raises(ValueError):
        RouterHarness(enabled=True, prompt_tokens=512, history_tokens=512)


def test_canned_reply_hints_not_full_texts():
    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    replies = RouterHarness().canned_replies
    messages = build_router_instruction(
        mission_id="m",
        mission_objective="test",
        catalog=catalog,
        message_text="hi",
        chat_id="oc_test",
        chat_type="p2p",
        reply_keys=sorted(replies),
        canned_replies=replies,
    )
    text = messages[1].content
    assert "- greeting: " in text and "- capabilities: " in text
    assert "{skill_list}" not in text
    # Only the first line of a multi-line canned reply is shown.
    assert replies["capabilities"].strip().splitlines()[-1] not in text


def test_none_sentinel_means_no_flow_and_no_reply_key():
    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    for sentinel in ("none", "null", "None", ""):
        decision, reasons = parse_router_decision(
            _tool_call_message(decision="fast_answer", flow_id=sentinel, reply_key=sentinel),
            catalog,
            reply_keys=["greeting"],
        )
        assert reasons == [] and decision["flow_id"] is None, sentinel
        assert decision["reply_key"] is None
    decision, reasons = parse_router_decision(
        _tool_call_message(decision="execute", flow_id="not-a-flow"), catalog
    )
    assert decision is None and "unknown flow" in reasons[0]


def test_router_prompt_stays_small_for_the_lark_mission():
    """The live mission's router prompt (system + human + tool schema)
    stays at or under ~1k estimated tokens (was ~1.5k)."""

    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    replies = RouterHarness().canned_replies
    turns = [_history_turn("Tôi có task nào quá hạn không? " * 3, "Bạn có 3 task. " * 20)] * 5
    messages = build_router_instruction(
        mission_id="agent_lark_me_mission",
        mission_objective="Làm bot Lark: trả lời người dùng trong DM/group " * 5,
        catalog=catalog,
        message_text="Cái task đầu tiên hạn khi nào?",
        chat_id="oc_test",
        chat_type="p2p",
        reply_keys=sorted(replies),
        canned_replies=replies,
        history_turns=turns,
    )
    spec = select_decision_tool_spec(sorted(replies), [flow["id"] for flow in catalog["flows"]])
    total = (
        estimate_tokens(ROUTER_SYSTEM)
        + estimate_tokens(messages[1].content)
        + estimate_tokens(json.dumps(spec, ensure_ascii=False))
    )
    assert total <= 1000, total
    for flow in catalog["flows"]:
        assert flow["id"] in messages[1].content
