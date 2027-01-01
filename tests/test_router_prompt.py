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
from runtime.router import initial_state
from runtime.router.prompt import (
    render_router_history,
    select_decision_tool_spec,
)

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


def test_router_config_rejects_bad_history_budget():
    with pytest.raises(ValueError):
        RouterHarness(enabled=True, history_turns=-1)
    with pytest.raises(ValueError):
        RouterHarness(enabled=True, prompt_tokens=512, history_tokens=512)


