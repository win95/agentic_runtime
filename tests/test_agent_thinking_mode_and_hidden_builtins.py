"""Agent thinking mode (auto | always | first_turn | off) and the per-agent
hidden deepagents built-ins.

No network, no LLM: request payloads are inspected, the one wire test
uses an httpx MockTransport, and the built-in visibility test uses a
fake chat model that records the tools it was bound with.
"""

from __future__ import annotations

import json

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool as langchain_tool
from pydantic import Field

from app.config import Settings
from runtime import deep_agent as deep_agent_module
from runtime.agents.base import BaseAgent
from runtime.agents.lark import LarkAgent
from runtime.agents.registry import resolve_agent
from runtime.context_budget import AUTO_THINKING_MAX_TOKENS, OUTPUT_RESERVE_TOKENS
from runtime.harness.schema import MissionHarness
from runtime.llm_factory import (
    build_chat_model,
    thinking_for_role,
    thinking_policy_for_role,
)

BUILTINS = {"ls", "read_file", "write_file", "edit_file", "delete", "glob", "grep", "task"}


def _cfg(**overrides) -> Settings:
    base = {
        "llm_provider": "cloudflare",
        "cloudflare_account_id": "acct",
        "cloudflare_api_token": "token",
        "llm_model": "@cf/google/gemma-4-26b-a4b-it",
    }
    return Settings(_env_file=None, **{**base, **overrides})


def _first_call():
    return [HumanMessage(content="hi")]


def _in_tool_loop():
    return [
        HumanMessage(content="hi"),
        AIMessage(
            content="",
            tool_calls=[{"name": "t", "args": {}, "id": "call_1", "type": "tool_call"}],
        ),
        ToolMessage(content="result", tool_call_id="call_1"),
    ]


def _thinking(model, messages):
    payload = model._get_request_payload(messages)
    return payload["extra_body"]["chat_template_kwargs"]["enable_thinking"]


# -- settings ---------------------------------------------------------


def test_default_mode_is_auto():
    assert _cfg().agent_llm_thinking_mode == "auto"


def test_mode_reads_the_env_and_rejects_unknown_values(monkeypatch):
    monkeypatch.setenv("AGENT_LLM_THINKING_MODE", "off")
    assert Settings(_env_file=None).agent_llm_thinking_mode == "off"
    monkeypatch.setenv("AGENT_LLM_THINKING_MODE", "sometimes")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


@pytest.mark.parametrize(
    ("role", "overrides", "policy"),
    [
        ("router", {"agent_llm_thinking_mode": "always", "llm_enable_thinking": True}, "off"),
        ("agent", {}, "auto"),
        ("agent", {"agent_llm_thinking_mode": "always"}, "always"),
        ("agent", {"agent_llm_thinking_mode": "first_turn"}, "first_turn"),
        ("agent", {"agent_llm_thinking_mode": "off"}, "off"),
        # The older on/off switch still wins over the mode.
        ("agent", {"agent_llm_enable_thinking": False}, "off"),
        ("default", {}, "off"),
        ("default", {"llm_enable_thinking": True}, "always"),
        # The agent mode does not leak into other roles.
        ("default", {"agent_llm_thinking_mode": "always"}, "off"),
    ],
)
def test_policy_per_role(role, overrides, policy):
    assert thinking_policy_for_role(_cfg(**overrides), role) == policy
    assert thinking_for_role(_cfg(**overrides), role) is (policy != "off")


# -- the request payload ----------------------------------------------


def test_first_turn_thinks_before_tools_and_not_after():
    model = build_chat_model(_cfg(agent_llm_thinking_mode="first_turn"), role="agent")
    assert _thinking(model, _first_call()) is True
    assert _thinking(model, _in_tool_loop()) is False


def test_first_turn_is_stateless_so_every_run_starts_with_thinking_on():
    model = build_chat_model(_cfg(agent_llm_thinking_mode="first_turn"), role="agent")
    seq = [_first_call(), _in_tool_loop(), _in_tool_loop(), _first_call()]
    assert [_thinking(model, m) for m in seq] == [True, False, False, True]
    # The static switch the model was built with is never mutated.
    assert model.extra_body["chat_template_kwargs"]["enable_thinking"] is True


def test_always_keeps_thinking_inside_the_tool_loop():
    model = build_chat_model(_cfg(agent_llm_thinking_mode="always"), role="agent")
    assert _thinking(model, _first_call()) is True
    assert _thinking(model, _in_tool_loop()) is True


def test_auto_keeps_thinking_inside_the_tool_loop_and_caps_output():
    model = build_chat_model(_cfg(), role="agent")
    assert model.thinking_policy == "auto"
    assert _thinking(model, _first_call()) is True
    assert _thinking(model, _in_tool_loop()) is True
    payload = model._get_request_payload(_in_tool_loop())
    cap = payload.get("max_completion_tokens") or payload.get("max_tokens")
    assert cap == AUTO_THINKING_MAX_TOKENS
    # always still uses the full reserve; an explicit max_tokens wins.
    always = build_chat_model(_cfg(agent_llm_thinking_mode="always"), role="agent")
    ap = always._get_request_payload(_first_call())
    assert (ap.get("max_completion_tokens") or ap.get("max_tokens")) == OUTPUT_RESERVE_TOKENS
    capped = build_chat_model(_cfg(), role="agent", max_tokens=256)
    cp = capped._get_request_payload(_first_call())
    assert (cp.get("max_completion_tokens") or cp.get("max_tokens")) == 256


def test_off_is_sent_explicitly_on_every_agent_call():
    model = build_chat_model(_cfg(agent_llm_thinking_mode="off"), role="agent")
    assert _thinking(model, _first_call()) is False
    assert _thinking(model, _in_tool_loop()) is False


def test_router_never_thinks_in_any_turn():
    cfg = _cfg(agent_llm_thinking_mode="always", llm_enable_thinking=True)
    model = build_chat_model(cfg, max_tokens=256, role="router")
    assert _thinking(model, _first_call()) is False
    assert _thinking(model, _in_tool_loop()) is False


def test_other_roles_keep_the_global_flag_in_every_turn():
    on = build_chat_model(_cfg(llm_enable_thinking=True))
    assert _thinking(on, _in_tool_loop()) is True
    off = build_chat_model(_cfg())
    assert _thinking(off, _first_call()) is False


def test_turn_two_reaches_the_wire_with_thinking_off():
    import httpx
    import openai

    bodies: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    model = build_chat_model(
        _cfg(agent_llm_thinking_mode="first_turn"), role="agent"
    )
    model.root_client = None
    client = openai.OpenAI(
        base_url="https://example.invalid/v1",
        api_key="t",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    model.client = client.chat.completions
    model.invoke(_first_call())
    model.invoke(_in_tool_loop())
    assert [b["chat_template_kwargs"] for b in bodies] == [
        {"enable_thinking": True},
        {"enable_thinking": False},
    ]



def test_default_auto_reaches_the_wire_on_later_turns():
    import httpx
    import openai

    bodies: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 0,
                "model": "m",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    model = build_chat_model(_cfg(), role="agent")
    model.root_client = None
    client = openai.OpenAI(
        base_url="https://example.invalid/v1",
        api_key="t",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    model.client = client.chat.completions
    model.invoke(_first_call())
    model.invoke(_in_tool_loop())
    assert [b["chat_template_kwargs"] for b in bodies] == [
        {"enable_thinking": True},
        {"enable_thinking": True},
    ]
    for b in bodies:
        assert (b.get("max_completion_tokens") or b.get("max_tokens")) == AUTO_THINKING_MAX_TOKENS


# -- hidden built-ins -------------------------------------------------


def test_lark_hides_exactly_the_eight_builtins_and_others_hide_none():
    assert LarkAgent.hidden_builtin_tools == BUILTINS
    assert BaseAgent.hidden_builtin_tools == frozenset()
    assert resolve_agent("some_other_agent", {}, None).hidden_builtin_tools == frozenset()
    lark = resolve_agent("agent_lark_me", {}, None)
    assert isinstance(lark, LarkAgent)


def test_exclusion_follows_the_agent_unless_the_mission_denies_all():
    harness = MissionHarness()
    lark = resolve_agent("agent_lark_me", {}, None)
    mw = deep_agent_module.builtin_tools_exclusion(
        "agent_lark_me_mission", harness=harness, agent=lark
    )
    assert mw is not None and set(mw._excluded) == BUILTINS
    # An agent that hides nothing (and no mission deny) gets no middleware.
    other = resolve_agent("some_other_agent", {}, None)
    assert (
        deep_agent_module.builtin_tools_exclusion("m", harness=harness, agent=other)
        is None
    )
    assert deep_agent_module.builtin_tools_exclusion("m", harness=harness) is None
    # A mission-level deny still hides all 9, whatever the agent says.
    denying = MissionHarness(
        builtin_tools={"deny": True, "deny_message_template": "{tool_name} is not available"}
    )
    all_mw = deep_agent_module.builtin_tools_exclusion(
        "m", harness=denying, agent=other
    )
    assert set(all_mw._excluded) == deep_agent_module.BUILTIN_TOOL_NAMES


class _ToolRecordingModel(GenericFakeChatModel):
    seen_tools: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.seen_tools.append([getattr(t, "name", None) or str(t) for t in tools])
        return self


@langchain_tool
def _dummy_lark_tool() -> str:
    """Stand-in for a lark_* tool."""
    return "ok"


def _bound_tool_names(monkeypatch, middleware):
    model = _ToolRecordingModel(messages=iter([AIMessage(content="done")] * 8))
    monkeypatch.setattr(deep_agent_module, "get_chat_model", lambda: model)
    agent = deep_agent_module.build_deep_agent(
        [_dummy_lark_tool], system_prompt="test prompt", middleware=middleware
    )
    agent.invoke({"messages": [{"role": "user", "content": "hi"}]})
    assert model.seen_tools, "model was never called with tools"
    return model.seen_tools[0]


def test_lark_model_sees_only_its_tools_while_other_agents_keep_builtins(monkeypatch):
    harness = MissionHarness()
    lark = resolve_agent("agent_lark_me", {}, None)
    lark_mw = deep_agent_module.builtin_tools_exclusion(
        "agent_lark_me_mission", harness=harness, agent=lark
    )
    assert _bound_tool_names(monkeypatch, [lark_mw]) == ["_dummy_lark_tool"]

    other_mw = deep_agent_module.builtin_tools_exclusion(
        "m", harness=harness, agent=resolve_agent("other", {}, None)
    )
    assert other_mw is None
    other_tools = _bound_tool_names(monkeypatch, None)
    assert "_dummy_lark_tool" in other_tools
    assert BUILTINS <= set(other_tools)
