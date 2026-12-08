"""Local-only tests for the direct-Anthropic provider path (2026-12-08).

NOT pushed (tran's rule: no test files in pushes). Covers
``effective_llm_provider`` (per-agent override), the anthropic branch
of ``build_chat_model`` (Haiku 5.5: no temperature/top_p/top_k on the
wire, effort="low", full output reserve, no chat_template_kwargs),
the ``ANTHROPIC_API_KEY`` fail-closed config check, the unknown-
provider raise, and the automatic prompt-caching kwarg injected by
``_SystemFirstChatAnthropic``. No network: the parent ``_generate`` /
``_stream`` are patched to capture the call, and the wire payload is
inspected via ``_get_request_payload`` (pure local construction).
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

# _SystemFirstChatAnthropic is a LAZY factory (like _SystemFirstChatBedrock):
# __new__ returns a _Merged(ChatAnthropic) instance, so isinstance(x,
# _SystemFirstChatAnthropic) is False by construction. Assert against
# ChatAnthropic + the _Merged subclass name instead.
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from app.config import Settings
from runtime.context_budget import OUTPUT_RESERVE_TOKENS
from runtime.llm_factory import (
    ANTHROPIC_CACHE_CONTROL,
    build_chat_model,
    effective_llm_provider,
    missing_llm_config,
)


def _assert_merged_anthropic(model):
    assert isinstance(model, ChatAnthropic)
    assert type(model).__name__ == "_Merged"


def _cfg(**overrides):
    base = dict(
        llm_provider="anthropic",
        anthropic_api_key="test-key",
        llm_model="claude-haiku-5-5",
        llm_temperature=0.2,
    )
    base.update(overrides)
    return Settings(**base)


def _result(text="ok"):
    return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])


# --- effective provider ------------------------------------------------


def test_effective_provider_defaults_to_global():
    cfg = _cfg(agent_llm_provider="")
    assert effective_llm_provider(cfg) == "anthropic"


def test_effective_provider_openai_label_maps_to_global():
    # Seed YAMLs use "openai" for "the global OpenAI-compatible
    # provider" — it never selects a real provider named openai.
    cfg = _cfg(llm_provider="cloudflare", agent_llm_provider="openai")
    assert effective_llm_provider(cfg) == "cloudflare"


def test_effective_provider_override_wins():
    cfg = _cfg(llm_provider="cloudflare", agent_llm_provider="anthropic")
    assert effective_llm_provider(cfg) == "anthropic"


def test_effective_provider_override_is_case_insensitive():
    cfg = _cfg(agent_llm_provider="  Anthropic ")
    assert effective_llm_provider(cfg) == "anthropic"


# --- config checks ------------------------------------------------------


def test_missing_anthropic_key_is_reported():
    cfg = _cfg(anthropic_api_key="")
    assert missing_llm_config(cfg) == ["ANTHROPIC_API_KEY"]


def test_missing_anthropic_model_is_reported():
    cfg = _cfg(llm_model="")
    assert missing_llm_config(cfg) == ["LLM_MODEL"]


def test_anthropic_config_complete_when_key_and_model_set():
    assert missing_llm_config(_cfg()) == []


def test_build_chat_model_fails_closed_without_key():
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        build_chat_model(_cfg(anthropic_api_key=""))


def test_unknown_provider_raises_instead_of_silent_fallback():
    cfg = _cfg(agent_llm_provider="mystery-provider")
    with pytest.raises(ValueError, match="Unknown LLM provider"):
        build_chat_model(cfg)


# --- Haiku 5.5 wiring ----------------------------------------------------


def test_build_chat_model_returns_anthropic_model():
    model = build_chat_model(_cfg())
    _assert_merged_anthropic(model)
    assert model.model == "claude-haiku-5-5"


def test_haiku_55_sends_no_temperature_top_p_top_k():
    # Model card: omit all three. The library only auto-strips them
    # for claude-fable-5*, so the factory leaves them None and the
    # payload builder drops None values before the API call.
    model = build_chat_model(_cfg())
    assert model.temperature is None
    assert model.top_p is None
    assert model.top_k is None
    payload = model._get_request_payload(
        [SystemMessage(content="sys"), HumanMessage(content="hi")]
    )
    assert "temperature" not in payload
    assert "top_p" not in payload
    assert "top_k" not in payload


def test_haiku_55_effort_low_and_no_thinking_param():
    model = build_chat_model(_cfg())
    assert model.reasoning_effort == "low"
    payload = model._get_request_payload(
        [SystemMessage(content="sys"), HumanMessage(content="hi")]
    )
    assert payload["output_config"] == {"effort": "low"}
    assert "thinking" not in payload


def test_haiku_55_uses_full_output_reserve_not_thinking_cap():
    # The 2,048 AUTO_THINKING cap bounds Gemma thinking tokens; on
    # Claude thinking is governed by effort, so the full reserve
    # applies even for role="agent" with policy "auto".
    model = build_chat_model(_cfg(), role="agent")
    assert model.max_tokens == OUTPUT_RESERVE_TOKENS


def test_haiku_55_sends_no_chat_template_kwargs():
    model = build_chat_model(_cfg())
    assert "chat_template_kwargs" not in (model.model_kwargs or {})


def test_other_claude_model_keeps_temperature_and_no_effort():
    model = build_chat_model(_cfg(llm_model="claude-sonnet-4-5"))
    assert model.temperature == 0.2
    assert model.reasoning_effort is None


def test_per_agent_override_selects_anthropic_under_global_cloudflare():
    cfg = Settings(
        llm_provider="cloudflare",
        cloudflare_account_id="acc",
        cloudflare_api_token="tok",
        anthropic_api_key="test-key",
        llm_model="claude-haiku-5-5",
        agent_llm_provider="anthropic",
    )
    model = build_chat_model(cfg)
    _assert_merged_anthropic(model)


def test_openai_label_override_stays_on_global_provider():
    from runtime.llm_factory import _SystemFirstChatOpenAI

    cfg = Settings(
        llm_provider="cloudflare",
        cloudflare_account_id="acc",
        cloudflare_api_token="tok",
        llm_model="@cf/google/gemma-4-26b-a4b-it",
        agent_llm_provider="openai",
    )
    model = build_chat_model(cfg)
    assert isinstance(model, _SystemFirstChatOpenAI)


# --- automatic prompt caching --------------------------------------------


def test_cache_control_kwarg_reaches_top_level_payload():
    model = build_chat_model(_cfg())
    payload = model._get_request_payload(
        [SystemMessage(content="sys"), HumanMessage(content="hi")],
        cache_control=ANTHROPIC_CACHE_CONTROL,
    )
    assert payload["cache_control"] == {"type": "ephemeral"}


def test_generate_injects_cache_control_and_merges_systems():
    model = build_chat_model(_cfg())
    msgs = [
        SystemMessage(content="sys"),
        HumanMessage(content="hi"),
        SystemMessage(content="ctx"),
    ]
    seen = {}

    def fake_generate(self, messages, stop=None, run_manager=None, **kwargs):
        seen["messages"] = messages
        seen["kwargs"] = kwargs
        return _result()

    with patch(
        "langchain_anthropic.ChatAnthropic._generate", fake_generate
    ):
        out = model.invoke(msgs)
    assert out.content == "ok"
    assert seen["kwargs"].get("cache_control") == {"type": "ephemeral"}
    assert [m.type for m in seen["messages"]] == ["system", "human"]
    assert seen["messages"][0].content == "sys\n\nctx"


def test_stream_injects_cache_control_and_merges_systems():
    model = build_chat_model(_cfg())
    msgs = [
        SystemMessage(content="sys"),
        HumanMessage(content="hi"),
        SystemMessage(content="ctx"),
    ]
    seen = {}

    def fake_stream(self, *args, **kwargs):
        seen["messages"] = args[0] if args else kwargs.get("messages")
        seen["kwargs"] = kwargs
        yield ChatGenerationChunk(message=AIMessageChunk(content="ok"))

    with patch("langchain_anthropic.ChatAnthropic._stream", fake_stream):
        list(model.stream(msgs))
    assert seen["kwargs"].get("cache_control") == {"type": "ephemeral"}
    assert [m.type for m in seen["messages"]] == ["system", "human"]
    assert seen["messages"][0].content == "sys\n\nctx"
