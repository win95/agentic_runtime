"""Per-role reasoning kwargs and the 256k context budget numbers.

No network, no LLM: the chat model is only built and its request
payload inspected (``_get_request_payload``).
"""

from __future__ import annotations

from langchain_core.messages import HumanMessage

from app.config import Settings
from runtime import context_budget as cb
from runtime.context_budget import AUTO_THINKING_MAX_TOKENS
from runtime.llm_factory import build_chat_model, thinking_for_role


def _cfg(**overrides) -> Settings:
    base = {
        "llm_provider": "cloudflare",
        "cloudflare_account_id": "acct",
        "cloudflare_api_token": "token",
        "llm_model": "@cf/google/gemma-4-26b-a4b-it",
    }
    return Settings(_env_file=None, **{**base, **overrides})


def _thinking_in_payload(model) -> object:
    payload = model._get_request_payload([HumanMessage(content="hi")])
    return payload["extra_body"]["chat_template_kwargs"]["enable_thinking"]


def test_router_role_is_always_off_even_if_everything_else_is_on():
    cfg = _cfg(llm_enable_thinking=True, agent_llm_enable_thinking=True)
    assert thinking_for_role(cfg, "router") is False
    assert _thinking_in_payload(build_chat_model(cfg, max_tokens=256, role="router")) is False


def test_agent_role_follows_the_agent_setting_default_on():
    assert _cfg().agent_llm_enable_thinking is True
    assert _thinking_in_payload(build_chat_model(_cfg(), role="agent")) is True
    off = _cfg(agent_llm_enable_thinking=False)
    assert _thinking_in_payload(build_chat_model(off, role="agent")) is False


def test_other_roles_follow_the_global_flag_default_off():
    assert _cfg().llm_enable_thinking is False
    # No role given (flow route classifier, retrieval expansion, ...).
    assert _thinking_in_payload(build_chat_model(_cfg())) is False
    on = _cfg(llm_enable_thinking=True)
    assert _thinking_in_payload(build_chat_model(on)) is True
    # ... and the agent setting does not leak into them.
    assert _thinking_in_payload(build_chat_model(_cfg(agent_llm_enable_thinking=True))) is False


def test_off_is_sent_explicitly_not_omitted():
    # Gemma 4 on Workers AI thinks by default when the kwarg is absent.
    payload = build_chat_model(_cfg(), role="router")._get_request_payload(
        [HumanMessage(content="hi")]
    )
    assert payload["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }


def test_deep_agent_builds_its_model_with_the_agent_role(monkeypatch):
    import runtime.deep_agent as deep_agent

    seen = []
    monkeypatch.setattr(
        deep_agent, "build_chat_model", lambda *a, **k: seen.append(k) or object()
    )
    deep_agent.get_chat_model()
    assert seen == [{"role": "agent"}]


def test_router_model_is_built_with_the_router_role(monkeypatch):
    import runtime.llm_factory as factory
    from app.config import settings
    from runtime.router import model as router_model

    seen = {}

    class _Stub:
        def bind_tools(self, *a, **k):
            return self

        def invoke(self, *a, **k):
            from langchain_core.messages import AIMessage

            return AIMessage(content="")

    def _fake_build(cfg=None, **kwargs):
        seen.update(kwargs)
        return _Stub()

    monkeypatch.setattr(factory, "build_chat_model", _fake_build)
    monkeypatch.setattr(router_model, "resolve_version_model", lambda db, agent_id: (None, None))
    monkeypatch.setattr(settings, "router_llm_model", "", raising=False)
    router_model.invoke_router_model(
        None, {"mission": {}}, [HumanMessage(content="x")], None, 5.0
    )
    assert seen == {"max_tokens": 256, "role": "router"}


# --- 256k budget numbers -------------------------------------------------


def test_window_is_the_gemma_256k_catalog_window():
    assert cb.MAX_CONTEXT_TOKENS == 256_000


def test_share_rows_scale_with_the_window():
    assert cb.SYSTEM_PROMPT_TOKENS == 8_000
    assert cb.TOOL_DEFINITIONS_TOKENS == 16_000
    assert cb.SKILLS_TOKENS == 16_000
    assert cb.RETRIEVAL_TOKENS == 64_000
    assert cb.HISTORY_TOKENS == 64_000
    assert cb.LIVE_TURNS_TOKENS == 24_000
    assert cb.KV_CACHE_TOKENS_PER_AGENT == 16_000
    assert cb.TOTAL_TRIM_TOKENS == 204_800
    assert cb.default_max_result_tokens() == 93_750
    assert cb.share_string_to_tokens("1/4") == 64_000


def test_router_caps_do_not_balloon_with_the_window():
    assert cb.ROUTER_PROMPT_TOKENS == 1_024
    assert cb.ROUTER_HISTORY_TOKENS == 307
    assert cb.ROUTE_INSTRUCTION_TOKENS == 2_048


def test_fixed_caps_do_not_follow_the_window():
    assert cb.OUTPUT_RESERVE_TOKENS == 8_192
    assert cb.OUTPUT_RESERVE_TOKENS < cb.MAX_CONTEXT_TOKENS * 5 // 32 // 4
    assert cb.EXECUTION_INPUT_TOKENS == 2_048
    assert cb.SESSION_HISTORY_TOKENS == 2_048
    assert cb.LTM_TOKENS == 512


def test_input_byte_cap_is_unchanged():
    from runtime.security import MAX_INPUT_JSON_BYTES

    assert MAX_INPUT_JSON_BYTES == 8_192


def test_prompt_plus_output_fit_the_window():
    assert cb.PROMPT_SIDE_TOKENS + cb.OUTPUT_RESERVE_TOKENS < cb.MAX_CONTEXT_TOKENS
    assert cb.TOTAL_TRIM_TOKENS + cb.OUTPUT_RESERVE_TOKENS < cb.MAX_CONTEXT_TOKENS


def test_agent_seed_pins_session_history_absolute():
    from pathlib import Path

    import yaml

    data = yaml.safe_load(Path("seeds/agents/agent_lark_me.yaml").read_text(encoding="utf-8"))
    hist = data["session_history"]
    assert hist == {"max_turns": 10, "max_tokens": 4096}
    assert isinstance(hist["max_tokens"], int)


def test_lark_skill_flow_history_is_absolute_not_a_share():
    import re
    from pathlib import Path

    text = Path("skills/agent-lark/SKILL.md").read_text(encoding="utf-8")
    assert not re.search(r'history_tokens:\s*"\d+/\d+"', text)
    assert "history_tokens: 1536" in text


def test_thinking_kwarg_reaches_the_wire_body(monkeypatch):
    """The openai client puts extra_body into the JSON request body."""
    import httpx

    captured = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        import json

        captured["body"] = json.loads(request.content)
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
    import openai

    client = openai.OpenAI(
        base_url="https://example.invalid/v1",
        api_key="t",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    model.client = client.chat.completions
    model.invoke("hi")
    assert captured["body"]["chat_template_kwargs"] == {"enable_thinking": True}
    body = captured["body"]
    assert (body.get("max_completion_tokens") or body.get("max_tokens")) == AUTO_THINKING_MAX_TOKENS
