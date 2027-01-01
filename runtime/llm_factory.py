"""LLM + embedding model factory — provider switch (Layer 4/6)."""

from __future__ import annotations

import logging

from langchain_openai import ChatOpenAI

from infra.config import Settings, settings
from runtime.context_budget import OUTPUT_RESERVE_TOKENS

logger = logging.getLogger(__name__)


def effective_llm_provider(cfg: Settings) -> str:
    """Provider that actually builds the chat model for this config."""
    override = (cfg.agent_llm_provider or "").strip().lower()
    if not override or override == "openai":
        return cfg.llm_provider
    return override


# Automatic prompt caching (direct Anthropic API only): a top-level
# ``cache_control`` field makes the API cache the longest stable
# prefix of each request — the system prompt + tool definitions +
# the unchanged head of the conversation — and refresh the 5-minute
# TTL free on every cache hit. No breakpoint is placed by hand:
# create_deep_agent coerces ``system_prompt`` to ``str`` (deepagents
# graph.py: str concatenation with the base prompt), so the runtime
# cannot tag a stable/dynamic block boundary before the model call —
# the API's prefix match does that job instead. Consequence: the
# cacheable part is the leading stable text (prompt_text + identity
# + plan); the history/LTM/retrieval tail appended to the same
# system string is only cached up to the first changed token. The
# worker benefits most — its system prompt is pure prompt_text, so
# the whole system string is stable across its invocations in a run.
# Verify on a live response: usage.cache_read_input_tokens > 0 on
# the 2nd+ call with the same prefix (cache_creation_input_tokens
# on the 1st). Prompts shorter than Haiku 5.5's 512-token minimum
# simply create no cache entry — no error.
ANTHROPIC_CACHE_CONTROL: dict = {"type": "ephemeral"}


def _is_haiku_55(model: str) -> bool:
    """Whether ``model`` is Claude Haiku 5.5 (direct-API id)."""
    return (model or "").startswith("claude-haiku-5-5")


def _anthropic_chat_kwargs(cfg: Settings, *, max_tokens: int) -> dict:
    """Constructor kwargs for the direct-Anthropic chat model."""
    kwargs: dict = {
        "model": cfg.llm_model,
        "max_tokens": max_tokens,
        "timeout": cfg.llm_request_timeout_seconds,
        "max_retries": cfg.llm_request_max_retries,
        "anthropic_api_key": cfg.anthropic_api_key,
    }
    if _is_haiku_55(cfg.llm_model):
        # temperature / top_p / top_k deliberately ABSENT (None is the
        # field default and is stripped from the wire payload).
        kwargs["effort"] = "low"
    else:
        kwargs["temperature"] = cfg.llm_temperature
    return kwargs


class _SystemFirstChatAnthropic:
    """Lazy factory: subclass ChatAnthropic with system-message merge."""

    def __new__(cls, **kwargs):
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:  # pragma: no cover - missing extra
            raise ValueError(
                "LLM_PROVIDER=anthropic needs the Anthropic extra: "
                "pip install -e \".[anthropic]\" (see .env.example)."
            ) from exc

        class _Merged(ChatAnthropic):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                kwargs.setdefault("cache_control", ANTHROPIC_CACHE_CONTROL)
                return super()._generate(
                    merge_system_messages(messages),
                    stop=stop,
                    run_manager=run_manager,
                    **kwargs,
                )

            async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
                kwargs.setdefault("cache_control", ANTHROPIC_CACHE_CONTROL)
                return await super()._agenerate(
                    merge_system_messages(messages),
                    stop=stop,
                    run_manager=run_manager,
                    **kwargs,
                )

            def _stream(self, *args, **kwargs):
                args, kwargs = _normalize_call_args(args, kwargs)
                kwargs.setdefault("cache_control", ANTHROPIC_CACHE_CONTROL)
                return super()._stream(*args, **kwargs)

            async def _astream(self, *args, **kwargs):
                args, kwargs = _normalize_call_args(args, kwargs)
                kwargs.setdefault("cache_control", ANTHROPIC_CACHE_CONTROL)
                async for chunk in super()._astream(*args, **kwargs):
                    yield chunk

        return _Merged(**kwargs)


def merge_system_messages(messages: list) -> list:
    """Merge every system message into one leading system message."""
    from langchain_core.messages import SystemMessage

    systems = [m for m in messages if isinstance(m, SystemMessage)]
    if not systems:
        return messages
    if len(systems) == 1 and messages and messages[0] is systems[0]:
        return messages
    if all(isinstance(m.content, str) for m in systems):
        merged_content: str | list = "\n\n".join(
            m.content for m in systems if m.content
        )
    else:
        blocks: list = []
        for m in systems:
            content = m.content
            if isinstance(content, str):
                if content:
                    blocks.append({"type": "text", "text": content})
            elif isinstance(content, list):
                blocks.extend(content)
            else:
                blocks.append({"type": "text", "text": str(content)})
        merged_content = blocks
    first = systems[0]
    merged = SystemMessage(
        content=merged_content,
        name=getattr(first, "name", None),
        additional_kwargs=dict(first.additional_kwargs or {}),
    )
    return [merged] + [m for m in messages if not isinstance(m, SystemMessage)]


def _normalize_call_args(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
    """Merge system messages in a (*args, **kwargs) model call."""
    if args and isinstance(args[0], list):
        return (merge_system_messages(args[0]),) + args[1:], kwargs
    if "messages" in kwargs and isinstance(kwargs["messages"], list):
        return args, {**kwargs, "messages": merge_system_messages(kwargs["messages"])}
    return args, kwargs


def _bedrock_chat_kwargs(cfg: Settings, *, max_tokens: int) -> dict:
    kwargs: dict = {
        "model": cfg.llm_model,
        "region_name": cfg.aws_region,
        "temperature": cfg.llm_temperature,
        "max_tokens": max_tokens,
    }
    if cfg.aws_profile:
        kwargs["credentials_profile_name"] = cfg.aws_profile
    return kwargs


class _SystemFirstChatBedrock:
    """Lazy factory: subclass ChatBedrockConverse with system-message merge."""

    def __new__(cls, **kwargs):
        from langchain_aws import ChatBedrockConverse

        class _Merged(ChatBedrockConverse):
            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                return super()._generate(
                    merge_system_messages(messages),
                    stop=stop,
                    run_manager=run_manager,
                    **kwargs,
                )

            async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
                return await super()._agenerate(
                    merge_system_messages(messages),
                    stop=stop,
                    run_manager=run_manager,
                    **kwargs,
                )

            def _stream(self, *args, **kwargs):
                args, kwargs = _normalize_call_args(args, kwargs)
                return super()._stream(*args, **kwargs)

            async def _astream(self, *args, **kwargs):
                args, kwargs = _normalize_call_args(args, kwargs)
                async for chunk in super()._astream(*args, **kwargs):
                    yield chunk

        return _Merged(**kwargs)


class _SystemFirstChatOpenAI(ChatOpenAI):
    """ChatOpenAI that merges system messages into one leading message."""

    # "auto" / "always" / "off" send the thinking switch exactly as
    # built (static). "first_turn" keeps it on until the first tool
    # result is in the request, then sends it off.
    thinking_policy: str = "always"

    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        in_tool_loop = any(
            isinstance(m, dict) and m.get("role") == "tool"
            for m in payload.get("messages") or []
        )
        extra = dict(payload.get("extra_body") or {})
        kwargs_out = dict(extra.get("chat_template_kwargs") or {})
        if self.thinking_policy == "first_turn":
            # Stateless: a role="tool" message means later turns of
            # this loop. Every new node/run starts with thinking on.
            kwargs_out["enable_thinking"] = (
                False if in_tool_loop else bool(kwargs_out.get("enable_thinking", True))
            )
            extra["chat_template_kwargs"] = kwargs_out
            payload["extra_body"] = extra
        thinking = bool(kwargs_out.get("enable_thinking", False))
        logger.info(
            "llm thinking=%s policy=%s in_tool_loop=%s",
            thinking,
            self.thinking_policy,
            in_tool_loop,
        )
        return payload

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return super()._generate(
            merge_system_messages(messages),
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        return await super()._agenerate(
            merge_system_messages(messages),
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )

    def _stream(self, *args, **kwargs):
        args, kwargs = _normalize_call_args(args, kwargs)
        return super()._stream(*args, **kwargs)

    async def _astream(self, *args, **kwargs):
        args, kwargs = _normalize_call_args(args, kwargs)
        async for chunk in super()._astream(*args, **kwargs):
            yield chunk


def missing_llm_config(cfg: Settings | None = None) -> list[str]:
    """Env var names that are still missing for chat-model use."""
    cfg = cfg or settings
    missing: list[str] = []
    provider = effective_llm_provider(cfg)
    if provider == "bedrock":
        if not cfg.aws_region:
            missing.append("AWS_REGION")
        if not cfg.llm_model:
            missing.append("LLM_MODEL")
        return missing
    if provider == "anthropic":
        if not cfg.anthropic_api_key:
            missing.append("ANTHROPIC_API_KEY")
        if not cfg.llm_model:
            missing.append("LLM_MODEL")
        return missing
    if provider == "cloudflare":
        # The resolved base URL is non-empty even without an account
        # id, so the id itself must be checked, not the URL.
        if not cfg.cloudflare_account_id:
            missing.append("CLOUDFLARE_ACCOUNT_ID")
        if not cfg.cloudflare_api_token:
            missing.append("CLOUDFLARE_API_TOKEN")
    else:
        if not cfg.llm_api_base:
            missing.append("LLM_API_BASE")
        if not cfg.llm_api_key:
            missing.append("LLM_API_KEY")
    if not cfg.llm_model:
        missing.append("LLM_MODEL")
    return missing


def missing_embedding_config(cfg: Settings | None = None) -> list[str]:
    """Env var names that are still missing for embedding use."""
    cfg = cfg or settings
    missing: list[str] = []
    if cfg.llm_provider == "bedrock":
        if not cfg.aws_region:
            missing.append("AWS_REGION")
        if not cfg.embedding_model:
            missing.append("EMBEDDING_MODEL")
        return missing
    if cfg.llm_provider == "cloudflare":
        if not cfg.cloudflare_account_id:
            missing.append("CLOUDFLARE_ACCOUNT_ID")
        if not cfg.cloudflare_api_token and not cfg.embedding_api_key:
            missing.append("CLOUDFLARE_API_TOKEN (or EMBEDDING_API_KEY)")
    else:
        if not cfg.resolved_embedding_api_base:
            missing.append("EMBEDDING_API_BASE (or LLM_API_BASE)")
        if not cfg.resolved_embedding_api_key:
            missing.append("EMBEDDING_API_KEY (or LLM_API_KEY)")
    if not cfg.embedding_model:
        missing.append("EMBEDDING_MODEL")
    return missing


def require_llm_config(cfg: Settings | None = None) -> None:
    """Raise a clear, actionable error when chat config is incomplete."""
    cfg = cfg or settings
    provider = effective_llm_provider(cfg)
    if provider not in ("litellm", "bedrock", "cloudflare", "anthropic"):
        # Unknown provider must fail HERE, before missing_llm_config
        # falls back to the proxy checks and reports a misleading
        # missing LLM_API_KEY. build_chat_model relies on this.
        raise ValueError(
            f"Unknown LLM provider {provider!r} (global llm_provider="
            f"{cfg.llm_provider!r}, agent_llm_provider="
            f"{cfg.agent_llm_provider!r}) — expected one of litellm, "
            "bedrock, cloudflare, anthropic. Check the agent YAML "
            "provider field / LLM_PROVIDER in .env."
        )
    missing = missing_llm_config(cfg)
    if missing:
        provider = effective_llm_provider(cfg)
        if provider == "bedrock":
            hint = (
                "LLM_PROVIDER=bedrock needs AWS_REGION, LLM_MODEL "
                "(Bedrock model or inference profile id), and working "
                "credentials from `aws login` (optional AWS_PROFILE). "
                "See docs/bedrock-llm.md and .env.example."
            )
        elif provider == "anthropic":
            hint = (
                "The anthropic provider path needs ANTHROPIC_API_KEY "
                "(direct Anthropic API key) + LLM_MODEL (e.g. "
                "claude-haiku-5-5) in .env, and pip install -e "
                "\".[anthropic]\". Embeddings still use the global "
                "provider — this path never changes them. See "
                "docs/anthropic-direct.md and .env.example."
            )
        elif provider == "cloudflare":
            hint = (
                "LLM_PROVIDER=cloudflare needs CLOUDFLARE_ACCOUNT_ID + "
                "CLOUDFLARE_API_TOKEN in .env (see .env.example): the "
                "account id is not a secret, the token is a Workers AI "
                "API token; LLM_MODEL must be a Workers AI model name "
                "such as @cf/qwen/qwen3.8-27b."
            )
        else:
            hint = (
                "Set them in .env (see .env.example): LLM_API_BASE is "
                "your LiteLLM proxy URL, LLM_API_KEY its key, LLM_MODEL "
                "the model name registered on that proxy."
            )
        raise ValueError("LLM is not configured: missing " + ", ".join(missing) + ". " + hint)


def require_embedding_config(cfg: Settings | None = None) -> None:
    """Raise a clear, actionable error when embedding config is incomplete."""
    cfg = cfg or settings
    missing = missing_embedding_config(cfg)
    if missing:
        if cfg.llm_provider == "bedrock":
            hint = (
                "LLM_PROVIDER=bedrock needs AWS_REGION and EMBEDDING_MODEL "
                "(e.g. amazon.titan-embed-text-v2:0) plus `aws login`."
            )
        elif cfg.llm_provider == "cloudflare":
            hint = (
                "LLM_PROVIDER=cloudflare needs CLOUDFLARE_ACCOUNT_ID + "
                "CLOUDFLARE_API_TOKEN in .env (see .env.example); "
                "EMBEDDING_MODEL must be a Workers AI embedding model "
                "such as @cf/qwen/qwen3-embedding-0.6b. EMBEDDING_API_BASE/"
                "EMBEDDING_API_KEY override the provider when set."
            )
        else:
            hint = (
                "Set them in .env (see .env.example): EMBEDDING_MODEL is "
                "the embedding model name registered on your LiteLLM "
                "proxy; EMBEDDING_API_BASE/EMBEDDING_API_KEY default to "
                "the LLM proxy values when left empty."
            )
        raise ValueError(
            "Embeddings are not configured: missing " + ", ".join(missing) + ". " + hint
        )


def thinking_policy_for_role(cfg: Settings, role: str) -> str:
    """How reasoning is applied for one role: auto | always | first_turn | off."""
    if role == "router":
        return "off"
    if role in ("agent", "worker"):
        if not cfg.agent_llm_enable_thinking:
            return "off"
        return cfg.agent_llm_thinking_mode
    return "always" if cfg.llm_enable_thinking else "off"


def max_tokens_for_role(cfg: Settings, role: str) -> int:
    """Per-role output cap (group 4): config value, else the reserve."""
    if role == "router":
        return max(1, int(cfg.router_llm_max_tokens or 512))
    if role == "agent":
        return max(1, int(cfg.agent_llm_max_tokens or 4000))
    if role == "worker":
        return max(1, int(cfg.worker_llm_max_tokens or 8192))
    return OUTPUT_RESERVE_TOKENS


def thinking_for_role(cfg: Settings, role: str) -> bool:
    """Whether reasoning is on at the START of a call for one role."""
    return thinking_policy_for_role(cfg, role) != "off"


def build_chat_model(
    cfg: Settings | None = None,
    *,
    max_tokens: int | None = None,
    role: str = "default",
):
    """Build the chat model via the effective provider."""
    cfg = cfg or settings
    require_llm_config(cfg)
    provider = effective_llm_provider(cfg)
    policy = thinking_policy_for_role(cfg, role)
    if max_tokens is not None:
        out_tokens = max_tokens
    else:
        # Group 4: the per-role cap replaces both the shared 8,192
        # reserve (Anthropic path) and the 2,048 AUTO_THINKING cap
        # (OpenAI path, thinking mode "auto") — the role cap is the
        # total output bound now; thinking still follows `policy`.
        out_tokens = max_tokens_for_role(cfg, role)
    if provider == "bedrock":
        kwargs = _bedrock_chat_kwargs(cfg, max_tokens=out_tokens)
        return _SystemFirstChatBedrock(**kwargs)
    if provider == "anthropic":
        # Direct Anthropic API: no chat_template_kwargs (Qwen/Gemma
        # switch), no temperature/top_p/top_k for Haiku 5.5 — see
        # _anthropic_chat_kwargs. System-message merge + automatic
        # prompt caching live in _SystemFirstChatAnthropic.
        return _SystemFirstChatAnthropic(
            **_anthropic_chat_kwargs(cfg, max_tokens=out_tokens)
        )
    # ``extra_body`` (merged into the JSON body by the openai client),
    # NOT ``model_kwargs``: the client rejects an unknown top-level
    # ``chat_template_kwargs`` keyword with a TypeError.
    extra: dict = {
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": thinking_for_role(cfg, role)
            }
        }
    }
    return _SystemFirstChatOpenAI(
        base_url=cfg.resolved_llm_api_base,
        api_key=cfg.resolved_llm_api_key,
        model=cfg.llm_model,
        temperature=cfg.llm_temperature,
        max_tokens=out_tokens,
        timeout=cfg.llm_request_timeout_seconds,
        max_retries=cfg.llm_request_max_retries,
        thinking_policy=policy,
        **extra,
    )


def build_embeddings(cfg: Settings | None = None, *, model: str | None = None):
    """Build the embedding model via the selected provider (OpenAI-compatible)."""
    from langchain_openai import OpenAIEmbeddings

    cfg = cfg or settings
    require_embedding_config(cfg)
    if cfg.llm_provider == "bedrock":
        from langchain_aws import BedrockEmbeddings

        model_id = model or cfg.embedding_model
        kwargs: dict = {"model_id": model_id, "region_name": cfg.aws_region}
        if cfg.aws_profile:
            kwargs["credentials_profile_name"] = cfg.aws_profile
        return BedrockEmbeddings(**kwargs)
    # The LiteLLM proxy serves a custom embedding model: tiktoken cannot
    # load its tokenizer (embedding calls failed with a 422), and the
    # proxy does not expose a context length to check against — both
    # checks must be off for the proxy to work at all.
    return OpenAIEmbeddings(
        base_url=cfg.resolved_embedding_api_base,
        api_key=cfg.resolved_embedding_api_key,
        model=model or cfg.embedding_model,
        tiktoken_enabled=False,
        check_embedding_ctx_length=False,
    )
