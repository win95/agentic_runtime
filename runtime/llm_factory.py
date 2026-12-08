"""LLM + embedding model factory — provider switch (Layer 4/6).

Providers are selected by ``LLM_PROVIDER``:

- ``litellm`` (default): the user's LiteLLM proxy. Base URL, key and
  model names come from LLM_API_BASE / LLM_API_KEY / LLM_MODEL.
- ``bedrock``: Amazon Bedrock Converse + Titan embeddings via
  ``langchain-aws`` and the boto3 credential chain (``aws login``).
- ``cloudflare``: Cloudflare Workers AI via its OpenAI-compatible
  /ai/v1 endpoint — no proxy needed. Needs CLOUDFLARE_ACCOUNT_ID
  (not a secret) + CLOUDFLARE_API_TOKEN (a Workers AI API token);
  LLM_MODEL must then be a Workers AI model name such as
  @cf/qwen/qwen3.8-27b and EMBEDDING_MODEL such as
  @cf/qwen/qwen3-embedding-0.6b. See docs/cloudflare-workers-ai.md.
- ``anthropic``: Anthropic Messages API DIRECT (no proxy) via
  langchain-anthropic — needs ANTHROPIC_API_KEY. Selected per-agent
  through ``Settings.agent_llm_provider`` (set from the agent's
  seeded version provider in runtime/mission_graph.py), so
  agent_lark_me / agent_lark_worker can run Claude while the rest of
  the runtime stays on the global provider. Embeddings never follow
  this path — they stay on the global provider. See
  docs/anthropic-direct.md.

The factory builds `langchain_openai` clients pointed at the
selected provider's base URL. Nothing here is hardcoded: base URL,
key and model names all come from `app.config.settings` (env).
Missing configuration fails FAST with an actionable error at
execution time — never at import time, and never with a silent
fallback to a different model.
"""

from __future__ import annotations

import logging

from langchain_openai import ChatOpenAI

from app.config import Settings, settings

logger = logging.getLogger(__name__)


def effective_llm_provider(cfg: Settings) -> str:
    """Provider that actually builds the chat model for this config.

    ``agent_llm_provider`` (set per-agent via ``model_copy`` in
    runtime/mission_graph.py, from the agent's seeded version
    provider) wins; empty means the global ``llm_provider``. The seed
    YAMLs use ``"openai"`` as the legacy label for "whatever the
    global OpenAI-compatible provider is" (LiteLLM proxy /
    Cloudflare) — it maps back to the global provider, never to a
    real provider named openai. Unknown values are NOT mapped here;
    :func:`build_chat_model` raises on them instead of silently
    falling through to the OpenAI-compatible path.
    """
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
    """Constructor kwargs for the direct-Anthropic chat model.

    Haiku 5.5's model card says to OMIT temperature / top_p / top_k,
    and the installed langchain-anthropic 1.7.10 profile agrees
    (``temperature: False``) — but the library only auto-strips those
    params for ``claude-fable-5*``, so they are left as None here and
    ``_get_request_payload`` drops None values before the API call
    (verified: the built payload has no temperature/top_p/top_k keys).
    Other Claude models keep ``cfg.llm_temperature`` (they support it).

    Thinking: no ``thinking`` param is ever sent. ``effort="low"``
    (output_config.effort) is the minimum reasoning effort for
    Haiku 5.5 — but NOTE the installed lib's profile for
    claude-haiku-5-5 declares NO ``reasoning_effort_levels`` (unlike
    claude-sonnet-5-5, which lists low..max), so whether the API
    accepts ``output_config.effort`` on Haiku 5.5 is UNVERIFIED — no
    live key on this VM. First live symptom of a rejection is a 400
    mentioning output_config/effort; dropping the ``effort`` kwarg
    below is the one-line fix. Also unverified: whether thinking can
    be disabled entirely on Haiku 5.5 (Sonnet 5.5 cannot, per the
    Models API) — ``effort="low"`` is the closest available knob, not
    a proven off-switch.
    """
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
    """Lazy factory: subclass ChatAnthropic with system-message merge.

    Same pattern as :class:`_SystemFirstChatBedrock` (lazy import so
    the factory imports without the ``anthropic`` extra installed).
    Every generation choke point merges system messages first (the
    retrieval hook can emit a mid-list system message, which
    Anthropic hoists with a warning — the merge keeps one leading
    system message) and injects the top-level ``cache_control`` kwarg
    for automatic prompt caching (direct API only; see
    ``ANTHROPIC_CACHE_CONTROL``). No ``extra_body.chat_template_kwargs``
    is ever sent on this path — that switch is Qwen/Gemma-style and
    meaningless for Claude.
    """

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
    """Merge every system message into one leading system message.

    Cloudflare Workers AI's OpenAI-compatible endpoint rejects any
    request whose system message is not the first message (HTTP 400
    "System message must be at the beginning"). The runtime can
    legitimately produce a second system message mid-list — the
    ``retrieval_context`` hook injects retrieved context as a
    SystemMessage after the user message (runtime/hooks/builtin.py),
    so a hybrid run sends [system, human, system] and 400s on
    Cloudflare while LiteLLM accepts it (found live 2026-11-27:
    fault_analysis failed exactly this way). Merging is
    semantics-preserving: the model sees the same system text, in
    one message, first. Plain-string contents are joined with a
    blank line; content-block lists are concatenated (string parts
    become text blocks). Returns the original list object when no
    merge is needed (no system message, or exactly one already
    first) and never mutates its input.
    """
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
    """Merge system messages in a (*args, **kwargs) model call.

    The first positional arg (or the ``messages`` kwarg) is the
    message list for the streaming generation methods, whose
    signatures are opaque (*args, **kwargs).
    """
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
    """ChatOpenAI that merges system messages into one leading message.

    See :func:`merge_system_messages`: Cloudflare rejects a system
    message anywhere but first, and the runtime can emit one
    mid-list. The merge happens at the generation choke point so
    every call path is covered — invoke, ainvoke, batch, stream,
    and tool-bound variants (``bind_tools`` wraps this same model).
    """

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
    """How reasoning is applied for one role: auto | always | first_turn | off.

    router -> off (not a setting); agent -> ``agent_llm_thinking_mode``
    unless ``agent_llm_enable_thinking`` is false (then off); every
    other role -> always/off from ``llm_enable_thinking``. ``auto``
    leaves thinking on (Gemma self-regulates) and caps output at
    AUTO_THINKING_MAX_TOKENS — see ``build_chat_model``.
    """
    if role == "router":
        return "off"
    if role == "agent":
        if not cfg.agent_llm_enable_thinking:
            return "off"
        return cfg.agent_llm_thinking_mode
    return "always" if cfg.llm_enable_thinking else "off"


def thinking_for_role(cfg: Settings, role: str) -> bool:
    """Whether reasoning is on at the START of a call for one role.

    ``first_turn`` starts on (the first call of a loop thinks);
    ``_SystemFirstChatOpenAI`` turns it off once a tool result is in
    the request. See ``thinking_policy_for_role``.
    """
    return thinking_policy_for_role(cfg, role) != "off"


def build_chat_model(
    cfg: Settings | None = None,
    *,
    max_tokens: int | None = None,
    role: str = "default",
):
    """Build the chat model via the effective provider.

    The provider is :func:`effective_llm_provider` — a per-agent
    ``agent_llm_provider`` override wins over the global
    ``llm_provider``. The returned model merges system messages into
    one leading message (see :func:`merge_system_messages`) so
    providers that require the system message first accept requests
    the runtime builds with a mid-list system message.

    On the OpenAI-compatible paths (LiteLLM proxy / Cloudflare) the
    model ALWAYS sends ``chat_template_kwargs``
    ``{"enable_thinking": <bool>}`` (``thinking_for_role``) — the
    Qwen3 / Gemma 4 switch. It is sent even when off, because Gemma 4
    on Workers AI thinks by default when the kwarg is omitted.
    ``role`` picks the value: ``"router"`` is always off, ``"agent"``
    follows ``cfg.agent_llm_thinking_mode`` (and is forced off when
    ``cfg.agent_llm_enable_thinking`` is false), anything else follows
    ``cfg.llm_enable_thinking``. The anthropic path never sends this
    switch (see ``_anthropic_chat_kwargs``).

    ``max_tokens`` overrides the output reserve for this model only
    (the fast router passes 256 for short routing decisions). None
    uses AUTO_THINKING_MAX_TOKENS (2,048) when the role's policy is
    ``auto``, otherwise the full output reserve — EXCEPT on the
    anthropic path, where the 2,048 cap never applies: it exists to
    bound Gemma thinking tokens, and on Claude thinking is governed
    by ``effort`` instead, so the full output reserve is used.

    An unknown provider raises ValueError here — the old code
    silently fell through to the OpenAI-compatible path for any
    unrecognised string.
    """
    from runtime.context_budget import (
        AUTO_THINKING_MAX_TOKENS,
        OUTPUT_RESERVE_TOKENS,
    )

    cfg = cfg or settings
    require_llm_config(cfg)
    provider = effective_llm_provider(cfg)
    policy = thinking_policy_for_role(cfg, role)
    if max_tokens is not None:
        out_tokens = max_tokens
    elif provider == "anthropic":
        # No Gemma-thinking cap on this path (see docstring).
        out_tokens = OUTPUT_RESERVE_TOKENS
    elif policy == "auto":
        out_tokens = AUTO_THINKING_MAX_TOKENS
    else:
        out_tokens = OUTPUT_RESERVE_TOKENS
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
    """Build the embedding model via the selected provider (OpenAI-compatible).

    `model` overrides the configured EMBEDDING_MODEL for one part of the
    pipeline (index vs query); None means the shared configured model.
    The base EMBEDDING_MODEL is still required — the override only
    replaces it for that part, it never supplies the base config.
    """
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
