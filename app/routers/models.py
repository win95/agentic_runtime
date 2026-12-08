"""Model Registry — which LLM models the runtime is configured to use.

Models go through the provider selected by LLM_PROVIDER (OpenAI-compatible):
``litellm`` (default) is the user's LiteLLM proxy; ``cloudflare`` is
Cloudflare Workers AI via its /ai/v1 endpoint. The provider, base URL, key
and model names come from env (see docs/cloudflare-workers-ai.md).
``anthropic`` is the direct Anthropic Messages API (no proxy) via
langchain-anthropic — needs ANTHROPIC_API_KEY; see
docs/anthropic-direct.md. It is selected globally by LLM_PROVIDER or
per-agent by the agent YAML ``provider:`` field (agent_lark_me /
agent_lark_worker run Claude direct while admin_bot stays on the global
provider); this endpoint only reports the GLOBAL provider + models.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.config import settings
from app.core.security import require_api_key
from app.schemas.misc import ModelInfo

router = APIRouter(
    prefix="/models", tags=["models"], dependencies=[Depends(require_api_key)]
)


def _provider_label() -> str:
    """Provider name as configured (never hardcoded to one provider)."""
    if settings.llm_provider == "bedrock":
        return f"amazon-bedrock ({settings.aws_region or 'unset'})"
    if settings.llm_provider == "cloudflare":
        return "cloudflare (openai-compatible)"
    if settings.llm_provider == "anthropic":
        return "anthropic (direct api)"
    return "litellm (openai-compatible)"


def _chat_note() -> str:
    if settings.llm_provider == "bedrock":
        return "Chat model via Bedrock Converse / LLM_MODEL."
    if settings.llm_provider == "cloudflare":
        return "Chat model, via Cloudflare Workers AI / LLM_MODEL."
    if settings.llm_provider == "anthropic":
        return "Chat model, via Anthropic direct API / LLM_MODEL."
    return "Chat model, via LLM_API_BASE / LLM_MODEL."


def _embedding_note() -> str:
    if settings.llm_provider == "bedrock":
        return "Embedding model via Bedrock / EMBEDDING_MODEL."
    if settings.llm_provider == "cloudflare":
        return "Embedding model, via Cloudflare Workers AI / EMBEDDING_MODEL."
    return "Embedding model, via EMBEDDING_MODEL."


@router.get("", response_model=list[ModelInfo])
async def list_models():
    provider = _provider_label()
    return [
        ModelInfo(
            provider=provider,
            model=settings.llm_model,
            default=True,
            note=_chat_note(),
        ),
        ModelInfo(
            provider=provider,
            model=settings.embedding_model,
            default=False,
            note=_embedding_note(),
        ),
    ]
