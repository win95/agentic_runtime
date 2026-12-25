"""Model Registry — which LLM models the runtime is configured to use."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.security import require_api_key
from app.schemas.misc import ModelInfo
from infra.config import settings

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
