"""Platform models — observability."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    DateTime,
    Float,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, _utcnow


class LLMUsage(Base):
    """One LLM call's token usage, as reported by the provider.

    Written by the middleware callback handler (runtime/middleware).
    Tokens come only from ``response.llm_output["token_usage"]``; when the
    provider reports no usage the counts stay NULL and ``usage_source``
    is "missing" — counts are never estimated or invented. No cost is
    recorded here by design (see README section 13).
    """

    __tablename__ = "llm_usage"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    execution_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    mission_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    tenant: Mapped[str] = mapped_column(String(128), nullable=False, default="default")
    model: Mapped[str | None] = mapped_column(String(128), nullable=True)
    prompt_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    completion_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    usage_source: Mapped[str] = mapped_column(String(32), nullable=False, default="provider")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class AuditLog(Base):
    """One tool call, for the audit trail (runtime/middleware).

    ``args_truncated`` is the tool input with secrets redacted and cut to
    2000 chars; ``status`` is "started" (call began, no end seen yet),
    "success" or "error". The handler writes rows best-effort and never
    raises, so a logging failure cannot fail an execution.
    """

    __tablename__ = "audit_logs"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    execution_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    mission_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    tenant: Mapped[str] = mapped_column(String(128), nullable=False, default="default")
    tool_name: Mapped[str] = mapped_column(String(128), nullable=False)
    args_truncated: Mapped[str | None] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="started")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    # One row per agent-visible call. ``args_truncated`` is the raw call
    # the agent made; ``resolved_args`` the arguments the scope guard
    # actually executed with (defaults filled in) when they differ;
    # ``upstream_tool`` the tool name of the system behind the call when
    # it differs (an MCP alias such as ``task_v2_tasklist_list``).
    resolved_args: Mapped[str | None] = mapped_column(Text, nullable=True)
    upstream_tool: Mapped[str | None] = mapped_column(String(128), nullable=True)


# Ontology canonical tables — side-effect import so Alembic sees metadata.
from ontology import models as _ontology_models  # noqa: E402, F401
