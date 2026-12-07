"""Base + naive UTC default for RAG service ORM models."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Mapped, mapped_column

from services.rag_mcp_server.db import Base

__all__ = ["Base", "Mapped", "_utcnow", "mapped_column"]


def _utcnow() -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None)