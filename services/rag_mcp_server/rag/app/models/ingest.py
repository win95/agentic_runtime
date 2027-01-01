"""Platform models — ingest."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from services.rag_mcp_server.rag.app.models.base import Base, _utcnow


class IngestRunStatus(str, Enum):
    """Batch-ingest run/file status (``IngestRun.status``)."""

    SUCCEEDED = "SUCCEEDED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"
    DRY_RUN = "DRY_RUN"


class IngestQuarantineStatus(str, Enum):
    """Quarantined-row status (``IngestQuarantine.status``)."""

    PENDING = "pending"
    RETRIED = "retried"
    DISCARDED = "discarded"


class IngestRun(Base):
    """Gọi từ: services/rag_mcp_server/rag/ingest/run.py::_record_run"""

    __tablename__ = "ingest_runs"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    source: Mapped[str] = mapped_column(String(512), nullable=False, index=True)
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=IngestRunStatus.SUCCEEDED
    )
    rows_ok: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    rows_failed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    errors: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    started_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class IngestQuarantine(Base):
    """Gọi từ: services/rag_mcp_server/rag/ingest/run.py::_quarantine"""

    __tablename__ = "ingest_quarantine"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("ingest_runs.id"), nullable=False, index=True
    )
    source: Mapped[str] = mapped_column(String(512), nullable=False)
    row: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    error: Mapped[str] = mapped_column(Text, nullable=False, default="")
    status: Mapped[str] = mapped_column(
        String(32), nullable=False, default=IngestQuarantineStatus.PENDING
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
