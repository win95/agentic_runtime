"""Platform models — schedule."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, _utcnow


class Schedule(Base):
    """A recurring mission run (cron).

    The dispatcher (app/services/schedule_service.py, driven every minute
    by the Celery beat task ``run_due_schedules``) creates one Execution
    per due schedule. Cron times are naive UTC, like every other datetime
    in this codebase. ``next_run_at`` is always set by the service (never
    left NULL by normal writes); a NULL there means the schedule is never
    due. ``last_error`` records the latest dispatch failure so a broken
    schedule is visible instead of silently skipped. ``source`` records
    provenance: ``"loop"`` (materialized from a harness loop at seed
    time), ``"file"`` (seeded from ``seeds/schedules/*.yaml``), or NULL
    for legacy / API-created rows of unknown provenance. The seed
    guards refuse cross-provenance overwrites (loop-over-file and
    file-over-loop fail loudly); a NULL row is overwritten with a
    warning and takes on the new source.
    """

    __tablename__ = "schedules"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    mission_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("missions.id"), nullable=False, index=True
    )
    cron: Mapped[str] = mapped_column(String(64), nullable=False)
    input_data: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    enabled: Mapped[bool] = mapped_column(default=True)
    tenant: Mapped[str] = mapped_column(String(128), nullable=False, default="default")
    source: Mapped[str | None] = mapped_column(String(64), nullable=True)
    next_run_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_run_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)
