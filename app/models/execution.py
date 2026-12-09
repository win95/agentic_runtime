"""Platform models — execution."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, _utcnow


class Execution(Base):
    """One run of a Mission. Each execution has its own state; executions
    are independent by default (no conversation memory across
    executions) — unless they share a ``session_id`` (see
    docs/sessions.md): executions in one session form a conversation,
    and the Deep Agent of a later run is shown the prior turns."""

    __tablename__ = "executions"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    mission_id: Mapped[str] = mapped_column(String(128), ForeignKey("missions.id"), nullable=False)
    # Option B session (nullable: runs created before sessions, and
    # runs whose client omitted the id — the service auto-generates
    # one — both carry a value; NULL only predates the feature).
    # A session is bound to one agent + one mission: the first
    # execution in it defines both (enforced in execution_service).
    session_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    # Owner of the run: the user id (JWT "sub") when a logged-in user
    # created it, NULL for service-key calls and runs that predate
    # users. A user only ever sees their own executions.
    user_id: Mapped[str | None] = mapped_column(String(128), nullable=True, index=True)
    mission_version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    agent_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # Option C: which AgentVersion ran (NULL when the run predates
    # versioning or no version was active), and whether the live tool
    # manifest had drifted from that version's pinned manifest.
    agent_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    agent_version_drift: Mapped[bool] = mapped_column(default=False)
    # Mission runtime (phase 4, D8): the runtime generation this
    # execution ran under (``mission_runtimes.id``). NULL for runs
    # that predate phase 4 — the history filter only matches stamped
    # rows, so an unfiltered load still sees them. The worker stamps
    # it after the run, from the runtime it resolved before the run.
    mission_runtime_id: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    input: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    # QUEUED | RUNNING | SUCCEEDED | FAILED | CANCELLED
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="QUEUED")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class ExecutionResult(Base):
    """Result of one execution (output + evidence)."""

    __tablename__ = "execution_results"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    execution_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("executions.id"), nullable=False, unique=True
    )
    output: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    evidence: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class PermissionRequest(Base):
    """One human-approval request for a destructive tool call (Option C).

    Created by the ``request_permission`` hook (PRE_TOOL_USE) when the
    admin agent calls ``delete_mission`` / ``cancel_execution``: the
    call is denied until a human approves it via the permissions API.
    Approving re-dispatches the original execution; the re-run finds
    the approved record and the hook lets the call through (single
    use, short expiry). Statuses: pending / approved / denied /
    expired / used. ``target`` is the id argument the tool was called
    with (mission_id / execution_id) — the approval is scoped to one
    (tool, target) action, not to one execution.
    """

    __tablename__ = "permission_requests"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    execution_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    mission_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    agent_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    tool_name: Mapped[str] = mapped_column(String(64), nullable=False)
    target: Mapped[str] = mapped_column(String(256), nullable=False)
    tool_input: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    decision_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    decided_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime, nullable=False, default=_utcnow)
