"""Mission runtime persistence (phase 3, F3/F4).

Two tables, owned by the mission-runtime feature (docs/mission-runtime.md):

- ``mission_runtimes`` — one row per (session_id, mission_id,
  generation): the resolved instance of a mission for one working
  session. It outlives any single execution, so a later execution in
  the same session can pick up where the previous one left off.
  Phase-5 fields ride here from the start (``is_active``,
  ``last_tick_at``, ``last_refresh_at``, ``rounds_completed``,
  ``deactivated_reason``) so phase 5 needs no schema change; phase 4
  reads ``updated_at`` for the 1-day session rule (F5 — age is time
  since last activity, not since creation), ``generation``/``thread_id``
  for the per-session checkpointer (F8), and ``work_state`` for the
  previous run's leftovers (B3 cách (ii)).
- ``mission_runtime_todos`` — the runtime's single todo list (one row
  per step). ``status`` is pending | in_progress | completed |
  pending_approval | rejected. ``pending_approval`` rows are the F11
  human-in-the-loop gate: a todo the agent proposed outside the setup
  list (or past the cap) waits here until a human approves it on Lark
  — it is NOT part of the active list until then. ``rejected`` rows
  are kept for audit (the active list never shows them).

``setup_todos`` on the runtime row is the mission's setup list as
seeded from the mission YAML (``execution.setup_todos``) at ensure
time — the reference the F11 gate compares agent proposals against.
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, _utcnow

# Todo statuses. "open" = pending | in_progress (the active list a
# later execution loads). completed stays in the DB as history;
# pending_approval waits for the F11 human decision; rejected is audit
# only — approve/reject never resurrects it.
TODO_STATUS_PENDING = "pending"
TODO_STATUS_IN_PROGRESS = "in_progress"
TODO_STATUS_COMPLETED = "completed"
TODO_STATUS_PENDING_APPROVAL = "pending_approval"
TODO_STATUS_REJECTED = "rejected"
TODO_STATUSES = frozenset(
    {
        TODO_STATUS_PENDING,
        TODO_STATUS_IN_PROGRESS,
        TODO_STATUS_COMPLETED,
        TODO_STATUS_PENDING_APPROVAL,
        TODO_STATUS_REJECTED,
    }
)
TODO_OPEN_STATUSES = (TODO_STATUS_PENDING, TODO_STATUS_IN_PROGRESS)

# Where a todo came from. "setup" = the mission's setup list;
# "agent" = the model proposed it mid-run (via write_todos);
# "approved" = an agent proposal a human approved on Lark.
TODO_ORIGIN_SETUP = "setup"
TODO_ORIGIN_AGENT = "agent"
TODO_ORIGIN_APPROVED = "approved"

# Runtime lifecycle. A runtime is "active" (status) from its first
# ensure until its todos are done or it is deactivated; "active mode"
# (is_active) is the separate phase-5 beat-driven mode — a runtime
# can be status=active without is_active. "expired" is the phase-4
# F5 outcome: the session went idle longer than
# MISSION_RUNTIME_SESSION_MAX_AGE_DAYS, so a new generation took
# over the (session_id, mission_id) pair. An expired row is never
# deleted and never resumes — its todos stay as audit, and the new
# generation starts from the mission's setup list.
RUNTIME_STATUS_ACTIVE = "active"
RUNTIME_STATUS_COMPLETED = "completed"
RUNTIME_STATUS_DEACTIVATED = "deactivated"
RUNTIME_STATUS_EXPIRED = "expired"


class MissionRuntimeRow(Base):
    """One resolved mission instance for one session (F3)."""

    __tablename__ = "mission_runtimes"
    __table_args__ = (
        # Phase 4 (F5): one (session, mission) pair can have SEVERAL
        # runtimes over time — generations. The unique key therefore
        # includes the generation; the service only ever continues the
        # latest active generation and expires the old one instead of
        # deleting it. Phase 3 had (session_id, mission_id) alone,
        # which made starting a new runtime for the same pair a unique
        # violation — that constraint is replaced by this one.
        UniqueConstraint(
            "session_id",
            "mission_id",
            "generation",
            name="uq_mission_runtimes_session_mission_gen",
        ),
    )

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    mission_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    # Generation of this (session_id, mission_id) pair: 1 for the
    # first runtime, +1 each time F5 expires the previous one. The
    # thread_id carries the generation (gen 1 keeps the legacy
    # "{session}:{mission}" shape; later gens append ":g{n}") so a
    # new generation never reads the old one's checkpoints.
    generation: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    # Per-session thread (F8): f"{session_id}:{mission_id}" for
    # generation 1, f"{session_id}:{mission_id}:g{n}" after. The
    # checkpointer keys off this value (phase 4), not the execution.
    thread_id: Mapped[str] = mapped_column(String(256), nullable=False)
    # How this runtime was determined: mode | binding | card | flush |
    # classify (rules-only, F2).
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="classify")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default=RUNTIME_STATUS_ACTIVE)
    # The mission's setup todo list, snapshotted at ensure time.
    setup_todos: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    # Work state (phase 4, B3 cách (ii)): what the previous execution
    # left behind for the next one — {"artifacts": [{minio_key,
    # filename, size, url}], "last_outcome": str, "last_execution_id":
    # str}. One source of truth per runtime; the checkpointer (F8) is
    # the parallel mechanism for graph state, not a replacement.
    work_state: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    # Phase-5 active mode (F9+F10): beat-driven rounds. Prepared here,
    # used in phase 5 — nothing reads these fields in phase 3.
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    last_tick_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    last_refresh_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    rounds_completed: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    deactivated_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)


class MissionRuntimeTodo(Base):
    """One step of a runtime's todo list (F4)."""

    __tablename__ = "mission_runtime_todos"
    __table_args__ = (
        UniqueConstraint("runtime_id", "content_hash", name="uq_runtime_todos_runtime_content"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    runtime_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("mission_runtimes.id"), nullable=False, index=True
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # First 16 hex chars of sha256(normalized content): dedupe key
    # inside one runtime (F12 merge rule).
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default=TODO_STATUS_PENDING)
    # Lower runs first; setup steps keep their list order.
    priority: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    origin: Mapped[str] = mapped_column(String(32), nullable=False, default=TODO_ORIGIN_SETUP)
    # Why this todo exists when it is not from the setup list (agent
    # proposal reason / cap note), or why it was rejected.
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Execution that proposed it (agent proposals), for the audit trail.
    proposed_by: Mapped[str | None] = mapped_column(String(128), nullable=True)
    # Where the F11 approval card was sent (Lark chat_id) + its id.
    chat_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    card_message_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    decision_note: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)
