"""Platform models — session."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    DateTime,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, _utcnow


class SessionGuestScope(Base):
    """One guest per hotel session (Layer 1 data scope).

    A session is one guest's conversation: the first guest the session
    touches binds the session to that ``guest_id`` (see
    ``app/services/session_scope_service.py``). Later guest/booking
    calls in the same session must name the same guest — the guest
    scope wrapper in ``runtime/tools/registry.py`` enforces it, and
    ``validate_results`` fails runs whose evidence names another guest.
    """

    __tablename__ = "session_guest_scopes"

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    guest_id: Mapped[str] = mapped_column(String(128), nullable=False)
    guest_phone: Mapped[str | None] = mapped_column(String(64), nullable=True)
    mission_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )


class WriteIdempotencyResult(Base):
    """Cached successful write-tool payload keyed by idempotency key."""

    __tablename__ = "write_idempotency_results"

    idempotency_key: Mapped[str] = mapped_column(String(64), primary_key=True)
    result: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class SessionWritePending(Base):
    """Pending quoted write for a session (quote -> confirm -> execute)."""

    __tablename__ = "session_write_pending"

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    pipeline_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="quoted")
    payload: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    idempotency_key: Mapped[str | None] = mapped_column(String(64), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )


class LongTermMemory(Base):
    """One trimmed turn, kept for keyword retrieval (long-term memory).

    Written when the context budget cuts a turn — ``HookMiddleware``
    encodes turns removed by ``before_model`` trimming, and the
    session-history loader encodes turns dropped by the turn/token
    cap — instead of losing them. A later execution in the same
    session retrieves matching turns by keyword
    (``runtime/long_term_memory.py``) into a 1,024-token block in the
    system prompt. ``source`` is "trim" (cut mid-run by the budget)
    or "session_cap" (cut at load time by the session-history cap).
    ``keywords`` is the normalized keyword list the retrieval matches
    against; ``text`` is the rendered turn (capped at write time).
    Retention is per session (oldest pruned past
    ``MAX_TURNS_PER_SESSION``); there is no cross-session recall.
    """

    __tablename__ = "long_term_memories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    execution_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    turn_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    source: Mapped[str] = mapped_column(String(32), nullable=False, default="trim")
    keywords: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    # First 16 hex chars of sha256(text): dedupe key with
    # (session_id, execution_id) — the session-cap path drops the
    # same oldest turns on every execution of the session.
    content_hash: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class SessionSandbox(Base):
    """One OpenSandbox sandbox per session (docs/sandbox.md).

    A session's executions share one sandbox: the first execution
    that opts in creates it, later executions re-attach by
    ``sandbox_id``. The sandbox itself lives on the OpenSandbox
    server; this row is only the mapping (session -> sandbox) plus
    lifecycle state. ``status`` is "active" or "destroyed" — a row
    whose sandbox died server-side is replaced, not resurrected
    (the service creates a fresh sandbox and rewrites the id).
    """

    __tablename__ = "session_sandboxes"

    session_id: Mapped[str] = mapped_column(String(128), primary_key=True)
    sandbox_id: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    agent_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    mission_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="active")
    image: Mapped[str | None] = mapped_column(String(256), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    last_used_at: Mapped[datetime] = mapped_column(
        DateTime, default=_utcnow, onupdate=_utcnow
    )
