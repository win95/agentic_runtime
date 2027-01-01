"""Pydantic schemas — execution."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ExecutionCreate(BaseModel):
    mission_id: str
    input: dict[str, Any] = Field(default_factory=dict)
    # Option B session (docs/sessions.md): optional, client-supplied.
    # Omitted -> the service generates a fresh sess_ id, so the run
    # behaves exactly as before (its own one-turn session).
    session_id: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$"
    )
    # Admin-asserted owner (Lark user sync, D-LARK-11): the Lark frame
    # syncs the sender to a platform user and binds the run to them.
    # Accepted ONLY for service-key calls (user is None) — a JWT user
    # cannot assert someone else's id; their own sub always wins.
    # Ignored when the caller is a JWT user.
    user_id: str | None = None


class ExecutionResumeRequest(BaseModel):
    """Human decision resuming an INTERRUPTED execution (docs/interrupt.md)."""

    decision: str = Field(pattern=r"^(approve|reject)$")


class ExecutionRead(BaseModel):
    execution_id: str
    mission_id: str
    mission_version: int
    # Which agent config ran: agent_id from the mission, agent_version /
    # agent_version_drift recorded by the worker (Option C). Without
    # these the API could not say which version produced a result.
    agent_id: str | None = None
    agent_version: int | None = None
    agent_version_drift: bool = False
    session_id: str | None = None
    # Owner of the run (JWT "sub"); None for service-key calls and runs
    # created before users existed.
    user_id: str | None = None
    status: str
    error: str | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class ExecutionResultRead(BaseModel):
    execution_id: str
    output: dict[str, Any] = Field(default_factory=dict)
    evidence: list[Any] = Field(default_factory=list)
    created_at: datetime | None = None
