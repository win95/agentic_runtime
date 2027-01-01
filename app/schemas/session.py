"""Pydantic schemas — session."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.execution import ExecutionRead


class SessionRead(BaseModel):
    session_id: str
    agent_id: str | None = None
    mission_id: str
    execution_count: int
    first_created_at: datetime | None = None
    last_created_at: datetime | None = None
    # The session's executions, oldest first (conversation order).
    executions: list[ExecutionRead] = Field(default_factory=list)
