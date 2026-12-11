"""Pydantic schemas — session."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from app.schemas.execution import ExecutionRead


class GuestChatCreate(BaseModel):
    session_id: str | None = Field(
        default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$"
    )
    message: str = Field(min_length=1, max_length=4000)


class GuestChatRead(BaseModel):
    execution_id: str
    session_id: str
    status: str


class GuestSessionRead(BaseModel):
    session_id: str
    mission_id: str
    execution_count: int
    last_created_at: datetime | None = None


class SessionRead(BaseModel):
    session_id: str
    agent_id: str | None = None
    mission_id: str
    execution_count: int
    first_created_at: datetime | None = None
    last_created_at: datetime | None = None
    # The session's executions, oldest first (conversation order).
    executions: list[ExecutionRead] = Field(default_factory=list)
