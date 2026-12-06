"""Pydantic schemas — thread."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ThreadRead(BaseModel):
    """One thread = one session (thread_id is the session_id)."""

    thread_id: str
    agent_id: str | None = None
    mission_id: str | None = None
    execution_count: int = 0
    first_created_at: datetime | None = None
    last_created_at: datetime | None = None
    # The thread's runs, oldest first (conversation order).
    runs: list["RunRead"] = Field(default_factory=list)


class RunRead(BaseModel):
    """One run = one execution (run_id is the execution_id)."""

    run_id: str
    thread_id: str | None = None
    mission_id: str
    agent_id: str | None = None
    status: str
    error: str | None = None
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class ThreadRunCreate(BaseModel):
    mission_id: str
    input: dict[str, Any] = Field(default_factory=dict)
