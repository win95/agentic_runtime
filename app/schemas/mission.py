"""Pydantic schemas — mission."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class MissionCreate(BaseModel):
    id: str
    name: str
    version: int = 1
    objective: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    execution_config: dict[str, Any] = Field(default_factory=dict)
    capabilities: list[str] = Field(default_factory=list)
    agent_id: str | None = None


class MissionRead(MissionCreate):
    created_at: datetime | None = None
    updated_at: datetime | None = None
