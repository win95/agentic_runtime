"""Pydantic schemas — agent."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class AgentCreate(BaseModel):
    id: str
    name: str
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    system_prompt: str = ""
    temperature: float = 0.0
    allowed_tools: list[str] = Field(default_factory=list)
    # Per-agent session-history limits (docs/sessions.md): None means
    # the global caps. Seeded from the agent YAML, not via the API.
    session_history: dict[str, Any] | None = None


class AgentRead(AgentCreate):
    created_at: datetime | None = None


class AgentVersionRead(BaseModel):
    id: str
    agent_id: str
    version: int
    prompt_text: str = ""
    prompt_registry_version: int | None = None
    provider: str = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = 0.0
    allowed_tools: list[str] = Field(default_factory=list)
    tool_manifest: list[dict[str, Any]] = Field(default_factory=list)
    manifest_sha256: str = ""
    git_sha: str | None = None
    # Pinned per-agent session-history limits (None = global caps).
    session_history: dict[str, Any] | None = None
    source: str = "seed"
    is_active: bool = False
    created_at: datetime | None = None


class ToolRead(BaseModel):
    id: str
    name: str
    description: str = ""
    capability: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)
    output_schema: dict[str, Any] = Field(default_factory=dict)
    permission: str = ""
    implementation: str = ""
    timeout_seconds: int = 60
    retry_count: int = 1
    # Layer 4: False = the tool writes, deletes or dispatches.
    read_only: bool = True
    is_active: bool = True
