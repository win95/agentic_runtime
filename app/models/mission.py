"""Platform models — mission."""

from __future__ import annotations

from datetime import datetime

from sqlalchemy import (
    JSON,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.models.base import Base, _utcnow


class Mission(Base):
    """Gọi từ: app/services/mission_service.py::create_mission_async"""

    __tablename__ = "missions"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    objective: Mapped[str] = mapped_column(Text, nullable=False, default="")
    input_schema: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    output_schema: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    execution_config: Mapped[dict] = mapped_column(
        JSON, nullable=False, default=dict
    )  # e.g. {"mode": "hybrid", "agent_id": "fault_investigator"}
    capabilities: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    agent_id: Mapped[str | None] = mapped_column(String(128), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)


class Agent(Base):
    """Agent configuration: model, prompt, allowed tools."""

    __tablename__ = "agents"

    id: Mapped[str] = mapped_column(String(128), primary_key=True)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False, default="openai")
    model: Mapped[str] = mapped_column(String(128), nullable=False, default="gpt-4o-mini")
    system_prompt: Mapped[str] = mapped_column(Text, nullable=False, default="")
    temperature: Mapped[float] = mapped_column(default=0.0)
    allowed_tools: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    # Per-agent session-history limits (docs/sessions.md): {"max_turns",
    # "max_tokens"} or NULL (use the global caps). Seeded from the
    # agent YAML's session_history block; pinned into the AgentVersion
    # snapshot, so a limit change creates a new version on re-seed.
    session_history: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow, onupdate=_utcnow)


class AgentVersion(Base):
    """Gọi từ: app/services/agent_version_service.py::create_version_async"""

    __tablename__ = "agent_versions"

    # One row per (agent, version): without this, two snapshots could
    # claim the same version number and rollback/activation would be
    # ambiguous. The service creates versions as max+1, so duplicates
    # should not exist; the constraint is the backstop (migration 0002).
    __table_args__ = (UniqueConstraint("agent_id", "version"),)

    id: Mapped[str] = mapped_column(String(256), primary_key=True)
    agent_id: Mapped[str] = mapped_column(
        String(128), ForeignKey("agents.id"), nullable=False, index=True
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)
    prompt_text: Mapped[str] = mapped_column(Text, nullable=False, default="")
    prompt_registry_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    provider: Mapped[str] = mapped_column(String(64), nullable=False, default="openai")
    model: Mapped[str] = mapped_column(String(128), nullable=False, default="gpt-4o-mini")
    temperature: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    allowed_tools: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    tool_manifest: Mapped[list] = mapped_column(JSON, nullable=False, default=list)
    manifest_sha256: Mapped[str] = mapped_column(String(64), nullable=False, default="")
    git_sha: Mapped[str | None] = mapped_column(String(64), nullable=True)
    # Pinned per-agent session-history limits (see Agent.session_history).
    session_history: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    source: Mapped[str] = mapped_column(String(64), nullable=False, default="seed")
    is_active: Mapped[bool] = mapped_column(default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
