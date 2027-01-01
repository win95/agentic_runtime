"""Pydantic schemas — misc."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"
    app: str = "agentic-runtime"
    version: str = "0.1.0"
    environment: str = "dev"
    harness_index_degraded: bool = False


class ModelInfo(BaseModel):
    provider: str
    model: str
    default: bool = False
    note: str = ""


class PolicyCreate(BaseModel):
    id: str
    name: str
    tenant: str = "default"
    allowed_capabilities: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=list)
    max_executions_per_day: int = 100
    is_active: bool = True


class PolicyRead(PolicyCreate):
    created_at: datetime | None = None


class LarkUserSyncCreate(BaseModel):
    # Only "lark" is supported for now; the field exists so the
    # endpoint stays generic if another provider is added later.
    provider: str = "lark"
    # The Lark open_id of the user chatting with the bot.
    external_id: str = Field(min_length=1, max_length=255)
    # The tenant-stable union_id (same human across Lark apps of the
    # tenant). The open_id changes per app; the union_id is what keeps
    # one platform user across an app switch. Optional — without it
    # sync is exactly the old open_id-only flow.
    union_id: str | None = None
    # Email for a new user. Omitted -> the synthetic address
    # lark-<open_id>@lark.local (D-LARK-12 default).
    email: str | None = None
    # Profile the frame read from the Lark contact API (scopes
    # contact:user.base:readonly / contact:user.email:readonly).
    # Stored on the user (not the login email); omitted = unknown.
    display_name: str | None = Field(default=None, max_length=255)
    contact_email: str | None = Field(default=None, max_length=255)


class LarkUserSyncRead(BaseModel):
    user_id: str
    email: str
    # False when the identity was already linked (idempotent re-sync).
    created: bool
    # Profile from the Lark contact API (None until the app has the
    # contact scopes and the lookup succeeded once).
    display_name: str | None = None
    contact_email: str | None = None
