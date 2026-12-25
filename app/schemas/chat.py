"""Schemas of ``POST /chat``."""

from __future__ import annotations

from pydantic import BaseModel, Field

MAX_MESSAGE_CHARS = 20_000
MAX_CONTEXT_CHARS = 20_000


class ChatRequest(BaseModel):
    mission_id: str
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    # What the turn needs besides the message: who is asking, earlier turns.
    context: str = Field(default="", max_length=MAX_CONTEXT_CHARS)
    chat_id: str = Field(default="", max_length=128)


class ChatResponse(BaseModel):
    reply: str
    run_id: str
    tools_used: list[str] = Field(default_factory=list)
    cost_usd: float = 0.0
