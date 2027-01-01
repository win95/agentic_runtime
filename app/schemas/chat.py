"""Schemas of ``POST /chat``."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

MAX_MESSAGE_CHARS = 20_000
MAX_CONTEXT_CHARS = 20_000
MAX_ATTACHMENTS = 3
MAX_ATTACHMENT_B64_CHARS = 8 * 1024 * 1024  # about 6 MB of file


class ChatAttachment(BaseModel):
    """A picture or PDF the model looks at itself, for this turn only."""

    name: str = Field(default="file", max_length=255)
    mime: Literal["image/png", "image/jpeg", "image/gif", "image/webp", "application/pdf"]
    data: str = Field(min_length=1, max_length=MAX_ATTACHMENT_B64_CHARS)  # base64


class ChatRequest(BaseModel):
    mission_id: str
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    # What the turn needs besides the message: who is asking, earlier turns.
    context: str = Field(default="", max_length=MAX_CONTEXT_CHARS)
    chat_id: str = Field(default="", max_length=128)
    # Who is asking, as the caller verified it. File tools only ever act for
    # this person; without it they are not offered.
    user_email: str = Field(default="", max_length=254)
    attachments: list[ChatAttachment] = Field(default_factory=list, max_length=MAX_ATTACHMENTS)


class ChatResponse(BaseModel):
    reply: str
    run_id: str
    tools_used: list[str] = Field(default_factory=list)
    cost_usd: float = 0.0
