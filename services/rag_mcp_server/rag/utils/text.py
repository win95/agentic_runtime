"""Text hygiene helpers for RAG service (copied from platform runtime.security)."""

from __future__ import annotations

import re

MAX_TEXT_FIELD_CHARS = 2000
MAX_DOCUMENT_CONTENT_CHARS = 4000
_LONG_TEXT_FIELDS = {"content": MAX_DOCUMENT_CONTENT_CHARS, "text": MAX_DOCUMENT_CONTENT_CHARS}


def truncate_text(value: str, max_chars: int = MAX_TEXT_FIELD_CHARS) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip() + " … (truncated)"


def clean_text_fields(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        if isinstance(value, str):
            out[key] = truncate_text(value, _LONG_TEXT_FIELDS.get(key, MAX_TEXT_FIELD_CHARS))
        else:
            out[key] = value
    return out