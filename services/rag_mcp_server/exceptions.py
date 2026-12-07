"""Small HTTP helpers for RAG REST routes."""

from __future__ import annotations

from typing import TypeVar

from fastapi import HTTPException

T = TypeVar("T")


def require_found(obj: T | None, detail: str) -> T:
    if obj is None:
        raise HTTPException(status_code=404, detail=detail)
    return obj