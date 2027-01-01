"""Shared pagination helpers."""

from __future__ import annotations

from fastapi import Query

DEFAULT_LIMIT = 50
MIN_LIMIT = 1
MAX_LIMIT = 100


def pagination_limit(default: int = DEFAULT_LIMIT) -> int:
    """The ``limit`` query parameter for an endpoint that paginates."""
    return Query(default=default, ge=MIN_LIMIT, le=MAX_LIMIT)
