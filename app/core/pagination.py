"""Shared pagination helpers.

Only the executions and permissions lists paginate today (limit 50,
1–100). The other list endpoints are unbounded by contract — do not
add pagination to them; this helper only removes the duplication
between the two endpoints that already paginate.
"""

from __future__ import annotations

from fastapi import Query

DEFAULT_LIMIT = 50
MIN_LIMIT = 1
MAX_LIMIT = 100


def pagination_limit(default: int = DEFAULT_LIMIT) -> int:
    """The ``limit`` query parameter for an endpoint that paginates."""
    return Query(default=default, ge=MIN_LIMIT, le=MAX_LIMIT)
