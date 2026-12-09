"""Response envelope — the one shape every ``/api/*`` endpoint returns."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from fastapi.encoders import jsonable_encoder


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def envelope(
    data: Any, source: str, unavailable: str | None = None
) -> dict[str, Any]:
    """Wrap ``data`` in the contract envelope (JSON-safe)."""
    return {
        "data": jsonable_encoder(data),
        "source": source,
        "retrieved_at": now_iso(),
        "unavailable": unavailable,
    }


def join_reasons(reasons: list[str]) -> str | None:
    """``None`` when nothing failed, else the reasons joined for display."""
    reasons = [r for r in reasons if r]
    return "; ".join(reasons) if reasons else None
