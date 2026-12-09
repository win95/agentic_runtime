"""Response envelope — the one shape every ``/api/*`` endpoint returns.

Contract (see ``services/admin_ui/API_CONTRACT.md``)::

    {"data": ..., "source": "<where this was read from>",
     "retrieved_at": "<ISO-8601 UTC>", "unavailable": null | "<why not>"}

Rules the frontend relies on:

- HTTP 200 even when a source is down. A missing DB / Redis / log /
  platform API is reported as ``data`` empty-or-null plus
  ``unavailable`` naming the reason — never a 500, never a crash.
- ``data`` is ``null`` only when *nothing* could be read; partial
  results keep the readable part and name the missing part in
  ``unavailable``.
- No secret value ever appears in ``data`` (see ``sources.py`` —
  secret env vars are reported as set/unset only).
"""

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
