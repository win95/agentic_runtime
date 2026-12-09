"""Chat/user → mission binding store (Redis, F2)."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

BINDING_TTL_SECONDS = 7 * 24 * 3600


def binding_key(session_id: str) -> str:
    return f"router:mission-binding:{session_id}"


def _client(client):
    if client is not None:
        return client
    from runtime.router.pending import broker_redis

    return broker_redis()


def binding_from_raw(raw) -> dict | None:
    """Parse a stored binding value, or None (never raises)."""
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("Mission binding value corrupt; ignoring")
        return None
    if not isinstance(data, dict) or not data.get("mission_id"):
        return None
    return data


def get_binding(session_id: str, client=None) -> dict | None:
    """Cached binding for this session, or None (never raises)."""
    try:
        raw = _client(client).get(binding_key(session_id))
    except Exception as exc:  # noqa: BLE001 — binding is advisory
        logger.warning("Mission binding read failed: %s", exc)
        return None
    return binding_from_raw(raw)


def set_binding(
    session_id: str,
    mission_id: str,
    source: str,
    client=None,
) -> bool:
    """Cache a chat→mission binding. True when stored (never raises)."""
    record = {
        "mission_id": mission_id,
        "source": source,
        "at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        _client(client).set(
            binding_key(session_id),
            json.dumps(record, ensure_ascii=False),
            ex=BINDING_TTL_SECONDS,
        )
        return True
    except Exception as exc:  # noqa: BLE001 — binding is advisory
        logger.warning("Mission binding write failed: %s", exc)
        return False


def clear_binding(session_id: str, client=None) -> None:
    """Drop a binding (e.g. the user corrected the mission)."""
    try:
        _client(client).delete(binding_key(session_id))
    except Exception as exc:  # noqa: BLE001 — binding is advisory
        logger.warning("Mission binding clear failed: %s", exc)
