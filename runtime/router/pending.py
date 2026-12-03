"""Redis pending-turn store for the fast router.

One list per (mission, session): ``router:pending:{mission_id}:{session_id}``.
Turns are JSON objects (``{"kind": "held"|"fast", "text", "message_id",
"chat_id", "flow_id", "skill", "at", "reply"?}``), appended in time order
(RPUSH). The list TTL (3600s, refreshed on every append) bounds how long
a held turn can wait for a flush or a next turn.

The dedupe marker ``router:exec:{message_id}`` (SET NX EX 3600) guards
against double-execution when the frame times out but the router still
executes, and against Lark redelivery past the frame SeenSet.

The store uses the Celery broker Redis (``CELERY_BROKER_URL``) — the
same Redis the API's rate limiter uses (``app/core/rate_limit.py``).
Callers may pass an explicit client (tests); otherwise a client is
built lazily per call (cheap — ``redis.Redis.from_url`` does not
connect until first use).
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

PENDING_TTL_SECONDS = 3600
EXEC_MARKER_TTL_SECONDS = 3600


def pending_key(mission_id: str, session_id: str) -> str:
    return f"router:pending:{mission_id}:{session_id}"


def exec_marker_key(message_id: str) -> str:
    return f"router:exec:{message_id}"


def broker_redis():
    """Broker Redis client (same server as Celery)."""
    import redis

    from app.config import settings

    return redis.Redis.from_url(settings.celery_broker_url, decode_responses=True)


def _client(client):
    return client if client is not None else broker_redis()


def append_turn(
    mission_id: str,
    session_id: str,
    turn: dict,
    client=None,
) -> int:
    """Append one turn record; returns the list length after append."""
    redis_client = _client(client)
    key = pending_key(mission_id, session_id)
    redis_client.rpush(key, json.dumps(turn, ensure_ascii=False))
    redis_client.expire(key, PENDING_TTL_SECONDS)
    return int(redis_client.llen(key))


def read_turns(mission_id: str, session_id: str, client=None) -> list[dict]:
    """All pending turns, oldest first. Corrupt entries are skipped."""
    redis_client = _client(client)
    turns: list[dict] = []
    for raw in redis_client.lrange(pending_key(mission_id, session_id), 0, -1):
        try:
            turn = json.loads(raw)
        except (TypeError, ValueError):
            logger.warning(
                "Router pending: skipping corrupt turn in %s",
                pending_key(mission_id, session_id),
            )
            continue
        if isinstance(turn, dict):
            turns.append(turn)
    return turns


def clear_turns(mission_id: str, session_id: str, client=None) -> None:
    _client(client).delete(pending_key(mission_id, session_id))


def set_exec_marker(message_id: str, client=None) -> bool:
    """Claim the dedupe marker. True when this caller won the claim."""
    return bool(
        _client(client).set(
            exec_marker_key(message_id), "1", nx=True, ex=EXEC_MARKER_TTL_SECONDS
        )
    )


def has_exec_marker(message_id: str, client=None) -> bool:
    return bool(_client(client).exists(exec_marker_key(message_id)))


def del_exec_marker(message_id: str, client=None) -> None:
    _client(client).delete(exec_marker_key(message_id))


def turn_record(
    *,
    kind: str,
    text: str,
    message_id: str | None,
    chat_id: str,
    flow_id: str | None,
    skill: str | None,
    at: str,
    reply: str | None = None,
    thread: dict | None = None,
) -> dict[str, Any]:
    """One pending-turn record (§5.2 of the design doc).

    ``thread`` carries the turn's Lark thread shape (root_id /
    parent_id / thread_id, non-empty keys only) so a flushed turn is
    answered in the same thread it was asked in."""
    record: dict[str, Any] = {
        "kind": kind,
        "text": text,
        "message_id": message_id,
        "chat_id": chat_id,
        "flow_id": flow_id,
        "skill": skill,
        "at": at,
    }
    if reply is not None:
        record["reply"] = reply
    if thread:
        record["thread"] = dict(thread)
    return record
