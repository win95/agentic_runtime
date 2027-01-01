"""Redis-backed sliding-window rate limit (fast router)."""

from __future__ import annotations

import itertools
import logging
import time

import redis

from infra.config import settings

logger = logging.getLogger(__name__)

_client: redis.Redis | None = None
_counter = itertools.count()


def _redis_client() -> redis.Redis:
    global _client
    if _client is None:
        _client = redis.Redis.from_url(
            settings.celery_broker_url, decode_responses=True
        )
    return _client


def _check_redis(client, key: str, limit: int, window_seconds: int) -> bool:
    now = time.monotonic()
    client.zremrangebyscore(key, 0, now - window_seconds)
    if client.zcard(key) >= limit:
        return False
    member = f"{time.monotonic_ns()}-{next(_counter)}"
    client.zadd(key, {member: now})
    client.expire(key, window_seconds)
    return True


ROUTER_LIMIT = 300
ROUTER_WINDOW_SECONDS = 60
_ROUTER_KEY_PREFIX = "ratelimit:router:"


def check_router_rate_limit(mission_id: str) -> bool:
    """True when the mission may call the fast router (300 req/min)."""
    try:
        return _check_redis(
            _redis_client(),
            f"{_ROUTER_KEY_PREFIX}{mission_id}",
            ROUTER_LIMIT,
            ROUTER_WINDOW_SECONDS,
        )
    except Exception:
        logger.warning(
            "router rate limit unavailable — fail-open (allowing request)",
            exc_info=True,
        )
        return True
