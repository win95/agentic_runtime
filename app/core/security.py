"""API-key auth + JWT user auth + mission authorization."""

from __future__ import annotations

import logging
import secrets

import jwt
from fastapi import Header, HTTPException

from infra.config import settings

logger = logging.getLogger(__name__)
_warned = False


async def require_api_key(x_api_key: str | None = Header(default=None)) -> str | None:
    """Dependency: require a valid API key unless auth is disabled."""
    global _warned
    expected = settings.api_key
    if not expected:
        if settings.environment != "dev":
            raise HTTPException(
                status_code=401,
                detail="API_KEY is not configured (ENVIRONMENT != dev)",
            )
        if not _warned:
            logger.warning("API_KEY is empty — API-key auth is DISABLED (dev only).")
            _warned = True
        return None
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return x_api_key


def decode_bearer_token(authorization: str | None) -> dict | None:
    """Verify a ``Bearer <JWT>`` header from the user service."""
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    if not settings.jwt_secret:
        return None
    try:
        return jwt.decode(
            authorization[7:], settings.jwt_secret, algorithms=["HS256"]
        )
    except jwt.InvalidTokenError:
        raise HTTPException(status_code=401, detail="Invalid or expired token")


async def get_current_user(
    authorization: str | None = Header(default=None),
) -> dict | None:
    """Dependency: the JWT user payload, or None for a service-key call."""
    return decode_bearer_token(authorization)


async def require_jwt_user(
    authorization: str | None = Header(default=None),
) -> dict:
    """Dependency: a valid user JWT — API keys are NOT accepted."""
    user = decode_bearer_token(authorization)
    if user is None:
        raise HTTPException(
            status_code=401, detail="Missing or invalid Bearer token"
        )
    return user


async def require_api_key_or_user(
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict | None:
    """Dependency: accept either a valid user JWT or the service API key."""
    user = decode_bearer_token(authorization)
    if user is not None:
        return user
    await require_api_key(x_api_key)
    return None


def require_own_execution(execution, user: dict | None) -> None:
    """A JWT user may only touch their own executions."""
    if user is not None and getattr(execution, "user_id", None) != user.get("sub"):
        raise HTTPException(status_code=404, detail="Execution not found")


def require_mission_for_role(user: dict | None, mission_id: str) -> None:
    """Refuse a mission the caller's role may not run."""
    if user is None:
        return
    if user.get("role", "user") == "admin":
        return
    from runtime.harness.registry import user_runnable_mission_ids

    if mission_id not in user_runnable_mission_ids():
        raise HTTPException(status_code=404, detail="Mission not found")
