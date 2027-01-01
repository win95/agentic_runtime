"""Lark user-sync service — HTTP client to the user service."""

from __future__ import annotations

import logging

import httpx

from app.core.exceptions import (
    UserAccountDisabledError,
    UserServiceError,
    UserServiceNotConfiguredError,
    UserServiceOperationError,
    UserServiceUnreachableError,
)
from infra.config import settings

logger = logging.getLogger(__name__)

_USER_SERVICE_TIMEOUT_SECONDS = 5.0


def _user_service_headers() -> dict[str, str]:
    if not settings.user_service_api_key:
        raise UserServiceNotConfiguredError()
    return {"X-Service-Key": settings.user_service_api_key}


async def get_by_identity(provider: str, external_id: str) -> dict | None:
    """The linked user, or None when the identity is unknown."""
    url = f"{settings.user_service_url.rstrip('/')}/admin/users/by-identity"
    try:
        async with httpx.AsyncClient(
            timeout=_USER_SERVICE_TIMEOUT_SECONDS
        ) as client:
            resp = await client.get(
                url,
                params={"provider": provider, "external_id": external_id},
                headers=_user_service_headers(),
            )
    except httpx.RequestError as exc:
        raise UserServiceUnreachableError(exc) from exc
    if resp.status_code == 404:
        return None
    if resp.status_code == 403:
        # The user service refuses disabled accounts (P1-5) — pass
        # that through instead of masking it as a 502.
        raise UserAccountDisabledError()
    if resp.status_code != 200:
        raise UserServiceOperationError("lookup", resp.status_code)
    return resp.json()


async def create_user(email: str, provider: str, external_id: str) -> dict:
    """Create a user + link the identity (idempotent on the service)."""
    url = f"{settings.user_service_url.rstrip('/')}/admin/users"
    try:
        async with httpx.AsyncClient(
            timeout=_USER_SERVICE_TIMEOUT_SECONDS
        ) as client:
            resp = await client.post(
                url,
                json={
                    "email": email,
                    "provider": provider,
                    "external_id": external_id,
                    "role": "user",
                },
                headers=_user_service_headers(),
            )
    except httpx.RequestError as exc:
        raise UserServiceUnreachableError(exc) from exc
    if resp.status_code not in (200, 201):
        if resp.status_code == 403:
            raise UserAccountDisabledError()
        raise UserServiceOperationError("create", resp.status_code)
    return {"user": resp.json(), "created": resp.status_code == 201}


async def link_identity(user_id: str, provider: str, external_id: str) -> None:
    """Attach one more identity to a user (POST /admin/users/{id}/identities)."""
    url = f"{settings.user_service_url.rstrip('/')}/admin/users/{user_id}/identities"
    try:
        async with httpx.AsyncClient(
            timeout=_USER_SERVICE_TIMEOUT_SECONDS
        ) as client:
            resp = await client.post(
                url,
                json={"provider": provider, "external_id": external_id},
                headers=_user_service_headers(),
            )
    except httpx.RequestError as exc:
        raise UserServiceUnreachableError(exc) from exc
    if resp.status_code in (200, 201):
        return
    if resp.status_code == 403:
        raise UserAccountDisabledError()
    if resp.status_code == 409:
        logger.warning(
            "Lark identity %s:%s belongs to another user — not linking "
            "to user %s; accounts stay split until merged by hand",
            provider,
            external_id,
            user_id,
        )
        return
    raise UserServiceOperationError("link", resp.status_code)


async def update_profile(
    user_id: str, display_name: str, contact_email: str
) -> dict | None:
    """PATCH /admin/users/{id}/profile. None on any failure (logged)."""
    url = f"{settings.user_service_url.rstrip('/')}/admin/users/{user_id}/profile"
    body: dict = {}
    if display_name:
        body["display_name"] = display_name
    if contact_email:
        body["contact_email"] = contact_email
    try:
        async with httpx.AsyncClient(
            timeout=_USER_SERVICE_TIMEOUT_SECONDS
        ) as client:
            resp = await client.patch(
                url,
                json=body,
                headers=_user_service_headers(),
            )
    except (httpx.RequestError, UserServiceError) as exc:
        logger.warning("Lark profile store failed for user %s: %s", user_id, exc)
        return None
    if resp.status_code != 200:
        logger.warning(
            "Lark profile store failed for user %s: HTTP %s", user_id, resp.status_code
        )
        return None
    return resp.json()
