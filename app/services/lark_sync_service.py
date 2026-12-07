"""Lark user-sync service — HTTP client to the user service.

Extracted from ``app/routers/lark.py`` (Phase 3): the four helpers
below used to live in the router file; the router now imports them
and keeps only the endpoint orchestration (resolution order, profile
store, response shape).

Error contract (Phase 6): these helpers raise domain exceptions
(``app.core.exceptions.UserServiceError`` family) — the user service
is an HTTP dependency and its failures (unreachable → 502, disabled
account → 403, missing service key → 503) map to those exact HTTP
errors in the lark router via ``raise_mapped``. Status codes and
detail strings are byte-identical to the ``HTTPException``s raised
before Phase 6.

Two helpers deliberately stay in the router: ``_store_profile`` and
``_sync_read``. Tests monkeypatch ``app.routers.lark``
``_user_service_update_profile`` (``tests/test_lark_sync.py``,
``tests/test_lark_thread_identity.py``) and ``_store_profile`` must
resolve that name in the router module for the patch to take effect;
``_sync_read`` is response mapping, which routers own.

Phase 5b: async only — the helpers use ``httpx.AsyncClient`` (one
client per call, same 5 s timeout, same URLs/headers/status mapping
as the sync ``httpx.get/post/patch`` one-shots they replace). Their
only caller is the lark router, which awaits them (tolerating the
sync fakes tests patch onto the router module — see
``app/routers/lark.py``); no test, runtime, worker, seed or script
calls them synchronously, so no sync-compat wrapper is provided.
"""

from __future__ import annotations

import logging

import httpx

from app.config import settings
from app.core.exceptions import (
    UserAccountDisabledError,
    UserServiceError,
    UserServiceNotConfiguredError,
    UserServiceOperationError,
    UserServiceUnreachableError,
)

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
    """Attach one more identity to a user (POST /admin/users/{id}/identities).

    Idempotent on the service (200 when already linked). A 409 means
    the identity belongs to a different user — the two accounts are
    NOT merged (that needs a manual decision), but the link is
    best-effort: the sync still serves the user it resolved, and the
    split is logged so it can be fixed by hand. This is the live
    state after an app switch: the old-app row and the new-app row
    each own one open_id, and neither may steal the other's.
    """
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
