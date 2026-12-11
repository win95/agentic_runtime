"""Lark user sync — POST /lark/users/sync (agent_lark_me, D-LARK-11)."""

from __future__ import annotations

import inspect
import logging

from fastapi import APIRouter, Depends, HTTPException

from app.core.exceptions import raise_mapped
from app.core.security import require_api_key
from app.schemas.misc import LarkUserSyncCreate, LarkUserSyncRead
from app.services import lark_sync_service

logger = logging.getLogger(__name__)

# The user-service HTTP helpers live in lark_sync_service; the router
# re-exports them under their legacy private names so the endpoint
# below (and the tests that monkeypatch these module globals) keep
# resolving them here.
_user_service_get_by_identity = lark_sync_service.get_by_identity
_user_service_create_user = lark_sync_service.create_user
_user_service_link_identity = lark_sync_service.link_identity
_user_service_update_profile = lark_sync_service.update_profile

router = APIRouter(
    prefix="/lark",
    tags=["lark"],
    dependencies=[Depends(require_api_key)],
)


async def _maybe_await(result):
    """Await a helper result only when it is awaitable."""
    if inspect.isawaitable(result):
        return await result
    return result


async def _call_mapped(fn):
    """Call a user-service helper and map its domain errors to HTTP."""
    try:
        return await _maybe_await(fn())
    except Exception as exc:  # noqa: BLE001 — map domain errors, pass others through
        raise_mapped(exc)


async def _store_profile(user: dict, display_name: str, contact_email: str) -> dict:
    """Store the profile the frame read from the Lark contact API."""
    try:
        display_name = " ".join((display_name or "").split())
        contact_email = (contact_email or "").strip().lower()
        if not display_name and not contact_email:
            return user
        if (
            (not display_name or display_name == (user.get("display_name") or ""))
            and (not contact_email or contact_email == (user.get("contact_email") or ""))
        ):
            return user
        updated = await _maybe_await(
            _user_service_update_profile(user["id"], display_name, contact_email)
        )
        return {**user, **updated} if updated else user
    except Exception as exc:  # noqa: BLE001 — storing never breaks sync
        logger.warning("Lark profile store raised: %s", exc)
        return user


def _sync_read(user: dict, *, created: bool) -> LarkUserSyncRead:
    return LarkUserSyncRead(
        user_id=user["id"],
        email=user["email"],
        created=created,
        display_name=user.get("display_name") or None,
        contact_email=user.get("contact_email") or None,
    )


# exclude_none: the profile keys appear only once a profile exists, so
# the response stays byte-identical for callers of the pre-profile API.
@router.post(
    "/users/sync",
    response_model=LarkUserSyncRead,
    response_model_exclude_none=True,
)
async def sync_lark_user(payload: LarkUserSyncCreate):
    """Resolve a Lark sender to a platform user (lazy, idempotent)."""
    provider = (payload.provider or "").strip()
    external_id = (payload.external_id or "").strip()
    if provider != "lark":
        raise HTTPException(
            status_code=422, detail=f"unsupported provider: {provider!r}"
        )
    if not external_id:
        raise HTTPException(status_code=422, detail="external_id must not be empty")
    union_id = (payload.union_id or "").strip() or None
    profile_name = payload.display_name or ""
    profile_email = payload.contact_email or ""
    union_external_id = f"union:{union_id}" if union_id else None

    def _linked_or_403(linked: dict | None) -> dict | None:
        # Defense in depth (P1-5): the user service refuses disabled
        # accounts itself, but a stale one could still return one.
        if linked is not None and linked.get("is_active", True) is False:
            raise HTTPException(status_code=403, detail="user account is disabled")
        return linked

    if union_external_id:
        linked = _linked_or_403(
            await _call_mapped(
                lambda: _user_service_get_by_identity(
                    provider, union_external_id
                )
            )
        )
        if linked is not None:
            await _call_mapped(
                lambda: _user_service_link_identity(
                    linked["id"], provider, external_id
                )
            )
            return _sync_read(
                await _store_profile(linked, profile_name, profile_email),
                created=False,
            )
    linked = _linked_or_403(
        await _call_mapped(
            lambda: _user_service_get_by_identity(provider, external_id)
        )
    )
    if linked is not None:
        if union_external_id:
            await _call_mapped(
                lambda: _user_service_link_identity(
                    linked["id"], provider, union_external_id
                )
            )
        return _sync_read(
            await _store_profile(linked, profile_name, profile_email),
            created=False,
        )
    email = (payload.email or "").strip().lower()
    if not email:
        # D-LARK-12 default: synthetic address; real name/email
        # enrichment (contact scope) is a later step, not v1.
        email = f"lark-{external_id}@lark.local"
    created = await _call_mapped(
        lambda: _user_service_create_user(email, provider, external_id)
    )
    user = created["user"]
    if union_external_id:
        await _call_mapped(
            lambda: _user_service_link_identity(
                user["id"], provider, union_external_id
            )
        )
    logger.info(
        "Lark user synced: provider=%s user_id=%s created=%s",
        provider, user["id"], created["created"],
    )
    return _sync_read(
        await _store_profile(user, profile_name, profile_email),
        created=created["created"],
    )
