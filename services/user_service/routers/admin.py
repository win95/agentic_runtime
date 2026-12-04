"""Admin routes: list users, enable / disable a user, create a user
with a linked external identity, look a user up by identity.

An admin cannot disable their own account — that would lock the system
out of its last admin with no way back except direct DB access.

The identity endpoints (POST /admin/users, GET /admin/users/by-identity)
are service-to-service only (X-Service-Key, see
services/user_service/dependencies.py): the platform's Lark sync calls
them. They are NOT for human admins — a human admin creates users
through /auth/register.
"""

from __future__ import annotations

import logging
import secrets
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Response
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from services.user_service import schemas
from services.user_service.auth import hash_password
from services.user_service.db import get_db
from services.user_service.dependencies import require_admin, require_service_key
from services.user_service.models import TasklistMembership, User, UserIdentity

logger = logging.getLogger(__name__)

router = APIRouter(tags=["admin"])


def _require_active(user: User) -> None:
    """A disabled account must not be (re)linked or returned by sync.

    The JWT path rejects disabled users with 401 (dependencies.py);
    these service-key endpoints use 403 — the caller is
    authenticated, the target account is disabled.
    """
    if not user.is_active:
        raise HTTPException(status_code=403, detail="User account is disabled")


@router.get("/admin/users", response_model=list[schemas.UserRead])
def list_users(
    db: Session = Depends(get_db),
    _admin: User = Depends(require_admin),
):
    return db.query(User).order_by(User.created_at).all()


@router.patch("/admin/users/{user_id}", response_model=schemas.UserRead)
def update_user(
    user_id: str,
    payload: schemas.UserUpdate,
    db: Session = Depends(get_db),
    admin: User = Depends(require_admin),
):
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    if user.id == admin.id and not payload.is_active:
        raise HTTPException(
            status_code=400, detail="An admin cannot disable their own account"
        )
    user.is_active = payload.is_active
    db.commit()
    db.refresh(user)
    return user


@router.post(
    "/admin/users", response_model=schemas.UserRead, status_code=201,
    dependencies=[Depends(require_service_key)],
)
def create_user_with_identity(
    payload: schemas.AdminUserCreate,
    response: Response,
    db: Session = Depends(get_db),
):
    """Create a user + link one external identity, idempotently.

    Called by the platform's Lark sync (agent_lark_me, D-LARK-11):
    a Lark user chatting with the bot gets a platform account on first
    contact. Idempotent — a second sync for the same identity returns
    the same user (200), so concurrent syncs cannot create duplicates:
    the (provider, external_id) pair and the email are both unique,
    and an IntegrityError on the insert falls back to re-reading the
    row the other request just wrote.
    """
    email = payload.email.strip().lower()
    provider = payload.provider.strip()
    external_id = payload.external_id.strip()
    if not provider or not external_id:
        raise HTTPException(
            status_code=422, detail="provider and external_id must not be empty"
        )
    existing = (
        db.query(UserIdentity)
        .filter(
            UserIdentity.provider == provider,
            UserIdentity.external_id == external_id,
        )
        .first()
    )
    if existing is not None:
        user = db.get(User, existing.user_id)
        if user is None:  # identity without a user — cannot happen (FK)
            raise HTTPException(status_code=500, detail="Identity has no user")
        _require_active(user)
        response.status_code = 200
        return user
    user = db.query(User).filter(User.email == email).first()
    if user is not None:
        # Email already registered (e.g. the user signed up by hand):
        # attach the identity to that account instead of a second one.
        # A disabled account is not linked — it stays unusable.
        _require_active(user)
        db.add(UserIdentity(provider=provider, external_id=external_id, user_id=user.id))
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            existing = (
                db.query(UserIdentity)
                .filter(
                    UserIdentity.provider == provider,
                    UserIdentity.external_id == external_id,
                )
                .first()
            )
            if existing is None:
                raise
            user = db.get(User, existing.user_id)
        response.status_code = 200
        return user
    # New user: a random unusable password hash — a synced user never
    # logs in with a password (login is via Lark, or not at all).
    user = User(
        email=email,
        password_hash=hash_password(secrets.token_hex(32)),
        role=payload.role if payload.role in ("user", "admin") else "user",
    )
    db.add(user)
    db.flush()  # assigns user.id before the identity row
    db.add(UserIdentity(provider=provider, external_id=external_id, user_id=user.id))
    try:
        db.commit()
    except IntegrityError:
        # Lost a race with a concurrent sync for the same user — the
        # other request's row is the answer; re-read it.
        db.rollback()
        existing = (
            db.query(UserIdentity)
            .filter(
                UserIdentity.provider == provider,
                UserIdentity.external_id == external_id,
            )
            .first()
        )
        if existing is None:
            raise
        user = db.get(User, existing.user_id)
        response.status_code = 200
        return user
    db.refresh(user)
    return user


@router.get(
    "/admin/users/by-identity",
    response_model=schemas.UserRead,
    dependencies=[Depends(require_service_key)],
)
def get_user_by_identity(
    provider: str,
    external_id: str,
    db: Session = Depends(get_db),
):
    """Look a user up by a linked external identity (Lark open_id)."""
    identity = (
        db.query(UserIdentity)
        .filter(
            UserIdentity.provider == provider.strip(),
            UserIdentity.external_id == external_id.strip(),
        )
        .first()
    )
    if identity is None:
        raise HTTPException(status_code=404, detail="Identity not found")
    user = db.get(User, identity.user_id)
    if user is None:
        raise HTTPException(status_code=500, detail="Identity has no user")
    _require_active(user)
    return user


@router.post(
    "/admin/users/{user_id}/identities",
    response_model=schemas.UserRead,
    status_code=201,
    dependencies=[Depends(require_service_key)],
)
def link_identity_to_user(
    user_id: str,
    payload: schemas.AdminIdentityCreate,
    response: Response,
    db: Session = Depends(get_db),
):
    """Link one more external identity to an existing user.

    Called by the platform's Lark sync (agent_lark_me): after a user
    is resolved by one identity (open_id or union_id), the other
    identity is attached here so the next sync from the other Lark
    app resolves to the same user. Idempotent — linking an identity
    the user already holds returns the user (200). A 409 means the
    identity belongs to a different user: the caller must NOT merge
    the two accounts silently.
    """
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    _require_active(user)
    provider = payload.provider.strip()
    external_id = payload.external_id.strip()
    if not provider or not external_id:
        raise HTTPException(
            status_code=422, detail="provider and external_id must not be empty"
        )
    existing = (
        db.query(UserIdentity)
        .filter(
            UserIdentity.provider == provider,
            UserIdentity.external_id == external_id,
        )
        .first()
    )
    if existing is not None:
        if existing.user_id != user.id:
            raise HTTPException(
                status_code=409, detail="Identity already linked to another user"
            )
        response.status_code = 200
        return user
    db.add(UserIdentity(provider=provider, external_id=external_id, user_id=user.id))
    try:
        db.commit()
    except IntegrityError:
        # Lost a race with a concurrent link for the same identity.
        db.rollback()
        existing = (
            db.query(UserIdentity)
            .filter(
                UserIdentity.provider == provider,
                UserIdentity.external_id == external_id,
            )
            .first()
        )
        if existing is None:
            raise
        if existing.user_id != user.id:
            raise HTTPException(
                status_code=409, detail="Identity already linked to another user"
            )
        response.status_code = 200
        return user
    db.refresh(user)
    return user


@router.patch(
    "/admin/users/{user_id}/profile",
    response_model=schemas.UserRead,
    dependencies=[Depends(require_service_key)],
)
def update_user_profile(
    user_id: str,
    payload: schemas.UserProfileUpdate,
    db: Session = Depends(get_db),
):
    """Store the profile the platform's Lark sync read from the
    contact API. Blank strings are stored as NULL; ``None`` fields are
    left unchanged."""
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    _require_active(user)
    if payload.display_name is not None:
        user.display_name = payload.display_name.strip() or None
    if payload.contact_email is not None:
        user.contact_email = payload.contact_email.strip().lower() or None
    user.profile_synced_at = datetime.now(timezone.utc).replace(tzinfo=None)
    db.commit()
    db.refresh(user)
    return user


@router.get(
    "/admin/users/{user_id}/profile",
    response_model=schemas.UserProfileRead,
    dependencies=[Depends(require_service_key)],
)
def get_user_profile(user_id: str, db: Session = Depends(get_db)):
    """A user + its linked identities, for the agent's identity line."""
    user = db.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=404, detail="User not found")
    _require_active(user)
    identities = (
        db.query(UserIdentity)
        .filter(UserIdentity.user_id == user.id)
        .order_by(UserIdentity.created_at)
        .all()
    )
    return schemas.UserProfileRead(
        id=user.id,
        email=user.email,
        role=user.role,
        is_active=user.is_active,
        created_at=user.created_at,
        display_name=user.display_name,
        contact_email=user.contact_email,
        identities=[
            schemas.UserIdentityRead(
                provider=i.provider, external_id=i.external_id, user_id=i.user_id
            )
            for i in identities
        ],
    )


@router.post(
    "/admin/lark/tasklist-memberships",
    response_model=schemas.TasklistMembershipSyncRead,
    dependencies=[Depends(require_service_key)],
)
def sync_tasklist_memberships(
    payload: schemas.TasklistMembershipSync,
    db: Session = Depends(get_db),
):
    """Replace the synced member set of one Lark tasklist (option A).

    Called by agent_lark_me's sync loop (``mode == sync_membership``)
    once per tasklist, with the member open_ids the run harvested
    from that tasklist's tasks. Replace-set, idempotent: a second
    sync with the same list adds and removes nothing (``kept`` counts
    the members still listed, whose ``last_seen_at`` is refreshed).
    Members are Lark open_ids only — the endpoint stores no link to
    a platform user (option B, not built). The sync is per-tasklist:
    it never touches another tasklist's rows.

    A replace to EMPTY is refused (409) when members are already
    stored for the tasklist: a successful-but-empty read is
    indistinguishable from a truly empty tasklist, so a non-empty →
    empty transition on one read must never wipe stored members
    (round-2 #5). An empty replace is allowed only when nothing is
    stored (a no-op). If a tasklist really became empty, clear it
    out of band (direct DB delete) — the sync cannot prove it.
    """
    tasklist_guid = payload.tasklist_guid.strip()
    if not tasklist_guid:
        raise HTTPException(
            status_code=422, detail="tasklist_guid must not be empty"
        )
    wanted: list[str] = []
    seen: set[str] = set()
    for member_id in payload.member_open_ids:
        member_id = str(member_id).strip()
        if not member_id or member_id in seen:
            continue
        seen.add(member_id)
        wanted.append(member_id)
    wanted_set = set(wanted)
    # Naive UTC, like the model's _utcnow default (models.py).
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    existing_rows = (
        db.query(TasklistMembership)
        .filter(TasklistMembership.tasklist_guid == tasklist_guid)
        .all()
    )
    existing_ids = {row.member_open_id for row in existing_rows}
    if not wanted_set and existing_ids:
        # Fail-closed, checked here (not in the caller) so the
        # decision is atomic with the rows it protects: no
        # read-then-write race between a check and this replace.
        logger.warning(
            "Refusing empty replace for tasklist %s: %d member(s) "
            "stored — a single empty read cannot prove the tasklist "
            "is empty",
            tasklist_guid,
            len(existing_ids),
        )
        raise HTTPException(
            status_code=409,
            detail=(
                f"refusing empty replace for tasklist '{tasklist_guid}': "
                f"{len(existing_ids)} member(s) stored — a single "
                "empty read cannot prove the tasklist is empty"
            ),
        )
    to_add = wanted_set - existing_ids
    to_remove = existing_ids - wanted_set
    kept = existing_ids & wanted_set
    if to_remove:
        db.query(TasklistMembership).filter(
            TasklistMembership.tasklist_guid == tasklist_guid,
            TasklistMembership.member_open_id.in_(sorted(to_remove)),
        ).delete(synchronize_session=False)
    for member_id in sorted(to_add):
        db.add(
            TasklistMembership(
                tasklist_guid=tasklist_guid,
                member_open_id=member_id,
                last_seen_at=now,
            )
        )
    for row in existing_rows:
        if row.member_open_id in kept:
            row.last_seen_at = now
    db.commit()
    return schemas.TasklistMembershipSyncRead(
        tasklist_guid=tasklist_guid,
        added=len(to_add),
        removed=len(to_remove),
        kept=len(kept),
        member_count=len(wanted_set),
    )
