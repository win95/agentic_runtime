"""Permission grants shared by the API router and the manage CLI."""

from __future__ import annotations

import secrets

from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from services.user_service.auth import hash_password
from services.user_service.models import PERMISSIONS, User, UserPermission


class PermissionError_(ValueError):
    """Unknown permission or bad email."""


def check_permission(name: str) -> str:
    name = (name or "").strip()
    if name not in PERMISSIONS:
        raise PermissionError_(f"unknown permission {name!r}; one of {sorted(PERMISSIONS)}")
    return name


def find_user(db: Session, email: str) -> User | None:
    email = (email or "").strip().lower()
    return (
        db.query(User)
        .filter(or_(func.lower(User.email) == email, func.lower(User.contact_email) == email))
        .first()
    )


def user_permissions(db: Session, user_id: str) -> list[str]:
    rows = db.query(UserPermission.permission).filter(UserPermission.user_id == user_id).all()
    return sorted(r[0] for r in rows)


def grant(db: Session, email: str, permission: str, granted_by: str | None = None) -> User:
    """Grant; creates the user (no password login) when the email is new."""
    permission = check_permission(permission)
    email = (email or "").strip().lower()
    if "@" not in email:
        raise PermissionError_("email không hợp lệ")
    user = find_user(db, email)
    if user is None:
        user = User(email=email, password_hash=hash_password(secrets.token_hex(32)), role="user")
        db.add(user)
        db.flush()
    if db.get(UserPermission, (user.id, permission)) is None:
        db.add(UserPermission(user_id=user.id, permission=permission, granted_by=granted_by))
    db.commit()
    db.refresh(user)
    return user


def revoke(db: Session, email: str, permission: str) -> bool:
    permission = check_permission(permission)
    user = find_user(db, email)
    if user is None:
        return False
    row = db.get(UserPermission, (user.id, permission))
    if row is None:
        return False
    db.delete(row)
    db.commit()
    return True


def holders(db: Session, permission: str | None = None) -> dict[str, list[dict]]:
    """{permission: [{email, display_name, user_id}]} for active users."""
    q = db.query(UserPermission, User).join(User, User.id == UserPermission.user_id).filter(User.is_active.is_(True))
    if permission:
        q = q.filter(UserPermission.permission == check_permission(permission))
    out: dict[str, list[dict]] = {p: [] for p in ([permission] if permission else PERMISSIONS)}
    for perm, user in q.all():
        out.setdefault(perm.permission, []).append(
            {
                "email": (user.contact_email or user.email).lower(),
                "display_name": user.display_name or "",
                "user_id": user.id,
                "granted_by": perm.granted_by or "",
            }
        )
    return out
