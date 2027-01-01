"""Permission API (service key): who may do what with the bots."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from services.user_service import permissions as perms
from services.user_service.db import get_db
from services.user_service.dependencies import require_service_key
from services.user_service.models import PERMISSIONS

router = APIRouter(tags=["permissions"], dependencies=[Depends(require_service_key)])


@router.get("/admin/permissions")
def list_permissions(db: Session = Depends(get_db)):
    """Every permission with its description and holders."""
    held = perms.holders(db)
    return {
        "permissions": [
            {"name": p, "description": d, "users": held.get(p, [])} for p, d in PERMISSIONS.items()
        ]
    }


@router.get("/admin/permissions/{permission}")
def permission_holders(permission: str, db: Session = Depends(get_db)):
    try:
        return {"permission": permission, "users": perms.holders(db, permission)[permission]}
    except perms.PermissionError_ as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.put("/admin/permissions/{permission}/{email}")
def grant_permission(permission: str, email: str, granted_by: str = "", db: Session = Depends(get_db)):
    try:
        user = perms.grant(db, email, permission, granted_by or None)
    except perms.PermissionError_ as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"email": user.email, "user_id": user.id, "permissions": perms.user_permissions(db, user.id)}


@router.delete("/admin/permissions/{permission}/{email}")
def revoke_permission(permission: str, email: str, db: Session = Depends(get_db)):
    try:
        removed = perms.revoke(db, email, permission)
    except perms.PermissionError_ as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"revoked": removed}
