"""CRM authorization API (service key): Staff snapshot sync + decisions."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from services.user_service import crm_authz, crm_staff, schemas
from services.user_service.db import get_db
from services.user_service.dependencies import require_service_key
from services.user_service.models import CrmStaff

router = APIRouter(tags=["crm-authz"], dependencies=[Depends(require_service_key)])


@router.put("/admin/crm/staff")
def sync_staff(payload: schemas.CrmStaffSync, db: Session = Depends(get_db)):
    """Replace the Staff snapshot (lark-frame StaffSync). Empty over stored = 409."""
    try:
        return crm_staff.replace_snapshot(db, [i.model_dump() for i in payload.items])
    except crm_staff.EmptySnapshotError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.get("/admin/crm/staff")
def list_staff(db: Session = Depends(get_db)):
    rows = db.query(CrmStaff).order_by(CrmStaff.dept, CrmStaff.name).all()
    return {
        **crm_staff.snapshot_info(db),
        "items": [crm_authz._person(db, r) for r in rows],
    }


@router.get("/authz/crm/subject")
def get_subject(email: str = "", open_id: str = "", db: Session = Depends(get_db)):
    if not email and not open_id:
        raise HTTPException(status_code=422, detail="email or open_id required")
    return crm_authz.subject(db, email=email, open_id=open_id)


@router.post("/authz/crm/check")
def post_check(payload: schemas.CrmAuthzCheck, db: Session = Depends(get_db)):
    try:
        return crm_authz.check(
            db,
            action=payload.action,
            requester=payload.requester.model_dump(),
            owner=payload.owner.model_dump() if payload.owner else None,
            dept=payload.dept,
        )
    except crm_authz.AuthzError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
