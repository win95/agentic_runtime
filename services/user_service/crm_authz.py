"""CRM authorization: the one place that decides who may do what in the CRM.

lark-frame (who may talk to Agent_CRM) and awing-base (whose data a tool
may read or write) ask here instead of deciding themselves. Facts come from
the CRM Staff snapshot (crm_staff, synced from Lark Base by lark-frame) and
the bot permissions (user_permissions).

Actions:
- ``use_bot``        the requester is an active Staff row.
- ``access_person``  the requester's own data; or the requester is a BU
                     Leader AND (has the owner's Dept, or is named in the
                     owner's "CRM · Leader BU"). Being named there without
                     the BU Leader flag gives no access (same rule as
                     awing-base had).
- ``dept_summary``   a BU Leader, for their own Dept.
"""

from __future__ import annotations

from sqlalchemy import func
from sqlalchemy.orm import Session

from services.user_service import permissions as perms
from services.user_service.models import CrmStaff, CrmStaffLeader

ACTIONS = ("use_bot", "access_person", "dept_summary")


class AuthzError(ValueError):
    """Bad request (unknown action, no requester)."""


def _find(db: Session, email: str = "", open_id: str = "") -> CrmStaff | None:
    email = (email or "").strip().lower()
    open_id = (open_id or "").strip()
    # Several rows may share an email/open_id (duplicates in the Base): pick
    # deterministically — the BU Leader row first, then the lowest record_id.
    order = (CrmStaff.is_bu_leader.desc(), CrmStaff.record_id)
    if open_id:
        row = db.query(CrmStaff).filter(CrmStaff.open_id == open_id).order_by(*order).first()
        if row is not None:
            return row
    if email:
        return db.query(CrmStaff).filter(func.lower(CrmStaff.email) == email).order_by(*order).first()
    return None


def _person(db: Session, row: CrmStaff) -> dict:
    leaders = [
        r.leader_open_id
        for r in db.query(CrmStaffLeader).filter(CrmStaffLeader.record_id == row.record_id).all()
    ]
    return {
        "record_id": row.record_id,
        "name": row.name,
        "email": row.email,
        "open_id": row.open_id,
        "dept": row.dept,
        "phong": row.phong,
        "is_bu_leader": row.is_bu_leader,
        "leader_open_ids": sorted(leaders),
    }


def subject(db: Session, email: str = "", open_id: str = "") -> dict:
    """Who is this (Staff row + bot permissions)? ``in_staff`` False if absent."""
    row = _find(db, email, open_id)
    out: dict = {"in_staff": row is not None}
    if row is not None:
        out.update(_person(db, row))
    user = perms.find_user(db, (row.email if row else "") or email)
    out["permissions"] = perms.user_permissions(db, user.id) if user else []
    return out


def _label(p: dict) -> str:
    return p.get("name") or p.get("email") or p.get("open_id") or "?"


def check(
    db: Session,
    *,
    action: str,
    requester: dict,
    owner: dict | None = None,
    dept: str | None = None,
) -> dict:
    """-> {allowed, reason, requester, owner}; reason is shown to the user."""
    if action not in ACTIONS:
        raise AuthzError(f"unknown action {action!r}; one of {list(ACTIONS)}")
    req_email = str((requester or {}).get("email") or "")
    req_oid = str((requester or {}).get("open_id") or "")
    if not req_email and not req_oid:
        raise AuthzError("requester needs email or open_id")
    req_row = _find(db, req_email, req_oid)
    if req_row is None:
        who = req_email or req_oid
        return {
            "allowed": False,
            "reason": f"{who} chưa có trong bảng Staff của CRM.",
            "requester": None,
            "owner": None,
        }
    req = _person(db, req_row)
    if action == "use_bot":
        return {"allowed": True, "reason": "", "requester": req, "owner": None}

    if action == "dept_summary":
        want = (dept or req["dept"]).strip()
        ok = req["is_bu_leader"] and bool(want) and want == req["dept"]
        return {
            "allowed": ok,
            "reason": "" if ok else "Chỉ BU Leader xem được tổng hợp của phòng mình.",
            "requester": req,
            "owner": None,
        }

    # access_person
    own_email = str((owner or {}).get("email") or "")
    own_oid = str((owner or {}).get("open_id") or "")
    if not own_email and not own_oid:
        own = req
    else:
        own_row = _find(db, own_email, own_oid)
        if own_row is None:
            return {
                "allowed": False,
                "reason": f"Không tìm thấy {own_email or own_oid} trong bảng Staff của CRM.",
                "requester": req,
                "owner": None,
            }
        own = _person(db, own_row)
    ok = own["record_id"] == req["record_id"] or (
        req["is_bu_leader"]
        and (
            (bool(req["dept"]) and req["dept"] == own["dept"])
            or (bool(req["open_id"]) and req["open_id"] in own["leader_open_ids"])
        )
    )
    reason = "" if ok else (
        f"{_label(req)} không có quyền với dữ liệu của {_label(own)}: chỉ xem/tạo dữ liệu "
        "của mình, hoặc của người cùng phòng nếu là BU Leader."
    )
    return {"allowed": ok, "reason": reason, "requester": req, "owner": own}
