"""The CRM Base permission roles: replace-set sync from lark-frame (migration 0008).

Lark Base advanced permissions are the source of the CRM row rules. lark-frame
reads them through awing-base (``crm_lookup(kind=roles)``) and replaces the
copy here; crm_authz reads the copy.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy.orm import Session

from services.user_service.crm_staff import EmptySnapshotError
from services.user_service.models import CrmRole, CrmRoleMember

ID_MAX = 64
TEXT_MAX = 255
TYPE_MAX = 32


def _text(value, size: int = TEXT_MAX) -> str:
    return str(value or "").strip()[:size]


def _canonical(value):
    """Lark returns lists in role rules (views, filter groups, values) in a
    different order on each read; none of them is ordered, so sort them to
    keep an unchanged role from looking changed."""
    if isinstance(value, dict):
        return {k: _canonical(v) for k, v in value.items()}
    if isinstance(value, list):
        items = [_canonical(v) for v in value]
        return sorted(items, key=lambda v: json.dumps(v, ensure_ascii=False, sort_keys=True))
    return value


def _clean(item: dict) -> dict | None:
    role_id = _text(item.get("role_id"), 1000)
    if not role_id or len(role_id) > ID_MAX:
        return None
    members: dict[tuple[str, str], str] = {}
    for m in item.get("members") or []:
        mtype, mid = _text(m.get("type"), TYPE_MAX) or "other", _text(m.get("id"))
        if mid:
            members[(mtype, mid)] = _text(m.get("name"))
    return {
        "role_id": role_id,
        "name": _text(item.get("name")),
        "role_type": _text(item.get("role_type"), TYPE_MAX),
        "config": json.dumps(_canonical(item.get("config") or {}), ensure_ascii=False, sort_keys=True),
        "members": members,
    }


def replace_roles(db: Session, items: list[dict], errors: list[str] | None = None) -> dict:
    """Make the stored roles exactly ``items``. -> counts.

    Empty over stored roles = EmptySnapshotError (409). When the read
    reported ``errors`` (a role whose rules or members could not be read),
    roles missing from ``items`` are kept: a failed read is not a removal.
    """
    wanted: dict[str, dict] = {}
    skipped = 0
    for item in items:
        row = _clean(item)
        if row:
            wanted[row["role_id"]] = row
        else:
            skipped += 1
    existing = {r.role_id: r for r in db.query(CrmRole).all()}
    if not wanted and existing:
        raise EmptySnapshotError(
            f"refusing empty role list: {len(existing)} role(s) stored — "
            "a single empty read cannot prove the Base has no roles"
        )
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    removed = [] if errors else [rid for rid in existing if rid not in wanted]
    if removed:
        db.query(CrmRole).filter(CrmRole.role_id.in_(removed)).delete(synchronize_session=False)
    added = updated = 0
    for rid, row in wanted.items():
        members = row.pop("members")
        current = existing.get(rid)
        changed = False
        if current is None:
            db.add(CrmRole(**row, synced_at=now))
            added += 1
        else:
            changed = any(getattr(current, k) != v for k, v in row.items())
            for k, v in row.items():
                setattr(current, k, v)
            current.synced_at = now
        db.flush()
        stored = {
            (m.member_type, m.member_id): m.name
            for m in db.query(CrmRoleMember).filter(CrmRoleMember.role_id == rid).all()
        }
        if stored != members:
            db.query(CrmRoleMember).filter(CrmRoleMember.role_id == rid).delete(synchronize_session=False)
            for (mtype, mid), name in members.items():
                db.add(CrmRoleMember(role_id=rid, member_type=mtype, member_id=mid, name=name))
            changed = changed or current is not None
        updated += int(changed)
    db.commit()
    return {
        "added": added,
        "removed": len(removed),
        "updated": updated,
        "count": len(wanted),
        "skipped": skipped,
        "errors": list(errors or []),
        "synced_at": now.isoformat(),
    }


def _members(db: Session) -> dict[str, list[CrmRoleMember]]:
    out: dict[str, list[CrmRoleMember]] = {}
    for m in db.query(CrmRoleMember).all():
        out.setdefault(m.role_id, []).append(m)
    return out


def roles_info(db: Session) -> dict:
    """Every role with member counts by type (admin view)."""
    members = _members(db)
    rows = db.query(CrmRole).order_by(CrmRole.role_type, CrmRole.name).all()
    latest = max((r.synced_at for r in rows), default=None)
    items = []
    for r in rows:
        config = json.loads(r.config or "{}")
        tables = config.get("table_rule_map") or {}
        by_type: dict[str, int] = {}
        for m in members.get(r.role_id, []):
            by_type[m.member_type] = by_type.get(m.member_type, 0) + 1
        items.append(
            {
                "role_id": r.role_id,
                "name": r.name,
                "role_type": r.role_type,
                "tables": {t: (rule or {}).get("perm", "") for t, rule in tables.items()},
                "members": by_type,
            }
        )
    return {"count": len(rows), "synced_at": latest.isoformat() if latest else None, "items": items}


def person_roles(db: Session, open_id: str = "", email: str = "") -> list[dict]:
    """Roles that name this person directly (open_id, or email for email
    collaborators). Chat / department members are not expanded yet."""
    keys = [k for k in (open_id, (email or "").lower()) if k]
    if not keys:
        return []
    rids = {
        m.role_id
        for m in db.query(CrmRoleMember)
        .filter(CrmRoleMember.member_type == "user", CrmRoleMember.member_id.in_(keys))
        .all()
    }
    if not rids:
        return []
    rows = db.query(CrmRole).filter(CrmRole.role_id.in_(rids)).order_by(CrmRole.name).all()
    return [{"role_id": r.role_id, "name": r.name, "role_type": r.role_type} for r in rows]


def role_config(db: Session, role_id: str) -> dict:
    row = db.get(CrmRole, role_id)
    return json.loads(row.config) if row else {}
