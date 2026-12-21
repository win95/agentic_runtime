"""The CRM Staff snapshot: replace-set sync from lark-frame (migration 0007)."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from services.user_service.models import CrmStaff, CrmStaffLeader


class EmptySnapshotError(ValueError):
    """An empty list must not wipe a stored snapshot (one bad read)."""


def _clean(item: dict) -> dict | None:
    record_id = str(item.get("record_id") or "").strip()
    if not record_id:
        return None
    return {
        "record_id": record_id,
        "email": str(item.get("email") or "").strip().lower(),
        "open_id": str(item.get("open_id") or "").strip(),
        "name": str(item.get("name") or "").strip(),
        "lark_name": str(item.get("lark_name") or "").strip(),
        "dept": str(item.get("dept") or "").strip(),
        "phong": str(item.get("phong") or "").strip(),
        "is_bu_leader": bool(item.get("is_leader") or item.get("is_bu_leader")),
        "leaders": sorted({str(o).strip() for o in item.get("leader_open_ids") or [] if str(o).strip()}),
    }


def replace_snapshot(db: Session, items: list[dict]) -> dict:
    """Make the stored Staff rows exactly ``items``. -> counts.

    Raises EmptySnapshotError on an empty list while rows are stored: a
    single empty read cannot prove the Staff table is empty (same rule as
    the tasklist membership sync).
    """
    wanted: dict[str, dict] = {}
    for item in items:
        row = _clean(item)
        if row:
            wanted[row["record_id"]] = row
    existing = {r.record_id: r for r in db.query(CrmStaff).all()}
    if not wanted and existing:
        raise EmptySnapshotError(
            f"refusing empty Staff snapshot: {len(existing)} row(s) stored — "
            "a single empty read cannot prove the Staff table is empty"
        )
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    removed = [rid for rid in existing if rid not in wanted]
    if removed:
        db.query(CrmStaff).filter(CrmStaff.record_id.in_(removed)).delete(synchronize_session=False)
    added = updated = 0
    for rid, row in wanted.items():
        leaders = row.pop("leaders")
        current = existing.get(rid)
        changed = False
        if current is None:
            db.add(CrmStaff(**row, synced_at=now))
            added += 1
        else:
            changed = any(getattr(current, k) != v for k, v in row.items())
            for k, v in row.items():
                setattr(current, k, v)
            current.synced_at = now
        db.flush()
        stored = {
            r.leader_open_id
            for r in db.query(CrmStaffLeader).filter(CrmStaffLeader.record_id == rid).all()
        }
        if set(leaders) != stored:
            db.query(CrmStaffLeader).filter(CrmStaffLeader.record_id == rid).delete(synchronize_session=False)
            for oid in leaders:
                db.add(CrmStaffLeader(record_id=rid, leader_open_id=oid))
            changed = changed or current is not None
        updated += int(changed)
    db.commit()
    return {
        "added": added,
        "removed": len(removed),
        "updated": updated,
        "count": len(wanted),
        "synced_at": now.isoformat(),
    }


def snapshot_info(db: Session) -> dict:
    rows = db.query(CrmStaff).all()
    latest = max((r.synced_at for r in rows), default=None)
    return {
        "count": len(rows),
        "synced_at": latest.isoformat() if latest else None,
        "leaders": sorted(r.name or r.email for r in rows if r.is_bu_leader),
    }
