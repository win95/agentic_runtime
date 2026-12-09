"""DB-driven mission catalog for ``resolve_mission`` (F7, D9)."""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def mission_entry(mission) -> dict:
    """One catalog entry from a Mission row or a mission dict."""
    if isinstance(mission, dict):
        mission_id = mission.get("mission_id") or mission.get("id") or ""
        return {
            "mission_id": str(mission_id),
            "name": mission.get("name") or "",
            "objective": mission.get("objective") or "",
            "agent_id": mission.get("agent_id"),
            "capabilities": list(mission.get("capabilities") or []),
        }
    return {
        "mission_id": str(getattr(mission, "id", "") or ""),
        "name": getattr(mission, "name", "") or "",
        "objective": getattr(mission, "objective", "") or "",
        "agent_id": getattr(mission, "agent_id", None),
        "capabilities": list(getattr(mission, "capabilities", None) or []),
    }


def build_mission_catalog(
    missions: list | None = None, db=None
) -> list[dict]:
    """Mission catalog from the DB (``list_missions``) or a given list."""
    rows = missions
    if rows is None:
        if db is None:
            return []
        from app.services import mission_service

        rows = mission_service.list_missions(db)
    return [mission_entry(row) for row in (rows or [])]


async def build_mission_catalog_async(db=None) -> list[dict]:
    """Async twin: ``list_missions_async`` on an ``AsyncSession``."""
    if db is None:
        return []
    from app.services import mission_service

    rows = await mission_service.list_missions_async(db)
    return [mission_entry(row) for row in (rows or [])]


def catalog_description(entry: dict) -> str:
    """One line the classify prompt shows for a mission."""
    objective = (entry.get("objective") or "").strip().splitlines()
    first = objective[0].strip() if objective else ""
    if len(first) > 160:
        first = first[:157] + "..."
    name = entry.get("name") or entry.get("mission_id")
    return f"- {entry['mission_id']} ({name}): {first}" if first else (
        f"- {entry['mission_id']} ({name})"
    )


def check_mission_catalog_drift(
    missions: list | None = None, db=None
) -> dict:
    """Pure drift report: which DB missions the resolver cannot use."""
    try:
        entries = build_mission_catalog(missions, db)
    except Exception as exc:  # noqa: BLE001 — the check is advisory
        return {
            "entries": [],
            "unusable": [{"mission_id": "?", "reasons": [f"catalog load failed: {exc}"]}],
        }
    unusable = []
    for entry in entries:
        reasons = []
        if not (entry.get("objective") or "").strip():
            reasons.append("no objective (nothing to classify against)")
        if not entry.get("agent_id"):
            reasons.append("no agent_id (nothing would run it)")
        if reasons:
            unusable.append({"mission_id": entry["mission_id"], "reasons": reasons})
    return {"entries": entries, "unusable": unusable}


def run_startup_mission_catalog_check(component: str) -> dict | None:
    """Startup entry point (API lifespan), PR #19 pattern."""
    try:
        report = check_mission_catalog_drift()
    except Exception as exc:  # noqa: BLE001 — the check is advisory
        logger.warning("Mission catalog check skipped (%s): %s", component, exc)
        return None
    entries = report["entries"]
    unusable = report["unusable"]
    if not unusable:
        logger.info(
            "Mission catalog check (%s): %d mission(s) usable for resolve",
            component,
            len(entries),
        )
        return report
    detail = "; ".join(
        f"{u['mission_id']}: {', '.join(u['reasons'])}" for u in unusable
    )
    logger.warning(
        "Mission catalog check (%s): %d of %d mission(s) unusable for "
        "resolve — %s",
        component,
        len(unusable),
        len(entries),
        detail,
    )
    return report
