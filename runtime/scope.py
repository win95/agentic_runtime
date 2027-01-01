"""Layer enforcement — execution scope helpers (L3)."""

from __future__ import annotations


def scope_violations_in_evidence(evidence: list, asset_id: str | None = None) -> list[dict]:
    """Evidence whose data names an asset other than the run's (L3, pure)."""
    violations: list[dict] = []
    if not asset_id:
        return violations
    for item in evidence or []:
        if not isinstance(item, dict):
            continue
        data = item.get("data") or {}
        item_asset = data.get("asset_id") if isinstance(data, dict) else None
        if isinstance(item_asset, str) and item_asset and item_asset != asset_id:
            violations.append(
                {
                    "type": "evidence_outside_asset_scope",
                    "asset_id": item_asset,
                    "source": str(item.get("source") or ""),
                }
            )
    return violations
