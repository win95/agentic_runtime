"""Evidence helpers shared by the graph routing and the agent node."""

from __future__ import annotations

# Real findings. "error" items (a store was down) and "empty" items (a
# store was consulted and had nothing) are not substantive: counting
# them let a run with every store down skip the hybrid escalation.
SUBSTANTIVE_EVIDENCE_KINDS = frozenset({"fault", "maintenance", "document", "relation"})


def substantive_evidence_count(evidence: list | None) -> int:
    return sum(
        1 for item in (evidence or []) if (item or {}).get("kind") in SUBSTANTIVE_EVIDENCE_KINDS
    )


def root_causes_from_evidence(evidence: list | None) -> list[str]:
    """One root-cause line per substantive evidence item (max 5)."""
    causes = [
        str((item or {}).get("summary") or "").strip()
        for item in (evidence or [])
        if (item or {}).get("kind") in SUBSTANTIVE_EVIDENCE_KINDS
        and str((item or {}).get("summary") or "").strip()
    ]
    return causes[:5] if causes else ["unknown — insufficient evidence"]
