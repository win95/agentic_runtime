"""Archived with the fault_investigator agent (2026-11-29 repo cleanup).

The fault-only items of the 2026-11-10 bugfix batch (P0-8/9 placeholder
root causes, P1-13 structured fault-tool errors). Moved out of
``tests/test_bugfix_batch_20261110.py`` because the fault capability and
fault tools live in this archive now, so the live suite could not import
that file. Restore together with the agent (copy back to ``tests/``).
"""

from __future__ import annotations

import pytest

import infra.repositories as repositories
from runtime.capabilities import fault_analysis as fault_cap
from runtime.tools.registry import registry


def _invoke(tool_name: str, args: dict | None = None):
    entry = registry.get(tool_name)
    assert entry is not None and entry.tool is not None
    return entry.tool.invoke(args or {})


def _evidence(kind: str, summary: str = "") -> dict:
    return {"source": "x", "kind": kind, "asset_id": "O21", "summary": summary}


def test_empty_stores_produce_empty_kind_not_placeholders(monkeypatch):
    monkeypatch.setattr(repositories, "search_fault_history", lambda *a, **k: ([], False))
    monkeypatch.setattr(repositories, "get_maintenance_records", lambda *a, **k: ([], False))
    monkeypatch.setattr(repositories, "search_documents", lambda *a, **k: ([], False))
    monkeypatch.setattr(repositories, "query_asset_relationships", lambda *a, **k: ([], False))
    state = {"input": {"asset_id": "O21", "start_date": "2026-10-01", "end_date": "2026-10-31"}}
    for node in (
        fault_cap.fault_history_node,
        fault_cap.maintenance_node,
        fault_cap.knowledge_retrieval_node,
        fault_cap.asset_relations_node,
    ):
        items = node(state)["evidence"]
        assert len(items) == 1 and items[0]["kind"] == "empty"


def test_evidence_aggregation_excludes_empty_items():
    state = {"evidence": [_evidence("empty", "No faults recorded in range")]}
    result = fault_cap.evidence_aggregation_node(state)["result"]
    assert result["root_causes"] == ["unknown — insufficient evidence"]
    state = {
        "evidence": [
            _evidence("fault", "F-204: Traction motor overheating"),
            _evidence("empty", "No maintenance records found"),
        ]
    }
    result = fault_cap.evidence_aggregation_node(state)["result"]
    assert result["root_causes"] == ["F-204: Traction motor overheating"]


_RANGE = {"asset_id": "O21", "start_date": "2026-10-01", "end_date": "2026-10-31"}


# --- P1-13: fault tools return structured errors --------------------------
@pytest.mark.parametrize(
    "tool_name,args,repo_fn",
    [
        ("search_fault_history", _RANGE, "search_fault_history"),
        ("get_maintenance_records", {"asset_id": "O21"}, "get_maintenance_records"),
        ("search_technical_documents", {"query": "motor"}, "search_documents"),
        ("query_asset_relationships", {"asset_id": "O21"}, "query_asset_relationships"),
        ("get_sensor_data", _RANGE, "get_sensor_data"),
        ("calculate_failure_rate", _RANGE, "calculate_failure_rate"),
    ],
)
def test_fault_tool_returns_structured_error_on_store_failure(
    tool_name, args, repo_fn, monkeypatch
):
    def _boom(*a, **k):
        raise RuntimeError("store down")

    monkeypatch.setattr(repositories, repo_fn, _boom)
    result = _invoke(tool_name, args)
    assert result["error"] == "store down"
    assert result["stub"] is False
