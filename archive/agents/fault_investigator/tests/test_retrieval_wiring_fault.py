"""Archived with the fault_investigator agent (2026-11-29 repo cleanup).

Seam B of the hybrid-retrieval wiring: the ``knowledge_retrieval``
capability node of the archived ``fault_analysis`` mission. Moved out
of ``tests/test_retrieval_wiring.py`` because
``runtime/capabilities/fault_analysis.py`` lives in this archive now, so
the live suite could not even import the file. Restore together with the
capability (copy back to ``tests/``).
"""

from __future__ import annotations

from infra import repositories
from runtime.capabilities import fault_analysis as fault_cap


def _hybrid_state():
    return {
        "input": {"asset_id": "O21",
                  "start_date": "2026-10-01", "end_date": "2026-10-31"},
        "mission": {"execution": {"retrieval": {"hybrid": True}}},
    }


def test_knowledge_node_hybrid_on(monkeypatch):
    docs = [
        {"doc_id": "doc-a", "title": "Motor overheating guide",
         "content": "Check winding temperature."},
        {"doc_id": "doc-b", "title": "Door sensor guide",
         "content": "Clean the sensor gap."},
    ]
    monkeypatch.setattr(
        "runtime.retrieval_live.hybrid_documents",
        lambda question: {"docs": docs},
    )
    items = fault_cap.knowledge_retrieval_node(_hybrid_state())["evidence"]
    assert [i["kind"] for i in items] == ["document", "document"]
    assert items[0]["summary"] == "Document: Motor overheating guide"
    assert items[0]["data"] == docs[0]
    assert items[1]["data"] == docs[1]


def test_knowledge_node_hybrid_failure_falls_back_to_vector(monkeypatch):
    def _boom(question):
        raise RuntimeError("Qdrant is down")

    monkeypatch.setattr("runtime.retrieval_live.hybrid_documents", _boom)
    monkeypatch.setattr(
        repositories, "search_documents",
        lambda query, limit=5: (
            [{"doc_id": "doc-v", "title": "Vector doc",
              "content": "plain vector"}], False),
    )
    items = fault_cap.knowledge_retrieval_node(_hybrid_state())["evidence"]
    assert len(items) == 1 and items[0]["kind"] == "document"
    assert items[0]["summary"] == "Document: Vector doc"


def test_knowledge_node_both_arms_fail_is_error_evidence(monkeypatch):
    def _boom(question):
        raise RuntimeError("Qdrant is down")

    monkeypatch.setattr("runtime.retrieval_live.hybrid_documents", _boom)

    def _also_boom(query, limit=5):
        raise RuntimeError("Qdrant is down")

    monkeypatch.setattr(repositories, "search_documents", _also_boom)
    items = fault_cap.knowledge_retrieval_node(_hybrid_state())["evidence"]
    assert len(items) == 1 and items[0]["kind"] == "error"
    assert "Qdrant is down" in items[0]["summary"]


def test_knowledge_node_vector_when_hybrid_off(monkeypatch):
    seen = {}

    def _vector(query, limit=5):
        seen["query"] = query
        seen["limit"] = limit
        return ([{"doc_id": "doc-v", "title": "Vector doc",
                  "content": "plain vector"}], False)

    monkeypatch.setattr(repositories, "search_documents", _vector)
    state = {"input": {"asset_id": "O21",
                       "start_date": "2026-10-01", "end_date": "2026-10-31"}}
    items = fault_cap.knowledge_retrieval_node(state)["evidence"]
    assert seen == {"query": "faults maintenance O21", "limit": 5}
    assert len(items) == 1 and items[0]["kind"] == "document"
    assert items[0]["summary"] == "Document: Vector doc"
