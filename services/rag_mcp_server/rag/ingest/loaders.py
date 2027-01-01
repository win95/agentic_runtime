"""Loaders — validated rows into the four stores (Option B)."""

from __future__ import annotations

import logging

from services.rag_mcp_server.rag.app.models.catalog import (
    FaultHistory,
    MaintenanceRecord,
    SensorReading,
)
from services.rag_mcp_server.rag.ingest.schemas import (
    DocumentRow,
    FaultRow,
    MaintenanceRow,
    RelationRow,
    SensorRow,
)
from services.rag_mcp_server.rag.ontology.canonical.schema import (
    ENTITY_ASSET,
    ENTITY_DOCUMENT,
    REL_DOCUMENTED_BY,
)

logger = logging.getLogger(__name__)


def _merge_rows(db, model, rows) -> tuple[int, list[dict]]:
    """Merge rows one by one; a bad row is collected, not fatal."""
    ok = 0
    failures: list[dict] = []
    for row in rows:
        try:
            with db.begin_nested():
                db.merge(model(**row.model_dump()))
                db.flush()
            ok += 1
        except Exception as exc:  # noqa: BLE001 — per-row isolation
            failures.append({"row": row.model_dump(mode="json"), "error": str(exc)})
    if ok:
        db.commit()
    return ok, failures


def load_faults(db, rows: list[FaultRow]) -> tuple[int, list[dict]]:
    return _merge_rows(db, FaultHistory, rows)


def load_maintenance(db, rows: list[MaintenanceRow]) -> tuple[int, list[dict]]:
    return _merge_rows(db, MaintenanceRecord, rows)


def load_sensor_readings(db, rows: list[SensorRow]) -> tuple[int, list[dict]]:
    return _merge_rows(db, SensorReading, rows)


def load_documents(
    rows: list[DocumentRow], embeddings=None, *, allow_demo_links: bool = False,
    collection_name: str | None = None,
) -> tuple[int, list[dict]]:
    """Embed + upsert documents into Qdrant (file-level: all or nothing)."""
    from services.rag_mcp_server.rag.infra.qdrant_client import ensure_collection, probe_dimension, upsert_documents
    from services.rag_mcp_server.rag.runtime.retrieval_linking import with_document_links

    docs = [
        with_document_links(row.model_dump(mode="json"), allow_demo_links=allow_demo_links)
        for row in rows
    ]
    try:
        dim = probe_dimension(embeddings)
        ensure_collection(dim, collection_name=collection_name)
        result = upsert_documents(docs, embeddings, collection_name=collection_name)
    except Exception as exc:  # noqa: BLE001 — file-level failure
        return 0, [{"row": d, "error": str(exc)} for d in docs]
    ok = result.get("upserted", 0) + result.get("skipped", 0)
    return ok, []


def documented_by_relations(
    rows: list[DocumentRow], *, allow_demo_links: bool = False
) -> list[RelationRow]:
    """DOCUMENTED_BY edges for documents about an asset."""
    from services.rag_mcp_server.rag.runtime.retrieval_linking import with_document_links

    relations = []
    for row in rows:
        linked = with_document_links(
            row.model_dump(mode="json"), allow_demo_links=allow_demo_links
        )
        asset_id = linked.get("asset_id")
        if not asset_id:
            continue
        relations.append(
            RelationRow(
                from_id=asset_id,
                from_label=ENTITY_ASSET,
                relation=REL_DOCUMENTED_BY,
                to_id=row.id,
                to_label=ENTITY_DOCUMENT,
            )
        )
    return relations


def load_relations(
    db, rows: list[RelationRow], *, source: str = "ingest"
) -> tuple[int, list[dict]]:
    """Write relations into the canonical ontology (same transaction as"""
    from services.rag_mcp_server.rag.ontology.canonical.provenance import WriteProvenance
    from services.rag_mcp_server.rag.ontology.canonical.repository import CanonicalOntologyRepository
    from services.rag_mcp_server.rag.ontology.canonical.write_service import OntologyWriteService

    writer = OntologyWriteService(CanonicalOntologyRepository(db))
    trace_id = f"ingest:{source}"
    ok = 0
    failures: list[dict] = []
    for row in rows:
        event_id = (
            f"ingest:{source}:{row.from_id}:{row.relation}:{row.to_id}"
        )
        prov = WriteProvenance(trace_id=trace_id, source_event_id=event_id)
        try:
            with db.begin_nested():
                writer.ensure_entity(
                    entity_type=row.from_label,
                    entity_key=row.from_id,
                    properties=None,
                    provenance=prov,
                )
                writer.ensure_entity(
                    entity_type=row.to_label,
                    entity_key=row.to_id,
                    properties=None,
                    provenance=prov,
                )
                writer.write_relationship(
                    relationship_type=row.relation,
                    source_type=row.from_label,
                    source_key=row.from_id,
                    target_type=row.to_label,
                    target_key=row.to_id,
                    properties=None,
                    provenance=prov,
                )
                db.flush()
            ok += 1
        except Exception as exc:  # noqa: BLE001 — per-row isolation
            failures.append({"row": row.model_dump(mode="json"), "error": str(exc)})
    return ok, failures


LOADERS = {
    "faults": load_faults,
    "maintenance": load_maintenance,
    "sensor_readings": load_sensor_readings,
    "documents": load_documents,
    "relations": load_relations,
}
