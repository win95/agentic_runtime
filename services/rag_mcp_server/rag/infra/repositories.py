"""Repository layer — data access for tools and capability graphs.

MVP rule: NO invented data. Every function queries a real store and
returns what is actually there (possibly an empty list). When a store is
unreachable or misconfigured the function raises a clear RuntimeError;
callers (capability nodes, tools) surface that error in their result
instead of fabricating rows.

Return shape: (rows, is_stub) where is_stub is False for real data.
Sensor readings live in the Postgres ``sensor_readings`` table (see
``app/models.py``) — no stub remains in this module.

Date/datetime values are converted to ISO strings so results stay JSON
serializable (ExecutionResult stores evidence as JSON).
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime

from services.rag_mcp_server.rag.utils.text import clean_text_fields

logger = logging.getLogger(__name__)


def _days(start_date: str, end_date: str) -> int:
    try:
        days = (date.fromisoformat(end_date) - date.fromisoformat(start_date)).days
        return max(days, 1)
    except (ValueError, TypeError):
        return 30


def _jsonable(row: dict) -> dict:
    out = {}
    for key, value in row.items():
        if isinstance(value, (datetime, date)):
            out[key] = value.isoformat()
        else:
            out[key] = value
    return out


def search_fault_history(asset_id: str, start_date: str, end_date: str):
    """Fault history from PostgreSQL table `fault_history`.

    Raises RuntimeError when the DB/table is unreachable. Returns
    ([], False) when the asset simply has no faults in the range.
    """
    from infra.postgres import run_query

    # A bare date end ("2026-10-31") means the whole day, not midnight.
    end_inclusive = end_date
    if end_date and len(end_date) == 10:
        end_inclusive = f"{end_date}T23:59:59"
    try:
        rows = run_query(
            "SELECT id, asset_id, code, title, description, severity, "
            "occurred_at, resolved_at, technician, action FROM fault_history "
            "WHERE asset_id = :asset_id AND occurred_at >= :start_date "
            "AND occurred_at <= :end_date ORDER BY occurred_at DESC LIMIT 50",
            {"asset_id": asset_id, "start_date": start_date, "end_date": end_inclusive},
        )
    except Exception as exc:  # noqa: BLE001 — wrapped with a clear message
        raise RuntimeError(
            f"Could not read fault_history from PostgreSQL: {exc}. "
            "Is the database up? Load real fault data into the "
            "`fault_history` table."
        ) from exc
    # Layer 3: free-text fields are normalized + truncated at the store
    # boundary so one poisoned row cannot flood the agent's context.
    return [clean_text_fields(_jsonable(r)) for r in rows], False


def get_maintenance_records(asset_id: str):
    """Maintenance records from PostgreSQL table `maintenance_records`."""
    from infra.postgres import run_query

    try:
        rows = run_query(
            "SELECT id, asset_id, date, action, technician, notes "
            "FROM maintenance_records WHERE asset_id = :asset_id "
            "ORDER BY date DESC LIMIT 20",
            {"asset_id": asset_id},
        )
    except Exception as exc:  # noqa: BLE001 — wrapped with a clear message
        raise RuntimeError(
            f"Could not read maintenance_records from PostgreSQL: {exc}. "
            "Is the database up? Load real maintenance data into the "
            "`maintenance_records` table."
        ) from exc
    return [clean_text_fields(_jsonable(r)) for r in rows], False


def search_documents(query: str, limit: int = 5, collection_name: str | None = None):
    """Technical documents via real Qdrant vector search.

    Raises RuntimeError when Qdrant or the embedding model is unreachable,
    or when the collection has not been seeded yet. Never returns
    invented documents. ``collection_name`` selects the collection
    (default ``settings.qdrant_collection``); the worker RAG collection
    is searched by passing ``settings.qdrant_worker_collection``.
    """
    from services.rag_mcp_server.rag.infra.qdrant_client import search_documents as qdrant_search

    docs = qdrant_search(query, limit=limit, collection_name=collection_name)
    # Layer 3: document bodies are truncated at the store boundary
    # (content up to 4.000 chars, other text up to 2.000).
    return [clean_text_fields(d) for d in docs], False


def query_entity_relationships(entity_type: str, entity_key: str):
    """KG neighbors for any entity (v1: label = entity_type, id = entity_key)."""
    from services.rag_mcp_server.rag.infra.graph_client import query_entity_relationships as graph_query

    try:
        relations = graph_query(entity_type, entity_key)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"Could not query graph for {entity_type}/{entity_key}: {exc}. "
            "Is Neo4j up? Seed ontology demo + projection drain."
        ) from exc
    return [clean_text_fields(r) for r in relations], False


def query_asset_relationships(asset_id: str):
    """Asset relationships from the Neo4j knowledge graph."""
    return query_entity_relationships("Asset", asset_id)


def get_knowledge_links(entity_type: str, entity_key: str):
    """Document links for an entity from the knowledge graph."""
    from services.rag_mcp_server.rag.ontology.knowledge.graph_query import linked_documents

    try:
        links = linked_documents(entity_type, entity_key)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Could not query knowledge links: {exc}") from exc
    return [clean_text_fields(d) for d in links], False


def get_sensor_data(asset_id: str, start_date: str, end_date: str):
    """Sensor readings from PostgreSQL table `sensor_readings`.

    Raises RuntimeError when the DB/table is unreachable. Returns
    ([], False) when the asset simply has no readings in the range —
    never invented data.
    """
    from infra.postgres import run_query

    end_inclusive = end_date
    if end_date and len(end_date) == 10:
        end_inclusive = f"{end_date}T23:59:59"
    try:
        rows = run_query(
            "SELECT id, asset_id, metric, value, unit, at FROM sensor_readings "
            "WHERE asset_id = :asset_id AND at >= :start_date "
            "AND at <= :end_date ORDER BY at ASC LIMIT 500",
            {"asset_id": asset_id, "start_date": start_date, "end_date": end_inclusive},
        )
    except Exception as exc:  # noqa: BLE001 — wrapped with a clear message
        raise RuntimeError(
            f"Could not read sensor_readings from PostgreSQL: {exc}. "
            "Is the database up? Load real sensor data into the "
            "`sensor_readings` table (see seeds/demo_data.py)."
        ) from exc
    return [clean_text_fields(_jsonable(r)) for r in rows], False


def calculate_failure_rate(asset_id: str, start_date: str, end_date: str):
    """Failure rate = fault count / days in range (computed from fault history)."""
    rows, is_stub = search_fault_history(asset_id, start_date, end_date)
    days = _days(start_date, end_date)
    count = len(rows)
    return {
        "fault_count": count,
        "days": days,
        "failure_rate_per_day": round(count / days, 4),
    }, is_stub


# --- Async twins (Phase F, R9a) --------------------------------------------
# Same (rows, is_stub) contracts as the sync functions above, for the
# async pre-retrieval hook (``runtime/hooks/builtin.py::
# retrieval_context_async``). The Qdrant arm is native async
# (``infra.qdrant_client.asearch_documents``); the Postgres raw-SQL
# reads (``infra.postgres.run_query`` — sync ``SessionLocal``) and
# the Neo4j graph reads (sync ``neo4j`` driver behind
# ``infra.graph_client``) have no async client, so they run
# off-loop via ``to_thread`` (R3a ceiling, same as Lark/MinIO).
# The sync twins stay for sync callers (capability nodes, tools).


async def asearch_documents(
    query: str, limit: int = 5, collection_name: str | None = None
):
    """Async twin of :func:`search_documents` (native async Qdrant)."""
    from services.rag_mcp_server.rag.infra.qdrant_client import asearch_documents as aqdrant_search

    docs = await aqdrant_search(query, limit=limit, collection_name=collection_name)
    return [clean_text_fields(d) for d in docs], False


async def asearch_fault_history(asset_id: str, start_date: str, end_date: str):
    """Async twin of :func:`search_fault_history` (Postgres via to_thread)."""
    return await asyncio.to_thread(
        search_fault_history, asset_id, start_date, end_date
    )


async def aget_maintenance_records(asset_id: str):
    """Async twin of :func:`get_maintenance_records` (Postgres via to_thread)."""
    return await asyncio.to_thread(get_maintenance_records, asset_id)


async def aget_sensor_data(asset_id: str, start_date: str, end_date: str):
    """Async twin of :func:`get_sensor_data` (Postgres via to_thread)."""
    return await asyncio.to_thread(get_sensor_data, asset_id, start_date, end_date)


async def aquery_entity_relationships(entity_type: str, entity_key: str):
    """Async twin of :func:`query_entity_relationships` (Neo4j via to_thread)."""
    return await asyncio.to_thread(
        query_entity_relationships, entity_type, entity_key
    )


async def aquery_asset_relationships(asset_id: str):
    """Async twin of :func:`query_asset_relationships` (Neo4j via to_thread)."""
    return await asyncio.to_thread(query_asset_relationships, asset_id)


async def acalculate_failure_rate(asset_id: str, start_date: str, end_date: str):
    """Async twin of :func:`calculate_failure_rate`."""
    rows, is_stub = await asearch_fault_history(asset_id, start_date, end_date)
    days = _days(start_date, end_date)
    count = len(rows)
    return {
        "fault_count": count,
        "days": days,
        "failure_rate_per_day": round(count / days, 4),
    }, is_stub
