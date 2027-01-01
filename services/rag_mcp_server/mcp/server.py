"""RAG MCP tools — hybrid/vector search, worker collection, ingest, projection."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP

from services.rag_mcp_server.config import settings

mcp = FastMCP("rag-mcp-server")


@mcp.tool()
async def rag_hybrid_search(
    query: str,
    limit: int = 6,
    collection_name: str | None = None,
    query_plan: bool = False,
) -> dict:
    """Hybrid document retrieval (Qdrant + graph fusion)."""
    from services.rag_mcp_server.rag.runtime.retrieval_live import ahybrid_documents

    text = str(query or "").strip()
    if not text:
        return {"error": "query must not be empty"}
    coll = collection_name or settings.qdrant_collection
    try:
        return await ahybrid_documents(
            text, query_plan=query_plan, collection_name=coll
        )
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:500]}


@mcp.tool()
async def rag_vector_search(
    query: str,
    limit: int = 10,
    collection_name: str | None = None,
) -> dict:
    """Vector-only document search against a Qdrant collection."""
    from services.rag_mcp_server.rag.infra import repositories

    text = str(query or "").strip()
    if not text:
        return {"error": "query must not be empty"}
    coll = collection_name or settings.qdrant_collection
    capped = max(1, min(int(limit or 10), 50))
    try:
        rows, _stub = await repositories.asearch_documents(
            text, limit=capped, collection_name=coll
        )
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)[:500]}
    return {"docs": rows, "count": len(rows), "collection": coll}


@mcp.tool(name="search_worker_documents")
async def rag_search_worker_collection(query: str, limit: int = 5) -> dict:
    """Search the worker RAG collection (alias: search_worker_documents)."""
    from services.rag_mcp_server.rag.infra import repositories

    text = str(query or "").strip()
    if not text:
        return {"error": "search_worker_documents: query must not be empty"}
    capped = max(1, min(int(limit or 5), 10))
    try:
        rows, _stub = await repositories.asearch_documents(
            text,
            limit=capped,
            collection_name=settings.qdrant_worker_collection,
        )
    except Exception as exc:  # noqa: BLE001
        return {"error": f"search_worker_documents: {exc}"[:500]}
    docs = [
        {
            "chunk_id": row.get("doc_id") or row.get("id") or "",
            "doc_id": row.get("source_doc_id") or "",
            "title": row.get("title") or "",
            "version": row.get("source_version"),
            "source": row.get("source") or "",
            "source_ref": row.get("source_ref") or "",
            "snippet": str(row.get("content") or "")[:2000],
        }
        for row in rows
    ]
    return {
        "docs": docs,
        "count": len(docs),
        "collection": settings.qdrant_worker_collection,
    }


@mcp.tool()
def rag_ingest_batch(force: bool = False, dry_run: bool = False) -> dict:
    """Run one inbox batch ingest pass."""
    from services.rag_mcp_server.db import SessionLocal
    from services.rag_mcp_server.rag.app.services import ingest_service

    db = SessionLocal()
    try:
        return ingest_service.run_ingest_batch(db, force=force, dry_run=dry_run)
    finally:
        db.close()


@mcp.tool()
def rag_project_drain(limit: int | None = None) -> dict:
    """Drain pending ontology projections to Neo4j."""
    from services.rag_mcp_server.db import SessionLocal
    from services.rag_mcp_server.rag.ontology.projection.engine import (
        drain_pending_projections,
    )

    db = SessionLocal()
    try:
        return drain_pending_projections(
            db, limit=limit or settings.projection_drain_batch_size
        )
    finally:
        db.close()