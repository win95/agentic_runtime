"""Worker RAG search tool (Layer 5) — for the agent_lark_worker agent.

On-demand vector search over the worker's dedicated Qdrant collection
(``settings.qdrant_worker_collection``). The SessionStart
pre-retrieval hook never runs for a subagent (see
``runtime/hooks/middleware.py::HookMiddleware.for_subagent``), so the
worker queries its knowledge itself with this tool, mid-run, using
its own question — while the calling agent gets the same collection
pre-retrieved into its context by the hook (see
``execution.retrieval`` on the lark_me mission).

Read-only (Layer 4): gated by the ``worker_rag`` capability, so only
the worker — which gets ``worker_rag`` as an extra capability at
build time, like ``web_research`` for tavily — ever sees it. The
calling agent's mission must NOT list ``worker_rag``.

Each hit carries its provenance (managed-document id + version +
source) so the worker can cite the original instead of the chunk:
``document_service.get_version`` / ``download`` resolve
(``doc_id``, ``version``) back to the MinIO original.
"""

from __future__ import annotations

from langchain_core.tools import tool

from app.config import settings
from runtime.tools.registry import registry

_MAX_SNIPPET_CHARS = 2000


@tool
async def search_worker_documents(query: str, limit: int = 5) -> dict:
    """Search the worker's knowledge base (Lark Base / Docs / uploads).

    Pass the question in plain words (e.g. "quy trình xử lý đơn hàng").
    Returns the top matching chunks with their source document and
    version, so answers can cite the original. Returns {"error": ...}
    when Qdrant is unreachable or the collection has not been seeded
    yet — never invented documents.

    Async since Phase F (R9a/R3): the vector search is the native
    ``AsyncQdrantClient`` twin (``infra.repositories.
    asearch_documents``). The sync twin is gone — no sync production
    caller exists (the worker agent always runs under ``ainvoke``;
    Phase C set the same precedent for the Tavily tools).
    """
    text = str(query or "").strip()
    if not text:
        return {"error": "search_worker_documents: query must not be empty"}
    capped = max(1, min(int(limit or 5), 10))
    try:
        from infra import repositories

        rows, _is_stub = await repositories.asearch_documents(
            text, limit=capped, collection_name=settings.qdrant_worker_collection
        )
    except Exception as exc:  # noqa: BLE001 — a dead store is data, not a crash
        return {"error": f"search_worker_documents: worker collection "
                         f"unavailable: {exc}"[:500]}
    docs = [
        {
            "chunk_id": row.get("doc_id") or row.get("id") or "",
            "doc_id": row.get("source_doc_id") or "",
            "title": row.get("title") or "",
            "version": row.get("source_version"),
            "source": row.get("source") or "",
            "source_ref": row.get("source_ref") or "",
            "snippet": str(row.get("content") or "")[:_MAX_SNIPPET_CHARS],
        }
        for row in rows
    ]
    return {
        "docs": docs,
        "count": len(docs),
        "collection": settings.qdrant_worker_collection,
    }


# Register under the worker_rag capability — a READ tool (Layer 4):
# visible only to runs whose capability set includes it, i.e. only
# the worker (extra capability at build time, never the mission).
registry.register(search_worker_documents, capability="worker_rag",
                  permission="worker_rag:read", timeout_seconds=30, read_only=True)
