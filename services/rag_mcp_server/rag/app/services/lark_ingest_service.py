"""Lark → document store → worker RAG collection (B3, D6).

Operator-run ingest for the sources tran points at — Lark Base tables
and Lark Docs / wiki — plus the store→Qdrant batch for the worker's
dedicated collection.

Flow (one way, no second copy of any file):

1. :func:`ingest_lark_base` / :func:`ingest_lark_docs` read Lark
   (``runtime/integrations/lark_knowledge.py``) and store each item
   as a managed document (``app/services/document_service``): the
   original text lands in MinIO under
   ``docs/<doc_id>/v<version>/<filename>`` with a version per change.
   The filename is deterministic per source item, so a re-run finds
   the existing document: unchanged content is skipped, changed
   content becomes a new version (never an overwrite).
2. :func:`run_worker_ingest` runs the batch over the document store
   (``ingest/sources.py::DocumentStoreSource``) into the worker's
   Qdrant collection (``settings.qdrant_worker_collection``). A file
   uploaded by hand through the documents API takes the same path —
   service-owned uploads are picked up with no extra step.

Only service-owned documents enter the worker collection (the
store source reads with ``user=None``), so a user's private upload
never leaks into shared RAG. No migration: source identity lives in
the deterministic filename, not a new column.

Phase 5b: this module STAYS SYNC (no ``_async`` implementations).
Its chain is sync-only — ``ingest.sources.DocumentStoreSource`` and
``ingest.run.run_batch`` take a sync ``Session`` — and all its
callers (the worker, ``scripts/manual/lark_worker_ingest.py``) are
sync. Its ``document_service`` calls go through that module's sync
wrappers, so no change was needed here.

D5 documented exception: this module imports
``runtime.integrations.lark_knowledge`` (Lark Base/Doc reading and
rendering) — the app -> runtime import is allowed (Lark knowledge
access lives in ``runtime/``). No NEW cross-boundary imports were
added in Phase 5b.
"""

from __future__ import annotations

import hashlib
import logging
import re

logger = logging.getLogger(__name__)

_SAFE_ID = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe(value: str) -> str:
    return _SAFE_ID.sub("_", str(value or ""))[:128]


def _find_service_doc_by_filename(db, filename: str):
    """Latest service-owned document row with this filename, or None."""
    from services.rag_mcp_server.rag.app.repositories.document_repository import DocumentRepository

    return DocumentRepository(db).find_latest_by_filename_service_owned(filename)


def _upsert_source_document(
    db, *, filename: str, title: str, content: bytes,
    content_type: str = "text/markdown",
):
    """Store one source item; return ``(row, outcome)``.

    Outcome is ``"created"`` (new document, version 1), ``"updated"``
    (changed content became a new version, never an overwrite) or
    ``"unchanged"`` (same SHA-256 as the latest version — nothing
    written).
    """
    from services.rag_mcp_server.rag.app.services import document_service

    digest = hashlib.sha256(content).hexdigest()
    existing = _find_service_doc_by_filename(db, filename)
    if existing is not None and existing.content_hash == digest:
        return existing, "unchanged"
    title = (title or filename)[:200]
    if existing is not None:
        row = document_service.upload_new_version(
            db, doc_id=existing.doc_id, user=None, filename=filename,
            content=content, title=title, content_type=content_type,
        )
        return row, "updated"
    row = document_service.upload_document(
        db, owner_user_id=None, title=title, filename=filename,
        content=content, content_type=content_type,
    )
    return row, "created"


def _primary_text(fields: dict, *, limit: int = 80) -> str:
    """First non-empty rendered field value, for the document title."""
    from runtime.integrations.lark_knowledge import render_value

    for value in fields.values():
        text = render_value(value).strip()
        if text:
            return text[:limit]
    return ""


def ingest_lark_base(
    db, *, app_token: str, table_ids: list[str] | None = None,
    limit_records_per_table: int = 500,
) -> dict:
    """Ingest a Lark Base: every record of every table becomes a document.

    ``table_ids`` restricts the tables (default: all tables the bot
    can read). Returns a summary: tables/records read and documents
    created / updated (new version) / unchanged, plus errors. A table
    the bot cannot read fails that table only — the rest still ingest.
    """
    from runtime.integrations import lark_knowledge

    summary: dict = {
        "source": "lark-base",
        "app_token": app_token,
        "tables": 0,
        "records": 0,
        "created": 0,
        "updated": 0,
        "unchanged": 0,
        "errors": [],
    }
    tables_result = lark_knowledge.list_base_tables(app_token=app_token)
    if "error" in tables_result:
        summary["errors"].append(tables_result["error"])
        return summary
    tables = tables_result["tables"]
    if table_ids:
        wanted = set(table_ids)
        tables = [t for t in tables if t["table_id"] in wanted]
    summary["tables"] = len(tables)
    for table in tables:
        table_id = table["table_id"]
        table_name = table["name"] or table_id
        records_result = lark_knowledge.list_base_records(
            app_token=app_token, table_id=table_id,
            limit=limit_records_per_table,
        )
        if "error" in records_result:
            summary["errors"].append(
                f"table {table_name} ({table_id}): {records_result['error']}"
            )
            continue
        for record in records_result["records"]:
            record_id = record["record_id"]
            fields = record["fields"] or {}
            summary["records"] += 1
            primary = _primary_text(fields) or record_id
            title = f"{table_name} — {primary}"
            filename = (
                f"lark-base-{_safe(app_token)}-{_safe(table_id)}"
                f"-{_safe(record_id)}.md"
            )
            body = (
                f"# {title}\n\n"
                f"Source: Lark Base {app_token} / table {table_name} "
                f"({table_id}) / record {record_id}\n\n"
                f"{lark_knowledge.render_record(fields)}\n"
            )
            try:
                _row, outcome = _upsert_source_document(
                    db, filename=filename, title=title,
                    content=body.encode("utf-8"),
                )
            except Exception as exc:  # noqa: BLE001 — one bad record, not a dead run
                summary["errors"].append(f"record {record_id}: {exc}")
                continue
            summary[outcome] += 1
    return summary


def _ingest_one_doc(db, *, document_id: str, title: str | None) -> tuple[str, bool]:
    """Store one Lark doc's text; return ``(outcome, changed)``.

    Outcome is ``"created"`` / ``"updated"`` / ``"unchanged"`` /
    ``"error:<detail>"``.
    """
    from runtime.integrations import lark_knowledge

    result = lark_knowledge.get_doc_text(document_id=document_id)
    if "error" in result:
        return f"error:{result['error']}", False
    text = (result.get("text") or "").strip()
    if not text:
        return "error:empty document", False
    title = title or f"Lark doc {document_id}"
    body = (
        f"# {title}\n\nSource: Lark Doc {document_id}\n\n{text}\n"
    ).encode("utf-8")
    filename = f"lark-doc-{_safe(document_id)}.md"
    try:
        _row, outcome = _upsert_source_document(
            db, filename=filename, title=title[:200], content=body,
        )
    except Exception as exc:  # noqa: BLE001 — one bad doc, not a dead run
        return f"error:{exc}", False
    if outcome == "unchanged":
        return "unchanged", False
    return outcome, True


def ingest_lark_docs(
    db, *, document_ids: list[str] | None = None,
    wiki_space_id: str | None = None,
) -> dict:
    """Ingest Lark Docs: explicit doc ids and/or a whole wiki space.

    A wiki space is walked (``list_wiki_nodes``) and every ``docx``
    node is ingested; other node types are counted as skipped.
    Returns a summary with created / updated / unchanged / skipped /
    errors.
    """
    summary: dict = {
        "source": "lark-docs",
        "documents": 0,
        "created": 0,
        "updated": 0,
        "unchanged": 0,
        "skipped": 0,
        "errors": [],
    }
    targets: list[tuple[str, str | None]] = [
        (doc_id, None) for doc_id in (document_ids or [])
    ]
    if wiki_space_id:
        from runtime.integrations import lark_knowledge

        walked = lark_knowledge.list_wiki_nodes(space_id=wiki_space_id)
        if "error" in walked:
            summary["errors"].append(walked["error"])
            return summary
        for node in walked["nodes"]:
            if node.get("obj_type") != "docx" or not node.get("obj_token"):
                summary["skipped"] += 1
                continue
            targets.append((node["obj_token"], node.get("title")))
    for document_id, title in targets:
        summary["documents"] += 1
        outcome, _changed = _ingest_one_doc(db, document_id=document_id, title=title)
        if outcome.startswith("error:"):
            summary["errors"].append(f"doc {document_id}: {outcome[6:]}")
        else:
            summary[outcome] += 1
    return summary


def run_worker_ingest(db, *, force: bool = False, dry_run: bool = False) -> dict:
    """Run one store→Qdrant batch for the worker collection.

    Reads the managed document store (service-owned documents only)
    and ingests it into ``settings.qdrant_worker_collection`` through
    the normal batch path (watermarked: unchanged documents are
    skipped, a new version is a new file). Returns the batch summary
    (same shape as ``ingest_service.run_ingest_batch``).
    """
    from services.rag_mcp_server.config import settings
    from services.rag_mcp_server.rag.app.services import ingest_service
    from services.rag_mcp_server.rag.ingest.sources import DocumentStoreSource

    return ingest_service.run_ingest_batch(
        db,
        source=DocumentStoreSource(db),
        collection_name=settings.qdrant_worker_collection,
        force=force,
        dry_run=dry_run,
    )
