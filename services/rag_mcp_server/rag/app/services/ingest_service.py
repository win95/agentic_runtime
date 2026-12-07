"""Batch ingest service (Option B) — thin wrapper over ``ingest.run``.

The Celery beat task calls this so the batch logic stays testable
without Celery, mirroring ``schedule_service.run_due_schedules``.

Phase 5b: this module STAYS SYNC (no ``_async`` implementations).
It has no DB queries of its own — it only passes ``db`` through to
``ingest.run.run_batch``, which takes a sync ``Session`` — and all
its callers (the worker, scripts, ``lark_ingest_service``) are sync.
"""

from __future__ import annotations

from sqlalchemy.orm import Session

from services.rag_mcp_server.config import settings
from services.rag_mcp_server.rag.ingest.run import run_batch
from services.rag_mcp_server.rag.ingest.sources import LocalDirSource, MinioInboxSource


def run_ingest_batch(db: Session, *, inbox: str | None = None,
                     use_minio: bool | None = None, bucket: str | None = None,
                     force: bool = False, dry_run: bool = False,
                     source=None, collection_name: str | None = None) -> dict:
    """Run one ingest batch from the configured inbox. Returns a summary.

    Defaults come from settings (``INGEST_INBOX_DIR`` /
    ``INGEST_USE_MINIO`` / ``INGEST_MINIO_BUCKET``); explicit arguments
    win. ``source`` overrides the inbox entirely (e.g. a
    ``DocumentStoreSource`` for the worker RAG batch);
    ``collection_name`` selects the Qdrant collection for ``documents``
    rows (default ``settings.qdrant_collection``). No retries here:
    beat re-fires on the schedule anyway, and the watermark makes a
    re-run skip what already succeeded.
    """
    if source is None:
        if use_minio is None:
            use_minio = settings.ingest_use_minio
        if use_minio:
            source = MinioInboxSource(bucket or settings.ingest_minio_bucket)
        else:
            source = LocalDirSource(inbox or settings.ingest_inbox_dir)
    return run_batch(source=source, db=db, force=force, dry_run=dry_run,
                     collection_name=collection_name)
