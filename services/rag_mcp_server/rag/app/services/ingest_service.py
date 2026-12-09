"""Batch ingest service (Option B) — thin wrapper over ``ingest.run``."""

from __future__ import annotations

from sqlalchemy.orm import Session

from services.rag_mcp_server.config import settings
from services.rag_mcp_server.rag.ingest.run import run_batch
from services.rag_mcp_server.rag.ingest.sources import LocalDirSource, MinioInboxSource


def run_ingest_batch(db: Session, *, inbox: str | None = None,
                     use_minio: bool | None = None, bucket: str | None = None,
                     force: bool = False, dry_run: bool = False,
                     source=None, collection_name: str | None = None) -> dict:
    """Run one ingest batch from the configured inbox. Returns a summary."""
    if source is None:
        if use_minio is None:
            use_minio = settings.ingest_use_minio
        if use_minio:
            source = MinioInboxSource(bucket or settings.ingest_minio_bucket)
        else:
            source = LocalDirSource(inbox or settings.ingest_inbox_dir)
    return run_batch(source=source, db=db, force=force, dry_run=dry_run,
                     collection_name=collection_name)
