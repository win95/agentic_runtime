"""Celery tasks — batch ingest and ontology projection drain."""

from __future__ import annotations

import logging

from services.rag_mcp_server.config import settings
from services.rag_mcp_server.db import SessionLocal
from services.rag_mcp_server.worker.celery_app import celery_app

logger = logging.getLogger(__name__)


@celery_app.task(
    bind=True,
    name="rag_mcp_server.worker.tasks.run_ingest_batch",
    max_retries=0,
)
def run_ingest_batch(self) -> dict:
    db = SessionLocal()
    try:
        from services.rag_mcp_server.rag.app.services import ingest_service

        summary = ingest_service.run_ingest_batch(db)
        if summary.get("failed"):
            logger.warning("Ingest batch failed files: %s", summary["failed"])
        if summary.get("rows_failed"):
            logger.warning(
                "Ingest batch quarantined %d row(s)", summary["rows_failed"]
            )
        return summary
    finally:
        db.close()


@celery_app.task(
    bind=True,
    name="rag_mcp_server.worker.tasks.run_lark_worker_ingest",
    max_retries=0,
)
def run_lark_worker_ingest(self) -> dict:
    db = SessionLocal()
    try:
        from services.rag_mcp_server.rag.app.services import lark_ingest_service

        summary = lark_ingest_service.run_worker_ingest(db)
        if summary.get("failed"):
            logger.warning("Worker ingest failed files: %s", summary["failed"])
        return summary
    finally:
        db.close()


@celery_app.task(
    name="rag_mcp_server.worker.tasks.projection_drain",
    max_retries=0,
)
def projection_drain() -> dict:
    from services.rag_mcp_server.rag.ontology.projection.engine import (
        NEO4J_UNHEALTHY_DETAIL,
        drain_pending_projections,
    )

    db = SessionLocal()
    try:
        result = drain_pending_projections(
            db, limit=settings.projection_drain_batch_size
        )
        if result.get("detail") == NEO4J_UNHEALTHY_DETAIL:
            logger.warning("Projection drain skipped: Neo4j unhealthy")
        return result
    finally:
        db.close()