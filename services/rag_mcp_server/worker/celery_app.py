"""Celery app for RAG ingest + ontology projection."""

from __future__ import annotations

from celery import Celery

from services.rag_mcp_server.config import settings

celery_app = Celery(
    "rag_mcp_server",
    broker=settings.celery_broker_url,
    backend=settings.celery_result_backend,
    include=["services.rag_mcp_server.worker.tasks"],
)

celery_app.conf.update(
    task_acks_late=True,
    worker_prefetch_multiplier=1,
    result_expires=86400,
    beat_schedule={
        "rag-run-ingest-batch": {
            "task": "rag_mcp_server.worker.tasks.run_ingest_batch",
            "schedule": float(settings.ingest_interval_seconds),
        },
        "rag-projection-drain": {
            "task": "rag_mcp_server.worker.tasks.projection_drain",
            "schedule": float(settings.projection_drain_interval_seconds),
        },
    },
)