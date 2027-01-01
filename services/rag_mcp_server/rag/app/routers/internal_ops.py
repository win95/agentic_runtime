"""Internal operator endpoints (API key)."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from services.rag_mcp_server.db import SessionLocal
from services.rag_mcp_server.dependencies import require_api_key

router = APIRouter(
    prefix="/internal",
    tags=["internal"],
    dependencies=[Depends(require_api_key)],
)


class LarkWorkerIngestRequest(BaseModel):
    base: list[str] = Field(default_factory=list)
    table: list[str] = Field(default_factory=list)
    doc: list[str] = Field(default_factory=list)
    wiki_space: str | None = None
    ingest_only: bool = False
    dry_run: bool = False
    force: bool = False


@router.post("/lark-worker-ingest")
def lark_worker_ingest(body: LarkWorkerIngestRequest) -> dict[str, Any]:
    from services.rag_mcp_server.rag.app.services import lark_ingest_service

    db = SessionLocal()
    summaries: dict[str, Any] = {"bases": [], "docs": None, "worker_ingest": None}
    try:
        if not body.ingest_only:
            for app_token in body.base:
                summaries["bases"].append(
                    lark_ingest_service.ingest_lark_base(
                        db,
                        app_token=app_token,
                        table_ids=body.table or None,
                    )
                )
            if body.doc or body.wiki_space:
                summaries["docs"] = lark_ingest_service.ingest_lark_docs(
                    db,
                    document_ids=body.doc or None,
                    wiki_space_id=body.wiki_space,
                )
        summaries["worker_ingest"] = lark_ingest_service.run_worker_ingest(
            db, force=body.force, dry_run=body.dry_run
        )
        return summaries
    finally:
        db.close()