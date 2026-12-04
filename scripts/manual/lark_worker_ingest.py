"""Manual operator run: Lark sources -> document store -> worker RAG (B3, D6).

Reads Lark Base tables and/or Lark Docs / wiki pages through the
agent's own Lark app (tenant token from LARK_APP_ID / LARK_APP_SECRET
in .env), stores each item as a versioned managed document (original
in MinIO via document_service), then ingests the document store into
the worker's dedicated Qdrant collection
(``settings.qdrant_worker_collection``). A re-run is idempotent:
unchanged items are skipped, changed items become a new version, and
the batch watermark skips already-ingested versions.

Requires the live stack: Postgres, MinIO, Qdrant, and the embedding
endpoint (ingest embeds content). The Base / Doc must be shared with
the bot first (same as the CRM base). Run from the repo root with the
project venv:

    .venv/bin/python scripts/manual/lark_worker_ingest.py --base <app_token>
    .venv/bin/python scripts/manual/lark_worker_ingest.py --base <app_token> --table <table_id>
    .venv/bin/python scripts/manual/lark_worker_ingest.py --doc <document_id> --doc <document_id>
    .venv/bin/python scripts/manual/lark_worker_ingest.py --wiki-space <space_id>
    .venv/bin/python scripts/manual/lark_worker_ingest.py --ingest-only
    .venv/bin/python scripts/manual/lark_worker_ingest.py --base <app_token> --dry-run

Exit code: 0 when every step succeeded, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.core.db import SessionLocal  # noqa: E402
from app.services import lark_ingest_service  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", action="append", default=[],
        help="Lark Base app_token to ingest (repeatable; from the Base URL)",
    )
    parser.add_argument(
        "--table", action="append", default=[],
        help="table_id to restrict a --base ingest to (repeatable)",
    )
    parser.add_argument(
        "--doc", action="append", default=[],
        help="Lark Doc document_id to ingest (repeatable)",
    )
    parser.add_argument(
        "--wiki-space", default=None,
        help="wiki space_id to walk (every docx node is ingested)",
    )
    parser.add_argument(
        "--ingest-only", action="store_true",
        help="skip the Lark reads; only run the store -> Qdrant batch",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="validate only; the batch touches nothing",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="reprocess files the watermark would skip",
    )
    args = parser.parse_args(argv)

    if not args.ingest_only and not args.base and not args.doc and not args.wiki_space:
        parser.error("give at least one of --base / --doc / --wiki-space, or --ingest-only")

    db = SessionLocal()
    failed = False
    try:
        if not args.ingest_only:
            for app_token in args.base:
                summary = lark_ingest_service.ingest_lark_base(
                    db, app_token=app_token,
                    table_ids=args.table or None,
                )
                print(f"base {app_token}: {json.dumps(summary, ensure_ascii=False)}")
                failed = failed or bool(summary["errors"])
            if args.doc or args.wiki_space:
                summary = lark_ingest_service.ingest_lark_docs(
                    db, document_ids=args.doc or None,
                    wiki_space_id=args.wiki_space,
                )
                print(f"docs: {json.dumps(summary, ensure_ascii=False)}")
                failed = failed or bool(summary["errors"])
        summary = lark_ingest_service.run_worker_ingest(
            db, force=args.force, dry_run=args.dry_run
        )
        print(f"worker ingest: {json.dumps(summary, ensure_ascii=False)}")
        failed = failed or bool(summary["failed"]) or bool(summary["rows_failed"])
    finally:
        db.close()
    print("FAIL: lark worker ingest" if failed else "PASS: lark worker ingest")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
