"""Manual operator run: Lark sources -> RAG service worker collection (HTTP)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from infra.config import settings  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", action="append", default=[])
    parser.add_argument("--table", action="append", default=[])
    parser.add_argument("--doc", action="append", default=[])
    parser.add_argument("--wiki-space", default=None)
    parser.add_argument("--ingest-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)

    if not args.ingest_only and not args.base and not args.doc and not args.wiki_space:
        parser.error("give at least one of --base / --doc / --wiki-space, or --ingest-only")

    base_url = (os.environ.get("RAG_SERVICE_URL") or settings.rag_service_url).rstrip("/")
    api_key = os.environ.get("RAG_SERVICE_API_KEY") or os.environ.get("API_KEY") or ""
    headers = {"X-API-Key": api_key} if api_key else {}
    payload = {
        "base": args.base,
        "table": args.table,
        "doc": args.doc,
        "wiki_space": args.wiki_space,
        "ingest_only": args.ingest_only,
        "dry_run": args.dry_run,
        "force": args.force,
    }
    try:
        resp = httpx.post(
            f"{base_url}/internal/lark-worker-ingest",
            json=payload,
            headers=headers,
            timeout=600.0,
        )
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL: could not call RAG service at {base_url}: {exc}")
        return 1
    data = resp.json()
    print(json.dumps(data, ensure_ascii=False, indent=2))
    failed = False
    for item in data.get("bases") or []:
        failed = failed or bool(item.get("errors"))
    docs = data.get("docs")
    if isinstance(docs, dict):
        failed = failed or bool(docs.get("errors"))
    worker = data.get("worker_ingest") or {}
    failed = failed or bool(worker.get("failed")) or bool(worker.get("rows_failed"))
    print("FAIL: lark worker ingest" if failed else "PASS: lark worker ingest")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())