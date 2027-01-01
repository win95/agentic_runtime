"""Smoke test end-to-end (stdlib + httpx only)."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import httpx

REQUIRED_ENV = ["LLM_API_BASE", "LLM_API_KEY", "LLM_MODEL", "EMBEDDING_MODEL"]
POLL_TIMEOUT_SECONDS = 300
POLL_INTERVAL_SECONDS = 5


def load_dotenv(path: Path | None = None) -> Path | None:
    """Load KEY=VALUE lines from a .env file into os.environ (stdlib only)."""
    start = Path(path) if path is not None else Path(__file__).resolve().parent
    candidates = [start, *start.parents]
    for directory in candidates:
        dotenv = directory / ".env"
        if not dotenv.is_file():
            continue
        for raw in dotenv.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            if key and key not in os.environ:
                os.environ[key] = value
        return dotenv
    return None


def check_env() -> list[str]:
    return [name for name in REQUIRED_ENV if not os.environ.get(name)]


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Smoke test the agentic runtime end-to-end.")
    parser.add_argument(
        "--api-base",
        default=os.environ.get("API_BASE", "http://localhost:8000"),
        help="API base URL (default: $API_BASE or http://localhost:8000)",
    )
    parser.add_argument("--mission", required=True, help="mission id to run")
    parser.add_argument("--request", default="ping",
                        help='execution input {"request": ...} (default: ping)')
    parser.add_argument(
        "--timeout",
        type=int,
        default=POLL_TIMEOUT_SECONDS,
        help=f"Max seconds to wait for completion (default {POLL_TIMEOUT_SECONDS})",
    )
    args = parser.parse_args()

    missing = check_env()
    if missing:
        print(f"ERROR: missing required env vars: {', '.join(missing)}")
        print("Copy .env.example to .env and fill LLM_API_BASE, LLM_API_KEY, "
              "LLM_MODEL, EMBEDDING_MODEL.")
        return 2

    payload = {"mission_id": args.mission, "input": {"request": args.request}}
    headers = {}
    if os.environ.get("API_KEY"):
        headers["X-API-Key"] = os.environ["API_KEY"]
    try:
        with httpx.Client(base_url=args.api_base, timeout=30, headers=headers) as client:
            response = client.post("/executions", json=payload)
            response.raise_for_status()
            created = response.json()
            execution_id = created["execution_id"]
            print(f"Execution created: {execution_id} (status {created.get('status')})")

            deadline = time.monotonic() + args.timeout
            final = None
            while time.monotonic() < deadline:
                time.sleep(POLL_INTERVAL_SECONDS)
                response = client.get(f"/executions/{execution_id}")
                response.raise_for_status()
                final = response.json()
                status = final.get("status")
                print(f"  ... {status}")
                if status in ("SUCCEEDED", "FAILED", "CANCELLED"):
                    break
            else:
                print(f"ERROR: execution did not finish within {args.timeout}s")
                return 3

            result = {}
            if final.get("status") == "SUCCEEDED":
                response = client.get(f"/executions/{execution_id}/result")
                if response.status_code == 200:
                    result = response.json()
    except httpx.HTTPError as exc:
        print(f"ERROR: API request failed: {exc}")
        print("Is the API running? `docker compose up -d` then retry.")
        return 4

    status = final.get("status")
    output = result.get("output") or {}
    evidence = result.get("evidence") or []
    print(f"\nStatus: {status}")
    print(f"Answer: {str(output.get('answer') or '')[:500]}")
    print(f"Evidence items: {len(evidence)}")
    print(f"Report location: {output.get('report_location') or output.get('report_storage')}")
    if status != "SUCCEEDED":
        print(f"ERROR: execution ended with status {status}: {final.get('error')}")
        return 5
    print("Smoke test PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
