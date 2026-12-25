"""Smoke-test chat + optional embeddings via runtime/llm_factory (reads .env).

Usage (repo root):
  python scripts/manual/probe_llm.py
  python scripts/manual/probe_llm.py --message "Xin chào"
  python scripts/manual/probe_llm.py --embed "probe text"

Exit: 0 on success, 1 on LLM/embed error, 2 on missing config.

Bedrock + ``aws login`` needs ``pip install 'botocore[crt]'`` in the project venv.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description="Probe configured LLM provider")
    parser.add_argument(
        "--message",
        default="Reply with exactly one word: pong.",
        help="User message for a single chat turn",
    )
    parser.add_argument(
        "--embed",
        metavar="TEXT",
        default="",
        help="If set, also run an embedding probe on this text",
    )
    parser.add_argument("--max-tokens", type=int, default=64)
    args = parser.parse_args()

    from infra.config import settings
    from runtime.llm_factory import (
        build_chat_model,
        build_embeddings,
        missing_llm_config,
        require_llm_config,
    )

    missing = missing_llm_config()
    if missing:
        print("FAIL: missing config:", ", ".join(missing))
        return 2

    print("provider:", settings.llm_provider)
    print("chat model:", settings.llm_model)
    if settings.llm_provider == "bedrock":
        print("aws_region:", settings.aws_region, "profile:", settings.aws_profile or "(default chain)")
    elif settings.llm_provider == "litellm":
        print("api_base:", settings.llm_api_base)
    elif settings.llm_provider == "cloudflare":
        print("account:", settings.cloudflare_account_id[:8] + "..." if settings.cloudflare_account_id else "")

    try:
        require_llm_config()
    except ValueError as exc:
        print("FAIL:", exc)
        return 2

    chat = build_chat_model()
    t0 = time.perf_counter()
    try:
        reply = chat.invoke(args.message)
    except Exception as exc:
        print("FAIL: chat invoke:", exc)
        return 1
    elapsed = time.perf_counter() - t0
    text = getattr(reply, "content", reply)
    if not isinstance(text, str):
        text = str(text)
    print(f"OK: chat ({elapsed:.2f}s):", text.strip()[:500])

    if args.embed:
        print("embed model:", settings.embedding_model)
        emb = build_embeddings()
        t1 = time.perf_counter()
        try:
            vec = emb.embed_query(args.embed)
        except Exception as exc:
            print("FAIL: embed:", exc)
            return 1
        print(f"OK: embed ({time.perf_counter() - t1:.2f}s), dim={len(vec)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())