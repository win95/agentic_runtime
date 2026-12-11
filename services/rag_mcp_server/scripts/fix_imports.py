#!/usr/bin/env python3
"""Rewrite imports under services/rag_mcp_server after git mv (Phase 1)."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = list(ROOT.rglob("*.py"))

REPLACEMENTS: list[tuple[str, str]] = [
    (r"\bfrom services\.rag_mcp_server\.rag\.runtime\.embedding_cache\b", "from services.rag_mcp_server.rag.runtime.embedding_cache"),
    (r"\bfrom runtime\.embedding_cache\b", "from services.rag_mcp_server.rag.runtime.embedding_cache"),
    (r"\bimport runtime\.embedding_cache\b", "import services.rag_mcp_server.rag.runtime.embedding_cache as embedding_cache"),
    (r"\bfrom runtime\.retrieval_", "from services.rag_mcp_server.rag.runtime.retrieval_"),
    (r"\bimport runtime\.retrieval_", "import services.rag_mcp_server.rag.runtime.retrieval_"),
    (r"\bfrom infra\.qdrant_client\b", "from services.rag_mcp_server.rag.infra.qdrant_client"),
    (r"\bfrom infra\.graph_client\b", "from services.rag_mcp_server.rag.infra.graph_client"),
    (r"\bfrom infra\.repositories\b", "from services.rag_mcp_server.rag.infra.repositories"),
    (r"\bfrom infra import repositories\b", "from services.rag_mcp_server.rag.infra import repositories"),
    (r"\bfrom ontology\.", "from services.rag_mcp_server.rag.ontology."),
    (r"\bimport ontology\.", "import services.rag_mcp_server.rag.ontology."),
    (r"\bfrom ingest\.", "from services.rag_mcp_server.rag.ingest."),
    (r"\bfrom ingest import\b", "from services.rag_mcp_server.rag.ingest import"),
    (r"\bimport ingest\.", "import services.rag_mcp_server.rag.ingest."),
    (r"\bfrom app\.config import settings\b", "from services.rag_mcp_server.config import settings"),
    (r"\bfrom app\.models\.document\b", "from services.rag_mcp_server.rag.app.models.document"),
    (r"\bfrom app\.models\.ingest\b", "from services.rag_mcp_server.rag.app.models.ingest"),
    (r"\bfrom app\.schemas\.document\b", "from services.rag_mcp_server.rag.app.schemas.document"),
    (r"\bfrom app\.schemas\.ontology\b", "from services.rag_mcp_server.rag.app.schemas.ontology"),
    (r"\bfrom app\.schemas import\b", "from services.rag_mcp_server.rag.app import schemas as"),
    (r"\bfrom app\.services import document_service\b", "from services.rag_mcp_server.rag.app.services import document_service"),
    (r"\bfrom app\.services import ingest_service\b", "from services.rag_mcp_server.rag.app.services import ingest_service"),
    (r"\bfrom app\.services import lark_ingest_service\b", "from services.rag_mcp_server.rag.app.services import lark_ingest_service"),
    (r"\bfrom app\.services\.document_service\b", "from services.rag_mcp_server.rag.app.services.document_service"),
    (r"\bfrom app\.services\.ingest_service\b", "from services.rag_mcp_server.rag.app.services.ingest_service"),
    (r"\bfrom app\.services\.lark_ingest_service\b", "from services.rag_mcp_server.rag.app.services.lark_ingest_service"),
    (r"\bfrom app\.repositories\.document_repository\b", "from services.rag_mcp_server.rag.app.repositories.document_repository"),
    (r"\bfrom app\.repositories\.async_document_repository\b", "from services.rag_mcp_server.rag.app.repositories.async_document_repository"),
    (r"\bfrom app\.repositories\.base\b", "from services.rag_mcp_server.rag.app.repositories.base"),
    (r"\bfrom app\.repositories\.async_base\b", "from services.rag_mcp_server.rag.app.repositories.async_base"),
    (r"\bfrom app\.core\.db import get_db\b", "from services.rag_mcp_server.db import get_db"),
    (r"\bfrom app\.core\.db import SessionLocal\b", "from services.rag_mcp_server.db import SessionLocal"),
    (r"\bfrom app\.core\.security import require_api_key\b", "from services.rag_mcp_server.dependencies import require_api_key"),
    (r"\bfrom app\.core\.security import get_current_user, require_api_key_or_user\b", "from services.rag_mcp_server.dependencies import get_current_user, require_api_key_or_user"),
    (r"\bfrom app\.core\.security import get_current_user\b", "from services.rag_mcp_server.dependencies import get_current_user"),
    (r"\bfrom app\.core\.exceptions import require_found\b", "from services.rag_mcp_server.exceptions import require_found"),
    (r"\bfrom app\.dependencies import get_document_service\b", "from services.rag_mcp_server.dependencies import get_document_service"),
]


def fix_file(path: Path) -> bool:
    text = path.read_text(encoding="utf-8")
    original = text
    for pattern, repl in REPLACEMENTS:
        text = re.sub(pattern, repl, text)
    if text != original:
        path.write_text(text, encoding="utf-8")
        return True
    return False


def main() -> None:
    changed = 0
    for path in PY:
        if path.name == "fix_imports.py":
            continue
        if fix_file(path):
            changed += 1
            print(path.relative_to(ROOT.parents[1]))
    print(f"updated {changed} files")


if __name__ == "__main__":
    main()