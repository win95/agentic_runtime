"""Ontology tests moved to services/rag_mcp_server — skip legacy imports."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.skip(
    reason="ontology domain lives in services/rag_mcp_server (run rag service tests)"
)