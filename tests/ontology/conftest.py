"""Ontology tests moved to services/rag_mcp_server — skip legacy imports.

These modules test the platform ontology package (``ontology.*``,
``app.routers.ontology``, platform ``ontology_*`` tables), which PR #21
moved under ``services/rag_mcp_server/rag/ontology`` and migration 0018
dropped. A module-level ``pytestmark`` in a conftest does not apply to
the test modules, and their top-level imports fail at collection, so
they are excluded from collection instead (run the rag service's tests
for that domain).
"""

from __future__ import annotations

collect_ignore_glob = ["test_*.py"]
