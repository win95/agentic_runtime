"""Drop RAG/ontology tables moved to rag_service database.

Safe no-op when tables are already gone (IF EXISTS). Run after deploying
the rag-mcp-server and migrating data if needed.
"""

from __future__ import annotations

from alembic import op

revision: str = "0018_drop_rag_tables"
down_revision: str | None = "0017_audit_resolved_upstream"
branch_labels = None
depends_on = None

_RAG_TABLES = (
    "document_acls",
    "documents",
    "ingest_quarantine",
    "ingest_runs",
    "ontology_projection_state",
    "ontology_relationships",
    "ontology_entities",
)


def upgrade() -> None:
    for table in _RAG_TABLES:
        op.execute(f'DROP TABLE IF EXISTS "{table}" CASCADE')


def downgrade() -> None:
    # Destructive cutover — schema restore belongs in rag_service migrations.
    pass