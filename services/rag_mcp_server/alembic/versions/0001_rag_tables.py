"""Squashed RAG tables — ingest, ontology (state-only), documents.

Combines platform migrations: 0001 ingest, 0003/0004/0015 ontology,
0012 documents.
"""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

revision: str = "0001"
down_revision: Union[str, Sequence[str], None] = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "ingest_runs",
        sa.Column("id", sa.String(length=128), nullable=False),
        sa.Column("source", sa.String(length=512), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("rows_ok", sa.Integer(), nullable=False),
        sa.Column("rows_failed", sa.Integer(), nullable=False),
        sa.Column("errors", sa.JSON(), nullable=False),
        sa.Column("started_at", sa.DateTime(), nullable=False),
        sa.Column("finished_at", sa.DateTime(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_ingest_runs_source", "ingest_runs", ["source"], unique=False)

    op.create_table(
        "ingest_quarantine",
        sa.Column("id", sa.String(length=128), nullable=False),
        sa.Column("run_id", sa.String(length=128), nullable=False),
        sa.Column("source", sa.String(length=512), nullable=False),
        sa.Column("row", sa.JSON(), nullable=False),
        sa.Column("error", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.ForeignKeyConstraint(["run_id"], ["ingest_runs.id"]),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_ingest_quarantine_run_id", "ingest_quarantine", ["run_id"], unique=False
    )

    op.create_table(
        "ontology_entities",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("entity_type", sa.String(length=64), nullable=False),
        sa.Column("entity_key", sa.String(length=200), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="active"),
        sa.Column("trace_id", sa.String(length=100), nullable=False),
        sa.Column("source_event_id", sa.String(length=100), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("entity_type", "entity_key", name="uq_ontology_entities_key"),
    )
    op.create_index("ix_ontology_entities_type", "ontology_entities", ["entity_type"])

    op.create_table(
        "ontology_relationships",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("relationship_type", sa.String(length=64), nullable=False),
        sa.Column("source_type", sa.String(length=64), nullable=False),
        sa.Column("source_key", sa.String(length=200), nullable=False),
        sa.Column("target_type", sa.String(length=64), nullable=False),
        sa.Column("target_key", sa.String(length=200), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        sa.Column("status", sa.String(length=20), nullable=False, server_default="active"),
        sa.Column("trace_id", sa.String(length=100), nullable=False),
        sa.Column("source_event_id", sa.String(length=100), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "relationship_type",
            "source_type",
            "source_key",
            "target_type",
            "target_key",
            name="uq_ontology_relationships_edge",
        ),
    )
    op.create_index(
        "ix_ontology_relationships_source",
        "ontology_relationships",
        ["source_type", "source_key"],
    )
    op.create_index(
        "ix_ontology_relationships_target",
        "ontology_relationships",
        ["target_type", "target_key"],
    )

    op.create_table(
        "ontology_projection_state",
        sa.Column("id", sa.String(length=36), nullable=False),
        sa.Column("subject_kind", sa.String(length=16), nullable=False),
        sa.Column("subject_ref", sa.String(length=300), nullable=False),
        sa.Column("canonical_version", sa.Integer(), nullable=False),
        sa.Column("projected_version", sa.Integer(), nullable=True),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="pending"),
        sa.Column("change_type", sa.String(length=16), nullable=True),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("last_error", sa.Text(), nullable=True),
        sa.Column("last_enqueued_at", sa.DateTime(), nullable=True),
        sa.Column("last_projected_at", sa.DateTime(), nullable=True),
        sa.Column("trace_id", sa.String(length=100), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "subject_kind", "subject_ref", name="uq_ontology_projection_state_ref"
        ),
    )
    op.create_index(
        "ix_ontology_projection_state_status",
        "ontology_projection_state",
        ["status"],
    )

    op.create_table(
        "documents",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("doc_id", sa.String(128), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("title", sa.String(256), nullable=False, server_default=""),
        sa.Column("filename", sa.String(256), nullable=False, server_default=""),
        sa.Column("object_key", sa.String(512), nullable=False, server_default=""),
        sa.Column(
            "content_type",
            sa.String(128),
            nullable=False,
            server_default="application/octet-stream",
        ),
        sa.Column("content_hash", sa.String(64), nullable=False, server_default=""),
        sa.Column("size_bytes", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("owner_user_id", sa.String(128), nullable=True),
        sa.Column("asset_id", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.UniqueConstraint("doc_id", "version", name="uq_documents_doc_id_version"),
    )
    op.create_index("ix_documents_doc_id", "documents", ["doc_id"])
    op.create_index("ix_documents_owner_user_id", "documents", ["owner_user_id"])

    op.create_table(
        "document_acls",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("doc_id", sa.String(128), nullable=False),
        sa.Column("principal_user_id", sa.String(128), nullable=False),
        sa.Column("permission", sa.String(16), nullable=False, server_default="read"),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.UniqueConstraint(
            "doc_id",
            "principal_user_id",
            "permission",
            name="uq_document_acls_doc_principal_permission",
        ),
    )
    op.create_index("ix_document_acls_doc_id", "document_acls", ["doc_id"])


def downgrade() -> None:
    op.drop_index("ix_document_acls_doc_id", table_name="document_acls")
    op.drop_table("document_acls")
    op.drop_index("ix_documents_owner_user_id", table_name="documents")
    op.drop_index("ix_documents_doc_id", table_name="documents")
    op.drop_table("documents")
    op.drop_index("ix_ontology_projection_state_status", table_name="ontology_projection_state")
    op.drop_table("ontology_projection_state")
    op.drop_index("ix_ontology_relationships_target", table_name="ontology_relationships")
    op.drop_index("ix_ontology_relationships_source", table_name="ontology_relationships")
    op.drop_table("ontology_relationships")
    op.drop_index("ix_ontology_entities_type", table_name="ontology_entities")
    op.drop_table("ontology_entities")
    op.drop_index("ix_ingest_quarantine_run_id", table_name="ingest_quarantine")
    op.drop_table("ingest_quarantine")
    op.drop_index("ix_ingest_runs_source", table_name="ingest_runs")
    op.drop_table("ingest_runs")