"""Mission runtime tables (phase 3, F3/F4).

``mission_runtimes`` — one row per (session_id, mission_id): the
resolved instance of a mission for one working session, outliving any
single execution. ``mission_runtime_todos`` — that runtime's single
todo list, including the F11 ``pending_approval`` gate state.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0019_mission_runtime_todos"
down_revision: str | None = "0018_drop_rag_tables"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "mission_runtimes",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("mission_id", sa.String(length=128), nullable=False),
        sa.Column("session_id", sa.String(length=128), nullable=False),
        sa.Column("thread_id", sa.String(length=256), nullable=False),
        sa.Column("source", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("setup_todos", sa.JSON(), nullable=False),
        sa.Column("is_active", sa.Boolean(), nullable=False),
        sa.Column("last_tick_at", sa.DateTime(), nullable=True),
        sa.Column("last_refresh_at", sa.DateTime(), nullable=True),
        sa.Column("rounds_completed", sa.Integer(), nullable=False),
        sa.Column("deactivated_reason", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("session_id", "mission_id", name="uq_mission_runtimes_session_mission"),
    )
    op.create_index("ix_mission_runtimes_mission_id", "mission_runtimes", ["mission_id"])
    op.create_index("ix_mission_runtimes_session_id", "mission_runtimes", ["session_id"])
    op.create_table(
        "mission_runtime_todos",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("runtime_id", sa.String(length=64), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("content_hash", sa.String(length=64), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("priority", sa.Integer(), nullable=False),
        sa.Column("origin", sa.String(length=32), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("proposed_by", sa.String(length=128), nullable=True),
        sa.Column("chat_id", sa.String(length=128), nullable=True),
        sa.Column("card_message_id", sa.String(length=128), nullable=True),
        sa.Column("decision_note", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
        sa.Column("updated_at", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["runtime_id"], ["mission_runtimes.id"], name="fk_todos_runtime"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("runtime_id", "content_hash", name="uq_runtime_todos_runtime_content"),
    )
    op.create_index(
        "ix_mission_runtime_todos_runtime_id",
        "mission_runtime_todos",
        ["runtime_id"],
    )


def downgrade() -> None:
    op.drop_index("ix_mission_runtime_todos_runtime_id", table_name="mission_runtime_todos")
    op.drop_table("mission_runtime_todos")
    op.drop_index("ix_mission_runtimes_session_id", table_name="mission_runtimes")
    op.drop_index("ix_mission_runtimes_mission_id", table_name="mission_runtimes")
    op.drop_table("mission_runtimes")
