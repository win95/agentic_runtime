"""Add the tasklist_memberships table (agent_lark_me, option A).

One row per (tasklist_guid, member_open_id) pair synced by the
``mode == sync_membership`` loop: the loop reads a tasklist's tasks
and replaces the stored member set for that tasklist. Members are
Lark open_ids only — no link to a platform user (option B, not built).
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "tasklist_memberships",
        sa.Column("tasklist_guid", sa.String(255), nullable=False),
        sa.Column("member_open_id", sa.String(255), nullable=False),
        sa.Column("last_seen_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("tasklist_guid", "member_open_id"),
    )
    op.create_index(
        "ix_tasklist_memberships_member_open_id",
        "tasklist_memberships",
        ["member_open_id"],
    )


def downgrade() -> None:
    op.drop_index(
        "ix_tasklist_memberships_member_open_id",
        table_name="tasklist_memberships",
    )
    op.drop_table("tasklist_memberships")
