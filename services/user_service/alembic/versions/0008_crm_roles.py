"""Add crm_roles + crm_role_members: the Base advanced-permission roles.

The roles set on the CRM Base are the source of the CRM row rules.
lark-frame copies them here (rules as JSON, members) next to the Staff
snapshot; crm_authz reads them.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0008"
down_revision: str | None = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "crm_roles",
        sa.Column("role_id", sa.String(64), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False, server_default=""),
        sa.Column("role_type", sa.String(32), nullable=False, server_default=""),
        sa.Column("config", sa.Text(), nullable=False, server_default="{}"),
        sa.Column("synced_at", sa.DateTime(), nullable=False),
    )
    op.create_table(
        "crm_role_members",
        sa.Column(
            "role_id",
            sa.String(64),
            sa.ForeignKey("crm_roles.role_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("member_type", sa.String(32), primary_key=True),
        sa.Column("member_id", sa.String(255), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False, server_default=""),
    )
    op.create_index("ix_crm_role_members_member_id", "crm_role_members", ["member_id"])


def downgrade() -> None:
    op.drop_index("ix_crm_role_members_member_id", table_name="crm_role_members")
    op.drop_table("crm_role_members")
    op.drop_table("crm_roles")
