"""Add crm_staff + crm_staff_leaders: the CRM Staff table snapshot.

user-service is the CRM authorization center: lark-frame syncs the Staff
table here and lark-frame / awing-base ask crm_authz for decisions.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "crm_staff",
        sa.Column("record_id", sa.String(64), primary_key=True),
        sa.Column("email", sa.String(255), nullable=False, server_default=""),
        sa.Column("open_id", sa.String(255), nullable=False, server_default=""),
        sa.Column("name", sa.String(255), nullable=False, server_default=""),
        sa.Column("lark_name", sa.String(255), nullable=False, server_default=""),
        sa.Column("dept", sa.String(255), nullable=False, server_default=""),
        sa.Column("phong", sa.String(255), nullable=False, server_default=""),
        sa.Column("is_bu_leader", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("synced_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_crm_staff_email", "crm_staff", ["email"])
    op.create_index("ix_crm_staff_open_id", "crm_staff", ["open_id"])
    op.create_table(
        "crm_staff_leaders",
        sa.Column(
            "record_id",
            sa.String(64),
            sa.ForeignKey("crm_staff.record_id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("leader_open_id", sa.String(255), primary_key=True),
    )
    op.create_index("ix_crm_staff_leaders_leader_open_id", "crm_staff_leaders", ["leader_open_id"])


def downgrade() -> None:
    op.drop_index("ix_crm_staff_leaders_leader_open_id", table_name="crm_staff_leaders")
    op.drop_table("crm_staff_leaders")
    op.drop_index("ix_crm_staff_open_id", table_name="crm_staff")
    op.drop_index("ix_crm_staff_email", table_name="crm_staff")
    op.drop_table("crm_staff")
