"""Add user_permissions: what each user may do with the bots.

One row per (user, permission): crm_admin, ops_alert, crm_notify,
crm_access (see models.PERMISSIONS). Replaces per-service env lists
(LARK_CRM_ADMIN_EMAILS, LARK_OPS_ALERT_EMAILS, CRM_NOTIFY_RECIPIENTS),
which stay as a fallback when this service is down.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "user_permissions",
        sa.Column("user_id", sa.String(36), sa.ForeignKey("users.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("permission", sa.String(64), primary_key=True),
        sa.Column("granted_by", sa.String(255), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
    )
    op.create_index("ix_user_permissions_permission", "user_permissions", ["permission"])


def downgrade() -> None:
    op.drop_index("ix_user_permissions_permission", table_name="user_permissions")
    op.drop_table("user_permissions")
