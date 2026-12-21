"""Drop the crm_access permission rows.

Who may use Agent_CRM is now the CRM Staff table (lark-frame
LARK_USER_GATE=staff), so crm_access left models.PERMISSIONS. Leftover rows
would show up in /admin/permissions under an unknown name; delete them.
"""

from __future__ import annotations

from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DELETE FROM user_permissions WHERE permission = 'crm_access'")


def downgrade() -> None:
    # Deleted grants are not restored.
    pass
