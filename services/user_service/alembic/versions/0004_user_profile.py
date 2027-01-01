"""Add profile columns to users (agent_lark_me identity enrichment).

``display_name`` / ``contact_email`` come from the Lark contact API on
user sync (scopes ``contact:user.base:readonly`` and
``contact:user.email:readonly``). ``contact_email`` is NOT the login
``email`` — a synced Lark user keeps its synthetic unique login email
(``lark-<open_id>@lark.local``), so a real address can never collide
with an account registered by hand. ``profile_synced_at`` records the
last successful lookup. All nullable: a user without the scope (or
created before this migration) simply has no profile yet.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("users") as batch:
        batch.add_column(sa.Column("display_name", sa.String(255), nullable=True))
        batch.add_column(sa.Column("contact_email", sa.String(255), nullable=True))
        batch.add_column(sa.Column("profile_synced_at", sa.DateTime(), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("users") as batch:
        batch.drop_column("profile_synced_at")
        batch.drop_column("contact_email")
        batch.drop_column("display_name")
