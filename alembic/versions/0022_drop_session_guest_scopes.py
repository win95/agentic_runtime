"""Drop ``session_guest_scopes`` (2026-12-24).

Legacy table of the removed hotel guest channel (created in 0009):
no code reads or writes it since the guest channel was removed on
2026-12-23. Downgrade recreates the empty table; its rows are gone.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0022_drop_session_guest_scopes"
down_revision: str | None = "0021_mission_runtime_cycles"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_table("session_guest_scopes")


def downgrade() -> None:
    op.create_table(
        "session_guest_scopes",
        sa.Column("session_id", sa.String(128), nullable=False),
        sa.Column("guest_id", sa.String(128), nullable=False),
        sa.Column("guest_phone", sa.String(64), nullable=True),
        sa.Column("mission_id", sa.String(128), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=False),
        sa.Column("updated_at", sa.DateTime(), nullable=False),
        sa.PrimaryKeyConstraint("session_id"),
    )
