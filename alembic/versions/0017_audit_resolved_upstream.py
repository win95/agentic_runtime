"""Audit rows: ``resolved_args`` + ``upstream_tool`` columns.

A tool call used to write 2-3 ``audit_logs`` rows (the agent's call,
the guard-wrapped inner call, the MCP alias call). The handler now
writes ONE row per agent-visible call and records the guard-resolved
arguments and the upstream tool name on it. Both columns are nullable;
existing rows keep NULL.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0017_audit_resolved_upstream"
down_revision: str | None = "0016_schedule_source"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("audit_logs") as batch_op:
        batch_op.add_column(sa.Column("resolved_args", sa.Text(), nullable=True))
        batch_op.add_column(
            sa.Column("upstream_tool", sa.String(length=128), nullable=True)
        )


def downgrade() -> None:
    with op.batch_alter_table("audit_logs") as batch_op:
        batch_op.drop_column("upstream_tool")
        batch_op.drop_column("resolved_args")
