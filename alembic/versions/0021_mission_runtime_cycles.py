"""Mission runtime cycle model (2026-12-09).

- ``mission_runtimes.cycles_completed``: completed cycles (the
  F9+F10 cap counts these, not dispatched rounds).
- ``mission_runtimes.cycle_rest_until``: when the rest after a
  completed cycle ends; NULL means the runtime is mid-cycle (or
  never started one).
- ``mission_runtimes.cycle_rounds``: rounds dispatched in the
  current cycle (reset at cycle start, capped by
  MISSION_RUNTIME_ACTIVE_MAX_TODOS_PER_CYCLE).
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0021_mission_runtime_cycles"
down_revision: str | None = "0020_mission_runtime_phase4"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Plain adds: batch mode so the migration runs on SQLite (tests)
    # as well as Postgres. Existing rows start at cycle 0, mid-cycle
    # (no rest pending) — a runtime active before this migration
    # resumes its current list on the next tick, it does not restart.
    with op.batch_alter_table("mission_runtimes", recreate="auto") as batch:
        batch.add_column(
            sa.Column("cycles_completed", sa.Integer(), nullable=False, server_default="0")
        )
        batch.add_column(sa.Column("cycle_rest_until", sa.DateTime(), nullable=True))
        batch.add_column(
            sa.Column("cycle_rounds", sa.Integer(), nullable=False, server_default="0")
        )


def downgrade() -> None:
    with op.batch_alter_table("mission_runtimes", recreate="auto") as batch:
        batch.drop_column("cycle_rounds")
        batch.drop_column("cycle_rest_until")
        batch.drop_column("cycles_completed")
