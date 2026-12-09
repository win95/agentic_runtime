"""Mission runtime phase 4 (F5/F8/D8 + work state).

- ``mission_runtimes.generation`` + ``work_state``: a (session,
  mission) pair can now have several runtimes over time. The phase-3
  unique key ``(session_id, mission_id)`` is replaced by
  ``(session_id, mission_id, generation)`` — starting a new runtime
  for the same pair no longer violates it. ``work_state`` is the
  single source of truth for what the previous execution left behind
  (artifacts + last outcome, B3 cách (ii)).
- ``executions.mission_runtime_id``: the runtime generation an
  execution ran under, so the history load (D8) can filter turns to
  exactly one runtime instead of the whole session.
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

revision: str = "0020_mission_runtime_phase4"
down_revision: str | None = "0019_mission_runtime_todos"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # mission_runtimes: generation + work_state. The unique-key swap
    # goes through batch mode so it runs on SQLite (tests) as well as
    # Postgres — plain DROP CONSTRAINT is not valid SQLite.
    with op.batch_alter_table("mission_runtimes", recreate="always") as batch:
        batch.add_column(sa.Column("generation", sa.Integer(), nullable=False, server_default="1"))
        batch.add_column(sa.Column("work_state", sa.JSON(), nullable=True))
        batch.drop_constraint("uq_mission_runtimes_session_mission", type_="unique")
        batch.create_unique_constraint(
            "uq_mission_runtimes_session_mission_gen",
            ["session_id", "mission_id", "generation"],
        )
    # Existing rows are generation 1 (the server default already
    # wrote 1); NULL work_state means "nothing left behind yet" and
    # the code reads it as {} — no backfill needed.
    op.execute("UPDATE mission_runtimes SET work_state = '{}' WHERE work_state IS NULL")
    with op.batch_alter_table("mission_runtimes", recreate="always") as batch:
        batch.alter_column("work_state", nullable=False)
    # executions: stamp the runtime generation (D8 history filter).
    # NULL for runs that predate phase 4 — no backfill: a pre-phase-4
    # turn cannot be attributed to a generation after the fact.
    op.add_column(
        "executions",
        sa.Column("mission_runtime_id", sa.String(length=64), nullable=True),
    )
    op.create_index("ix_executions_mission_runtime_id", "executions", ["mission_runtime_id"])


def downgrade() -> None:
    op.drop_index("ix_executions_mission_runtime_id", table_name="executions")
    op.drop_column("executions", "mission_runtime_id")
    with op.batch_alter_table("mission_runtimes", recreate="always") as batch:
        batch.alter_column("work_state", nullable=True)
    op.execute("UPDATE mission_runtimes SET work_state = NULL")
    with op.batch_alter_table("mission_runtimes", recreate="always") as batch:
        batch.drop_column("work_state")
        batch.drop_constraint("uq_mission_runtimes_session_mission_gen", type_="unique")
        batch.create_unique_constraint(
            "uq_mission_runtimes_session_mission", ["session_id", "mission_id"]
        )
        batch.drop_column("generation")
