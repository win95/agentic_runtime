"""Operational catalog tables for batch ingest loaders."""

from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa

from alembic import op

revision: str = "0002"
down_revision: Union[str, Sequence[str], None] = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "fault_history",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("asset_id", sa.String(128), nullable=False),
        sa.Column("code", sa.String(64), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("severity", sa.String(32), nullable=False, server_default="medium"),
        sa.Column("occurred_at", sa.DateTime(), nullable=False),
        sa.Column("resolved_at", sa.DateTime(), nullable=True),
        sa.Column("technician", sa.String(128), nullable=True),
        sa.Column("action", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_fault_history_asset_id", "fault_history", ["asset_id"])

    op.create_table(
        "maintenance_records",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("asset_id", sa.String(128), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("description", sa.Text(), nullable=True),
        sa.Column("performed_at", sa.DateTime(), nullable=False),
        sa.Column("technician", sa.String(128), nullable=True),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_maintenance_records_asset_id", "maintenance_records", ["asset_id"])

    op.create_table(
        "sensor_readings",
        sa.Column("id", sa.String(128), primary_key=True),
        sa.Column("asset_id", sa.String(128), nullable=False),
        sa.Column("metric", sa.String(64), nullable=False),
        sa.Column("value", sa.Float(), nullable=False),
        sa.Column("unit", sa.String(32), nullable=False, server_default=""),
        sa.Column("at", sa.DateTime(), nullable=False),
        sa.Column("created_at", sa.DateTime(), nullable=True),
    )
    op.create_index("ix_sensor_readings_asset_id", "sensor_readings", ["asset_id"])


def downgrade() -> None:
    op.drop_index("ix_sensor_readings_asset_id", table_name="sensor_readings")
    op.drop_table("sensor_readings")
    op.drop_index("ix_maintenance_records_asset_id", table_name="maintenance_records")
    op.drop_table("maintenance_records")
    op.drop_index("ix_fault_history_asset_id", table_name="fault_history")
    op.drop_table("fault_history")