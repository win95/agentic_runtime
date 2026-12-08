"""One-command PLATFORM seed: missions + agents + schedules + Postgres
demo rows (faults / maintenance / sensor readings / tools / policies /
historical executions).

Usage:
    python -m seeds.seed_demo_data [--dry-run]
    make seed
    # or via compose (seed service, profile `setup`):
    docker compose --profile setup run --rm seed

This seeds the PLATFORM database only. It deliberately does NOT touch
Qdrant or Neo4j/ontology: since PR #21 the RAG stores live behind the
rag service (migration 0018_drop_rag_tables dropped the
documents/ingest/ontology tables from the platform DB, and the
Qdrant/ontology client code moved under services/rag_mcp_server/).
Demo RAG data is seeded separately by `seeds.seed_rag_demo` (compose
profile `seed-rag`), which talks to the rag service over HTTP — see
services/rag_mcp_server/README.md.

Postgres + missions are required and fail the command on error.
Everything is idempotent, so re-running the seed changes nothing.

--dry-run validates the platform seed rows' own invariants and prints
the counts without touching any store. It does NOT call
seeds.demo_data.validate(): that helper imports
runtime.retrieval_linking, which moved into the rag service with
PR #21, so it cannot run from the platform tree anymore. The
document/relation invariants now live in seeds.seed_rag_demo's
--dry-run instead.
"""

from __future__ import annotations

import argparse
import logging
import sys

from app.core.db import SessionLocal, init_db

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def _validate_platform_rows() -> dict:
    """Validate the platform seed rows (no store touched, no RAG import).

    Same invariants seeds.demo_data.validate() used to enforce for the
    platform half: unique ids, per-asset row counts, October 2026
    dates, known severities.
    """
    from seeds.demo_data import FAULTS, MAINTENANCE, SENSOR_READINGS

    expected_per_asset = {
        "O21": (8, 6, 62),
        "O22": (2, 1, 6),
        "O23": (0, 0, 4),
        "O24": (0, 2, 4),
    }
    for name, rows in (
        ("faults", FAULTS),
        ("maintenance", MAINTENANCE),
        ("sensor_readings", SENSOR_READINGS),
    ):
        ids = [row["id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError(f"duplicate ids in {name}")
    for asset, (faults, maintenance, sensors) in expected_per_asset.items():
        if sum(1 for r in FAULTS if r["asset_id"] == asset) != faults:
            raise ValueError(f"asset {asset} fault count changed")
        if sum(1 for r in MAINTENANCE if r["asset_id"] == asset) != maintenance:
            raise ValueError(f"asset {asset} maintenance count changed")
        if sum(1 for r in SENSOR_READINGS if r["asset_id"] == asset) != sensors:
            raise ValueError(f"asset {asset} sensor count changed")
    for row in FAULTS + MAINTENANCE:
        if row["asset_id"] not in expected_per_asset:
            raise ValueError(f"wrong asset in {row['id']}")
    for row in FAULTS:
        if not (row["occurred_at"].month == 10 and row["occurred_at"].year == 2026):
            raise ValueError(f"fault {row['id']} outside October 2026")
        if row["resolved_at"] is not None and row["resolved_at"] < row["occurred_at"]:
            raise ValueError(f"fault {row['id']} resolves before it occurs")
        if row["severity"] not in ("low", "medium", "high"):
            raise ValueError(
                f"fault {row['id']} has unknown severity {row['severity']!r}"
            )
    for row in MAINTENANCE:
        if not (row["date"].month == 10 and row["date"].year == 2026):
            raise ValueError(f"maintenance {row['id']} outside October 2026")
    for row in SENSOR_READINGS:
        if row["asset_id"] not in expected_per_asset:
            raise ValueError(f"wrong asset in {row['id']}")
        if row["metric"] not in ("motor_temperature_c", "vibration_mm_s"):
            raise ValueError(f"unknown sensor metric in {row['id']}")
        if not (row["at"].month == 10 and row["at"].year == 2026):
            raise ValueError(f"sensor reading {row['id']} outside October 2026")
    for spike_id, value in (
        ("sr-o21-temp-07", 92.0),
        ("sr-o21-vib-19", 6.8),
        ("sr-o22-temp-11", 88.5),
    ):
        by_id = {r["id"]: r for r in SENSOR_READINGS}
        if by_id[spike_id]["value"] != value:
            raise ValueError(f"sensor spike {spike_id} changed")
    return {
        "faults": len(FAULTS),
        "maintenance": len(MAINTENANCE),
        "sensor_readings": len(SENSOR_READINGS),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Seed platform demo data (missions + Postgres rows, Oct 2026)."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="validate the platform seed rows and print counts without touching any store",
    )
    args = parser.parse_args(argv)

    counts = _validate_platform_rows()
    if args.dry_run:
        print(
            f"Dry run OK: {counts['faults']} faults + "
            f"{counts['maintenance']} maintenance rows + "
            f"{counts['sensor_readings']} sensor readings for assets "
            "O21/O22/O23/O24 (October 2026). No store was touched. "
            "(RAG demo data is NOT validated here — run "
            "`python -m seeds.seed_rag_demo --dry-run` for that.)"
        )
        return 0

    init_db()

    from seeds.demo_data import (
        seed_executions_demo,
        seed_policies_demo,
        seed_postgres_demo,
        seed_tools_demo,
    )
    from seeds.load_missions import main as seed_missions

    seed_missions()
    print("Missions/agents/schedules: seeded (fault_analysis, system_admin)")

    db = SessionLocal()
    try:
        counts = seed_postgres_demo(db)
        tools = seed_tools_demo(db)
        policies = seed_policies_demo(db)
        executions = seed_executions_demo(db)
    finally:
        db.close()
    print(
        f"PostgreSQL: seeded {counts['faults']} fault rows + "
        f"{counts['maintenance']} maintenance rows + "
        f"{counts['sensor_readings']} sensor readings for assets "
        f"O21/O22/O23/O24; {tools['tools']} tool rows + "
        f"{policies['policies']} policy row + "
        f"{executions['executions']} historical executions"
    )

    print("Platform seed complete. (RAG demo data: run `seed-rag` next.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
