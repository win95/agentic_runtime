"""Migration 0017 adds the audit columns (real alembic CLI, scratch SQLite)."""

from __future__ import annotations

import os
import pathlib
import sqlite3
import subprocess
import sys

REPO = pathlib.Path(__file__).resolve().parents[1]


def _alembic(tmp_path, *args):
    env = dict(os.environ)
    env["DATABASE_URL"] = f"sqlite:///{tmp_path}/audit-migrate.db"
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=REPO, env=env, capture_output=True, text=True, timeout=120,
    )


def _audit_columns(tmp_path) -> set[str]:
    conn = sqlite3.connect(f"{tmp_path}/audit-migrate.db")
    try:
        return {r[1] for r in conn.execute("PRAGMA table_info(audit_logs)")}
    finally:
        conn.close()


def test_upgrade_adds_and_downgrade_removes_audit_columns(tmp_path):
    up = _alembic(tmp_path, "upgrade", "0017_audit_resolved_upstream")
    assert up.returncode == 0, up.stderr
    assert {"resolved_args", "upstream_tool"} <= _audit_columns(tmp_path)
    down = _alembic(tmp_path, "downgrade", "0016_schedule_source")
    assert down.returncode == 0, down.stderr
    assert not {"resolved_args", "upstream_tool"} & _audit_columns(tmp_path)
