"""Smoke tests for scripts.comment_audit."""

from __future__ import annotations

from pathlib import Path

from scripts.comment_audit import REPO, audit_files, collect_symbols, iter_py_files


def test_collect_symbols_sample():
    path = REPO / "runtime" / "mission_runtime.py"
    syms = collect_symbols(path)
    names = {s.name for s in syms}
    assert "render_base_config_block" in names
    assert all(s.doc_lines <= 50 for s in syms)


def test_audit_pilot_app_services_subset():
    roots = [
        REPO / "app" / "routers" / "mission_runtimes.py",
    ]
    files = [roots[0]]
    reports = audit_files(files)
    assert reports
    for row in reports:
        assert row.path
        if row.doc_lines > 1:
            assert row.needs_shrink or row.skip_reason