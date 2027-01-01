"""Smoke tests for scripts.comment_audit."""

from __future__ import annotations


from scripts.comment_audit import REPO, audit_files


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