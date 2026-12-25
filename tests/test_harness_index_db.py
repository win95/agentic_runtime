"""Harness index DB mode (sqlite db_session, HARNESS_SOURCE=db)."""

from __future__ import annotations

import pytest

from runtime.harness.registry import reset_harness_cache_for_tests, user_runnable_mission_ids


@pytest.fixture(autouse=True)
def _harness_db_mode(monkeypatch):
    from infra.config import settings

    monkeypatch.setattr(settings, "harness_source", "db")
    reset_harness_cache_for_tests()
    yield
    reset_harness_cache_for_tests()


def test_db_empty_table_no_rbac_missions(db_session):
    reset_harness_cache_for_tests()
    assert user_runnable_mission_ids() == frozenset()


