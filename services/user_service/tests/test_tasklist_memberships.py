"""Tasklist membership sync endpoint (option A).

POST /admin/lark/tasklist-memberships replaces the stored member
set of one Lark tasklist (replace-set, idempotent). Service-key auth
only, like the other admin sync endpoints. Members are Lark open_ids
only — no link to a platform user is created here.
"""

from datetime import datetime, timedelta, timezone

import pytest

from services.user_service.config import settings
from services.user_service.db import SessionLocal
from services.user_service.models import TasklistMembership


@pytest.fixture()
def service_key(monkeypatch):
    monkeypatch.setattr(settings, "service_api_key", "expected-key")
    return {"X-Service-Key": "expected-key"}


def _sync(client, headers, tasklist_guid, member_open_ids):
    return client.post(
        "/admin/lark/tasklist-memberships",
        json={
            "tasklist_guid": tasklist_guid,
            "member_open_ids": member_open_ids,
        },
        headers=headers,
    )


def _rows(tasklist_guid):
    db = SessionLocal()
    try:
        return (
            db.query(TasklistMembership)
            .filter(TasklistMembership.tasklist_guid == tasklist_guid)
            .order_by(TasklistMembership.member_open_id)
            .all()
        )
    finally:
        db.close()


def test_sync_requires_service_key(client, monkeypatch):
    monkeypatch.setattr(settings, "service_api_key", "expected-key")
    missing = _sync(client, {}, "tl_1", ["ou_a"])
    assert missing.status_code == 401
    wrong = _sync(
        client, {"X-Service-Key": "wrong-key"}, "tl_1", ["ou_a"]
    )
    assert wrong.status_code == 401


def test_sync_fails_closed_when_key_not_configured(client, monkeypatch):
    monkeypatch.setattr(settings, "service_api_key", "")
    resp = _sync(client, {"X-Service-Key": "anything"}, "tl_1", ["ou_a"])
    assert resp.status_code == 401
    assert resp.json()["detail"] == "USER_SERVICE_API_KEY is not configured"


def test_first_sync_inserts_and_counts(client, service_key):
    resp = _sync(client, service_key, "tl_1", ["ou_b", "ou_a"])
    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        "tasklist_guid": "tl_1",
        "added": 2,
        "removed": 0,
        "kept": 0,
        "member_count": 2,
    }
    rows = _rows("tl_1")
    assert [r.member_open_id for r in rows] == ["ou_a", "ou_b"]
    assert all(r.last_seen_at is not None for r in rows)


def test_second_identical_sync_is_idempotent(client, service_key):
    assert _sync(client, service_key, "tl_1", ["ou_a", "ou_b"]).status_code == 200
    resp = _sync(client, service_key, "tl_1", ["ou_b", "ou_a"])
    assert resp.status_code == 200
    assert resp.json() == {
        "tasklist_guid": "tl_1",
        "added": 0,
        "removed": 0,
        "kept": 2,
        "member_count": 2,
    }
    assert len(_rows("tl_1")) == 2


def test_replace_set_adds_removes_and_keeps(client, service_key):
    assert _sync(client, service_key, "tl_1", ["ou_a", "ou_b"]).status_code == 200
    resp = _sync(client, service_key, "tl_1", ["ou_b", "ou_c"])
    assert resp.status_code == 200
    assert resp.json() == {
        "tasklist_guid": "tl_1",
        "added": 1,
        "removed": 1,
        "kept": 1,
        "member_count": 2,
    }
    assert [r.member_open_id for r in _rows("tl_1")] == ["ou_b", "ou_c"]


def test_empty_list_refused_when_members_stored(client, service_key):
    """#5 round 2: a non-empty → empty replace on one read is refused
    (409) — a successful-but-empty read cannot prove the tasklist is
    empty, so stored members are never wiped by it. Rows unchanged."""
    assert _sync(client, service_key, "tl_1", ["ou_a", "ou_b"]).status_code == 200
    resp = _sync(client, service_key, "tl_1", [])
    assert resp.status_code == 409, resp.text
    assert "empty replace" in resp.json()["detail"]
    assert [r.member_open_id for r in _rows("tl_1")] == ["ou_a", "ou_b"]


def test_empty_list_allowed_when_nothing_stored(client, service_key):
    """#5 round 2: an empty replace is allowed only when nothing is
    stored for the tasklist (a no-op)."""
    resp = _sync(client, service_key, "tl_1", [])
    assert resp.status_code == 200, resp.text
    assert resp.json() == {
        "tasklist_guid": "tl_1",
        "added": 0,
        "removed": 0,
        "kept": 0,
        "member_count": 0,
    }
    assert _rows("tl_1") == []


def test_sync_is_per_tasklist(client, service_key):
    assert _sync(client, service_key, "tl_1", ["ou_a"]).status_code == 200
    assert _sync(client, service_key, "tl_2", ["ou_b"]).status_code == 200
    resp = _sync(client, service_key, "tl_1", ["ou_c"])
    assert resp.json()["removed"] == 1
    assert resp.json()["added"] == 1
    assert [r.member_open_id for r in _rows("tl_2")] == ["ou_b"]


def test_duplicate_and_blank_member_ids_are_deduped(client, service_key):
    resp = _sync(
        client, service_key, "tl_1", ["ou_a", " ou_a ", "", "ou_b", "ou_b"]
    )
    assert resp.status_code == 200
    assert resp.json()["member_count"] == 2
    assert [r.member_open_id for r in _rows("tl_1")] == ["ou_a", "ou_b"]


def test_empty_tasklist_guid_rejected(client, service_key):
    resp = _sync(client, service_key, "   ", ["ou_a"])
    assert resp.status_code == 422


def test_kept_members_get_last_seen_at_refreshed(client, service_key):
    assert _sync(client, service_key, "tl_1", ["ou_a"]).status_code == 200
    old = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=30)
    db = SessionLocal()
    try:
        row = (
            db.query(TasklistMembership)
            .filter(TasklistMembership.tasklist_guid == "tl_1")
            .first()
        )
        row.last_seen_at = old
        db.commit()
    finally:
        db.close()
    resp = _sync(client, service_key, "tl_1", ["ou_a"])
    assert resp.status_code == 200
    assert resp.json()["kept"] == 1
    assert _rows("tl_1")[0].last_seen_at > old
