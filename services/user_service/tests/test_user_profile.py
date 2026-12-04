"""Profile endpoints (Lark contact enrichment, AR-24)."""

from services.user_service.config import settings
from services.user_service.db import SessionLocal
from services.user_service.models import UserIdentity
from services.user_service.tests.conftest import make_user

KEY = {"X-Service-Key": "expected-key"}


def test_profile_update_and_read(client, monkeypatch):
    monkeypatch.setattr(settings, "service_api_key", "expected-key")
    user = make_user("lark-ou_p@lark.local")
    db = SessionLocal()
    try:
        db.add(UserIdentity(provider="lark", external_id="ou_p", user_id=user.id))
        db.add(UserIdentity(provider="lark", external_id="union:on_p", user_id=user.id))
        db.commit()
    finally:
        db.close()
    resp = client.patch(
        f"/admin/users/{user.id}/profile",
        json={"display_name": " Trần Đức ", "contact_email": "Duc@Corp.VN"},
        headers=KEY,
    )
    assert resp.status_code == 200
    assert resp.json()["display_name"] == "Trần Đức"
    assert resp.json()["contact_email"] == "duc@corp.vn"
    # Login email untouched.
    assert resp.json()["email"] == "lark-ou_p@lark.local"
    got = client.get(f"/admin/users/{user.id}/profile", headers=KEY)
    assert got.status_code == 200
    body = got.json()
    assert body["display_name"] == "Trần Đức"
    assert {i["external_id"] for i in body["identities"]} == {"ou_p", "union:on_p"}


def test_profile_endpoints_need_service_key(client, monkeypatch):
    monkeypatch.setattr(settings, "service_api_key", "expected-key")
    user = make_user("lark-ou_q@lark.local")
    assert client.get(f"/admin/users/{user.id}/profile").status_code == 401
    assert client.patch(
        f"/admin/users/{user.id}/profile", json={"display_name": "x"}
    ).status_code == 401
    assert client.get("/admin/users/nope/profile", headers=KEY).status_code == 404
