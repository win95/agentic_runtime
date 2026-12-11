"""Admin UI backend tests (kỳ 1, read-only).

Rules under test: every endpoint is GET-only; a down/missing source
(DB / Redis / log / platform API) answers HTTP 200 with ``data``
empty/null + ``unavailable`` naming the reason — never 500, never a
crash. Tests use a throwaway SQLite file DB (no Postgres on the VM)
and fakes for Redis / the platform API; no test reaches a real service.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import insert

from services.admin_ui import store
from services.admin_ui.main import create_app


@pytest.fixture(autouse=True)
def _reset_caches():
    store.reset_engine_cache()
    store.reset_redis_client()
    yield
    store.reset_engine_cache()
    store.reset_redis_client()


@pytest.fixture()
def env(monkeypatch, tmp_path):
    """Point the service at a throwaway SQLite file + unreachable Redis/API."""
    db_path = tmp_path / "admin_ui_test.db"
    monkeypatch.setenv(
        "ADMIN_UI_DATABASE_URL", f"sqlite:///{db_path}"
    )
    monkeypatch.setenv("ADMIN_UI_REDIS_URL", "redis://127.0.0.1:9/0")
    monkeypatch.setenv("ADMIN_UI_API_BASE_URL", "http://127.0.0.1:9")
    monkeypatch.setenv("ADMIN_UI_API_KEY", "test-key")
    monkeypatch.setenv("ADMIN_UI_LOG_PATH", "")
    monkeypatch.delenv("ROUTER_LLM_MODEL", raising=False)
    return {"db_path": db_path}


@pytest.fixture()
def client(env):
    return TestClient(create_app())


def _seed_db(db_path):
    """Create the admin-ui tables in a SQLite file and seed one of each row."""
    from services.admin_ui.store import METADATA

    engine = store.get_engine(f"sqlite:///{db_path}")
    METADATA.create_all(engine)
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    with engine.begin() as conn:
        conn.execute(
            insert(store.MISSIONS).values(
                id="agent_lark_me_mission",
                name="Agent Lark Me Mission",
                version=1,
                objective="Bot Lark",
                input_schema={},
                output_schema={},
                execution_config={"harness": {"flow_subgraph": {"max_steps": 12}}},
                capabilities=["lark_messaging"],
                agent_id="agent_lark_me",
                created_at=now,
                updated_at=now,
            )
        )
        conn.execute(
            insert(store.AGENTS).values(
                id="agent_lark_me",
                name="Agent Lark Me",
                provider="anthropic",
                model="claude-haiku-5-5",
                system_prompt="",
                temperature=0.2,
                allowed_tools=["lark_send_message"],
                session_history={"max_turns": 10, "max_tokens": 4096},
                created_at=now,
                updated_at=now,
            )
        )
        conn.execute(
            insert(store.AGENT_VERSIONS).values(
                id="agent_lark_me:v1",
                agent_id="agent_lark_me",
                version=1,
                prompt_text="",
                prompt_registry_version=None,
                provider="anthropic",
                model="claude-haiku-5-5",
                temperature=0.2,
                allowed_tools=["lark_send_message"],
                tool_manifest=[],
                manifest_sha256="abc",
                git_sha=None,
                session_history={"max_turns": 10, "max_tokens": 4096},
                source="seed",
                is_active=True,
                created_at=now,
            )
        )
        conn.execute(
            insert(store.MISSION_RUNTIMES).values(
                id="rt-1",
                mission_id="agent_lark_me_mission",
                session_id="lark-abc",
                generation=1,
                thread_id="lark-abc:agent_lark_me_mission",
                source="single_mission",
                status="active",
                setup_todos=["Đọc yêu cầu trong chat"],
                work_state={},
                is_active=False,
                last_tick_at=None,
                last_refresh_at=None,
                rounds_completed=0,
                deactivated_reason=None,
                created_at=now,
                updated_at=now,
            )
        )
        conn.execute(
            insert(store.MISSION_RUNTIME_TODOS).values(
                id=1,
                runtime_id="rt-1",
                content="Đọc yêu cầu trong chat",
                content_hash="aa" * 8,
                status="pending",
                priority=0,
                origin="setup",
                reason=None,
                proposed_by=None,
                chat_id=None,
                card_message_id=None,
                decision_note=None,
                created_at=now,
                updated_at=now,
            )
        )
        conn.execute(
            insert(store.MISSION_RUNTIME_TODOS).values(
                id=2,
                runtime_id="rt-1",
                content="Việc agent đề xuất ngoài setup",
                content_hash="bb" * 8,
                status="pending_approval",
                priority=1,
                origin="agent",
                reason="ngoài setup list",
                proposed_by="exec-1",
                chat_id="oc_123",
                card_message_id=None,
                decision_note=None,
                created_at=now,
                updated_at=now,
            )
        )
        conn.execute(
            insert(store.EXECUTIONS).values(
                id="exec-1",
                mission_id="agent_lark_me_mission",
                session_id="lark-abc",
                user_id=None,
                mission_version=1,
                agent_id="agent_lark_me",
                agent_version=1,
                agent_version_drift=False,
                mission_runtime_id="rt-1",
                input={"message": "hi"},
                status="SUCCEEDED",
                error=None,
                created_at=now,
                updated_at=now,
                started_at=now,
                finished_at=now,
            )
        )
        conn.execute(
            insert(store.EXECUTIONS).values(
                id="fast-msg-1",
                mission_id="agent_lark_me_mission",
                session_id="lark-abc",
                user_id=None,
                mission_version=1,
                agent_id="agent_lark_me",
                agent_version=1,
                agent_version_drift=False,
                mission_runtime_id="rt-1",
                input={"message": "hi", "mode": "fast_answer"},
                status="SUCCEEDED",
                error=None,
                created_at=now,
                updated_at=now,
                started_at=now,
                finished_at=now,
            )
        )
        conn.execute(
            insert(store.SCHEDULES).values(
                id="sched-1",
                mission_id="agent_lark_me_mission",
                cron="0 2 * * 1-5",
                input_data={"mode": "remind_tasks"},
                enabled=False,
                tenant="default",
                source="loop",
                next_run_at=None,
                last_run_at=None,
                last_error=None,
                created_at=now,
                updated_at=now,
            )
        )


class FakeRedis:
    """Minimal Redis stand-in: ping / scan_iter / get / lrange."""

    def __init__(self, strings=None, lists=None):
        self.strings = strings or {}
        self.lists = lists or {}

    def ping(self):
        return True

    def scan_iter(self, match, count=None):
        prefix = match.rstrip("*")
        keys = [
            key
            for key in list(self.strings) + list(self.lists)
            if key.startswith(prefix)
        ]
        yield from keys

    def get(self, key):
        return self.strings.get(key)

    def lrange(self, key, start, end):
        return self.lists.get(key, [])[start : end + 1]


def _fake_platform(monkeypatch, handler):
    import services.admin_ui.routes as routes

    monkeypatch.setattr(routes, "platform_get", handler)


# --- DB absent: 200 + unavailable, never a crash ----------------------------

def test_health_all_down_returns_200_degraded(client, monkeypatch):
    monkeypatch.setenv(
        "ADMIN_UI_DATABASE_URL", "sqlite:////tmp/no-such-dir-xyz/admin.db"
    )
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["data"]["service"] == "admin-ui"
    assert body["data"]["status"] == "degraded"
    assert body["data"]["checks"]["database"]["reachable"] is False
    assert body["data"]["checks"]["redis"]["reachable"] is False
    assert body["data"]["checks"]["platform_api"]["reachable"] is False
    assert body["unavailable"] is not None


def test_missions_from_yaml_when_db_down(client, monkeypatch):
    monkeypatch.setenv(
        "ADMIN_UI_DATABASE_URL", "sqlite:////tmp/no-such-dir-xyz/admin.db"
    )
    response = client.get("/api/missions")
    assert response.status_code == 200
    body = response.json()
    ids = [item["id"] for item in body["data"]]
    assert "agent_lark_me_mission" in ids
    item = next(i for i in body["data"] if i["id"] == "agent_lark_me_mission")
    assert item["origin"] == "yaml"
    assert item["harness"]["flow_subgraph"]["max_steps"] == 12
    assert "DB" in (body["unavailable"] or "")


def test_overview_db_down_counts_yaml_missions_only(client, monkeypatch):
    monkeypatch.setenv(
        "ADMIN_UI_DATABASE_URL", "sqlite:////tmp/no-such-dir-xyz/admin.db"
    )
    response = client.get("/api/overview")
    assert response.status_code == 200
    body = response.json()
    assert body["data"]["missions_loaded"] == 2  # the two seed YAMLs
    assert body["data"]["runtimes_active"] is None
    assert body["data"]["todos_pending_approval"] is None
    assert body["data"]["executions_today"] is None
    assert body["unavailable"] is not None


def test_runtimes_db_down_returns_empty_list(client, monkeypatch):
    monkeypatch.setenv(
        "ADMIN_UI_DATABASE_URL", "sqlite:////tmp/no-such-dir-xyz/admin.db"
    )
    response = client.get("/api/runtimes")
    assert response.status_code == 200
    assert response.json()["data"] == []
    assert response.json()["unavailable"] is not None


# --- DB happy path ----------------------------------------------------------

def test_missions_agents_runtimes_todos_from_db(client, env):
    _seed_db(env["db_path"])
    response = client.get("/api/missions")
    assert response.status_code == 200
    body = response.json()
    assert body["unavailable"] is None
    assert [m["id"] for m in body["data"]] == [
        "agent_lark_me_mission",
        "system_admin",
    ]
    db_mission = body["data"][0]
    assert db_mission["origin"] == "db"
    assert db_mission["harness"]["flow_subgraph"]["max_steps"] == 12

    response = client.get("/api/agents")
    body = response.json()
    assert body["unavailable"] is None
    agent = next(a for a in body["data"] if a["id"] == "agent_lark_me")
    assert agent["model"] == "claude-haiku-5-5"
    assert agent["versions"][0]["is_active"] is True

    response = client.get("/api/runtimes")
    body = response.json()
    assert body["unavailable"] is None
    assert len(body["data"]) == 1
    assert body["data"][0]["todo_counts"] == {
        "open": 1,
        "pending_approval": 1,
        "completed": 0,
        "total": 2,
    }

    response = client.get("/api/runtimes/rt-1/todos")
    body = response.json()
    assert body["unavailable"] is None
    assert len(body["data"]["todos"]) == 2
    assert body["data"]["todos"][1]["status"] == "pending_approval"


def test_runtime_todos_unknown_runtime_returns_200_unavailable(client, env):
    _seed_db(env["db_path"])
    response = client.get("/api/runtimes/nope/todos")
    assert response.status_code == 200
    assert response.json()["data"] == []
    assert "nope" in (response.json()["unavailable"] or "")


def test_overview_from_db(client, env):
    _seed_db(env["db_path"])
    response = client.get("/api/overview")
    body = response.json()
    assert response.status_code == 200
    assert body["data"]["missions_loaded"] == 1
    assert body["data"]["runtimes_active"] == 1
    assert body["data"]["todos_pending_approval"] == 1
    assert body["data"]["pending_approval_todos"] == 1
    assert body["data"]["executions_today"]["total"] == 2
    assert body["data"]["executions_today"]["fast_answers"] == 1
    assert body["data"]["executions_today_fast"] == 1
    assert body["data"]["worker_budget_decided"] is False


# --- executions: platform API first, DB fallback ----------------------------

def test_executions_via_platform_api(client, env, monkeypatch):
    _seed_db(env["db_path"])

    def handler(settings, path, params=None):
        assert path == "/executions"
        assert params == {"limit": 5}
        return 200, [{"id": "api-exec", "status": "SUCCEEDED"}], None

    _fake_platform(monkeypatch, handler)
    response = client.get("/api/executions?limit=5")
    body = response.json()
    assert response.status_code == 200
    assert body["data"]["via"] == "platform_api"
    assert body["data"]["items"][0]["id"] == "api-exec"
    assert body["unavailable"] is None


def test_executions_db_fallback_when_api_down(client, env, monkeypatch):
    _seed_db(env["db_path"])

    def handler(settings, path, params=None):
        return None, None, "không tới được API (ConnectError)"

    _fake_platform(monkeypatch, handler)
    response = client.get("/api/executions?limit=5")
    body = response.json()
    assert response.status_code == 200
    assert body["data"]["via"] == "db"
    assert {item["id"] for item in body["data"]["items"]} == {
        "exec-1",
        "fast-msg-1",
    }
    assert "platform API vắng" in (body["unavailable"] or "")


# --- limits: read fresh, never hard-coded -----------------------------------

def test_limits_read_from_yaml_env_code(client, env):
    response = client.get("/api/limits")
    body = response.json()
    assert response.status_code == 200
    rows = body["data"]
    assert rows, "limits must not be empty"
    for row in rows:
        assert row["source"], row
        assert row["change_where"], row
        assert row["effective_when"], row
    flow = next(
        r
        for r in rows
        if r["name"]
        == "agent_lark_me_mission.harness.flow_subgraph.max_steps"
    )
    assert flow["value"] == 12
    assert flow["source"] == "seeds/missions/agent_lark_me_mission.yaml"
    assert "re-seed" in flow["effective_when"]
    window = next(r for r in rows if r["name"] == "MAX_CONTEXT_TOKENS")
    assert window["value"] == 256000
    assert "restart" in window["effective_when"]
    tool_result = next(
        r
        for r in rows
        if "TOOL_RESULT_SHARE" in r["name"]
    )
    assert tool_result["value"] == 93750
    worker_rows = [r for r in rows if r["group"] == "worker_budget"]
    assert worker_rows
    assert all("CHƯA ĐƯỢC TRAN QUYẾT" in (r["note"] or "") for r in worker_rows)


# --- router: Redis fakes + log metrics --------------------------------------

def test_router_with_fake_redis_and_no_log(client, env, monkeypatch):
    fake = FakeRedis(
        strings={
            "router:mission-binding:lark-abc": json.dumps(
                {"mission_id": "agent_lark_me_mission", "source": "mode", "at": "x"}
            )
        },
        lists={
            "router:pending:agent_lark_me_mission:lark-abc": [
                json.dumps({"kind": "held", "text": "hello"})
            ]
        },
    )
    monkeypatch.setattr(store, "get_redis_client", lambda url: fake)
    response = client.get("/api/router")
    body = response.json()
    assert response.status_code == 200
    assert [r["rule"] for r in body["data"]["rules"]] == [
        "mode",
        "flush",
        "card",
        "binding",
        "single_mission",
        "clarify",
    ]
    assert body["data"]["bindings"][0]["mission_id"] == "agent_lark_me_mission"
    assert body["data"]["pending_turns"][0]["turn_count"] == 1
    assert body["data"]["metrics"] is None  # no log configured
    assert "log" in (body["unavailable"] or "")


def test_router_metrics_parsed_from_log(client, env, tmp_path, monkeypatch):
    log_path = tmp_path / "api.log"
    log_path.write_text(
        "2026-12-09 router.metrics decision=execute latency_ms=100.0 "
        "prompt_tokens_est=10 fallback=- mission_source=single_mission "
        "mission_resolved=True\n"
        "2026-12-09 router.metrics decision=fast_answer latency_ms=50.0 "
        "prompt_tokens_est=5 fallback=- mission_source=mode mission_resolved=True\n"
        "2026-12-09 router.metrics decision=execute latency_ms=900.0 "
        "prompt_tokens_est=10 fallback=timeout mission_source=binding "
        "mission_resolved=True\n"
        "2026-12-09 Config drift check (api): MCP capability maps cover every skill\n"
    )
    monkeypatch.setenv("ADMIN_UI_LOG_PATH", str(log_path))
    monkeypatch.setenv("LARK_MCP_TOOL_CAPABILITIES", "")
    monkeypatch.setenv("RAG_MCP_TOOL_CAPABILITIES", "")

    def _redis_down(url):
        raise ConnectionError("redis down")

    monkeypatch.setattr(store, "get_redis_client", _redis_down)
    response = client.get("/api/router")
    body = response.json()
    assert response.status_code == 200
    metrics = body["data"]["metrics"]
    assert metrics["total"] == 3
    assert metrics["decisions"] == {"execute": 2, "fast_answer": 1}
    assert metrics["fallback_count"] == 1
    # Same p95 formula as RouterMetrics.snapshot(): 3 samples ->
    # idx = min(2, int(0.95*3)-1) = 1 -> sorted [50, 100, 900][1].
    assert metrics["p95_latency_ms"] == 100.0
    assert body["data"]["execute_pct"] == pytest.approx(200 / 3)
    assert "KHÔNG phải số live" in body["data"]["metrics_note"]
    assert "Redis" in (body["unavailable"] or "")

    response = client.get("/api/tools")
    body = response.json()
    assert body["data"]["drift"]["log_lines"], "drift line must be found in log"
    assert body["data"]["mcp"]["lark"]["capabilities"] is None  # no .env caps here


# --- schedules / settings ---------------------------------------------------

def test_schedules_db_fallback_and_yaml_loops(client, env, monkeypatch):
    _seed_db(env["db_path"])

    def handler(settings, path, params=None):
        return None, None, "API down"

    _fake_platform(monkeypatch, handler)
    response = client.get("/api/schedules")
    body = response.json()
    assert response.status_code == 200
    assert body["data"]["via"] == "db"
    assert body["data"]["schedules"][0]["id"] == "sched-1"
    loop_ids = [loop["id"] for loop in body["data"]["loops"]]
    assert "loop_lark_me_remind_weekday" in loop_ids


def test_settings_never_shows_secret_values(client, env, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-secret")
    response = client.get("/api/settings")
    body = response.json()
    assert response.status_code == 200
    variables = {v["name"]: v for v in body["data"]["variables"]}
    assert "ANTHROPIC_API_KEY" in variables
    secret = variables["ANTHROPIC_API_KEY"]
    assert secret["is_secret"] is True
    assert secret["is_set"] is True
    assert secret["value"] is None
    assert secret["example_value"] is None
    window = variables["MAX_CONTEXT_TOKENS"]
    assert window["is_secret"] is False
    assert window["value"] == 256000


# --- no write endpoints, static mount ---------------------------------------

@pytest.mark.parametrize("method", ["post", "put", "patch", "delete"])
def test_no_write_routes_on_api(client, method):
    response = client.request(method, "/api/missions", json={})
    assert response.status_code == 405
    response = client.request(method, "/api/runtimes/rt-1/todos", json={})
    assert response.status_code == 405


def test_root_serves_frontend_static(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_root_placeholder_when_no_static(monkeypatch, tmp_path):
    monkeypatch.setenv("ADMIN_UI_REPO_ROOT", str(tmp_path))
    app = create_app()
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "chưa được build" in response.text
