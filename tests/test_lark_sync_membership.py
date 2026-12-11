"""Membership sync (option A) — Layer-1 mode validation, seed, tool, scope guard.

The sync loop (``mode == sync_membership``) reads tasklists, then each
tasklist's tasks, and writes the member set of each tasklist to the
user service with ``lark_sync_tasklist_members``. The run sends no
message. The scope guard only lets it write membership this run
actually read — per tasklist, never members of another tasklist.

The task reads (``lark_list_tasklists`` / ``lark_list_tasklist_tasks``)
are MCP-served in P1; like test_lark_agent_remind.py this file builds
stub task tools with the contract result shape and tests only the
scope policy in ``LarkAgent.scope_tool`` plus the sync tool's HTTP
call (mocked — no live user service).
"""

import pathlib

import httpx
import pytest
import yaml
from langchain_core.tools import tool

import runtime.tools.lark_sync_tools  # noqa: F401 — registers the sync tool
import runtime.tools.lark_tools  # noqa: F401 — registers the messaging tools
from app import models
from runtime.agents.registry import resolve_agent
from runtime.security import validate_execution_input_data
from runtime.tools import lark_sync_tools
from runtime.tools.registry import registry
from seeds import load_missions

REAL_BASE = pathlib.Path(load_missions.__file__).resolve().parent
REAL_MISSION = REAL_BASE / "missions" / "agent_lark_me_mission.yaml"

# --- (a) Layer-1 validation against the real mission input_schema ---


def _real_input_schema():
    with open(REAL_MISSION, encoding="utf-8") as fh:
        return yaml.safe_load(fh)["input_schema"]


def test_sync_mode_validates_with_real_schema():
    mission = {"input_schema": _real_input_schema()}
    assert validate_execution_input_data(
        mission, {"mode": "sync_membership", "scope": "all_tasklists"}
    ) == []
    assert validate_execution_input_data(mission, {"mode": "sync_membership"}) == []


def test_unknown_mode_still_rejected_with_real_schema():
    mission = {"input_schema": _real_input_schema()}
    assert validate_execution_input_data(mission, {"mode": "other"}) != []
    assert validate_execution_input_data(mission, {"mode": "remind"}) != []


def test_remind_and_interactive_forms_unchanged_with_real_schema():
    mission = {"input_schema": _real_input_schema()}
    assert validate_execution_input_data(
        mission, {"mode": "remind_tasks"}
    ) == []
    assert validate_execution_input_data(
        mission, {"message": "hi", "chat_id": "c1"}
    ) == []
    assert validate_execution_input_data(mission, {}) != []
    assert validate_execution_input_data(mission, {"message": "hi"}) != []


# --- (b) seed materializes the sync loop into a Schedule row ---

SYNC_MISSION_TEMPLATE = """\
mission_id: {mission_id}
version: 1
name: Test Mission
objective: Test mission.
input_schema:
  type: object
  properties:
    message:
      type: string
    chat_id:
      type: string
    mode:
      type: string
      enum: [remind_tasks, sync_membership]
    scope:
      type: string
  anyOf:
    - required: [message, chat_id]
    - required: [mode]
output_schema:
  type: object
  properties:
    answer:
      type: string
execution:
  mode: autonomous
  agent_id: test_agent
capabilities: [test_cap]
harness:
  loops:
    - id: loop_test_sync
      cron: "5 2 * * 1-5"
      input:
        mode: sync_membership
        scope: all_tasklists
      enabled: false
      description: "Sync membership"
"""


def _write(base: pathlib.Path, group: str, name: str, content: str) -> None:
    directory = base / group
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(content, encoding="utf-8")


@pytest.fixture
def tmp_base(tmp_path, monkeypatch):
    monkeypatch.setattr(load_missions, "BASE", tmp_path)
    return tmp_path


def test_seed_materializes_sync_loop_schedule(db_session, tmp_base):
    mission = SYNC_MISSION_TEMPLATE.format(mission_id="test_mission")
    _write(tmp_base, "missions", "test_mission.yaml", mission)

    failures = load_missions.main()

    assert failures == []
    row = db_session.get(models.Schedule, "loop_test_sync")
    assert row is not None
    assert row.mission_id == "test_mission"
    assert row.cron == "5 2 * * 1-5"
    assert row.input_data == {"mode": "sync_membership", "scope": "all_tasklists"}
    assert row.enabled is False
    assert row.tenant == "default"
    assert row.source == "loop"
    assert row.next_run_at is not None
    assert row.next_run_at.hour == 2 and row.next_run_at.minute == 5


def test_seed_rejects_unknown_mode_loop_input(db_session, tmp_base):
    bad = SYNC_MISSION_TEMPLATE.format(mission_id="test_mission").replace(
        "mode: sync_membership", "mode: bogus_mode"
    )
    _write(tmp_base, "missions", "test_mission.yaml", bad)

    failures = load_missions.main()

    assert len(failures) == 1
    assert "loop_test_sync" in failures[0][0]
    assert db_session.get(models.Schedule, "loop_test_sync") is None
    # The mission itself still seeded — only its loop failed.
    assert db_session.get(models.Mission, "test_mission") is not None


# --- (c) the sync tool calls the user-service endpoint ---


class _FakeResp:
    def __init__(self, status_code, payload=None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return dict(self._payload)


@pytest.fixture
def sync_env(monkeypatch):
    monkeypatch.setenv("USER_SERVICE_URL", "http://user-service:8001")
    monkeypatch.setenv("USER_SERVICE_API_KEY", "test-service-key")


def test_tool_posts_to_endpoint(monkeypatch, sync_env):
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append({"url": url, "json": json, "headers": headers})
        return _FakeResp(
            200,
            {
                "tasklist_guid": "tl_1",
                "added": 2,
                "removed": 0,
                "kept": 0,
                "member_count": 2,
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    out = lark_sync_tools.run_lark_sync_tasklist_members(
        tasklist_guid="tl_1", member_open_ids=["ou_b", "ou_a", "ou_a", " "]
    )
    assert "error" not in out
    assert out["added"] == 2 and out["member_count"] == 2
    assert out["tool"] == "lark_sync_tasklist_members"
    assert len(calls) == 1
    assert calls[0]["url"] == (
        "http://user-service:8001/admin/lark/tasklist-memberships"
    )
    # Deduped + blanks dropped before the call; the key goes in the
    # header, never in the payload or the result.
    assert calls[0]["json"] == {
        "tasklist_guid": "tl_1",
        "member_open_ids": ["ou_b", "ou_a"],
    }
    assert calls[0]["headers"] == {"X-Service-Key": "test-service-key"}
    assert "test-service-key" not in str(out)


def test_tool_fails_closed_without_service_key(monkeypatch, sync_env):
    monkeypatch.delenv("USER_SERVICE_API_KEY")
    called = []

    def fake_post(*args, **kwargs):
        called.append(True)
        return _FakeResp(200, {})

    monkeypatch.setattr(httpx, "post", fake_post)
    out = lark_sync_tools.run_lark_sync_tasklist_members(
        tasklist_guid="tl_1", member_open_ids=["ou_a"]
    )
    assert "error" in out
    assert "USER_SERVICE_API_KEY" in out["error"]
    assert called == []


def test_tool_reports_unreachable_service(monkeypatch, sync_env):
    def fake_post(*args, **kwargs):
        raise httpx.RequestError(
            "boom", request=httpx.Request("POST", "http://user-service:8001/x")
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    out = lark_sync_tools.run_lark_sync_tasklist_members(
        tasklist_guid="tl_1", member_open_ids=["ou_a"]
    )
    assert "error" in out
    assert "unreachable" in out["error"]


def test_tool_reports_service_error_status(monkeypatch, sync_env):
    def fake_post(*args, **kwargs):
        return _FakeResp(401, {"detail": "Invalid or missing service key"})

    monkeypatch.setattr(httpx, "post", fake_post)
    out = lark_sync_tools.run_lark_sync_tasklist_members(
        tasklist_guid="tl_1", member_open_ids=["ou_a"]
    )
    assert "error" in out
    assert "401" in out["error"]
    assert "Invalid or missing service key" in out["error"]


def test_tool_is_registered_as_write_under_lark_sync():
    entry = registry.get("lark_sync_tasklist_members")
    assert entry is not None
    assert entry.capability == "lark_sync"
    assert entry.read_only is False
    # No destructive_target_args: the guid comes from a tool result,
    # never from the input — declaring it would make the guard hook
    # deny every sync call.
    assert entry.destructive_target_args == ()


# --- (d) scope guard: sync only what this run read, per tasklist ---

TASK_RESULTS = {
    "lark_list_tasklists": {
        "tasklists": [
            {"guid": "tl_1", "name": "Team"},
            {"guid": "tl_2", "name": "Other"},
        ]
    },
    "lark_list_tasklist_tasks": {"tasks": []},
}


@tool
def lark_list_tasklists() -> dict:
    """Stub: list the tasklists the app can read."""
    return dict(TASK_RESULTS["lark_list_tasklists"])


@tool
def lark_list_tasklist_tasks(tasklist_guid: str = "") -> dict:
    """Stub: list tasks in one tasklist."""
    return dict(TASK_RESULTS["lark_list_tasklist_tasks"])


_STUB_TASK_TOOLS = {
    "lark_list_tasklists": lark_list_tasklists,
    "lark_list_tasklist_tasks": lark_list_tasklist_tasks,
}

SYNC_INPUT = {"mode": "sync_membership", "scope": "all_tasklists"}

TL1_TASKS = {
    "tasks": [
        {
            "guid": "t_1",
            "summary": "Fix the leak",
            "status": "todo",
            "members": [{"id": "ou_anna", "type": "user"}],
            "url": "https://example.invalid/task/t_1",
        },
        {
            "guid": "t_2",
            "summary": "Order parts",
            "status": "todo",
            "members": ["ou_bo"],
            "url": "https://example.invalid/task/t_2",
        },
        {
            "guid": "t_3",
            "summary": "Already done",
            "status": "done",
            "completed_at": "2026-11-26",
            "members": [{"id": "ou_done", "type": "user"}],
            "url": "https://example.invalid/task/t_3",
        },
    ]
}

TL2_TASKS = {
    "tasks": [
        {
            "guid": "t_9",
            "summary": "Other work",
            "status": "todo",
            "members": [{"id": "ou_other", "type": "user"}],
            "url": "https://example.invalid/task/t_9",
        }
    ]
}


@pytest.fixture
def sync_http(monkeypatch):
    monkeypatch.setenv("USER_SERVICE_URL", "http://user-service:8001")
    monkeypatch.setenv("USER_SERVICE_API_KEY", "test-service-key")
    calls = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append(json)
        return _FakeResp(
            200,
            {
                "tasklist_guid": json["tasklist_guid"],
                "added": len(json["member_open_ids"]),
                "removed": 0,
                "kept": 0,
                "member_count": len(json["member_open_ids"]),
            },
        )

    monkeypatch.setattr(httpx, "post", fake_post)
    return calls


def _agent_for(input_data):
    obj = resolve_agent("agent_lark_me", {})
    obj.execution_input = dict(input_data)
    return obj


def _scoped(agent, name):
    if name in _STUB_TASK_TOOLS:
        return agent.scope_tool(_STUB_TASK_TOOLS[name], "lark-abc")
    entry = registry.get(name)
    assert entry is not None, name
    return agent.scope_tool(entry.tool, "lark-abc", "agent_lark_me_mission")


def _read_tasks(agent, tasklist_guid, tasks):
    _scoped(agent, "lark_list_tasklists").invoke({})
    TASK_RESULTS["lark_list_tasklist_tasks"] = dict(tasks)
    return _scoped(agent, "lark_list_tasklist_tasks").invoke(
        {"tasklist_guid": tasklist_guid}
    )


def _sync(agent, tasklist_guid, member_open_ids):
    return _scoped(agent, "lark_sync_tasklist_members").invoke(
        {"tasklist_guid": tasklist_guid, "member_open_ids": member_open_ids}
    )


def test_sync_refused_before_any_task_read(sync_http):
    agent = _agent_for(SYNC_INPUT)
    assert "error" in _sync(agent, "tl_1", ["ou_anna"])
    assert sync_http == []


def test_sync_allowed_for_members_read_in_this_run(sync_http):
    agent = _agent_for(SYNC_INPUT)
    _read_tasks(agent, "tl_1", TL1_TASKS)
    out = _sync(agent, "tl_1", ["ou_anna", "ou_bo"])
    assert "error" not in out
    assert out["member_count"] == 2
    assert sync_http == [
        {"tasklist_guid": "tl_1", "member_open_ids": ["ou_anna", "ou_bo"]}
    ]


def test_done_task_member_counts_for_sync(sync_http):
    # Membership is who is in the tasklist, not who has a todo —
    # unlike the remind harvest, done-task members are admitted.
    agent = _agent_for(SYNC_INPUT)
    _read_tasks(agent, "tl_1", TL1_TASKS)
    out = _sync(agent, "tl_1", ["ou_done"])
    assert "error" not in out
    assert out["member_count"] == 1


def test_member_of_another_tasklist_refused(sync_http):
    agent = _agent_for(SYNC_INPUT)
    _read_tasks(agent, "tl_1", TL1_TASKS)
    assert "error" in _sync(agent, "tl_1", ["ou_other"])
    assert sync_http == []


def test_invented_member_refused(sync_http):
    agent = _agent_for(SYNC_INPUT)
    _read_tasks(agent, "tl_1", TL1_TASKS)
    assert "error" in _sync(agent, "tl_1", ["ou_stranger"])
    assert sync_http == []


def test_sync_refused_when_tasklist_tasks_never_read(sync_http):
    agent = _agent_for(SYNC_INPUT)
    _scoped(agent, "lark_list_tasklists").invoke({})
    # Even an empty list is refused: the run never read tl_2's tasks,
    # so it may not wipe tl_2's membership blind.
    assert "error" in _sync(agent, "tl_2", [])
    assert sync_http == []


def test_empty_member_list_allowed_after_tasks_read(sync_http):
    agent = _agent_for(SYNC_INPUT)
    _read_tasks(agent, "tl_1", {"tasks": []})
    out = _sync(agent, "tl_1", [])
    assert "error" not in out
    assert out["member_count"] == 0


def test_sync_refused_in_remind_mode(sync_http):
    agent = _agent_for({"mode": "remind_tasks", "recipients": "task_assignees"})
    _read_tasks(agent, "tl_1", TL1_TASKS)
    assert "error" in _sync(agent, "tl_1", ["ou_anna"])
    assert sync_http == []


def test_sync_refused_in_interactive_mode(sync_http):
    agent = _agent_for({"message": "hi", "chat_id": "oc_1"})
    _read_tasks(agent, "tl_1", TL1_TASKS)
    assert "error" in _sync(agent, "tl_1", ["ou_anna"])
    assert sync_http == []


# --- 2026-11-30 fix round: sync must not wipe members on an
# incomplete read (#4 pagination, #5 transient empty read) ---

PAGE1_TRUNCATED = {
    "tasks": [
        {
            "guid": "t_1",
            "summary": "Fix the leak",
            "status": "todo",
            "members": [{"id": "ou_anna", "type": "user"}],
            "url": "https://example.invalid/task/t_1",
        }
    ],
    "truncated": True,
}

PAGE2_CLEAN = {
    "tasks": [
        {
            "guid": "t_2",
            "summary": "Order parts",
            "status": "todo",
            "members": ["ou_bo"],
            "url": "https://example.invalid/task/t_2",
        }
    ],
    "truncated": False,
}


def test_sync_refused_when_tasks_truncated(sync_http):
    """#4: page 1 says more pages remain — the replace would delete
    members on later pages, so the sync is refused."""
    agent = _agent_for(SYNC_INPUT)
    _read_tasks(agent, "tl_1", PAGE1_TRUNCATED)
    assert "error" in _sync(agent, "tl_1", ["ou_anna"])
    assert sync_http == []


def test_sync_refused_when_later_page_errors(sync_http):
    """#5: a clean first page then an error — a transient empty read
    must not wipe the tasklist's members."""
    agent = _agent_for(SYNC_INPUT)
    _read_tasks(agent, "tl_1", TL1_TASKS)
    _read_tasks(agent, "tl_1", {"error": "boom"})
    assert "error" in _sync(agent, "tl_1", ["ou_anna", "ou_bo"])
    assert sync_http == []


def test_sync_allowed_after_truncated_then_clean_page(sync_http):
    """#4: page 1 truncated + page 2 clean = a complete read."""
    agent = _agent_for(SYNC_INPUT)
    _read_tasks(agent, "tl_1", PAGE1_TRUNCATED)
    _read_tasks(agent, "tl_1", PAGE2_CLEAN)
    out = _sync(agent, "tl_1", ["ou_anna", "ou_bo"])
    assert "error" not in out
    assert out["member_count"] == 2
    assert sync_http == [
        {"tasklist_guid": "tl_1", "member_open_ids": ["ou_anna", "ou_bo"]}
    ]


def test_sync_refused_when_only_error_read(sync_http):
    """#5: the only read errored — nothing was harvested, no replace."""
    agent = _agent_for(SYNC_INPUT)
    _read_tasks(agent, "tl_1", {"error": "boom"})
    assert "error" in _sync(agent, "tl_1", [])
    assert sync_http == []


def test_sync_refused_when_task_read_returns_plain_list(sync_http):
    """#4 round 2: a bare list result carries no pagination signal
    (no has_more / page_token / truncated), and the real MCP path
    always returns a dict — so a list can never prove a complete
    read and the sync is refused, even though its members were
    harvested."""
    agent = _agent_for(SYNC_INPUT)
    _scoped(agent, "lark_list_tasklists").invoke({})
    agent._harvest_sync_members("tl_1", [TL1_TASKS["tasks"][0]])
    assert "error" in _sync(agent, "tl_1", ["ou_anna"])
    assert sync_http == []
