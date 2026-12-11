"""agent_manager_crm as the Lark bot (2026-12-11): seeds, queue routing,
LarkAgent registration, failure notice, mission-scoped Lark sessions and
the base_record_delete safety gate. No LLM, no MCP server, no network."""

from __future__ import annotations

import json
import pathlib

import pytest

from runtime.hooks import builtin
from runtime.hooks.events import HookContext
from seeds import load_missions

ROOT = pathlib.Path(__file__).resolve().parents[1]
SEEDS = ROOT / "seeds"
LARK_ME_MISSION = "agent_lark_me_mission"
CRM_MISSION = "agent_manager_crm_mission"
CRM_AGENT = "agent_manager_crm"


def _example_map(key: str) -> dict:
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if line.startswith(f"{key}="):
            return json.loads(line.split("=", 1)[1])
    raise AssertionError(f"{key} not in .env.example")


@pytest.fixture
def crm_mission() -> dict:
    return load_missions.load_mission_file(
        SEEDS / "missions" / f"{CRM_MISSION}.yaml"
    )


# --- seeds -------------------------------------------------------------


def test_agent_seed_loads_with_only_the_reply_tool_pinned():
    agent = load_missions.load_agent_file(SEEDS / "agents" / f"{CRM_AGENT}.yaml")
    assert agent["id"] == CRM_AGENT
    assert agent["provider"] == "anthropic"
    assert agent["model"]
    # Only lark_reply_message: enforce_layer denies every other builtin
    # Lark write (create group, send message/card, ...) for this agent.
    assert agent["allowed_tools"] == ["lark_reply_message"]
    assert "lark_reply_message" in agent["system_prompt"]


def test_mission_seed_is_a_lark_mission(crm_mission):
    assert crm_mission["id"] == CRM_MISSION
    assert crm_mission["agent_id"] == CRM_AGENT
    assert {"crm_read", "crm_write", "lark_messaging"} <= set(
        crm_mission["capabilities"]
    )
    execution = crm_mission["execution_config"]
    assert execution["skills"] == ["agent-manager-crm", "session-memory"]
    assert execution["setup_todos"]
    harness = execution["harness"]
    assert harness["router"]["enabled"] is True
    assert harness["flow_subgraph"]["enabled"] is True
    assert harness["notifications"]["lark_failure_notice"] is True
    assert harness["security"]["user_runnable"] is False
    assert harness["tool_budget"]["max_calls"]["lark_reply_message"] == 3
    assert harness["tool_budget"]["max_calls"]["base_record_delete"] == 10


def test_mission_input_accepts_lark_chat_and_api_forms(crm_mission):
    from runtime.security import validate_execution_input_data

    schema = crm_mission["input_schema"]
    for field in (
        "message", "request", "chat_id", "chat_type", "sender_id",
        "message_id", "root_id", "parent_id", "thread_id", "mode",
    ):
        assert field in schema["properties"], field
    mission = {"input_schema": schema}
    lark_input = {
        "message": "doanh số tuần này?",
        "chat_id": "oc_1",
        "chat_type": "p2p",
        "sender_id": {"open_id": "ou_1"},
        "message_id": "om_1",
    }
    assert validate_execution_input_data(mission, lark_input) == []
    assert validate_execution_input_data(mission, {"message": "hi"}) == []
    assert validate_execution_input_data(mission, {"request": "audit"}) == []
    assert validate_execution_input_data(mission, {"mode": "active_round"}) == []
    assert validate_execution_input_data(mission, {"chat_id": "oc_1"}) != []
    assert validate_execution_input_data(mission, {"mode": "remind_tasks"}) != []


def test_skill_map_routes_crm_flows_and_replies_in_lark():
    from runtime.skills import load_skills

    skill = {s.name: s for s in load_skills(only=["agent-manager-crm"], validate_tools=False)}[
        "agent-manager-crm"
    ]
    assert skill.map is not None
    assert skill.map.reply_tools == ["lark_reply_message"]
    nodes = {n.id: n for n in skill.map.nodes}
    assert set(nodes) == {"route", "crm-query", "crm-write", "answer"}
    assert "base_record_mutate" not in nodes["crm-query"].tools
    assert "base_record_delete" not in nodes["crm-query"].tools
    assert {"base_record_mutate", "base_record_delete"} <= set(nodes["crm-write"].tools)
    for node_id in ("crm-query", "crm-write", "answer"):
        assert "lark_reply_message" in nodes[node_id].tools


# --- queue routing / agent class / failure notice ----------------------


def test_crm_runs_land_on_the_lark_queue():
    from app.services.execution_service import (
        AGENT_QUEUE_MAP,
        MISSION_QUEUE_MAP,
        queue_for_mission,
    )

    assert AGENT_QUEUE_MAP[CRM_AGENT] == "lark"
    assert MISSION_QUEUE_MAP[CRM_MISSION] == "lark"
    assert queue_for_mission(CRM_MISSION, CRM_AGENT) == "lark"
    assert queue_for_mission("some_other_mission", CRM_AGENT) == "lark"
    # The existing Lark bot is unchanged.
    assert queue_for_mission(LARK_ME_MISSION, "agent_lark_me") == "lark"


def test_crm_agent_resolves_to_lark_agent():
    from runtime.agents import LarkAgent
    from runtime.agents.registry import resolve_agent

    agent = resolve_agent(CRM_AGENT, {"mission_id": CRM_MISSION})
    assert isinstance(agent, LarkAgent)
    assert agent.agent_id == CRM_AGENT
    assert isinstance(resolve_agent("agent_lark_me", {}), LarkAgent)


def test_failure_notice_covers_the_crm_mission(monkeypatch):
    from runtime.integrations import lark_client, lark_notify

    calls: list = []
    monkeypatch.setattr(
        lark_client, "reply_message", lambda **kw: calls.append(kw) or {"message_id": "om_n"}
    )
    lark_notify.notify_lark_execution_failed(
        mission_id=CRM_MISSION,
        execution_input={"chat_id": "oc_1", "message_id": "om_in"},
        status="FAILED",
        lark_failure_notice=True,
    )
    assert len(calls) == 1 and calls[0]["message_id"] == "om_in"
    # A mission outside the Lark set still sends nothing.
    lark_notify.notify_lark_execution_failed(
        mission_id="system_admin",
        execution_input={"chat_id": "oc_1", "message_id": "om_in"},
        status="FAILED",
        lark_failure_notice=True,
    )
    assert len(calls) == 1


# --- mission-scoped Lark sessions ---------------------------------------


def test_session_id_for_keeps_the_default_mission_hash():
    import hashlib

    from services.lark_frame.routing import DEFAULT_LARK_MISSION_ID, session_id_for

    legacy = "lark-" + hashlib.sha1(b"oc_dm|ou_1").hexdigest()[:16]
    assert DEFAULT_LARK_MISSION_ID == LARK_ME_MISSION
    assert session_id_for("oc_dm", "ou_1") == legacy
    assert session_id_for("oc_dm", "ou_1", None) == legacy
    assert session_id_for("oc_dm", "ou_1", LARK_ME_MISSION) == legacy


def test_session_id_for_isolates_other_missions():
    from runtime.security import is_valid_session_id
    from services.lark_frame.routing import session_id_for

    crm = session_id_for("oc_dm", "ou_1", CRM_MISSION)
    assert crm != session_id_for("oc_dm", "ou_1")
    assert crm == session_id_for("oc_dm", "ou_1", CRM_MISSION)
    assert crm != session_id_for("oc_dm", "ou_2", CRM_MISSION)
    assert crm != session_id_for("oc_other", "ou_1", CRM_MISSION)
    assert crm.startswith("lark-") and is_valid_session_id(crm)


def test_route_message_uses_the_frame_mission():
    from services.lark_frame.routing import (
        NormalizedMessage,
        RateLimiter,
        route_message,
        session_id_for,
    )

    msg = NormalizedMessage(
        message_id="om_1", root_id=None, chat_id="oc_dm", chat_type="p2p",
        sender_type="user", sender_id={"open_id": "ou_1"}, text="hi",
    )
    kwargs = {"bot_open_id": "ou_bot", "allowlist": {"ou_1"}}
    default = route_message(msg, rate_limiter=RateLimiter(), **kwargs)
    crm = route_message(msg, rate_limiter=RateLimiter(), mission_id=CRM_MISSION, **kwargs)
    assert default.session_id == session_id_for("oc_dm", "ou_1")
    assert crm.session_id == session_id_for("oc_dm", "ou_1", CRM_MISSION)
    assert crm.session_id != default.session_id


def test_frame_default_mission_has_one_source():
    from services.lark_frame import webhook
    from services.lark_frame.routing import DEFAULT_LARK_MISSION_ID

    assert webhook.MISSION_ID == DEFAULT_LARK_MISSION_ID
    assert webhook.FrameConfig.__dataclass_fields__["mission_id"].default == (
        DEFAULT_LARK_MISSION_ID
    )


def test_frame_reads_lark_mission_id_from_env(monkeypatch):
    from services.lark_frame import __main__ as frame_main

    monkeypatch.setenv("LARK_APP_ID", "cli_test")
    monkeypatch.setenv("LARK_APP_SECRET", "test-not-a-secret")
    monkeypatch.setenv("LARK_TRANSPORT", "websocket")
    monkeypatch.setenv("LARK_MISSION_ID", CRM_MISSION)
    assert frame_main.load_config().mission_id == CRM_MISSION
    monkeypatch.delenv("LARK_MISSION_ID")
    assert frame_main.load_config().mission_id == LARK_ME_MISSION


# --- base_record_delete safety gate ------------------------------------


def test_env_example_gates_delete_but_not_mutate():
    mapping = _example_map("AWING_BASE_MCP_TOOL_CAPABILITIES")
    delete = mapping["base_record_delete"]
    mutate = mapping["base_record_mutate"]
    assert delete["requires_approval"] is True
    assert delete["destructive_target_args"] == ["record_ids_json"]
    assert delete["capability"] == "crm_write" and delete["read_only"] is False
    assert mutate["requires_approval"] is False
    assert mutate["capability"] == "crm_write" and mutate["read_only"] is False
    from runtime.tools.mcp_adapter import _parse_mapping_value

    parsed = _parse_mapping_value("base_record_delete", delete)
    assert parsed is not None
    assert parsed.requires_approval is True
    assert parsed.destructive_target_args == ("record_ids_json",)


@pytest.fixture
def delete_tool(monkeypatch):
    """base_record_delete / base_record_mutate as the adapter registers them."""
    from langchain_core.tools import tool

    from runtime.tools.registry import registry

    @tool("base_record_delete")
    def _delete(table: str, record_ids_json: str, confirm: bool = False) -> str:
        """Fake delete (never called)."""
        return "{}"

    @tool("base_record_mutate")
    def _mutate(table: str, fields_json: str, record_id: str | None = None) -> str:
        """Fake mutate (never called)."""
        return "{}"

    saved = dict(registry._tools)  # noqa: SLF001 — test isolation
    registry.register(
        _delete, capability="crm_write", permission="mcp", read_only=False,
        requires_approval=True, destructive_target_args=("record_ids_json",),
        origin="mcp:awing-base",
    )
    registry.register(
        _mutate, capability="crm_write", permission="mcp", read_only=False,
        requires_approval=False, origin="mcp:awing-base",
    )
    yield
    registry._tools.clear()  # noqa: SLF001
    registry._tools.update(saved)  # noqa: SLF001


def _ctx(**kwargs) -> HookContext:
    base = {"execution_id": "exec-test", "mission_id": CRM_MISSION}
    base.update(kwargs)
    return HookContext(**base)


def test_guard_accepts_delete_of_ids_named_in_the_message(delete_tool):
    ok = _ctx(
        input={"message": "xoá record recA và recB trong bảng Leads"},
        tool_name="base_record_delete",
        tool_input={"table": "Leads", "record_ids_json": '["recA", "recB"]', "confirm": True},
    )
    assert builtin.guard_destructive_target(ok) is None


def test_guard_denies_delete_of_an_id_the_user_never_named(delete_tool):
    partial = _ctx(
        input={"message": "xoá record recA"},
        tool_name="base_record_delete",
        tool_input={"table": "Leads", "record_ids_json": '["recA", "recZ"]', "confirm": True},
    )
    decision = builtin.guard_destructive_target(partial)
    assert decision is not None and decision.action == "deny"
    unnamed = _ctx(
        input={"message": "dọn hết lead cũ đi"},
        tool_name="base_record_delete",
        tool_input={"table": "Leads", "record_ids_json": '["recA"]', "confirm": True},
    )
    decision = builtin.guard_destructive_target(unnamed)
    assert decision is not None and decision.action == "deny"
    empty = _ctx(
        input={"message": "xoá []"},
        tool_name="base_record_delete",
        tool_input={"table": "Leads", "record_ids_json": "[]", "confirm": True},
    )
    # "[]" itself appears in the message, so the plain substring rule
    # (unchanged) accepts it; the server deletes nothing for an empty list.
    assert builtin.guard_destructive_target(empty) is None


def test_request_permission_gates_delete_but_not_mutate(delete_tool, monkeypatch):
    from app.services import permission_service

    seen: list = []

    def _check(db, **kwargs):
        seen.append(kwargs)
        return "pending", _Record()

    monkeypatch.setattr(permission_service, "check_permission", _check)
    monkeypatch.setattr("app.core.db.SessionLocal", lambda: _NullSession())
    mutate = _ctx(
        input={"message": "sửa lead recA"},
        tool_name="base_record_mutate",
        tool_input={"table": "Leads", "fields_json": "{}", "record_id": "recA"},
    )
    assert builtin.request_permission(mutate) is None
    assert seen == []
    delete = _ctx(
        input={"message": "xoá record recA"},
        tool_name="base_record_delete",
        tool_input={"table": "Leads", "record_ids_json": '["recA"]', "confirm": True},
    )
    decision = builtin.request_permission(delete)
    assert decision is not None and decision.action == "deny"
    assert "perm_test" in decision.message
    assert len(seen) == 1
    assert seen[0]["target"] == '["recA"]'
    assert seen[0]["tool_name"] == "base_record_delete"


class _Record:
    id = "perm_test"


class _NullSession:
    def close(self) -> None:
        pass
