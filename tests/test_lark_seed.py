"""Seed load for agent_lark_me + mission — YAML parses and seeds cleanly."""

import pathlib

from app.config import settings
from app.core.db import SessionLocal
from app.models import Agent, Mission
from seeds import load_missions

BASE = pathlib.Path(load_missions.__file__).resolve().parent


def test_lark_yaml_files_parse():
    agent = load_missions.load_agent_file(BASE / "agents" / "agent_lark_me.yaml")
    assert agent["id"] == "agent_lark_me"
    assert agent["allowed_tools"] == [
        "lark_create_group",
        "lark_send_message",
        "lark_send_card",
        "lark_get_group",
        "lark_upload_image",
        "lark_add_members",
        "lark_reply_message",
        "lark_get_history",
        "lark_update_group",
        "lark_list_tasklists",
        "lark_list_tasklist_tasks",
        "lark_get_task",
        "lark_calendar_freebusy",
        "lark_sync_tasklist_members",
    ]
    assert agent["model"] == settings.llm_model  # ${LLM_MODEL} default

    mission = load_missions.load_mission_file(
        BASE / "missions" / "agent_lark_me_mission.yaml"
    )
    assert mission["id"] == "agent_lark_me_mission"
    assert mission["agent_id"] == "agent_lark_me"
    assert mission["execution_config"]["sandbox"] is False
    assert mission["execution_config"]["skills"] == ["agent-lark", "session-memory"]
    assert set(mission["capabilities"]) == {
        "lark_messaging",
        "lark_tasks",
        "lark_calendar",
        "lark_sync",
    }
    tools = mission["execution_config"]["harness"]["tool_budget"]["tools"]
    assert "lark_calendar_freebusy" in tools
    assert "lark_sync_tasklist_members" in tools
    assert mission["execution_config"]["harness"]["tool_budget"]["max_calls"][
        "lark_sync_tasklist_members"
    ] == 50
    assert mission["input_schema"]["anyOf"] == [
        {"required": ["message", "chat_id"]},
        {"required": ["mode"]},
    ]


def test_lark_agent_and_mission_seed(db_session):
    failures = load_missions.main(
        agent="agent_lark_me", mission="agent_lark_me_mission"
    )
    assert failures == []
    db = SessionLocal()
    agent = db.get(Agent, "agent_lark_me")
    assert agent is not None
    mission = db.get(Mission, "agent_lark_me_mission")
    assert mission is not None
    assert mission.agent_id == "agent_lark_me"
    harness = mission.execution_config["harness"]
    assert harness["flow_subgraph"]["enabled"] is True
    assert harness["tool_budget"]["max_calls"]["lark_send_message"] == 5
    assert harness["security"]["user_runnable"] is False
