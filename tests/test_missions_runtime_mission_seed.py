"""missions_runtime_mission — seed YAML and base_config prompt block."""

from __future__ import annotations

import pathlib

import yaml

from runtime.mission_runtime import (
    MISSIONS_RUNTIME_MISSION_ID,
    render_base_config_block,
)

MISSION_YAML = pathlib.Path("seeds/missions/missions_runtime_mission.yaml")


def _load_mission_dict() -> dict:
    data = yaml.safe_load(MISSION_YAML.read_text(encoding="utf-8"))
    return {
        "mission_id": data["mission_id"],
        "objective": data.get("objective", ""),
        "execution": data.get("execution") or {},
        "input_schema": data.get("input_schema") or {},
    }


def test_mission_yaml_exists_and_ids():
    assert MISSION_YAML.is_file()
    data = yaml.safe_load(MISSION_YAML.read_text(encoding="utf-8"))
    assert data["mission_id"] == MISSIONS_RUNTIME_MISSION_ID
    assert data["execution"]["agent_id"] == "agent_lark_me"
    assert "agent-lark" in data["execution"]["skills"]


def test_active_round_in_input_schema():
    data = yaml.safe_load(MISSION_YAML.read_text(encoding="utf-8"))
    mode_enum = data["input_schema"]["properties"]["mode"]["enum"]
    assert "active_round" in mode_enum
    any_of = data["input_schema"]["anyOf"]
    assert any("mode" in branch.get("required", []) for branch in any_of)


def test_setup_todos_and_base_config():
    data = yaml.safe_load(MISSION_YAML.read_text(encoding="utf-8"))
    todos = data["execution"]["setup_todos"]
    assert len(todos) >= 5
    bc = data["execution"]["base_config"]
    assert bc["app_token"] == "DCE0bCzXYapvV0sePoOjk3napKf"
    assert bc["primary_table_name"] == "Activity"


def test_render_base_config_block_only_for_missions_runtime():
    mission = _load_mission_dict()
    block = render_base_config_block(mission)
    assert "app_token" in block
    assert "Activity" in block
    assert render_base_config_block({"mission_id": "other"}) == ""
    assert render_base_config_block(None) == ""