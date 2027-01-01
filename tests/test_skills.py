"""Skills tests — loader, deterministic selection, and Deep Agent wiring.

No LLM, no live services: the native deepagents skills mechanism is
exercised with a recording fake model (``bind_tools`` returns self), and
the Mission Graph runs are driven with mocked agent factories like the
other graph tests.
"""

from types import SimpleNamespace

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from pydantic import Field

import runtime.deep_agent as deep_agent_module
import seeds.load_missions as load_missions
from runtime.deep_agent import run_deep_agent
from runtime.mission_graph import run_mission
from runtime.skills import load_skills, select_skills, skill_files_for_run

BASE = load_missions.BASE

FAULT_MISSION = {
    "mission_id": "fault_analysis",
    "name": "Fault Analysis",
    "version": 1,
    "objective": "Analyze equipment faults and identify root causes.",
    "input_schema": {"type": "object", "properties": {}},
    "output_schema": {"type": "object", "properties": {}},
    "execution": {"mode": "hybrid", "agent_id": "fault_investigator"},
    "capabilities": ["fault_history", "maintenance_analysis", "knowledge_retrieval"],
    "agent_id": "fault_investigator",
}

ADMIN_MISSION = {
    "mission_id": "system_admin",
    "name": "System Admin",
    "version": 1,
    "objective": (
        "Administer the agentic-runtime platform: inspect executions, "
        "missions and agents, check the health of platform dependencies, "
        "and manage missions and executions."
    ),
    "input_schema": {"type": "object", "properties": {}},
    "output_schema": {"type": "object", "properties": {}},
    "execution": {"mode": "autonomous", "agent_id": "admin_bot"},
    "capabilities": ["system_admin"],
    "agent_id": "admin_bot",
}

NEUTRAL_MISSION = {
    "mission_id": "general",
    "name": "General",
    "version": 1,
    "objective": "Do general tasks.",
    "input_schema": {"type": "object", "properties": {}},
    "output_schema": {
        "type": "object",
        "properties": {"answer": {"type": "string"}, "evidence": {"type": "array"}},
    },
    "execution": {"mode": "autonomous", "agent_id": "general"},
    "capabilities": [],
    "agent_id": "general",
}

ALL_SKILL_NAMES = {
    "agent-lark",
    "agent-lark-worker",
    "admin-operations",
    "report-writing",
    "data-access",
    "session-memory",
}


# --- Loader ---


def test_loader_skips_invalid_skill_files(tmp_path):
    good = tmp_path / "good"
    good.mkdir()
    (good / "SKILL.md").write_text(
        "---\nname: good\ndescription: Good skill\nkeywords: good\n---\n\n# Good\n",
        encoding="utf-8",
    )
    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "SKILL.md").write_text("# No frontmatter here\n", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    assert [s.name for s in load_skills(tmp_path)] == ["good"]


def test_loader_missing_directory_loads_nothing(tmp_path):
    assert load_skills(tmp_path / "does-not-exist") == []


# --- Selection ---
def test_select_explicit_declaration_wins():
    mission = dict(FAULT_MISSION)
    mission["execution"] = {**FAULT_MISSION["execution"], "skills": ["report-writing"]}
    selected = select_skills(
        mission, {"asset_id": "O21", "start_date": "2026-10-01", "end_date": "2026-10-31"}
    )
    assert [s.name for s in selected] == ["report-writing"]


def test_select_explicit_unknown_name_skipped():
    mission = dict(FAULT_MISSION)
    mission["execution"] = {**FAULT_MISSION["execution"], "skills": ["nope", "report-writing"]}
    assert [s.name for s in select_skills(mission, {})] == ["report-writing"]


def test_select_unrelated_request_matches_nothing():
    assert select_skills(NEUTRAL_MISSION, {"request": "what is the weather today?"}) == []


# --- Wiring: run_deep_agent passes files through ---
class _RecordingAgent:
    def __init__(self):
        self.seen_inputs: list = []
        self.seen_configs: list = []

    def invoke(self, state, config=None):
        self.seen_inputs.append(state)
        self.seen_configs.append(config)
        return {"messages": [SimpleNamespace(content="ok")]}


def test_run_deep_agent_passes_skill_files():
    agent = _RecordingAgent()
    files = skill_files_for_run(load_skills())
    run_deep_agent(agent, FAULT_MISSION, {"asset_id": "O21"}, files=files)
    assert agent.seen_inputs[0]["files"] == files
    agent2 = _RecordingAgent()
    run_deep_agent(agent2, FAULT_MISSION, {"asset_id": "O21"})
    assert "files" not in agent2.seen_inputs[0]


# --- Wiring: deep_agent_node selects + hands over skills ---
def _fake_outcome():
    return {
        "summary": "Done.",
        "evidence": [
            {"source": "deep_agent", "kind": "summary", "summary": "Done.", "stub": False}
        ],
        "actions_taken": [],
        "errors": [],
    }


def test_deep_agent_node_no_skill_when_no_match(monkeypatch):
    seen: dict = {}

    def fake_build(tools, system_prompt=None, skills=None, model_config=None,
                    middleware=None, backend=None):
        seen["skills"] = skills
        return object()

    def fake_run(agent, mission_arg, input_data, callbacks=None, files=None):
        seen["files"] = files
        return _fake_outcome()

    monkeypatch.setattr(deep_agent_module, "build_deep_agent", fake_build)
    monkeypatch.setattr(deep_agent_module, "run_deep_agent", fake_run)

    final = run_mission(
        NEUTRAL_MISSION, {"request": "what is the weather today?"}, "exec-skill-none"
    )
    assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"
    assert seen["skills"] is None
    assert seen["files"] is None


# --- Native mechanism: the real deepagents SkillsMiddleware discloses ---
class _RecordingFakeModel(GenericFakeChatModel):
    seen: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.extend(messages)
        return super()._generate(messages, stop, run_manager, **kwargs)


def _message_text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    return " ".join(
        block.get("text", "") for block in content if isinstance(block, dict)
    )


