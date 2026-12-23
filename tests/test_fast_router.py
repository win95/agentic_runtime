"""Fast router — catalog, rules, decision parsing, pending store.

Local only (NOT pushed, per the no-test-push rule). Stubs: fake Redis,
fake model invoker (``invoke_model``), no DB (``db=None`` skips history
and version resolution). The catalog tests use the real skill files on
disk (``skills/agent-lark/SKILL.md``).
"""

import asyncio
import pathlib

import pytest
import yaml
from langchain_core.messages import AIMessage

import runtime.tools.lark_calendar_tools  # noqa: F401 — registers calendar tools
import runtime.tools.lark_sync_tools  # noqa: F401 — registers the sync tool
import runtime.tools.lark_tools  # noqa: F401 — registers the messaging tools
from runtime.harness.schema import RouterHarness
from runtime.router import initial_state
from runtime.router.catalog import build_router_catalog
from runtime.router.mission_catalog import mission_entry
from runtime.router.prompt import (
    ROUTER_SYSTEM,
    select_decision_tool_spec,
)
from runtime.skills.loader import Skill
from runtime.skills.map_plan import parse_skill_map

MISSION_YAML = pathlib.Path("seeds/missions/agent_lark_me_mission.yaml")


def _mission_dict():
    data = yaml.safe_load(MISSION_YAML.read_text(encoding="utf-8"))
    return {
        "mission_id": data["mission_id"],
        "name": data.get("name", ""),
        "version": data.get("version", 1),
        "objective": data.get("objective", ""),
        "input_schema": data.get("input_schema") or {},
        "output_schema": data.get("output_schema") or {},
        "execution": data.get("execution") or {},
        "capabilities": data.get("capabilities") or [],
        "agent_id": (data.get("execution") or {}).get("agent_id"),
    }


def _two_mission_catalog():
    """Catalog with 2 missions — disables the single-mission rule so
    the old "undetermined → clarify" path is exercised (tran
    2026-12-09, F7 mới: the single-mission rule only CONFIRMS the one
    mission already loaded upstream; with a 2nd mission present, a
    turn with no rule match must still clarify)."""
    return [
        mission_entry(_mission_dict()),
        mission_entry(
            {
                "mission_id": "system_admin",
                "name": "System Admin",
                "objective": "Administer the agentic-runtime platform.",
            }
        ),
    ]


def _router_config(**overrides):
    kwargs = {"enabled": True}
    kwargs.update(overrides)
    return RouterHarness(**kwargs)


def _state(**overrides):
    base = initial_state(
        mission_id="agent_lark_me_mission",
        mission=_mission_dict(),
        router_config=_router_config(),
        session_id="lark-abc123",
        message_text="chào bot",
        chat_id="oc_test",
    )
    base.update(overrides)
    return base


class FakeRedis:
    """Minimal in-memory Redis for the pending store + markers."""

    def __init__(self):
        self.lists: dict[str, list[str]] = {}
        self.keys: dict[str, str] = {}

    def rpush(self, key, value):
        self.lists.setdefault(key, []).append(value)
        return len(self.lists[key])

    def lrange(self, key, start, end):
        items = self.lists.get(key, [])
        return items[start:] if end == -1 else items[start : end + 1]

    def llen(self, key):
        return len(self.lists.get(key, []))

    def expire(self, key, ttl):
        return True

    def delete(self, *keys):
        removed = 0
        for key in keys:
            if key in self.lists:
                del self.lists[key]
                removed += 1
            if key in self.keys:
                del self.keys[key]
                removed += 1
        return removed

    def set(self, key, value, nx=False, ex=None):
        if nx and key in self.keys:
            return None
        self.keys[key] = value
        return True

    def exists(self, *keys):
        return sum(1 for key in keys if key in self.keys)

    def get(self, key):
        return self.keys.get(key)


# --- catalog (§4.1) ---


def test_catalog_lark_me_has_8_flows():
    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    ids = [flow["id"] for flow in catalog["flows"]]
    assert ids == [
        "task-remind",
        "task-sync",
        "alert-create",
        "task-query",
        "card",
        "calendar-query",
        "answer",
        "alert-resolve",
    ]
    assert catalog["primary_skill"] == "agent-lark"
    assert [s["name"] for s in catalog["unmapped_skills"]] == ["session-memory"]
    assert catalog["mode_map"] == {
        "remind_tasks": "task-remind",
        "sync_membership": "task-sync",
    }
    assert all(flow["executable"] for flow in catalog["flows"])


def test_catalog_duplicate_flow_id_drops_second(monkeypatch):
    frontmatter = {
        "map": {
            "start": "route",
            "nodes": [
                {
                    "id": "route",
                    "goal": "pick",
                    "tools": [],
                    "terminal": True,
                    "branches": [{"when": "always", "goto": "shared"}],
                },
                {"id": "shared", "goal": "do it", "tools": [], "terminal": True},
            ],
        }
    }
    skill_a = Skill(
        "skill-a", "A", [], "", map=parse_skill_map(frontmatter, "skill-a")
    )
    skill_b = Skill(
        "skill-b", "B", [], "", map=parse_skill_map(frontmatter, "skill-b")
    )
    monkeypatch.setattr(
        "runtime.router.catalog.select_skills", lambda *a, **k: [skill_a, skill_b]
    )
    catalog = build_router_catalog({"mission_id": "m"}, {})
    assert [flow["id"] for flow in catalog["flows"]] == ["shared"]
    assert catalog["flows"][0]["skill"] == "skill-a"


# --- rules (§4.2) + triggers (§4.3) ---


def _recording_invoker(*answers):
    """Fake fast-model call: returns ``answers`` in order, records calls."""
    calls: list = []
    queue = list(answers)

    def invoker(messages, tool_spec, timeout):
        calls.append({"messages": messages, "tool_spec": tool_spec})
        return queue.pop(0)

    return invoker, calls


def test_removed_keyword_keys_rejected_at_seed():
    """AR-19: the keyword/regex config keys fail loudly at seed time
    (strict path) instead of being silently ignored."""
    removed = {
        "rules": {"execute": [{"pattern": "task"}]},
        "greeting_patterns": [{"pattern": "^hi", "reply": "x"}],
        "greeting_fillers": ["bot"],
        "history_reference_words": ["nó"],
        "agent_when": ["ambiguous"],
    }
    for key, value in removed.items():
        with pytest.raises(ValueError, match=f"removed keys {key}"):
            RouterHarness(enabled=True, **{key: value})


def test_removed_keys_in_stored_row_are_dropped_by_lenient_read():
    """A DB row seeded before AR-19 still loads on the runtime path:
    the removed keys are dropped (forward-compat), not fatal."""
    from runtime.harness.loader import parse_mission_harness_lenient

    harness = parse_mission_harness_lenient(
        {
            "router": {
                "enabled": True,
                "agent_when": ["ambiguous"],
                "rules": {"fast_answer": [], "execute": []},
                "greeting_patterns": [],
                "history_reference_words": ["nó"],
            }
        },
        source="test",
    )
    assert harness.router.enabled is True
    assert harness.router.fallback_decision == "execute"


def test_router_config_rejects_bad_fallback_decision():
    with pytest.raises(ValueError):
        RouterHarness(enabled=True, fallback_decision="fast_answer")


# --- agent decision (§4.4) ---


def _tool_call_message(**args):
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "select_decision",
                "args": args,
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )


# --- decision parsing (§4.4) ---


def test_parse_decision_tool_spec_shape():
    spec = select_decision_tool_spec()
    assert spec["function"]["name"] == "select_decision"
    assert set(spec["function"]["parameters"]["required"]) == {
        "decision",
        "flow_id",
        "intent",
        "missing_info",
    }
    assert "reply_key" not in spec["function"]["parameters"]["properties"]
    keyed = select_decision_tool_spec(["greeting"])
    assert keyed["function"]["parameters"]["properties"]["reply_key"]["enum"] == [
        "greeting"
    ]


def test_router_system_scopes_reply_key_to_exact_fast_answer():
    """ROUTER_SYSTEM must tell the model a key answers the exact turn.

    Guards the probe-v2 finding: "set reply_key when one fits" pulled
    both models toward fast_answer so the key could be used.
    """
    assert "ONLY when the decision is fast_answer" in ROUTER_SYSTEM
    assert "bare greeting only" in ROUTER_SYSTEM


# --- prompt sizing (§4.4) ---


# --- pending store (§5.2) ---


# --- flow hint (§10.3): router_flow in the execution input ---


def _hint_map():
    from runtime.skills.map_plan import MapBranch, MapNode, SkillMap

    return SkillMap(
        skill_name="test-flow",
        start="route",
        nodes=[
            MapNode(
                id="route",
                goal="pick",
                branches=[
                    MapBranch(when="guest wants to check", goto="check"),
                    MapBranch(when="guest wants to find", goto="find"),
                ],
            ),
            MapNode(
                id="check", goal="Collect dates", tools=["t_check"], terminal=True
            ),
            MapNode(
                id="find", goal="Collect task", tools=["t_find"], terminal=True
            ),
        ],
    )


def _hint_initial(input_data):
    from langchain_core.messages import HumanMessage

    return {
        "messages": [HumanMessage(content="test")],
        "current": None,
        "visited": [],
        "declared_flow": None,
        "route_next": None,
        "steps": 0,
        "errors": [],
        "input_data": input_data,
        "session_history": {},
        "session_id": "",
        "execution_id": "",
        "history_block": "",
        "answer": "",
        "flow_messages": [],
        "flow_trace": [],
        "flow_answers": [],
        "turn_complete": False,
    }


def test_router_flow_hint_skips_route_model_call():
    from langchain_core.messages import AIMessage

    from runtime.subgraph.flow import build_flow_subgraph

    calls = []

    def route_invoker(messages, tool_spec, config):  # noqa: ARG001
        calls.append(1)
        # Post-flow route only: the hint must have handled the first.
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "select_flow",
                    "args": {"flow_id": "END"},
                    "id": "c2",
                    "type": "tool_call",
                }
            ],
        )

    def flow_executor(flow, state, messages):  # noqa: ARG001
        return messages + [AIMessage(content=f"ran {flow.id}")]

    compiled = build_flow_subgraph(
        _hint_map(),
        tools=[],
        system_prompt="base",
        flow_executor=flow_executor,
        route_invoker=route_invoker,
    )
    out = asyncio.run(compiled.ainvoke(
        _hint_initial({"message": "check", "router_flow": "check"})
    ))
    assert out.get("router_flow_used") == "check"
    assert "check" in (out.get("visited") or [])
    assert len(calls) == 1  # only the post-flow route — the hint skipped the first


def test_router_flow_hint_rejected_falls_back_to_model():
    from langchain_core.messages import AIMessage

    from runtime.subgraph.flow import build_flow_subgraph

    calls = []

    def route_invoker(messages, tool_spec, config):  # noqa: ARG001
        calls.append(1)
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "select_flow",
                    "args": {"flow_id": "END"},
                    "id": "c1",
                    "type": "tool_call",
                }
            ],
        )

    compiled = build_flow_subgraph(
        _hint_map(),
        tools=[],
        system_prompt="base",
        flow_executor=lambda flow, state, messages: messages,
        route_invoker=route_invoker,
    )
    out = asyncio.run(compiled.ainvoke(
        _hint_initial({"message": "check", "router_flow": "no-such-flow"})
    ))
    assert out.get("router_flow_used") is None
    assert out.get("visited") == []
    assert len(calls) == 1  # the model re-routed after the rejection
    assert any("Router hint 'no-such-flow' rejected" in e for e in out["errors"])


# --- 2026-11-30 fix round (tran's 12 bugs) ---
# Each test pins the fix: greeting must not swallow the question (#1),
# reprompt shares one deadline (#3), patterns live in config (#6),
# keyword matching is word-boundary (#7), trace carries session (#9),
# canned replies must not promise a disabled loop (#10), plan trace
# reports only uniquely-owned tools (#11).


def test_router_config_rejects_bad_mode_pattern():
    """#6: mode_pattern must compile and have exactly one group (seed-time)."""
    with pytest.raises(ValueError, match="mode_pattern"):
        RouterHarness(enabled=True, mode_pattern=r"mode\s*==\s*[A-Za-z]+")
    with pytest.raises(ValueError, match="mode_pattern"):
        RouterHarness(enabled=True, mode_pattern=r"(mode)\s*==\s*([A-Za-z]+)")


def test_router_config_rejects_bad_canned_replies():
    with pytest.raises(ValueError, match="canned_replies"):
        RouterHarness(enabled=True, canned_replies={"greeting": "  "})
    with pytest.raises(ValueError, match="snake_case"):
        RouterHarness(enabled=True, canned_replies={"Bad Key": "x"})


def test_lark_me_mission_pins_a_fast_router_model():
    """The mission YAML pins the router to a fast model, distinct from
    the deep agent's model (which stays on the agent version)."""
    data = yaml.safe_load(MISSION_YAML.read_text(encoding="utf-8"))
    router = data["harness"]["router"]
    assert router["model"] == "@cf/meta/llama-3.1-8b-instruct-fp8-fast"
    harness = RouterHarness(**router)
    assert harness.fallback_decision == "execute"


def test_plan_trace_shared_tools_prove_no_visit():
    """#11: a tool shared by two nodes proves no visit either way."""
    from runtime.skills.map_plan import (
        MapNode,
        SkillMap,
        compute_plan_trace,
    )

    skill_map = SkillMap(
        skill_name="shared-skill",
        start="route",
        nodes=[
            MapNode(id="task-query", goal="Query",
                    tools=["lark_list_tasklists", "lark_list_tasklist_tasks",
                           "lark_get_task"]),
            MapNode(id="task-sync", goal="Sync",
                    tools=["lark_list_tasklists", "lark_list_tasklist_tasks",
                           "lark_sync_tasklist_members"]),
        ],
    )
    trace = compute_plan_trace(
        skill_map,
        [
            "lark_list_tasklists",
            "lark_list_tasklist_tasks",
            "lark_sync_tasklist_members",
        ],
    )
    assert trace["visited"] == ["task-sync"]
    assert trace["shared_tools"] == [
        "lark_list_tasklists",
        "lark_list_tasklist_tasks",
    ]
    assert "task-query" not in trace["visited"]


def test_plan_trace_unique_tool_still_visits():
    """#11: a flow with a unique tool still counts as visited."""
    from runtime.skills.map_plan import (
        MapNode,
        SkillMap,
        compute_plan_trace,
    )

    skill_map = SkillMap(
        skill_name="shared-skill",
        start="route",
        nodes=[
            MapNode(id="task-query", goal="Query",
                    tools=["lark_list_tasklists", "lark_get_task"]),
            MapNode(id="task-sync", goal="Sync",
                    tools=["lark_list_tasklists",
                           "lark_sync_tasklist_members"]),
        ],
    )
    trace = compute_plan_trace(
        skill_map,
        ["lark_list_tasklists", "lark_get_task"],
    )
    assert trace["visited"] == ["task-query"]
    assert trace["shared_tools"] == ["lark_list_tasklists"]
