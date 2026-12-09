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
from runtime.router import RouterDeps, build_router_graph, initial_state
from runtime.router.catalog import build_router_catalog
from runtime.router.mission_catalog import mission_entry
from runtime.router.model import router_model_name, router_trace_config
from runtime.router.pending import (
    append_turn,
    clear_turns,
    has_exec_marker,
    read_turns,
    set_exec_marker,
    turn_record,
)
from runtime.router.prompt import (
    ROUTER_SYSTEM,
    build_router_instruction,
    parse_router_decision,
    select_decision_tool_spec,
)
from runtime.router.understand import understand_node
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


def test_catalog_allowed_tools_filter_drops_flow(lark_mcp_read_tools):
    catalog = build_router_catalog(
        _mission_dict(),
        {"message": "x", "chat_id": "c"},
        allowed_tools=["lark_list_tasklists", "lark_reply_message"],
    )
    ids = [flow["id"] for flow in catalog["flows"]]
    # task-query keeps only its allowed tools in the filter sense: a flow
    # is dropped when ANY of its tools is outside allowed_tools.
    assert "task-query" not in ids
    assert "answer" in ids  # only lark_reply_message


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


def test_bare_greeting_answered_by_rules_without_model_call():
    """E1/C1 (tran 2026-12-08, overrides AR-19 for bare greetings
    only): a message that is nothing but a greeting is answered from
    the canned `greeting` reply with no model call and no execution."""
    invoker, calls = _recording_invoker()
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(_state(message_text="chào bot"), deps)
    assert out["decision"] == "fast_answer"
    assert out["reply"] == RouterHarness().canned_replies["greeting"]
    assert out["agent_used"] is False
    assert calls == []


@pytest.mark.parametrize(
    "text",
    [
        "chào",
        "Chào!",
        "xin chào",
        "chào bạn",
        "hi",
        "HI",
        "hello",
        "hey",
        "good morning",
        "chào buổi sáng",
        "hello bot",
    ],
)
def test_bare_greeting_variants_need_no_model_call(text):
    """Whole-message match only, diacritics/case/punctuation-insensitive."""
    invoker, calls = _recording_invoker()
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(_state(message_text=text), deps)
    assert out["decision"] == "fast_answer", text
    assert out["reply"] == RouterHarness().canned_replies["greeting"], text
    assert out["agent_used"] is False, text
    assert calls == [], text


def test_greeting_plus_real_question_still_calls_model():
    """A greeting plus a real question is NOT a bare greeting: tran's
    example ('chào bạn, task nào quá hạn?') must reach the model."""
    invoker, calls = _recording_invoker(
        _tool_call_message(
            decision="execute", flow_id="task-query", skill="agent-lark",
            intent="overdue tasks", missing_info=[], reply="",
        )
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(
        _state(message_text="chào bạn, task nào quá hạn?"), deps
    )
    assert out["decision"] == "execute"
    assert out["agent_used"] is True
    assert len(calls) == 1


def test_capabilities_reply_expands_skill_list():
    """The canned capability reply expands {skill_list} from the catalog."""
    invoker, _ = _recording_invoker(
        _tool_call_message(
            decision="fast_answer", flow_id=None, skill=None, intent="help",
            missing_info=[], reply="model draft", reply_key="capabilities",
        )
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(_state(message_text="bạn làm được gì?"), deps)
    assert out["decision"] == "fast_answer"
    assert "{skill_list}" not in out["reply"]
    assert "- agent-lark:" in out["reply"]
    assert out["reply"] != "model draft"  # canned text wins over a draft


def test_fast_answer_without_reply_key_keeps_model_draft():
    invoker, _ = _recording_invoker(
        _tool_call_message(
            decision="fast_answer", flow_id=None, skill=None, intent="q&a",
            missing_info=[], reply="Hôm nay là thứ Hai.",
        )
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(_state(message_text="hôm nay thứ mấy"), deps)
    assert out["decision"] == "fast_answer"
    assert out["reply"] == "Hôm nay là thứ Hai."


def test_no_keyword_shortcut_every_turn_calls_model():
    """AR-19: text that the old execute regex matched ("xem task")
    is classified by the model too — no rule decides on the words.
    The one exception is a bare greeting (E1/C1), which is answered
    by the rules layer and is therefore not in this list."""
    for text in ("xem task của tôi", "help", "nó ở đâu rồi"):
        invoker, calls = _recording_invoker(
            _tool_call_message(
                decision="execute", flow_id=None, skill=None, intent="x",
                missing_info=[], reply="",
            )
        )
        deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
        out = understand_node(_state(message_text=text), deps)
        assert len(calls) == 1, text
        assert out["agent_used"] is True, text
        assert out["decision"] == "execute", text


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


def test_rules_mode_maps_to_flow():
    """Structural rule: a scheduled mode maps to its flow, no model call."""
    invoker, calls = _recording_invoker()
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(_state(message_text="x", mode="remind_tasks"), deps)
    assert out["decision"] == "execute"
    assert out["flow_id"] == "task-remind"
    assert calls == []


def test_rules_pending_cap_forces_execute():
    pending = [
        turn_record(
            kind="held",
            text="t",
            message_id=None,
            chat_id="oc_test",
            flow_id=None,
            skill=None,
            at="2026-11-29T00:00:00+00:00",
        )
        for _ in range(5)
    ]
    redis = FakeRedis()
    for turn in pending:
        append_turn("agent_lark_me_mission", "lark-abc123", turn, client=redis)
    invoker, calls = _recording_invoker()
    deps = RouterDeps(db=None, redis_client=redis, invoke_model=invoker)
    out = understand_node(_state(message_text="thêm nữa"), deps)
    assert out["decision"] == "execute"
    assert calls == []  # structural rule, no model call


def test_model_failure_applies_fallback_decision():
    """D1 (mission_runtime phase 1, 2026-12-08) — two-tier fail-open.

    Mission NOT determined (no mode/binding) + model failure →
    ``clarify`` (tier (a)), never execute. A configured
    ``fallback_decision="hold"`` still holds (F1 hold variant).

    2026-12-09 (F7 mới, single-mission rule): the state carries a
    2-mission catalog, so the single-mission rule does not fire and
    the mission stays undetermined — this test keeps checking the
    D1(a) tier, which now only applies with >1 mission.
    """

    def boom(messages, tool_spec, timeout):
        raise RuntimeError("429 quota")

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=boom)
    out = understand_node(
        _state(
            message_text="xem task của tôi",
            mission_catalog=_two_mission_catalog(),
        ),
        deps,
    )
    assert out["decision"] == "clarify"
    assert out["flow_id"] is None
    assert out["fallback"] == "mission_undetermined"
    assert any("429 quota" in e for e in out["errors"])

    config = _router_config(fallback_decision="hold")
    out = understand_node(
        _state(
            message_text="xem task của tôi",
            router_config=config,
            mission_catalog=_two_mission_catalog(),
        ),
        deps,
    )
    assert out["decision"] == "hold"


def test_router_config_rejects_bad_fallback_decision():
    with pytest.raises(ValueError):
        RouterHarness(enabled=True, fallback_decision="fast_answer")


def test_history_always_passed_to_model(monkeypatch):
    """AR-19: whether the turn refers to history is the model's call —
    the history block goes in for any wording, not only keyword hits."""
    from runtime.router import understand as understand_mod

    monkeypatch.setattr(
        understand_mod,
        "_load_history",
        lambda deps, state: ({"turns": []}, "user: xem task tuần này"),
    )
    for text in ("cái đó thì sao", "lịch ngày mai"):
        invoker, calls = _recording_invoker(
            _tool_call_message(
                decision="execute", flow_id=None, skill=None, intent="x",
                missing_info=[], reply="",
            )
        )
        deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
        understand_node(_state(message_text=text), deps)
        prompt = calls[0]["messages"][1].content
        assert "xem task tuần này" in prompt, text


def test_long_message_gets_fixed_clarification():
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    out = understand_node(_state(message_text="x" * 501), deps)
    assert out["decision"] == "fast_answer"
    assert "500 ký tự" in (out["reply"] or "")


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


def test_agent_tool_call_decision():
    def invoker(messages, tool_spec, timeout):
        assert tool_spec["function"]["name"] == "select_decision"
        return _tool_call_message(
            decision="execute",
            flow_id="task-query",
            skill="agent-lark",
            intent="list tasks",
            missing_info=[],
            reply="",
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(_state(message_text="xem task của tôi"), deps)
    assert out["decision"] == "execute"
    assert out["flow_id"] == "task-query"
    assert out["skill_name"] == "agent-lark"
    assert out["agent_used"] is True


def test_agent_invalid_flow_reprompts_then_fails_open():
    """D1(a) (mission_runtime phase 1): an unusable decision with the
    mission undetermined fails open to clarify, not execute.

    2026-12-09 (F7 mới, single-mission rule): the state carries a
    2-mission catalog, so the single-mission rule does not fire and
    the mission stays undetermined — the reprompt-then-fail-open
    behaviour is still checked on the D1(a) tier, which now only
    applies with >1 mission."""
    calls = {"n": 0}

    def invoker(messages, tool_spec, timeout):
        calls["n"] += 1
        return _tool_call_message(
            decision="execute",
            flow_id="no-such-flow",
            skill=None,
            intent="x",
            missing_info=[],
            reply="",
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(
        _state(
            message_text="xem task của tôi",
            mission_catalog=_two_mission_catalog(),
        ),
        deps,
    )
    assert out["decision"] == "clarify"
    assert out["flow_id"] is None
    assert out["fallback"] == "mission_undetermined"
    assert calls["n"] == 2  # initial + 1 reprompt


def test_agent_clarify_routes_to_fast_answer():
    def invoker(messages, tool_spec, timeout):
        return _tool_call_message(
            decision="clarify",
            flow_id=None,
            skill=None,
            intent="needs a time",
            missing_info=["when"],
            reply="Bạn muốn nhắc vào lúc mấy giờ?",
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    graph = build_router_graph(deps)
    final = asyncio.run(
        graph.ainvoke(
            _state(message_text="nhắc tôi", router_config=_router_config())
        )
    )
    assert final["decision"] == "clarify"
    assert final["reply"] == "Bạn muốn nhắc vào lúc mấy giờ?"


# --- decision parsing (§4.4) ---


def test_parse_decision_text_form():
    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    msg = AIMessage(content="DECISION: hold flow=task-query")
    decision, reasons = parse_router_decision(msg, catalog)
    assert decision is not None and decision["decision"] == "hold"
    assert decision["flow_id"] == "task-query"


def test_parse_decision_ambiguous():
    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    msg = AIMessage(content="DECISION: hold\nDECISION: execute")
    decision, _ = parse_router_decision(msg, catalog)
    assert decision is None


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


def test_parse_decision_text_form_reply_key():
    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    msg = AIMessage(content="DECISION: fast_answer reply_key=greeting")
    decision, _ = parse_router_decision(msg, catalog, reply_keys=["greeting"])
    assert decision is not None and decision["reply_key"] == "greeting"
    decision, reasons = parse_router_decision(msg, catalog, reply_keys=[])
    assert decision is None and "unknown reply_key" in reasons[0]


def test_reply_key_dropped_unless_fast_answer():
    """A stray key on execute/clarify is dropped, not carried into state.

    Probe v2 (2026-11-30): fp8-fast flipped P1/P2 to fast_answer with
    reply_key "greeting" — the key must never survive on a decision
    that does not answer fast.
    """
    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    for decision_name in ("execute", "hold", "clarify"):
        msg = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "select_decision",
                    "args": {
                        "decision": decision_name,
                        "flow_id": None,
                        "intent": "x",
                        "missing_info": [],
                        "reply": "",
                        "reply_key": "greeting",
                    },
                    "id": "call-1",
                    "type": "tool_call",
                }
            ],
        )
        decision, reasons = parse_router_decision(
            msg, catalog, reply_keys=["greeting", "capabilities"]
        )
        assert decision is not None and not reasons
        assert decision["decision"] == decision_name
        assert decision["reply_key"] is None


def test_router_system_scopes_reply_key_to_exact_fast_answer():
    """ROUTER_SYSTEM must tell the model a key answers the exact turn.

    Guards the probe-v2 finding: "set reply_key when one fits" pulled
    both models toward fast_answer so the key could be used.
    """
    assert "ONLY when the decision is fast_answer" in ROUTER_SYSTEM
    assert "bare greeting only" in ROUTER_SYSTEM


# --- prompt sizing (§4.4) ---


def test_instruction_never_drops_flow_ids():
    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    messages = build_router_instruction(
        mission_id="agent_lark_me_mission",
        mission_objective="test",
        catalog=catalog,
        message_text="xem task",
        chat_id="oc_test",
        chat_type="group",
        history_block="",
        pending_turns=[],
        max_tokens=256,  # tiny budget on purpose
    )
    text = messages[1].content
    for flow in catalog["flows"]:
        assert flow["id"] in text


# --- pending store (§5.2) ---


def test_pending_roundtrip_and_marker():
    redis = FakeRedis()
    turn = turn_record(
        kind="held",
        text="nhắc tôi",
        message_id="om_1",
        chat_id="oc_test",
        flow_id="task-remind",
        skill="agent-lark",
        at="2026-11-29T00:00:00+00:00",
    )
    assert append_turn("m", "s", turn, client=redis) == 1
    assert read_turns("m", "s", client=redis) == [turn]
    assert set_exec_marker("om_1", client=redis) is True
    assert set_exec_marker("om_1", client=redis) is False
    assert has_exec_marker("om_1", client=redis) is True
    clear_turns("m", "s", client=redis)
    assert read_turns("m", "s", client=redis) == []


def test_graph_greeting_end_to_end_no_execution():
    invoker, _ = _recording_invoker(
        _tool_call_message(
            decision="fast_answer", flow_id=None, skill=None,
            intent="greeting", missing_info=[], reply="", reply_key="greeting",
        )
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    graph = build_router_graph(deps)
    final = asyncio.run(graph.ainvoke(_state(message_text="chào bot")))
    assert final["decision"] == "fast_answer"
    assert final["reply"]
    assert final.get("execution_id") is None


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


def test_greeting_with_question_routes_on():
    """#1: 'chào, <question>' routes the question, not the canned reply."""

    def invoker(messages, tool_spec, timeout):
        return _tool_call_message(
            decision="execute",
            flow_id="calendar-query",
            skill="agent-lark",
            intent="calendar question",
            missing_info=[],
            reply="",
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(
        _state(message_text="chào, lịch ngày mai của tôi thế nào?"), deps
    )
    assert out["decision"] == "execute"
    assert out["agent_used"] is True
    assert out["flow_id"] == "calendar-query"


def test_reprompt_uses_remaining_deadline(monkeypatch):
    """#3: first call 3s, reprompt only the time left (6s total budget,
    C2: the 7s frame minus 1s margin), minus the safety margin for the
    model build + timeout floor."""
    import types

    from runtime.router import understand as understand_mod

    clock = {"now": 1000.0}
    monkeypatch.setattr(
        understand_mod,
        "time",
        types.SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    timeouts = []

    def invoker(messages, tool_spec, timeout):
        timeouts.append(timeout)
        if len(timeouts) == 1:
            clock["now"] = 1004.0  # first call consumed 4.0s
            return _tool_call_message(
                decision="execute", flow_id="no-such-flow", skill=None,
                intent="x", missing_info=[], reply="",
            )
        return _tool_call_message(
            decision="execute", flow_id="task-query", skill="agent-lark",
            intent="list tasks", missing_info=[], reply="",
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(
        _state(message_text="xem task của tôi", started_at=1000.0), deps
    )
    assert out["decision"] == "execute"
    assert out["flow_id"] == "task-query"
    assert timeouts[0] == 3  # min(route_timeout 3, deadline 6 - 0 - margin)
    # Remaining 2.0s minus the 0.5s safety margin = 1.5s, not a fresh 3.
    assert timeouts[1] == 1.5


def test_reprompt_skipped_when_only_0_6s_left(monkeypatch):
    """#3 round 2: first call consumed 5.4s, leaving 0.6s — the old
    code started a reprompt with a 1s floored HTTP timeout and landed
    ~0.5s past the deadline. Now the reprompt is skipped.

    2026-12-09 (F7 mới, single-mission rule): the state carries a
    2-mission catalog, so the mission stays undetermined and the
    unusable decision still fails open to clarify (D1(a)) — the
    reprompt-skip itself is what this test measures."""
    import types

    from runtime.router import understand as understand_mod

    clock = {"now": 1000.0}
    monkeypatch.setattr(
        understand_mod,
        "time",
        types.SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    calls = {"n": 0}

    def invoker(messages, tool_spec, timeout):
        calls["n"] += 1
        clock["now"] = 1005.4  # only 0.6s left of the 6s budget
        return _tool_call_message(
            decision="execute", flow_id="no-such-flow", skill=None,
            intent="x", missing_info=[], reply="",
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(
        _state(
            message_text="xem task của tôi",
            started_at=1000.0,
            mission_catalog=_two_mission_catalog(),
        ),
        deps,
    )
    assert calls["n"] == 1
    # D1(a): mission undetermined + no usable decision → clarify.
    assert out["decision"] == "clarify"
    assert out["flow_id"] is None


def test_agent_skipped_when_first_call_cannot_fit(monkeypatch):
    """#3 round 2: the turn arrived with only 1.4s of budget left
    (slow history/catalog load) — 1s floor + 0.5s margin do not fit,
    so the agent is not called at all.

    2026-12-09 (F7 mới, single-mission rule): the state carries a
    2-mission catalog, so the mission stays undetermined and the
    no-call turn still fails open to clarify (D1(a)) — the
    agent-skip itself is what this test measures."""
    import types

    from runtime.router import understand as understand_mod

    clock = {"now": 1004.6}
    monkeypatch.setattr(
        understand_mod,
        "time",
        types.SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    calls = {"n": 0}

    def invoker(messages, tool_spec, timeout):
        calls["n"] += 1
        return _tool_call_message(
            decision="execute", flow_id="task-query", skill="agent-lark",
            intent="x", missing_info=[], reply="",
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(
        _state(
            message_text="xem task của tôi",
            started_at=1000.0,
            mission_catalog=_two_mission_catalog(),
        ),
        deps,
    )
    assert calls["n"] == 0
    # D1(a): mission undetermined + no model call fit → clarify.
    assert out["decision"] == "clarify"
    assert out["flow_id"] is None
    assert out["agent_used"] is False


def test_reprompt_skipped_when_deadline_reached(monkeypatch):
    """#3: with <0.5s left the reprompt does not run at all.

    2026-12-09 (F7 mới, single-mission rule): the state carries a
    2-mission catalog, so the mission stays undetermined and the
    unusable decision still fails open to clarify (D1(a)) — the
    reprompt-skip itself is what this test measures."""
    import types

    from runtime.router import understand as understand_mod

    clock = {"now": 1000.0}
    monkeypatch.setattr(
        understand_mod,
        "time",
        types.SimpleNamespace(monotonic=lambda: clock["now"]),
    )
    calls = {"n": 0}

    def invoker(messages, tool_spec, timeout):
        calls["n"] += 1
        clock["now"] = 1005.8  # only 0.2s left of the 6s budget
        return _tool_call_message(
            decision="execute", flow_id="no-such-flow", skill=None,
            intent="x", missing_info=[], reply="",
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(
        _state(
            message_text="xem task của tôi",
            started_at=1000.0,
            mission_catalog=_two_mission_catalog(),
        ),
        deps,
    )
    assert calls["n"] == 1
    # D1(a): mission undetermined + no usable decision → clarify.
    assert out["decision"] == "clarify"
    assert out["flow_id"] is None


def test_canned_replies_come_from_config():
    """A mission's canned_replies drive both the reply_key enum and
    the text; a key the config lacks is invalid (reprompt, fallback)."""
    config = _router_config(canned_replies={"welcome": "Xin chào, custom."})
    invoker, calls = _recording_invoker(
        _tool_call_message(
            decision="fast_answer", flow_id=None, skill=None, intent="hi",
            missing_info=[], reply="", reply_key="welcome",
        )
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(
        _state(message_text="xin chào", router_config=config), deps
    )
    assert out["reply"] == "Xin chào, custom."
    enum = calls[0]["tool_spec"]["function"]["parameters"]["properties"][
        "reply_key"
    ]["enum"]
    assert enum == ["welcome"]

    bad = _tool_call_message(
        decision="fast_answer", flow_id=None, skill=None, intent="hi",
        missing_info=[], reply="", reply_key="greeting",
    )
    invoker, calls = _recording_invoker(bad, bad)
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(
        _state(message_text="xin chào", router_config=config), deps
    )
    assert len(calls) == 2  # initial + 1 reprompt
    assert out["decision"] == "execute"
    assert any("unknown reply_key" in e for e in out["errors"])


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


def test_router_model_name_order(monkeypatch):
    """AR-19: harness.router.model > ROUTER_LLM_MODEL > version pin >
    LLM_MODEL. The deep agent's model is never touched by this."""
    from app.config import settings

    monkeypatch.setattr(settings, "llm_model", "deep-model")
    monkeypatch.setattr(settings, "router_llm_model", "")
    plain = _state(router_config=_router_config())
    assert router_model_name(plain, None) == "deep-model"
    assert router_model_name(plain, "version-model") == "version-model"
    monkeypatch.setattr(settings, "router_llm_model", "env-fast-model")
    assert router_model_name(plain, "version-model") == "env-fast-model"
    pinned = _state(router_config=_router_config(model="mission-fast-model"))
    assert router_model_name(pinned, "version-model") == "mission-fast-model"


def test_lark_me_mission_pins_a_fast_router_model():
    """The mission YAML pins the router to a fast model, distinct from
    the deep agent's model (which stays on the agent version)."""
    data = yaml.safe_load(MISSION_YAML.read_text(encoding="utf-8"))
    router = data["harness"]["router"]
    assert router["model"] == "@cf/meta/llama-3.1-8b-instruct-fp8-fast"
    harness = RouterHarness(**router)
    assert harness.fallback_decision == "execute"


def test_mode_pattern_from_config_drives_catalog():
    """#6: build_router_catalog uses the configured mode pattern."""
    default = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    assert "remind_tasks" in default["mode_map"]
    custom = build_router_catalog(
        _mission_dict(),
        {"message": "x", "chat_id": "c"},
        mode_pattern=r"mode\s*:\s*([A-Za-z0-9_]+)",
    )
    assert custom["mode_map"] == {}  # the map says "mode ==", not "mode:"


def test_router_trace_config_links_session_and_mission():
    """#9: the router model call is tagged with session + mission."""
    state = _state(message_text="x")
    cfg = router_trace_config(state)
    assert cfg["metadata"]["session_id"] == "lark-abc123"
    assert cfg["metadata"]["mission_id"] == "agent_lark_me_mission"
    assert cfg["metadata"]["component"] == "router"
    assert "router" in cfg["tags"]
    assert "session:lark-abc123" in cfg["tags"]
    assert "mission:agent_lark_me_mission" in cfg["tags"]


def test_mission_help_reply_promises_no_disabled_remind():
    """#10: the canned help reply must not promise the (disabled) remind loop."""
    data = yaml.safe_load(MISSION_YAML.read_text(encoding="utf-8"))
    canned = data["harness"]["router"]["canned_replies"]
    for key in ("greeting", "capabilities"):
        assert "nhắc" not in canned[key], key
        assert "mỗi sáng" not in canned[key], key
    # The remind loop really is disabled in the same YAML.
    remind = next(
        loop for loop in data["harness"]["loops"]
        if loop["id"] == "loop_lark_me_remind_weekday"
    )
    assert remind["enabled"] is False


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


def test_plan_trace_real_map_sync_run_not_task_query():
    """#11 (tran's report): the sync run reports task-sync, not task-query.

    On the real agent-lark map the MCP-served read tools are dropped
    at parse time (not in the in-process registry), so they show up
    as deviations — but they must never attribute the run to
    task-query; only the sync tool proves the visit.
    """
    from runtime.skills import load_skills
    from runtime.skills.map_plan import compute_plan_trace

    skill_map = {s.name: s for s in load_skills()}["agent-lark"].map
    trace = compute_plan_trace(
        skill_map,
        [
            "lark_list_tasklists",
            "lark_list_tasklist_tasks",
            "lark_sync_tasklist_members",
        ],
    )
    assert trace["visited"] == ["task-sync"]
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
