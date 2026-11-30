"""Fast router — catalog, rules, decision parsing, pending store.

Local only (NOT pushed, per the no-test-push rule). Stubs: fake Redis,
fake model invoker (``invoke_model``), no DB (``db=None`` skips history
and version resolution). The catalog tests use the real skill files on
disk (``skills/agent-lark/SKILL.md``).
"""

import pathlib

import pytest
import yaml
from langchain_core.messages import AIMessage

import runtime.tools.lark_calendar_tools  # noqa: F401 — registers calendar tools
import runtime.tools.lark_sync_tools  # noqa: F401 — registers the sync tool
import runtime.tools.lark_tools  # noqa: F401 — registers the messaging tools
from runtime.harness.schema import (
    RouterHarness,
    RouterRuleHarness,
    RouterRulesHarness,
)
from runtime.router import RouterDeps, build_router_graph, initial_state
from runtime.router.catalog import build_router_catalog
from runtime.router.model import router_trace_config
from runtime.router.pending import (
    append_turn,
    clear_turns,
    has_exec_marker,
    read_turns,
    set_exec_marker,
    turn_record,
)
from runtime.router.prompt import (
    build_router_instruction,
    parse_router_decision,
    select_decision_tool_spec,
)
from runtime.router.understand import (
    _phrase_matches,
    _substantive_remainder,
    detect_triggers,
    understand_node,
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


def test_rules_greeting_fast_answer_no_llm():
    calls = []
    deps = RouterDeps(
        db=None,
        redis_client=FakeRedis(),
        invoke_model=lambda *a: calls.append(a) or AIMessage(content=""),
    )
    out = understand_node(_state(message_text="chào bot"), deps)
    assert out["decision"] == "fast_answer"
    assert out["agent_used"] is False
    assert calls == []


def test_rules_mission_execute_pattern_no_flow_hint():
    """#6 round 2: a mission execute rule triggers "execute" but
    never picks the flow — the flow is chosen by the agent or by the
    in-execution flow router (keyword-routing boundary)."""
    config = _router_config(
        rules=RouterRulesHarness(
            execute=[
                RouterRuleHarness(
                    pattern="(xem|liệt kê).{0,30}(task|nhiệm vụ)"
                )
            ]
        )
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    out = understand_node(
        _state(message_text="xem task của tôi", router_config=config), deps
    )
    assert out["decision"] == "execute"
    assert out["flow_id"] is None
    assert out["skill_name"] is None


def test_execute_rule_naming_a_flow_rejected_at_seed():
    """#6 round 2: the schema rejects an execute rule that names a
    flow — the boundary is enforced at seed time, not just in code."""
    with pytest.raises(ValueError, match="must not name a flow"):
        _router_config(
            rules=RouterRulesHarness(
                execute=[
                    RouterRuleHarness(pattern="task", flow="no-such-flow")
                ]
            )
        )


def test_rules_mode_maps_to_flow():
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    out = understand_node(_state(message_text="x", mode="remind_tasks"), deps)
    assert out["decision"] == "execute"
    assert out["flow_id"] == "task-remind"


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
    deps = RouterDeps(db=None, redis_client=redis)
    out = understand_node(_state(message_text="thêm nữa"), deps)
    assert out["decision"] == "execute"


def test_triggers_agent_disabled_fails_open_to_execute():
    calls = []
    config = _router_config(agent_when=[])
    deps = RouterDeps(
        db=None,
        redis_client=FakeRedis(),
        invoke_model=lambda *a: calls.append(a) or AIMessage(content=""),
    )
    out = understand_node(
        _state(message_text="tuần này team làm được gì", router_config=config),
        deps,
    )
    assert out["decision"] == "execute"
    assert out["agent_used"] is False
    assert calls == []


def test_triggers_detected():
    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    state = _state(message_text="thêm nữa")
    held = turn_record(
        kind="held", text="a", message_id=None, chat_id="c", flow_id=None,
        skill=None, at="t",
    )
    assert "pending_continuation" in detect_triggers(state, catalog, [held])
    assert "history_reference" in detect_triggers(
        _state(message_text="cái đó thì sao"), catalog, []
    )
    assert "semantic_match" in detect_triggers(
        _state(message_text="zzzzqqq wwwww"), catalog, []
    )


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
    out = understand_node(_state(message_text="xem task của tôi"), deps)
    assert out["decision"] == "execute"
    assert out["flow_id"] is None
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
    final = graph.invoke(
        _state(message_text="nhắc tôi", router_config=_router_config())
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
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    graph = build_router_graph(deps)
    final = graph.invoke(_state(message_text="chào bot"))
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
    out = compiled.invoke(
        _hint_initial({"message": "check", "router_flow": "check"})
    )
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
    out = compiled.invoke(
        _hint_initial({"message": "check", "router_flow": "no-such-flow"})
    )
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


def test_greeting_bare_variants_still_fast_answer():
    """#1: a bare greeting (greeting + filler only) still fast-answers."""
    for text in ("chào", "chào bot", "chào bạn", "hello!", "hi bạn ơi"):
        calls = []
        deps = RouterDeps(
            db=None,
            redis_client=FakeRedis(),
            invoke_model=lambda *a: calls.append(a) or AIMessage(content=""),
        )
        out = understand_node(_state(message_text=text), deps)
        assert out["decision"] == "fast_answer", text
        assert out["agent_used"] is False
        assert calls == []


def test_substantive_remainder():
    import re

    pattern = re.compile(r"^(chào|hello|hi|hey)\b", re.IGNORECASE)
    fillers = ["bot", "bạn", "ơi", "nhé", "nha", "ạ", "à"]
    assert _substantive_remainder("chào bot", pattern.search("chào bot"), fillers) is False
    assert _substantive_remainder("chào", pattern.search("chào"), fillers) is False
    assert _substantive_remainder(
        "chào, xem task hôm nay", pattern.search("chào, xem task hôm nay"), fillers
    ) is True
    assert _substantive_remainder(
        "chào, task?", pattern.search("chào, task?"), fillers
    ) is True


def test_phrase_matches_word_boundary():
    """#7: 'nó' must not match inside 'nói'; phrases need boundaries."""
    assert _phrase_matches("nói chuyện với tôi hôm nay", "nó") is False
    assert _phrase_matches("nó ở đâu rồi", "nó") is True
    assert _phrase_matches("như đã nói hôm qua", "như đã nói") is True
    assert _phrase_matches("cái đó thì sao", "cái đó") is True
    assert _phrase_matches("không phải vậy", "không phải") is True
    assert _phrase_matches("thêm nữa đi", "thêm") is True


def test_triggers_no_false_history_reference_from_noi():
    """#7: a sentence containing 'nói' is not a history reference."""
    catalog = build_router_catalog(_mission_dict(), {"message": "x", "chat_id": "c"})
    triggers = detect_triggers(
        _state(message_text="nói chuyện với tôi hôm nay"), catalog, []
    )
    assert "history_reference" not in triggers
    triggers = detect_triggers(_state(message_text="nó ở đâu rồi nhỉ"), catalog, [])
    assert "history_reference" in triggers


def test_reprompt_uses_remaining_deadline(monkeypatch):
    """#3: first call 3s, reprompt only the time left (4s total budget),
    minus the safety margin for the model build + timeout floor."""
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
            clock["now"] = 1002.5  # first call consumed 2.5s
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
    assert timeouts[0] == 3  # min(route_timeout 3, deadline 4 - 0 - margin)
    # Remaining 1.5s minus the 0.5s safety margin = 1.0s, not a fresh 3.
    assert timeouts[1] == 1.0


def test_reprompt_skipped_when_only_0_6s_left(monkeypatch):
    """#3 round 2: first call consumed 3.4s, leaving 0.6s — the old
    code started a reprompt with a 1s floored HTTP timeout and landed
    ~0.5s past the deadline. Now the reprompt is skipped."""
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
        clock["now"] = 1003.4  # only 0.6s left of the 4s budget
        return _tool_call_message(
            decision="execute", flow_id="no-such-flow", skill=None,
            intent="x", missing_info=[], reply="",
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(
        _state(message_text="xem task của tôi", started_at=1000.0), deps
    )
    assert calls["n"] == 1
    assert out["decision"] == "execute"  # fail-open, no hint
    assert out["flow_id"] is None


def test_agent_skipped_when_first_call_cannot_fit(monkeypatch):
    """#3 round 2: the turn arrived with only 1.4s of budget left
    (slow history/catalog load) — 1s floor + 0.5s margin do not fit,
    so the agent is not called at all."""
    import types

    from runtime.router import understand as understand_mod

    clock = {"now": 1002.6}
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
        _state(message_text="xem task của tôi", started_at=1000.0), deps
    )
    assert calls["n"] == 0
    assert out["decision"] == "execute"
    assert out["flow_id"] is None
    assert out["agent_used"] is False


def test_reprompt_skipped_when_deadline_reached(monkeypatch):
    """#3: with <0.5s left the reprompt does not run at all."""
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
        clock["now"] = 1003.8  # only 0.2s left of the 4s budget
        return _tool_call_message(
            decision="execute", flow_id="no-such-flow", skill=None,
            intent="x", missing_info=[], reply="",
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(
        _state(message_text="xem task của tôi", started_at=1000.0), deps
    )
    assert calls["n"] == 1
    assert out["decision"] == "execute"  # fail-open, no hint
    assert out["flow_id"] is None


def test_greeting_patterns_come_from_config():
    """#6: a mission can replace the greeting patterns; code reads config."""
    config = _router_config(
        greeting_patterns=[
            RouterRuleHarness(pattern="^xin chào", reply="Xin chào, custom.")
        ]
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    out = understand_node(
        _state(message_text="xin chào", router_config=config), deps
    )
    assert out["decision"] == "fast_answer"
    assert out["reply"] == "Xin chào, custom."
    # The default "chào" pattern is gone with the custom config.
    out = understand_node(
        _state(
            message_text="chào",
            router_config=config,
        ),
        RouterDeps(
            db=None,
            redis_client=FakeRedis(),
            invoke_model=lambda *a: _tool_call_message(
                decision="execute", flow_id="task-query", skill="agent-lark",
                intent="x", missing_info=[], reply="",
            ),
        ),
    )
    assert out["decision"] == "execute"


def test_router_config_rejects_bad_mode_pattern():
    """#6: mode_pattern must compile and have exactly one group (seed-time)."""
    with pytest.raises(ValueError, match="mode_pattern"):
        RouterHarness(enabled=True, mode_pattern=r"mode\s*==\s*[A-Za-z]+")
    with pytest.raises(ValueError, match="mode_pattern"):
        RouterHarness(enabled=True, mode_pattern=r"(mode)\s*==\s*([A-Za-z]+)")


def test_router_config_rejects_bad_greeting_pattern():
    """#6: a greeting pattern that does not compile fails at seed time."""
    with pytest.raises(ValueError, match="greeting_patterns"):
        RouterHarness(
            enabled=True,
            greeting_patterns=[RouterRuleHarness(pattern="^(chào", reply="x")],
        )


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
    fast = data["harness"]["router"]["rules"]["fast_answer"]
    help_rule = next(
        r for r in fast if "làm được gì" in r["pattern"]
    )
    assert "nhắc" not in help_rule["reply"]
    assert "mỗi sáng" not in help_rule["reply"]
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
