"""Mission runtime — tiền đề + pha 1 (2026-12-08), F2 rework pha 2.

Local only (NOT pushed, per the no-test-push rule). Stubs: fake Redis,
fake model invoker (``invoke_model`` answers ``select_decision`` for
understand only — resolve_mission is RULES ONLY under F2, tran
2026-12-08: no model call classifies missions anymore), stubbed
``create_execution`` for graph execute paths, no DB (``db=None`` skips
history and version resolution; the mission catalog falls back to the
single mission already in state).

F2 rework (phase 2): the four classify tests (high/low confidence,
classify error, other mission) were rewritten as rules-only tests —
no rule match → clarify with no second model call; a binding for a
different mission is ignored → clarify. The classify-parse test was
deleted with ``parse_mission_classification``. These are behaviour
changes ordered by tran, not regressions.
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
from runtime.mission_runtime import MissionRuntime, resolve_mission_runtime
from runtime.router import RouterDeps, build_router_graph, initial_state
from runtime.router.metrics import (
    record_router_call,
    reset_router_metrics,
    router_metrics_snapshot,
)
from runtime.router.mission_binding import (
    clear_binding,
    get_binding,
    set_binding,
)
from runtime.router.mission_catalog import (
    build_mission_catalog,
    check_mission_catalog_drift,
    mission_entry,
)
from runtime.router.resolve_mission import (
    RULES_DETERMINED_CONFIDENCE,
    resolve_mission_by_rules,
    resolve_mission_node,
)
from runtime.router.task_gate import check_task_confirmation
from runtime.router.understand import understand_node

MISSION_YAML = pathlib.Path("seeds/missions/agent_lark_me_mission.yaml")
MISSION_ID = "agent_lark_me_mission"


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
        mission_id=MISSION_ID,
        mission=_mission_dict(),
        router_config=_router_config(),
        session_id="lark-abc123",
        message_text="xem task của tôi",
        chat_id="oc_test",
    )
    base.update(overrides)
    return base


class FakeRedis:
    """Minimal in-memory Redis for the pending store + binding + markers."""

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


def _decision_message(**args):
    base = {
        "flow_id": None,
        "skill": None,
        "intent": "x",
        "missing_info": [],
        "reply": "",
    }
    base.update(args)
    return AIMessage(
        content="",
        tool_calls=[
            {"name": "select_decision", "args": base, "id": "c1", "type": "tool_call"}
        ],
    )


class _FakeExecution:
    def __init__(self, execution_id="exec-1"):
        self.id = execution_id


def _decision_invoker(decision_msg, calls):
    """Fake model: answers the understand decision call only.

    F2 (phase 2): resolve_mission makes no model call, so the invoker
    must never see a second tool spec — it records the one call.
    """

    def invoker(messages, tool_spec, timeout):
        name = (tool_spec or {}).get("function", {}).get("name")
        calls.append(name)
        return decision_msg

    return invoker


def _run_graph(state, deps):
    return asyncio.run(build_router_graph(deps).ainvoke(state))


# --- tiền đề: resolve_mission_runtime (§C9) ---


def test_resolve_mission_runtime_shape():
    runtime = resolve_mission_runtime(
        MISSION_ID,
        "lark-abc123",
        {"message": "xem task"},
        mission=_mission_dict(),
        source="mode",
    )
    assert isinstance(runtime, MissionRuntime)
    assert runtime.mission_id == MISSION_ID
    assert runtime.session_id == "lark-abc123"
    assert runtime.thread_id == "lark-abc123:agent_lark_me_mission"
    # 9-key snapshot via mission_to_dict shape.
    assert set(runtime.mission) == {
        "mission_id",
        "name",
        "version",
        "objective",
        "input_schema",
        "output_schema",
        "execution",
        "capabilities",
        "agent_id",
    }
    assert runtime.todos == []  # placeholder — pha 3 fills this
    assert runtime.source == "mode"
    data = runtime.to_dict()
    again = MissionRuntime.from_dict(data)
    assert again.mission_id == runtime.mission_id
    assert again.thread_id == runtime.thread_id
    assert again.source == "mode"
    assert again.todos == []


# --- tiền đề: catalog DB-driven + drift check (D9) ---


def test_mission_catalog_is_db_driven_not_hardcoded():
    rows = [
        {
            "mission_id": "agent_lark_me_mission",
            "name": "Lark",
            "objective": "Bot Lark",
            "agent_id": "agent_lark_me",
            "capabilities": ["lark_messaging"],
        },
        {
            "mission_id": "other_mission",
            "name": "Other",
            "objective": "Something else",
            "agent_id": "other_agent",
            "capabilities": [],
        },
    ]
    catalog = build_mission_catalog(rows)
    assert [e["mission_id"] for e in catalog] == [
        "agent_lark_me_mission",
        "other_mission",
    ]
    assert catalog[0]["objective"] == "Bot Lark"


def test_mission_catalog_drift_flags_unusable_rows():
    rows = [
        {"mission_id": "good", "name": "G", "objective": "does things",
         "agent_id": "a1", "capabilities": []},
        {"mission_id": "no_objective", "name": "N", "objective": "",
         "agent_id": "a1", "capabilities": []},
        {"mission_id": "no_agent", "name": "N", "objective": "does things",
         "agent_id": None, "capabilities": []},
    ]
    report = check_mission_catalog_drift(rows)
    assert [u["mission_id"] for u in report["unusable"]] == [
        "no_objective",
        "no_agent",
    ]


# --- tiền đề: binding chat → mission (F2) ---


def test_binding_roundtrip_and_clear():
    redis = FakeRedis()
    assert get_binding("lark-abc123", client=redis) is None
    assert set_binding("lark-abc123", MISSION_ID, "binding", client=redis) is True
    bound = get_binding("lark-abc123", client=redis)
    assert bound["mission_id"] == MISSION_ID
    assert bound["source"] == "binding"
    clear_binding("lark-abc123", client=redis)
    assert get_binding("lark-abc123", client=redis) is None


def test_binding_corrupt_value_is_ignored():
    redis = FakeRedis()
    redis.keys["router:mission-binding:lark-abc123"] = "{not json"
    assert get_binding("lark-abc123", client=redis) is None


# --- pha 1: resolve bằng rules (§C12, D3) ---


def test_resolve_by_mode_no_model_call(monkeypatch):
    """Loop mode resolves by rules — the model is never called."""
    calls: list = []
    invoker = _decision_invoker(
        _decision_message(decision="execute"),
        calls,
    )
    redis = FakeRedis()
    created: list = []
    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (created.append(merged), (_FakeExecution(), []))[1],
    )
    deps = RouterDeps(db=None, redis_client=redis, invoke_model=invoker)
    final = _run_graph(_state(mode="remind_tasks"), deps)
    assert calls == []  # rules only — no decision call, no classify call
    assert final["decision"] == "execute"
    assert final["mission_resolved"] is True
    assert final["mission_source"] == "mode"
    assert final["mission_confidence"] == RULES_DETERMINED_CONFIDENCE == 1.0
    assert final["execution_id"] == "exec-1"
    assert len(created) == 1
    # First successful resolve caches the binding.
    assert get_binding("lark-abc123", client=redis)["mission_id"] == MISSION_ID


def test_resolve_by_binding_no_second_model_call(monkeypatch):
    redis = FakeRedis()
    set_binding("lark-abc123", MISSION_ID, "binding", client=redis)
    calls: list = []
    invoker = _decision_invoker(
        _decision_message(decision="execute", flow_id="task-query"),
        calls,
    )
    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (_FakeExecution(), []),
    )
    deps = RouterDeps(db=None, redis_client=redis, invoke_model=invoker)
    final = _run_graph(_state(), deps)
    assert calls == ["select_decision"]  # decision only — no classify call
    assert final["decision"] == "execute"
    assert final["mission_source"] == "binding"
    assert final["execution_id"] == "exec-1"


def test_resolve_by_card_action_no_model_call(monkeypatch):
    calls: list = []
    invoker = _decision_invoker(
        _decision_message(decision="execute"),
        calls,
    )
    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (_FakeExecution(), []),
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    state = _state(card_action={"mission_id": MISSION_ID, "action": "resolve"})
    assert resolve_mission_by_rules(state, deps) == {
        "mission_id": MISSION_ID,
        "source": "card",
    }
    final = _run_graph(state, deps)
    assert calls == ["select_decision"]  # no classify call
    assert final["mission_source"] == "card"


# --- pha 1 + F2 rework (pha 2): resolve CHỈ BẰNG rules ---


def test_resolve_no_rule_clarifies_with_decision_call_only(monkeypatch):
    """F2: no rule matches (no mode/binding/card/flush) → clarify.

    Replaces the old low-confidence classify test: there is no
    classify call anymore, so "undetermined" means no rule hit. The
    turn clarifies with one model call total (understand's decision)
    and no execution is created.

    2026-12-09 (F7 mới, single-mission rule): the graph's RouterState
    has no ``mission_catalog`` key, so a 2-mission catalog cannot be
    carried through ``ainvoke`` — instead the catalog SOURCE is
    stubbed to 2 missions, so the single-mission rule does not fire
    and this test keeps checking the "no rule → clarify" path, which
    now only applies when more than one mission exists.
    """
    calls: list = []
    created: list = []
    invoker = _decision_invoker(
        _decision_message(decision="execute", flow_id="task-query"),
        calls,
    )
    monkeypatch.setattr(
        "runtime.router.resolve_mission._single_mission_catalog",
        lambda state: _two_mission_catalog(),
    )
    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (created.append(merged), (_FakeExecution(), []))[1],
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    final = _run_graph(_state(), deps)
    assert calls == ["select_decision"]  # no mission model call exists
    assert final["decision"] == "clarify"
    assert final["mission_resolved"] is False
    assert final["reply"]  # the clarify question names the missions
    assert created == []  # no execution created
    assert final.get("execution_id") is None


def test_resolve_binding_for_other_mission_is_ignored_then_clarifies(monkeypatch):
    """F2/F7: a binding for ANOTHER mission is ignored (phase 1 cannot
    switch the run mid-graph) — and with no other rule, the turn
    clarifies instead of executing under the wrong mission.

    Replaces the old confident-other-mission classify test.
    """
    redis = FakeRedis()
    set_binding("lark-abc123", "other_mission", "binding", client=redis)
    calls: list = []
    created: list = []
    invoker = _decision_invoker(
        _decision_message(decision="execute", flow_id="task-query"),
        calls,
    )
    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (created.append(merged), (_FakeExecution(), []))[1],
    )
    deps = RouterDeps(db=None, redis_client=redis, invoke_model=invoker)
    final = _run_graph(_state(), deps)
    assert final["decision"] == "clarify"
    assert final["mission_resolved"] is False
    assert final["fallback"] == "mission_undetermined"
    assert created == []
    assert final.get("execution_id") is None


def test_resolve_node_makes_no_model_call_even_when_invoker_would_fail(monkeypatch):
    """F2: resolve_mission never calls the model — an invoker that
    raises on ANY call still yields clarify (not a crash, not an
    execute) when no rule matches.

    Replaces the old classify-error test (D1 tier (a)).

    2026-12-09 (F7 mới, single-mission rule): the state carries a
    2-mission catalog, so the single-mission rule does not fire —
    this test keeps checking that resolve_mission itself never calls
    the model, on the path where no rule matches.
    """
    created: list = []

    def boom(messages, tool_spec, timeout):
        raise RuntimeError("model must not be called by resolve_mission")

    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (created.append(merged), (_FakeExecution(), []))[1],
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=boom)
    out = resolve_mission_node(
        {
            **_state(),
            "decision": "execute",
            "catalog": {"mode_map": {}},
            "mission_catalog": _two_mission_catalog(),
        },
        deps,
    )
    assert out["decision"] == "clarify"
    assert out["fallback"] == "mission_undetermined"
    assert created == []


# --- D2: greeting never reaches resolve_mission ---


def test_greeting_never_reaches_resolve():
    """A bare greeting is fast_answer from the rules layer — no model
    call at all, so resolve_mission never runs."""
    calls: list = []

    def boom(messages, tool_spec, timeout):
        calls.append((tool_spec or {}).get("function", {}).get("name"))
        raise AssertionError("model must not be called for a bare greeting")

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=boom)
    final = _run_graph(_state(message_text="chào bot"), deps)
    assert final["decision"] == "fast_answer"
    assert calls == []
    assert final.get("execution_id") is None


# --- D1: two-tier fail-open in understand ---


def test_understand_model_failure_undetermined_clarifies():
    """D1(a): no mode/binding + model failure → clarify, not execute.

    2026-12-09 (F7 mới, single-mission rule): the state carries a
    2-mission catalog, so the single-mission rule does not fire and
    the mission stays undetermined — this test keeps checking the
    D1(a) tier (fail-open to clarify when the mission is NOT
    determined), which now only applies with >1 mission.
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
    assert out["fallback"] == "mission_undetermined"
    assert out["reply"]
    assert any("429 quota" in e for e in out["errors"])


def test_understand_model_failure_determined_executes():
    """D1(b): mission determined by binding + model failure → execute
    (the old fail-open), with the reason visible."""

    def boom(messages, tool_spec, timeout):
        raise RuntimeError("429 quota")

    redis = FakeRedis()
    set_binding("lark-abc123", MISSION_ID, "binding", client=redis)
    deps = RouterDeps(db=None, redis_client=redis, invoke_model=boom)
    out = understand_node(_state(message_text="xem task của tôi"), deps)
    assert out["decision"] == "execute"
    assert out["fallback"] == "model_unavailable"
    assert out["mission_resolved"] is True
    assert out["mission_source"] == "binding"


def test_understand_model_failure_hold_fallback_still_holds():
    """A configured hold fallback still holds even when the mission is
    undetermined (F1 hold variant)."""

    def boom(messages, tool_spec, timeout):
        raise RuntimeError("429 quota")

    config = _router_config(fallback_decision="hold")
    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=boom)
    out = understand_node(
        _state(message_text="xem task của tôi", router_config=config), deps
    )
    assert out["decision"] == "hold"


# --- E5: task-confirmation gate ---


def test_e5_passes_for_complete_interactive_input():
    state = _state()
    state["catalog"] = {
        "flows": [
            {"id": "task-query", "skill": "agent-lark", "executable": True}
        ]
    }
    state["flow_id"] = "task-query"
    assert (
        check_task_confirmation(
            state, {"message": "xem task", "chat_id": "oc_test"}
        )
        is None
    )


def test_e5_non_executable_flow_clarifies():
    state = _state()
    state["catalog"] = {
        "flows": [
            {"id": "other-flow", "skill": "other-skill", "executable": False}
        ]
    }
    state["flow_id"] = "other-flow"
    blocked = check_task_confirmation(
        state, {"message": "xem task", "chat_id": "oc_test"}
    )
    assert blocked is not None
    assert blocked["decision"] == "clarify"
    assert blocked["gate_blocked"] == "flow_not_executable:other-flow"


def test_e5_missing_required_fields_clarifies():
    state = _state()
    state["catalog"] = {
        "flows": [
            {"id": "task-query", "skill": "agent-lark", "executable": True}
        ]
    }
    state["flow_id"] = "task-query"
    blocked = check_task_confirmation(state, {})
    assert blocked is not None
    assert blocked["decision"] == "clarify"
    assert blocked["gate_blocked"] == "missing_required_input_fields"
    assert blocked["missing_info"]


def test_e5_resume_gated_flow_without_prior_turns_clarifies():
    state = _state()
    state["catalog"] = {
        "flows": [
            {
                "id": "alert-resolve",
                "skill": "agent-lark",
                "executable": True,
                "resume_gated": True,
            }
        ]
    }
    state["flow_id"] = "alert-resolve"
    state["history"] = {"turns": []}
    blocked = check_task_confirmation(
        state, {"message": "xong rồi", "chat_id": "oc_test"}, []
    )
    assert blocked is not None
    assert blocked["decision"] == "clarify"
    assert "resume_gated" in blocked["gate_blocked"]
    # With a prior turn the same flow passes the gate.
    state["history"] = {"turns": [{"input": "{}", "status": "succeeded"}]}
    assert (
        check_task_confirmation(
            state, {"message": "xong rồi", "chat_id": "oc_test"}, []
        )
        is None
    )


def test_e5_blocks_execute_at_the_node(monkeypatch):
    """E5 runs in resolve_mission, before create_execution: a
    non-executable matched flow flips the turn to clarify."""
    redis = FakeRedis()
    created: list = []
    invoker = _decision_invoker(
        _decision_message(decision="execute", flow_id="other-flow"),
        [],
    )
    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (created.append(merged), (_FakeExecution(), []))[1],
    )
    deps = RouterDeps(db=None, redis_client=redis, invoke_model=invoker)
    state = _state(mode="remind_tasks")
    # Rules resolve by mode; the matched flow is not executable.
    state["flow_id"] = "other-flow"
    out = resolve_mission_node(
        {**state, "decision": "execute", "catalog": {
            "flows": [
                {"id": "other-flow", "skill": "other", "executable": False}
            ],
            "mode_map": {"remind_tasks": "task-remind"},
            "skills": [],
            "unmapped_skills": [],
            "primary_skill": "other",
        }},
        deps,
    )
    assert out["decision"] == "clarify"
    assert out["gate_blocked"] == "flow_not_executable:other-flow"
    assert created == []


# --- E4: fail-open is observable in the execute result ---


def test_e4_execute_carries_fallback_and_errors(monkeypatch):
    """Tier (b) fail-open execute: the final state carries fallback +
    errors, so it looks different from normal traffic."""
    redis = FakeRedis()
    set_binding("lark-abc123", MISSION_ID, "binding", client=redis)

    def boom(messages, tool_spec, timeout):
        raise RuntimeError("429 quota")

    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (_FakeExecution(), []),
    )
    deps = RouterDeps(db=None, redis_client=redis, invoke_model=boom)
    final = _run_graph(_state(), deps)
    assert final["decision"] == "execute"
    assert final["fallback"] == "model_unavailable"
    assert any("429 quota" in e for e in final.get("errors") or [])
    assert final["execution_id"] == "exec-1"


# --- E3: router measurement ---


def test_e3_metrics_record_and_snapshot():
    reset_router_metrics()
    record_router_call(decision="execute", latency_ms=120.0, prompt_tokens_est=800)
    record_router_call(
        decision="fast_answer", latency_ms=10.0, prompt_tokens_est=0
    )
    record_router_call(
        decision="execute",
        latency_ms=200.0,
        prompt_tokens_est=900,
        fallback="model_unavailable",
    )
    snap = router_metrics_snapshot()
    assert snap["total"] == 3
    assert snap["decisions"] == {"execute": 2, "fast_answer": 1}
    assert snap["decision_rate"]["execute"] == pytest.approx(2 / 3)
    assert snap["fallback_count"] == 1
    assert snap["fallback_rate"] == pytest.approx(1 / 3)
    assert snap["p95_latency_ms"] is not None
    assert snap["prompt_tokens_total_est"] == 1700
    reset_router_metrics()


def test_e3_understand_records_prompt_token_estimate():
    invoker_calls: list = []

    def invoker(messages, tool_spec, timeout):
        invoker_calls.append(tool_spec)
        return _decision_message(
            decision="execute", flow_id="task-query", skill="agent-lark",
            intent="list tasks", missing_info=[], reply="",
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    out = understand_node(_state(message_text="xem task của tôi"), deps)
    assert out["decision"] == "execute"
    assert out["router_prompt_tokens_est"] > 0
    # Rules-only turns estimate zero (no model call).
    out = understand_node(_state(message_text="chào bot"), deps)
    assert out["router_prompt_tokens_est"] == 0
