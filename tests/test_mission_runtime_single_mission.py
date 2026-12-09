"""Single-mission rule — cold-start fix (2026-12-09, tran "sửa luôn").

Regression tests for the ``single_mission`` rule in
``resolve_mission_by_rules``: a new session's first turn has no
mode/binding/card/flush, and before this fix it clarified forever
(``set_binding`` only runs AFTER a successful resolve, so the
binding could never bootstrap itself). When the run's mission
catalog holds exactly ONE mission — the mission already loaded
upstream — the turn resolves straight to it (``source =
"single_mission"``). The guard is ``len(catalog) == 1``: with a
second mission the rule does not fire and the turn clarifies as
before, and a binding for another mission still clarifies and names
it (F5c) — the binding rule runs before the single-mission rule.

Local only (NOT pushed, per the no-test-push rule). Same stubs as
``tests/test_mission_runtime_phase1.py``: fake Redis, fake model
invoker, stubbed ``create_execution``, no DB.
"""

import asyncio
import pathlib

import yaml
from langchain_core.messages import AIMessage

from runtime.harness.schema import RouterHarness
from runtime.router import RouterDeps, build_router_graph, initial_state
from runtime.router.mission_binding import get_binding, set_binding
from runtime.router.resolve_mission import (
    RULES_DETERMINED_CONFIDENCE,
    resolve_mission_by_rules,
    resolve_mission_node,
)

MISSION_YAML = pathlib.Path("seeds/missions/agent_lark_me_mission.yaml")
MISSION_ID = "agent_lark_me_mission"
OTHER_MISSION_ID = "other_mission"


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


def _state(**overrides):
    base = initial_state(
        mission_id=MISSION_ID,
        mission=_mission_dict(),
        router_config=RouterHarness(enabled=True),
        session_id="lark-abc123",
        message_text="xem task của tôi",
        chat_id="oc_test",
    )
    base.update(overrides)
    return base


class FakeRedis:
    """Minimal in-memory Redis for the pending store + binding."""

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


class _FakeExecution:
    def __init__(self, execution_id="exec-1"):
        self.id = execution_id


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
        tool_calls=[{"name": "select_decision", "args": base, "id": "c1", "type": "tool_call"}],
    )


def _decision_invoker(decision_msg, calls):
    def invoker(messages, tool_spec, timeout):
        name = (tool_spec or {}).get("function", {}).get("name")
        calls.append(name)
        return decision_msg

    return invoker


def _run_graph(state, deps):
    return asyncio.run(build_router_graph(deps).ainvoke(state))


def _two_mission_catalog():
    return [
        {"mission_id": MISSION_ID, "name": "Lark Me", "objective": "bot Lark"},
        {"mission_id": OTHER_MISSION_ID, "name": "Other", "objective": "other work"},
    ]


# --- (a) one mission, no binding/mode/card/flush → single_mission ---


def test_single_mission_resolves_without_binding():
    """Cold-start: no rule matched before, but the catalog holds
    exactly the one mission already loaded → resolve to it."""
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    ruled = resolve_mission_by_rules(_state(), deps)
    assert ruled == {"mission_id": MISSION_ID, "source": "single_mission"}


def test_single_mission_graph_executes_and_caches_binding(monkeypatch):
    """End to end: the first turn of a fresh session executes (no
    clarify loop) and the successful resolve caches the binding."""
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
    redis = FakeRedis()
    deps = RouterDeps(db=None, redis_client=redis, invoke_model=invoker)
    final = _run_graph(_state(), deps)
    assert calls == ["select_decision"]  # rules only — no mission model call
    assert final["decision"] == "execute"
    assert final["mission_resolved"] is True
    assert final["mission_source"] == "single_mission"
    assert final["mission_confidence"] == RULES_DETERMINED_CONFIDENCE == 1.0
    assert final["execution_id"] == "exec-1"
    assert len(created) == 1
    assert get_binding("lark-abc123", client=redis)["mission_id"] == MISSION_ID


def test_single_mission_does_not_fire_without_loaded_mission():
    """No mission loaded → the run's catalog is empty → no rule hit."""
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    assert resolve_mission_by_rules(_state(mission={}), deps) is None


def test_mode_still_beats_single_mission():
    """Rule order: mode/flush/card/binding run BEFORE single_mission."""
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    state = _state(mode="remind_tasks", catalog={"mode_map": {"remind_tasks": "x"}})
    ruled = resolve_mission_by_rules(state, deps)
    assert ruled == {"mission_id": MISSION_ID, "source": "mode"}


# --- (b) two missions, no binding/mode/card → still clarifies ---


def test_two_missions_still_clarify():
    """Guard ``len == 1``: with a second mission the rule does not
    fire — the turn clarifies exactly as before the fix."""
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    state = _state(mission_catalog=_two_mission_catalog())
    assert resolve_mission_by_rules(state, deps) is None


def test_two_missions_node_clarifies_with_catalog_reply():
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    state = _state(
        decision="execute",
        catalog={"mode_map": {}},
        mission_catalog=_two_mission_catalog(),
    )
    out = resolve_mission_node(state, deps)
    assert out["decision"] == "clarify"
    assert out["mission_resolved"] is False
    assert out["fallback"] == "mission_undetermined"
    assert out["reply"]  # the clarify question names the missions


# --- (c) binding for another mission still clarifies, naming it (F5c) ---


def test_binding_for_other_mission_still_clarifies_naming_it():
    """F5c untouched: the binding rule runs before single_mission,
    so a stale binding for another mission clarifies and names it
    instead of resolving to the loaded mission."""
    redis = FakeRedis()
    set_binding("lark-abc123", OTHER_MISSION_ID, "binding", client=redis)
    deps = RouterDeps(db=None, redis_client=redis)
    ruled = resolve_mission_by_rules(_state(), deps)
    assert ruled is not None and ruled.get("other_mission_id") == OTHER_MISSION_ID
    out = resolve_mission_node(_state(decision="execute", catalog={"mode_map": {}}), deps)
    assert out["decision"] == "clarify"
    assert out["mission_resolved"] is False
    assert out["fallback"] == "mission_undetermined"
    assert OTHER_MISSION_ID in out["reply"]


# --- (d) Redis errors on the binding are logged, never silent ---


class _FailingRedis(FakeRedis):
    def get(self, key):
        raise RuntimeError("redis down")

    def set(self, key, value, nx=False, ex=None):
        raise RuntimeError("redis down")


def test_binding_redis_read_failure_logs_warning(caplog):
    """``get_binding`` never raises and logs the Redis failure."""
    import logging

    with caplog.at_level(logging.WARNING, logger="runtime.router.mission_binding"):
        assert get_binding("lark-abc123", client=_FailingRedis()) is None
    assert "Mission binding read failed" in caplog.text


def test_binding_redis_write_failure_logs_warning(caplog):
    """``set_binding`` returns False (never raises) and logs."""
    import logging

    with caplog.at_level(logging.WARNING, logger="runtime.router.mission_binding"):
        assert (
            set_binding("lark-abc123", MISSION_ID, "single_mission", client=_FailingRedis())
            is False
        )
    assert "Mission binding write failed" in caplog.text


def test_finish_resolution_logs_when_set_binding_raises(monkeypatch, caplog):
    """The old silent ``except: pass`` around ``set_binding`` in
    ``_finish_resolution`` now logs a warning — a failed cache must
    not hide the next turn's cold-start."""
    import logging

    def boom(*args, **kwargs):
        raise RuntimeError("redis down")

    monkeypatch.setattr("runtime.router.resolve_mission.set_binding", boom)
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    with caplog.at_level(logging.WARNING, logger="runtime.router.resolve_mission"):
        out = resolve_mission_node(_state(decision="execute", catalog={"mode_map": {}}), deps)
    assert "set_binding failed" in caplog.text
    # Binding is advisory: the resolve itself still executes.
    assert out["decision"] == "execute"
    assert out["mission_source"] == "single_mission"
