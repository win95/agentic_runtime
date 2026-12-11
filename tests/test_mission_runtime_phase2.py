"""Mission runtime — pha 2 (2026-12-08): gate 2 lớp + compile worker
lazy + báo worker vắng (+ F2 rules-only rework, xem phase-1 file).

Local only (NOT pushed, per the no-test-push rule). No DB, no live
model: fake Redis / fake model invoker / fake provider / fake worker
build, same stubs as tests/test_mission_runtime_phase1.py.
"""

from __future__ import annotations

import asyncio

from langchain_core.messages import AIMessage, ToolMessage

from runtime.hooks import HookMiddleware
from runtime.hooks.registry import HookRegistry
from runtime.mission_runtime import (
    MISSION_RUNTIME_INPUT_KEY,
    MissionRuntime,
    get_mission_runtime,
    mission_runtime_determined,
    resolve_run_mission_runtime,
    slim_runtime_dict,
)
from runtime.router import RouterDeps, build_router_graph, initial_state
from runtime.router.mission_catalog import mission_entry
from runtime.router.nodes import build_merged_input, execute_node, execute_node_async
from runtime.subgraph.flow import (
    build_flow_subgraph,
    run_flow_subgraph,
)

MISSION_ID = "agent_lark_me_mission"
SESSION_ID = "lark-abc123"


def _mission_dict():
    return {
        "mission_id": MISSION_ID,
        "name": "Lark",
        "version": 1,
        "objective": "Bot Lark",
        "input_schema": {
            "type": "object",
            "properties": {
                "message": {"type": "string"},
                "chat_id": {"type": "string"},
            },
            "anyOf": [{"required": ["message", "chat_id"]}, {"required": ["mode"]}],
        },
        "output_schema": {"type": "object", "properties": {}},
        "execution": {"mode": "autonomous", "agent_id": "agent_lark_me"},
        "capabilities": ["lark_messaging"],
        "agent_id": "agent_lark_me",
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


def _runtime_dict(**overrides):
    data = {
        "mission_id": MISSION_ID,
        "session_id": SESSION_ID,
        "thread_id": f"{SESSION_ID}:{MISSION_ID}",
        "mission": _mission_dict(),
        "agent_version": None,
        "skills": [],
        "flows": [],
        "mode_map": {},
        "todos": [],
        "source": "mode",
        "harness_summary": None,
        "notes": [],
    }
    data.update(overrides)
    return data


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


class _FakeExecution:
    def __init__(self, execution_id="exec-1"):
        self.id = execution_id


# --- accessor duy nhất (F3-ready) ---


def test_accessor_reads_every_carrier_shape():
    full = _runtime_dict()
    assert get_mission_runtime(full).mission_id == MISSION_ID
    slim = slim_runtime_dict(full)
    assert slim == {
        "mission_id": MISSION_ID,
        "session_id": SESSION_ID,
        "thread_id": f"{SESSION_ID}:{MISSION_ID}",
        "source": "mode",
    }
    assert get_mission_runtime(slim).mission_id == MISSION_ID
    assert get_mission_runtime({MISSION_RUNTIME_INPUT_KEY: slim}).mission_id == MISSION_ID
    assert get_mission_runtime({MISSION_RUNTIME_INPUT_KEY: full}).mission_id == MISSION_ID
    runtime = MissionRuntime.from_dict(full)
    assert get_mission_runtime(runtime) is runtime
    assert mission_runtime_determined(full) is True
    assert mission_runtime_determined(slim) is True
    assert mission_runtime_determined({MISSION_RUNTIME_INPUT_KEY: slim}) is True


def test_accessor_rejects_empty_and_malformed():
    assert get_mission_runtime(None) is None
    assert get_mission_runtime({}) is None
    assert get_mission_runtime({"mission_id": ""}) is None
    assert get_mission_runtime({"mission_runtime": {"mission_id": ""}}) is None
    assert get_mission_runtime("agent_lark_me_mission") is None
    assert mission_runtime_determined(None) is False
    assert mission_runtime_determined({}) is False
    assert slim_runtime_dict(None) is None
    assert slim_runtime_dict({}) is None


def test_run_resolver_rules_only():
    mission = _mission_dict()
    # Router path: carried record wins, never re-derived.
    carried = resolve_run_mission_runtime(
        mission,
        {"session_id": SESSION_ID},
        {MISSION_RUNTIME_INPUT_KEY: slim_runtime_dict(_runtime_dict(source="card"))},
    )
    assert carried is not None and carried.source == "card"
    # Scheduled loop: mode determines the run.
    by_mode = resolve_run_mission_runtime(
        mission, {"session_id": SESSION_ID, "mission_id": MISSION_ID}, {"mode": "remind_tasks"}
    )
    assert by_mode is not None and by_mode.source == "mode"
    # Card action: incident_ref determines the run.
    by_card = resolve_run_mission_runtime(
        mission, {"session_id": SESSION_ID, "mission_id": MISSION_ID}, {"incident_ref": "inc-1"}
    )
    assert by_card is not None and by_card.source == "card"
    # Bare direct invoke: undetermined on purpose (layer 2 then denies task).
    assert (
        resolve_run_mission_runtime(
            mission,
            {"session_id": SESSION_ID, "mission_id": MISSION_ID},
            {"message": "xem task"},
        )
        is None
    )


# --- lớp 1: gate ở execute_node ---


def _router_state(**overrides):
    from runtime.harness.schema import RouterHarness

    base = initial_state(
        mission_id=MISSION_ID,
        mission=_mission_dict(),
        router_config=RouterHarness(enabled=True),
        session_id=SESSION_ID,
        message_text="xem task của tôi",
        chat_id="oc_test",
    )
    base.update(overrides)
    return base


def test_layer1_blocks_execute_when_mission_undetermined(monkeypatch):
    """Defense in depth: execute_node reached WITHOUT resolve_mission
    (mission_resolved False, no runtime) clarifies and creates nothing."""
    created: list = []

    def boom_create(db, mid, merged, **kw):
        created.append(merged)
        return _FakeExecution(), []

    monkeypatch.setattr(
        "app.services.execution_service.create_execution", boom_create
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    out = execute_node(_router_state(), deps)
    assert out["decision"] == "clarify"
    assert out["fallback"] == "mission_undetermined"
    assert out["gate_blocked"] == "mission_undetermined"
    assert out["reply"]
    assert out["execution_id"] is None
    assert created == []


def test_layer1_blocks_when_resolved_flag_but_no_runtime(monkeypatch):
    """mission_resolved alone is not enough — the runtime record must
    be there too (e.g. assembly failed and no fallback was carried)."""
    created: list = []
    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (created.append(merged), (_FakeExecution(), []))[1],
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    out = execute_node(
        _router_state(mission_resolved=True, mission_runtime=None), deps
    )
    assert out["decision"] == "clarify"
    assert created == []


def test_layer1_passes_and_carries_slim_runtime(monkeypatch):
    created: list = []
    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (created.append(merged), (_FakeExecution(), []))[1],
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    state = _router_state(
        mission_resolved=True,
        mission_source="mode",
        mission_confidence=1.0,
        mission_runtime=_runtime_dict(),
    )
    out = execute_node(state, deps)
    assert out.get("decision") is None or out.get("decision") == "execute"
    assert out["execution_id"] == "exec-1"
    assert len(created) == 1
    # The slim record — not the full mission snapshot — rides in the input.
    slim = created[0][MISSION_RUNTIME_INPUT_KEY]
    assert slim["mission_id"] == MISSION_ID
    assert slim["source"] == "mode"
    assert "mission" not in slim


def test_layer1_async_twin_blocks_undetermined(monkeypatch):
    created: list = []
    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (created.append(merged), (_FakeExecution(), []))[1],
    )
    deps = RouterDeps(db=None, redis_client=FakeRedis())
    out = asyncio.run(execute_node_async(_router_state(), deps))
    assert out["decision"] == "clarify"
    assert out["execution_id"] is None
    assert created == []


def test_layer1_gate_covers_full_graph_without_rules(monkeypatch):
    """End to end through the router graph: decision execute + no rule
    → clarify, 0 executions (F2: no model call classifies missions).

    2026-12-09 (F7 mới, single-mission rule): the graph's RouterState
    has no ``mission_catalog`` key, so a 2-mission catalog cannot be
    carried through ``ainvoke`` — instead the catalog SOURCE is
    stubbed to 2 missions, so the single-mission rule does not fire
    and this test keeps checking that the layer-1 gate sees an
    undetermined mission and blocks the execution, which now only
    applies when more than one mission exists.
    """
    from runtime.harness.schema import RouterHarness

    created: list = []
    monkeypatch.setattr(
        "runtime.router.resolve_mission._single_mission_catalog",
        lambda state: _two_mission_catalog(),
    )
    monkeypatch.setattr(
        "app.services.execution_service.create_execution",
        lambda db, mid, merged, **kw: (created.append(merged), (_FakeExecution(), []))[1],
    )

    def invoker(messages, tool_spec, timeout):
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "select_decision",
                    "args": {
                        "decision": "execute",
                        "flow_id": None,
                        "skill": None,
                        "intent": "x",
                        "missing_info": [],
                        "reply": "",
                    },
                    "id": "c1",
                    "type": "tool_call",
                }
            ],
        )

    deps = RouterDeps(db=None, redis_client=FakeRedis(), invoke_model=invoker)
    state = initial_state(
        mission_id=MISSION_ID,
        mission=_mission_dict(),
        router_config=RouterHarness(enabled=True),
        session_id=SESSION_ID,
        message_text="xem task của tôi",
        chat_id="oc_test",
    )
    final = asyncio.run(build_router_graph(deps).ainvoke(state))
    assert final["decision"] == "clarify"
    assert final["mission_resolved"] is False
    assert created == []
    assert final.get("execution_id") is None


def test_merged_input_without_runtime_stays_clean():
    """build_merged_input attaches nothing when the mission is
    undetermined — the layer-2 gate must see the absence."""
    merged = build_merged_input(
        _router_state(), "hi", None, "oc_test", None, []
    )
    assert MISSION_RUNTIME_INPUT_KEY not in merged


# --- lớp 2: gate ở HookMiddleware.wrap/awrap_tool_call ---


def _tool_request(name="task", args=None, call_id="tc1"):
    from langchain.agents.middleware import ToolCallRequest

    return ToolCallRequest(
        tool_call={"name": name, "args": args or {}, "id": call_id},
        tool=None,
        state={},
        runtime=None,
    )


def _middleware(**kwargs):
    return HookMiddleware(HookRegistry(), execution_id="e1", mission_id="m1", **kwargs)


def test_layer2_denies_task_without_runtime_sync():
    middleware = _middleware()
    ran: list = []

    def handler(request):  # noqa: ARG001
        ran.append(1)
        return ToolMessage(content="delegated", tool_call_id="tc1")

    result = middleware.wrap_tool_call(
        _tool_request(name="task", args={"subagent_type": "lark-worker"}),
        handler,
    )
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "mission_runtime" in result.content
    assert "task" in result.content
    assert ran == []  # the tool never ran
    assert middleware.tool_calls_made == 0
    assert middleware.shared_counters.snapshot_tool_calls() == 0
    assert middleware.events[0]["event"] == "PreToolUse"
    assert middleware.events[0]["decisions"] == ["deny"]


def test_layer2_denies_task_without_runtime_async():
    middleware = _middleware()
    ran: list = []

    async def handler(request):  # noqa: ARG001
        ran.append(1)
        return ToolMessage(content="delegated", tool_call_id="tc1")

    result = asyncio.run(
        middleware.awrap_tool_call(
            _tool_request(name="task", args={"subagent_type": "lark-worker"}),
            handler,
        )
    )
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert ran == []
    assert middleware.tool_calls_made == 0


def test_layer2_allows_task_with_slim_runtime_in_input():
    middleware = _middleware(
        input_data={MISSION_RUNTIME_INPUT_KEY: slim_runtime_dict(_runtime_dict())}
    )
    ran: list = []

    def handler(request):  # noqa: ARG001
        ran.append(1)
        return ToolMessage(content="delegated", tool_call_id="tc1")

    result = middleware.wrap_tool_call(_tool_request(name="task"), handler)
    assert result.status == "success"
    assert ran == [1]


def test_layer2_allows_task_with_explicit_runtime_param():
    middleware = _middleware(mission_runtime=_runtime_dict())
    ran: list = []

    async def handler(request):  # noqa: ARG001
        ran.append(1)
        return ToolMessage(content="delegated", tool_call_id="tc1")

    result = asyncio.run(
        middleware.awrap_tool_call(_tool_request(name="task"), handler)
    )
    assert result.status == "success"
    assert ran == [1]


def test_layer2_does_not_gate_other_tools():
    """Only `task` delegates to a worker/subagent — other tools run
    exactly as before, with or without a runtime."""
    middleware = _middleware()
    ran: list = []

    def handler(request):  # noqa: ARG001
        ran.append(1)
        return ToolMessage(content="ok", tool_call_id="tc1")

    result = middleware.wrap_tool_call(_tool_request(name="lark_reply_message"), handler)
    assert result.status == "success"
    assert ran == [1]


def test_layer2_denial_consumes_no_budget_slot():
    """A denied `task` must not reserve a call-cap slot (the gate sits
    before the reservation)."""
    middleware = _middleware(
        tool_budget_tools=frozenset({"task"}),
        tool_budget_max_calls={"task": 1},
        tool_budget_max_result_tokens=0,
    )
    def must_not_run(request):  # noqa: ARG001
        raise AssertionError("must not run")

    middleware.wrap_tool_call(_tool_request(name="task"), must_not_run)
    assert middleware.shared_counters.tool_budget_calls.get("task", 0) == 0


def test_layer2_for_subagent_inherits_runtime():
    parent = _middleware(mission_runtime=_runtime_dict())
    sub = HookMiddleware.for_subagent(parent)
    assert mission_runtime_determined(sub.mission_runtime) is True
    ran: list = []

    def handler(request):  # noqa: ARG001
        ran.append(1)
        return ToolMessage(content="ok", tool_call_id="tc1")

    assert sub.wrap_tool_call(_tool_request(name="task"), handler).status == "success"
    assert ran == [1]

    parentless = _middleware()
    sub2 = HookMiddleware.for_subagent(parentless)
    assert mission_runtime_determined(sub2.mission_runtime) is False
    assert (
        sub2.wrap_tool_call(
            _tool_request(name="task"),
            lambda request: (_ for _ in ()).throw(AssertionError("must not run")),
        ).status
        == "error"
    )


# --- §C3: compile worker lazy ---


def test_lazy_worker_builds_once_and_never_raises(monkeypatch):
    """The holder builds at most once per run and a build failure is a
    cached (None, note), never a raise."""
    import runtime.mission_graph as mission_graph

    calls: list = []

    async def fake_build(mission, state, context, hook_middleware, registry):
        calls.append(1)
        return ({"name": "lark-worker"}, None, None, "Worker 'lark-worker' ready")

    monkeypatch.setattr(mission_graph, "_build_worker_subagent", fake_build)
    holder = mission_graph._LazyWorkerSubagent({}, {}, {}, None, None)
    assert holder.built is False
    first = asyncio.run(holder.resolve())
    second = asyncio.run(holder.resolve())
    assert first == second
    assert first[0]["name"] == "lark-worker"
    assert calls == [1]  # built once, cached
    assert holder.failed is False

    async def boom(mission, state, context, hook_middleware, registry):
        raise RuntimeError("version store down")

    monkeypatch.setattr(mission_graph, "_build_worker_subagent", boom)
    holder2 = mission_graph._LazyWorkerSubagent({}, {}, {}, None, None)
    worker, _backend, _started, note = asyncio.run(holder2.resolve())
    assert worker is None
    assert "version store down" in (note or "")
    assert holder2.failed is True
    asyncio.run(holder2.resolve())  # cached — no second attempt


def test_lazy_worker_no_declaration_is_not_a_failure(monkeypatch):
    import runtime.mission_graph as mission_graph

    async def no_decl(mission, state, context, hook_middleware, registry):
        return None, None, None, None

    monkeypatch.setattr(mission_graph, "_build_worker_subagent", no_decl)
    holder = mission_graph._LazyWorkerSubagent({}, {}, {}, None, None)
    worker, _backend, _started, note = asyncio.run(holder.resolve())
    assert worker is None and note is None
    assert holder.failed is False


# --- §C3 + §C4: flow subgraph — lazy resolve, prompt status, fail-fast ---

from runtime.skills.map_plan import MapBranch, MapNode, SkillMap  # noqa: E402
from runtime.subgraph.flow import ROUTE_TOOL_NAME, derive_flows  # noqa: E402


def _worker_map():
    def node(node_id, *, tools=None, branches=None, terminal=False):
        return MapNode(
            id=node_id,
            goal=node_id,
            tools=tools or [],
            branches=[
                MapBranch(when=b["when"], goto=b["goto"]) for b in (branches or [])
            ],
            terminal=terminal,
        )

    return SkillMap(
        skill_name="test-worker",
        start="route",
        nodes=[
            node(
                "route",
                branches=[
                    {"when": "file work", "goto": "file"},
                    {"when": "plain question", "goto": "plain"},
                ],
            ),
            node("file", tools=["task", "lark_reply_message"], terminal=True),
            node("plain", tools=["lark_reply_message"], terminal=True),
        ],
    )


class _FakeProvider:
    """Lazy-worker stand-in: records resolve calls, returns a worker or None."""

    def __init__(self, worker=None, note=None):
        self.worker = worker
        self.note = note
        self.calls = 0

    async def resolve(self):
        self.calls += 1
        return self.worker, None, None, self.note


def _run_map(map_, flow_id, *, provider=None, executor_calls=None, use_executor=True):
    route_calls = iter([flow_id, "END"])

    def route_invoker(messages, tool_spec, config):  # noqa: ARG001
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "id": "r",
                    "name": ROUTE_TOOL_NAME,
                    "args": {"flow_id": next(route_calls)},
                    "type": "tool_call",
                }
            ],
        )

    def flow_executor(flow, state, messages):  # noqa: ARG001
        if executor_calls is not None:
            executor_calls.append(flow.id)
        return messages + [AIMessage(content=f"ran {flow.id}")]

    compiled = build_flow_subgraph(
        map_,
        tools=[],
        system_prompt="base",
        flow_executor=flow_executor if use_executor else None,
        route_invoker=route_invoker,
        worker_subagent_provider=provider,
    )
    return run_flow_subgraph(
        compiled, {"mission_id": "m", "objective": "o"}, {"message": "hi"}
    )


def test_lazy_no_build_for_flow_without_task():
    provider = _FakeProvider(worker={"name": "lark-worker"}, note="ready")
    executed: list = []
    out = _run_map(_worker_map(), "plain", provider=provider, executor_calls=executed)
    assert provider.calls == 0  # the plain flow never triggers a build
    assert executed == ["plain"]
    assert out["visited_nodes"] == ["plain"]
    assert out["summary"] == "ran plain"


def test_lazy_builds_for_file_flow_and_runs_it():
    worker = {"name": "lark-worker", "description": "d", "runnable": object()}
    provider = _FakeProvider(worker=worker, note="Worker 'lark-worker' ready")
    executed: list = []
    out = _run_map(_worker_map(), "file", provider=provider, executor_calls=executed)
    assert provider.calls == 1  # built once, when the file flow ran
    assert executed == ["file"]
    assert out["visited_nodes"] == ["file"]
    assert out["summary"] == "ran file"
    assert not any("Worker unavailable" in e for e in out.get("errors") or [])


def test_worker_absent_fails_fast_without_running_the_flow():
    provider = _FakeProvider(
        worker=None, note="Worker 'agent_lark_worker' has no active AgentVersion"
    )
    executed: list = []
    out = _run_map(_worker_map(), "file", provider=provider, executor_calls=executed)
    assert provider.calls == 1
    assert executed == []  # the flow agent never ran — no blind retry
    assert out["visited_nodes"] == ["file"]
    assert "worker" in out["summary"].lower()
    assert "không khả dụng" in out["summary"]
    assert any("Worker unavailable" in e for e in out.get("errors") or [])
    assert any("no active AgentVersion" in e for e in out.get("errors") or [])


def test_worker_absent_without_any_provider_fails_fast():
    executed: list = []
    out = _run_map(_worker_map(), "file", provider=None, executor_calls=executed)
    assert executed == []
    assert any("Worker unavailable" in e for e in out.get("errors") or [])
    assert "không khả dụng" in out["summary"]


def test_file_flow_prompt_carries_worker_status(monkeypatch):
    """The flow agent's system prompt names the worker state (§C4)."""
    import runtime.subgraph.flow as flow_module

    seen: dict = {}

    class _StubAgent:
        async def ainvoke(self, payload, config=None):  # noqa: ARG002
            messages = payload.get("messages") or []
            return {"messages": list(messages) + [AIMessage(content="done")]}

    def fake_build(*args, **kwargs):
        seen.update(kwargs)
        return _StubAgent()

    monkeypatch.setattr(flow_module, "build_deep_agent", fake_build)
    worker = {"name": "lark-worker", "description": "d", "runnable": object()}
    provider = _FakeProvider(
        worker=worker, note="Worker 'lark-worker' ready (sandbox backend: sbx-1)"
    )
    # No flow_executor: the real flow-agent path runs, so flow_agent
    # builds (and the stub agent answers "done").
    out = _run_map(_worker_map(), "file", provider=provider, use_executor=False)
    prompt = seen.get("system_prompt") or ""
    assert "Worker status:" in prompt
    assert "lark-worker" in prompt
    assert "sandbox backend: sbx-1" in prompt
    assert out["summary"] == "done"


def test_plain_flow_prompt_has_no_worker_status_and_no_subagent(monkeypatch):
    import runtime.subgraph.flow as flow_module

    seen: dict = {}

    class _StubAgent:
        async def ainvoke(self, payload, config=None):  # noqa: ARG002
            messages = payload.get("messages") or []
            return {"messages": list(messages) + [AIMessage(content="done")]}

    def fake_build(*args, **kwargs):
        seen.update(kwargs)
        return _StubAgent()

    monkeypatch.setattr(flow_module, "build_deep_agent", fake_build)
    provider = _FakeProvider(worker={"name": "lark-worker"}, note="ready")
    out = _run_map(_worker_map(), "plain", provider=provider, use_executor=False)
    assert "Worker status:" not in (seen.get("system_prompt") or "")
    assert seen.get("extra_subagents") is None
    assert provider.calls == 0
    assert out["summary"] == "done"


def test_only_the_file_flow_lists_task_in_real_map():
    """Guard: the lazy rule keys on the map — only `file` may trigger
    a worker build in production (same assertion as
    test_lark_file_flow, restated here so this file stands alone)."""
    from runtime.skills import load_skills

    skill_map = {s.name: s for s in load_skills()}["agent-lark"].map
    flows = {f.id: f for f in derive_flows(skill_map)}
    assert "file" in flows
    assert "task" in (flows["file"].tools or [])
    for fid, flow in flows.items():
        if fid != "file":
            assert "task" not in (flow.tools or []), fid
