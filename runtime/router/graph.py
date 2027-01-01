"""Fast router graph: ``START → understand → resolve_mission → ... → END``."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Callable

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from runtime.router.nodes import (
    execute_node_async,
    fast_answer_node_async,
    hold_node_async,
)
from runtime.router.resolve_mission import resolve_mission_node_async
from runtime.router.understand import understand_node_async
from runtime.router.write_plan import write_plan_node_async

logger = logging.getLogger(__name__)


class RouterState(TypedDict, total=False):
    # Request (endpoint / flush task fill these in)
    mission_id: str
    channel: str | None
    session_id: str
    user_id: str | None
    message_text: str
    message_id: str | None
    chat_id: str
    chat_type: str | None
    root_id: str | None
    parent_id: str | None
    thread_id: str | None
    mode: str | None
    sender: dict
    flush: bool  # True only when the flush task re-invokes the graph

    # Resolved in understand
    mission: dict  # mission_to_dict
    router_config: Any  # RouterHarness (effective_harness(...).router)
    catalog: dict  # {"skills", "flows", "unmapped_skills", "mode_map", "primary_skill"}
    history: dict  # load_session_history — {"turns", "omitted", "total_prior", "prior_actions"}
    history_block: str
    pending_turns: list[dict]  # held turns, oldest first

    # Decision (understand writes)
    decision: str  # fast_answer | hold | execute | clarify
    flow_id: str | None  # matched flow in the catalog (None = no flow)
    skill_name: str | None  # skill owning the flow (None when flow_id is None)
    intent: str  # one-line reading of the request
    missing_info: list[str]  # key pieces still missing (if any)
    reply: str | None  # reply (config canned reply_key / model draft)

    # Mission resolution (resolve_mission writes; phase 1)
    mission_resolved: bool  # True once the mission runtime is determined
    mission_source: str | None  # mode | binding | card | flush (rules only, F2)
    mission_confidence: float | None  # 1.0 when rules-determined, None when not
    mission_runtime: dict | None  # MissionRuntime.to_dict() (None = not assembled)
    gate_blocked: str | None  # E5 block reason (None = gate passed)
    card_action: dict | None  # card action carrying its mission (future path)

    # Todo plan (write_plan writes; phase 3): the DB runtime row id
    # + its open todos, and the skeleton that was ensured. None when
    # the turn ran without a DB (no persisted plan).
    mission_runtime_id: str | None
    todos: list[dict]  # open todos of this runtime, priority order
    write_plan: dict | None  # {"skeleton": [...], "runtime_id": ...}

    # E3 measurement (understand + resolve_mission accumulate)
    router_prompt_tokens_est: int  # estimated prompt tokens, both model calls

    # Results
    merged_input: dict
    execution_id: str | None
    duplicate_suppressed: bool
    pending_count: int  # pending turns after a hold (response field)
    fallback: str | None  # fail-open reason, for logging
    agent_used: bool
    errors: list[str]  # accumulated like MissionState.errors — errors are state
    started_at: float  # internal ~4s deadline (§4.6)


@dataclass
class RouterDeps:
    """Per-request dependencies (all optional — tests stub them)."""

    db: Any = None
    redis_client: Any = None
    invoke_model: Callable | None = None
    schedule_flush: Callable | None = None


def _route_from_understand(state: dict) -> str:
    decision = state.get("decision")
    if decision in ("fast_answer", "clarify"):
        return "fast_answer"
    if decision == "hold":
        return "hold"
    # execute goes through resolve_mission first (phase 1): the mission
    # must be determined (and the E5 gate passed) before an execution
    # is created.
    return "resolve_mission"


def _route_from_resolve_mission(state: dict) -> str:
    # resolve_mission flips the decision to clarify when the mission is
    # undetermined or the E5 gate blocks the turn.
    if state.get("decision") == "clarify":
        return "fast_answer"
    return "write_plan"


def _route_from_fast_answer(state: dict) -> str:
    # Draft failed → the node switched the decision to execute. That
    # execute still goes through resolve_mission (phase 1): the gate
    # covers every path into an execution, not just understand's.
    if state.get("decision") == "execute":
        return "resolve_mission"
    return "end"


def build_router_graph(deps: RouterDeps | None = None):
    """Compile the router graph with the request's deps (cheap: no model"""
    deps = deps if deps is not None else RouterDeps()

    # NOTE: the nodes must be real ``async def`` functions — a plain
    # ``lambda state: understand_node_async(state, deps)`` returns a
    # coroutine object that LangGraph treats as a sync update and
    # rejects (``InvalidUpdateError: Expected dict, got coroutine``).
    async def _understand(state):
        return await understand_node_async(state, deps)

    async def _resolve_mission(state):
        return await resolve_mission_node_async(state, deps)

    async def _write_plan(state):
        return await write_plan_node_async(state, deps)

    async def _fast_answer(state):
        return await fast_answer_node_async(state, deps)

    async def _hold(state):
        return await hold_node_async(state, deps)

    async def _execute(state):
        return await execute_node_async(state, deps)

    graph = StateGraph(RouterState)
    graph.add_node("understand", _understand)
    graph.add_node("resolve_mission", _resolve_mission)
    graph.add_node("write_plan", _write_plan)
    graph.add_node("fast_answer", _fast_answer)
    graph.add_node("hold", _hold)
    graph.add_node("execute", _execute)
    graph.add_edge(START, "understand")
    graph.add_conditional_edges(
        "understand",
        _route_from_understand,
        {
            "fast_answer": "fast_answer",
            "hold": "hold",
            "resolve_mission": "resolve_mission",
        },
    )
    graph.add_conditional_edges(
        "resolve_mission",
        _route_from_resolve_mission,
        {"fast_answer": "fast_answer", "write_plan": "write_plan"},
    )
    graph.add_edge("write_plan", "execute")
    graph.add_conditional_edges(
        "fast_answer",
        _route_from_fast_answer,
        {"end": END, "resolve_mission": "resolve_mission"},
    )
    graph.add_edge("hold", END)
    graph.add_edge("execute", END)
    return graph.compile()


def invoke_router_graph_sync(compiled, state: dict) -> dict:
    """Sync wrapper over the async router graph (Phase E, R8a)."""
    return asyncio.run(compiled.ainvoke(state))


def initial_state(
    *,
    mission_id: str,
    mission: dict,
    router_config,
    session_id: str,
    message_text: str,
    chat_id: str,
    channel: str | None = None,
    user_id: str | None = None,
    message_id: str | None = None,
    chat_type: str | None = None,
    root_id: str | None = None,
    parent_id: str | None = None,
    thread_id: str | None = None,
    mode: str | None = None,
    sender: dict | None = None,
    flush: bool = False,
    card_action: dict | None = None,
) -> dict:
    """Initial RouterState for one invoke (endpoint or flush task)."""
    return {
        "mission_id": mission_id,
        "channel": channel,
        "session_id": session_id,
        "user_id": user_id,
        "message_text": message_text,
        "message_id": message_id,
        "chat_id": chat_id,
        "chat_type": chat_type,
        "root_id": root_id,
        "parent_id": parent_id,
        "thread_id": thread_id,
        "mode": mode,
        "sender": sender or {},
        "flush": flush,
        "card_action": card_action,
        "mission": mission,
        "router_config": router_config,
        "started_at": time.monotonic(),
        "errors": [],
        "duplicate_suppressed": False,
        "mission_resolved": False,
        "mission_source": None,
        "mission_confidence": None,
        "mission_runtime": None,
        "gate_blocked": None,
        "router_prompt_tokens_est": 0,
    }
