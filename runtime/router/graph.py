"""Fast router graph: ``START → understand → (fast_answer | hold | execute) → END``.

One invoke per request, ending in one of three actions. ``clarify`` is
a decision value that routes into the ``fast_answer`` node (the reply
is a question). The graph is built per request with the request's deps
(DB session, Redis client, model/flush seams) — the same pattern as
``build_flow_subgraph`` (seams as closure params), not a module-level
singleton: a per-request DB session cannot live in a shared graph.
"""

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
from runtime.router.understand import understand_node_async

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
    """Per-request dependencies (all optional — tests stub them).

    ``db``: a session for the router's DB reads/writes — an
    ``AsyncSession`` on the endpoint path (the async nodes use the
    async service impls directly) or a sync ``Session`` on the
    flush-task path (the sync wrapper runs the async graph, and the
    async nodes reach the sync services through ``asyncio.to_thread``).
    ``None`` skips history and version resolution (tests).
    ``redis_client``: broker Redis client (None → built lazily from
    ``CELERY_BROKER_URL``). ``invoke_model``:
    ``(messages, tool_spec, timeout_seconds) -> AIMessage`` (None →
    the real model path). ``schedule_flush``: ``(mission_id,
    session_id, user_id, countdown_seconds) -> None`` (None → Celery
    ``flush_router_pending.apply_async``).
    """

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
    return "execute"


def _route_from_fast_answer(state: dict) -> str:
    # Draft failed → the node switched the decision to execute.
    if state.get("decision") == "execute":
        return "execute"
    return "end"


def build_router_graph(deps: RouterDeps | None = None):
    """Compile the router graph with the request's deps (cheap: no model
    is built here — the model is built lazily inside understand, only
    when the agent path runs).

    Phase E: the nodes are ``async def`` — invoke with ``ainvoke``.
    Sync callers (the flush task) use :func:`invoke_router_graph_sync`.
    The sync node twins (``understand_node`` etc.) stay for direct
    unit tests; the graph itself no longer has a sync ``invoke`` path
    (LangGraph raises ``TypeError`` for async nodes under ``invoke``).
    """
    deps = deps if deps is not None else RouterDeps()

    # NOTE: the nodes must be real ``async def`` functions — a plain
    # ``lambda state: understand_node_async(state, deps)`` returns a
    # coroutine object that LangGraph treats as a sync update and
    # rejects (``InvalidUpdateError: Expected dict, got coroutine``).
    async def _understand(state):
        return await understand_node_async(state, deps)

    async def _fast_answer(state):
        return await fast_answer_node_async(state, deps)

    async def _hold(state):
        return await hold_node_async(state, deps)

    async def _execute(state):
        return await execute_node_async(state, deps)

    graph = StateGraph(RouterState)
    graph.add_node("understand", _understand)
    graph.add_node("fast_answer", _fast_answer)
    graph.add_node("hold", _hold)
    graph.add_node("execute", _execute)
    graph.add_edge(START, "understand")
    graph.add_conditional_edges(
        "understand",
        _route_from_understand,
        {"fast_answer": "fast_answer", "hold": "hold", "execute": "execute"},
    )
    graph.add_conditional_edges(
        "fast_answer",
        _route_from_fast_answer,
        {"end": END, "execute": "execute"},
    )
    graph.add_edge("hold", END)
    graph.add_edge("execute", END)
    return graph.compile()


def invoke_router_graph_sync(compiled, state: dict) -> dict:
    """Sync wrapper over the async router graph (Phase E, R8a).

    For sync callers with no running event loop — the flush Celery
    task. Runs ``ainvoke`` on a fresh loop via ``asyncio.run``; the
    async nodes reach sync services through ``asyncio.to_thread``
    when ``deps.db`` is a sync ``Session``.
    """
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
        "mission": mission,
        "router_config": router_config,
        "started_at": time.monotonic(),
        "errors": [],
        "duplicate_suppressed": False,
    }
