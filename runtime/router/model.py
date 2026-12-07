"""Model invocation for the router.

The real path builds the model from the mission's pinned AgentVersion
(``settings.model_copy`` — same pattern as ``deep_agent_node``'s
``version_cfg``), with the router's overrides: deterministic
temperature, a short request timeout, no retries, no thinking, and a
256-token output cap. The model is ``router_model_name``: the
mission's ``harness.router.model``, then ``ROUTER_LLM_MODEL``, then the
version's model; without a version the global settings apply. The
provider always comes from the global config (the version does not
pin it).

``RouterDeps.invoke_model`` replaces this whole path in tests: it is
called as ``invoke_model(messages, tool_spec, timeout_seconds)`` and
must return an ``AIMessage`` (tool calls for the decision, or plain
text for the fast-answer draft).
"""

from __future__ import annotations

import asyncio
import inspect
import logging

from langchain_core.messages import AIMessage
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


def resolve_version_model(db, agent_id: str | None) -> tuple[str | None, list[str] | None]:
    """``(model, allowed_tools)`` from the active AgentVersion.

    Best-effort: any failure (or no active version) returns
    ``(None, None)`` and the caller falls back to the global config
    with no tool filtering. This deliberately does NOT use
    ``runtime.mission_graph._resolve_agent_version`` — that helper
    opens its own DB session and computes the manifest drift (advisory
    for executions); the router already holds the request's session
    and needs neither.
    """
    if db is None or not agent_id:
        return None, None
    try:
        from app.services import agent_version_service

        version = agent_version_service.get_active_version(db, agent_id)
    except Exception as exc:  # noqa: BLE001 — versioning never breaks routing
        logger.debug("Router: agent version resolve failed: %s", exc)
        return None, None
    if version is None:
        return None, None
    return version.model, list(version.allowed_tools or [])


async def aresolve_version_model(
    db, agent_id: str | None
) -> tuple[str | None, list[str] | None]:
    """Async twin of :func:`resolve_version_model` (Phase E, R4a).

    ``AsyncSession`` (the endpoint's session) goes straight to the
    async repo; a sync ``Session`` (the flush task's session, via the
    sync wrapper) goes through the sync wrapper in a threadpool —
    the wrapper blocks on the shim's dedicated loop and must never
    run on the event loop thread. Same best-effort contract: any
    failure returns ``(None, None)``.
    """
    if db is None or not agent_id:
        return None, None
    try:
        from app.services import agent_version_service

        if isinstance(db, AsyncSession):
            version = await agent_version_service.get_active_version_async(
                db, agent_id
            )
        else:
            version = await asyncio.to_thread(
                agent_version_service.get_active_version, db, agent_id
            )
    except Exception as exc:  # noqa: BLE001 — versioning never breaks routing
        logger.debug("Router: agent version resolve failed: %s", exc)
        return None, None
    if version is None:
        return None, None
    return version.model, list(version.allowed_tools or [])



def router_model_name(state: dict, version_model: str | None) -> str:
    """Model for this request.

    Order: mission ``harness.router.model`` > ``settings.router_llm_model``
    (env ROUTER_LLM_MODEL) > the agent version's pin > ``settings.llm_model``.
    The router is a short classification call, so it may run on a
    smaller, faster model than the deep agent; the deep agent's model
    (version pin / LLM_MODEL) is never changed by this.
    """
    from app.config import settings

    router_config = state.get("router_config")
    override = getattr(router_config, "model", None) if router_config else None
    if override:
        return override
    global_router_model = (settings.router_llm_model or "").strip()
    if global_router_model:
        return global_router_model
    if version_model:
        return version_model
    return settings.llm_model


def router_trace_config(state: dict) -> dict:
    """LangSmith run config tagging a router call to its conversation.

    The router runs before any execution exists, so there is no
    execution_id yet — the session_id + mission_id are what link the
    trace to the conversation. The endpoint log line (fast_router)
    carries the execution_id once the execution is created. Tags
    reuse ``runtime.tracing.build_run_tags`` so the router trace is
    searchable the same way as an execution trace.
    """
    from runtime.tracing import build_run_tags

    mission_id = state.get("mission_id") or ""
    session_id = state.get("session_id") or ""
    agent_id = (state.get("mission") or {}).get("agent_id")
    return {
        "metadata": {
            "component": "router",
            "mission_id": mission_id,
            "session_id": session_id,
            **({"agent_id": agent_id} if agent_id else {}),
        },
        "tags": ["router", *build_run_tags(mission_id, agent_id, session_id)],
    }


def invoke_router_model(
    deps,
    state: dict,
    messages: list,
    tool_spec: dict | None,
    timeout_seconds: float,
) -> AIMessage:
    """One model call, real or stubbed (``deps.invoke_model``)."""
    if deps is not None and getattr(deps, "invoke_model", None) is not None:
        return deps.invoke_model(messages, tool_spec, timeout_seconds)
    from app.config import settings
    from runtime.llm_factory import build_chat_model
    from runtime.router.prompt import DECISION_TOOL_NAME, message_text

    mission = state.get("mission") or {}
    version_model, _ = resolve_version_model(
        deps.db if deps is not None else None, mission.get("agent_id")
    )
    cfg = settings.model_copy(
        update={
            "llm_model": router_model_name(state, version_model),
            "llm_temperature": 0.0,
            "llm_request_timeout_seconds": max(1, int(timeout_seconds)),
            "llm_request_max_retries": 0,
            "llm_enable_thinking": False,
        }
    )
    model = build_chat_model(cfg, max_tokens=256, role="router")
    if tool_spec is not None:
        model = model.bind_tools([tool_spec], tool_choice=DECISION_TOOL_NAME)
    reply = model.invoke(messages, config=router_trace_config(state))
    if not isinstance(reply, AIMessage):
        return AIMessage(content=message_text(reply))
    return reply


async def ainvoke_router_model(
    deps,
    state: dict,
    messages: list,
    tool_spec: dict | None,
    timeout_seconds: float,
) -> AIMessage:
    """Async twin of :func:`invoke_router_model` (Phase E, R2a).

    A stubbed ``deps.invoke_model`` is called as-is (sync fakes run
    inline — they are pure; an async stub is awaited). The real path
    awaits ``model.ainvoke`` instead of the sync ``model.invoke``,
    so the HTTP call never blocks the event loop. Same config
    (deterministic, no retries, no thinking, 256-token cap).
    """
    if deps is not None and getattr(deps, "invoke_model", None) is not None:
        result = deps.invoke_model(messages, tool_spec, timeout_seconds)
        if inspect.isawaitable(result):
            result = await result
        return result
    from app.config import settings
    from runtime.llm_factory import build_chat_model
    from runtime.router.prompt import DECISION_TOOL_NAME, message_text

    mission = state.get("mission") or {}
    version_model, _ = await aresolve_version_model(
        deps.db if deps is not None else None, mission.get("agent_id")
    )
    cfg = settings.model_copy(
        update={
            "llm_model": router_model_name(state, version_model),
            "llm_temperature": 0.0,
            "llm_request_timeout_seconds": max(1, int(timeout_seconds)),
            "llm_request_max_retries": 0,
            "llm_enable_thinking": False,
        }
    )
    model = build_chat_model(cfg, max_tokens=256, role="router")
    if tool_spec is not None:
        model = model.bind_tools([tool_spec], tool_choice=DECISION_TOOL_NAME)
    reply = await model.ainvoke(messages, config=router_trace_config(state))
    if not isinstance(reply, AIMessage):
        return AIMessage(content=message_text(reply))
    return reply
