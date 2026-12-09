"""Model invocation for the router."""

from __future__ import annotations

import asyncio
import inspect
import logging

from langchain_core.messages import AIMessage
from sqlalchemy.ext.asyncio import AsyncSession

logger = logging.getLogger(__name__)


def resolve_version_model(db, agent_id: str | None) -> tuple[str | None, list[str] | None]:
    """``(model, allowed_tools)`` from the active AgentVersion."""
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
    """Async twin of :func:`resolve_version_model` (Phase E, R4a)."""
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
    """Model for this request."""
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
    """LangSmith run config tagging a router call to its conversation."""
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
    """Async twin of :func:`invoke_router_model` (Phase E, R2a)."""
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
