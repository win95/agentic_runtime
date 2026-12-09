"""Understand node: validate → structural rules → fast-model classification.

Steps 1 and 2 are pure (no LLM): input validation, then the structural
rules — a scheduled ``mode`` that maps to a flow, and the pending cap.
Neither reads the user's words — except for one narrow, form-determined
exception: a message that is nothing but a greeting (``_is_bare_greeting``)
is answered from the canned ``greeting`` reply with no model call.
That exception is tran's decision of 2026-12-08 (E1/C1), overriding
AR-19 (PR #15) for bare greetings only; it is NOT keyword routing for
tasks. Every other turn goes to step 3: one classification call on the
router's fast model (``router.model`` / ROUTER_LLM_MODEL) — +1 reprompt
only when the decision fails to parse. When the model gives no usable
decision (error, timeout, invalid output, or no time left), the
two-tier fail-open (D1, mission_runtime phase 1) applies: mission
already determined by the rules (mode/binding/flush) → the configured
``router.fallback_decision``; mission not determined → ``clarify``,
never execute (a configured ``hold`` fallback still holds).

The node resolves, in order: the agent version (``allowed_tools`` for
catalog filtering), the skill-driven catalog, the session history, and
the pending turns — each best-effort (a failure degrades to an empty
catalog / history / pending list with a warning, never to a dropped
turn).

Flush mode (``state["flush"]``) short-circuits straight to ``execute``:
the decision was already made when the turn was held.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import unicodedata

from langchain_core.messages import HumanMessage
from sqlalchemy.ext.asyncio import AsyncSession

from runtime.context_budget import estimate_tokens
from runtime.router.catalog import (
    build_router_catalog,
    catalog_skill_for_flow,
)
from runtime.router.model import (
    ainvoke_router_model,
    aresolve_version_model,
    invoke_router_model,
    resolve_version_model,
)
from runtime.router.pending import read_turns
from runtime.router.prompt import (
    ROUTER_REPROMPT,
    build_router_instruction,
    message_text,
    parse_router_decision,
    select_decision_tool_spec,
)
from runtime.router.resolve_mission import resolve_mission_by_rules
from runtime.router_budget import ROUTE_TIMEOUT_SECONDS_MAX
from runtime.security import sanitize_input_value, validate_execution_input_data

logger = logging.getLogger(__name__)

LONG_MESSAGE_REPLY = (
    "Tin nhắn của bạn dài quá 500 ký tự — bạn tách thành vài tin ngắn giúp tôi nhé."
)

# Wall-clock bound for the understand/draft nodes. This is the
# harness cap (6s = the 7s frame minus 1s margin, C2 2026-12-08):
# the deadline must not equal the frame timeout, or a legal
# route_timeout_seconds is clipped and the node can overrun the
# frame (the previous 7.0 value was the frame budget itself, margin
# 0). The mission timeout is applied separately via min().
_ROUTER_DEADLINE_SECONDS = ROUTE_TIMEOUT_SECONDS_MAX
# A model call's wall-clock is longer than its HTTP timeout: the
# factory floors ``llm_request_timeout_seconds`` at 1s
# (``max(1, int(timeout))`` in ``invoke_router_model``), and the
# model build (version resolve + client construction) runs before
# the HTTP timeout starts counting. So a call is only attempted
# when the time left covers the 1s floor plus this margin — a
# reprompt with 0.6s left used to start a 1s call and land ~0.5s
# past the deadline (round-2 #3).
_SAFETY_MARGIN_SECONDS = 0.5
_MIN_CALL_SECONDS = 1.0


def _skill_list_lines(catalog: dict) -> str:
    lines = []
    for skill in catalog.get("skills") or []:
        lines.append(f"- {skill['name']}: {skill['description']}")
    for skill in catalog.get("unmapped_skills") or []:
        lines.append(f"- {skill['name']}: {skill['description']}")
    return "\n".join(lines)


def _expand_canned_reply(reply: str, catalog: dict) -> str:
    """Expand the ``{skill_list}`` placeholder in a canned reply."""
    if "{skill_list}" in reply:
        return reply.replace("{skill_list}", _skill_list_lines(catalog))
    return reply


def _normalize_greeting_text(text: str) -> str:
    """Lowercase, de-accented, punctuation-free form of ``text``.

    Vietnamese diacritics are stripped (``chào`` → ``chao``,
    ``đ`` → ``d``) so ``Chào!``, ``CHAO`` and ``chào`` all match the
    same entry. Punctuation and extra whitespace are dropped.
    """
    lowered = (text or "").strip().lower()
    decomposed = unicodedata.normalize("NFD", lowered)
    stripped = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    stripped = stripped.replace("đ", "d")
    stripped = re.sub(r"[^a-z0-9\s]", " ", stripped)
    return re.sub(r"\s+", " ", stripped).strip()


# Bare greetings, in normalized form (see ``_normalize_greeting_text``).
# Deliberately small: a greeting is form-determined only when the
# whole message is one of these. Anything longer — a greeting plus a
# question, a name, or any other word — is NOT in this set and still
# goes to the model.
_BARE_GREETINGS = frozenset(
    {
        "chao",
        "xin chao",
        "chao ban",
        "chao buoi sang",
        "chao buoi chieu",
        "chao buoi toi",
        "hi",
        "hello",
        "hey",
        "alo",
        "good morning",
        "good afternoon",
        "good evening",
    }
)


def _is_bare_greeting(text: str) -> bool:
    """True when the whole message is a lone greeting — nothing else.

    A trailing ``bot`` only addresses the bot (``"chào bot"``) and is
    not a request, so it is stripped before matching. A greeting plus
    a real question (``"chào bạn, task nào quá hạn?"``) normalizes to
    a longer string that is not in ``_BARE_GREETINGS`` and returns
    False — the turn goes to the model.
    """
    normalized = _normalize_greeting_text(text)
    if normalized.endswith(" bot"):
        normalized = normalized[: -len(" bot")].strip()
    return normalized in _BARE_GREETINGS


def apply_rules(state: dict, catalog: dict, pending_turns: list[dict]) -> dict | None:
    """Structural rules (§4.2). Returns a decision update, or None.

    Only signals that are not the user's words: the scheduled ``mode``
    (R2, mapped through the skill map) and the pending cap (R6).
    Validation (R1) already ran in the node. Everything else is the
    fast model's call — except a bare greeting (see ``_is_bare_greeting``),
    tran's 2026-12-08 decision (E1/C1) overriding AR-19 for that one
    form-determined case only: it answers from the canned ``greeting``
    reply with no model call and no execution.
    """
    config = state["router_config"]
    mode = state.get("mode")
    if mode and mode in (catalog.get("mode_map") or {}):
        flow_id = catalog["mode_map"][mode]
        return {
            "decision": "execute",
            "flow_id": flow_id,
            "skill_name": catalog_skill_for_flow(catalog, flow_id),
            "intent": f"scheduled mode {mode}",
            "missing_info": [],
        }
    pending_chars = sum(len(str(t.get("text") or "")) for t in pending_turns)
    if (
        len(pending_turns) >= config.max_pending_turns
        or pending_chars >= config.max_pending_chars
    ):
        last_flow = (pending_turns[-1].get("flow_id") if pending_turns else None) or None
        return {
            "decision": "execute",
            "flow_id": last_flow,
            "skill_name": catalog_skill_for_flow(catalog, last_flow)
            if last_flow
            else None,
            "intent": "pending cap reached — forced flush",
            "missing_info": [],
        }
    # Bare greeting (E1/C1, tran 2026-12-08 — overrides AR-19 for this
    # one form-determined case only): answer from the canned `greeting`
    # reply, no model call, no execution. Runs after the structural
    # rules above, so a scheduled mode / forced flush still wins. When
    # the mission has no `greeting` canned reply, fall through to the
    # model instead of inventing a reply.
    greeting = (config.canned_replies or {}).get("greeting")
    if greeting and _is_bare_greeting(state.get("message_text") or ""):
        return {
            "decision": "fast_answer",
            "flow_id": None,
            "skill_name": None,
            "reply": _expand_canned_reply(greeting, catalog),
            "intent": "bare greeting (rules)",
            "missing_info": [],
        }
    return None


def _fallback(config, intent: str) -> dict:
    """The configured decision when the model gives no usable answer."""
    return {
        "decision": config.fallback_decision,
        "flow_id": None,
        "skill_name": None,
        "intent": intent,
        "missing_info": [],
        "fallback": "model_unavailable",
    }


def _fallback_or_clarify(
    config, intent: str, mission_resolved: bool, errors: list[str]
) -> dict:
    """Two-tier fail-open (D1, mission_runtime phase 1).

    (b) Mission already determined (rules: mode/binding/flush) but the
    model gave no usable decision → the configured
    ``fallback_decision`` applies, as before (execute by default).
    (a) Mission NOT determined → fail-open to ``clarify``, never to
    execute — an undetermined turn must not become a worker execution.
    The one exception is a configured ``fallback_decision == "hold"``:
    holding is also a sanctioned F1 outcome ("hold when the next turn
    may clarify"), so it applies in both tiers.
    """
    if mission_resolved or config.fallback_decision == "hold":
        return {**_fallback(config, intent), "errors": errors}
    return {
        "decision": "clarify",
        "flow_id": None,
        "skill_name": None,
        "intent": intent,
        "missing_info": ["mission"],
        "reply": (
            "Tôi chưa rõ việc này thuộc phần nào — bạn mô tả thêm giúp "
            "tôi việc bạn cần làm là gì nhé."
        ),
        "fallback": "mission_undetermined",
        "errors": errors,
    }


def _load_history(deps, state: dict) -> tuple[dict, str]:
    """Session history + rendered block (best-effort)."""
    empty: dict = {"turns": [], "omitted": 0, "total_prior": 0, "prior_actions": []}
    if deps is None or getattr(deps, "db", None) is None:
        return empty, ""
    try:
        from app.services import session_service
        from runtime.session_history import render_session_history

        history = session_service.load_session_history(
            deps.db,
            state["session_id"],
            exclude_execution_id="",
            user_id=state.get("user_id"),
            # C13: the load-time cap honours this mission's agent
            # limits instead of the global 2,048 tokens.
            agent_id=(state.get("mission") or {}).get("agent_id"),
        )
        block = render_session_history(
            history.get("turns") or [],
            omitted=history.get("omitted") or 0,
            session_id=state["session_id"],
        )
        return history, block
    except Exception as exc:  # noqa: BLE001 — history is advisory
        logger.warning("Router: session history load failed: %s", exc)
        return empty, ""


async def _load_history_async(deps, state: dict) -> tuple[dict, str]:
    """Async twin of :func:`_load_history` (Phase E, R4a/R9a).

    ``AsyncSession`` (endpoint) goes straight to the async repo; a
    sync ``Session`` (flush task, via the sync wrapper) goes through
    the sync wrapper in a threadpool — the wrapper blocks on the
    shim's dedicated loop and must never run on the event loop
    thread. Same best-effort contract.
    """
    empty: dict = {"turns": [], "omitted": 0, "total_prior": 0, "prior_actions": []}
    if deps is None or getattr(deps, "db", None) is None:
        return empty, ""
    try:
        from app.services import session_service
        from runtime.session_history import render_session_history

        db = deps.db
        if isinstance(db, AsyncSession):
            history = await session_service.load_session_history_async(
                db,
                state["session_id"],
                exclude_execution_id="",
                user_id=state.get("user_id"),
                # C13: the load-time cap honours this mission's agent
                # limits instead of the global 2,048 tokens.
                agent_id=(state.get("mission") or {}).get("agent_id"),
            )
        else:
            history = await asyncio.to_thread(
                session_service.load_session_history,
                db,
                state["session_id"],
                exclude_execution_id="",
                user_id=state.get("user_id"),
                agent_id=(state.get("mission") or {}).get("agent_id"),
            )
        block = render_session_history(
            history.get("turns") or [],
            omitted=history.get("omitted") or 0,
            session_id=state["session_id"],
        )
        return history, block
    except Exception as exc:  # noqa: BLE001 — history is advisory
        logger.warning("Router: session history load failed: %s", exc)
        return empty, ""


def _load_pending(deps, state: dict) -> list[dict]:
    if deps is None:
        return []
    try:
        return read_turns(
            state["mission_id"],
            state["session_id"],
            client=getattr(deps, "redis_client", None),
        )
    except Exception as exc:  # noqa: BLE001 — pending is advisory here
        logger.warning("Router: pending read failed (Redis down?): %s", exc)
        return []


async def _load_pending_async(deps, state: dict) -> list[dict]:
    """Async twin of :func:`_load_pending` (Phase E).

    The pending store is a sync Redis client (network I/O), so the
    read runs in a threadpool even though it is usually a fast
    local call — same ``to_thread`` ceiling as the Lark/MinIO SDKs
    (R3a). Same best-effort contract.
    """
    if deps is None:
        return []
    try:
        return await asyncio.to_thread(
            read_turns,
            state["mission_id"],
            state["session_id"],
            client=getattr(deps, "redis_client", None),
        )
    except Exception as exc:  # noqa: BLE001 — pending is advisory here
        logger.warning("Router: pending read failed (Redis down?): %s", exc)
        return []


def _run_agent(
    state: dict,
    deps,
    catalog: dict,
    history_block: str,
    pending_turns: list[dict],
    timeout_seconds: float,
    deadline: float,
    history_turns: list[dict] | None = None,
) -> tuple[dict | None, list[str]]:
    """One classification call (+1 reprompt when the decision is invalid).

    Both calls share one deadline (monotonic): the reprompt only gets
    the time left, never a fresh full timeout, so the node can never
    exceed the frame's 5s budget (3s + 3s = 6s was the old bug).

    The session history goes in whenever there is one: whether the
    turn refers to earlier messages is the model's call, not a
    keyword list's (AR-19). The router renders it compactly from the
    structured turns, within ``router.history_turns`` /
    ``router.history_tokens`` (AR-21).
    """
    config = state["router_config"]
    reply_keys = sorted((config.canned_replies or {}).keys())
    messages = build_router_instruction(
        mission_id=state["mission_id"],
        mission_objective=(state.get("mission") or {}).get("objective") or "",
        catalog=catalog,
        message_text=state.get("message_text") or "",
        chat_id=state.get("chat_id") or "",
        chat_type=state.get("chat_type"),
        history_block=history_block,
        pending_turns=pending_turns,
        max_tokens=config.prompt_tokens,
        reply_keys=reply_keys,
        canned_replies=config.canned_replies,
        history_turns=history_turns,
        history_max_turns=config.history_turns,
        history_max_tokens=config.history_tokens,
    )
    # E3: prompt-token estimate for this call (the classify call in
    # resolve_mission adds its own estimate to the same state key).
    prompt_tokens_est = sum(
        estimate_tokens(getattr(m, "content", "") or "") for m in messages
    )
    tool_spec = select_decision_tool_spec(
        reply_keys, [flow["id"] for flow in catalog.get("flows") or []]
    )
    try:
        reply = invoke_router_model(deps, state, messages, tool_spec, timeout_seconds)
    except Exception as exc:  # noqa: BLE001 — agent failure fails open
        logger.warning("Router: agent call failed: %s", exc)
        return None, [f"agent call failed: {exc}"], prompt_tokens_est
    decision, reasons = parse_router_decision(
        reply, catalog, reply_text=message_text(reply), reply_keys=reply_keys
    )
    if decision is not None:
        return decision, [], prompt_tokens_est
    # Recompute the remaining time right here, at reprompt time —
    # the value from before the first call is stale by the call's own
    # duration — then subtract the safety margin (model build + the
    # factory's 1s timeout floor). A reprompt that cannot fit inside
    # the deadline is skipped, never started.
    remaining = deadline - time.monotonic() - _SAFETY_MARGIN_SECONDS
    if remaining < _MIN_CALL_SECONDS:
        return None, reasons + ["reprompt skipped: deadline reached"], prompt_tokens_est
    try:
        reprompt_messages = list(messages) + [HumanMessage(content=ROUTER_REPROMPT)]
        reply = invoke_router_model(
            deps, state, reprompt_messages, tool_spec,
            min(timeout_seconds, remaining),
        )
    except Exception as exc:  # noqa: BLE001 — agent failure fails open
        logger.warning("Router: agent reprompt call failed: %s", exc)
        return None, reasons + [f"agent reprompt failed: {exc}"], prompt_tokens_est
    decision, reasons2 = parse_router_decision(
        reply, catalog, reply_text=message_text(reply), reply_keys=reply_keys
    )
    return decision, reasons + reasons2, prompt_tokens_est


async def _run_agent_async(
    state: dict,
    deps,
    catalog: dict,
    history_block: str,
    pending_turns: list[dict],
    timeout_seconds: float,
    deadline: float,
    history_turns: list[dict] | None = None,
) -> tuple[dict | None, list[str]]:
    """Async twin of :func:`_run_agent` (Phase E).

    Same single call + 1 reprompt sharing one deadline; only the
    model call awaits :func:`runtime.router.model.ainvoke_router_model`.
    """
    config = state["router_config"]
    reply_keys = sorted((config.canned_replies or {}).keys())
    messages = build_router_instruction(
        mission_id=state["mission_id"],
        mission_objective=(state.get("mission") or {}).get("objective") or "",
        catalog=catalog,
        message_text=state.get("message_text") or "",
        chat_id=state.get("chat_id") or "",
        chat_type=state.get("chat_type"),
        history_block=history_block,
        pending_turns=pending_turns,
        max_tokens=config.prompt_tokens,
        reply_keys=reply_keys,
        canned_replies=config.canned_replies,
        history_turns=history_turns,
        history_max_turns=config.history_turns,
        history_max_tokens=config.history_tokens,
    )
    # E3: prompt-token estimate for this call (see _run_agent).
    prompt_tokens_est = sum(
        estimate_tokens(getattr(m, "content", "") or "") for m in messages
    )
    tool_spec = select_decision_tool_spec(
        reply_keys, [flow["id"] for flow in catalog.get("flows") or []]
    )
    try:
        reply = await ainvoke_router_model(
            deps, state, messages, tool_spec, timeout_seconds
        )
    except Exception as exc:  # noqa: BLE001 — agent failure fails open
        logger.warning("Router: agent call failed: %s", exc)
        return None, [f"agent call failed: {exc}"], prompt_tokens_est
    decision, reasons = parse_router_decision(
        reply, catalog, reply_text=message_text(reply), reply_keys=reply_keys
    )
    if decision is not None:
        return decision, [], prompt_tokens_est
    remaining = deadline - time.monotonic() - _SAFETY_MARGIN_SECONDS
    if remaining < _MIN_CALL_SECONDS:
        return None, reasons + ["reprompt skipped: deadline reached"], prompt_tokens_est
    try:
        reprompt_messages = list(messages) + [HumanMessage(content=ROUTER_REPROMPT)]
        reply = await ainvoke_router_model(
            deps, state, reprompt_messages, tool_spec,
            min(timeout_seconds, remaining),
        )
    except Exception as exc:  # noqa: BLE001 — agent failure fails open
        logger.warning("Router: agent reprompt call failed: %s", exc)
        return None, reasons + [f"agent reprompt failed: {exc}"], prompt_tokens_est
    decision, reasons2 = parse_router_decision(
        reply, catalog, reply_text=message_text(reply), reply_keys=reply_keys
    )
    return decision, reasons + reasons2, prompt_tokens_est


def understand_node(state: dict, deps) -> dict:
    """Validate → rules → agent. Returns a partial state update."""
    started_at = state.get("started_at") or time.monotonic()
    errors = list(state.get("errors") or [])
    base: dict = {"started_at": started_at}

    if state.get("flush"):
        # Decision already made when the turn was held — no re-validation,
        # no rules, no agent call. The flow hint is the last held turn's.
        # The catalog IS built here: execute needs it for the
        # router_flow executability check (a flush without it would
        # silently drop the hint).
        pending = _load_pending(deps, state)
        last_flow = (pending[-1].get("flow_id") if pending else None) or None
        mission = state.get("mission") or {}
        _, allowed_tools = resolve_version_model(
            deps.db if deps is not None else None, mission.get("agent_id")
        )
        try:
            catalog = build_router_catalog(mission, {}, allowed_tools)
        except Exception as exc:  # noqa: BLE001 — degraded catalog, hint dropped
            logger.warning("Router: catalog build failed at flush: %s", exc)
            catalog = {
                "skills": [],
                "flows": [],
                "unmapped_skills": [],
                "mode_map": {},
                "primary_skill": None,
            }
        return {
            **base,
            "decision": "execute",
            "flow_id": last_flow,
            "skill_name": None,
            "intent": "flush held turns",
            "missing_info": [],
            "pending_turns": pending,
            "catalog": catalog,
            "agent_used": False,
            # Flush: the decision was already made when the turn was
            # held — the mission is determined (tier (b), D1).
            "mission_resolved": True,
            "mission_source": "flush",
            "router_prompt_tokens_est": 0,
        }

    mission = state.get("mission") or {}
    config = state["router_config"]
    text = state.get("message_text") or ""
    chat_id = state.get("chat_id") or ""

    # Resolve the agent version once: model pin + allowed_tools for the catalog.
    _, allowed_tools = resolve_version_model(
        deps.db if deps is not None else None, mission.get("agent_id")
    )
    try:
        catalog = build_router_catalog(
            mission,
            {"message": text, "chat_id": chat_id},
            allowed_tools,
            mode_pattern=config.mode_pattern,
        )
    except Exception as exc:  # noqa: BLE001 — degraded catalog, rules still run
        logger.warning("Router: catalog build failed: %s", exc)
        catalog = {
            "skills": [],
            "flows": [],
            "unmapped_skills": [],
            "mode_map": {},
            "primary_skill": None,
        }
    history, history_block = _load_history(deps, state)
    pending_turns = _load_pending(deps, state)
    base.update(
        {
            "catalog": catalog,
            "history": history,
            "history_block": history_block,
            "pending_turns": pending_turns,
        }
    )

    # Mission rules (D3, phase 1): form-determined resolution — mode,
    # binding, card action — before the model call, so the two-tier
    # fail-open below knows which tier applies. Needs deps for the
    # binding lookup; with no deps it is skipped (rules still run).
    ruled_mission = (
        resolve_mission_by_rules({**state, **base}, deps)
        if deps is not None
        else None
    )
    base.update(
        {
            "mission_resolved": bool(ruled_mission),
            "mission_source": (ruled_mission or {}).get("source"),
            "router_prompt_tokens_est": 0,
        }
    )

    # 1. Validate (Layer-1, same function create_execution uses).
    clean = sanitize_input_value({"message": text, "chat_id": chat_id})
    problems = validate_execution_input_data(mission, clean)
    if problems:
        if any(
            "too long" in problem and "'message'" in problem for problem in problems
        ):
            reply = LONG_MESSAGE_REPLY
        else:
            reply = "Tôi chưa xử lý được tin này: " + "; ".join(problems)
        return {
            **base,
            "decision": "fast_answer",
            "reply": reply,
            "intent": "invalid input",
            "missing_info": [],
            "agent_used": False,
        }

    # 2. Rules.
    ruled = apply_rules(state, catalog, pending_turns)
    if ruled is not None:
        return {**base, **ruled, "agent_used": False}

    # 3. Fast-model classification — every remaining turn.
    deadline = started_at + _ROUTER_DEADLINE_SECONDS
    # Same margin as the reprompt: the factory floors the HTTP
    # timeout at 1s and the model build runs before it starts
    # counting, so the first call also needs 1s + margin left.
    timeout = min(
        float(config.route_timeout_seconds),
        deadline - time.monotonic() - _SAFETY_MARGIN_SECONDS,
    )
    if timeout < _MIN_CALL_SECONDS:
        return {
            **base,
            **_fallback_or_clarify(
                config,
                "deadline reached before model call",
                bool(base.get("mission_resolved")),
                errors,
            ),
            "agent_used": False,
        }
    decision, reasons, prompt_tokens_est = _run_agent(
        {**state, **base},
        deps,
        catalog,
        history_block,
        pending_turns,
        timeout,
        deadline,
        history_turns=(history or {}).get("turns") or [],
    )
    if decision is None:
        errors.extend(reasons or ["agent decision invalid"])
        return {
            **base,
            **_fallback_or_clarify(
                config,
                "model decision unusable — fallback",
                bool(base.get("mission_resolved")),
                errors,
            ),
            "agent_used": True,
            "router_prompt_tokens_est": prompt_tokens_est,
        }
    skill_name = decision.get("skill")
    if decision.get("flow_id") and not skill_name:
        skill_name = catalog_skill_for_flow(catalog, decision["flow_id"])
    reply = decision.get("reply") or None
    reply_key = decision.get("reply_key")
    if decision["decision"] == "fast_answer" and reply_key:
        # Canned text from config wins over a drafted reply: the
        # capability list can never promise what the mission lacks.
        reply = _expand_canned_reply(config.canned_replies[reply_key], catalog)
    return {
        **base,
        "decision": decision["decision"],
        "flow_id": decision.get("flow_id"),
        "skill_name": skill_name,
        "intent": decision.get("intent") or "",
        "missing_info": decision.get("missing_info") or [],
        "reply": reply,
        "agent_used": True,
        "errors": errors,
        "router_prompt_tokens_est": prompt_tokens_est,
    }


async def understand_node_async(state: dict, deps) -> dict:
    """Async twin of :func:`understand_node` (Phase E, R2a).

    Same validate → rules → agent flow. The catalog build reads
    skill files from disk, so it runs in a threadpool; history and
    version resolution go through the async twins (direct async on
    an ``AsyncSession``, ``to_thread`` on a sync ``Session``).
    Validation, rules, prompt building and decision parsing are
    pure — they run inline.
    """
    started_at = state.get("started_at") or time.monotonic()
    errors = list(state.get("errors") or [])
    base: dict = {"started_at": started_at}

    if state.get("flush"):
        pending = await _load_pending_async(deps, state)
        last_flow = (pending[-1].get("flow_id") if pending else None) or None
        mission = state.get("mission") or {}
        _, allowed_tools = await aresolve_version_model(
            deps.db if deps is not None else None, mission.get("agent_id")
        )
        try:
            catalog = await asyncio.to_thread(
                build_router_catalog, mission, {}, allowed_tools
            )
        except Exception as exc:  # noqa: BLE001 — degraded catalog, hint dropped
            logger.warning("Router: catalog build failed at flush: %s", exc)
            catalog = {
                "skills": [],
                "flows": [],
                "unmapped_skills": [],
                "mode_map": {},
                "primary_skill": None,
            }
        return {
            **base,
            "decision": "execute",
            "flow_id": last_flow,
            "skill_name": None,
            "intent": "flush held turns",
            "missing_info": [],
            "pending_turns": pending,
            "catalog": catalog,
            "agent_used": False,
            # Flush: the decision was already made when the turn was
            # held — the mission is determined (tier (b), D1).
            "mission_resolved": True,
            "mission_source": "flush",
            "router_prompt_tokens_est": 0,
        }

    mission = state.get("mission") or {}
    config = state["router_config"]
    text = state.get("message_text") or ""
    chat_id = state.get("chat_id") or ""

    _, allowed_tools = await aresolve_version_model(
        deps.db if deps is not None else None, mission.get("agent_id")
    )
    try:
        catalog = await asyncio.to_thread(
            build_router_catalog,
            mission,
            {"message": text, "chat_id": chat_id},
            allowed_tools,
            mode_pattern=config.mode_pattern,
        )
    except Exception as exc:  # noqa: BLE001 — degraded catalog, rules still run
        logger.warning("Router: catalog build failed: %s", exc)
        catalog = {
            "skills": [],
            "flows": [],
            "unmapped_skills": [],
            "mode_map": {},
            "primary_skill": None,
        }
    history, history_block = await _load_history_async(deps, state)
    pending_turns = await _load_pending_async(deps, state)
    base.update(
        {
            "catalog": catalog,
            "history": history,
            "history_block": history_block,
            "pending_turns": pending_turns,
        }
    )

    # Mission rules (D3, phase 1) — see the sync twin. The binding
    # lookup is sync Redis, so it runs in a threadpool here.
    ruled_mission = (
        await asyncio.to_thread(resolve_mission_by_rules, {**state, **base}, deps)
        if deps is not None
        else None
    )
    base.update(
        {
            "mission_resolved": bool(ruled_mission),
            "mission_source": (ruled_mission or {}).get("source"),
            "router_prompt_tokens_est": 0,
        }
    )

    # 1. Validate (Layer-1, same function create_execution uses).
    clean = sanitize_input_value({"message": text, "chat_id": chat_id})
    problems = validate_execution_input_data(mission, clean)
    if problems:
        if any(
            "too long" in problem and "'message'" in problem for problem in problems
        ):
            reply = LONG_MESSAGE_REPLY
        else:
            reply = "Tôi chưa xử lý được tin này: " + "; ".join(problems)
        return {
            **base,
            "decision": "fast_answer",
            "reply": reply,
            "intent": "invalid input",
            "missing_info": [],
            "agent_used": False,
        }

    # 2. Rules.
    ruled = apply_rules(state, catalog, pending_turns)
    if ruled is not None:
        return {**base, **ruled, "agent_used": False}

    # 3. Fast-model classification — every remaining turn.
    deadline = started_at + _ROUTER_DEADLINE_SECONDS
    timeout = min(
        float(config.route_timeout_seconds),
        deadline - time.monotonic() - _SAFETY_MARGIN_SECONDS,
    )
    if timeout < _MIN_CALL_SECONDS:
        return {
            **base,
            **_fallback_or_clarify(
                config,
                "deadline reached before model call",
                bool(base.get("mission_resolved")),
                errors,
            ),
            "agent_used": False,
        }
    decision, reasons, prompt_tokens_est = await _run_agent_async(
        {**state, **base},
        deps,
        catalog,
        history_block,
        pending_turns,
        timeout,
        deadline,
        history_turns=(history or {}).get("turns") or [],
    )
    if decision is None:
        errors.extend(reasons or ["agent decision invalid"])
        return {
            **base,
            **_fallback_or_clarify(
                config,
                "model decision unusable — fallback",
                bool(base.get("mission_resolved")),
                errors,
            ),
            "agent_used": True,
            "router_prompt_tokens_est": prompt_tokens_est,
        }
    skill_name = decision.get("skill")
    if decision.get("flow_id") and not skill_name:
        skill_name = catalog_skill_for_flow(catalog, decision["flow_id"])
    reply = decision.get("reply") or None
    reply_key = decision.get("reply_key")
    if decision["decision"] == "fast_answer" and reply_key:
        reply = _expand_canned_reply(config.canned_replies[reply_key], catalog)
    return {
        **base,
        "decision": decision["decision"],
        "flow_id": decision.get("flow_id"),
        "skill_name": skill_name,
        "intent": decision.get("intent") or "",
        "missing_info": decision.get("missing_info") or [],
        "reply": reply,
        "agent_used": True,
        "errors": errors,
        "router_prompt_tokens_est": prompt_tokens_est,
    }
