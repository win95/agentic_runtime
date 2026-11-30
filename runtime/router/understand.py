"""Understand node: validate → rules → agent (only when rules are unclear).

Three steps, in order. Steps 1 and 2 are pure (no LLM). Step 3 is at
most one model call (+1 reprompt only when the decision fails to
parse). The node resolves, in order: the agent version (model pin +
``allowed_tools`` for catalog filtering), the skill-driven catalog,
the session history, and the pending turns — each best-effort (a
failure degrades to an empty catalog / history / pending list with a
warning, never to a dropped turn).

Flush mode (``state["flush"]``) short-circuits straight to ``execute``:
the decision was already made when the turn was held.
"""

from __future__ import annotations

import logging
import re
import time

from langchain_core.messages import HumanMessage

from runtime.router.catalog import (
    build_router_catalog,
    catalog_flow_ids,
    catalog_skill_for_flow,
)
from runtime.router.model import invoke_router_model, resolve_version_model
from runtime.router.pending import read_turns
from runtime.router.prompt import (
    ROUTER_REPROMPT,
    build_router_instruction,
    message_text,
    parse_router_decision,
    select_decision_tool_spec,
)
from runtime.security import sanitize_input_value, validate_execution_input_data

logger = logging.getLogger(__name__)

# Common greeting/help patterns (fixed list, documented here — missions
# with their own greeting rule in YAML take precedence, R4 runs first).
GREETING_PATTERNS = [
    (re.compile(r"^(chào|hello|hi|hey)\b", re.IGNORECASE), "greeting"),
    (re.compile(r"^bot (làm được gì|giúp được gì|biết làm gì)", re.IGNORECASE), "help"),
    (re.compile(r"^help$", re.IGNORECASE), "help"),
]

# Words that mark a turn as referring to earlier context (§4.3).
HISTORY_REFERENCE_WORDS = [
    "như đã nói",
    "cái đó",
    "cái này",
    "nó",
    "thêm",
    "nữa",
    "đổi",
    "không phải",
    "ý tôi là",
    "vậy",
    "thế",
]

LONG_MESSAGE_REPLY = (
    "Tin nhắn của bạn dài quá 500 ký tự — bạn tách thành vài tin ngắn giúp tôi nhé."
)

_ROUTER_DEADLINE_SECONDS = 4.0
_MIN_AGENT_SECONDS = 0.5


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[\w]+", (text or "").lower())
        if len(token) >= 2
    }


def _catalog_tokens(catalog: dict) -> set[str]:
    tokens: set[str] = set()
    for skill in catalog.get("skills") or []:
        tokens |= _tokens(skill.get("name") or "")
        tokens |= _tokens(skill.get("description") or "")
        for flow in skill.get("flows") or []:
            tokens |= _tokens(flow.get("when") or "")
            tokens |= _tokens(flow.get("goal") or "")
    return tokens


def _compile_rule(pattern: str):
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error:
        logger.warning("Router: dropping invalid rule pattern %r", pattern)
        return None


def _greeting_reply(kind: str, catalog: dict) -> str:
    if kind == "greeting":
        return "Chào bạn, tôi có thể giúp gì?"
    lines = ["Tôi có thể giúp các việc sau:"]
    for skill in catalog.get("skills") or []:
        lines.append(f"- {skill['name']}: {skill['description']}")
    for skill in catalog.get("unmapped_skills") or []:
        lines.append(f"- {skill['name']}: {skill['description']}")
    lines.append("Bạn thử mô tả việc cần làm nhé.")
    return "\n".join(lines)


def detect_triggers(state: dict, catalog: dict, pending_turns: list[dict]) -> list[str]:
    """Deterministic unclear triggers (§4.3)."""
    triggers: list[str] = []
    text = state.get("message_text") or ""
    if pending_turns:
        triggers.append("pending_continuation")
    lowered = text.lower()
    overlap = bool(_tokens(text) & _catalog_tokens(catalog))
    if any(word in lowered for word in HISTORY_REFERENCE_WORDS) or (
        len(text.split()) < 4 and not overlap
    ):
        triggers.append("history_reference")
    if not overlap:
        triggers.append("semantic_match")
    if not triggers:
        triggers.append("ambiguous")
    return triggers


def apply_rules(state: dict, catalog: dict, pending_turns: list[dict]) -> dict | None:
    """Pure rules (§4.2). Returns a decision update, or None (unclear).

    Order: mode map (R2) → mission execute rules (R3) → mission
    fast_answer rules (R4) → common greeting/help (R5) → pending cap
    (R6). Validation (R1) already ran in the node.
    """
    config = state["router_config"]
    text = state.get("message_text") or ""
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
    for rule in config.rules.execute:
        pattern = _compile_rule(rule.pattern)
        if pattern is not None and pattern.search(text):
            flow_id = rule.flow
            if flow_id is not None and flow_id not in catalog_flow_ids(catalog):
                logger.warning(
                    "Router: mission execute rule %r names unknown flow %r; "
                    "keeping execute, dropping the hint",
                    rule.pattern,
                    flow_id,
                )
                flow_id = None
            return {
                "decision": "execute",
                "flow_id": flow_id,
                "skill_name": catalog_skill_for_flow(catalog, flow_id)
                if flow_id
                else None,
                "intent": f"mission rule {rule.pattern!r}",
                "missing_info": [],
            }
    for rule in config.rules.fast_answer:
        pattern = _compile_rule(rule.pattern)
        if pattern is not None and pattern.search(text):
            return {
                "decision": "fast_answer",
                "reply": rule.reply or "",
                "intent": f"mission rule {rule.pattern!r}",
                "missing_info": [],
            }
    for pattern, kind in GREETING_PATTERNS:
        if pattern.search(text):
            return {
                "decision": "fast_answer",
                "reply": _greeting_reply(kind, catalog),
                "intent": f"common {kind}",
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
    return None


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


def _run_agent(
    state: dict,
    deps,
    catalog: dict,
    history_block: str,
    pending_turns: list[dict],
    timeout_seconds: float,
) -> tuple[dict | None, list[str]]:
    """One routing-agent call (+1 reprompt when the decision is invalid)."""
    config = state["router_config"]
    need_history = bool(pending_turns) or any(
        trigger in ("history_reference", "pending_continuation")
        for trigger in state.get("trigger") or []
    )
    messages = build_router_instruction(
        mission_id=state["mission_id"],
        mission_objective=(state.get("mission") or {}).get("objective") or "",
        catalog=catalog,
        message_text=state.get("message_text") or "",
        chat_id=state.get("chat_id") or "",
        chat_type=state.get("chat_type"),
        history_block=history_block if need_history else "",
        pending_turns=pending_turns,
        max_tokens=config.prompt_tokens,
    )
    tool_spec = select_decision_tool_spec()
    try:
        reply = invoke_router_model(deps, state, messages, tool_spec, timeout_seconds)
    except Exception as exc:  # noqa: BLE001 — agent failure fails open
        logger.warning("Router: agent call failed: %s", exc)
        return None, [f"agent call failed: {exc}"]
    decision, reasons = parse_router_decision(
        reply, catalog, reply_text=message_text(reply)
    )
    if decision is not None:
        return decision, []
    try:
        reprompt_messages = list(messages) + [HumanMessage(content=ROUTER_REPROMPT)]
        reply = invoke_router_model(
            deps, state, reprompt_messages, tool_spec, timeout_seconds
        )
    except Exception as exc:  # noqa: BLE001 — agent failure fails open
        logger.warning("Router: agent reprompt call failed: %s", exc)
        return None, reasons + [f"agent reprompt failed: {exc}"]
    decision, reasons2 = parse_router_decision(
        reply, catalog, reply_text=message_text(reply)
    )
    return decision, reasons + reasons2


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
            "trigger": [],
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
            mission, {"message": text, "chat_id": chat_id}, allowed_tools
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
            "trigger": [],
        }

    # 2. Rules.
    ruled = apply_rules(state, catalog, pending_turns)
    if ruled is not None:
        return {**base, **ruled, "agent_used": False, "trigger": []}

    # 3. Agent — only when a trigger it is enabled for fired.
    triggers = detect_triggers(state, catalog, pending_turns)
    base["trigger"] = triggers
    agent_when = set(config.agent_when or [])
    if not (set(triggers) & agent_when):
        return {
            **base,
            "decision": "execute",
            "flow_id": None,
            "skill_name": None,
            "intent": "unclear, agent not enabled for triggers",
            "missing_info": [],
            "agent_used": False,
        }
    elapsed = time.monotonic() - started_at
    timeout = min(float(config.route_timeout_seconds), _ROUTER_DEADLINE_SECONDS - elapsed)
    if timeout < _MIN_AGENT_SECONDS:
        return {
            **base,
            "decision": "execute",
            "flow_id": None,
            "skill_name": None,
            "intent": "deadline reached before agent call",
            "missing_info": [],
            "agent_used": False,
        }
    decision, reasons = _run_agent(
        {**state, **base},
        deps,
        catalog,
        history_block,
        pending_turns,
        timeout,
    )
    if decision is None:
        errors.extend(reasons or ["agent decision invalid"])
        return {
            **base,
            "decision": "execute",
            "flow_id": None,
            "skill_name": None,
            "intent": "agent decision invalid — fail-open",
            "missing_info": [],
            "agent_used": True,
            "errors": errors,
        }
    skill_name = decision.get("skill")
    if decision.get("flow_id") and not skill_name:
        skill_name = catalog_skill_for_flow(catalog, decision["flow_id"])
    return {
        **base,
        "decision": decision["decision"],
        "flow_id": decision.get("flow_id"),
        "skill_name": skill_name,
        "intent": decision.get("intent") or "",
        "missing_info": decision.get("missing_info") or [],
        "reply": decision.get("reply") or None,
        "agent_used": True,
        "errors": errors,
    }
