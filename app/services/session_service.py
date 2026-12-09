"""Session service — Option B sessions (docs/sessions.md).

A session is the conversation of one agent: executions that share a
``session_id`` are bound to the agent + mission of the session's
first execution. This module owns the session reads — grouping,
summary, binding check, and the prior-turn history the worker loads
before a run — but never runs the agent itself.

Phase 5b (D1b): the DB implementations are async (``<name>_async``,
``AsyncSession`` + Phase 5a async repositories); every public DB
function keeps its sync name + signature as a sync-compat wrapper
around the async implementation (see ``app.services.mission_service``
for the shim contract). ``new_session_id`` is pure and stays sync.

D5 documented exception: ``load_session_history`` calls
``runtime.long_term_memory.encode_texts`` and the module imports
``runtime.session_history`` (``cap_turns`` / ``render_turn`` /
``summarize_turn``) — the app -> runtime import is an allowed
exception (history rendering/encoding lives in ``runtime/``). No NEW
cross-boundary imports were added in Phase 5b.
"""

from __future__ import annotations

import uuid

from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Session

from app.models.execution import Execution
from app.repositories.async_execution_repository import (
    AsyncExecutionResultRepository,
)
from app.repositories.async_session_repository import AsyncSessionRepository
from app.services._sync_compat import run_sync_service
from runtime.session_history import (
    SessionHistoryLimits,
    cap_turns,
    render_turn,
    resolve_session_limits,
    summarize_turn,
)


def new_session_id() -> str:
    return f"sess_{uuid.uuid4().hex[:12]}"


async def list_session_executions_async(db: AsyncSession, session_id: str) -> list[Execution]:
    """All executions in one session, oldest first (conversation order).

    ``created_at`` ties (same-second creates) break on the id so the
    order is deterministic.
    """
    return await AsyncSessionRepository(db).list_for_session(session_id)


def list_session_executions(db: Session, session_id: str) -> list[Execution]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(list_session_executions_async, db, session_id)


async def get_session_summary_async(db: AsyncSession, session_id: str) -> dict | None:
    """Summary of one session, or None when it has no executions.

    The first execution defines the session's agent + mission; the
    summary carries the executions (oldest first) so one call reads a
    whole conversation.
    """
    executions = await list_session_executions_async(db, session_id)
    if not executions:
        return None
    first = executions[0]
    return {
        "session_id": session_id,
        "agent_id": first.agent_id,
        "mission_id": first.mission_id,
        "execution_count": len(executions),
        "first_created_at": first.created_at,
        "last_created_at": executions[-1].created_at,
        "executions": executions,
    }


def get_session_summary(db: Session, session_id: str) -> dict | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(get_session_summary_async, db, session_id)


async def check_session_ownership_async(
    db: AsyncSession, session_id: str, user_id: str | None
) -> str | None:
    """Ownership check for a user joining a session.

    Returns a problem string when the session holds executions owned
    by a different user, else None. Service-key calls (user_id None)
    are unrestricted, as in ``require_own_execution``. Executions
    with user_id NULL are pre-user legacy rows (seed/demo, service-key
    runs) and do not bind the session to anyone.
    """
    if user_id is None:
        return None
    owners = await AsyncSessionRepository(db).distinct_owners(session_id)
    if any(owner is not None and owner != user_id for owner in owners):
        return f"session '{session_id}' belongs to another user"
    return None


def check_session_ownership(db: Session, session_id: str, user_id: str | None) -> str | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(check_session_ownership_async, db, session_id, user_id)


async def list_user_sessions_async(db: AsyncSession, user_id: str) -> list[dict]:
    """Sessions the user has executions in, newest first."""
    rows = await AsyncSessionRepository(db).list_user_sessions(user_id)
    return [
        {
            "session_id": session_id,
            "mission_id": mission_id,
            "execution_count": count,
            "last_created_at": last_created_at,
        }
        for session_id, mission_id, count, last_created_at in rows
    ]


def list_user_sessions(db: Session, user_id: str) -> list[dict]:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(list_user_sessions_async, db, user_id)


async def check_session_binding_async(
    db: AsyncSession, session_id: str, mission_id: str, agent_id: str | None
) -> str | None:
    """Binding check for a new execution joining a session.

    Returns a problem string when the session's first execution ran a
    different mission or agent, else None. A session with no
    executions yet binds freely (this execution becomes its first).
    Best-effort, not a transactional guarantee: two concurrent
    creates in a brand-new session can both pass (documented in
    docs/sessions.md).
    """
    prior = await AsyncSessionRepository(db).first_for_session(session_id)
    if prior is None:
        return None
    if prior.mission_id != mission_id or prior.agent_id != agent_id:
        return (
            f"session '{session_id}' belongs to mission '{prior.mission_id}' "
            f"with agent '{prior.agent_id}', but this execution is for "
            f"mission '{mission_id}' with agent '{agent_id}'"
        )
    return None


def check_session_binding(
    db: Session, session_id: str, mission_id: str, agent_id: str | None
) -> str | None:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(check_session_binding_async, db, session_id, mission_id, agent_id)


async def _resolve_agent_limits_async(
    db: AsyncSession, agent_id: str | None
) -> SessionHistoryLimits:
    """Best-effort per-agent session_history limits for one agent.

    Same precedence as ``runtime.mission_graph.deep_agent_node``:
    pinned AgentVersion first, then the live agent row, then the
    global caps. Never raises: any failure (or no agent / no stored
    limits) means the caller falls back to the global caps.
    """
    if not agent_id:
        return SessionHistoryLimits()
    try:
        from app.repositories.async_agent_repository import (
            AsyncAgentRepository,
            AsyncAgentVersionRepository,
        )

        version = await AsyncAgentVersionRepository(db).get_active(agent_id)
        version_limits = getattr(version, "session_history", None) if version is not None else None
        agent_limits = None
        if not version_limits:
            agent = await AsyncAgentRepository(db).get(agent_id)
            agent_limits = (
                dict(agent.session_history) if agent is not None and agent.session_history else None
            )
        return resolve_session_limits(version_limits=version_limits, agent_limits=agent_limits)
    except Exception:  # noqa: BLE001 — limits never break a history load
        return SessionHistoryLimits()


async def load_session_history_async(
    db: AsyncSession,
    session_id: str,
    exclude_execution_id: str,
    user_id: str | None = None,
    *,
    agent_id: str | None = None,
    limits: SessionHistoryLimits | dict | None = None,
    mission_runtime_id: str | None = None,
) -> dict:
    """Prior turns of a session, capped, for the next run's agent.

    Only TERMINAL executions (SUCCEEDED / FAILED / CANCELLED) count:
    QUEUED / RUNNING rows are still in flight and their results do
    not exist yet. The current execution itself is excluded. Returns
    ``{"turns": [...], "omitted": int, "total_prior": int}`` — turns
    are oldest first, already capped (see
    ``runtime/session_history.py::cap_turns``).

    ``user_id`` scopes the load to the caller's own turns plus
    pre-user (NULL-owner) rows; a turn owned by another user is never
    shown to this run's agent. None means unfiltered (the pre-user
    behaviour — the worker passes the execution's owner).

    C13 (2026-12-08): the load-time cap honours the agent's own
    limits instead of always using the global defaults (10 turns /
    2,048 tokens) — otherwise a pinned 4,096-token limit (e.g.
    ``agent_lark_me``) could never take effect, because turns dropped
    here are gone before ``deep_agent_node`` re-caps. Precedence:
    explicit ``limits`` (a ``SessionHistoryLimits`` or a raw
    ``{"max_turns", "max_tokens"}`` dict) wins; else the limits are
    resolved from ``agent_id`` (pinned AgentVersion, then the live
    agent row); else the global caps apply. Callers that do not know
    the agent pass neither and keep the old behaviour.

    D8 (phase 4, 2026-12-09): ``mission_runtime_id`` narrows the load
    to one runtime generation — a session can hold several generations
    after F5 expiries, and history must not leak across them. The cap
    (C13, pin 4096 per-agent) is unchanged: the filter only selects
    WHICH turns count, never how many tokens they may use.
    """
    priors = await AsyncSessionRepository(db).list_prior_turns(
        session_id,
        exclude_execution_id,
        user_id=user_id,
        mission_runtime_id=mission_runtime_id,
    )
    # One IN (...) query for all results instead of one query per
    # execution (N+1) — same data, fewer round-trips.
    results = await AsyncExecutionResultRepository(db).get_results_for_execution_ids(
        [execution.id for execution in priors]
    )
    pairs = [(execution, results.get(execution.id)) for execution in priors]
    turns = [summarize_turn(execution, result) for execution, result in pairs]
    # Tools that already succeeded in this session (any terminal turn):
    # a prerequisite recorded in a prior turn still counts — e.g. a
    # payment recorded last turn satisfies confirm_payment's
    # ``requires: [record_payment]`` this turn. ``actions_taken`` lists
    # only calls whose results did not report failure, so it is the
    # successful-call set by construction. Computed from ALL priors,
    # not the capped turns: a state fact must not fall out of the
    # history window.
    prior_actions: list[str] = []
    seen_actions: set[str] = set()
    for execution, result in pairs:
        output = (result.output or {}) if result is not None else {}
        for name in output.get("actions_taken") or []:
            if isinstance(name, str) and name and name not in seen_actions:
                seen_actions.add(name)
                prior_actions.append(name)
    effective_limits: SessionHistoryLimits | None
    if isinstance(limits, dict):
        effective_limits = resolve_session_limits(agent_limits=limits)
    elif limits is not None:
        effective_limits = limits
    elif agent_id:
        effective_limits = await _resolve_agent_limits_async(db, agent_id)
    else:
        effective_limits = None
    kept, omitted = cap_turns(turns, limits=effective_limits)
    if omitted:
        # The load-time cap drops the oldest turns; encode them into
        # long-term memory before they are forgotten (best-effort —
        # aencode_texts never raises, and it dedupes on
        # (session, execution, content hash), so the same dropped
        # turns are not re-stored on every later execution).
        # Phase D: async encode — this loader is already async, and
        # the sync encode_texts would block the event loop here.
        kept_ids = {t["execution_id"] for t in kept}
        dropped = [t for t in turns if t["execution_id"] not in kept_ids]
        if dropped:
            from runtime.long_term_memory import aencode_texts

            await aencode_texts(
                session_id,
                exclude_execution_id,
                [render_turn(t, i + 1) for i, t in enumerate(dropped)],
                source="session_cap",
            )
    return {
        "turns": kept,
        "omitted": omitted,
        "total_prior": len(turns),
        "prior_actions": prior_actions,
    }


def load_session_history(
    db: Session,
    session_id: str,
    exclude_execution_id: str,
    user_id: str | None = None,
    *,
    agent_id: str | None = None,
    limits: SessionHistoryLimits | dict | None = None,
    mission_runtime_id: str | None = None,
) -> dict:
    """Sync-compat wrapper (D1b) — see the module docstring."""
    return run_sync_service(
        load_session_history_async,
        db,
        session_id,
        exclude_execution_id,
        user_id=user_id,
        agent_id=agent_id,
        limits=limits,
        mission_runtime_id=mission_runtime_id,
    )
