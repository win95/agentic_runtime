"""Past-context blocks for a run: session history, LTM, work state."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from runtime.agent_node.mission_runtime_io import RunRuntime
from runtime.agent_node.version import load_agent_session_limits_async

logger = logging.getLogger(__name__)


@dataclass
class ContextBlocks:
    """What the agent is shown of earlier work in this session."""

    # The session history as loaded by run_mission (turns + counts).
    history: dict = field(default_factory=dict)
    # Turns shown after the per-agent cap, and how many were left out.
    shown_turns: list = field(default_factory=list)
    shown_omitted: int = 0
    # History + LTM + work-state text, charged to the history budget.
    history_block: str = ""
    # Earlier worker turn's reply/files/coverage, for the `task` description.
    task_context: str = ""


async def _session_limits(agent_id: str, agent_version):
    """Per-agent history limits: the pinned version, else the live agent row.

    Older versions predate the field, so fall back to the agent row,
    then to the global caps (resolve_session_limits).
    """
    from runtime.session_history import resolve_session_limits

    version_limits = (
        getattr(agent_version, "session_history", None) if agent_version is not None else None
    )
    return resolve_session_limits(
        version_limits=version_limits,
        agent_limits=(
            await load_agent_session_limits_async(agent_id) if not version_limits else None
        ),
    )


def _log_history_load(shown_turns: list, shown_omitted: int, limits) -> None:
    """Measured history vs the pin, so tuning reads real numbers."""
    try:
        from runtime.context_budget import estimate_tokens

        history_tokens = estimate_tokens(
            "\n".join(f"{t.get('summary') or ''}" for t in shown_turns)
        )
    except Exception:  # noqa: BLE001 — measurement never breaks a run
        history_tokens = -1
    logger.info(
        "History loaded: %d turns shown, %d omitted (pin %d turns / %d tokens; ~%d est.)",
        len(shown_turns),
        shown_omitted,
        limits.max_turns,
        limits.max_tokens,
        history_tokens,
    )


async def _encode_dropped_turns(state: dict, history: dict, shown_turns: list) -> None:
    """Turns the per-agent re-cap drops go to long-term memory first.

    The load-time cap already encoded its own drops in
    session_service.load_session_history.
    """
    shown_ids = {t.get("execution_id") for t in shown_turns}
    dropped = [t for t in (history.get("turns") or []) if t.get("execution_id") not in shown_ids]
    if not dropped:
        return
    from runtime.long_term_memory import aencode_texts
    from runtime.session_history import render_turn

    await aencode_texts(
        state.get("session_id") or "",
        state.get("execution_id") or "",
        [render_turn(t, i + 1) for i, t in enumerate(dropped)],
        source="session_cap",
    )


async def _join_long_term_memory(
    state: dict, input_data: dict, history_block: str, shown_turns: list
) -> str:
    """History block joined (deduped) with the LTM turns for this input.

    LTM turns are those the budget trimmed in earlier executions,
    keyword-retrieved against this run's input. An active round's input
    is the runtime's fixed round text, so retrieval would only bring
    back older copies of the same round: skipped.
    """
    from runtime.long_term_memory import apast_context_block
    from runtime.mission_runtime import is_active_round_input

    if is_active_round_input(input_data):
        return history_block
    before = len(history_block)
    history_block = await apast_context_block(
        state.get("session_id") or "",
        json.dumps(input_data or {}, ensure_ascii=False),
        history_block=history_block,
        shown_execution_ids={t.get("execution_id") for t in shown_turns},
    )
    added = len(history_block) - before
    if added:
        logger.info(
            "LTM read-back: %d chars (~%d est. tokens) joined for execution %s",
            added,
            added // 4,
            state.get("execution_id") or "",
        )
    return history_block


def _append_work_state(history_block: str, run: RunRuntime, shown_turns: list) -> str:
    """The previous execution's leftovers, so the agent continues the work.

    Appended after the LTM join so its tokens count in the reserved
    history estimate. Work state carries artifacts + outcome only;
    pending-approval or rejected todos never appear in it.
    """
    from runtime.mission_runtime import render_work_state_block, work_state_last_updated

    block = render_work_state_block(
        run.work_state,
        shown_last_result=(shown_turns[-1].get("summary") if shown_turns else None),
        shown_last_execution_id=(shown_turns[-1].get("execution_id") if shown_turns else None),
        # The work state's age is its writer's turn timestamp (None
        # when that turn was trimmed: no stale marker then).
        last_updated=work_state_last_updated(run.work_state, shown_turns),
    )
    if not block:
        return history_block
    return f"{history_block}\n\n{block}" if history_block else block


async def build_context_blocks_async(
    state: dict, input_data: dict, agent_id: str, agent_version, run: RunRuntime
) -> ContextBlocks:
    """Render everything the agent reads back about earlier turns.

    The history block goes into every prompt path (pinned prompt, admin
    prompt, default; flow agents read it from the subgraph input). It is
    measured against the history slice of the context budget, not the
    system-prompt bucket. The task context only goes into the `task`
    description, never the history block (its facts are already in the
    turns' Result: lines).
    """
    from runtime.mission_runtime import is_active_round_input
    from runtime.session_history import cap_turns, render_session_history
    from runtime.worker_context import task_context_block

    history = state.get("session_history") or {}
    limits = await _session_limits(agent_id, agent_version)
    # The load-time cap in session_service is the global safety net;
    # re-capping here enforces the agent's own (possibly tighter) limit.
    shown_turns, render_omitted = cap_turns(history.get("turns") or [], limits=limits)
    shown_omitted = (history.get("omitted") or 0) + render_omitted
    _log_history_load(shown_turns, shown_omitted, limits)
    history_block = render_session_history(
        shown_turns,
        omitted=shown_omitted,
        session_id=state.get("session_id"),
        limits=limits,
        agent_id=agent_id or None,
    )
    if state.get("session_id"):
        await _encode_dropped_turns(state, history, shown_turns)
        history_block = await _join_long_term_memory(state, input_data, history_block, shown_turns)
    history_block = _append_work_state(history_block, run, shown_turns)
    # Active rounds keep their own runtime context and get only the
    # current-date line.
    context_turns = [] if is_active_round_input(input_data) else list(history.get("turns") or [])
    return ContextBlocks(
        history=history,
        shown_turns=shown_turns,
        shown_omitted=shown_omitted,
        history_block=history_block,
        task_context=task_context_block(context_turns, input_data),
    )
