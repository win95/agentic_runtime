"""``resolve_mission`` node (phase 1 + F2 rework, phase 2): determine"""

from __future__ import annotations

import asyncio
import logging

from runtime.mission_runtime import resolve_mission_runtime
from runtime.router.mission_binding import get_binding, set_binding
from runtime.router.mission_catalog import catalog_description, mission_entry
from runtime.router.task_gate import check_task_confirmation

logger = logging.getLogger(__name__)

# Rules-determined confidence: a form-determined rule hit is certain,
# so the state field carries 1.0 (no model confidence exists anymore
# under F2). Kept as a named constant — not a threshold — so callers
# and tests read the meaning instead of a magic number.
RULES_DETERMINED_CONFIDENCE = 1.0


def resolve_mission_by_rules(state: dict, deps) -> dict | None:
    """Form-determined mission resolution (D3). No model call."""
    mission_id = state.get("mission_id") or ""
    catalog = state.get("catalog") or {}
    mode = state.get("mode")
    if mode and mode in (catalog.get("mode_map") or {}):
        return {"mission_id": mission_id, "source": "mode"}
    if state.get("flush"):
        return {"mission_id": mission_id, "source": "flush"}
    card_action = state.get("card_action") or {}
    if isinstance(card_action, dict) and card_action.get("mission_id"):
        return {"mission_id": str(card_action["mission_id"]), "source": "card"}
    binding = get_binding(
        state.get("session_id") or "",
        client=getattr(deps, "redis_client", None) if deps is not None else None,
    )
    if binding:
        bound = str(binding.get("mission_id") or "")
        if bound and bound == mission_id:
            return {"mission_id": bound, "source": "binding"}
        if bound:
            # Phase 4 (F5c): a binding for a DIFFERENT mission is not
            # silently ignored anymore — the turn clarifies and NAMES
            # that mission, so the user can confirm the switch ("luôn
            # cho user sửa"). The run still cannot switch missions
            # mid-graph (phase-1 boundary), so this is a clarify, not
            # a resolve — the caller turns it into a question.
            logger.warning(
                "Router resolve: binding for session %s points at mission "
                "%s, but this run loaded %s — clarifying instead of "
                "executing under the wrong mission",
                state.get("session_id"),
                bound,
                mission_id,
            )
            return {
                "mission_id": mission_id,
                "source": "binding",
                "other_mission_id": bound,
            }
    # Single-mission rule (tran 2026-12-09, cold-start fix): the
    # binding cold-start — ``set_binding`` only runs AFTER a
    # successful resolve, so a new session's first turn could never
    # create its own binding and clarified forever. When the run's
    # mission catalog has exactly ONE mission, that mission is the
    # one already loaded upstream, so confirm it instead of asking
    # the user to pick from a list of one. Guard is strict
    # (``len == 1`` + the single entry IS the loaded mission): with
    # a second mission the rule does not fire and the turn clarifies
    # as before. Runs after mode/flush/card/binding, so none of
    # those is shadowed — a binding for another mission still
    # clarifies and names it (F5c, returned above).
    mission_catalog = state.get("mission_catalog") or _single_mission_catalog(state)
    if (
        len(mission_catalog) == 1
        and mission_id
        and str(mission_catalog[0].get("mission_id") or "") == mission_id
    ):
        return {"mission_id": mission_id, "source": "single_mission"}
    return None


def mission_clarify_reply(catalog: list[dict], other_mission_id: str | None = None) -> str:
    """Clarify question built from the catalog (never hard-coded)."""
    if other_mission_id:
        other = next((e for e in catalog if e["mission_id"] == other_mission_id), None)
        if other is not None:
            return (
                "Việc này có vẻ thuộc về "
                f"{other_mission_id} ({other.get('name') or ''}): "
                f"{(other.get('objective') or '').strip()[:160]} — bạn xác "
                "nhận giúp tôi có phải việc đó không, hay mô tả lại việc "
                "bạn cần?"
            )
        # The other mission is not in this run's catalog (only the
        # loaded mission is) — name its id anyway so the user can
        # confirm or correct the switch.
        return (
            "Việc này có vẻ thuộc về mission khác "
            f"({other_mission_id}) chứ không phải mission hiện tại — "
            "bạn xác nhận giúp tôi có phải việc đó không, hay mô tả "
            "lại việc bạn cần?"
        )
    if not catalog:
        return (
            "Tôi chưa rõ việc này thuộc phần nào — bạn mô tả thêm giúp tôi "
            "việc bạn cần làm là gì nhé."
        )
    lines = ["Tôi chưa rõ việc này thuộc phần nào — bạn cho tôi biết thêm nhé. Tôi có thể làm:"]
    lines.extend(catalog_description(entry) for entry in catalog)
    return "\n".join(lines)


def _single_mission_catalog(state: dict) -> list[dict]:
    """Fallback catalog: the one mission already loaded for this run."""
    mission = state.get("mission") or {}
    if not mission:
        return []
    return [mission_entry(mission)]


def _merged_input_for_gate(state: dict) -> tuple[dict, list[dict]]:
    """The input ``execute`` would create, for the E5 check."""
    from runtime.router.nodes import build_merged_input

    pending = list(state.get("pending_turns") or [])
    if state.get("flush"):
        if not pending:
            return {"message": "", "chat_id": state.get("chat_id") or ""}, []
        current = pending[-1]
        priors = pending[:-1]
        merged = build_merged_input(
            state,
            current.get("text") or "",
            current.get("message_id"),
            current.get("chat_id") or state.get("chat_id") or "",
            current.get("flow_id") or state.get("flow_id"),
            priors,
            thread=current.get("thread") or {},
        )
        return merged, priors
    merged = build_merged_input(
        state,
        state.get("message_text") or "",
        state.get("message_id"),
        state.get("chat_id") or "",
        state.get("flow_id"),
        pending,
    )
    return merged, pending


def _finish_resolution(state: dict, deps, mission_id: str, source: str) -> dict:
    """Common tail: cache binding, assemble runtime, run the E5 gate."""
    update: dict = {
        "mission_resolved": True,
        "mission_source": source,
        "mission_confidence": RULES_DETERMINED_CONFIDENCE,
        "mission_id": mission_id,
    }
    try:
        set_binding(
            state.get("session_id") or "",
            mission_id,
            source,
            client=getattr(deps, "redis_client", None) if deps is not None else None,
        )
    except Exception as exc:  # noqa: BLE001 — binding is advisory
        # Never silent: a binding that fails to cache re-creates the
        # cold-start on the next turn, so log it (2026-12-09 fix —
        # the old ``pass`` hid Redis outages entirely).
        logger.warning(
            "Router resolve: set_binding failed for session %s: %s",
            state.get("session_id"),
            exc,
        )
    try:
        runtime = resolve_mission_runtime(
            mission_id,
            state.get("session_id") or "",
            {"message": state.get("message_text") or ""},
            mission=state.get("mission"),
            catalog=state.get("catalog"),
            source=source,
        )
        update["mission_runtime"] = runtime.to_dict()
    except Exception as exc:  # noqa: BLE001 — runtime assembly is advisory
        logger.warning("Router resolve: runtime assembly failed: %s", exc)
        session_id = state.get("session_id") or ""
        update["mission_runtime"] = {
            "mission_id": mission_id,
            "session_id": session_id,
            "thread_id": f"{session_id}:{mission_id}",
            "source": source,
        }
    merged, pending_turns = _merged_input_for_gate(state)
    blocked = check_task_confirmation(state, merged, pending_turns)
    if blocked is not None:
        logger.info(
            "router resolve mission=%s source=%s gate_blocked=%s",
            mission_id,
            source,
            blocked.get("gate_blocked"),
        )
        update.update(blocked)
        update["decision"] = "clarify"
        return update
    update["decision"] = "execute"
    return update


def _undetermined(
    state: dict,
    catalog: list[dict],
    reasons: list[str] | None = None,
    other_mission_id: str | None = None,
) -> dict:
    """Fail-open tier (a) (D1): mission undetermined → clarify, NOT execute."""
    errors = list(state.get("errors") or [])
    if reasons:
        errors.extend(reasons)
    return {
        "decision": "clarify",
        "mission_resolved": False,
        "mission_source": None,
        "mission_confidence": None,
        "reply": mission_clarify_reply(catalog, other_mission_id),
        "missing_info": ["mission"],
        "fallback": "mission_undetermined",
        "errors": errors,
    }


def resolve_mission_node(state: dict, deps) -> dict:
    """Resolve the mission for an ``execute`` decision (sync twin)."""
    if state.get("decision") != "execute":
        return {}
    ruled = resolve_mission_by_rules(state, deps)
    if ruled is not None:
        if ruled.get("other_mission_id"):
            # Phase 4 (F5c): the session's binding points at another
            # mission — clarify and name it; never execute under the
            # loaded mission on a stale binding.
            return _undetermined(
                state,
                _single_mission_catalog(state),
                ["binding points at another mission"],
                other_mission_id=str(ruled["other_mission_id"]),
            )
        return _finish_resolution(state, deps, ruled["mission_id"], ruled["source"])
    return _undetermined(state, _single_mission_catalog(state), ["no rule matched"])


async def resolve_mission_node_async(state: dict, deps) -> dict:
    """Async twin of :func:`resolve_mission_node` (the graph's path)."""
    if state.get("decision") != "execute":
        return {}
    ruled = await asyncio.to_thread(resolve_mission_by_rules, state, deps)
    if ruled is not None:
        if ruled.get("other_mission_id"):
            return _undetermined(
                state,
                _single_mission_catalog(state),
                ["binding points at another mission"],
                other_mission_id=str(ruled["other_mission_id"]),
            )
        return await asyncio.to_thread(
            _finish_resolution, state, deps, ruled["mission_id"], ruled["source"]
        )
    return _undetermined(state, _single_mission_catalog(state), ["no rule matched"])
