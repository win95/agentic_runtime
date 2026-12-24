"""Turn an agent outcome into the node's state update (notes, result)."""

from __future__ import annotations

import logging
import re

from runtime.agent_node.execute import RunPlan
from runtime.agent_node.mission_runtime_io import persist_todos_async, save_work_state_async
from runtime.evidence import root_causes_from_evidence
from runtime.execution_diagnostics import execution_diagnostic_errors

logger = logging.getLogger(__name__)

# Words that mark a summary sentence as an action the agent itself
# proposed (used only to quote the agent's own words — never to
# invent a specific action).
_ACTIONABLE_WORDS = (
    "recommend",
    "should",
    "must",
    "need to",
    "replace",
    "repair",
    "schedule",
    "inspect",
    "monitor",
    "investigate",
    "fix",
)


def recommendations_from_summary(summary: str) -> list[str]:
    """Actionable sentences from the agent's own summary (max 3)."""
    actions: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", summary or ""):
        text = sentence.strip()
        if not text:
            continue
        if any(word in text.lower() for word in _ACTIONABLE_WORDS):
            actions.append(text)
        if len(actions) >= 3:
            break
    return actions or ["Investigate the listed causes with the available evidence"]


def build_export_result_warnings(exported: list, export_notes: list[str]) -> list[str] | None:
    """``result.export_warnings`` payload from export notes + file count."""
    warns = [n for n in export_notes if n.startswith("Export:")]
    if warns:
        return warns
    if not exported:
        return ["Export: output schema requires files but none were exported"]
    return None


def _worker_meter(plan: RunPlan):
    """The worker's hook middleware, when this run built a worker."""
    meter = getattr(plan.middleware.hook, "worker_meter", None)
    if meter is None or getattr(meter, "worker_budget", None) is None:
        return None
    return meter


def _worker_spend_note(meter) -> str:
    budget = meter.worker_budget
    note = (
        f"Worker spend: ${meter.cost_usd_cents / 100:.4f}, "
        f"{meter.worker_tokens_used} tokens (uncached input + output; "
        f"raw {meter.worker_raw_tokens}, cached "
        f"{meter.worker_cached_tokens}) over "
        f"{meter.worker_model_calls} model call(s)"
    )
    if meter.worker_estimated_calls:
        note += f" ({meter.worker_estimated_calls} estimated — no usage metadata)"
    note += (
        f", {meter.shared_counters.snapshot_tool_calls()} tool call(s) "
        f"(ceiling {getattr(budget, 'max_tool_calls', 0)})"
    )
    if meter.worker_stop_reason:
        note += f"; stopped: {meter.worker_stop_reason}"
    return note


def _worker_usage(meter) -> dict:
    return {
        "tokens": meter.worker_tokens_used,
        "raw_tokens": meter.worker_raw_tokens,
        "cached_tokens": meter.worker_cached_tokens,
        "cache_creation_tokens": meter.worker_cache_creation_tokens,
        "auto_upload_errors": list(meter.worker_auto_upload_errors),
        "model_calls": meter.worker_model_calls,
        "estimated_calls": meter.worker_estimated_calls,
        "tool_calls": meter.shared_counters.snapshot_tool_calls(),
        "stop_reason": meter.worker_stop_reason,
        "cost_usd": round(meter.cost_usd_cents / 100, 6),
    }


def _hook_note(hook) -> str | None:
    """One compact line when hooks denied, fed back or forced turns."""
    events = hook.events
    denied = sum(1 for e in events for a in e["decisions"] if a == "deny")
    feedbacks = sum(1 for e in events for a in e["decisions"] if a == "feedback")
    continued = hook.continues
    if not (denied or feedbacks or continued):
        return None
    parts = [
        f"{denied} tool call(s) denied" if denied else "",
        f"{feedbacks} feedback(s) injected" if feedbacks else "",
        f"{continued} extra turn(s) forced" if continued else "",
    ]
    return "Hooks intervened: " + ", ".join(p for p in parts if p)


def build_run_notes(
    plan: RunPlan, outcome: dict, *, version_note: str | None, sandbox_note: str | None
) -> list[str]:
    """The run's audit lines, in a fixed order."""
    from runtime.skills.map_plan import plan_trace_note

    notes = [f"Deep agent: {outcome.get('summary', '')}"] if outcome.get("summary") else []
    # The answer session history keeps is what the reply tools actually
    # delivered, not what the model's final text claims ("Deep agent:"
    # keeps the claim). Agents without a delivery log no-op.
    try:
        delivery_note = plan.agent_obj.reconcile_outcome(outcome)
    except Exception as exc:  # noqa: BLE001 — reconciliation never breaks a run
        logger.warning("Delivery reconciliation failed: %s", exc)
        delivery_note = None
    if delivery_note:
        notes.append(delivery_note)
    if version_note and version_note not in (plan.state.get("notes") or []):
        notes.append(version_note)
    if sandbox_note:
        notes.append(sandbox_note)
    if plan.lazy_worker.note:
        notes.append(plan.lazy_worker.note)
    meter = _worker_meter(plan)
    if meter is not None:
        notes.append(_worker_spend_note(meter))
    blocks = plan.blocks
    if blocks.shown_turns:
        history_note = f"Session history: {len(blocks.shown_turns)} prior turn(s)"
        if blocks.shown_omitted:
            history_note += f" ({blocks.shown_omitted} earlier omitted)"
        notes.append(history_note)
    # Deterministic audit of the run against each skill map.
    for skill_name, trace in (outcome.get("plan_trace") or {}).items():
        notes.append(plan_trace_note(skill_name, trace))
    hook_note = _hook_note(plan.middleware.hook)
    if hook_note:
        notes.append(hook_note)
    if plan.prefix_overruns:
        notes.append("Context budget: " + "; ".join(plan.prefix_overruns))
    hook = plan.middleware.hook
    if hook.trimmed_messages:
        notes.append(
            f"Context budget: trimmed {hook.trimmed_messages} "
            f"message(s) (~{hook.trimmed_tokens} tokens) "
            "to fit the history budget"
        )
    return notes


async def _export_files_async(plan: RunPlan, export_started_at) -> tuple[list, list[str]]:
    """The run's report files, from its sandbox and the worker's, deduped by path.

    A missing sandbox exports nothing (the sandbox note says why).
    """
    from runtime.sandbox.export import export_output_files_async

    exported, export_notes = await export_output_files_async(
        plan.sandbox_backend, run_started_at=export_started_at
    )
    worker = plan.lazy_worker
    if worker.backend is not None:
        worker_exported, worker_notes = await export_output_files_async(
            worker.backend, run_started_at=worker.export_started_at
        )
        seen = {e.get("path") for e in exported if isinstance(e, dict)}
        exported = [
            *exported,
            *(e for e in worker_exported if not (isinstance(e, dict) and e.get("path") in seen)),
        ]
        export_notes = [*export_notes, *worker_notes]
    return exported, export_notes


async def build_state_update_async(
    plan: RunPlan,
    outcome: dict,
    *,
    agent_version,
    agent_version_drift: bool,
    version_note: str | None,
    sandbox_note: str | None,
    export_started_at,
) -> dict:
    """Notes, the merged result, persisted plan/work state → state update.

    The result merges with the capability subgraph's result instead of
    overwriting it (hybrid escalation keeps its root_causes /
    recommendations when the agent provides none). Keys the outcome
    cannot fill directly are mapped from evidence, never invented.
    """
    state, mission, input_data = plan.state, plan.mission, plan.input_data
    notes = build_run_notes(plan, outcome, version_note=version_note, sandbox_note=sandbox_note)
    persisted_todos, sync_summary = await persist_todos_async(
        state, input_data, plan.runtime, outcome.get("todos"), notes
    )
    result: dict = dict(state.get("result") or {})
    required_keys = list((mission.get("output_schema") or {}).get("properties", {}).keys())
    summary = outcome.get("summary", "")
    if "answer" in required_keys:
        result["answer"] = summary
    if "summary" in required_keys:
        result["summary"] = summary
    if "actions_taken" in required_keys:
        result["actions_taken"] = outcome.get("actions_taken") or []
    # No-progress signal for the chain: did this round change the plan?
    result["todos_changed"] = bool(
        (sync_summary.get("updated") or [])
        or (sync_summary.get("added") or [])
        or (sync_summary.get("pending_approval") or [])
    )
    meter = _worker_meter(plan)
    if meter is not None:
        if meter.worker_uploaded_files:
            result["worker_files"] = list(meter.worker_uploaded_files)
        result["worker_usage"] = _worker_usage(meter)
    # The main agent itself was stopped (run budget, repeated calls).
    if plan.middleware.hook.worker_stop_reason:
        result["stop_reason"] = plan.middleware.hook.worker_stop_reason
    # The whole run's metered USD cost (main agent + worker).
    try:
        from runtime.llm_cost import LEDGER

        exec_cost = LEDGER.total_cents(state.get("execution_id") or "")
        if exec_cost > 0:
            result["cost_usd"] = round(exec_cost / 100, 6)
    except Exception:  # noqa: BLE001 — cost reporting never breaks a run
        pass
    state_evidence = list(state.get("evidence") or [])
    outcome_evidence = list(outcome.get("evidence") or [])
    if "evidence" in required_keys:
        result["evidence"] = state_evidence or outcome_evidence
    if "root_causes" in required_keys and not result.get("root_causes"):
        result["root_causes"] = root_causes_from_evidence(state_evidence + outcome_evidence)
    if "recommendations" in required_keys and not result.get("recommendations"):
        result["recommendations"] = recommendations_from_summary(summary)
    if "files" in required_keys:
        # Only missions declaring `files` pay for the export.
        exported, export_notes = await _export_files_async(plan, export_started_at)
        result["files"] = exported
        notes.extend(export_notes)
        warnings = build_export_result_warnings(exported, export_notes)
        if warnings is not None:
            result["export_warnings"] = warnings
    # Keys returned under the declared response_format are already
    # schema-shaped: they win over the prose-derived mappings above.
    structured = outcome.get("structured_response")
    if isinstance(structured, dict):
        for key in required_keys:
            if key in structured:
                result[key] = structured[key]
    tool_failures = outcome.get("errors") or []
    # The surviving plan rides in the result too (validate_results
    # ignores extra keys).
    result["todos"] = persisted_todos
    if tool_failures:
        # Business-level refusals the agent handled by design stay
        # visible even when the run succeeds; the model's summary is
        # not rewritten.
        result["tool_failures"] = list(tool_failures)
        notes.append("Tool failures reported: " + "; ".join(tool_failures))
    plan_trace = outcome.get("plan_trace") or {}
    if plan_trace:
        result["plan_trace"] = plan_trace
    from runtime.subgraph.flow import append_unique_errors

    diag_errors: list[str] = []
    append_unique_errors(diag_errors, execution_diagnostic_errors(tool_failures))
    await save_work_state_async(state, plan.runtime, result, outcome.get("summary") or "")
    merged_evidence = state_evidence + outcome_evidence
    return {
        "evidence": merged_evidence if merged_evidence else (outcome.get("evidence") or []),
        "result": result,
        "notes": notes,
        "errors": diag_errors,
        "agent_version": agent_version.version if agent_version is not None else None,
        "agent_version_drift": agent_version_drift,
        "hook_events": plan.middleware.hook.events,
        # The runtime row + surviving plan, for the next execution.
        "mission_runtime_id": plan.runtime.runtime_id,
        "todos": persisted_todos,
    }
