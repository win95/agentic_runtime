"""Celery tasks — run one execution end to end.

`run_execution(execution_id)`:
1. Loads the Execution + Mission snapshot from PostgreSQL.
2. Runs the LangGraph Mission Graph (Layer 3).
3. Persists the result and final status.
4. Retries up to 3 times on transient failure (60s backoff); after the
   last retry the execution is marked FAILED with the error.

D5 documented exception: the worker IS the runtime host — it runs the
LangGraph mission graph, hooks, reports, notifications and tracing, so
its ``runtime.*`` imports (events, mission_graph, hooks, report,
artifacts, harness registry, notifications, lark_notify,
retrieval_live, router, tracing) are inherent to its job, not
layering violations. No NEW cross-boundary imports were added in
Phase 5b (the worker is untouched by this phase).

D5 (infra, Phase 6): the worker also imports ``infra.langsmith_setup``
/ ``infra.mlflow_setup`` (tracing bootstrap, once per worker process)
and ``infra.minio_client`` (report upload) — allowed exceptions, not
ported, for the same reason as the ``runtime.*`` imports: the worker
is the process entrypoint that owns tracing and artifact upload, and
``infra/`` is the shared setup/object-store layer every entrypoint
uses. No NEW ``infra`` imports were added in Phase 6.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timezone

from app.core.db import SessionLocal
from app.models.execution import Execution, ExecutionResult
from app.models.mission import Mission
from app.services import mission_service
from app.worker.celery_app import celery_app
from runtime.events import publish_execution_event

logger = logging.getLogger(__name__)


async def _run_mission_and_dispose_pool(coro):
    """Run one mission coroutine, then dispose the shared async pool.

    The worker drives the async runtime with ``asyncio.run`` — one fresh
    event loop per Celery task, closed when the task ends. asyncpg binds
    pooled connections to the loop that created them, so a connection
    pooled by task N is dead on task N+1's loop ("Event loop is closed",
    seen live 2026-12-07 on mcp-lark: 13x worker, 7x worker-lark, after
    the "different loop" fix). Disposing the pool at the end of each
    task — on that task's own loop, before it closes — drops those dead
    connections; the next task opens fresh ones on its own loop.
    Prefork workers run one task at a time per process, so no other task
    can hold a pooled connection here. (If the worker ever moves off
    prefork, switch to a long-lived loop instead — see _sync_compat.)
    """
    try:
        return await coro
    finally:
        from app.core.db import async_engine

        await async_engine.dispose()


@celery_app.task(
    bind=True,
    name="app.worker.tasks.run_execution",
    max_retries=3,
    default_retry_delay=60,
)
def run_execution(self, execution_id: str, resume_decision: str | None = None) -> dict:
    db = SessionLocal()
    try:
        execution = db.get(Execution, execution_id)
        if execution is None:
            logger.error("Execution %s not found", execution_id)
            return {"execution_id": execution_id, "status": "FAILED", "error": "not found"}
        if execution.status == "CANCELLED":
            logger.info("Execution %s was cancelled before start", execution_id)
            return {"execution_id": execution_id, "status": "CANCELLED"}
        if execution.status in ("SUCCEEDED", "CANCELLED"):
            return {"execution_id": execution_id, "status": execution.status}

        from app.services import execution_service as exec_svc

        if execution.status == "RUNNING":
            if not exec_svc.execution_is_stale(execution):
                logger.info(
                    "Execution %s already RUNNING (another worker); skipping",
                    execution_id,
                )
                return {"execution_id": execution_id, "status": "RUNNING"}
            execution.status = "QUEUED"
            execution.error = "stale RUNNING — reclaiming for retry"
            execution.started_at = None
            execution.finished_at = None
            execution.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
            db.commit()
            execution = db.get(Execution, execution_id)
            if execution is None:
                return {"execution_id": execution_id, "status": "FAILED"}

        if (
            execution.status == "FAILED"
            and execution.error
            and "reclaiming" in (execution.error or "")
        ):
            execution.status = "QUEUED"
            execution.started_at = None
            execution.finished_at = None
            execution.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
            db.commit()
            execution = db.get(Execution, execution_id)

        claimed = exec_svc.try_claim_execution(db, execution_id)
        if claimed is None:
            db.refresh(execution)
            if execution.status in ("SUCCEEDED", "CANCELLED", "RUNNING"):
                return {"execution_id": execution_id, "status": execution.status}
            logger.error("Execution %s could not be claimed", execution_id)
            return {"execution_id": execution_id, "status": execution.status}
        execution = claimed
        # SSE lifecycle event (A.2): the run is now RUNNING. Publishing
        # never raises, so a missing Redis cannot break the claim.
        publish_execution_event(execution.id, "status", status="RUNNING")

        mission = db.get(Mission, execution.mission_id)
        if mission is None:
            raise RuntimeError(f"Mission {execution.mission_id} not found")
        mission_dict = mission_service.mission_to_dict(mission)
        # Option B session history (docs/sessions.md): load the prior
        # terminal turns of this execution's session BEFORE entering
        # the graph, so deep_agent_node can show them to the agent.
        # Best-effort — a load failure leaves the run with no history,
        # exactly as before; it never fails the execution. The load
        # runs inside this same read transaction on purpose: the
        # commit below must end ALL reads before the checkpointer's
        # CREATE INDEX CONCURRENTLY runs (see the deadlock note).
        # Phase 4 (F5/D8/F8): resolve the session's mission runtime
        # BEFORE loading history, so (a) a stale session gets its new
        # generation here (the history load below then reads only the
        # new generation's turns), (b) the history load is filtered to
        # this runtime, and (c) the graph runs on the runtime's
        # per-session thread. Best-effort — a failure leaves the run
        # with the old unfiltered history + derived thread, exactly as
        # before; it never fails the execution.
        _runtime_id: str | None = None
        _runtime_thread_id: str | None = None
        if execution.session_id:
            try:
                from app.services import mission_runtime_service as _mr_service
                from runtime.mission_runtime import (
                    resolve_run_mission_runtime,
                    setup_todos_from_mission,
                )

                _worker_runtime = resolve_run_mission_runtime(
                    mission_dict,
                    {"session_id": execution.session_id},
                    execution.input or {},
                )
                _row, _outcome = _mr_service.resolve_runtime_for_turn(
                    db,
                    mission_id=execution.mission_id,
                    session_id=execution.session_id,
                    source=_worker_runtime.source if _worker_runtime else "classify",
                    setup_todos=setup_todos_from_mission(mission_dict),
                )
                _runtime_id = _row.id
                _runtime_thread_id = _row.thread_id
            except Exception as exc:  # noqa: BLE001 — runtime resolve never blocks a run
                logger.warning("Could not resolve mission runtime for %s: %s", execution_id, exc)
        session_history = None
        if execution.session_id:
            try:
                from app.services import session_service

                session_history = session_service.load_session_history(
                    db,
                    execution.session_id,
                    execution.id,
                    user_id=execution.user_id,
                    # C13: the load-time cap honours this execution's
                    # agent limits (pinned AgentVersion, then the live
                    # agent row) instead of the global 2,048 tokens.
                    agent_id=execution.agent_id,
                    # D8: only turns of this runtime generation.
                    mission_runtime_id=_runtime_id,
                )
            except Exception as exc:  # noqa: BLE001 — history never blocks a run
                logger.warning("Could not load session history for %s: %s", execution_id, exc)
        # End the read transaction before entering the graph. The
        # Postgres checkpointer's setup() runs CREATE INDEX CONCURRENTLY,
        # which waits for every older transaction — including this
        # worker's own idle-in-transaction connection. Leaving it open
        # deadlocks the run against itself. The session stays usable;
        # the next statement opens a fresh transaction.
        db.commit()

        # Imported here so the worker process (not the API process) pays the
        # LangGraph import cost.
        from infra.langsmith_setup import setup_langsmith
        from runtime.mission_graph import run_mission_async

        setup_langsmith()  # tracing for the worker process (no-op without key)
        # Phase B (R1a): the Celery task stays sync — Celery has no
        # native async tasks — and drives the async runtime with
        # asyncio.run. The worker thread has no running event loop, so
        # this is safe. db.commit() above and db.refresh() below stay
        # sync on the worker's sync session, untouched. The mission runs
        # inside _run_mission_and_dispose_pool: the shared async engine
        # pool is disposed at the end of each task, on that task's own
        # loop — otherwise asyncpg connections pooled by this task stay
        # bound to its (about to close) loop and the next task fails
        # with "Event loop is closed".
        final_state = asyncio.run(
            _run_mission_and_dispose_pool(
                run_mission_async(
                    mission_dict,
                    execution.input or {},
                    execution_id,
                    session_history=session_history,
                    session_id=execution.session_id,
                    user_id=execution.user_id,
                    resume_decision=resume_decision,
                    # F8: the runtime's per-session thread (resolved
                    # above); None falls back to the slim record / gen-1.
                    mission_runtime_thread_id=_runtime_thread_id,
                )
            )
        )

        # A cancellation that arrived mid-run wins over the graph result.
        db.refresh(execution)
        if execution.status == "CANCELLED":
            logger.info("Execution %s was cancelled during run", execution_id)
            return {"execution_id": execution_id, "status": "CANCELLED"}

        status = final_state.get("status", "FAILED")
        output = final_state.get("result") or {}
        evidence = final_state.get("evidence") or []
        errors = final_state.get("errors") or []

        # Persist the run's notes into the saved result so they are readable
        # via GET /executions/{id}/result (output["notes"]). The worker used
        # to drop them — they only survived inside the Markdown report.
        output = {**output, "notes": final_state.get("notes") or []}
        # Human-in-the-loop pause (docs/interrupt.md): the pending gated
        # calls ride in the result so the resume endpoint — and the user
        # reading GET /executions/{id}/result — can see what waits. The
        # run is not finished, so finished_at stays unset until a resume
        # completes it.
        if status == "INTERRUPTED":
            output = {**output, "interrupt": final_state.get("interrupt") or {}}
            output = {**output, "errors": errors}

        # Hooks: SessionEnd for the whole execution (the agent run's own
        # SessionEnd already fired inside HookMiddleware.after_agent when
        # the Deep Agent ran; this one covers capability-only runs too).
        # Diagnostic only — the audit hook logs it; best-effort, never
        # blocks persistence.
        try:
            from runtime.hooks import HookContext, HookEvent, default_registry

            _session_end = HookContext(
                execution_id=execution.id,
                mission_id=execution.mission_id,
                reason=status,
                mission=mission_dict,
                input=execution.input or {},
            )
            default_registry().dispatch(HookEvent.SESSION_END, _session_end)
        except Exception as exc:  # noqa: BLE001 — SessionEnd never blocks
            logger.debug("SessionEnd hook dispatch failed: %s", exc)

        if status != "SUCCEEDED":
            output = {**output, "errors": errors}

        # Save the Markdown report: MinIO `reports` bucket when reachable,
        # otherwise inline in the result (see runtime/report.py).
        from infra.minio_client import report_location, upload_report
        from runtime.report import build_markdown_report

        report_markdown = build_markdown_report(
            execution_id, mission_dict, execution.input or {}, final_state
        )
        report_key = f"executions/{execution.id}/report.md"
        try:
            upload_report(report_key, report_markdown)
            output["report_location"] = report_location(report_key)
            output["report_storage"] = "minio"
        except Exception as exc:  # noqa: BLE001 — report storage is best-effort
            logger.warning("Could not store report in MinIO, keeping inline: %s", exc)
            output["report_markdown"] = report_markdown
            output["report_storage"] = "inline"

        # Sandbox output files: optional MinIO artifact sink (harness-driven).
        try:
            from runtime.artifacts.sink import apply_output_artifact_storage

            output = apply_output_artifact_storage(
                output,
                mission_dict=mission_dict,
                execution_id=execution.id,
                agent_id=execution.agent_id,
                session_id=execution.session_id,
            )
        except Exception as exc:  # noqa: BLE001 — artifact storage is best-effort
            logger.warning("Could not persist output artifacts for %s: %s", execution_id, exc)

        db.add(
            ExecutionResult(
                id=f"res_{uuid.uuid4().hex[:12]}",
                execution_id=execution.id,
                output=output,
                evidence=evidence,
            )
        )
        execution.status = status
        execution.error = "; ".join(errors) if errors else None
        # Phase 4 (D8): stamp the runtime generation this execution
        # ran under, so the next run's history load can filter to
        # exactly this runtime. Prefer the graph's own answer (the
        # runtime deep_agent_node actually used); fall back to the row
        # resolved before the run (capability-only runs never reach
        # deep_agent_node, so they have no graph answer).
        execution.mission_runtime_id = final_state.get("mission_runtime_id") or _runtime_id
        # Option C: record which agent version ran and whether the live
        # tools had drifted from it. The version is resolved in
        # run_mission for every execution, so capability-only hybrid
        # runs record it too — NULL now means "no version active / no
        # agent configured", see docs/agent-versioning.md.
        execution.agent_version = final_state.get("agent_version")
        execution.agent_version_drift = bool(final_state.get("agent_version_drift"))
        if status != "INTERRUPTED":
            execution.finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
        db.commit()
        logger.info("Execution %s finished with status %s", execution_id, status)
        # Active round (mission runtime phase 5): a SUCCEEDED round
        # closes the todo it targeted (input target_todo_id); a failed
        # round leaves it open for the next round. Best-effort.
        try:
            from app.services import mission_runtime_service as _mr_done

            _round_outcome = _mr_done.complete_round_todo_for_execution(db, execution, status)
            if _round_outcome is not None:
                logger.info(
                    "Round todo for %s: %s (todo %s)",
                    execution_id,
                    _round_outcome,
                    (execution.input or {}).get("target_todo_id"),
                )
        except Exception as exc:  # noqa: BLE001 — never fails a finished run
            logger.warning("Round todo completion skipped for %s: %s", execution_id, exc)
        # SSE lifecycle event (A.2): terminal status, or INTERRUPTED with
        # the pending gated calls so a listening client learns at once
        # that a human decision waits (docs/interrupt.md).
        _event_extra: dict = {}
        if status == "INTERRUPTED":
            _event_extra["interrupt"] = output.get("interrupt") or {}
        publish_execution_event(execution.id, "status", status=status, **_event_extra)
        # Slack notification (scope: failures + admin actions only).
        # Best-effort, after persistence, never blocks the return.
        # The admin-action flag comes from the mission harness, not
        # from a hardcoded mission id. Resolved ONCE here for both
        # notifications below (same scope, Plan B step 2) — a lookup
        # failure falls back to "no flag", so a FAILED run still gets
        # its Slack failure notice (should_notify sends failures
        # regardless of the flag) while admin-action / Lark notices
        # are skipped; previously the same failure skipped both
        # blocks entirely.
        _notify_harness = None
        try:
            from runtime.harness.registry import effective_harness

            _notify_harness = effective_harness(execution.mission_id)
        except Exception as exc:  # noqa: BLE001 — notify never blocks
            logger.warning("Harness lookup failed for %s: %s", execution_id, exc)
        try:
            from app.config import settings
            from runtime.notifications.slack import notify_execution

            notify_execution(
                execution_id=execution.id,
                mission_id=execution.mission_id,
                agent_id=execution.agent_id,
                status=status,
                output=output,
                error=execution.error,
                enabled=settings.slack_notifications_enabled,
                webhook_url=settings.slack_webhook_url,
                notify_admin_actions=(
                    _notify_harness.notifications.notify_admin_actions
                    if _notify_harness is not None
                    else False
                ),
            )
        except Exception as exc:  # noqa: BLE001 — notify never blocks
            logger.warning("Slack notification failed for %s: %s", execution_id, exc)
        # Lark failure notice (D-LARK-16): a FAILED Lark run otherwise
        # leaves the user in silence. Best-effort, after persistence,
        # never blocks the return. The flag comes from the mission
        # harness, like the Slack admin-action flag above — not from
        # a hardcoded mission id.
        try:
            from runtime.integrations.lark_notify import notify_lark_execution_failed

            notify_lark_execution_failed(
                mission_id=execution.mission_id,
                execution_input=execution.input or {},
                status=status,
                lark_failure_notice=(
                    _notify_harness.notifications.lark_failure_notice
                    if _notify_harness is not None
                    else False
                ),
            )
        except Exception as exc:  # noqa: BLE001 — notify never blocks
            logger.warning("Lark failure notice failed for %s: %s", execution_id, exc)
        return {"execution_id": execution_id, "status": status}
    except Exception as exc:
        db.rollback()
        if self.request.retries < self.max_retries:
            logger.warning(
                "Execution %s failed (attempt %d/%d), retrying: %s",
                execution_id,
                self.request.retries + 1,
                self.max_retries,
                exc,
            )
            try:
                execution = db.get(Execution, execution_id)
                if execution is not None and execution.status not in ("CANCELLED", "SUCCEEDED"):
                    execution.status = "QUEUED"
                    execution.started_at = None
                    execution.finished_at = None
                    execution.updated_at = datetime.now(timezone.utc).replace(tzinfo=None)
                    db.commit()
            except Exception:  # noqa: BLE001 — retry must still be raised
                db.rollback()
            raise self.retry(exc=exc, countdown=60) from exc
        # Retries exhausted — persist FAILED.
        try:
            execution = db.get(Execution, execution_id)
            if execution is not None and execution.status != "CANCELLED":
                execution.status = "FAILED"
                execution.error = str(exc)[:2000]
                execution.finished_at = datetime.now(timezone.utc).replace(tzinfo=None)
                db.commit()
                publish_execution_event(execution.id, "status", status="FAILED")
                # Slack notification (FAILED always notifies when a
                # webhook is configured). Best-effort, after persistence.
                try:
                    from app.config import settings
                    from runtime.notifications.slack import notify_execution

                    notify_execution(
                        execution_id=execution.id,
                        mission_id=execution.mission_id,
                        agent_id=execution.agent_id,
                        status="FAILED",
                        output={},
                        error=execution.error,
                        enabled=settings.slack_notifications_enabled,
                        webhook_url=settings.slack_webhook_url,
                    )
                except Exception as notify_exc:  # noqa: BLE001 — never mask
                    logger.warning(
                        "Slack notification failed for %s: %s",
                        execution_id,
                        notify_exc,
                    )
                # Lark failure notice (D-LARK-16) — same rule as the
                # normal path; the run is FAILED here too.
                try:
                    from runtime.harness.registry import effective_harness
                    from runtime.integrations.lark_notify import (
                        notify_lark_execution_failed,
                    )

                    notify_lark_execution_failed(
                        mission_id=execution.mission_id,
                        execution_input=execution.input or {},
                        status="FAILED",
                        lark_failure_notice=effective_harness(
                            execution.mission_id
                        ).notifications.lark_failure_notice,
                    )
                except Exception as exc:  # noqa: BLE001 — notify never blocks
                    logger.warning("Lark failure notice failed for %s: %s", execution_id, exc)
        except Exception:  # noqa: BLE001 — last-resort persistence, never mask
            logger.exception("Could not persist FAILED status for %s", execution_id)
        raise
    finally:
        db.close()


@celery_app.task(name="app.worker.tasks.run_due_schedules")
def run_due_schedules() -> dict:
    """Beat task (every minute): dispatch executions for due schedules.

    Thin wrapper — the logic lives in
    ``app.services.schedule_service.run_due_schedules`` so it is testable
    without Celery. No retries here: beat re-fires every minute anyway,
    and the service itself never retry-loops a broken schedule.
    """
    db = SessionLocal()
    try:
        from app.services import schedule_service

        summary = schedule_service.run_due_schedules(db)
        if summary["dispatched"]:
            logger.info("Due schedules dispatched: %s", summary["dispatched"])
        if summary["failed"]:
            logger.warning("Due schedules failed: %s", summary["failed"])
        return summary
    finally:
        db.close()


@celery_app.task(name="app.worker.tasks.reap_idle_sandboxes", max_retries=0)
def reap_idle_sandboxes() -> dict:
    """Beat task: destroy sandboxes idle longer than the TTL.

    Thin wrapper — the logic lives in
    ``app.services.sandbox_service.reap_idle_sandboxes`` so it is
    testable without Celery. No retries here: beat re-fires on the
    schedule anyway, and a failed destroy stays active for the next
    reap.
    """
    db = SessionLocal()
    try:
        from app.services import sandbox_service

        result = sandbox_service.reap_idle_sandboxes(db)
        if result["failed"]:
            logger.warning("Sandbox reap failed for: %s", result["failed"])
        return result
    finally:
        db.close()


@celery_app.task(name="app.worker.tasks.reap_stale_executions", max_retries=0)
def reap_stale_executions() -> dict:
    """Beat task: fail executions stuck in RUNNING beyond the stale threshold."""
    from app.services import execution_service

    db = SessionLocal()
    try:
        return execution_service.reap_stale_running_executions(db)
    finally:
        db.close()


@celery_app.task(name="app.worker.tasks.tick_active_runtimes", max_retries=0)
def tick_active_runtimes() -> dict:
    """Beat task (every MISSION_RUNTIME_ACTIVE_TICK_MINUTES): one tick
    per active mission runtime (phase 5, F9+F10/F12).

    Thin wrapper — the logic lives in
    ``app.services.mission_runtime_service.tick_all_active_runtimes``
    so it is testable without Celery. No retries here: beat re-fires
    on the schedule anyway, and one bad runtime never stops the
    sweep (the service records it in "failed"). This is a LOGICAL
    loop, not a ``while True``: each beat fire is one tick, each tick
    dispatches at most one round execution per runtime, and the
    runtime deactivates itself after MISSION_RUNTIME_ACTIVE_MAX_RUNS
    rounds or when its setup list is exhausted.
    """
    db = SessionLocal()
    try:
        from app.services import mission_runtime_service

        summary = mission_runtime_service.tick_all_active_runtimes(db)
        if summary["rounds"]:
            logger.info(
                "Active runtimes ticked: %d round(s) dispatched: %s",
                len(summary["rounds"]),
                summary["rounds"],
            )
        if summary["failed"]:
            logger.warning("Active runtime tick failures: %s", summary["failed"])
        return summary
    finally:
        db.close()


@celery_app.task(
    bind=True,
    name="app.worker.tasks.flush_router_pending",
    max_retries=3,
    default_retry_delay=60,
)
def flush_router_pending(
    self, mission_id: str, session_id: str, user_id: str | None = None
) -> dict:
    """Flush held router turns for one session into a single execution.

    Scheduled by the router's hold node (``countdown=hold_seconds``).
    Empty pending is the cheap exit — no DB, no graph (the common path
    for over-scheduled flushes, e.g. a turn that executed early). A
    missing mission or a disabled router is a config state, not a
    transient failure: no retry, pending expires by TTL. Transient
    failures retry 3x60s; the pending list is only cleared after a
    successful ``create_execution``, so a retry re-attempts the same
    flush. No FAILED row is persisted (a flush is not an execution).
    """
    from runtime.harness.registry import effective_harness
    from runtime.router import (
        RouterDeps,
        build_router_graph,
        initial_state,
        invoke_router_graph_sync,
    )
    from runtime.router.errors import RouterValidationError
    from runtime.router.pending import broker_redis, read_turns
    from runtime.tracing import mlflow_router_trace, set_router_trace_result

    try:
        pending = read_turns(mission_id, session_id, client=broker_redis())
    except Exception as exc:  # noqa: BLE001 — transient Redis failure
        if self.request.retries < self.max_retries:
            raise self.retry(exc=exc, countdown=60) from exc
        logger.error("flush_router_pending: Redis still down: %s", exc)
        raise
    if not pending:
        return {"flushed": False, "reason": "empty"}
    db = SessionLocal()
    try:
        mission = mission_service.get_mission(db, mission_id)
        if mission is None:
            logger.warning(
                "flush_router_pending: mission %s gone; pending left to TTL",
                mission_id,
            )
            return {"flushed": False, "reason": "mission_not_found"}
        router_config = effective_harness(mission.id, mission.execution_config).router
        if not router_config.enabled:
            logger.warning(
                "flush_router_pending: router disabled for %s; pending left to TTL",
                mission_id,
            )
            return {"flushed": False, "reason": "router_disabled"}
        state = initial_state(
            mission_id=mission_id,
            mission=mission_service.mission_to_dict(mission),
            router_config=router_config,
            session_id=session_id,
            message_text="",
            chat_id="",
            user_id=user_id,
            flush=True,
        )
        try:
            # The flush is a router turn too (decision: execute) — it
            # gets the same MLflow trace as an endpoint route, so the
            # held turns' execution links back to the session.
            with mlflow_router_trace(session_id, mission_id) as trace_span:
                # Phase E: the graph's nodes are async — the sync
                # Celery task runs them via the sync wrapper
                # (asyncio.run under the hood; no loop runs here).
                final = invoke_router_graph_sync(build_router_graph(RouterDeps(db=db)), state)
                set_router_trace_result(
                    trace_span,
                    decision="execute",
                    flow_id=final.get("flow_id"),
                    execution_id=final.get("execution_id"),
                )
        except RouterValidationError as exc:
            # Non-transient: the merged input fails Layer-1; retrying
            # fails the same way. Pending expires by TTL; the next
            # turn of the session merges what is left.
            logger.warning(
                "flush_router_pending: merged input invalid for %s: %s",
                session_id,
                exc.problems,
            )
            return {"flushed": False, "reason": "invalid_input"}
        except Exception as exc:  # noqa: BLE001 — transient (broker/Redis)
            if self.request.retries < self.max_retries:
                raise self.retry(exc=exc, countdown=60) from exc
            logger.error("flush_router_pending: still failing for %s: %s", session_id, exc)
            raise
        if final.get("execution_id") is None and not final.get("duplicate_suppressed"):
            # Pending vanished between the read and the invoke (another
            # flush / turn executed first) — nothing to do.
            logger.info("flush_router_pending: nothing to flush for %s", session_id)
            return {"flushed": False, "reason": "empty"}
        logger.info(
            "flush_router_pending mission=%s session=%s execution_id=%s duplicate_suppressed=%s",
            mission_id,
            session_id,
            final.get("execution_id"),
            bool(final.get("duplicate_suppressed")),
        )
        return {
            "flushed": True,
            "execution_id": final.get("execution_id"),
            "duplicate_suppressed": bool(final.get("duplicate_suppressed")),
        }
    finally:
        db.close()
