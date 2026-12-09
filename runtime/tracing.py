"""Execution tracing context: LangSmith metadata/tags + MLflow run tags."""

from __future__ import annotations

import contextlib
import logging
from typing import Iterator

from infra.mlflow_setup import is_mlflow_tracing_enabled

logger = logging.getLogger(__name__)


def build_run_metadata(
    execution_id: str,
    mission_id: str,
    agent_id: str | None = None,
    session_id: str | None = None,
) -> dict[str, str]:
    """LangSmith run metadata for one execution."""
    metadata: dict[str, str] = {"execution_id": execution_id}
    if mission_id:
        metadata["mission_id"] = mission_id
    if agent_id:
        metadata["agent_id"] = agent_id
    if session_id:
        metadata["session_id"] = session_id
    return metadata


def build_run_tags(
    mission_id: str,
    agent_id: str | None = None,
    session_id: str | None = None,
) -> list[str]:
    """LangSmith run tags for one execution (``key:value`` form)."""
    tags: list[str] = []
    if mission_id:
        tags.append(f"mission:{mission_id}")
    if agent_id:
        tags.append(f"agent:{agent_id}")
    if session_id:
        tags.append(f"session:{session_id}")
    return tags


@contextlib.contextmanager
def mlflow_router_trace(
    session_id: str, mission_id: str
) -> Iterator[object | None]:
    """One MLflow trace per router turn (all three decisions)."""
    if not is_mlflow_tracing_enabled():
        yield None
        return
    try:
        import mlflow
    except Exception as exc:  # noqa: BLE001 — tracing must never break the app
        logger.warning("MLflow unavailable (%s); router turn untraced.", exc)
        yield None
        return
    span_cm = None
    try:
        span_cm = mlflow.start_span(
            name="router.route",
            attributes={
                "component": "router",
                "mission_id": mission_id,
                "session_id": session_id,
            },
        )
        span = span_cm.__enter__()
        try:
            mlflow.update_current_trace(
                session_id=session_id, tags={"mission_id": mission_id}
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not tag router trace (%s).", exc)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not start router trace (%s).", exc)
        yield None
        return
    try:
        yield span
    finally:
        # End the span by hand (same reason as mlflow_execution_run).
        try:
            span_cm.__exit__(None, None, None)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not end router trace (%s).", exc)


def set_router_trace_result(
    span: object | None,
    *,
    decision: str,
    flow_id: str | None = None,
    execution_id: str | None = None,
    ms: float | None = None,
) -> None:
    """Record the router decision on a live router trace."""
    if span is None:
        return
    try:
        span.set_attribute("decision", decision)
        if flow_id:
            span.set_attribute("flow_id", flow_id)
        if execution_id:
            span.set_attribute("execution_id", execution_id)
        if ms is not None:
            span.set_attribute("duration_ms", round(float(ms), 1))
        tags = {"decision": decision}
        if flow_id:
            tags["flow_id"] = flow_id
        if execution_id:
            tags["execution_id"] = execution_id
        import mlflow

        mlflow.update_current_trace(tags=tags)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not record router trace result (%s).", exc)


@contextlib.contextmanager
def mlflow_execution_run(
    execution_id: str,
    mission_id: str,
    agent_id: str | None = None,
    session_id: str | None = None,
) -> Iterator[object | None]:
    """Open one nested MLflow run per execution, tagged for traceability."""
    if not is_mlflow_tracing_enabled():
        yield None
        return
    try:
        import mlflow
    except Exception as exc:  # noqa: BLE001 — tracing must never break the app
        logger.warning("MLflow unavailable (%s); running without run tags.", exc)
        yield None
        return
    active = None
    try:
        active = mlflow.start_run(
            run_name=f"execution-{execution_id}", nested=True
        )
        run = active.__enter__()
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "Could not start MLflow execution run for %s (%s); "
            "continuing without run tags.",
            execution_id,
            exc,
        )
        yield None
        return
    try:
        try:
            mlflow.set_tag("execution_id", execution_id)
            mlflow.set_tag("mission_id", mission_id)
            if agent_id:
                mlflow.set_tag("agent_id", agent_id)
            if session_id:
                mlflow.set_tag("session_id", session_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Could not tag MLflow execution run for %s (%s); "
                "the run still exists under its name.",
                execution_id,
                exc,
            )
        yield run
    finally:
        # End the run by hand instead of `with mlflow.start_run(...)` so
        # a teardown failure (tracking server down) cannot mask the
        # execution's own error or result.
        try:
            active.__exit__(None, None, None)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "MLflow end_run failed for %s (%s); ignoring.", execution_id, exc
            )
