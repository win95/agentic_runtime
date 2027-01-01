"""Human-in-the-loop interrupts (MDA ``interrupt_on``)."""

from __future__ import annotations

import contextlib
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Execution status for a run paused on a human decision. Stored in
# Execution.status (a free string column, no migration) and in
# MissionState["status"]; the worker leaves finished_at unset while
# the run waits.
INTERRUPTED = "INTERRUPTED"

ALLOWED_DECISIONS = ("approve", "reject")
# What the agent reads in place of a rejected call's result.
REJECT_MESSAGE = (
    "Rejected by human reviewer. The tool did not run. Do not call it again "
    "for this request: answer with what you already have and say what is "
    "missing because of the rejection."
)
# YAML InterruptOnConfig keys (``when`` is a callable — not from YAML).
_CONFIG_KEYS = ("allowed_decisions", "description")


def parse_interrupt_on(raw: Any) -> dict[str, Any] | None:
    """Normalize ``execution.interrupt_on`` into a ``create_deep_agent`` mapping."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("execution.interrupt_on must be a mapping of tool name to true/config")
    normalized: dict[str, Any] = {}
    for name, value in raw.items():
        if not isinstance(name, str) or not name:
            raise ValueError("execution.interrupt_on keys must be non-empty tool names")
        if value is True:
            normalized[name] = True
        elif isinstance(value, dict):
            unknown = sorted(set(value) - set(_CONFIG_KEYS))
            if unknown:
                raise ValueError(
                    f"interrupt_on[{name}] has unsupported keys: {unknown} "
                    "(only allowed_decisions and description come from YAML)"
                )
            decisions = value.get("allowed_decisions")
            if decisions is not None:
                if not isinstance(decisions, list) or not decisions:
                    raise ValueError(
                        f"interrupt_on[{name}].allowed_decisions must be a non-empty list"
                    )
                bad = [d for d in decisions if d not in ALLOWED_DECISIONS]
                if bad:
                    raise ValueError(
                        f"interrupt_on[{name}] has unsupported decisions: {bad} "
                        f"(v1 supports {list(ALLOWED_DECISIONS)})"
                    )
            normalized[name] = dict(value)
        else:
            raise ValueError(
                f"interrupt_on[{name}] must be true or a config mapping, got {value!r}"
            )
    return normalized or None


def extract_interrupt_requests(interrupt_value: Any) -> list[dict[str, Any]]:
    """Turn an ``__interrupt__`` value into plain pending-call dicts."""
    requests: list[dict[str, Any]] = []
    value = interrupt_value
    if isinstance(value, list):
        for item in value:
            inner = getattr(item, "value", item)
            requests.extend(extract_interrupt_requests(inner))
        return requests
    if isinstance(value, dict) and isinstance(value.get("requests"), list):
        for req in value["requests"]:
            if isinstance(req, dict) and isinstance(req.get("tool"), str):
                args = req.get("args") or {}
                if not isinstance(args, dict):
                    args = {"value": str(args)}
                requests.append({"tool": req["tool"], "args": args})
        return requests
    action_requests = getattr(value, "action_requests", None)
    if action_requests is None and isinstance(value, dict):
        action_requests = value.get("action_requests")
    for req in action_requests or []:
        if isinstance(req, dict):
            name = req.get("name")
            args = req.get("args") or {}
        else:
            name = getattr(req, "name", None)
            args = getattr(req, "args", None) or {}
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(args, dict):
            args = {"value": str(args)}
        requests.append({"tool": name, "args": args})
    return requests


def rejected_since_last_prompt(messages: list[Any]) -> bool:
    """Whether a human rejected a tool call after the last human message."""
    from langchain_core.messages import HumanMessage, ToolMessage

    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return False
        # langchain prefixes the message with "User rejected the tool call ...".
        if (
            isinstance(message, ToolMessage)
            and message.status == "error"
            and str(message.content).endswith(REJECT_MESSAGE)
        ):
            return True
    return False


def interrupt_payload(requests: list[dict[str, Any]]) -> dict[str, Any]:
    """The payload stored in state["interrupt"] and the result."""
    return {
        "requests": requests,
        "allowed_decisions": list(ALLOWED_DECISIONS),
    }


def build_resume_command(decision: str, request_count: int):
    """Build ``Command(resume=HITLResponse(...))`` for a decision."""
    if decision not in ALLOWED_DECISIONS:
        raise ValueError(f"resume decision must be one of {list(ALLOWED_DECISIONS)}")
    if request_count < 1:
        raise ValueError("cannot resume: no pending interrupted calls")
    from langchain.agents.middleware.human_in_the_loop import (
        ApproveDecision,
        HITLResponse,
        RejectDecision,
    )
    from langgraph.types import Command

    if decision == "approve":
        decisions = [ApproveDecision(type="approve") for _ in range(request_count)]
    else:
        decisions = [
            RejectDecision(type="reject", message=REJECT_MESSAGE)
            for _ in range(request_count)
        ]
    return Command(resume=HITLResponse(decisions=decisions))


_memory_checkpointer: Any | None = None


def _memory_checkpointer_singleton() -> Any:
    """Process-local InMemorySaver shared by pause and resume (dev/test only)."""
    global _memory_checkpointer
    if _memory_checkpointer is None:
        from langgraph.checkpoint.memory import InMemorySaver

        _memory_checkpointer = InMemorySaver()
    return _memory_checkpointer


@contextlib.asynccontextmanager
async def interrupt_checkpointer_async():
    """Async twin of :func:`interrupt_checkpointer` (deep-agent checkpointer)."""
    from runtime.mission_graph import get_checkpointer_async

    async with get_checkpointer_async() as checkpointer:
        if checkpointer is not None:
            yield checkpointer
            return
    from infra.config import settings

    if settings.environment in ("dev", "test") or "PYTEST_CURRENT_TEST" in os.environ:
        logger.warning(
            "interrupt_on: no Postgres checkpointer; using process-local "
            "memory checkpointer (resume only works in this process)"
        )
        yield _memory_checkpointer_singleton()
        return
    yield None


def agent_thread_id(execution_id: str, runtime_thread_id: str | None = None) -> str:
    """Stable thread id for a run's deep agent (pause and resume must match)."""
    if runtime_thread_id:
        return f"{runtime_thread_id}:deep-agent"
    return f"{execution_id}:deep-agent"
