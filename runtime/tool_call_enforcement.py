"""Tool-call enforcement — ``ToolEntry.timeout_seconds`` / ``retry_count``."""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Mirrors the ToolEntry defaults in runtime/tools/registry.py — keep
# the two in sync. A tool that sets neither keeps its old behaviour,
# minus hanging forever.
DEFAULT_TOOL_TIMEOUT_SECONDS = 60
DEFAULT_TOOL_RETRY_COUNT = 1

# No-repeat rule (2026-12-10): the same tool call with the same
# arguments is denied from the 3rd identical call in one run.
MAX_IDENTICAL_TOOL_CALLS_PER_RUN = 2

# Transport-level exception class names from HTTP clients we do not
# want a hard dependency on. Matched by class name (plus the builtin
# isinstance checks in is_transient_error); message text is never
# matched, so a business error mentioning "timeout" is not retried.
_TRANSIENT_CLASS_NAMES = frozenset(
    {
        "TimeoutException",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ConnectError",
        "ClientConnectionError",
        "ClientConnectorError",
        "ServerConnectionError",
        "ServerTimeoutError",
        "ClientOSError",
    }
)


class ToolCallTimeoutError(TimeoutError):
    """A tool call exceeded its per-attempt ``timeout_seconds``."""

    def __init__(self, tool_name: str, timeout_seconds: float):
        self.tool_name = tool_name
        self.timeout_seconds = timeout_seconds
        super().__init__(
            f"Tool '{tool_name}' timed out after {timeout_seconds:g}s "
            "(outcome unknown: the attempt may still complete)"
        )


@dataclass(frozen=True)
class ToolCallLimits:
    """Resolved per-call limits for one tool."""

    timeout_seconds: float
    retry_count: int
    read_only: bool


def resolve_tool_call_limits(entry) -> ToolCallLimits:
    """Resolve a registry entry (or None) into enforced limits."""
    if entry is None:
        return ToolCallLimits(
            timeout_seconds=float(DEFAULT_TOOL_TIMEOUT_SECONDS),
            retry_count=0,
            read_only=False,
        )
    try:
        timeout = float(entry.timeout_seconds)
    except (TypeError, ValueError):
        timeout = float(DEFAULT_TOOL_TIMEOUT_SECONDS)
    if timeout <= 0:
        timeout = float(DEFAULT_TOOL_TIMEOUT_SECONDS)
    try:
        retries = int(entry.retry_count)
    except (TypeError, ValueError):
        retries = DEFAULT_TOOL_RETRY_COUNT
    return ToolCallLimits(
        timeout_seconds=timeout,
        retry_count=max(0, retries),
        read_only=bool(entry.read_only),
    )


def is_transient_error(exc: BaseException) -> bool:
    """True only for transport-level failures worth retrying."""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    cls = type(exc)
    if cls.__name__ in _TRANSIENT_CLASS_NAMES:
        return True
    return False


def _attempts(limits: ToolCallLimits) -> int:
    """Total attempts for one logical call: 1 + retries, reads only."""
    if not limits.read_only:
        return 1
    return 1 + limits.retry_count


def _run_once_sync(call, *, timeout_seconds: float, tool_name: str):
    """Run ``call()`` once in a worker thread with a wall-clock cap."""
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="tool-call")
    future = executor.submit(call)
    try:
        return future.result(timeout=timeout_seconds)
    except concurrent.futures.TimeoutError as exc:
        raise ToolCallTimeoutError(tool_name, timeout_seconds) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def call_with_tool_limits_sync(call, *, entry=None, tool_name: str = ""):
    """Call ``call()`` with timeout + transient-only retry (sync path)."""
    limits = resolve_tool_call_limits(entry)
    total = _attempts(limits)
    last_exc: Exception | None = None
    for attempt in range(1, total + 1):
        try:
            return _run_once_sync(
                call,
                timeout_seconds=limits.timeout_seconds,
                tool_name=tool_name,
            )
        except Exception as exc:  # noqa: BLE001 — retry decision below
            last_exc = exc
            if attempt >= total or not is_transient_error(exc):
                raise
            logger.info(
                "Tool '%s': transient failure (%s), retry %d/%d",
                tool_name,
                exc,
                attempt,
                limits.retry_count,
            )
    # Unreachable: the loop always returns or raises.
    assert last_exc is not None  # noqa: S101 — loop invariant
    raise last_exc


async def call_with_tool_limits_async(call, *, entry=None, tool_name: str = ""):
    """Call ``call()`` with timeout + transient-only retry (async path)."""
    limits = resolve_tool_call_limits(entry)
    total = _attempts(limits)
    last_exc: Exception | None = None
    for attempt in range(1, total + 1):
        try:
            return await asyncio.wait_for(call(), timeout=limits.timeout_seconds)
        except asyncio.TimeoutError as exc:
            last_exc = ToolCallTimeoutError(tool_name, limits.timeout_seconds)
            if attempt >= total:
                raise last_exc from exc
            logger.info(
                "Tool '%s': timed out after %gs, retry %d/%d",
                tool_name,
                limits.timeout_seconds,
                attempt,
                limits.retry_count,
            )
        except Exception as exc:  # noqa: BLE001 — retry decision below
            last_exc = exc
            if attempt >= total or not is_transient_error(exc):
                raise
            logger.info(
                "Tool '%s': transient failure (%s), retry %d/%d",
                tool_name,
                exc,
                attempt,
                limits.retry_count,
            )
    # Unreachable: the loop always returns or raises.
    assert last_exc is not None  # noqa: S101 — loop invariant
    raise last_exc
