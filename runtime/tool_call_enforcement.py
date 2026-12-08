"""Tool-call enforcement — ``ToolEntry.timeout_seconds`` / ``retry_count``.

Until now both fields were declared (``runtime/tools/registry.py``)
and surfaced in the API/catalog, but no code read them: a tool call
could hang past its timeout and was never retried. This module is the
single enforcement point, used by ``HookMiddleware.wrap_tool_call``
and ``awrap_tool_call`` (``runtime/hooks/middleware.py``) — every
Deep Agent tool call, main agent, worker subagent and flow agent
alike, goes through one of those two twins, so enforcing here covers
all paths with no per-tool changes. ``ToolCallCap``
(``runtime/subgraph/common.py``) sits OUTSIDE the hook middleware,
so a retry inside here does not consume extra ToolCallCap budget:
the cap counts one logical call, however many attempts it took.

Semantics (decided 2026-12-08, work item 3):

* ``timeout_seconds`` is a PER-ATTEMPT wall-clock budget, not a
  total: a read tool with ``retry_count=1`` and a 60s timeout may
  take up to 120s wall across its two attempts. ``retry_count`` is
  the number of RETRIES after the first attempt, so the default
  ``retry_count=1`` means at most 2 attempts. Both defaults
  (60s / 1) match the ``ToolEntry`` defaults, so a tool that sets
  neither behaves exactly as before, minus hanging forever.
* Timeout mechanism — sync: the handler runs in a one-worker
  ``ThreadPoolExecutor`` and ``Future.result(timeout=...)`` raises
  past the budget. ``signal`` was rejected: it only works on the
  main thread and the agent runs on Celery/worker threads, and an
  alarm would interrupt the whole process, not one call. Async:
  ``asyncio.wait_for`` cancels the awaited handler past the budget.
* Timeout/retry CANNOT guarantee the tool did not run. On a sync
  timeout the orphan thread keeps running in the background
  (Python cannot kill a thread); on an async timeout a coroutine
  that swallows cancellation keeps running too. The error the
  agent sees is therefore "timed out, outcome unknown".
* Retry applies ONLY to transient exceptions: timeouts (including
  our own ``ToolCallTimeoutError``) and transport failures
  (``TimeoutError`` / ``ConnectionError`` and the equivalent
  timeout/connect classes of httpx/requests/aiohttp, matched by
  class name so no hard dependency is needed). A tool that
  RETURNS an error ``ToolMessage`` is a completed call and is never
  retried, and a non-transient exception (``ValueError``, a
  business/rule error, an HTTP status the tool chose to raise) is
  never retried — the last error is returned as the tool result,
  never swallowed.
* Double-send protection — write tools (``read_only=False``) are
  NEVER retried, even on a transient error, because a timeout or a
  connection reset after the server processed the request is
  indistinguishable from "never sent": retrying
  ``lark_send_message`` could deliver the message twice. Unknown
  tools (no registry entry) are treated as writes: fail-closed,
  no retry. Read tools (``read_only=True``) are safe to retry by
  the registry's own contract — they have no side effects — so
  they get the full ``retry_count`` on transient errors only.
"""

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
    """A tool call exceeded its per-attempt ``timeout_seconds``.

    Subclasses ``TimeoutError`` so existing ``except TimeoutError``
    handlers keep working. The outcome is UNKNOWN: the timed-out
    attempt may still be running (sync orphan thread / async task
    that swallowed cancellation) and may yet complete its side
    effect — callers must not assume it did not run.
    """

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
    """Resolve a registry entry (or None) into enforced limits.

    ``None`` (unknown tool — e.g. a flow-internal tool with no
    registry entry) is fail-closed: the default timeout still
    applies, but ``retry_count`` is forced to 0, as for a write.
    A non-positive timeout is a config error and falls back to the
    default instead of disabling the timeout.
    """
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
    """True only for transport-level failures worth retrying.

    Timeouts and connection failures: the call may never have
    reached the tool, or reached it and the reply was lost — both
    are retryable for a side-effect-free read. Everything else
    (business errors, validation, HTTP statuses the tool raised
    itself) is a definitive answer and is not retried.
    """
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
    """Run ``call()`` once in a worker thread with a wall-clock cap.

    No ``with`` block on purpose: ``ThreadPoolExecutor.__exit__``
    waits for pending work, which would block past the timeout
    until the orphan thread finished. ``shutdown(wait=False)``
    returns immediately; the orphan thread keeps running in the
    background and is joined only at interpreter exit.
    """
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="tool-call")
    future = executor.submit(call)
    try:
        return future.result(timeout=timeout_seconds)
    except concurrent.futures.TimeoutError as exc:
        raise ToolCallTimeoutError(tool_name, timeout_seconds) from exc
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def call_with_tool_limits_sync(call, *, entry=None, tool_name: str = ""):
    """Call ``call()`` with timeout + transient-only retry (sync path).

    ``call`` is a zero-arg callable invoked fresh on every attempt
    (inside the worker thread). Returns the first successful result;
    a result that is an error ``ToolMessage`` counts as success
    (a completed call — never retried). Raises the last exception
    when attempts are exhausted or the error is not transient.
    """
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
    """Call ``call()`` with timeout + transient-only retry (async path).

    ``call`` is a zero-arg callable returning an awaitable, invoked
    fresh on every attempt. ``asyncio.wait_for`` cancels the
    attempt past the budget; a coroutine that swallows the
    cancellation keeps running in the background (same unknown-
    outcome caveat as the sync orphan thread). Same retry rule and
    same raise-the-last-error contract as the sync twin.
    """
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
