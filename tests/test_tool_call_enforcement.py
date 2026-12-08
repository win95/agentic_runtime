"""ToolEntry timeout/retry enforcement + seed-time max_calls validation.

Enforcement lives in HookMiddleware (wrap_tool_call / awrap_tool_call),
driven by runtime/tool_call_enforcement.py. These tests drive the
middleware directly with scripted handlers — no LLM, no live DB, no
real network — and assert on handler call counts, which is the
observable proof for the retry/double-send rules:

* timeout — a slow tool returns a "timed out" error ToolMessage and
  the test returns in well under the handler's sleep (no hang);
* retry — a read tool failing transiently (ConnectionError) is tried
  again and succeeds on attempt 2; failing every attempt returns
  the LAST error (never swallowed);
* no double-send — a WRITE tool (read_only=False) is executed exactly
  ONCE even on a transient failure, and an unknown tool (no registry
  entry) is treated the same fail-closed way; a completed call that
  returns an error ToolMessage is never retried either.
"""

from __future__ import annotations

import asyncio
import time

import pytest
from langchain.agents.middleware import ToolCallRequest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool as langchain_tool

from runtime.hooks.middleware import HookMiddleware
from runtime.hooks.registry import HookRegistry
from runtime.tool_call_enforcement import (
    ToolCallTimeoutError,
    is_transient_error,
    resolve_tool_call_limits,
)
from runtime.tools.registry import ToolEntry
from runtime.tools.registry import registry as tool_registry
from seeds.load_missions import _validate_tool_budget_max_calls

READ_TOOL = "fake_read_tool"
WRITE_TOOL = "fake_write_tool"
UNKNOWN_TOOL = "no_such_tool_xyz"


@langchain_tool
def fake_read_tool() -> str:
    """Fake read tool (stand-in for a registered builtin read)."""
    return "ok"


@langchain_tool
def fake_write_tool() -> str:
    """Fake write tool (stand-in for e.g. lark_send_message)."""
    return "ok"


@pytest.fixture()
def fake_tools():
    """Register the fakes with test-fast limits; restore afterwards."""
    previous = {name: tool_registry.get(name) for name in (READ_TOOL, WRITE_TOOL)}
    tool_registry.register(
        fake_read_tool,
        capability="test",
        timeout_seconds=0.2,
        retry_count=1,
        read_only=True,
    )
    tool_registry.register(
        fake_write_tool,
        capability="test",
        timeout_seconds=0.2,
        retry_count=1,
        read_only=False,
    )
    yield
    for name, entry in previous.items():
        if entry is None:
            tool_registry._tools.pop(name, None)
        else:
            tool_registry._tools[name] = entry


def _req(name: str, call_id: str) -> ToolCallRequest:
    ai = AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {}, "id": call_id}],
    )
    return ToolCallRequest(
        tool_call={"name": name, "args": {}, "id": call_id},
        tool=None,
        state={"messages": [AIMessage(content="hi"), ai]},
        runtime=None,
    )


def _middleware() -> HookMiddleware:
    return HookMiddleware(
        HookRegistry(),
        execution_id="e1",
        mission_id="m",
    )


class ScriptedHandler:
    """Sync handler playing back a script of actions per call.

    Actions: "ok" | "sleep:<seconds>" | "raise:ConnectionError" |
    "raise:ValueError" | "error-result" (an error ToolMessage).
    """

    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = 0

    def __call__(self, request):
        self.calls += 1
        call_id = str((request.tool_call or {}).get("id"))
        action = self.actions.pop(0) if self.actions else "ok"
        if action == "ok":
            return ToolMessage(content="ok", tool_call_id=call_id)
        if action == "error-result":
            return ToolMessage(content="tool failed: boom", tool_call_id=call_id, status="error")
        if action.startswith("sleep:"):
            time.sleep(float(action.split(":", 1)[1]))
            return ToolMessage(content="slow-ok", tool_call_id=call_id)
        if action.startswith("raise:"):
            kind = action.split(":", 1)[1]
            if kind == "ConnectionError":
                raise ConnectionError("boom: connection reset")
            if kind == "ValueError":
                raise ValueError("boom: bad input")
            raise RuntimeError(f"unknown scripted error {kind}")
        raise RuntimeError(f"unknown scripted action {action}")


class AsyncScriptedHandler(ScriptedHandler):
    """Async twin: same script, sleeps via asyncio.sleep."""

    async def __call__(self, request):  # noqa: D102 — scripted twin
        self.calls += 1
        call_id = str((request.tool_call or {}).get("id"))
        action = self.actions.pop(0) if self.actions else "ok"
        if action == "ok":
            return ToolMessage(content="ok", tool_call_id=call_id)
        if action == "error-result":
            return ToolMessage(content="tool failed: boom", tool_call_id=call_id, status="error")
        if action.startswith("sleep:"):
            await asyncio.sleep(float(action.split(":", 1)[1]))
            return ToolMessage(content="slow-ok", tool_call_id=call_id)
        if action.startswith("raise:"):
            kind = action.split(":", 1)[1]
            if kind == "ConnectionError":
                raise ConnectionError("boom: connection reset")
            if kind == "ValueError":
                raise ValueError("boom: bad input")
            raise RuntimeError(f"unknown scripted error {kind}")
        raise RuntimeError(f"unknown scripted action {action}")


# -- limit resolution ---------------------------------------------------


def test_resolve_defaults_match_tool_entry():
    entry = ToolEntry(name="t", description="", capability="c")
    limits = resolve_tool_call_limits(entry)
    assert limits.timeout_seconds == 60
    assert limits.retry_count == 1
    assert limits.read_only is True


def test_resolve_unknown_tool_is_fail_closed_no_retry():
    limits = resolve_tool_call_limits(None)
    assert limits.timeout_seconds == 60
    assert limits.retry_count == 0
    assert limits.read_only is False


def test_is_transient_error_only_transport_failures():
    assert is_transient_error(ToolCallTimeoutError("t", 1))
    assert is_transient_error(TimeoutError("t"))
    assert is_transient_error(ConnectionError("reset"))
    assert is_transient_error(ConnectionResetError("reset"))
    assert not is_transient_error(ValueError("bad input"))
    assert not is_transient_error(RuntimeError("boom"))


# -- sync: timeout ------------------------------------------------------


def test_sync_timeout_returns_error_without_hanging(fake_tools):
    """Slow tool (sleeps 1s) with a 0.2s timeout: error, fast return."""
    mw = _middleware()
    handler = ScriptedHandler(["sleep:1.0", "sleep:1.0"])
    started = time.monotonic()
    result = mw.wrap_tool_call(_req(READ_TOOL, "c1"), handler)
    elapsed = time.monotonic() - started
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "timed out" in str(result.content)
    assert elapsed < 0.8, f"took {elapsed:.2f}s — the timeout did not bound it"
    # Timeout is transient for a READ tool, so it is retried once
    # (retry_count=1): the second attempt also sleeps past the budget.
    assert handler.calls == 2


def test_sync_timeout_write_tool_runs_exactly_once(fake_tools):
    """A write tool that times out is NOT retried: outcome unknown,
    a second attempt could double-send."""
    mw = _middleware()
    handler = ScriptedHandler(["sleep:1.0", "ok"])
    result = mw.wrap_tool_call(_req(WRITE_TOOL, "c1"), handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "timed out" in str(result.content)
    assert handler.calls == 1


# -- sync: retry --------------------------------------------------------


def test_sync_retry_transient_then_success(fake_tools):
    mw = _middleware()
    handler = ScriptedHandler(["raise:ConnectionError", "ok"])
    result = mw.wrap_tool_call(_req(READ_TOOL, "c1"), handler)
    assert isinstance(result, ToolMessage)
    assert result.status != "error"
    assert result.content == "ok"
    assert handler.calls == 2


def test_sync_retry_exhausted_returns_last_error(fake_tools):
    mw = _middleware()
    handler = ScriptedHandler(["raise:ConnectionError", "raise:ConnectionError"])
    result = mw.wrap_tool_call(_req(READ_TOOL, "c1"), handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "connection reset" in str(result.content)
    assert handler.calls == 2  # 1 first attempt + 1 retry, then stops


def test_sync_non_transient_error_is_not_retried(fake_tools):
    mw = _middleware()
    handler = ScriptedHandler(["raise:ValueError", "ok"])
    result = mw.wrap_tool_call(_req(READ_TOOL, "c1"), handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "bad input" in str(result.content)
    assert handler.calls == 1


def test_sync_write_tool_is_never_retried(fake_tools):
    """The double-send proof: a write tool failing transiently runs
    exactly once — retrying could deliver the write twice (the first
    attempt may have landed and only its reply was lost)."""
    mw = _middleware()
    handler = ScriptedHandler(["raise:ConnectionError", "ok"])
    result = mw.wrap_tool_call(_req(WRITE_TOOL, "c1"), handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "connection reset" in str(result.content)
    assert handler.calls == 1


def test_sync_error_tool_message_is_not_retried(fake_tools):
    """A completed call returning an error result is not retried."""
    mw = _middleware()
    handler = ScriptedHandler(["error-result", "ok"])
    result = mw.wrap_tool_call(_req(READ_TOOL, "c1"), handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert handler.calls == 1


def test_sync_unknown_tool_is_never_retried(fake_tools):
    """No registry entry: fail-closed, exactly one attempt."""
    mw = _middleware()
    handler = ScriptedHandler(["raise:ConnectionError", "ok"])
    result = mw.wrap_tool_call(_req(UNKNOWN_TOOL, "c1"), handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert handler.calls == 1


# -- async twin ---------------------------------------------------------


async def test_async_timeout_returns_error_without_hanging(fake_tools):
    mw = _middleware()
    handler = AsyncScriptedHandler(["sleep:1.0", "sleep:1.0"])
    started = time.monotonic()
    result = await mw.awrap_tool_call(_req(READ_TOOL, "c1"), handler)
    elapsed = time.monotonic() - started
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "timed out" in str(result.content)
    assert elapsed < 0.8, f"took {elapsed:.2f}s — the timeout did not bound it"
    assert handler.calls == 2  # transient timeout retried once (read)


async def test_async_retry_transient_then_success(fake_tools):
    mw = _middleware()
    handler = AsyncScriptedHandler(["raise:ConnectionError", "ok"])
    result = await mw.awrap_tool_call(_req(READ_TOOL, "c1"), handler)
    assert isinstance(result, ToolMessage)
    assert result.status != "error"
    assert result.content == "ok"
    assert handler.calls == 2


async def test_async_retry_exhausted_returns_last_error(fake_tools):
    mw = _middleware()
    handler = AsyncScriptedHandler(["raise:ConnectionError", "raise:ConnectionError"])
    result = await mw.awrap_tool_call(_req(READ_TOOL, "c1"), handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert "connection reset" in str(result.content)
    assert handler.calls == 2


async def test_async_write_tool_is_never_retried(fake_tools):
    """Async twin of the double-send proof: one execution only."""
    mw = _middleware()
    handler = AsyncScriptedHandler(["raise:ConnectionError", "ok"])
    result = await mw.awrap_tool_call(_req(WRITE_TOOL, "c1"), handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert handler.calls == 1


async def test_async_non_transient_error_is_not_retried(fake_tools):
    mw = _middleware()
    handler = AsyncScriptedHandler(["raise:ValueError", "ok"])
    result = await mw.awrap_tool_call(_req(READ_TOOL, "c1"), handler)
    assert isinstance(result, ToolMessage)
    assert result.status == "error"
    assert handler.calls == 1


# -- seed-time max_calls validation (STRICT) ----------------------------


def test_seed_max_calls_accepts_builtin_and_mcp_keys():
    """The live mission's keys: 7 builtin + 10 MCP at 10/run."""
    _validate_tool_budget_max_calls(
        {
            "lark_send_message": 5,
            "lark_sync_tasklist_members": 50,
            "lark_list_tasklists": 10,
            "lark_list_tasklist_tasks": 10,
            "lark_get_task": 10,
            "lark_get_group": 10,
            "lark_get_history": 10,
            "lark_list_base_tables": 10,
            "lark_search_base_records": 10,
            "search_worker_documents": 10,
            "rag_hybrid_search": 10,
            "rag_vector_search": 10,
        },
        source="mission agent_lark_me_mission",
    )


def test_seed_max_calls_rejects_unknown_key_naming_it():
    with pytest.raises(ValueError, match="lark_send_mesage"):
        _validate_tool_budget_max_calls(
            {"lark_send_mesage": 5},
            source="mission agent_lark_me_mission",
        )


def test_seed_max_calls_empty_is_fine():
    _validate_tool_budget_max_calls({}, source="mission system_admin")


def test_seed_load_mission_file_rejects_typo_key(tmp_path):
    """End to end through load_mission_file: a typo'd max_calls key
    fails the seed loudly instead of silently capping nothing."""
    import pathlib

    from seeds import load_missions

    src = (
        pathlib.Path(load_missions.__file__).resolve().parent
        / "missions"
        / "agent_lark_me_mission.yaml"
    )
    bad = tmp_path / "agent_lark_me_mission.yaml"
    bad.write_text(
        src.read_text(encoding="utf-8").replace("lark_send_message: 5", "lark_send_mesage: 5", 1),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="lark_send_mesage"):
        load_missions.load_mission_file(bad)


def test_seed_load_mission_file_accepts_live_mission(tmp_path):
    """The live mission file (incl. its 10 MCP caps) seeds cleanly
    under STRICT validation — no key is unknown."""
    import pathlib

    from seeds import load_missions

    src = (
        pathlib.Path(load_missions.__file__).resolve().parent
        / "missions"
        / "agent_lark_me_mission.yaml"
    )
    copy = tmp_path / "agent_lark_me_mission.yaml"
    copy.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    row = load_missions.load_mission_file(copy)
    assert (
        row["execution_config"]["harness"]["tool_budget"]["max_calls"]["lark_list_tasklists"] == 10
    )
