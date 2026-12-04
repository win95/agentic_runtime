"""LangChain callback handler: token usage + tool-call audit rows.

Attached per Deep Agent run (see ``deep_agent_node`` in
``runtime/mission_graph.py``). Token counts come only from the provider
(``response.llm_output["token_usage"]``); when the provider reports no
usage the counts stay NULL with ``usage_source="missing"`` — counts are
never estimated or invented, and no cost is ever recorded.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import ToolMessage
from langchain_core.outputs import LLMResult

from app import models

logger = logging.getLogger(__name__)

MAX_ARGS_CHARS = 2000
REDACTED = "[redacted]"
_SECRET_KEY_PARTS = ("key", "token", "password", "secret")


def _is_secret_key(key: str) -> bool:
    lowered = key.lower()
    return any(part in lowered for part in _SECRET_KEY_PARTS)


def redact_value(value: Any) -> Any:
    """Recursively replace values of secret-looking keys with [redacted]."""
    if isinstance(value, dict):
        return {
            k: (REDACTED if _is_secret_key(str(k)) else redact_value(v))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_value(v) for v in value]
    return value


def truncate_args(args: Any) -> str | None:
    """Serialize tool input to a redacted string of at most 2000 chars.

    Accepts a dict, a JSON string, or anything else; secrets are redacted
    before truncation. Returns None for a None input.
    """
    if args is None:
        return None
    if isinstance(args, dict):
        text = json.dumps(redact_value(args), ensure_ascii=False, default=str)
    elif isinstance(args, str):
        try:
            parsed = json.loads(args)
        except (ValueError, TypeError):
            text = args
        else:
            if isinstance(parsed, (dict, list)):
                text = json.dumps(redact_value(parsed), ensure_ascii=False, default=str)
            else:
                text = args
    else:
        text = json.dumps(redact_value(args), ensure_ascii=False, default=str)
    return text[:MAX_ARGS_CHARS]


def _tool_message_text(message: ToolMessage) -> str:
    """Content of a ToolMessage as plain text (blocks joined)."""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "".join(parts)
    return str(content) if content is not None else ""


def _tool_error_text(output: Any) -> str | None:
    """Error text of a tool result, in the shape the audit sees it.

    In a real agent run ``on_tool_end`` receives a ``ToolMessage``:
    ``langchain_core.tools.base._format_output`` wraps the tool's raw
    output whenever the call carries a tool_call_id — every
    agent-driven call (verified live against the installed
    langchain-core: a dict-returning tool invoked via a ToolNode
    arrives as ``ToolMessage(content='{"error": ...}',
    status='success')``). The Lark tools report failures as an
    ``{"error": ...}`` dict, stringified to JSON by ``_stringify``,
    so the check must unwrap the message and parse the content. A
    ``ToolMessage`` with ``status == "error"`` (a handled tool
    exception) is an error too. Plain dicts (a direct ``tool.invoke``
    without a tool_call_id) and JSON strings are handled the same way.
    """
    if isinstance(output, ToolMessage):
        if output.status == "error":
            return _tool_message_text(output) or "tool error"
        return _tool_error_text(_tool_message_text(output))
    if isinstance(output, dict):
        error = output.get("error")
        return str(error) if error else None
    if isinstance(output, str):
        try:
            parsed = json.loads(output)
        except (ValueError, TypeError):
            return None
        if isinstance(parsed, dict):
            error = parsed.get("error")
            return str(error) if error else None
        return None
    return None


class TokenAuditCallbackHandler(BaseCallbackHandler):
    """Record token usage (on_llm_end) and tool calls (on_tool_*).

    One instance per run, constructed with that run's execution context.
    Every DB write is wrapped so a logging failure is swallowed, never
    raised. The LangChain run id is reused as the AuditLog row id, so a
    tool's start/end/error update the same row.
    """

    raise_error = False

    def __init__(
        self,
        execution_id: str,
        mission_id: str,
        tenant: str = "default",
        model: str | None = None,
        session_factory=None,
    ):
        super().__init__()
        self.execution_id = execution_id
        self.mission_id = mission_id
        self.tenant = tenant
        self.model = model
        # Injectable for tests; defaults to the app SessionLocal.
        self._session_factory = session_factory
        # Agent-visible (root) tool runs, by run id. A tool call fans
        # out into nested tool runs — the scope guard's inner call and
        # an MCP alias call — each firing these callbacks. Only the
        # root owns an audit row; nested runs fold into it.
        self._tool_runs: dict[UUID, dict] = {}
        self._nested: dict[UUID, UUID] = {}

    def _session(self):
        if self._session_factory is not None:
            return self._session_factory()
        from app.core.db import SessionLocal

        return SessionLocal()

    def _write(self, row) -> None:
        try:
            db = self._session()
            try:
                db.add(row)
                db.commit()
            finally:
                db.close()
        except Exception as exc:  # noqa: BLE001 — logging must never raise
            logger.warning("Middleware logging failed (non-fatal): %s", exc)

    def _finish_audit(
        self,
        run_id: UUID,
        status: str,
        duration_ms: float | None,
        tool_name: str | None,
        error: str | None = None,
        started: dict | None = None,
    ) -> None:
        try:
            db = self._session()
            try:
                row = db.get(models.AuditLog, str(run_id))
                if row is None:
                    row = models.AuditLog(
                        id=str(run_id),
                        execution_id=self.execution_id,
                        mission_id=self.mission_id,
                        tenant=self.tenant,
                        tool_name=tool_name or "unknown",
                        args_truncated=None,
                        status=status,
                    )
                    db.add(row)
                row.status = status
                row.duration_ms = duration_ms
                if started:
                    resolved = started.get("resolved_args")
                    # Only worth a column when the guard changed the call.
                    if resolved is not None and resolved != row.args_truncated:
                        row.resolved_args = resolved
                    if started.get("upstream_tool"):
                        row.upstream_tool = str(started["upstream_tool"])[:128]
                if error is not None:
                    row.error = error[:MAX_ARGS_CHARS]
                db.commit()
            finally:
                db.close()
        except Exception as exc:  # noqa: BLE001 — logging must never raise
            logger.warning("Middleware logging failed (non-fatal): %s", exc)

    # --- LLM calls: token usage ---
    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        llm_output = response.llm_output or {}
        usage = llm_output.get("token_usage") or {}
        prompt = usage.get("prompt_tokens")
        completion = usage.get("completion_tokens")
        total = usage.get("total_tokens")
        model = llm_output.get("model_name") or llm_output.get("model") or self.model
        self._write(
            models.LLMUsage(
                id=uuid.uuid4().hex,
                execution_id=self.execution_id,
                mission_id=self.mission_id,
                tenant=self.tenant,
                model=model,
                prompt_tokens=prompt,
                completion_tokens=completion,
                total_tokens=total,
                usage_source="provider" if usage else "missing",
            )
        )

    # --- Tool calls: audit trail ---
    def _root_for(self, parent_run_id: UUID | None) -> UUID | None:
        """The active root tool run a new nested tool run belongs to.

        Follows ``parent_run_id`` when it is a known tool run; a nested
        run launched from a worker thread loses its parent link, so with
        exactly one root active it belongs to that root. With several
        roots active and no parent link the run is treated as a root of
        its own (a duplicate row beats a lost one).
        """
        if parent_run_id is not None:
            if parent_run_id in self._tool_runs:
                return parent_run_id
            if parent_run_id in self._nested:
                return self._nested[parent_run_id]
        if parent_run_id is None and len(self._tool_runs) == 1:
            return next(iter(self._tool_runs))
        return None

    def on_tool_start(
        self,
        serialized: dict | None,
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        name = (serialized or {}).get("name") or "unknown"
        root_id = self._root_for(parent_run_id)
        if root_id is not None:
            self._nested[run_id] = root_id
            root = self._tool_runs[root_id]
            if name == root["tool_name"]:
                # The guard's inner call: the arguments it really ran with.
                root.setdefault("resolved_args", truncate_args(input_str))
            else:
                # A different name = the system behind the call (MCP alias).
                root["upstream_tool"] = name
            return
        self._tool_runs[run_id] = {"started_at": time.monotonic(), "tool_name": name}
        self._write(
            models.AuditLog(
                id=str(run_id),
                execution_id=self.execution_id,
                mission_id=self.mission_id,
                tenant=self.tenant,
                tool_name=name,
                args_truncated=truncate_args(input_str),
                status="started",
            )
        )

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if self._nested.pop(run_id, None) is not None:
            return
        started = self._tool_runs.pop(run_id, None)
        duration = (
            (time.monotonic() - started["started_at"]) * 1000 if started else None
        )
        # LangChain calls on_tool_end for every tool result and
        # on_tool_error only for exceptions — so a tool that returns
        # an error dict (the Lark ``{"error": ...}`` refusal pattern)
        # used to be recorded as success. An error-shaped result is
        # an error in the audit log. The result arrives as a
        # ToolMessage in real runs (see _tool_error_text).
        error_text = _tool_error_text(output)
        self._finish_audit(
            run_id,
            status="error" if error_text else "success",
            duration_ms=duration,
            tool_name=started["tool_name"] if started else None,
            started=started,
            error=error_text,
        )

    def on_tool_error(
        self,
        error: Any,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        if self._nested.pop(run_id, None) is not None:
            return
        started = self._tool_runs.pop(run_id, None)
        duration = (
            (time.monotonic() - started["started_at"]) * 1000 if started else None
        )
        self._finish_audit(
            run_id,
            status="error",
            duration_ms=duration,
            tool_name=started["tool_name"] if started else None,
            error=str(error),
            started=started,
        )
