"""Minimal MCP (streamable HTTP, JSON-RPC) client for awing-base tools.

Used by the frame (access-grant button, health) and crm-notifier. One
session per call batch; tool results are parsed from the first text block.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request

_ACCEPT = "application/json, text/event-stream"


class McpError(RuntimeError):
    """The MCP server was unreachable or answered with an error."""


def bearer(token: str) -> dict:
    """Service call: the Authorization header for a key, {} without one."""
    return {"Authorization": f"Bearer {token}"} if token else {}


class McpClient:
    def __init__(self, url: str, timeout: float = 120.0, headers: dict | None = None):
        self.url = url
        self.timeout = timeout
        self.headers = dict(headers or {})
        self._session: str | None = None
        self._id = 0

    def _post(self, body: dict, timeout: float | None = None) -> dict:
        headers = {"content-type": "application/json", "accept": _ACCEPT, **self.headers}
        if self._session:
            headers["mcp-session-id"] = self._session
        req = urllib.request.Request(
            self.url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8")
                self._session = resp.headers.get("mcp-session-id") or self._session
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise McpError(f"MCP {self.url}: {exc}") from exc
        payload = raw
        for line in raw.splitlines():
            if line.startswith("data:"):
                payload = line[5:].strip()
        return json.loads(payload) if payload.strip() else {}

    def _rpc(self, method: str, params: dict | None = None, timeout: float | None = None) -> dict:
        self._id += 1
        out = self._post({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}}, timeout)
        if out.get("error"):
            raise McpError(f"MCP {method}: {out['error']}")
        return out.get("result") or {}

    def initialize(self, timeout: float | None = None) -> None:
        self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "lark-frame", "version": "1"},
            },
            timeout,
        )
        self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, timeout)

    def call(self, tool: str, arguments: dict) -> dict:
        """Service call: one tool -> parsed JSON result (``ok``/``data``)."""
        if self._session is None:
            self.initialize()
        result = self._rpc("tools/call", {"name": tool, "arguments": arguments})
        texts = [c.get("text", "") for c in result.get("content") or [] if c.get("type") == "text"]
        if not texts:
            raise McpError(f"MCP {tool}: empty result")
        try:
            parsed = json.loads(texts[0])
        except json.JSONDecodeError as exc:
            raise McpError(f"MCP {tool}: {texts[0][:200]}") from exc
        if result.get("isError"):
            raise McpError(f"MCP {tool}: {texts[0][:300]}")
        return parsed

    def data(self, tool: str, arguments: dict) -> dict:
        """Service call: tool -> its ``data`` block; raises on ok=false."""
        out = self.call(tool, arguments)
        if isinstance(out, dict) and out.get("ok") is False:
            raise McpError(f"{tool}: {out.get('message') or out.get('error')}")
        return out.get("data", out) if isinstance(out, dict) else out


def ping(url: str, timeout: float = 3.0, token: str = "") -> bool:
    """Service call: can an MCP session be opened at ``url``?"""
    if not url:
        return False
    try:
        McpClient(url, timeout=timeout, headers=bearer(token)).initialize(timeout)
        return True
    except Exception:  # noqa: BLE001 — health only
        return False
