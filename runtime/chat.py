"""One chat turn, answered in the calling process — no execution, no worker.

For chat bots whose every tool only reads: the model answers straight away or
calls a tool and goes on, all inside one awaited call. Nothing is stored: the
caller owns the conversation and sends what the turn needs as ``context``.
Work that writes, waits for approval, needs a sandbox or must survive a
restart belongs to ``/executions`` and the worker; the read-only rule below
keeps it out of here.

Policy is the worker's: the capability map picks the tools, and
``HookMiddleware`` checks each call and meters the run budget.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

# How long this process trusts its MCP tool list before listing it again.
TOOLS_TTL_SECONDS = 300.0
# The built-in hooks that apply to a turn without files, subagents or writes.
# Not ``stop_completion``: it pushes the agent to call a tool, and most chat
# answers need none.
CHAT_HOOKS = (
    "audit",
    "enforce_layer",
    "block_dangerous_tool_call",
    "injection_feedback",
    "tool_error_feedback",
)
TOOLS_DOWN_NOTE = "Công cụ đọc dữ liệu Lark đang không kết nối được."
CUT_NOTE = "(Câu trả lời bị cắt vì quá dài.)"

_tools_loaded_at: dict[frozenset[str], float] = {}
_tools_lock = asyncio.Lock()


class ChatError(Exception):
    """The turn produced no answer."""


class ChatTimeout(ChatError):
    """The turn ran out of time and was stopped."""


@dataclass
class ChatReply:
    text: str
    run_id: str
    tools_used: list[str] = field(default_factory=list)
    cost_usd: float = 0.0


async def _read_only_tools(mission: dict, version, chat: dict) -> tuple[list, bool]:
    """(tools this turn may use, whether the MCP servers answered)."""
    from runtime.tools.mcp_adapter import load_mcp_tools_async, mission_uses_mcp_tools
    from runtime.tools.registry import registry

    capabilities = [c for c in mission.get("capabilities") or [] if c]
    connected = True
    if mission_uses_mcp_tools(capabilities):
        key = frozenset(capabilities)
        async with _tools_lock:
            if time.monotonic() - _tools_loaded_at.get(key, float("-inf")) > TOOLS_TTL_SECONDS:
                if await load_mcp_tools_async(capabilities):
                    _tools_loaded_at[key] = time.monotonic()
                else:
                    connected = False
    context = {
        "capabilities": capabilities,
        "allowed_tools": list(version.allowed_tools or []),
        "input": chat,
        "mission_id": mission.get("mission_id") or "",
    }
    tools = [
        tool
        for tool in registry.get_langchain_tools(context)
        if (entry := registry.get(tool.name)) is not None and entry.read_only
    ]
    return tools, connected


def _turn_text(message: str, context: str, chat_id: str, connected: bool) -> str:
    from infra.config import settings

    now = datetime.now(ZoneInfo(settings.agent_timezone)).strftime("%H:%M %d/%m/%Y")
    lines = [f"Thời gian hiện tại: {now} ({settings.agent_timezone}); chỉ nhắc tới khi câu hỏi cần."]
    if chat_id:
        lines.append(f"chat_id của cuộc trò chuyện này: {chat_id}")
    if not connected:
        lines.append(TOOLS_DOWN_NOTE)
    if context.strip():
        lines.append(context.strip())
    return "\n".join(lines) + f"\n\nTin nhắn của người dùng:\n{message}"


def _answer(messages: list) -> str:
    """The last model message as text, marked when the output cap cut it."""
    from runtime.router.prompt import message_text

    last = messages[-1] if messages else None
    text = message_text(last).strip()
    meta = getattr(last, "response_metadata", None) or {}
    if text and (meta.get("stop_reason") or meta.get("finish_reason")) in ("max_tokens", "length"):
        text = f"{text}\n\n{CUT_NOTE}"
    return text


async def run_chat(
    mission: dict,
    version,
    *,
    message: str,
    context: str = "",
    chat_id: str = "",
    timeout_seconds: float = 170.0,
) -> ChatReply:
    """Answer one message as the mission's agent (``version`` = its AgentVersion)."""
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage, HumanMessage

    from runtime.agent_node.version import version_model_config
    from runtime.hooks import HookMiddleware, default_registry
    from runtime.llm_cost import LEDGER
    from runtime.llm_factory import build_chat_model

    run_id = f"chat_{uuid.uuid4().hex[:12]}"
    mission_id = mission.get("mission_id") or ""
    chat = {"message": message, "chat_id": chat_id}
    started = time.monotonic()
    try:
        async with asyncio.timeout(timeout_seconds):
            tools, connected = await _read_only_tools(mission, version, chat)
            hook = HookMiddleware(
                default_registry().with_only(list(CHAT_HOOKS)),
                execution_id=run_id,
                mission_id=mission_id,
                agent_id=mission.get("agent_id") or "",
                mission=mission,
                input_data=chat,
                allowed_tools=list(version.allowed_tools or []),
                capabilities=list(mission.get("capabilities") or []),
            )
            agent = create_agent(
                build_chat_model(version_model_config(version), role="agent"),
                tools=tools,
                system_prompt=version.prompt_text,
                middleware=[hook],
            )
            turn = _turn_text(message, context, chat_id, connected)
            state = await agent.ainvoke({"messages": [HumanMessage(content=turn)]})
    except TimeoutError as exc:
        logger.warning("Chat %s (%s) stopped after %.0fs", run_id, mission_id, timeout_seconds)
        raise ChatTimeout(f"no answer after {timeout_seconds:.0f}s") from exc
    except Exception as exc:  # noqa: BLE001 — one error type for the caller
        logger.warning("Chat %s (%s) failed: %s", run_id, mission_id, exc, exc_info=True)
        raise ChatError(str(exc)[:300]) from exc
    messages = state.get("messages") or []
    reply = ChatReply(
        text=_answer(messages),
        run_id=run_id,
        tools_used=[
            call["name"]
            for m in messages
            if isinstance(m, AIMessage)
            for call in m.tool_calls or []
        ],
        cost_usd=round(LEDGER.total_cents(run_id) / 100, 6),
    )
    if not reply.text:
        raise ChatError("the model returned no text")
    logger.info(
        "chat %s mission=%s model_calls=%d tools=%s cost_usd=%.6f ms=%.0f",
        run_id,
        mission_id,
        sum(isinstance(m, AIMessage) for m in messages),
        reply.tools_used,
        reply.cost_usd,
        (time.monotonic() - started) * 1000,
    )
    return reply
