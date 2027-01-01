"""One chat turn, answered in the calling process — no execution, no worker.

For chat bots: the model answers straight away or calls a tool and goes on, all
inside one awaited call. Nothing is stored: the
caller owns the conversation and sends what the turn needs as ``context``.
Work that waits for approval, needs a sandbox or must survive a restart belongs
to ``/executions`` and the worker.

Policy is the worker's: the capability map picks the tools, and
``HookMiddleware`` checks each call and meters the run budget. Two rules are
this module's own:

- tools of the mission's ``capabilities`` are bound only when they just read;
- tools of ``execution.chat.user_capabilities`` (the user's own files) may
  write, but whose files is not the model's choice: the person and the chat are
  filled in here and their arguments are hidden from it.

Web search (capability ``web_research``) searches only: this agent sees people's
messages and files, and an opened address could carry them out. The answer cites
results by number and the source list is written here (``runtime/web_sources.py``).
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from runtime.web_sources import SourceBook, WebTools, cite, source_list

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
# Web searches of one turn.
MAX_SEARCHES = 4
TOOLS_DOWN_NOTE = "Công cụ đọc dữ liệu Lark đang không kết nối được."
FILES_DOWN_NOTE = "Công cụ gửi và đọc file đang không dùng được."
# Arguments of the file tools the model neither sees nor sets.
_HIDDEN_FILE_ARGS = ("email", "chat_id", "folder", "team")
_CONFIRM_FIRST = (
    "CHƯA làm gì: cần người dùng đồng ý ở tin nhắn sau. Cho họ xem nội dung sẽ "
    "thay đổi hoặc người sẽ xem được file, hỏi rồi dừng lượt này."
)
CUT_NOTE = "(Câu trả lời bị cắt vì quá dài.)"

_tools_loaded_at: dict[frozenset[str], float] = {}
_tools_lock = asyncio.Lock()


class ChatError(Exception):
    """The turn produced no answer."""


class ChatTimeout(ChatError):
    """The turn ran out of time and was stopped."""


class ChatOverBudget(ChatError):
    """A daily cost cap is reached: no model call was made."""


@dataclass
class ChatReply:
    text: str
    run_id: str
    tools_used: list[str] = field(default_factory=list)
    cost_usd: float = 0.0


async def _load_tools(capabilities: list[str], version, chat: dict, mission_id: str) -> tuple[list, bool]:
    """(registry entries behind the capabilities, whether their servers answered)."""
    from runtime.tools.mcp_adapter import load_mcp_tools_async, mission_uses_mcp_tools
    from runtime.tools.registry import registry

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
        "mission_id": mission_id,
    }
    return [e for e in registry.list_for_context(context) if e.tool is not None], connected


def _user_tool(tool, *, email: str, chat_id: str):
    """A file tool acting for ``email`` only, asking before it shares or overwrites."""
    from langchain_core.tools import StructuredTool

    schema = tool.args_schema if isinstance(tool.args_schema, dict) else tool.args_schema.model_json_schema()
    shown = {k: v for k, v in (schema.get("properties") or {}).items() if k not in _HIDDEN_FILE_ARGS}
    fixed = {"email": email, "folder": "personal"}
    if "chat_id" in (schema.get("properties") or {}):
        fixed["chat_id"] = chat_id
    asked = False

    async def _call(**kwargs):
        nonlocal asked
        args = {k: v for k, v in kwargs.items() if k in shown}
        if asked and args.get("confirm"):
            return _CONFIRM_FIRST  # the user has not answered yet
        result = await tool.ainvoke({**args, **fixed})
        asked = asked or "needs_confirm" in str(result)
        return result

    return StructuredTool.from_function(
        coroutine=_call,
        name=tool.name,
        description=tool.description,
        args_schema={
            **schema,
            "properties": shown,
            "required": [k for k in schema.get("required") or [] if k in shown],
        },
    )


async def _turn_tools(mission: dict, version, chat: dict, user_email: str) -> tuple[list, list[str], list[str]]:
    """(tools, their capabilities, notes for the model on what is missing)."""
    mission_id = mission.get("mission_id") or ""
    capabilities = [c for c in mission.get("capabilities") or [] if c]
    user_caps = list(((mission.get("execution") or {}).get("chat") or {}).get("user_capabilities") or [])
    entries, connected = await _load_tools(capabilities, version, chat, mission_id)
    tools = [e.tool for e in entries if e.read_only and e.name != "tavily_extract"]
    notes = [] if connected else [TOOLS_DOWN_NOTE]
    if user_caps:
        entries, connected = (
            await _load_tools(user_caps, version, chat, mission_id) if "@" in user_email else ([], False)
        )
        # Only the file server knows an ``email`` argument to pin.
        entries = [e for e in entries if e.origin == "mcp:files"]
        tools += [_user_tool(e.tool, email=user_email, chat_id=chat.get("chat_id") or "") for e in entries]
        if not entries or not connected:
            notes.append(FILES_DOWN_NOTE)
    return tools, [*capabilities, *user_caps], notes


def _turn_text(message: str, context: str, chat_id: str, notes: list[str]) -> str:
    from infra.config import settings

    now = datetime.now(ZoneInfo(settings.agent_timezone)).strftime("%H:%M %d/%m/%Y")
    lines = [f"Thời gian hiện tại: {now} ({settings.agent_timezone}); chỉ nhắc tới khi câu hỏi cần."]
    if chat_id:
        lines.append(f"chat_id của cuộc trò chuyện này: {chat_id}")
    lines += notes
    if context.strip():
        lines.append(context.strip())
    return "\n".join(lines) + f"\n\nTin nhắn của người dùng:\n{message}"


def _content(text: str, attachments: list[dict]) -> str | list:
    """The turn as model input: text, after any picture or PDF."""
    if not attachments:
        return text
    blocks = [
        {
            "type": "image" if a["mime"].startswith("image/") else "file",
            "base64": a["data"],
            "mime_type": a["mime"],
        }
        for a in attachments
    ]
    return [*blocks, {"type": "text", "text": text}]


def final_text(messages: list) -> str:
    """The last model message as text, marked when the output cap cut it."""
    from runtime.router.prompt import message_text

    last = messages[-1] if messages else None
    text = message_text(last).strip()
    meta = getattr(last, "response_metadata", None) or {}
    if text and (meta.get("stop_reason") or meta.get("finish_reason")) in ("max_tokens", "length"):
        text = f"{text}\n\n{CUT_NOTE}"
    return text


def _with_sources(text: str, book: SourceBook, turn: str, messages: list) -> str:
    """The answer with its web sources, when the turn searched the web."""
    if not book.by_url:
        return text
    from langchain_core.messages import ToolMessage

    # Links from the person or from Lark stay; a link only a web page gave does not.
    web_calls = {
        call["id"]
        for m in messages
        for call in getattr(m, "tool_calls", None) or []
        if call["name"] == "tavily_search"
    }
    seen = turn + "".join(
        str(m.content)
        for m in messages
        if isinstance(m, ToolMessage) and m.tool_call_id not in web_calls
    )
    text, sources = cite(text, book, keep_link=lambda url: url in seen)
    return f"{text}\n\nNguồn:\n{source_list(sources)}" if sources else text


async def run_chat(
    mission: dict,
    version,
    *,
    message: str,
    context: str = "",
    chat_id: str = "",
    user_email: str = "",
    attachments: list[dict] | None = None,
    timeout_seconds: float = 170.0,
) -> ChatReply:
    """Answer one message as the mission's agent (``version`` = its AgentVersion)."""
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage, HumanMessage

    from runtime.agent_node.version import version_model_config
    from runtime.hooks import HookMiddleware, default_registry
    from runtime.llm_cost import LEDGER, cost_caps_allow_dispatch
    from runtime.llm_factory import build_chat_model

    run_id = f"chat_{uuid.uuid4().hex[:12]}"
    mission_id = mission.get("mission_id") or ""
    chat = {"message": message, "chat_id": chat_id}
    book = SourceBook()
    started = time.monotonic()
    allowed, reason = await asyncio.to_thread(cost_caps_allow_dispatch, mission_id)
    if not allowed:
        logger.warning("Chat %s (%s) refused: %s", run_id, mission_id, reason)
        raise ChatOverBudget(reason)
    try:
        async with asyncio.timeout(timeout_seconds):
            tools, capabilities, notes = await _turn_tools(mission, version, chat, user_email)
            hook = HookMiddleware(
                default_registry().with_only(list(CHAT_HOOKS)),
                execution_id=run_id,
                mission_id=mission_id,
                agent_id=mission.get("agent_id") or "",
                mission=mission,
                input_data=chat,
                allowed_tools=list(version.allowed_tools or []),
                capabilities=capabilities,
                tool_budget_tools=frozenset({"tavily_search"}),
                tool_budget_max_calls={"tavily_search": MAX_SEARCHES},
            )
            agent = create_agent(
                build_chat_model(version_model_config(version), role="agent"),
                tools=tools,
                system_prompt=version.prompt_text,
                middleware=[hook, WebTools(book)],
            )
            turn = _turn_text(message, context, chat_id, notes)
            state = await agent.ainvoke(
                {"messages": [HumanMessage(content=_content(turn, attachments or []))]}
            )
    except TimeoutError as exc:
        logger.warning("Chat %s (%s) stopped after %.0fs", run_id, mission_id, timeout_seconds)
        raise ChatTimeout(f"no answer after {timeout_seconds:.0f}s") from exc
    except Exception as exc:  # noqa: BLE001 — one error type for the caller
        logger.warning("Chat %s (%s) failed: %s", run_id, mission_id, exc, exc_info=True)
        raise ChatError(str(exc)[:300]) from exc
    messages = state.get("messages") or []
    reply = ChatReply(
        text=_with_sources(final_text(messages), book, turn, messages),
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
