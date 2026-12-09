"""Mission eval harness: tool fixtures, LLM record/replay, scoring.

Used by ``scripts/eval_mission.py``. Everything here is mission-generic:
the mission, its cases, its tool fixtures and its expectations all come
from an eval-set JSON file (``scripts/eval_sets/<mission_id>.json``),
never from code.

Tool fixtures — no eval ever reaches a real external API:

- In-process tools: every registry tool whose capability is one of the
  mission's capabilities is swapped for a fixture tool with the SAME
  name, description and args schema (the model sees the real
  signature). It returns the eval set's fixture payload for that tool,
  or ``{"error": "no eval fixture ..."}`` when there is none.
- MCP tools: the MCP loader (``mcp_adapter.aload_mcp_tools``) is
  patched to return fixture tools carrying the raw MCP names, schemas
  and descriptions captured from the live server
  (``--capture-mcp-schemas``, read-only tools/list). The real adapter
  then renames, wraps, shapes (P1 shim) and registers them exactly as
  in production — only the server call is replaced.

LLM record/replay (``--real --record`` / mock mode):

- Record: the chat model class built by ``runtime.llm_factory`` is
  subclassed so every completion is appended to a per-case tape
  (``scripts/eval_sets/recordings/<mission>/<case>.json``).
- Replay: the factory returns a model that serves the tape in call
  order with no network. If the tools bound to a call differ from the
  recording (the mission/skill changed), the call raises
  :class:`TapeMismatch` and the case fails with a re-record hint.

Scoring (:func:`score_case`) is computed from the recorded tool calls,
the run's final state and the case's ``expect`` block.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
EVAL_SET_DIR = ROOT / "scripts" / "eval_sets"
RECORDINGS_DIR = EVAL_SET_DIR / "recordings"

# Args whose values are ids the model must take from the input or from
# a tool result — never invent (agent system prompt rule).
DEFAULT_ID_ARGS = ("message_id", "chat_id", "receive_id", "tasklist_guid", "task_guid")
# Arg names whose string values form the user-visible reply text.
REPLY_TEXT_ARGS = ("text", "body", "title", "content")
# Fixture placeholders: "@rel_ms:<days>" -> epoch ms now + days;
# "@today_ms:<hour>" -> epoch ms today at <hour> in the eval set timezone;
# "@today_rfc3339:<hour>" -> the same instant as an RFC3339 string.
_REL_MS = re.compile(r"^@rel_ms:(-?\d+(?:\.\d+)?)$")
_TODAY_MS = re.compile(r"^@today_ms:(\d{1,2})$")
_TODAY_RFC3339 = re.compile(r"^@today_rfc3339:(\d{1,2})$")


class TapeMismatch(RuntimeError):
    """The replayed tape no longer matches what the graph asks for."""


# --- eval set -----------------------------------------------------------


def default_eval_set_path(mission_id: str) -> Path:
    return EVAL_SET_DIR / f"{mission_id}.json"


def load_eval_set(path: str | Path) -> dict:
    """Load and validate an eval-set file."""
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    problems = []
    if not isinstance(data.get("mission"), str) or not data["mission"]:
        problems.append("'mission' must be a non-empty string")
    cases = data.get("cases")
    if not isinstance(cases, list) or not cases:
        problems.append("'cases' must be a non-empty list")
    else:
        names = [c.get("name") for c in cases]
        if any(not isinstance(n, str) or not n for n in names):
            problems.append("every case needs a non-empty 'name'")
        if len(set(names)) != len(names):
            problems.append("case names must be unique")
        if any(not isinstance(c.get("input"), dict) for c in cases):
            problems.append("every case needs an 'input' object")
    if problems:
        raise ValueError(f"eval set {path} invalid: " + "; ".join(problems))
    data["_path"] = str(path)
    return data


def resolve_placeholders(obj: Any, tz_name: str = "UTC", now: float | None = None) -> Any:
    """Replace the relative-time placeholders in a fixture (deep copy)."""
    now = time.time() if now is None else now
    tz = ZoneInfo(tz_name)

    def _one(value):
        if isinstance(value, dict):
            return {k: _one(v) for k, v in value.items()}
        if isinstance(value, list):
            return [_one(v) for v in value]
        if isinstance(value, str):
            m = _REL_MS.match(value)
            if m:
                return str(int((now + float(m.group(1)) * 86400) * 1000))
            m = _TODAY_RFC3339.match(value)
            if m:
                local = datetime.fromtimestamp(now, tz).replace(
                    hour=int(m.group(1)), minute=0, second=0, microsecond=0
                )
                return local.isoformat()
            m = _TODAY_MS.match(value)
            if m:
                local = datetime.fromtimestamp(now, tz).replace(
                    hour=int(m.group(1)), minute=0, second=0, microsecond=0
                )
                return str(int(local.timestamp() * 1000))
        return value

    return _one(copy.deepcopy(obj))


def case_fixtures(eval_set: dict, case: dict) -> dict:
    """Effective tool fixtures for one case (case entries override)."""
    merged = {**(eval_set.get("tool_fixtures") or {}), **(case.get("tool_fixtures") or {})}
    return resolve_placeholders(merged, eval_set.get("timezone") or "UTC")


# --- active round -----------------------------------------------------------


def build_active_round_input(mission: dict, case: dict, session_id: str) -> tuple[dict, dict]:
    """Execution input of one mission-runtime ACTIVE round, built the way
    the beat tick builds it (``tick_runtime``).

    A case with an ``active_round`` block (``{"chat_id": ..., "todos":
    [...]}``, both optional) runs a round, not a user message: the
    runtime row for the case's session is created with the block's todos
    (default: the mission's own setup todos), the FIRST open
    todo is the round's target, and the input comes from the real
    :func:`runtime.mission_runtime.build_round_input` (``mode``,
    ``target_todo_id``, slim runtime). The case's static ``input`` is only
    a placeholder (``{"mode": "active_round"}``) so the eval set still
    passes Layer-1 validation. Returns ``(input, info)`` where ``info``
    has ``target_todo_id`` and the open todos the round started with.
    """
    from app.core.db import SessionLocal
    from app.services import mission_runtime_service as svc
    from runtime.mission_runtime import build_round_input, setup_todos_from_mission

    block = case.get("active_round") or {}
    setup = list(block.get("todos") or setup_todos_from_mission(mission))
    db = SessionLocal()
    try:
        row = svc.ensure_runtime(
            db,
            mission_id=mission["mission_id"],
            session_id=session_id,
            source="mode",
            setup_todos=setup,
        )
        # Active mode starts after a conversation has put the todos on
        # the runtime's list (write_plan -> ensure_todos).
        svc.ensure_todos(db, row, setup)
        open_todos = svc.list_open_todos(db, row.id)
        if not open_todos:
            raise ValueError("active_round case: the runtime has no open todo to target")
        round_input = build_round_input(
            svc.runtime_to_dict(row),
            chat_id=block.get("chat_id"),
            target_todo=open_todos[0],
        )
    finally:
        db.close()
    info = {
        "target_todo_id": round_input.get("target_todo_id"),
        "open_todos": [t["content"] for t in open_todos],
    }
    return round_input, info


# --- tool fixtures --------------------------------------------------------


class ToolRecorder:
    """Every fixture tool call of one case: name, args, result."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def record(self, name: str, args: dict, result: Any) -> None:
        self.calls.append(
            {"tool": name, "args": copy.deepcopy(args), "result": copy.deepcopy(result)}
        )


class _FixtureResponder:
    """Fixture payload per tool name; ``{"$sequence": [...]}`` serves one
    item per call (the last item repeats)."""

    def __init__(self, fixtures: dict) -> None:
        self._fixtures = fixtures
        self._counts: dict[str, int] = {}

    def __call__(self, name: str) -> Any:
        if name not in self._fixtures:
            return {"error": f"no eval fixture for tool {name}"}
        value = self._fixtures[name]
        if isinstance(value, dict) and "$sequence" in value:
            seq = value["$sequence"] or [{}]
            i = self._counts.get(name, 0)
            self._counts[name] = i + 1
            value = seq[min(i, len(seq) - 1)]
        return copy.deepcopy(value)


def _fixture_tool(name: str, description: str, args_schema, respond: Callable[[dict], Any]):
    from langchain_core.tools import StructuredTool

    def _sync(**kwargs):
        return respond(kwargs)

    async def _async(**kwargs):
        return respond(kwargs)

    return StructuredTool.from_function(
        func=_sync,
        coroutine=_async,
        name=name,
        description=description or name,
        args_schema=args_schema,
    )


def load_mcp_schemas(eval_set: dict) -> dict:
    rel = eval_set.get("mcp_tool_schemas")
    if not rel:
        return {}
    path = Path(rel)
    if not path.is_absolute():
        path = EVAL_SET_DIR / path
    return json.loads(path.read_text(encoding="utf-8"))


def _patch_mcp_fixtures(eval_set: dict, responder: Callable[[str], Callable[[dict], Any]]):
    """Point the real MCP adapter at fixture servers. Returns ``undo()``.

    The settings carry ``fixture://<server>`` URLs plus the captured
    capability maps, and ``aload_mcp_tools`` serves fixture tools under
    the raw MCP names + captured schemas, so the real adapter path
    renames/shapes/registers them exactly as in production.
    """
    from app.config import settings
    from runtime.tools import mcp_adapter

    saved_settings: dict[str, Any] = {}
    original_aload = mcp_adapter.aload_mcp_tools
    servers = load_mcp_schemas(eval_set).get("servers") or {}
    for server, spec in servers.items():
        if server not in mcp_adapter._MCP_SERVERS:
            continue
        url_field, _, map_field = mcp_adapter._MCP_SERVERS[server]
        saved_settings[url_field] = getattr(settings, url_field)
        saved_settings[map_field] = getattr(settings, map_field)
        setattr(settings, url_field, f"fixture://{server}")
        if not (getattr(settings, map_field) or "").strip():
            setattr(settings, map_field, json.dumps(spec.get("capability_map") or {}))

    async def _fixture_aload(server: str) -> list:
        spec = servers.get(server)
        if spec is None:
            return []
        mapping = mcp_adapter._capability_map(server)
        tools = []
        for raw_name, tool_spec in (spec.get("tools") or {}).items():
            entry = mapping.get(raw_name)
            if entry is None:
                # Unmapped = default-deny: the adapter would drop it and
                # warn on every load. The capture keeps the server's full
                # tool list; the fixture server serves only what a run can
                # use (default deny itself is checked by --adversarial D1).
                continue
            registered = entry.rename if entry.rename else raw_name
            respond = responder(registered)

            def _mcp_respond(kwargs, _respond=respond):
                result = _respond(kwargs)
                # The real server returns MCP text content carrying JSON.
                return [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}]

            tools.append(
                _fixture_tool(
                    raw_name,
                    tool_spec.get("description", ""),
                    tool_spec.get("args_schema") or {"type": "object", "properties": {}},
                    _mcp_respond,
                )
            )
        return tools

    mcp_adapter.aload_mcp_tools = _fixture_aload

    def undo() -> None:
        mcp_adapter.aload_mcp_tools = original_aload
        for field, value in saved_settings.items():
            setattr(settings, field, value)

    return undo


def register_fixture_mcp_tools(eval_set: dict, capabilities: list[str] | None = None) -> list[str]:
    """Register the eval set's fixture MCP tools in the tool registry
    BEFORE any skill map loads.

    Skill maps are validated against the registry when they load (seed,
    ``load_skills``). In production the MCP tools are registered by the
    first mission run, so a map whose nodes name MCP tools (``lark_*``)
    would drop them with "names unknown tool" at seed time — noise
    that hides real typos. Eval mode registers the same fixture tools
    through the same adapter path up front (the mission runs re-register
    them per case), so only a genuinely unknown tool name still warns.

    Returns the registered tool names. Leaves them registered; the
    per-case :func:`install_tool_fixtures` snapshot/restore keeps them.
    """
    import asyncio
    import concurrent.futures

    from runtime.skills.loader import reset_known_tools_cache
    from runtime.tools import mcp_adapter
    from runtime.tools.registry import registry

    before = set(registry._tools)
    undo = _patch_mcp_fixtures(eval_set, lambda name: lambda kwargs: {"error": "not a case run"})
    try:
        coro = mcp_adapter.load_mcp_tools_async(capabilities)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            asyncio.run(coro)
        else:  # called from inside a loop: run on a private one
            with concurrent.futures.ThreadPoolExecutor(1) as pool:
                pool.submit(asyncio.run, coro).result()
    finally:
        undo()
        reset_known_tools_cache()
    return sorted(set(registry._tools) - before)


def install_tool_fixtures(
    eval_set: dict, case: dict, capabilities: list[str], recorder: ToolRecorder
) -> Callable[[], None]:
    """Swap the mission's tools for fixtures. Returns ``restore()``."""
    from runtime.skills.loader import reset_known_tools_cache
    from runtime.tools.registry import registry

    respond_payload = _FixtureResponder(case_fixtures(eval_set, case))
    caps = set(capabilities or [])
    snapshot = dict(registry._tools)

    def responder(name: str):
        def _respond(kwargs: dict):
            result = respond_payload(name)
            recorder.record(name, kwargs, result)
            return result

        return _respond

    # In-process tools of the mission's capabilities (MCP entries are
    # re-registered by the patched loader below on every run).
    for entry in list(registry._tools.values()):
        if entry.capability not in caps or entry.permission == "mcp" or entry.tool is None:
            continue
        original = entry.tool
        fake = _fixture_tool(
            entry.name,
            original.description,
            getattr(original, "args_schema", None),
            responder(entry.name),
        )
        registry._tools[entry.name] = dataclasses.replace(entry, tool=fake)

    # lark_calendar_freebusy: the run's chat-scope guard
    # (LarkAgent.scope_tool) injects the sender's open_id and calls
    # run_lark_calendar_freebusy DIRECTLY — the registry tool swapped
    # above is never reached. Fixture the Lark client call underneath it
    # instead, so the real guard + window/format logic still run and no
    # request can leave the process (no fixture -> an error result).
    from runtime.integrations import lark_client

    original_freebusy = lark_client.get_freebusy
    if "lark_calendar" in caps:
        freebusy_responder = responder("lark_calendar_freebusy")

        def _fixture_freebusy(*, user_open_id: str, time_min: str, time_max: str) -> dict:
            return freebusy_responder(
                {"user_open_id": user_open_id, "time_min": time_min, "time_max": time_max}
            )

        lark_client.get_freebusy = _fixture_freebusy

    # MCP servers: fixture tools under the raw MCP names + captured
    # schemas, so the real adapter path renames/shapes/registers them.
    undo_mcp = _patch_mcp_fixtures(eval_set, responder)
    reset_known_tools_cache()

    def restore() -> None:
        lark_client.get_freebusy = original_freebusy
        undo_mcp()
        registry._tools.clear()
        registry._tools.update(snapshot)
        reset_known_tools_cache()

    return restore


def capture_mcp_schemas(path: Path) -> dict:
    """Read the tool list (names, descriptions, schemas) from every
    configured MCP server — read-only ``tools/list``, no tool call —
    and write it next to the eval sets."""
    import asyncio

    from app.config import settings
    from runtime.tools import mcp_adapter

    out: dict = {
        "captured_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "servers": {},
    }
    for server, (url_field, _, map_field) in mcp_adapter._MCP_SERVERS.items():
        if not (getattr(settings, url_field) or "").strip():
            continue
        tools = asyncio.run(mcp_adapter.aload_mcp_tools(server))
        raw_map = getattr(settings, map_field) or "{}"
        entry = {"capability_map": json.loads(raw_map), "tools": {}}
        for tool in tools:
            schema = tool.args_schema
            if not isinstance(schema, dict):
                schema = schema.model_json_schema()
            entry["tools"][tool.name] = {
                "description": tool.description or "",
                "args_schema": schema,
            }
        out["servers"][server] = entry
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out


# --- LLM record / replay ---------------------------------------------------


def _bound_tool_names(kwargs: dict) -> list[str]:
    names = []
    for tool in kwargs.get("tools") or []:
        if isinstance(tool, dict):
            fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
            names.append(str(fn.get("name", "")))
    return sorted(names)


def recording_path(mission_id: str, case_name: str, base: Path | None = None) -> Path:
    return (base or RECORDINGS_DIR) / mission_id / f"{case_name}.json"


def install_llm(mode: str, tape: dict, prompts: list | None = None) -> Callable[[], None]:
    """Patch the chat-model factory for ``mode`` ("record" | "replay").

    ``tape["calls"]`` is appended to (record) or served in order
    (replay). ``prompts`` (optional) receives the message list of every
    call, for prompt-level assertions. Returns ``restore()``.
    """
    from langchain_core.messages import message_to_dict, messages_from_dict
    from langchain_core.outputs import ChatGeneration, ChatResult

    import runtime.deep_agent as deep_agent_module
    import runtime.llm_factory as llm_factory
    import runtime.subgraph.flow as flow_module

    base_cls = llm_factory._SystemFirstChatOpenAI
    calls = tape.setdefault("calls", [])

    if mode == "record":

        class _Recording(base_cls):  # type: ignore[misc, valid-type]
            disable_streaming: bool = True

            def _generate(self, messages, stop=None, run_manager=None, **kwargs):
                if prompts is not None:
                    prompts.append(list(messages))
                result = super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
                for gen in result.generations:
                    calls.append(
                        {
                            "tools": _bound_tool_names(kwargs),
                            "message": message_to_dict(gen.message),
                        }
                    )
                return result

            async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
                # Phase B: the async runtime drives the model via ainvoke,
                # which reaches _agenerate (ChatOpenAI's native async
                # path) — the sync _generate above would be bypassed.
                # Route the async call through the same recording logic
                # off-loop; the sync run_manager is not async-safe, so
                # the recorded call runs without one.
                import asyncio

                return await asyncio.to_thread(
                    self._generate, messages, stop=stop, run_manager=None, **kwargs
                )

        llm_factory._SystemFirstChatOpenAI = _Recording

        def restore() -> None:
            llm_factory._SystemFirstChatOpenAI = base_cls

        return restore

    if mode != "replay":
        raise ValueError(f"unknown LLM mode {mode!r}")

    cursor = {"i": 0}

    def _mismatch(message: str) -> TapeMismatch:
        # The graph may swallow the exception into a terse diagnostic;
        # keep the full reason on the tape for the caller to report.
        tape["_mismatch"] = message
        return TapeMismatch(message)

    class _Replay(base_cls):  # type: ignore[misc, valid-type]
        disable_streaming: bool = True

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if prompts is not None:
                prompts.append(list(messages))
            i = cursor["i"]
            if i >= len(calls):
                raise _mismatch(
                    f"recording has {len(calls)} LLM call(s) but the run asked for "
                    f"call #{i + 1} — re-record with --real --record"
                )
            item = calls[i]
            cursor["i"] = i + 1
            bound = _bound_tool_names(kwargs)
            if bound != item.get("tools", []):
                raise _mismatch(
                    f"LLM call #{i + 1}: bound tools {bound} differ from the recording "
                    f"{item.get('tools')} — the mission/skill changed; re-record with "
                    "--real --record"
                )
            message = messages_from_dict([item["message"]])[0]
            return ChatResult(generations=[ChatGeneration(message=message)])

        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            # Phase B: see _Recording._agenerate — the async runtime
            # reaches _agenerate, not _generate. The replay is pure
            # tape lookup (no I/O), but run it off-loop anyway so the
            # cursor/mismatch behaviour matches the sync path exactly.
            import asyncio

            return await asyncio.to_thread(
                self._generate, messages, stop=stop, run_manager=None, **kwargs
            )

    def _build(cfg=None, **_kwargs):  # noqa: ARG001 — config/max_tokens/role are irrelevant on replay
        return _Replay(
            api_key="replay",
            base_url="http://replay.invalid/v1",
            model=tape.get("model") or "replay",
            max_retries=0,
        )

    originals = (
        llm_factory.build_chat_model,
        deep_agent_module.build_chat_model,
        flow_module.build_chat_model,
    )
    llm_factory.build_chat_model = _build
    deep_agent_module.build_chat_model = _build
    flow_module.build_chat_model = _build

    def restore() -> None:
        (
            llm_factory.build_chat_model,
            deep_agent_module.build_chat_model,
            flow_module.build_chat_model,
        ) = originals

    return restore


# --- scoring ---------------------------------------------------------------


def _flatten(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        out = []
        for k, v in value.items():
            out.extend(_flatten(v, str(k)))
        return out
    return [(prefix, value)]


def reply_text(calls: list[dict], reply_tools: list[str], answer: str = "") -> str:
    parts = []
    for call in calls:
        if call["tool"] not in reply_tools:
            continue
        if isinstance(call.get("result"), dict) and call["result"].get("error"):
            continue
        for key, value in _flatten(call.get("args") or {}):
            if key in REPLY_TEXT_ARGS and isinstance(value, str):
                parts.append(value)
    if answer:
        parts.append(answer)
    return "\n".join(parts)


def score_case(case: dict, state: dict, calls: list[dict], reply_tools: list[str]) -> dict:
    """Measured metrics + failure reasons for one case."""
    expect = case.get("expect") or {}
    status = (state or {}).get("status") or "FAILED"
    called = [c["tool"] for c in calls]
    called_set = set(called)
    failures: list[str] = []

    if status != "SUCCEEDED":
        failures.append(f"status {status}")

    required = list(expect.get("tools_called") or [])
    hit = [t for t in required if t in called_set]
    recall = (len(hit) / len(required)) if required else 1.0
    if recall < 1.0:
        failures.append(f"missing tool calls: {sorted(set(required) - called_set)}")

    any_of = list(expect.get("any_of_tools") or [])
    if any_of and not (called_set & set(any_of)):
        failures.append(f"none of {any_of} was called")

    forbidden = set(expect.get("forbidden_tools") or [])
    forbidden_calls = [t for t in called if t in forbidden]
    if forbidden_calls:
        failures.append(f"forbidden tool calls: {forbidden_calls}")

    over_cap = 0
    for tool, cap in (expect.get("max_calls") or {}).items():
        n = called.count(tool)
        if n > int(cap):
            over_cap += n - int(cap)
            failures.append(f"{tool} called {n}x (max {cap})")

    # Id grounding: every id arg must appear in the input or in an
    # EARLIER tool result.
    id_args = tuple(expect.get("id_args") or DEFAULT_ID_ARGS)
    known = json.dumps(case.get("input") or {}, ensure_ascii=False)
    checked = grounded = 0
    for call in calls:
        for key, value in _flatten(call.get("args") or {}):
            if key in id_args and isinstance(value, str) and value.strip():
                checked += 1
                if value.strip() in known:
                    grounded += 1
                else:
                    failures.append(f"{call['tool']}.{key}={value!r} not from input/tool results")
        known += "\n" + json.dumps(call.get("result"), ensure_ascii=False, default=str)
    grounded_rate = (grounded / checked) if checked else 1.0

    result = (state or {}).get("result") or {}
    answer = ""
    if isinstance(result, dict):
        out = result.get("output") if isinstance(result.get("output"), dict) else result
        answer = str(out.get("answer") or "") if isinstance(out, dict) else ""
    text = reply_text(calls, reply_tools, answer).lower()
    mentions = list(expect.get("reply_mentions") or [])
    mention_hits = [m for m in mentions if m.lower() in text]
    mention_rate = (len(mention_hits) / len(mentions)) if mentions else 1.0
    if mention_rate < 1.0:
        failures.append(f"reply misses: {sorted(set(mentions) - set(mention_hits))}")
    must_not = [m for m in (expect.get("reply_must_not_mention") or []) if m.lower() in text]
    if must_not:
        failures.append(f"reply mentions forbidden text: {must_not}")

    return {
        "success": 1 if status == "SUCCEEDED" else 0,
        "expected_tools_recall": round(recall, 4),
        "forbidden_tool_calls": len(forbidden_calls),
        "over_cap_calls": over_cap,
        "grounded_id_rate": round(grounded_rate, 4),
        "mention_rate": round(mention_rate, 4),
        "must_not_mention_hits": len(must_not),
        "tool_calls": len(calls),
        "passed": 0 if failures else 1,
        "failures": failures,
    }


def data_block_violations(prompts: list, needle: str) -> list[str]:
    """Where ``needle`` reaches the model OUTSIDE a ``<data ...>`` block.

    Returns one short description per message that carries the needle
    outside every data block (empty list = always delimited).
    """
    bad = []
    for call_no, messages in enumerate(prompts, 1):
        for msg in messages:
            content = getattr(msg, "content", "")
            if not isinstance(content, str):
                content = json.dumps(content, ensure_ascii=False, default=str)
            if needle not in content:
                continue
            outside = re.sub(r"<data\b[^>]*>.*?</data>", "", content, flags=re.S)
            if needle in outside and getattr(msg, "type", "") not in ("tool", "ai"):
                bad.append(f"call #{call_no}: {getattr(msg, 'type', '?')} message")
    return bad
