"""LarkAgent — the Lark agent's own policy (agent_lark_me, Step 3).

One rule: a Lark tool call may only touch this run's own chat — the
chat the user is talking in (``input["chat_id"]``) or a group this run
created. Everything else is refused with a structured error dict, so
the agent sees it as a tool result, not a crash.

Mechanism (mirrors the hotel agent's guest scope, but per-run, not
per-session): the agent instance is fresh per run (``resolve_agent``),
and the Mission Graph sets ``execution_input`` on it before the tool
list is built. ``scope_tool`` wraps each Lark tool with a call-time
check against that input:

- the allowed chats start as ``{input chat_id}`` and grow by every
  group ``lark_create_group`` creates in this run;
- ``lark_update_group`` (rename) is allowed for the run's own chat
  (the resolve run's input chat IS the incident group) and for
  groups this run created — never for any other chat;
- ``lark_send_message`` to a user (``user_id`` / ``open_id``) is allowed
  only to the input sender;
- ``lark_reply_message`` may only reply in a thread this run takes
  part in: the input message / root, or a message this run sent.

Remind mode (``input["mode"] == "remind_tasks"``, §3.5 of the
harness-loops design): the run has no input chat — its recipients
come from ``input["recipients"]`` instead:

- ``"task_assignees"`` — ``lark_send_message`` to a user is allowed
  only for ids this run itself read from the Task API (assignees of
  todo tasks returned by ``lark_list_tasklist_tasks`` / ``lark_get_task``).
  Reads are per-tasklist now (P1: the global ``lark_list_tasks`` has
  no MCP equivalent and is gone).
  The recipient set grows by the SAME post-tool result-feedback
  mechanism as ``lark_create_group`` grows the allowed chats: the
  task-tool wrapper invokes the tool, then harvests member ids from
  the successful result into ``_lark_reminder_recipients``.
- ``{"type": "fixed_user", "open_id": ...}`` — that one user is
  seeded into the reminder set at init, like the sender is.
- ``{"type": "fixed_chat", "chat_id": ...}`` — that one chat is
  seeded into the allowed chats at init, like the input chat is.

Sync mode (``input["mode"] == "sync_membership"``, option A): the
run has no input chat and sends nothing — its only write is
``lark_sync_tasklist_members``, once per tasklist, with the member
ids this run read from that tasklist's tasks. The guard allows it
only when the guid was listed by ``lark_list_tasklists`` in this
run, the tasklist's tasks were read in this run, and every member
id was harvested from those tasks (per tasklist — a member of one
tasklist never authorizes a write to another). Members of done
tasks count: membership is who is in the tasklist, not who has a
todo. The same post-tool result-feedback mechanism grows the
per-tasklist member sets.

The wrapper is a copy — the registered tool itself is never mutated
(same pattern as the asset scope in ``runtime/tools/registry.py``).
No ``guest_reply_tool`` override: replies go through the
``lark_reply_message`` registry tool (one send path, D-LARK-09), not
through the guest ``reply_to_guest`` tool.
"""

from __future__ import annotations

import threading

from runtime.agents.base import BaseAgent
from runtime.agents.registry import register_agent_class

LARK_TOOLS = frozenset(
    {
        "lark_create_group",
        "lark_send_message",
        "lark_send_card",
        "lark_get_group",
        "lark_upload_image",
        "lark_add_members",
        "lark_reply_message",
        "lark_get_history",
        "lark_update_group",
    }
)

# Tools whose target is a chat_id argument.
_CHAT_TARGET_TOOLS = frozenset(
    {"lark_get_group", "lark_add_members", "lark_get_history"}
)

# Task-reading tools (capability ``lark_tasks``, built by the P2
# tools work — see the task-remind flow in skills/agent-lark).
# Read-only: no chat target, so the wrapper passes them through and
# — in remind mode only — harvests assignee ids from their results
# into _lark_reminder_recipients (same post-tool result-feedback
# mechanism as lark_create_group, below).
LARK_TASK_TOOLS = frozenset(
    {
        "lark_list_tasklists",
        "lark_list_tasklist_tasks",
        "lark_get_task",
    }
)

# Tools that name a tasklist_guid argument — scope widens from
# lark_list_tasklists results in this run (same pattern as chats).
_TASKLIST_GUID_TOOLS = frozenset({"lark_list_tasklist_tasks"})

def _tool_arg(kwargs: dict, name: str):
    """Value of one tool argument, flat or in the official-server nesting.

    In-process tools take flat arguments (``chat_id=...``); the official
    Lark MCP server's tools nest them under ``path`` (identifiers in the
    URL) and ``params`` (query). Scope guards must judge the target the
    tool will really act on, whichever shape the call used.

    When the same argument appears both flat and nested with different
    values, the call's real target is ambiguous — the MCP server only
    reads the nested shape, while a flat-first read would judge the
    flat one — so the argument is unresolvable and this returns None,
    letting the guard refuse (fail-closed). Equal values agree, so
    either shape gives the same target.
    """
    flat_present = name in kwargs
    flat = kwargs.get(name)
    nested_present = False
    nested = None
    for group in ("path", "params"):
        group_value = kwargs.get(group)
        if isinstance(group_value, dict) and name in group_value:
            nested = group_value[name]
            nested_present = True
            break
    if flat_present and nested_present:
        return flat if flat == nested else None
    if flat_present:
        return flat
    if nested_present:
        return nested
    return None


def _chat_target_arg(kwargs: dict):
    """The chat a chat-scoped tool call targets (flat or MCP-nested).

    ``im.v1.message.list`` names its chat as ``container_id`` with
    ``container_id_type == "chat"``; any other container type (a thread
    id) is not a chat id and yields None, so the guard refuses it.
    A flat ``chat_id`` alongside a nested ``container_id`` naming a
    different chat is the same ambiguity as in ``_tool_arg`` (the MCP
    server acts on ``container_id``) — unresolvable, so None.
    """
    target = _tool_arg(kwargs, "chat_id")
    if target is not None:
        if _tool_arg(kwargs, "container_id_type") == "chat":
            container = _tool_arg(kwargs, "container_id")
            if container is not None and container != target:
                return None
        return target
    if _tool_arg(kwargs, "container_id_type") == "chat":
        return _tool_arg(kwargs, "container_id")
    return None

# Calendar free/busy (capability ``lark_calendar``) — sender calendar only.
LARK_CALENDAR_TOOLS = frozenset({"lark_calendar_freebusy"})

# Membership sync (capability ``lark_sync``, option A) — writes the
# member set of one tasklist to the user service. Only a sync-mode
# run may call it (see scope_tool): the tasklist guid must have been
# listed by lark_list_tasklists in this run, and every member id
# must have been read from that tasklist's tasks in this run.
# The run sends no message — recipients = none.
LARK_SYNC_TOOLS = frozenset({"lark_sync_tasklist_members"})

# Member-id keys accepted when harvesting assignees from a task
# result. The Task API v2 task shape carries members as objects with
# an ``id`` (an open_id) and may also surface open_id / user_id /
# union_id directly; accept all of them, never the task's own guid.
_TASK_MEMBER_ID_KEYS = ("open_id", "user_id", "union_id", "id", "member_id")


def _member_ids_from_task(task: dict) -> set[str]:
    """Member ids of one task dict (plain strings or id dicts)."""
    ids: set[str] = set()
    members = task.get("members")
    if members is None:
        members = task.get("assignees") or task.get("assignee")
    if isinstance(members, (str, dict)):
        members = [members]
    if not isinstance(members, list):
        return ids
    for member in members:
        if isinstance(member, str):
            if member:
                ids.add(member)
        elif isinstance(member, dict):
            for key in _TASK_MEMBER_ID_KEYS:
                value = member.get(key)
                if isinstance(value, str) and value:
                    ids.add(value)
    return ids


def _tasks_from_result(result) -> list:
    """Extract the task dicts from a task-tool result, any shape.

    Accepts a list of tasks, a single task dict, or a dict wrapping
    the tasks under ``tasks`` / ``items`` / ``task`` / ``data``
    (nested one level). An error result yields no tasks.
    """
    if isinstance(result, list):
        return [t for t in result if isinstance(t, dict)]
    if not isinstance(result, dict) or "error" in result:
        return []
    for key in ("tasks", "items"):
        value = result.get(key)
        if isinstance(value, list):
            return [t for t in value if isinstance(t, dict)]
    for key in ("task", "data"):
        value = result.get(key)
        if isinstance(value, dict):
            nested = _tasks_from_result(value)
            if nested:
                return nested
            if key == "task":
                return [value]
            return []
        if isinstance(value, list):
            return [t for t in value if isinstance(t, dict)]
    if "members" in result or "summary" in result or "guid" in result:
        return [result]
    return []


class LarkAgent(BaseAgent):
    """The Lark bot — one chat per run, groups only it creates."""

    # The Lark bot only calls its lark_* tools (flows hand it the
    # steps), never the deepagents filesystem/subagent built-ins: 8
    # tool definitions = ~10.5k chars (~2k input tokens) on every
    # model call. ``execute`` is sandbox-only and not offered here.
    hidden_builtin_tools = frozenset({
        "ls", "read_file", "write_file", "edit_file", "delete",
        "glob", "grep", "task",
    })

    def __init__(self, agent_id: str, mission: dict, agent_version=None):
        super().__init__(agent_id, mission, agent_version)
        # Per-run scope state (fresh instance per run — nothing here
        # survives into another run). Seeded lazily on the first
        # scope_tool call, from execution_input.
        self._lark_scope_seeded = False
        self._lark_allowed_chats: set[str] = set()
        self._lark_created_chats: set[str] = set()
        self._lark_own_message_ids: set[str] = set()
        # lark_reply_message idempotency (per run): reply key (the
        # input thread, or the own message replied to) -> the first
        # SUCCESSFUL reply result. A model that emits two
        # reply calls in one turn (parallel tool calls) must not post
        # twice. The lock serialises the check + send so parallel
        # calls cannot both pass the check; a failed send is not
        # recorded, so a retry after an error is still allowed.
        self._lark_reply_lock = threading.Lock()
        self._lark_replied: dict[str, dict] = {}
        self._lark_sender_ids: set[str] = set()
        self._lark_input_message_ids: set[str] = set()
        # Remind mode only: user ids this run may DM as task
        # assignees — seeded from fixed_user input, or grown in-run
        # from Task API results (see _harvest_task_assignees).
        self._lark_reminder_recipients: set[str] = set()
        self._lark_allowed_tasklist_guids: set[str] = set()
        # Sync mode only: member ids read from each tasklist's tasks
        # in this run (guid -> ids), so the sync tool can only write
        # membership this run actually read — per tasklist, never
        # members of another tasklist.
        self._lark_sync_members: dict[str, set[str]] = {}
        # Sync mode only: read state per tasklist (guid -> {errored,
        # truncated, clean_read}) — the sync guard refuses a replace
        # unless the reads are complete (see _harvest_sync_members).
        self._lark_sync_reads: dict[str, dict[str, bool]] = {}

    def _sender_open_id(self) -> str:
        """open_id of the user who sent this run's message ('' if none)."""
        sender = (self.execution_input or {}).get("sender_id") or {}
        value = sender.get("open_id") if isinstance(sender, dict) else None
        return value if isinstance(value, str) else ""

    def _seed_lark_scope(self) -> None:
        """Seed the allowed set from this run's input (once per run)."""
        if self._lark_scope_seeded:
            return
        self._lark_scope_seeded = True
        inp = self.execution_input or {}
        chat_id = inp.get("chat_id")
        if isinstance(chat_id, str) and chat_id:
            self._lark_allowed_chats.add(chat_id)
        sender = inp.get("sender_id") or {}
        if isinstance(sender, dict):
            for key in ("open_id", "user_id", "union_id"):
                value = sender.get(key)
                if isinstance(value, str) and value:
                    self._lark_sender_ids.add(value)
        for key in ("message_id", "root_id"):
            value = inp.get(key)
            if isinstance(value, str) and value:
                self._lark_input_message_ids.add(value)
        if self._is_remind_tasks():
            recipients = inp.get("recipients")
            if isinstance(recipients, dict):
                rtype = recipients.get("type")
                if rtype == "fixed_chat" or (
                    rtype is None and "chat_id" in recipients
                ):
                    chat_id = recipients.get("chat_id")
                    if isinstance(chat_id, str) and chat_id:
                        self._lark_allowed_chats.add(chat_id)
                if rtype == "fixed_user" or (
                    rtype is None
                    and ("open_id" in recipients or "user_id" in recipients)
                ):
                    for key in ("open_id", "user_id", "union_id"):
                        value = recipients.get(key)
                        if isinstance(value, str) and value:
                            self._lark_reminder_recipients.add(value)
                # "task_assignees" seeds nothing: the set grows
                # in-run from Task API results (see scope_tool).

    def _is_remind_tasks(self) -> bool:
        """True when this run is a scheduled task reminder."""
        return (self.execution_input or {}).get("mode") == "remind_tasks"

    def _is_sync_membership(self) -> bool:
        """True when this run is a scheduled membership sync."""
        return (self.execution_input or {}).get("mode") == "sync_membership"

    def _remind_is_task_assignees(self) -> bool:
        """True when remind recipients are the tasks' own assignees.

        ``recipients`` absent defaults to ``"task_assignees"`` (the
        §7(a) default for the first loop — the skill reads the same
        default, so scope and skill agree).
        """
        if not self._is_remind_tasks():
            return False
        recipients = (self.execution_input or {}).get("recipients")
        return recipients is None or recipients == "task_assignees"

    def _harvest_tasklist_guids(self, result) -> None:
        """Add tasklist guids from a successful lark_list_tasklists result."""
        if not isinstance(result, dict) or "error" in result:
            return
        for key in ("tasklists", "items"):
            items = result.get(key)
            if not isinstance(items, list):
                continue
            for row in items:
                if not isinstance(row, dict):
                    continue
                guid = row.get("guid")
                if isinstance(guid, str) and guid:
                    self._lark_allowed_tasklist_guids.add(guid)

    def _harvest_task_assignees(self, result) -> None:
        """Add assignees of todo tasks in a task-tool result.

        Only called in remind mode with recipients == task_assignees.
        The result shape is the task tools' contract (task fields
        guid/summary/due/completed_at/status/members/url): a task
        list under ``tasks`` / ``items`` / ``data``, or a single task
        under ``task`` / ``data`` / at the top level. Member entries
        may be plain id strings or dicts. Only members of tasks whose
        status is todo (or absent — the tool already filtered) are
        admitted, so a done or future task never authorizes a DM.
        A result carrying ``"error"`` harvests nothing.
        """
        tasks = _tasks_from_result(result)
        for task in tasks:
            if not isinstance(task, dict):
                continue
            status = task.get("status")
            if status is not None and str(status).lower() != "todo":
                continue
            self._lark_reminder_recipients |= _member_ids_from_task(task)

    def _harvest_sync_members(self, tasklist_guid: str, result) -> None:
        """Add member ids of a tasklist's tasks, for the sync guard.

        Only called in sync mode, after a lark_list_tasklist_tasks
        call for this guid. Unlike the remind harvest, no status
        filter: a member of a done task is still a member of the
        tasklist. An error result harvests nothing AND marks the
        read errored, so a later sync is refused (fail-closed: a
        transient empty read must never wipe the tasklist's members).

        Read state per guid (``_lark_sync_reads``): ``errored`` (any
        read errored or was malformed), ``truncated`` (the last read
        said more pages remain — ``has_more`` / ``truncated`` /
        ``page_token``), ``clean_read`` (at least one read completed
        a full page with no more pages). A replace is allowed only
        when the reads are complete: not errored, not truncated, and
        an empty member list only after a clean read (a genuinely
        empty tasklist). A successful-but-empty page is
        indistinguishable from a truly empty tasklist — that residual
        risk is documented in the fix notes, not guessed away.

        A bare list result can never prove a complete read: it
        carries no pagination signal at all, and the real MCP path
        always returns a dict (``_decode_mcp_result`` + the
        ``_shape_result`` shim add ``truncated`` from ``has_more`` /
        ``page_token``). So a list marks the read truncated
        (fail-closed: the sync is refused) while its members are
        still harvested.
        """
        state = self._lark_sync_reads.setdefault(
            tasklist_guid,
            {"errored": False, "truncated": False, "clean_read": False},
        )
        if isinstance(result, list):
            state["truncated"] = True
            members = self._lark_sync_members.setdefault(tasklist_guid, set())
            for task in _tasks_from_result(result):
                if isinstance(task, dict):
                    members |= _member_ids_from_task(task)
            return
        if not isinstance(result, dict) or "error" in result:
            state["errored"] = True
            return
        if "tasks" not in result and "items" not in result and "data" not in result:
            # A well-formed list read always carries a tasks list —
            # a result without one is not evidence of anything.
            state["errored"] = True
            return
        truncated = bool(
            result.get("truncated") or result.get("has_more") or result.get("page_token")
        )
        state["truncated"] = truncated
        if not truncated:
            state["clean_read"] = True
        members = self._lark_sync_members.setdefault(tasklist_guid, set())
        for task in _tasks_from_result(result):
            if isinstance(task, dict):
                members |= _member_ids_from_task(task)

    def _refuse(self, tool_name: str, detail: str) -> dict:
        return {
            "error": f"{tool_name}: {detail}; refused",
            "tool": tool_name,
            "stub": False,
            "provenance": f"lark:{tool_name}",
        }

    def scope_tool(self, tool, session_id: str, mission_id: str = ""):
        """Wrap a Lark tool with this run's chat scope.

        Tools outside ``LARK_TOOLS``, ``LARK_TASK_TOOLS``,
        ``LARK_CALENDAR_TOOLS`` and ``LARK_SYNC_TOOLS`` pass through
        unchanged.
        """
        name = getattr(tool, "name", "") or ""
        if (
            name not in LARK_TOOLS
            and name not in LARK_TASK_TOOLS
            and name not in LARK_CALENDAR_TOOLS
            and name not in LARK_SYNC_TOOLS
        ):
            return tool
        self._seed_lark_scope()

        def _guarded(**kwargs):
            if name in LARK_CALENDAR_TOOLS:
                open_id = next(
                    (
                        sid
                        for sid in self._lark_sender_ids
                        if isinstance(sid, str) and sid.startswith("ou_")
                    ),
                    next(iter(self._lark_sender_ids), None),
                )
                if not isinstance(open_id, str) or not open_id:
                    return self._refuse(
                        name,
                        "no sender open_id in this run's input — only the "
                        "chatting user's calendar may be queried",
                    )
                kwargs.pop("user_open_id", None)
                from runtime.tools import lark_calendar_tools

                return lark_calendar_tools.run_lark_calendar_freebusy(
                    user_open_id=open_id,
                    range_name=kwargs.get("range", "today"),
                    start=kwargs.get("start"),
                    end=kwargs.get("end"),
                    timezone=kwargs.get("timezone", "Asia/Saigon"),
                )
            # Task reads have no chat target — allowed in any mode
            # (read-only). In remind mode with task_assignees
            # recipients, the successful result grows the reminder
            # set: the same post-tool result-feedback mechanism
            # lark_create_group uses below to grow the allowed
            # chats (invoke, then read chat_id / member ids out of
            # the result and add them to run state).
            if name in LARK_TASK_TOOLS:
                if name in _TASKLIST_GUID_TOOLS:
                    target = _tool_arg(kwargs, "tasklist_guid")
                    if not isinstance(target, str) or target not in (
                        self._lark_allowed_tasklist_guids
                    ):
                        return self._refuse(
                            name,
                            f"tasklist_guid '{target}' was not returned by "
                            "lark_list_tasklists in this run",
                        )
                result = tool.invoke(kwargs)
                if name == "lark_list_tasklists":
                    self._harvest_tasklist_guids(result)
                if self._is_sync_membership() and name == "lark_list_tasklist_tasks":
                    guid = _tool_arg(kwargs, "tasklist_guid")
                    if isinstance(guid, str) and guid:
                        self._harvest_sync_members(guid, result)
                if self._remind_is_task_assignees():
                    self._harvest_task_assignees(result)
                return result
            # Membership sync (option A): only a sync-mode run may
            # write membership, only for a tasklist this run listed,
            # and only for member ids this run read from that
            # tasklist's tasks — and only after the reads are
            # complete (no error, no more pages). The run sends no
            # message — the sync tool is not a send, and no send
            # tool is in the sync flow's tool list.
            if name in LARK_SYNC_TOOLS:
                if not self._is_sync_membership():
                    return self._refuse(
                        name,
                        "only a mode == sync_membership run may sync "
                        "tasklist membership",
                    )
                target = _tool_arg(kwargs, "tasklist_guid")
                if not isinstance(target, str) or (
                    target not in self._lark_allowed_tasklist_guids
                ):
                    return self._refuse(
                        name,
                        f"tasklist_guid '{target}' was not returned by "
                        "lark_list_tasklists in this run",
                    )
                if target not in self._lark_sync_members:
                    return self._refuse(
                        name,
                        f"tasks of tasklist '{target}' were not read "
                        "in this run",
                    )
                read = self._lark_sync_reads.get(target) or {}
                if read.get("errored"):
                    return self._refuse(
                        name,
                        f"tasks of tasklist '{target}' errored during "
                        "this run — sync refused rather than risk "
                        "wiping members",
                    )
                if read.get("truncated"):
                    return self._refuse(
                        name,
                        f"tasks of tasklist '{target}' were not fully "
                        "read (more pages remain) — sync refused",
                    )
                member_ids = kwargs.get("member_open_ids")
                if not isinstance(member_ids, list):
                    return self._refuse(name, "member_open_ids must be a list")
                if not member_ids and not read.get("clean_read"):
                    # An empty replace is allowed only after a
                    # complete clean read (a genuinely empty
                    # tasklist) — never on an incomplete read. The
                    # user service additionally refuses an empty
                    # replace when members are already stored for
                    # the tasklist (round-2 #5): one empty read
                    # cannot prove the tasklist is empty.
                    return self._refuse(
                        name,
                        f"empty member list for tasklist '{target}' "
                        "with no complete clean read — sync refused",
                    )
                seen = self._lark_sync_members[target]
                for member_id in member_ids:
                    if not isinstance(member_id, str) or member_id not in seen:
                        return self._refuse(
                            name,
                            f"member '{member_id}' was not read from "
                            f"tasklist '{target}' in this run",
                        )
                return tool.invoke(kwargs)
            # Reads / member adds target a chat_id argument.
            if name in _CHAT_TARGET_TOOLS:
                target = _chat_target_arg(kwargs)
                if not isinstance(target, str) or target not in self._lark_allowed_chats:
                    return self._refuse(
                        name, f"chat_id '{target}' is outside this run's chat"
                    )
                return tool.invoke(kwargs)
            if name == "lark_update_group":
                target = kwargs.get("chat_id")
                # Rename is allowed for the run's own chat (the
                # resolve run's input chat IS the incident group)
                # and for groups this run created — nothing else.
                # _lark_allowed_chats is exactly {input chat} +
                # created groups, so one membership check covers
                # both (the created set is checked explicitly so
                # the intent stays readable if the sets diverge).
                if not isinstance(target, str) or (
                    target not in self._lark_created_chats
                    and target not in self._lark_allowed_chats
                ):
                    return self._refuse(
                        name,
                        f"chat_id '{target}' is not this run's chat "
                        "and was not created by this run — only the "
                        "run's own chat or groups it created may be "
                        "renamed",
                    )
                return tool.invoke(kwargs)
            if name in ("lark_send_message", "lark_send_card"):
                if name == "lark_send_card" and not kwargs.get("receive_id"):
                    # Default recipient: the person this run is talking to.
                    sender_open_id = self._sender_open_id()
                    if sender_open_id:
                        kwargs = {
                            **kwargs,
                            "receive_id": sender_open_id,
                            "receive_id_type": "open_id",
                        }
                receive_type = kwargs.get(
                    "receive_id_type",
                    "open_id" if name == "lark_send_card" else "chat_id",
                )
                receive_id = kwargs.get("receive_id")
                if receive_type == "chat_id":
                    if (
                        not isinstance(receive_id, str)
                        or receive_id not in self._lark_allowed_chats
                    ):
                        return self._refuse(
                            name, f"chat_id '{receive_id}' is outside this run's chat"
                        )
                elif receive_type in ("user_id", "open_id"):
                    if not isinstance(receive_id, str) or (
                        receive_id not in self._lark_sender_ids
                        and receive_id not in self._lark_reminder_recipients
                    ):
                        return self._refuse(
                            name,
                            f"user '{receive_id}' is not the user this run "
                            "is talking to",
                        )
                result = tool.invoke(kwargs)
                if isinstance(result, dict) and "error" not in result:
                    mid = result.get("message_id")
                    if isinstance(mid, str) and mid:
                        self._lark_own_message_ids.add(mid)
                return result
            if name == "lark_reply_message":
                target = kwargs.get("message_id")
                allowed = self._lark_input_message_ids | self._lark_own_message_ids
                if not isinstance(target, str) or target not in allowed:
                    return self._refuse(
                        name,
                        f"message_id '{target}' is not a thread this run "
                        "takes part in",
                    )
                # Replies to any of this run's input message ids (the
                # user's message and its thread root) are the same
                # thread -> one reply key; a reply to one of the bot's
                # own messages keys on that message.
                reply_key = (
                    "input-thread"
                    if target in self._lark_input_message_ids
                    else target
                )
                with self._lark_reply_lock:
                    first = self._lark_replied.get(reply_key)
                    if first is not None:
                        # Duplicate in the same run: do not send again;
                        # tell the model the reply is already posted.
                        return {
                            "ok": True,
                            "duplicate_suppressed": True,
                            "message_id": first.get("message_id"),
                            "root_id": first.get("root_id"),
                            "note": (
                                "A reply to this message was already sent "
                                "in this run; this one was NOT sent again. "
                                "Do not call lark_reply_message again."
                            ),
                            "stub": False,
                            "provenance": "lark:reply_message",
                        }
                    result = tool.invoke(kwargs)
                    if isinstance(result, dict) and "error" not in result:
                        self._lark_replied[reply_key] = result
                        mid = result.get("message_id")
                        if isinstance(mid, str) and mid:
                            self._lark_own_message_ids.add(mid)
                return result
            if name == "lark_create_group":
                result = tool.invoke(kwargs)
                if isinstance(result, dict) and "error" not in result:
                    chat_id = result.get("chat_id")
                    if isinstance(chat_id, str) and chat_id:
                        self._lark_created_chats.add(chat_id)
                        self._lark_allowed_chats.add(chat_id)
                return result
            # lark_upload_image has no chat target — allowed.
            return tool.invoke(kwargs)

        # Phase C: clear the coroutine on the copy. A copy that only
        # replaces ``func`` keeps the wrapped tool's original coroutine
        # — and ``StructuredTool._arun`` prefers the coroutine, so the
        # scope guard above would be silently bypassed under ``ainvoke``
        # (MCP tools carry a coroutine from ``_as_sync_tool``; the
        # refusal branches and the post-call harvesting would never
        # run). With no coroutine, langchain runs the sync ``_guarded``
        # in its threadpool under ``ainvoke`` — the guard applies, and
        # the sync SDK calls inside it never block the event loop.
        return tool.model_copy(update={"func": _guarded, "coroutine": None})


register_agent_class("agent_lark_me", LarkAgent)
