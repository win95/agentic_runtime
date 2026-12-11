"""LarkAgent — the Lark agent's own policy (agent_lark_me, Step 3)."""

from __future__ import annotations

import json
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
    """Value of one tool argument, flat or in the official-server nesting."""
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
    """The chat a chat-scoped tool call targets (flat or MCP-nested)."""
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
    """Extract the task dicts from a task-tool result, any shape."""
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
        # Reply log (per run, tran 2026-12-10): every lark_reply_message
        # attempt in order — target, text, message_id, sent or the
        # error. No reply is suppressed (the agent judges whether a
        # second reply is needed); each reply result carries the list
        # of replies already sent this run so the agent can see what
        # the user already has, and reconcile_outcome() records what
        # was actually delivered. The lock keeps the log ordered when
        # the model emits parallel reply calls.
        self._lark_reply_lock = threading.Lock()
        self._lark_reply_log: list[dict] = []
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
        """True when remind recipients are the tasks' own assignees."""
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
        """Add assignees of todo tasks in a task-tool result."""
        tasks = _tasks_from_result(result)
        for task in tasks:
            if not isinstance(task, dict):
                continue
            status = task.get("status")
            if status is not None and str(status).lower() != "todo":
                continue
            self._lark_reminder_recipients |= _member_ids_from_task(task)

    def _harvest_sync_members(self, tasklist_guid: str, result) -> None:
        """Add member ids of a tasklist's tasks, for the sync guard."""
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

    def _replies_sent_listing(self) -> list[dict]:
        """Replies already delivered this run (message_id + short preview)."""
        return [
            {"message_id": e["message_id"], "preview": _preview(e["text"])}
            for e in self._lark_reply_log
            if e["sent"]
        ]

    def reconcile_outcome(self, outcome: dict) -> str | None:
        """Make the run's answer what the reply tool actually delivered.

        The session history and the stored answer are built from
        ``outcome["summary"]``. When this run called lark_reply_message,
        that becomes the delivered reply texts in order, plus a marked
        line for each reply that was NOT sent (with its error) — never
        the model's own claim. Returns a one-line note, or None when
        the run sent no reply (outcome untouched).
        """
        log = list(self._lark_reply_log)
        if not log:
            return None
        sent = [e for e in log if e["sent"]]
        failed = [e for e in log if not e["sent"]]
        parts = [e["text"] for e in sent if e["text"]]
        for e in failed:
            parts.append(
                f"[KHÔNG gửi được tới Lark: «{_preview(e['text'])}» — lỗi: "
                f"{_preview(e['error'] or 'unknown', 160)}]"
            )
        if not sent:
            parts.insert(0, "[Chưa gửi được tin trả lời nào tới Lark trong lượt này.]")
        answer = "\n\n".join(parts)
        outcome["summary"] = answer
        for item in outcome.get("evidence") or []:
            if isinstance(item, dict) and item.get("kind") == "guest_reply":
                item["summary"] = answer
        outcome["lark_replies"] = [
            {k: e[k] for k in ("message_id", "sent", "error")} | {"preview": _preview(e["text"])}
            for e in log
        ]
        return (
            f"Lark delivery: {len(sent)} reply(s) sent, {len(failed)} not sent"
            + (f" ({'; '.join(_preview(e['error'] or '', 80) for e in failed)})" if failed else "")
        )

    def scope_tool(self, tool, session_id: str, mission_id: str = ""):
        """Wrap a Lark tool with this run's chat scope."""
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
                with self._lark_reply_lock:
                    result = tool.invoke(kwargs)
                    sent = isinstance(result, dict) and "error" not in result
                    mid = result.get("message_id") if isinstance(result, dict) else None
                    if sent and isinstance(mid, str) and mid:
                        self._lark_own_message_ids.add(mid)
                    self._lark_reply_log.append(
                        {
                            "target": target,
                            "text": _reply_plain_text(kwargs.get("text")),
                            "message_id": mid if sent else None,
                            "sent": sent,
                            "error": (
                                None
                                if sent
                                else str((result or {}).get("error") if isinstance(result, dict) else result)
                            ),
                        }
                    )
                    sent_so_far = self._replies_sent_listing()
                if isinstance(result, dict):
                    result = {**result, "replies_sent_this_run": sent_so_far}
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


REPLY_PREVIEW_CHARS = 80


def _reply_plain_text(text) -> str:
    """The reply text as the user reads it (JSON text content unwrapped)."""
    if not isinstance(text, str):
        return "" if text is None else str(text)
    stripped = text.strip()
    if stripped.startswith("{"):
        try:
            data = json.loads(stripped)
        except ValueError:
            return text
        if isinstance(data, dict) and isinstance(data.get("text"), str):
            return data["text"]
    return text


def _preview(text, limit: int = REPLY_PREVIEW_CHARS) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


register_agent_class("agent_lark_me", LarkAgent)
# The CRM manager bot (2026-12-11) chats on Lark with the same per-run
# chat scope and reply log; nothing in LarkAgent is agent-id specific.
register_agent_class("agent_manager_crm", LarkAgent)
