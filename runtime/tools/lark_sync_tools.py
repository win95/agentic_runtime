"""Tasklist membership sync tool (option A) — write synced membership to the user service.

Capability: ``lark_sync``. The agent calls it once per tasklist in a
``mode == sync_membership`` run, after reading that tasklist's tasks:
``tasklist_guid`` from ``lark_list_tasklists`` in this run, and the
member open_ids harvested from the tasklist's tasks in this run. The
user service replaces the stored member set for that tasklist
(replace-set: members no longer listed are removed, ``last_seen_at``
is refreshed for the rest).

The service key is read from the environment inside the call — it is
never a tool argument, so it never reaches the prompt, the tool-call
JSON, or the result. Fail-closed when the key or the URL is not
configured: the tool returns an error dict, it never raises and never
sends an unauthenticated request. The call is a plain HTTP POST with
the same 5-second timeout the platform uses for its user-service
calls (``app/routers/lark.py``).

Authorization lives in ``LarkAgent.scope_tool``, not here: the tool
itself trusts its caller. The guard only lets a sync-mode run call
it, only for a tasklist guid this run listed, and only for member
ids this run read from that tasklist's tasks.
"""

from __future__ import annotations

import os

import httpx
from langchain_core.tools import tool

from runtime.tools.registry import registry

_TOOL_NAME = "lark_sync_tasklist_members"
_USER_SERVICE_TIMEOUT_SECONDS = 5.0


def _err(message: str) -> dict:
    return {
        "error": f"{_TOOL_NAME}: {message}",
        "tool": _TOOL_NAME,
        "stub": False,
        "provenance": "user_service:tasklist_memberships",
    }


def run_lark_sync_tasklist_members(
    *,
    tasklist_guid: str,
    member_open_ids: list[str] | None,
) -> dict:
    """Core sync implementation (service key from the environment)."""
    guid = str(tasklist_guid or "").strip()
    if not guid:
        return _err("tasklist_guid must not be empty — refused")
    if not isinstance(member_open_ids, list):
        return _err("member_open_ids must be a list — refused")
    wanted: list[str] = []
    seen: set[str] = set()
    for member_id in member_open_ids:
        member_id = str(member_id).strip()
        if not member_id or member_id in seen:
            continue
        seen.add(member_id)
        wanted.append(member_id)
    base_url = os.environ.get("USER_SERVICE_URL", "http://localhost:8001").strip()
    service_key = os.environ.get("USER_SERVICE_API_KEY", "")
    if not service_key:
        return _err("USER_SERVICE_API_KEY is not configured — refused")
    if not base_url:
        return _err("USER_SERVICE_URL is not configured — refused")
    url = f"{base_url.rstrip('/')}/admin/lark/tasklist-memberships"
    try:
        resp = httpx.post(
            url,
            json={"tasklist_guid": guid, "member_open_ids": wanted},
            headers={"X-Service-Key": service_key},
            timeout=_USER_SERVICE_TIMEOUT_SECONDS,
        )
    except httpx.RequestError as exc:
        return _err(f"user service unreachable: {exc}")
    if resp.status_code not in (200, 201):
        detail = ""
        try:
            body = resp.json()
            if isinstance(body, dict) and body.get("detail"):
                detail = f": {body['detail']}"
        except ValueError:
            detail = ""
        return _err(f"user service sync failed ({resp.status_code}){detail}")
    try:
        result = resp.json()
    except ValueError:
        return _err("user service returned a non-JSON response")
    if not isinstance(result, dict):
        return _err("user service returned an unexpected response")
    out = dict(result)
    out.setdefault("tool", _TOOL_NAME)
    out.setdefault("stub", False)
    out.setdefault("provenance", "user_service:tasklist_memberships")
    return out


@tool
def lark_sync_tasklist_members(
    tasklist_guid: str, member_open_ids: list[str]
) -> dict:
    """Replace the synced member list of one Lark tasklist in the user service.

    Only for a ``mode == sync_membership`` run: ``tasklist_guid`` must
    come from ``lark_list_tasklists`` in this run, and
    ``member_open_ids`` must be the member ids harvested from that
    tasklist's tasks in this run — never invented. One call per
    tasklist. An empty list syncs to empty only when nothing is
    stored for the tasklist (a no-op); when members are stored, the
    user service refuses the empty replace (409) — a single empty
    read cannot prove the tasklist is empty — and the refusal is
    returned here as an error dict, so the run's result records it.
    Returns added/removed/kept/member_count for the tasklist. Never
    sends a message to anyone.
    """
    return run_lark_sync_tasklist_members(
        tasklist_guid=tasklist_guid, member_open_ids=member_open_ids
    )


registry.register(
    lark_sync_tasklist_members,
    capability="lark_sync",
    permission="lark:write",
    timeout_seconds=30,
    read_only=False,
    # No destructive_target_args on purpose: the tasklist guid comes
    # from a tool result in this run, never from the execution input
    # — declaring it would make guard_destructive_target deny every
    # sync call. The LarkAgent scope guard is the authorizing
    # boundary for this tool (sync mode + guid + members read in
    # this run), and there is no approver on the loop path for the
    # approval hook to reach.
)
