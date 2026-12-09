"""Mission runtime persistence (phase 3, F3/F4/F11).

The DB rows behind ``runtime/mission_runtime.py``: one
``MissionRuntimeRow`` per (session_id, mission_id) plus its single
todo list. The service is the ONLY writer of these tables — the
router's ``write_plan`` node, ``deep_agent_node`` and the todo
approval branch all go through it.

Sync first, async thin: the logic lives in the sync functions (one
implementation, no twin drift); the ``*_async`` twins run them on a
fresh sync session in a worker thread (``asyncio.to_thread``), the
same shape as the router flush path's sync-compat calls. All
production call sites are async, but none of them holds a long-lived
transaction across the call — each call is its own unit of work and
commits before returning. A native async implementation is a
follow-up if the extra connection ever matters; the behaviour contract
is identical either way.

F11 gate (the point of this module): a todo the agent proposes
outside the mission's setup list NEVER lands in the active list
directly — it is stored as ``pending_approval`` and a Lark card is
sent to the run's chat. Only a human approve on that card (see
:func:`apply_approval`) moves it to ``pending``. The cap
(``MISSION_RUNTIME_TODO_MAX``, default 20) is the second trigger:
at the cap, even a setup-list addition proposed mid-run waits for
approval instead of growing the list silently.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.db import SessionLocal
from app.models.execution import Execution
from app.models.mission_runtime import (
    RUNTIME_STATUS_ACTIVE,
    RUNTIME_STATUS_COMPLETED,
    RUNTIME_STATUS_DEACTIVATED,
    RUNTIME_STATUS_EXPIRED,
    TODO_ORIGIN_AGENT,
    TODO_ORIGIN_APPROVED,
    TODO_ORIGIN_SETUP,
    TODO_STATUS_COMPLETED,
    TODO_STATUS_IN_PROGRESS,
    TODO_STATUS_PENDING,
    TODO_STATUS_PENDING_APPROVAL,
    TODO_STATUS_REJECTED,
    MissionRuntimeRow,
    MissionRuntimeTodo,
)
from runtime.mission_runtime import (
    ROUND_MODE,
    active_max_runs,
    active_refresh_hours,
    active_tick_lock_key,
    active_tick_lock_ttl_seconds,
    build_round_input,
    merge_todos,
    merge_work_state,
    mission_runtime_todo_max,
    normalize_agent_todos,
    normalize_todo_content,
    normalize_work_state,
    runtime_thread_id,
    session_is_stale,
    session_max_age_days,
    setup_items_to_refresh,
    todo_content_hash,
)

logger = logging.getLogger(__name__)


def new_runtime_id() -> str:
    """Random id for a runtime row (uuid hex, fits String(64))."""
    return uuid.uuid4().hex


# --- Row <-> dict -------------------------------------------------------


def todo_to_dict(row: MissionRuntimeTodo) -> dict:
    """One todo row as a plain dict (what prompts and tests read)."""
    return {
        "id": row.id,
        "runtime_id": row.runtime_id,
        "content": row.content,
        "status": row.status,
        "priority": row.priority,
        "origin": row.origin,
        "reason": row.reason,
        "proposed_by": row.proposed_by,
        "chat_id": row.chat_id,
        "card_message_id": row.card_message_id,
        "decision_note": row.decision_note,
    }


def runtime_to_dict(row: MissionRuntimeRow, todos: list[dict] | None = None) -> dict:
    """One runtime row as a plain dict (identity + phase-5 state)."""
    return {
        "id": row.id,
        "mission_id": row.mission_id,
        "session_id": row.session_id,
        "thread_id": row.thread_id,
        "generation": row.generation,
        "source": row.source,
        "status": row.status,
        "setup_todos": list(row.setup_todos or []),
        "work_state": normalize_work_state(row.work_state),
        "is_active": row.is_active,
        "last_tick_at": row.last_tick_at,
        "last_refresh_at": row.last_refresh_at,
        "rounds_completed": row.rounds_completed,
        "deactivated_reason": row.deactivated_reason,
        "todos": list(todos or []),
    }


def _touch(row: MissionRuntimeRow) -> None:
    """Mark a runtime as active now (drives the F5 age clock).

    ``updated_at`` is the "last activity" timestamp the F5 rule
    measures from — a touch on every continue/save keeps an actively
    used session fresh. (``onupdate`` would do this on any UPDATE,
    but an explicit stamp makes the intent visible and works even
    when the only change is the touch itself.)
    """
    from app.models.base import _utcnow

    row.updated_at = _utcnow()


# --- Phase 4: continue vs start-new (F5) -------------------------------
#
# One (session_id, mission_id) pair can now have several runtime
# generations. The rule, applied on every turn that touches the DB
# (router write_plan, deep_agent_node, worker pre-run resolve):
#
# - no row yet → create generation 1 ("created");
# - latest row is active AND its session is fresh (age since last
#   activity <= MISSION_RUNTIME_SESSION_MAX_AGE_DAYS) → continue it
#   ("continued") — its open todos + work state load into the run;
# - latest row is stale, completed or deactivated → expire it
#   (status "expired"/kept as-is for completed/deactivated, todos
#   untouched — audit, never deleted) and create the next generation
#   ("new_generation"), which starts from the mission's setup list.
#
# "Different mission" never reaches this function: the router
# clarifies first (resolve_mission names the other mission and asks
# for confirmation), so a new generation here always means "same
# mission, new working session", never a mission switch.


def _latest_runtime_row(db: Session, mission_id: str, session_id: str) -> MissionRuntimeRow | None:
    """The newest generation for (session_id, mission_id), if any."""
    return (
        db.execute(
            select(MissionRuntimeRow)
            .where(
                MissionRuntimeRow.mission_id == mission_id,
                MissionRuntimeRow.session_id == session_id,
            )
            .order_by(MissionRuntimeRow.generation.desc())
        )
        .scalars()
        .first()
    )


def resolve_runtime_for_turn(
    db: Session,
    *,
    mission_id: str,
    session_id: str,
    source: str = "classify",
    setup_todos: list[str] | None = None,
    max_age_days: float | None = None,
) -> tuple[MissionRuntimeRow, str]:
    """Continue the session's runtime or start a new generation (F5).

    Returns ``(row, outcome)`` with outcome "created" | "continued" |
    "new_generation". Idempotent per turn: calling it twice for the
    same fresh session returns the same row ("continued" the second
    time). Never deletes anything — an expired row and its todos stay
    in the DB as the audit trail of the old working session.
    """
    limit = session_max_age_days() if max_age_days is None else float(max_age_days)
    row = _latest_runtime_row(db, mission_id, session_id)
    if row is None:
        created = MissionRuntimeRow(
            id=new_runtime_id(),
            mission_id=mission_id,
            session_id=session_id,
            generation=1,
            thread_id=runtime_thread_id(session_id, mission_id, 1),
            source=source or "classify",
            status=RUNTIME_STATUS_ACTIVE,
            setup_todos=list(setup_todos or []),
            work_state={},
        )
        db.add(created)
        db.commit()
        return created, "created"
    if row.status == RUNTIME_STATUS_ACTIVE and not session_is_stale(
        row.updated_at, max_age_days=limit
    ):
        if setup_todos and not (row.setup_todos or []):
            row.setup_todos = list(setup_todos)
        _touch(row)
        db.commit()
        return row, "continued"
    if row.status == RUNTIME_STATUS_ACTIVE:
        # Stale but still active: F5 expiry. Its todos stay exactly
        # as they were (open items included) — the old working
        # session's record, not work the new generation inherits.
        row.status = RUNTIME_STATUS_EXPIRED
        db.commit()
    next_generation = int(row.generation or 1) + 1
    created = MissionRuntimeRow(
        id=new_runtime_id(),
        mission_id=mission_id,
        session_id=session_id,
        generation=next_generation,
        thread_id=runtime_thread_id(session_id, mission_id, next_generation),
        source=source or "classify",
        status=RUNTIME_STATUS_ACTIVE,
        setup_todos=list(setup_todos or []),
        work_state={},
    )
    db.add(created)
    db.commit()
    return created, "new_generation"


# --- Work state (phase 4, B3 cách (ii)) --------------------------------


def save_work_state(
    db: Session,
    runtime: MissionRuntimeRow,
    *,
    artifacts: list[dict] | None = None,
    last_outcome: str | None = None,
    last_execution_id: str | None = None,
) -> dict:
    """Merge one execution's leftovers into the runtime's work state.

    The merge (dedup, caps) lives in
    ``runtime.mission_runtime.merge_work_state``; this only writes
    the result and touches the row (an execution that left work
    behind counts as runtime activity for the F5 clock). Returns the
    stored work-state dict.
    """
    runtime.work_state = merge_work_state(
        runtime.work_state,
        artifacts=artifacts,
        last_outcome=last_outcome,
        last_execution_id=last_execution_id,
    )
    _touch(runtime)
    db.commit()
    return normalize_work_state(runtime.work_state)


# --- Runtime row --------------------------------------------------------


def ensure_runtime(
    db: Session,
    *,
    mission_id: str,
    session_id: str,
    source: str = "classify",
    setup_todos: list[str] | None = None,
) -> MissionRuntimeRow:
    """Get-or-create the runtime row for (session_id, mission_id).

    Phase 4: this is :func:`resolve_runtime_for_turn` — the F5 rule
    applies here, so a stale session gets a new generation instead of
    the old row. The name stays for the phase-3 callers (router
    write_plan, deep_agent_node); the return value is just the row,
    the outcome ("created"/"continued"/"new_generation") is available
    from ``resolve_runtime_for_turn`` when the caller needs it.
    """
    row, _outcome = resolve_runtime_for_turn(
        db,
        mission_id=mission_id,
        session_id=session_id,
        source=source,
        setup_todos=setup_todos,
    )
    return row


def get_runtime(db: Session, mission_id: str, session_id: str) -> MissionRuntimeRow | None:
    """The runtime row for (session_id, mission_id), or None.

    Phase 4: with generations, this is the LATEST generation — the
    one a new turn continues (or expires). Older generations are
    reachable by id, never through this lookup.
    """
    return _latest_runtime_row(db, mission_id, session_id)


# --- Todo rows ----------------------------------------------------------


def list_todos(
    db: Session, runtime_id: str, *, statuses: tuple[str, ...] | None = None
) -> list[MissionRuntimeTodo]:
    """Todo rows for one runtime, in priority order (then oldest)."""
    stmt = select(MissionRuntimeTodo).where(MissionRuntimeTodo.runtime_id == runtime_id)
    if statuses is not None:
        stmt = stmt.where(MissionRuntimeTodo.status.in_(statuses))
    return list(
        db.execute(stmt.order_by(MissionRuntimeTodo.priority, MissionRuntimeTodo.id))
        .scalars()
        .all()
    )


def list_open_todos(db: Session, runtime_id: str) -> list[dict]:
    """The active list: pending + in_progress, as plain dicts.

    This is what a later execution loads — completed rows are history
    (kept in the DB, never re-loaded as work), pending_approval rows
    wait for a human, rejected rows are audit only.
    """
    return [
        todo_to_dict(row)
        for row in list_todos(
            db, runtime_id, statuses=(TODO_STATUS_PENDING, TODO_STATUS_IN_PROGRESS)
        )
    ]


def get_runtime_with_open_todos(
    db: Session, mission_id: str, session_id: str
) -> tuple[MissionRuntimeRow | None, list[dict]]:
    """(row, open todos) for one session — the execution-load path."""
    row = get_runtime(db, mission_id, session_id)
    if row is None:
        return None, []
    return row, list_open_todos(db, row.id)


def _next_priority(db: Session, runtime_id: str) -> int:
    rows = list_todos(db, runtime_id)
    if not rows:
        return 0
    return max(int(r.priority or 0) for r in rows) + 1


def ensure_todos(
    db: Session,
    runtime: MissionRuntimeRow,
    contents: list[str],
    *,
    origin: str = TODO_ORIGIN_SETUP,
) -> list[dict]:
    """Add setup/skeleton steps missing from the list (dedup by hash).

    Setup steps are the mission's own definition, so they bypass the
    F11 cap and the approval gate — only agent proposals go through
    those. Idempotent: re-ensuring the same skeleton adds nothing.
    """
    existing = {
        r.content_hash for r in list_todos(db, runtime.id) if r.status != TODO_STATUS_REJECTED
    }
    priority = _next_priority(db, runtime.id)
    added: list[MissionRuntimeTodo] = []
    for content in contents:
        content = normalize_todo_content(content)
        if not content:
            continue
        key = todo_content_hash(content)
        if key in existing:
            continue
        existing.add(key)
        row = MissionRuntimeTodo(
            runtime_id=runtime.id,
            content=content,
            content_hash=key,
            status=TODO_STATUS_PENDING,
            priority=priority,
            origin=origin,
        )
        priority += 1
        db.add(row)
        added.append(row)
    if added:
        db.commit()
    return [todo_to_dict(r) for r in list_todos(db, runtime.id)]


def add_todo(
    db: Session,
    runtime: MissionRuntimeRow,
    content: str,
    *,
    origin: str = TODO_ORIGIN_AGENT,
    reason: str | None = None,
    execution_id: str | None = None,
    chat_id: str | None = None,
) -> tuple[MissionRuntimeTodo, str]:
    """Add one todo through the F11 gate.

    Returns ``(row, added_as)`` where ``added_as`` is "active",
    "pending_approval" or "existing" (already in the list — dedup by
    content hash, no second row). A proposal outside the runtime's
    setup list, or past the cap, becomes ``pending_approval`` — it
    joins the active list only after :func:`apply_approval`.
    """
    content = normalize_todo_content(content)
    if not content:
        raise ValueError("todo content must not be empty")
    key = todo_content_hash(content)
    for row in list_todos(db, runtime.id):
        if row.content_hash == key and row.status != TODO_STATUS_REJECTED:
            return row, "existing"
    setup_set = {normalize_todo_content(c) for c in (runtime.setup_todos or [])}
    open_count = len(
        [
            r
            for r in list_todos(db, runtime.id)
            if r.status in (TODO_STATUS_PENDING, TODO_STATUS_IN_PROGRESS)
        ]
    )
    cap = mission_runtime_todo_max()
    if content not in setup_set:
        status = TODO_STATUS_PENDING_APPROVAL
        added_as = "pending_approval"
        reason = reason or "ngoài setup list — chờ phê duyệt"
    elif open_count >= cap:
        status = TODO_STATUS_PENDING_APPROVAL
        added_as = "pending_approval"
        reason = reason or f"đã đủ cap {cap} todo — chờ phê duyệt"
    else:
        status = TODO_STATUS_PENDING
        added_as = "active"
    row = MissionRuntimeTodo(
        runtime_id=runtime.id,
        content=content,
        content_hash=key,
        status=status,
        priority=_next_priority(db, runtime.id),
        origin=origin,
        reason=reason,
        proposed_by=execution_id,
        chat_id=chat_id,
    )
    db.add(row)
    db.commit()
    return row, added_as


# --- End-of-execution reconciliation (F11 gate) ------------------------


def _plan_sync(
    existing: list[dict],
    setup_set: set[str],
    agent_todos: list[dict],
    cap: int,
    claimed_statuses: dict[str, str] | None = None,
) -> dict:
    """Pure plan for :func:`sync_todos_from_agent` (one logic, tested).

    ``existing`` are the runtime's non-rejected todo dicts (with
    "id", "content", "status"). Returns {"update": [(id, status)],
    "add_active": [contents], "add_pending": [(content, reason)]}.
    Rows the agent dropped from its final list are left untouched
    (conservative: a model slip must not delete work — the agent can
    complete or re-list them next round).

    Phase 5 (F12): the caller passes the MERGED list
    (``merge_todos(existing, agent_list)``) as ``agent_todos``, not
    the raw agent list — so a sync is always a merge of the DB list
    with the agent's list, never a replace. ``claimed_statuses`` maps
    content-hash -> the status the agent actually claimed for that
    item: the merged list itself carries the EXISTING row's status
    (first occurrence wins), so without the overlay an agent
    completion (pending -> completed) would be lost. Items the agent
    never mentioned keep their DB status and are never updated.
    """
    by_hash = {todo_content_hash(t["content"]): t for t in existing}
    active_count = sum(
        1 for t in existing if t.get("status") in (TODO_STATUS_PENDING, TODO_STATUS_IN_PROGRESS)
    )
    update: list[tuple[int, str]] = []
    add_active: list[str] = []
    add_pending: list[tuple[str, str]] = []
    claimed_statuses = claimed_statuses or {}
    for item in agent_todos:
        content = item["content"]
        status = item["status"]
        key = todo_content_hash(content)
        row = by_hash.get(key)
        if row is not None:
            current = row.get("status")
            if current in (TODO_STATUS_PENDING_APPROVAL, TODO_STATUS_REJECTED):
                continue  # approval flow owns these rows
            # The agent's claimed status wins over the merged list's
            # carried status — the merged list kept the DB row.
            claimed = claimed_statuses.get(key, status)
            if claimed == TODO_STATUS_COMPLETED and current != TODO_STATUS_COMPLETED:
                update.append((row["id"], TODO_STATUS_COMPLETED))
            elif claimed == TODO_STATUS_IN_PROGRESS and current == TODO_STATUS_PENDING:
                update.append((row["id"], TODO_STATUS_IN_PROGRESS))
            continue
        if content in setup_set:
            if active_count >= cap:
                add_pending.append((content, f"đã đủ cap {cap} todo — chờ phê duyệt"))
            else:
                add_active.append(content)
                active_count += 1
        else:
            reason = (
                f"đã đủ cap {cap} todo — chờ phê duyệt"
                if active_count >= cap
                else "ngoài setup list — chờ phê duyệt"
            )
            add_pending.append((content, reason))
    return {"update": update, "add_active": add_active, "add_pending": add_pending}


def _apply_agent_priority_order(
    db: Session, runtime: MissionRuntimeRow, agent_todos: list[dict]
) -> None:
    """Apply the agent's ordering to the runtime's todo priorities (F12).

    The final order is: the items the agent knows, in the agent's
    order — then every other non-rejected row in its current DB
    order. An agent list that echoes the loaded order (the usual
    case) changes nothing; a deliberate re-sort takes effect. An
    empty agent list is a no-op (a sync that changed nothing must
    not rewrite priorities). Commits only when a priority actually
    moves.
    """
    if not agent_todos:
        return
    rows = [r for r in list_todos(db, runtime.id) if r.status != TODO_STATUS_REJECTED]
    if not rows:
        return
    agent_order = {
        todo_content_hash(t["content"]): i
        for i, t in enumerate(agent_todos)
        if isinstance(t, dict) and normalize_todo_content(t.get("content"))
    }
    known = [r for r in rows if r.content_hash in agent_order]
    unknown = [r for r in rows if r.content_hash not in agent_order]
    known.sort(key=lambda r: agent_order[r.content_hash])
    ordered = known + unknown
    changed = False
    for priority, row in enumerate(ordered):
        if int(row.priority or 0) != priority:
            row.priority = priority
            changed = True
    if changed:
        db.commit()


def _default_card_sender(chat_id: str, card_json: str) -> dict:
    """Send one interactive card to a Lark chat (system-side send).

    Direct ``lark_client`` call (not the agent tool): the worker is
    system code sending to the run's own chat, not the model choosing
    a recipient. Never raises — a failed send is reported, not fatal.
    """
    try:
        from runtime.integrations import lark_client

        return lark_client.send_message(
            receive_id=chat_id,
            receive_id_type="chat_id",
            msg_type="interactive",
            text=card_json,
        )
    except Exception as exc:  # noqa: BLE001 — card send is best-effort
        logger.warning("Todo approval card send failed: %s", exc)
        return {"error": str(exc)}


def send_approval_card(
    *,
    chat_id: str,
    approval: MissionRuntimeTodo,
    sender=None,
) -> dict:
    """One F11 card for one pending approval (fake-able in tests).

    ``sender`` is ``(chat_id, card_json) -> dict``; the default sends
    through ``lark_client``. The card carries approve/reject buttons
    whose value names the approval row — the frame's card-action path
    turns the tap into a ``todo_approval`` execution. Returns the
    send result (or {"error": ...}).
    """
    from runtime.integrations import lark_card

    body = (
        f"Agent muốn thêm việc ngoài danh sách đã định:\n\n**{approval.content}**\n\n"
        f"Lý do: {approval.reason or 'agent đề xuất'}\n\n"
        "Đồng ý thì việc này sẽ vào todo list và được thực hiện tiếp. "
        "Từ chối thì bỏ việc này."
    )
    card_json, problem = lark_card.build_card(
        "Duyệt thêm việc?",
        body,
        template="orange",
        action_buttons=[
            {
                "text": "Đồng ý",
                "type": "primary",
                "value": {
                    "action": "todo_approve",
                    "chat_id": chat_id,
                    "approval_id": approval.id,
                },
            },
            {
                "text": "Từ chối",
                "type": "default",
                "value": {
                    "action": "todo_reject",
                    "chat_id": chat_id,
                    "approval_id": approval.id,
                },
            },
        ],
    )
    if problem:
        return {"error": problem}
    result = (sender or _default_card_sender)(chat_id, card_json)
    return dict(result or {})


def _default_card_updater(message_id: str, card_json: str) -> dict:
    """Update one sent card in place (system-side). Never raises."""
    try:
        from runtime.integrations import lark_client

        return lark_client.update_card(message_id=message_id, card_json=card_json)
    except Exception as exc:  # noqa: BLE001 — card update is best-effort
        logger.warning("Todo approval card update failed: %s", exc)
        return {"error": str(exc)}


def update_approval_card(
    *,
    approval: MissionRuntimeTodo,
    outcome: str,
    updater=None,
) -> dict | None:
    """Replace the F11 card with its decided state (no buttons).

    The WS card callback is acknowledged with an empty response by the
    Lark SDK before the decision is applied, so the card cannot be
    updated from the callback response; the worker updates it here
    after :func:`apply_approval` commits. Only "approved"/"rejected"
    change the card (other outcomes leave the row pending, so the
    buttons must stay). Returns the update result, or None when
    nothing was sent (no card on record / outcome not final).
    """
    if outcome not in ("approved", "rejected") or not approval.card_message_id:
        return None
    from runtime.integrations import lark_card

    approved = outcome == "approved"
    body = (
        f"**{approval.content}**\n\n"
        + (
            "Đã đồng ý — việc này đã vào todo list."
            if approved
            else "Đã từ chối — việc này không được thêm."
        )
    )
    card_json, problem = lark_card.build_card(
        "Đã đồng ý thêm việc" if approved else "Đã từ chối thêm việc",
        body,
        template="green" if approved else "grey",
    )
    if problem:
        return {"error": problem}
    result = (updater or _default_card_updater)(str(approval.card_message_id), card_json)
    return dict(result or {})


def sync_todos_from_agent(
    db: Session,
    runtime: MissionRuntimeRow,
    agent_todos: list[dict] | None,
    *,
    execution_id: str | None = None,
    chat_id: str | None = None,
    send_card=None,
) -> dict:
    """Reconcile the agent's final todo list with the DB (end of run).

    Phase 5 (F12): the sync MERGES — it never replaces. The agent's
    list is first merged with the DB list through the shared
    :func:`runtime.mission_runtime.merge_todos` (dedup by content,
    existing order kept, genuinely new items appended), so a round
    and a user turn in the same session write to the same list
    without clobbering each other even when the second agent's list
    was computed from a stale snapshot: items the other execution
    added are in the DB, so they survive in the merged list. Statuses
    still move only forward (pending -> in_progress -> completed),
    ``pending_approval`` rows are never overwritten (the approval
    flow owns them), and the agent's own ordering of the items it
    knows is applied to priorities — items it never mentioned keep
    their relative DB order after them. Updates statuses for todos
    the agent finished/started, adds setup-list items directly, and
    routes every other new proposal through the F11 gate
    (``pending_approval`` + one Lark card each when ``chat_id`` is
    known; without a chat there is no one to ask, so the proposal
    waits in the DB with no card). Returns {"updated": [...],
    "added": [...], "pending_approval": [...], "cards_sent": int}.
    Never raises for a bad agent list — an empty or malformed list
    is a no-op (the DB list survives the run).
    """
    normalized = normalize_agent_todos(agent_todos)
    existing = [
        todo_to_dict(r) for r in list_todos(db, runtime.id) if r.status != TODO_STATUS_REJECTED
    ]
    setup_set = {normalize_todo_content(c) for c in (runtime.setup_todos or [])}
    cap = mission_runtime_todo_max()
    # F12 merge: the canonical union of the DB list and the agent's
    # list, in one shared rule (existing order first, new items
    # appended, dedup by content). _plan_sync still decides statuses
    # from the agent's CLAIMED statuses (the merged list carries the
    # DB row's status for known items).
    merged = merge_todos(existing, normalized)
    claimed = {todo_content_hash(t["content"]): t["status"] for t in normalized}
    plan = _plan_sync(existing, setup_set, merged, cap, claimed_statuses=claimed)
    updated: list[MissionRuntimeTodo] = []
    for row_id, status in plan["update"]:
        row = db.get(MissionRuntimeTodo, row_id)
        if row is not None and row.status != status:
            row.status = status
            updated.append(row)
    added: list[dict] = []
    priority = _next_priority(db, runtime.id)
    for content in plan["add_active"]:
        row = MissionRuntimeTodo(
            runtime_id=runtime.id,
            content=content,
            content_hash=todo_content_hash(content),
            status=TODO_STATUS_PENDING,
            priority=priority,
            origin=TODO_ORIGIN_SETUP,
            proposed_by=execution_id,
        )
        priority += 1
        db.add(row)
        added.append(row)
    pending: list[MissionRuntimeTodo] = []
    for content, reason in plan["add_pending"]:
        row = MissionRuntimeTodo(
            runtime_id=runtime.id,
            content=content,
            content_hash=todo_content_hash(content),
            status=TODO_STATUS_PENDING_APPROVAL,
            priority=priority,
            origin=TODO_ORIGIN_AGENT,
            reason=reason,
            proposed_by=execution_id,
            chat_id=chat_id,
        )
        priority += 1
        db.add(row)
        pending.append(row)
    if updated or added or pending:
        _touch(runtime)
        db.commit()
    # F12 priority: the agent's order for the items it knows wins —
    # the round re-sorts the todo after it works ("viết lại và sắp
    # xếp lại todo sau mỗi vòng"). Items the agent never mentioned
    # keep their relative DB order after them; pending_approval rows
    # are not reordered (the approval flow owns them). A list that
    # echoes the loaded order (the usual case) changes nothing.
    _apply_agent_priority_order(db, runtime, normalized)
    # Cards go out after the commit: the approval row must exist
    # before a human can tap approve on it.
    cards_sent = 0
    if pending and chat_id:
        for row in pending:
            result = send_approval_card(chat_id=chat_id, approval=row, sender=send_card)
            if not result.get("error"):
                cards_sent += 1
                row.card_message_id = str(result.get("message_id") or "")
        if cards_sent:
            db.commit()
    elif pending:
        logger.info(
            "Runtime %s: %d todo(s) pending approval but no chat_id — no card sent",
            runtime.id,
            len(pending),
        )
    return {
        "updated": [todo_to_dict(r) for r in updated],
        "added": [todo_to_dict(r) for r in added],
        "pending_approval": [todo_to_dict(r) for r in pending],
        "cards_sent": cards_sent,
    }


# --- F11 approval decision ---------------------------------------------


def apply_approval(
    db: Session,
    approval_id: int,
    decision: str,
    *,
    note: str | None = None,
    expected_chat_id: str | None = None,
    update_card=None,
) -> tuple[MissionRuntimeTodo | None, str]:
    """Apply a human decision to a pending approval.

    After a final decision ("approved"/"rejected") the sent card is
    updated in place via :func:`update_approval_card` (``update_card``
    is ``(message_id, card_json) -> dict``, fake-able in tests).

    Returns ``(row, outcome)`` where outcome is "approved" (row is
    now ``pending`` in the active list), "rejected" (row kept as
    ``rejected`` for audit), "not_pending" (already decided — the
    tap is a duplicate, not an error) or "capped" (approve asked but
    the active list is already at the cap — the row stays
    ``pending_approval``). Unknown ids return (None, "not_found").

    Phase 6 (final, F6 hardening) adds two refusals, both without
    changing the row:

    - ``"runtime_inactive"`` — the todo belongs to a runtime that is
      no longer active (``expired``/``completed``/``deactivated``),
      or to an active runtime whose session went stale (F5: the
      stale row is expired here, mirroring
      :func:`resolve_runtime_for_turn`, and the decision belongs to
      the new generation's list, not the old one). Approving into a
      dead runtime would resurrect work the new session never saw.
    - ``"wrong_chat"`` — ``expected_chat_id`` was given (the card
      path always gives it) and the row's ``chat_id`` names another
      chat: a card value is attacker-controlled text anyone in the
      group can copy, so a decision must only apply to its own chat's
      todo. Rows without a recorded ``chat_id`` (legacy) skip this
      check rather than failing closed on old data.
    """
    row = db.get(MissionRuntimeTodo, approval_id)
    if row is None:
        return None, "not_found"
    if row.status != TODO_STATUS_PENDING_APPROVAL:
        return row, "not_pending"
    runtime = db.get(MissionRuntimeRow, row.runtime_id)
    if runtime is None or runtime.status != RUNTIME_STATUS_ACTIVE:
        return row, "runtime_inactive"
    if session_is_stale(runtime.updated_at):
        runtime.status = RUNTIME_STATUS_EXPIRED
        db.commit()
        return row, "runtime_inactive"
    if (
        expected_chat_id
        and row.chat_id
        and str(row.chat_id) != str(expected_chat_id)
    ):
        return row, "wrong_chat"
    if decision == "reject":
        row.status = TODO_STATUS_REJECTED
        row.decision_note = note or "user từ chối trên card"
        db.commit()
        update_approval_card(approval=row, outcome="rejected", updater=update_card)
        return row, "rejected"
    if decision != "approve":
        return row, "not_pending"
    open_count = len(
        [
            r
            for r in list_todos(db, row.runtime_id)
            if r.status in (TODO_STATUS_PENDING, TODO_STATUS_IN_PROGRESS)
        ]
    )
    if open_count >= mission_runtime_todo_max():
        return row, "capped"
    row.status = TODO_STATUS_PENDING
    row.origin = TODO_ORIGIN_APPROVED
    row.decision_note = note or "user đồng ý trên card"
    db.commit()
    update_approval_card(approval=row, outcome="approved", updater=update_card)
    return row, "approved"


# --- Phase 5: active mode (F9+F10/F12) ---------------------------------
#
# An active runtime is a beat-driven loop, NOT a ``while True`` in a
# Celery task (task timeout + visibility timeout + the reaper failing
# stale RUNNING executions after 7200s make a real infinite task
# unworkable — see docs/mission-runtime.md §B5). Runner choice: (b)
# ONE beat task sweeping every active runtime every
# ``MISSION_RUNTIME_ACTIVE_TICK_MINUTES`` minutes (the thin Celery
# task ``app.worker.tasks.tick_active_runtimes`` calls
# :func:`tick_all_active_runtimes` here). Option (a) — one Schedule
# row per runtime — was rejected: a Schedule dispatches an execution
# directly, so "skip this tick / refresh instead / deactivate" would
# still need a second decision mechanism in front of it, plus a
# Schedule-row lifecycle (create on activate, delete on deactivate)
# that the sweep gets for free from the ``is_active`` flag.
#
# One tick, per runtime (see :func:`tick_runtime` for the exact
# order): lock (Redis SET NX) -> stale/expired? -> cap reached? ->
# open todos? round : refresh-due? refresh : idle. ``last_tick_at``
# moves on every tick that looks at the runtime, including ticks
# that do nothing. ``rounds_completed`` counts DISPATCHED rounds (a
# round execution runs async in Celery; the tick cannot wait for its
# result — so the cap is enforced on dispatch, and the deactivation
# itself is observed at the next tick: the 5th round still runs in
# its own runtime, and the tick after it deactivates).
#
# Two guards keep ticks from piling up: the Redis lock (two ticks
# never decide for one runtime at the same time) and the in-flight
# check (a new round is not dispatched while the previous round's
# execution is still QUEUED/RUNNING). The in-flight check looks
# ONLY at round executions (``mode == active_round``): per F12 a
# round does NOT wait for a user turn in the same session — both
# write to the same todo list and the F12 merge keeps it consistent.
# The residual risk (round + user turn picking the same todo at the
# same time) is accepted: the second sync marks it completed
# idempotently, and each run loads the todo list fresh at start.
#
# F5 note: a tick writes ``last_tick_at``, and any UPDATE to the row
# also moves ``updated_at`` (``onupdate``) — the F5 age clock. So an
# active runtime does NOT expire by age while the beat is running;
# its lifetime is bounded by the 5-round cap and setup exhaustion
# instead. The stale check in the tick is the safety net for a beat
# outage longer than a day (or a runtime re-activated late): then
# the tick expires it instead of running a round on stale work.


def get_runtime_by_id(db: Session, runtime_id: str) -> MissionRuntimeRow | None:
    """One runtime row by id, or None."""
    return db.get(MissionRuntimeRow, runtime_id)


def list_active_runtimes(db: Session) -> list[MissionRuntimeRow]:
    """Every runtime in active mode (``is_active``), oldest first."""
    return list(
        db.execute(
            select(MissionRuntimeRow)
            .where(MissionRuntimeRow.is_active.is_(True))
            .order_by(MissionRuntimeRow.created_at, MissionRuntimeRow.id)
        )
        .scalars()
        .all()
    )


def activate_runtime(db: Session, runtime_id: str) -> tuple[MissionRuntimeRow | None, str]:
    """Switch a runtime into active mode (manual, user/admin).

    Returns ``(row, outcome)`` with outcome "activated" |
    "already_active" | "expired" | "not_found". Idempotent: activating
    an already-active runtime is a no-op, not an error. An expired
    row is refused (it never resumes — activate the latest generation
    instead). A re-activation (after a cap/manual deactivate) starts
    a fresh 5-round budget (``rounds_completed`` reset) and re-seeds
    the setup todos, so the runtime has work to do on the next tick.
    """
    row = db.get(MissionRuntimeRow, runtime_id)
    if row is None:
        return None, "not_found"
    if row.status == RUNTIME_STATUS_EXPIRED:
        return row, "expired"
    if row.is_active:
        return row, "already_active"
    row.is_active = True
    row.status = RUNTIME_STATUS_ACTIVE
    row.deactivated_reason = None
    row.rounds_completed = 0
    ensure_todos(db, row, list(row.setup_todos or []), origin=TODO_ORIGIN_SETUP)
    _touch(row)
    db.commit()
    return row, "activated"


def deactivate_runtime(
    db: Session, runtime_id: str, reason: str | None = None
) -> tuple[MissionRuntimeRow | None, str]:
    """Switch a runtime out of active mode (manual, user/admin).

    Returns ``(row, outcome)`` with outcome "deactivated" |
    "already_inactive" | "not_found". Idempotent: deactivating an
    already-inactive runtime is a no-op, not an error. The todos stay
    in the DB (a later user turn continues the same generation
    through ``resolve_runtime_for_turn`` — a deactivated row is not
    expired, so the next turn continues it, it just stops ticking).
    """
    row = db.get(MissionRuntimeRow, runtime_id)
    if row is None:
        return None, "not_found"
    if not row.is_active:
        return row, "already_inactive"
    row.is_active = False
    if row.status == RUNTIME_STATUS_ACTIVE:
        row.status = RUNTIME_STATUS_DEACTIVATED
    row.deactivated_reason = reason or "manual"
    _touch(row)
    db.commit()
    return row, "deactivated"


def _latest_chat_id(db: Session, session_id: str) -> str | None:
    """Best-effort chat_id for a session, from its latest execution.

    The runtime row does not store ``chat_id`` (the session id is a
    hash of chat+user and is not reversible), so a round recovers it
    from the newest execution input in the same session. None when
    no execution in the session ever carried one (e.g. a runtime
    created by a scheduled run) — the round then works the todos
    without replying in chat.
    """
    rows = list(
        db.execute(
            select(Execution)
            .where(Execution.session_id == session_id)
            .order_by(Execution.created_at.desc())
            .limit(20)
        )
        .scalars()
        .all()
    )
    for row in rows:
        chat_id = (row.input or {}).get("chat_id")
        if isinstance(chat_id, str) and chat_id:
            return chat_id
    return None


def has_inflight_round(db: Session, runtime: MissionRuntimeRow) -> bool:
    """True when a previous round of this runtime is still running.

    A round execution is QUEUED/RUNNING in the same (session,
    mission) with ``mode == active_round`` in its input. The worker
    stamps ``execution.mission_runtime_id`` only AFTER a run
    finishes, so the check keys on session+mission+mode instead of
    the stamp — and it deliberately ignores user turns (F12: a round
    does not wait for a user turn).
    """
    rows = list(
        db.execute(
            select(Execution).where(
                Execution.session_id == runtime.session_id,
                Execution.mission_id == runtime.mission_id,
                Execution.status.in_(("QUEUED", "RUNNING")),
            )
        )
        .scalars()
        .all()
    )
    return any((r.input or {}).get("mode") == ROUND_MODE for r in rows)


def refresh_todos_from_setup(
    db: Session, runtime: MissionRuntimeRow, *, now: datetime | None = None
) -> dict:
    """Re-seed a runtime's todos from its setup list (F11 refresh rule).

    Only setup items the runtime has NO row for at all are added —
    completed items are never re-added (no repeat of finished work),
    open items are already in the list, pending_approval items wait
    for a human, rejected items were refused by a human. ``now``
    defaults to UTC now. ``last_refresh_at`` moves on every refresh,
    even one that adds nothing — otherwise the next tick (5 minutes
    later) would refresh again immediately instead of waiting out
    the full rest. Returns {"added": [contents], "added_count": n}.
    """
    from app.models.base import _utcnow

    now = now or _utcnow()
    existing = [todo_to_dict(r) for r in list_todos(db, runtime.id)]
    to_add = setup_items_to_refresh(runtime.setup_todos, existing)
    if to_add:
        ensure_todos(db, runtime, to_add, origin=TODO_ORIGIN_SETUP)
    runtime.last_refresh_at = now
    _touch(runtime)
    db.commit()
    return {"added": to_add, "added_count": len(to_add)}


def complete_round_todo(
    db: Session, runtime_id: str | None, todo_id: int | None
) -> str:
    """Close the todo an active round targeted (the round SUCCEEDED).

    Returns "completed" | "already_done" | "not_open" | "not_found".
    Idempotent: a todo that is already completed (the agent's own
    sync, a redelivered task, a second call) stays as it is and
    reports "already_done". Only an open todo (pending/in_progress)
    of THIS runtime is closed — a pending_approval or rejected row is
    owned by the approval flow and is never touched ("not_open"), and
    a todo of another runtime is "not_found". The caller decides when
    a round counts as successful; a FAILED round never calls this, so
    its todo stays open for the next round.
    """
    if not runtime_id or not isinstance(todo_id, int) or isinstance(todo_id, bool):
        return "not_found"
    todo = db.get(MissionRuntimeTodo, todo_id)
    if todo is None or todo.runtime_id != runtime_id:
        return "not_found"
    if todo.status == TODO_STATUS_COMPLETED:
        return "already_done"
    if todo.status not in (TODO_STATUS_PENDING, TODO_STATUS_IN_PROGRESS):
        return "not_open"
    todo.status = TODO_STATUS_COMPLETED
    db.commit()
    return "completed"


def complete_round_todo_for_execution(db: Session, execution, status: str) -> str | None:
    """Worker hook: close the round's target todo when the run SUCCEEDED.

    ``execution`` is the finished Execution row. Returns the
    :func:`complete_round_todo` outcome, or None when this was not a
    successful active round with a target (user turns, scheduled runs,
    FAILED/INTERRUPTED rounds). Never raises — a failure here must not
    turn a finished run into a failed one.
    """
    from runtime.mission_runtime import round_target_todo_id

    if status != "SUCCEEDED":
        return None
    input_data = execution.input or {}
    todo_id = round_target_todo_id(input_data)
    if todo_id is None:
        return None
    runtime_id = input_data.get("mission_runtime_id") or execution.mission_runtime_id
    try:
        return complete_round_todo(db, runtime_id, todo_id)
    except Exception as exc:  # noqa: BLE001 — never fails a finished run
        logger.warning("Round todo completion failed for %s: %s", execution.id, exc)
        db.rollback()
        return None


def tick_runtime(
    db: Session,
    runtime_id: str,
    *,
    redis_client=None,
    now: datetime | None = None,
) -> dict:
    """One beat tick for one active runtime (phase 5).

    Returns an outcome dict {"action": ..., "runtime_id": ...,
    ...}. Actions: "not_found" (no such row), "inactive" (not in
    active mode — nothing to do), "expired" (F5: session idle longer
    than the limit, or already expired — switched off, no round),
    "deactivated" (rounds hit the cap — switched off, no round),
    "locked" (another tick holds the Redis lock — skip),
    "lock_unavailable" (Redis itself unreachable — fail closed,
    skip), "in_flight" (the previous round still runs — skip),
    "round" (one execution dispatched, ``execution_id``),
    "round_failed" (execution could not be created — ``problems``,
    no round counted), "refreshed" (todo list re-seeded from setup,
    ``added``), "setup_exhausted" (refresh added nothing and nothing
    waits for approval — no work left, switched off as completed),
    "idle" (todo empty and the 1h rest is not over yet — nothing).
    ``last_tick_at`` moves on every action except "not_found" /
    "inactive" (those are not ticks of an active runtime).
    """
    from app.models.base import _utcnow

    now = now or _utcnow()
    row = db.get(MissionRuntimeRow, runtime_id)
    if row is None:
        return {"action": "not_found", "runtime_id": runtime_id}
    if not row.is_active:
        return {"action": "inactive", "runtime_id": row.id}

    def _done(action: str, **extra) -> dict:
        row.last_tick_at = now
        _touch(row)
        db.commit()
        return {"action": action, "runtime_id": row.id, **extra}

    # F5: a session idle longer than the limit stops ticking. The
    # check reads updated_at BEFORE this tick touches the row (a
    # touch here would make it fresh again by definition).
    if row.status == RUNTIME_STATUS_EXPIRED or session_is_stale(row.updated_at):
        row.status = RUNTIME_STATUS_EXPIRED
        row.is_active = False
        row.deactivated_reason = "session_expired"
        return _done("expired")

    # F9+F10: the cap is enforced at the START of the tick, so the
    # 5th round — dispatched by the previous tick — still runs in
    # its own runtime, and THIS tick switches the runtime off.
    if int(row.rounds_completed or 0) >= active_max_runs():
        row.is_active = False
        row.status = RUNTIME_STATUS_DEACTIVATED
        row.deactivated_reason = "max_rounds_reached"
        return _done("deactivated", rounds_completed=int(row.rounds_completed or 0))

    # One round at a time per runtime: Redis SET NX, TTL one tick
    # interval + margin. The lock covers the decide+dispatch below
    # (fast DB work, far inside the TTL); the round itself runs
    # async in Celery and is guarded separately by the in-flight
    # check. A crashed tick releases the lock by TTL expiry.
    lock_key = active_tick_lock_key(row.id)
    lock_token = f"tick-{uuid.uuid4().hex[:12]}"
    try:
        if redis_client is None:
            from runtime.router.pending import broker_redis

            redis_client = broker_redis()
        acquired = redis_client.set(
            lock_key, lock_token, nx=True, ex=active_tick_lock_ttl_seconds()
        )
    except Exception as exc:  # noqa: BLE001 — Redis down: fail closed
        logger.warning("Active runtime tick %s: lock unavailable: %s", row.id, exc)
        return _done("lock_unavailable", error=str(exc))
    if not acquired:
        return _done("locked")
    try:
        if has_inflight_round(db, row):
            return _done("in_flight")

        open_todos = list_open_todos(db, row.id)
        if open_todos:
            # One ROUND: one execution in this runtime — same
            # (session_id, mission_id, generation), the runtime's
            # per-session thread (resolved by the worker before the
            # run, phase 4), the slim runtime record for the layer-2
            # gate, through the normal execution path so every
            # gate/limit applies. rounds_completed counts the
            # dispatch; the run itself is async.
            from app.services import execution_service

            # The round's target: the first open todo (priority
            # order). Its id rides in the input; the worker closes it
            # when the round succeeds (complete_round_todo).
            input_data = build_round_input(
                runtime_to_dict(row),
                chat_id=_latest_chat_id(db, row.session_id),
                target_todo=open_todos[0],
            )
            execution, problems = execution_service.create_execution(
                db,
                row.mission_id,
                input_data,
                session_id=row.session_id,
                user_id=None,
            )
            if execution is None:
                return _done("round_failed", problems=list(problems or []))
            row.rounds_completed = int(row.rounds_completed or 0) + 1
            return _done(
                "round",
                execution_id=execution.id,
                rounds_completed=int(row.rounds_completed),
            )

        # Todo empty: rest until the refresh is due. The first
        # refresh (last_refresh_at None) is always due — a runtime
        # whose setup todos were all finished still gets one
        # re-seed attempt before anything else happens.
        refresh_due = (
            row.last_refresh_at is None
            or (now - (row.last_refresh_at or now)).total_seconds() >= active_refresh_hours() * 3600
        )
        if not refresh_due:
            return _done("idle")
        refreshed = refresh_todos_from_setup(db, row, now=now)
        if not refreshed["added"]:
            waiting_approval = list_todos(db, row.id, statuses=(TODO_STATUS_PENDING_APPROVAL,))
            if not waiting_approval:
                # Every setup item is done (or was refused) and
                # nothing waits for a human: no work will ever come
                # from this runtime again. Switch it off as
                # completed instead of ticking an empty list forever
                # (docs §B5: "tự tắt khi hết setup todo").
                row.is_active = False
                row.status = RUNTIME_STATUS_COMPLETED
                row.deactivated_reason = "setup_exhausted"
                return _done("setup_exhausted", added=[])
        return _done("refreshed", added=refreshed["added"])
    finally:
        try:
            redis_client.delete(lock_key)
        except Exception:  # noqa: BLE001 — lock release is best-effort (TTL backs it)
            logger.debug("Active runtime tick %s: lock release failed", row.id)


def tick_all_active_runtimes(
    db: Session, *, redis_client=None, now: datetime | None = None
) -> dict:
    """Sweep every active runtime once (the beat task's body).

    One tick per runtime; a failure on one runtime is recorded in
    "failed" and never stops the sweep. Returns {"ticked": n,
    "rounds": [execution_ids], "refreshed": [runtime_ids],
    "idle": n, "skipped": {action: [runtime_ids]}, "failed": [...]}.
    """
    from app.models.base import _utcnow

    now = now or _utcnow()
    runtimes = list_active_runtimes(db)
    summary: dict = {
        "ticked": 0,
        "rounds": [],
        "refreshed": [],
        "idle": 0,
        "skipped": {},
        "failed": [],
    }
    for runtime in runtimes:
        try:
            outcome = tick_runtime(db, runtime.id, redis_client=redis_client, now=now)
        except Exception as exc:  # noqa: BLE001 — one bad runtime never stops the sweep
            logger.warning("Active runtime tick %s failed: %s", runtime.id, exc)
            summary["failed"].append({"runtime_id": runtime.id, "error": str(exc)})
            continue
        summary["ticked"] += 1
        action = outcome.get("action")
        if action == "round":
            summary["rounds"].append(outcome.get("execution_id"))
        elif action in ("refreshed", "setup_exhausted"):
            summary["refreshed"].append(runtime.id)
        elif action == "idle":
            summary["idle"] += 1
        elif action in ("locked", "lock_unavailable", "in_flight", "expired", "deactivated"):
            summary["skipped"].setdefault(action, []).append(runtime.id)
        else:  # round_failed and anything unexpected: visible, not silent
            summary["failed"].append({"runtime_id": runtime.id, "error": str(outcome)})
    return summary


# --- Async twins (one logic, sync session in a worker thread) -----------
#
# Each twin opens its own short-lived sync session — it never takes
# the caller's AsyncSession. Callers pass no db; a None db at the
# call site means "no DB available, skip" and is decided there.


def _run_sync(fn, *args, **kwargs):
    # expire_on_commit=False: rows returned to async callers stay
    # readable after this session closes (a committed-then-detached
    # row with expired attributes raises on access).
    db = SessionLocal(expire_on_commit=False)
    try:
        return fn(db, *args, **kwargs)
    finally:
        db.close()


async def resolve_runtime_for_turn_async(
    *,
    mission_id: str,
    session_id: str,
    source: str = "classify",
    setup_todos: list[str] | None = None,
    max_age_days: float | None = None,
) -> tuple[dict, str]:
    """Async twin of :func:`resolve_runtime_for_turn`.

    Returns ``(runtime_dict, outcome)`` — a plain dict, not the ORM
    row (the row is detached once the worker thread's session
    closes). Callers that need the id/thread read them off the dict.
    """

    def _resolve(db: Session):
        row, outcome = resolve_runtime_for_turn(
            db,
            mission_id=mission_id,
            session_id=session_id,
            source=source,
            setup_todos=setup_todos,
            max_age_days=max_age_days,
        )
        return runtime_to_dict(row), outcome

    return await asyncio.to_thread(_run_sync, _resolve)


async def save_work_state_async(
    runtime_id: str,
    *,
    artifacts: list[dict] | None = None,
    last_outcome: str | None = None,
    last_execution_id: str | None = None,
) -> dict:
    """Async twin of :func:`save_work_state` ({} when the row is gone)."""

    def _save(db: Session) -> dict:
        runtime = db.get(MissionRuntimeRow, runtime_id)
        if runtime is None:
            return {}
        return save_work_state(
            db,
            runtime,
            artifacts=artifacts,
            last_outcome=last_outcome,
            last_execution_id=last_execution_id,
        )

    return await asyncio.to_thread(_run_sync, _save)


async def ensure_runtime_async(
    *,
    mission_id: str,
    session_id: str,
    source: str = "classify",
    setup_todos: list[str] | None = None,
) -> MissionRuntimeRow:
    return await asyncio.to_thread(
        _run_sync,
        ensure_runtime,
        mission_id=mission_id,
        session_id=session_id,
        source=source,
        setup_todos=setup_todos,
    )


async def get_runtime_with_open_todos_async(
    mission_id: str, session_id: str
) -> tuple[MissionRuntimeRow | None, list[dict]]:
    return await asyncio.to_thread(_run_sync, get_runtime_with_open_todos, mission_id, session_id)


async def ensure_todos_async(
    runtime_id: str, contents: list[str], *, origin: str = TODO_ORIGIN_SETUP
) -> list[dict]:
    def _ensure(db: Session) -> list[dict]:
        runtime = db.get(MissionRuntimeRow, runtime_id)
        if runtime is None:
            return []
        return ensure_todos(db, runtime, contents, origin=origin)

    return await asyncio.to_thread(_run_sync, _ensure)


async def sync_todos_from_agent_async(
    runtime_id: str,
    agent_todos: list[dict] | None,
    *,
    execution_id: str | None = None,
    chat_id: str | None = None,
    send_card=None,
) -> dict:
    def _sync(db: Session) -> dict:
        runtime = db.get(MissionRuntimeRow, runtime_id)
        if runtime is None:
            return {"updated": [], "added": [], "pending_approval": [], "cards_sent": 0}
        return sync_todos_from_agent(
            db,
            runtime,
            agent_todos,
            execution_id=execution_id,
            chat_id=chat_id,
            send_card=send_card,
        )

    return await asyncio.to_thread(_run_sync, _sync)


async def apply_approval_async(
    approval_id: int, decision: str, *, note: str | None = None,
    expected_chat_id: str | None = None,
) -> tuple[dict | None, str]:
    """Async twin of :func:`apply_approval`.

    Returns ``(todo_dict, outcome)`` — a plain dict, not the ORM row
    (the row is detached once the worker thread's session closes).
    """

    def _apply(db: Session):
        row, outcome = apply_approval(
            db, approval_id, decision, note=note, expected_chat_id=expected_chat_id
        )
        return (todo_to_dict(row) if row is not None else None, outcome)

    return await asyncio.to_thread(_run_sync, _apply)


# --- Phase 5 async twins (activate / deactivate / list / tick) --------


async def list_active_runtimes_async() -> list[dict]:
    """Async twin of :func:`list_active_runtimes` (plain dicts)."""

    def _list(db: Session) -> list[dict]:
        return [runtime_to_dict(row) for row in list_active_runtimes(db)]

    return await asyncio.to_thread(_run_sync, _list)


async def activate_runtime_async(runtime_id: str) -> tuple[dict | None, str]:
    """Async twin of :func:`activate_runtime` (plain dict + outcome)."""

    def _activate(db: Session):
        row, outcome = activate_runtime(db, runtime_id)
        return (runtime_to_dict(row) if row is not None else None, outcome)

    return await asyncio.to_thread(_run_sync, _activate)


async def deactivate_runtime_async(
    runtime_id: str, reason: str | None = None
) -> tuple[dict | None, str]:
    """Async twin of :func:`deactivate_runtime` (plain dict + outcome)."""

    def _deactivate(db: Session):
        row, outcome = deactivate_runtime(db, runtime_id, reason)
        return (runtime_to_dict(row) if row is not None else None, outcome)

    return await asyncio.to_thread(_run_sync, _deactivate)


async def tick_all_active_runtimes_async(*, redis_client=None) -> dict:
    """Async twin of :func:`tick_all_active_runtimes` (the beat sweep).

    ``redis_client`` is injected by tests; production passes None
    (the sweep builds the broker client itself, on the worker
    thread — a Redis client built on another thread's loop is still
    fine, it is sync I/O).
    """

    def _tick(db: Session) -> dict:
        return tick_all_active_runtimes(db, redis_client=redis_client)

    return await asyncio.to_thread(_run_sync, _tick)
