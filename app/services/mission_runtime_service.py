"""Mission runtime persistence (phase 3, F3/F4/F11)."""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime, timedelta

from sqlalchemy import select
from sqlalchemy.orm import Session

from infra.db import SessionLocal
from infra.models.execution import Execution
from infra.models.mission_runtime import (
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
    ACTIVE_CHAIN_LOCK_TTL_SECONDS,
    ROUND_MODE,
    active_cycle_rest_minutes,
    active_max_cycles,
    active_max_todos_per_cycle,
    active_tick_lock_key,
    active_tick_lock_ttl_seconds,
    build_round_input,
    is_todo_circuit_broken,
    is_todo_no_progress_stuck,
    merge_todos,
    merge_work_state,
    mission_runtime_todo_max,
    normalize_agent_todos,
    normalize_todo_content,
    normalize_work_state,
    record_budget_stop,
    record_no_progress,
    reset_budget_stop,
    reset_no_progress,
    round_outcome_changed,
    round_target_todo_id,
    round_todo_label_id,
    runtime_thread_id,
    session_is_stale,
    session_max_age_days,
    setup_items_to_refresh,
    strip_round_todo_label,
    todo_content_hash,
)

logger = logging.getLogger(__name__)


def new_runtime_id() -> str:
    """Random id for a runtime row (uuid hex, fits String(64))."""
    return uuid.uuid4().hex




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
    """One runtime row as a plain dict (identity + cycle state)."""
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
        "cycles_completed": row.cycles_completed,
        "cycle_rest_until": row.cycle_rest_until,
        "cycle_rounds": row.cycle_rounds,
        "deactivated_reason": row.deactivated_reason,
        "todos": list(todos or []),
    }


def _touch(row: MissionRuntimeRow) -> None:
    """Mark a runtime as active now (drives the F5 age clock)."""
    from infra.models.base import _utcnow

    row.updated_at = _utcnow()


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
    """Continue the session's runtime or start a new generation (F5)."""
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




def save_work_state(
    db: Session,
    runtime: MissionRuntimeRow,
    *,
    artifacts: list[dict] | None = None,
    last_outcome: str | None = None,
    last_execution_id: str | None = None,
) -> dict:
    """Merge one execution's leftovers into the runtime's work state."""
    if runtime.status != RUNTIME_STATUS_ACTIVE:
        return normalize_work_state(runtime.work_state)
    runtime.work_state = merge_work_state(
        runtime.work_state,
        artifacts=artifacts,
        last_outcome=last_outcome,
        last_execution_id=last_execution_id,
    )
    _touch(runtime)
    db.commit()
    return normalize_work_state(runtime.work_state)




def ensure_runtime(
    db: Session,
    *,
    mission_id: str,
    session_id: str,
    source: str = "classify",
    setup_todos: list[str] | None = None,
) -> MissionRuntimeRow:
    """Get-or-create the runtime row for (session_id, mission_id)."""
    row, _outcome = resolve_runtime_for_turn(
        db,
        mission_id=mission_id,
        session_id=session_id,
        source=source,
        setup_todos=setup_todos,
    )
    return row


def get_runtime(db: Session, mission_id: str, session_id: str) -> MissionRuntimeRow | None:
    """The runtime row for (session_id, mission_id), or None."""
    return _latest_runtime_row(db, mission_id, session_id)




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
    """The active list: pending + in_progress, as plain dicts."""
    return [
        todo_to_dict(row)
        for row in list_todos(
            db, runtime_id, statuses=(TODO_STATUS_PENDING, TODO_STATUS_IN_PROGRESS)
        )
    ]


def list_actionable_todos(db: Session, runtime_id: str) -> list[dict]:
    """Open todos the chain may still dispatch (stuck-filtered)."""
    row = db.get(MissionRuntimeRow, runtime_id)
    if row is None:
        return []
    cycle = int(row.cycles_completed or 0)
    return [
        todo
        for todo in list_open_todos(db, runtime_id)
        if not is_todo_circuit_broken(row.work_state, todo["id"], cycle)
        and not is_todo_no_progress_stuck(row.work_state, todo["id"], cycle)
    ]


def _no_actionable_reason(db: Session, row: MissionRuntimeRow) -> str:
    """Why a cycle with open todos has nothing actionable (recorded)."""
    cycle = int(row.cycles_completed or 0)
    broken = any(
        is_todo_circuit_broken(row.work_state, todo["id"], cycle)
        for todo in list_open_todos(db, row.id)
    )
    stuck = any(
        is_todo_no_progress_stuck(row.work_state, todo["id"], cycle)
        for todo in list_open_todos(db, row.id)
    )
    if broken and not stuck:
        return "cycle_budget_breaker"
    if stuck and not broken:
        return "cycle_no_progress"
    return "cycle_no_actionable"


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
    """Add setup/skeleton steps missing from the list (dedup by hash)."""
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
    """Add one todo through the F11 gate."""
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




def _plan_sync(
    existing: list[dict],
    setup_set: set[str],
    agent_todos: list[dict],
    cap: int,
    claimed_statuses: dict[str, str] | None = None,
) -> dict:
    """Pure plan for :func:`sync_todos_from_agent` (one logic, tested)."""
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
    """Apply the agent's ordering to the runtime's todo priorities (F12)."""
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
    # Only the rows the agent mentioned move — and only among the
    # slots they already occupy. A partial report (one round's todo)
    # must not scramble the rows the agent never mentioned.
    slots = [i for i, r in enumerate(rows) if r.content_hash in agent_order]
    mentioned = [rows[i] for i in slots]
    if len(mentioned) < 2:
        return
    mentioned.sort(key=lambda r: agent_order[r.content_hash])
    ordered = list(rows)
    for slot, row in zip(slots, mentioned):
        ordered[slot] = row
    changed = False
    for priority, row in enumerate(ordered):
        if int(row.priority or 0) != priority:
            row.priority = priority
            changed = True
    if changed:
        db.commit()


def _default_card_sender(chat_id: str, card_json: str) -> dict:
    """Send one interactive card to a Lark chat (system-side send)."""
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
    """One F11 card for one pending approval (fake-able in tests)."""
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
    """Replace the F11 card with its decided state (no buttons)."""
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


def _resolve_round_labels(agent_todos: list[dict] | None, rows: list) -> list[dict] | None:
    """Map items labelled ``#<id> — …`` or ``#<id> - …`` onto that runtime row's exact content."""
    # A round names its target as round_todo_label(id, content); the
    # agent echoes the label, sometimes with paraphrased text. The id is
    # the stable key: when it names one of THIS runtime's rows, the
    # item is that row (status carried over), whatever the text says.
    # A label naming no row of this runtime is dropped, leaving the
    # text to the normal content match / F11 gate. The label survives
    # normalize_agent_todos upstream so this is the one place it is read.
    if not isinstance(agent_todos, list):
        return agent_todos
    by_id = {r.id: r for r in rows}
    out: list = []
    for item in agent_todos:
        if isinstance(item, dict):
            content = item.get("content")
            row = by_id.get(round_todo_label_id(content))
            if row is not None:
                item = {**item, "content": row.content}
            elif isinstance(content, str):
                item = {**item, "content": strip_round_todo_label(normalize_todo_content(content))}
        out.append(item)
    return out


def sync_todos_from_agent(
    db: Session,
    runtime: MissionRuntimeRow,
    agent_todos: list[dict] | None,
    *,
    execution_id: str | None = None,
    chat_id: str | None = None,
    send_card=None,
) -> dict:
    """Reconcile the agent's final todo list with the DB (end of run)."""
    if runtime.status != RUNTIME_STATUS_ACTIVE:
        return {"updated": [], "added": [], "pending_approval": [], "cards_sent": 0}
    rows = [r for r in list_todos(db, runtime.id) if r.status != TODO_STATUS_REJECTED]
    normalized = normalize_agent_todos(_resolve_round_labels(agent_todos, rows))
    existing = [todo_to_dict(r) for r in rows]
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




def apply_approval(
    db: Session,
    approval_id: int,
    decision: str,
    *,
    note: str | None = None,
    expected_chat_id: str | None = None,
    update_card=None,
) -> tuple[MissionRuntimeTodo | None, str]:
    """Apply a human decision to a pending approval."""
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


#
# An active runtime runs in CYCLES, not rounds (2026-12-09): one
# cycle chains rounds until the todo list is empty, then completes
# (recorded output only) and rests until the next cycle; the cap
# counts completed cycles. See docs/mission-runtime.md §"Triển khai
# pha 5 (chu kỳ)" for the runner choice, the tick order, and the
# guards (Redis lock, in-flight check, F5 expiry without tick touch).
#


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
    """Switch a runtime into active mode (manual, user/admin)."""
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
    row.cycles_completed = 0
    row.cycle_rounds = 0
    row.cycle_rest_until = None
    ensure_todos(db, row, list(row.setup_todos or []), origin=TODO_ORIGIN_SETUP)
    _touch(row)
    db.commit()
    return row, "activated"


def deactivate_runtime(
    db: Session, runtime_id: str, reason: str | None = None
) -> tuple[MissionRuntimeRow | None, str]:
    """Switch a runtime out of active mode (manual, user/admin)."""
    row = db.get(MissionRuntimeRow, runtime_id)
    if row is None:
        return None, "not_found"
    if not row.is_active:
        return row, "already_inactive"
    row.is_active = False
    if row.status == RUNTIME_STATUS_ACTIVE:
        row.status = RUNTIME_STATUS_DEACTIVATED
    row.deactivated_reason = reason or "manual"
    row.cycle_rest_until = None
    _touch(row)
    db.commit()
    return row, "deactivated"


def _latest_message_context(db: Session, session_id: str) -> dict:
    """Best-effort reply context for a session (chat/message/sender)."""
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
    chat_id = message_id = sender_id = None
    for row in rows:
        data = row.input or {}
        if chat_id is None:
            candidate = data.get("chat_id")
            if isinstance(candidate, str) and candidate:
                chat_id = candidate
        if message_id is None:
            candidate = data.get("message_id")
            if isinstance(candidate, str) and candidate:
                message_id = candidate
        if sender_id is None:
            candidate = data.get("sender_id")
            if isinstance(candidate, dict) and candidate.get("open_id"):
                sender_id = candidate
        if chat_id and message_id and sender_id:
            break
    return {"chat_id": chat_id, "message_id": message_id, "sender_id": sender_id}


def has_inflight_round(db: Session, runtime: MissionRuntimeRow) -> bool:
    """True when a previous round of this runtime is still running."""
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


def start_new_cycle(
    db: Session, runtime: MissionRuntimeRow, *, now: datetime | None = None
) -> dict:
    """Generate a fresh todo list from the mission setup (cycle start)."""
    from infra.models.base import _utcnow

    now = now or _utcnow()
    reopened_contents: list[str] = []
    if not list_open_todos(db, runtime.id):
        setup_set = {normalize_todo_content(c) for c in (runtime.setup_todos or [])}
        reopened = []
        for row in list_todos(db, runtime.id):
            if (
                row.status == TODO_STATUS_COMPLETED
                and normalize_todo_content(row.content) in setup_set
            ):
                row.status = TODO_STATUS_PENDING
                reopened.append(row)
        reopened_contents = [row.content for row in reopened]
        if reopened:
            db.commit()
    existing = [todo_to_dict(r) for r in list_todos(db, runtime.id)]
    to_add = setup_items_to_refresh(runtime.setup_todos, existing)
    if to_add:
        ensure_todos(db, runtime, to_add, origin=TODO_ORIGIN_SETUP)
    runtime.last_refresh_at = now
    runtime.cycle_rest_until = None
    runtime.cycle_rounds = 0
    db.commit()
    return {"reopened": reopened_contents, "added": to_add, "open": list_open_todos(db, runtime.id)}


def complete_cycle(
    db: Session,
    runtime: MissionRuntimeRow,
    *,
    now: datetime | None = None,
    ended: str = "exhausted",
) -> dict:
    """Record one finished cycle (recorded output only, no Lark message)."""
    from infra.models.base import _utcnow

    now = now or _utcnow()
    cycles = int(runtime.cycles_completed or 0) + 1
    runtime.cycles_completed = cycles
    if cycles >= active_max_cycles():
        runtime.is_active = False
        runtime.status = RUNTIME_STATUS_DEACTIVATED
        runtime.deactivated_reason = "max_cycles_reached"
        runtime.cycle_rest_until = None
        db.commit()
        return {
            "action": "deactivated",
            "reason": "max_cycles_reached",
            "cycles_completed": cycles,
            "ended": ended,
        }
    runtime.cycle_rest_until = now + timedelta(minutes=active_cycle_rest_minutes())
    db.commit()
    return {
        "action": "cycle_complete",
        "cycles_completed": cycles,
        "cycle_rest_until": runtime.cycle_rest_until,
        "ended": ended,
    }


def _dispatch_round_locked(db: Session, row: MissionRuntimeRow) -> dict:
    """Dispatch one round for the first actionable todo (caller holds the lock)."""
    if not row.is_active or row.status != RUNTIME_STATUS_ACTIVE:
        return {"action": "not_active"}
    # Group 1: the daily cost cap pauses scheduled/active dispatch
    # until tomorrow (interactive runs never dispatch here).
    try:
        from runtime.llm_cost import cost_caps_allow_dispatch

        allowed, reason = cost_caps_allow_dispatch(row.mission_id)
        if not allowed:
            logger.info("Active runtime %s: dispatch paused: %s", row.id, reason)
            return {"action": "cost_capped", "reason": reason}
    except Exception as exc:  # noqa: BLE001 — cost check never breaks a tick
        logger.warning("Active runtime %s: cost check failed open: %s", row.id, exc)
    if has_inflight_round(db, row):
        return {"action": "in_flight"}
    open_todos = list_actionable_todos(db, row.id)
    if not open_todos:
        return {"action": "no_actionable_todos"}
    if int(row.cycle_rounds or 0) >= active_max_todos_per_cycle():
        return {"action": "cycle_capped"}
    context = _latest_message_context(db, row.session_id)
    input_data = build_round_input(
        runtime_to_dict(row),
        chat_id=context["chat_id"],
        target_todo=open_todos[0],
        message_id=context["message_id"],
        sender_id=context["sender_id"],
    )
    from app.services import execution_service

    execution, problems = execution_service.create_execution(
        db,
        row.mission_id,
        input_data,
        session_id=row.session_id,
        user_id=None,
    )
    if execution is None:
        return {"action": "round_failed", "problems": list(problems or [])}
    row.cycle_rounds = int(row.cycle_rounds or 0) + 1
    row.rounds_completed = int(row.rounds_completed or 0) + 1
    return {
        "action": "round",
        "execution_id": execution.id,
        "rounds_completed": int(row.rounds_completed),
        "cycle_rounds": int(row.cycle_rounds),
    }


def dispatch_round(db: Session, row: MissionRuntimeRow, *, redis_client=None) -> dict:
    """Dispatch one round, taking the tick lock (the worker chain's entry)."""
    lock_key = active_tick_lock_key(row.id)
    lock_token = f"chain-{uuid.uuid4().hex[:12]}"
    try:
        if redis_client is None:
            from runtime.router.pending import broker_redis

            redis_client = broker_redis()
        acquired = redis_client.set(
            lock_key, lock_token, nx=True, ex=ACTIVE_CHAIN_LOCK_TTL_SECONDS
        )
    except Exception as exc:  # noqa: BLE001 — Redis down: fail closed
        logger.warning("Active runtime chain %s: lock unavailable: %s", row.id, exc)
        return {"action": "lock_unavailable", "error": str(exc)}
    if not acquired:
        return {"action": "locked"}
    try:
        outcome = _dispatch_round_locked(db, row)
        if outcome.get("action") == "round":
            db.commit()
        return outcome
    finally:
        try:
            redis_client.delete(lock_key)
        except Exception:  # noqa: BLE001 — lock release is best-effort (TTL backs it)
            logger.debug("Active runtime chain %s: lock release failed", row.id)


def _round_made_progress(round_progress: dict | None, work_state: dict | None) -> bool:
    """Progress = plan changed, artifact produced, or outcome really changed."""
    signals = round_progress if isinstance(round_progress, dict) else {}
    if signals.get("todo_changed") or signals.get("new_artifact"):
        return True
    return round_outcome_changed(work_state)


def chain_after_round(
    db: Session,
    execution,
    status: str,
    *,
    redis_client=None,
    now: datetime | None = None,
    worker_stop_reason: str | None = None,
    round_progress: dict | None = None,
) -> dict:
    """Worker hook: chain the next round, or complete the cycle."""
    from infra.models.base import _utcnow

    now = now or _utcnow()
    if status not in ("SUCCEEDED", "FAILED"):
        return {"action": "skipped", "reason": f"status_{status}"}
    input_data = execution.input or {}
    target_todo_id = round_target_todo_id(input_data)
    if target_todo_id is None:
        return {"action": "not_a_round"}
    runtime_id = input_data.get("mission_runtime_id") or execution.mission_runtime_id
    if not runtime_id:
        return {"action": "not_a_round"}
    row = db.get(MissionRuntimeRow, runtime_id)
    if row is None or not row.is_active or row.status != RUNTIME_STATUS_ACTIVE:
        return {"action": "skipped", "reason": "runtime_not_active"}
    if row.status == RUNTIME_STATUS_EXPIRED or session_is_stale(row.updated_at):
        row.status = RUNTIME_STATUS_EXPIRED
        row.is_active = False
        row.deactivated_reason = "session_expired"
        db.commit()
        return {"action": "expired"}
    # Item 5: the todo sync already ran inside the graph, so a #id close
    # in this round already left the open list — only a still-open target
    # counts (or clears) a budget-stop, never a closed one.
    open_todos = list_open_todos(db, row.id)
    if target_todo_id in {todo["id"] for todo in open_todos}:
        cycle = int(row.cycles_completed or 0)
        if worker_stop_reason:
            row.work_state = record_budget_stop(row.work_state, target_todo_id, cycle)
            # Group 7 measurement: worker budget hits per todo (the
            # signal the adaptive rule reads next cycle).
            from runtime.mission_runtime import budget_stop_count

            logger.info(
                "Worker budget hit: todo %s, cycle %d, consecutive stops %d (reason: %s)",
                target_todo_id,
                cycle,
                budget_stop_count(row.work_state, target_todo_id, cycle),
                worker_stop_reason,
            )
        else:
            row.work_state = reset_budget_stop(row.work_state, target_todo_id)
        # No-progress stop: same chain-time ordering — a #id close
        # already left the open list, so it wins over the count.
        if _round_made_progress(round_progress, row.work_state):
            row.work_state = reset_no_progress(row.work_state, target_todo_id)
        else:
            row.work_state = record_no_progress(row.work_state, target_todo_id, cycle)
        db.commit()
    if list_actionable_todos(db, row.id):
        if int(row.cycle_rounds or 0) >= active_max_todos_per_cycle():
            return complete_cycle(db, row, now=now, ended="cycle_todo_limit")
        return dispatch_round(db, row, redis_client=redis_client)
    return complete_cycle(db, row, now=now, ended=_no_actionable_reason(db, row))


def _start_cycle_and_dispatch(db: Session, row: MissionRuntimeRow, *, now: datetime) -> dict:
    """Start a new cycle (fresh list), then dispatch its first round."""
    started = start_new_cycle(db, row, now=now)
    if started["open"]:
        return _dispatch_round_locked(db, row)
    waiting = list_todos(db, row.id, statuses=(TODO_STATUS_PENDING_APPROVAL,))
    if waiting:
        # Nothing to work but a human decision is pending: wait out
        # one rest, then try again instead of spinning every tick.
        row.cycle_rest_until = now + timedelta(minutes=active_cycle_rest_minutes())
        db.commit()
        return {"action": "idle", "waiting_approval": True}
    row.is_active = False
    row.status = RUNTIME_STATUS_COMPLETED
    row.deactivated_reason = "setup_exhausted"
    db.commit()
    return {"action": "setup_exhausted", "added": []}


def tick_runtime(
    db: Session,
    runtime_id: str,
    *,
    redis_client=None,
    now: datetime | None = None,
) -> dict:
    """One beat tick for one active runtime (cycle model)."""
    from infra.models.base import _utcnow

    now = now or _utcnow()
    row = db.get(MissionRuntimeRow, runtime_id)
    if row is None:
        return {"action": "not_found", "runtime_id": runtime_id}
    if not row.is_active:
        return {"action": "inactive", "runtime_id": row.id}

    def _done(action: str, **extra) -> dict:
        row.last_tick_at = now
        db.commit()
        return {"action": action, "runtime_id": row.id, **extra}

    # F5: a session idle longer than the limit stops ticking. The
    # check reads updated_at BEFORE this tick touches the row — and
    # the tick never refreshes updated_at (no _touch, no onupdate),
    # so an active runtime still expires by age.
    if row.status == RUNTIME_STATUS_EXPIRED or session_is_stale(row.updated_at):
        row.status = RUNTIME_STATUS_EXPIRED
        row.is_active = False
        row.deactivated_reason = "session_expired"
        return _done("expired")

    # F9+F10: the cap counts COMPLETED cycles, checked at tick start
    # (the chain deactivates at completion; this is the safety net).
    if int(row.cycles_completed or 0) >= active_max_cycles():
        row.is_active = False
        row.status = RUNTIME_STATUS_DEACTIVATED
        row.deactivated_reason = "max_cycles_reached"
        return _done("deactivated", cycles_completed=int(row.cycles_completed or 0))

    # One decision at a time per runtime: Redis SET NX. The lock
    # covers the decide+dispatch below (fast DB work, far inside the
    # TTL); the round itself runs async in Celery and is guarded
    # separately by the in-flight check. A crashed tick releases the
    # lock by TTL expiry.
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
        # Resting between cycles: idle, even with open todos (a user
        # turn works those directly; the next cycle picks up the rest).
        if row.cycle_rest_until is not None and now < row.cycle_rest_until:
            return _done("idle")
        if list_actionable_todos(db, row.id):
            # Rest over (or mid-cycle after a skipped chain): resume
            # the list. A rest-over resume starts a new cycle.
            if row.cycle_rest_until is not None:
                row.cycle_rest_until = None
                row.cycle_rounds = 0
                db.commit()
            if int(row.cycle_rounds or 0) >= active_max_todos_per_cycle():
                return _done(**complete_cycle(db, row, now=now, ended="cycle_todo_limit"))
            return _done(**_dispatch_round_locked(db, row))
        if list_open_todos(db, row.id):
            # Open todos exist but all are stuck this cycle (breaker
            # or no-progress) — the cycle ends, they retry next cycle.
            return _done(**complete_cycle(db, row, now=now, ended=_no_actionable_reason(db, row)))
        # No open todos.
        if row.cycle_rest_until is not None:
            # Rest over: start a new cycle (fresh list from the mission).
            return _done(**_start_cycle_and_dispatch(db, row, now=now))
        if list_todos(db, row.id):
            # The cycle ended without a recorded completion (chain
            # skipped, or a user turn emptied the list): record it.
            return _done(**complete_cycle(db, row, now=now))
        # Never had any todos: first cycle (fresh list from the mission).
        return _done(**_start_cycle_and_dispatch(db, row, now=now))
    finally:
        try:
            redis_client.delete(lock_key)
        except Exception:  # noqa: BLE001 — lock release is best-effort (TTL backs it)
            logger.debug("Active runtime tick %s: lock release failed", row.id)


def tick_all_active_runtimes(
    db: Session, *, redis_client=None, now: datetime | None = None
) -> dict:
    """Sweep every active runtime once (the beat task's body)."""
    from infra.models.base import _utcnow

    now = now or _utcnow()
    runtimes = list_active_runtimes(db)
    summary: dict = {
        "ticked": 0,
        "rounds": [],
        "cycles": [],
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
        elif action in ("cycle_complete", "setup_exhausted"):
            summary["cycles"].append(runtime.id)
        elif action == "idle":
            summary["idle"] += 1
        elif action in ("locked", "lock_unavailable", "in_flight", "expired", "deactivated"):
            summary["skipped"].setdefault(action, []).append(runtime.id)
        else:  # round_failed and anything unexpected: visible, not silent
            summary["failed"].append({"runtime_id": runtime.id, "error": str(outcome)})
    return summary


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
    """Async twin of :func:`resolve_runtime_for_turn`."""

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
    """Async twin of :func:`apply_approval`."""

    def _apply(db: Session):
        row, outcome = apply_approval(
            db, approval_id, decision, note=note, expected_chat_id=expected_chat_id
        )
        return (todo_to_dict(row) if row is not None else None, outcome)

    return await asyncio.to_thread(_run_sync, _apply)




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
    """Async twin of :func:`tick_all_active_runtimes` (the beat sweep)."""

    def _tick(db: Session) -> dict:
        return tick_all_active_runtimes(db, redis_client=redis_client)

    return await asyncio.to_thread(_run_sync, _tick)
