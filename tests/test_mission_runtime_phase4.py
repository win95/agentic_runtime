"""Mission runtime — pha 4 (2026-12-09): tiếp tục vs bắt đầu mới (F5) +
work state đầy đủ (B3 cách (ii)) + filter history theo mission_runtime
(D8) + checkpointer Postgres per-session thread (F8).

Local only (NOT pushed). No Postgres, no live model, no Lark thật:
SQLite in-memory (conftest), fake PostgresSaver module cho wiring,
InMemorySaver/MemorySaver cho logic threading. Ghi rõ trong từng test
phần nào cần tran smoke trên Postgres thật (xem docs/mission-runtime.md
§"Triển khai pha 4").
"""

from __future__ import annotations

import asyncio
import os
import pathlib
import subprocess
import sys
import types
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import update as sa_update
from sqlalchemy.exc import IntegrityError

import runtime.mission_graph as mission_graph
from app import models
from app.config import settings
from app.models.mission_runtime import (
    RUNTIME_STATUS_ACTIVE,
    RUNTIME_STATUS_EXPIRED,
    MissionRuntimeRow,
)
from app.services import mission_runtime_service as service
from app.services import session_service
from runtime.interrupt import agent_thread_id
from runtime.mission_runtime import (
    artifact_from_result_file,
    merge_work_state,
    normalize_work_state,
    render_work_state_block,
    resolve_run_thread_id,
    runtime_thread_id,
    session_age_days,
    session_is_stale,
)
from runtime.router.mission_binding import set_binding
from runtime.router.resolve_mission import (
    mission_clarify_reply,
    resolve_mission_by_rules,
    resolve_mission_node,
)

MISSION_ID = "agent_lark_me_mission"
SESSION_ID = "lark-abc123"

SETUP = ["Đọc yêu cầu trong chat", "Xác định việc cần làm", "Trả lời user"]


class FakeRedis:
    """Minimal Redis stand-in (same shape as the phase-1 tests)."""

    def __init__(self):
        self.store: dict = {}

    def get(self, key):
        value = self.store.get(key)
        return value.encode() if isinstance(value, str) else value

    def set(self, key, value, ex=None):
        self.store[key] = value

    def delete(self, key):
        self.store.pop(key, None)


def _set_old(db_session, row, days: float) -> None:
    """Move a runtime row's last activity ``days`` into the past.

    Core UPDATE with an explicit value: the column ``onupdate`` only
    fires for columns NOT explicitly set, so the old timestamp sticks
    (an ORM attribute set + commit would be overwritten by onupdate).
    """
    old = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=days)
    db_session.execute(
        sa_update(MissionRuntimeRow).where(MissionRuntimeRow.id == row.id).values(updated_at=old)
    )
    db_session.commit()
    db_session.expire_all()


# --- F5: continue vs start-new ------------------------------------------


def test_resolve_fresh_session_creates_generation_1(db_session):
    row, outcome = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id=SESSION_ID, setup_todos=SETUP
    )
    assert outcome == "created"
    assert row.generation == 1
    assert row.thread_id == f"{SESSION_ID}:{MISSION_ID}"
    assert row.status == RUNTIME_STATUS_ACTIVE
    assert list(row.setup_todos or []) == SETUP
    assert normalize_work_state(row.work_state) == {
        "artifacts": [],
        "last_outcome": "",
        "last_execution_id": "",
    }


def test_resolve_fresh_session_continues_same_runtime(db_session):
    row, _ = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id=SESSION_ID, setup_todos=SETUP
    )
    service.ensure_todos(db_session, row, SETUP)
    row2, outcome = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id=SESSION_ID, setup_todos=SETUP
    )
    assert outcome == "continued"
    assert row2.id == row.id
    assert row2.generation == 1
    # Open todos survive the continue — the next execution loads them.
    _, open_todos = service.get_runtime_with_open_todos(db_session, MISSION_ID, SESSION_ID)
    assert [t["content"] for t in open_todos] == SETUP


def test_resolve_stale_session_starts_new_generation(db_session):
    row, _ = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id=SESSION_ID, setup_todos=SETUP
    )
    service.ensure_todos(db_session, row, SETUP)
    _set_old(db_session, row, days=2)
    assert session_is_stale(row.updated_at, max_age_days=1)

    row2, outcome = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id=SESSION_ID, setup_todos=SETUP
    )
    assert outcome == "new_generation"
    assert row2.id != row.id
    assert row2.generation == 2
    assert row2.thread_id == f"{SESSION_ID}:{MISSION_ID}:g2"
    assert row2.status == RUNTIME_STATUS_ACTIVE
    # The old generation is expired, NOT deleted — its todos stay as audit.
    old = db_session.get(MissionRuntimeRow, row.id)
    assert old.status == RUNTIME_STATUS_EXPIRED
    assert old.generation == 1
    old_todos = service.list_todos(db_session, old.id)
    assert len(old_todos) == len(SETUP)
    # The new generation starts from the setup list, not the old todos
    # (the skeleton is ensured by write_plan in production — here the
    # test ensures it directly, as the router would).
    service.ensure_todos(db_session, row2, SETUP)
    _, open_todos = service.get_runtime_with_open_todos(db_session, MISSION_ID, SESSION_ID)
    assert [t["content"] for t in open_todos] == SETUP
    assert all(t["runtime_id"] == row2.id for t in open_todos)


def test_session_age_uses_last_activity_not_creation(db_session):
    row, _ = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id=SESSION_ID
    )
    _set_old(db_session, row, days=0.5)
    db_session.refresh(row)
    assert session_age_days(row.updated_at) < 1
    assert not session_is_stale(row.updated_at, max_age_days=1)
    # A 2-day-old session is stale even though its "creation" is the
    # same row — the clock is last activity (updated_at).
    _set_old(db_session, row, days=2)
    db_session.refresh(row)
    assert session_age_days(row.updated_at) > 1
    assert session_is_stale(row.updated_at, max_age_days=1)
    # None (a row that predates the timestamp) never continues.
    assert session_is_stale(None, max_age_days=1)


def test_unique_key_allows_many_generations_but_not_dupes(db_session):
    row, _ = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id=SESSION_ID
    )
    _set_old(db_session, row, days=2)
    row2, outcome = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id=SESSION_ID
    )
    assert outcome == "new_generation"
    assert row2.generation == 2
    # A second generation-2 row for the same pair violates the unique key.
    db_session.add(
        MissionRuntimeRow(
            id="dupe-gen2",
            mission_id=MISSION_ID,
            session_id=SESSION_ID,
            generation=2,
            thread_id=f"{SESSION_ID}:{MISSION_ID}:g2",
            source="classify",
            status=RUNTIME_STATUS_ACTIVE,
            setup_todos=[],
            work_state={},
        )
    )
    with pytest.raises(IntegrityError):
        db_session.commit()
    db_session.rollback()


def test_runtime_thread_id_shapes():
    assert runtime_thread_id("s", "m", 1) == "s:m"
    assert runtime_thread_id("s", "m", 2) == "s:m:g2"
    assert runtime_thread_id("s", "m", 0) == "s:m"


# --- Work state (B3 cách (ii)) ------------------------------------------


def test_work_state_save_and_load_roundtrip(db_session):
    row, _ = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id=SESSION_ID
    )
    saved = service.save_work_state(
        db_session,
        row,
        artifacts=[
            {
                "minio_key": "artifacts/agents/x/report.md",
                "filename": "report.md",
                "size": 123,
                "url": "https://minio.example/report.md",
            }
        ],
        last_outcome="Đã gửi báo cáo tháng 10, còn chờ user xác nhận.",
        last_execution_id="exec-1",
    )
    assert saved["artifacts"][0]["filename"] == "report.md"
    assert saved["last_outcome"].startswith("Đã gửi báo cáo")
    assert saved["last_execution_id"] == "exec-1"
    # The next execution loads the same work state off the row.
    reloaded, _ = service.get_runtime_with_open_todos(db_session, MISSION_ID, SESSION_ID)
    assert normalize_work_state(reloaded.work_state) == saved
    block = render_work_state_block(reloaded.work_state)
    assert "report.md" in block
    assert "Đã gửi báo cáo tháng 10" in block
    assert "artifacts/agents/x/report.md" in block


def test_work_state_skips_inline_only_files():
    # An exported file that never reached MinIO (no object_key, no
    # URL) is already in the ExecutionResult — it is not duplicated
    # into work state.
    assert (
        artifact_from_result_file({"name": "r.md", "path": "output/r.md", "content": "x"}) is None
    )
    artifact = artifact_from_result_file(
        {"name": "r.md", "object_key": "artifacts/x/r.md", "url": "https://m/r.md"}
    )
    assert artifact is not None and artifact["minio_key"] == "artifacts/x/r.md"


def test_work_state_caps_artifacts_and_outcome():
    many = [
        {"minio_key": f"k{i}", "filename": f"f{i}.md", "size": 1, "url": f"https://m/{i}"}
        for i in range(12)
    ]
    merged = merge_work_state(None, artifacts=many, last_outcome="x" * 5000)
    assert len(merged["artifacts"]) == 10  # most recent win
    assert merged["artifacts"][-1]["filename"] == "f11.md"
    assert len(merged["last_outcome"]) <= 2000
    # A tiny total cap shrinks the outcome first, then drops artifacts.
    merged = merge_work_state(None, artifacts=many[:3], last_outcome="y" * 100, max_chars=120)
    assert len(merged["last_outcome"]) < 100


def test_work_state_block_empty_when_nothing_left():
    assert render_work_state_block(None) == ""
    assert render_work_state_block({}) == ""
    assert render_work_state_block({"artifacts": [], "last_outcome": ""}) == ""


def test_pending_approval_todos_never_load_as_work(db_session):
    # F11: a pending_approval todo is not in the active list — and
    # work state carries artifacts + outcome only, never todos.
    row, _ = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id=SESSION_ID, setup_todos=SETUP
    )
    _, added_as = service.add_todo(db_session, row, "Việc agent tự bịa")
    assert added_as == "pending_approval"
    _, open_todos = service.get_runtime_with_open_todos(db_session, MISSION_ID, SESSION_ID)
    assert all(t["content"] != "Việc agent tự bịa" for t in open_todos)
    saved = service.save_work_state(db_session, row, last_outcome="done")
    assert "Việc agent tự bịa" not in str(saved)


# --- D8: history filter ---------------------------------------------------
#
# NOTE (test env): conftest's DATABASE_URL is sqlite :memory: — the
# sync engine and the async engine each get their OWN empty database,
# so the sync `load_session_history` wrapper (which loads through a
# fresh AsyncSession) sees no rows here. That is also why several
# baseline test_sessions history tests fail in this env — pre-existing,
# not phase-4. These D8 tests therefore build their own file-based
# async engine (one shared DB file for the seed + the load) and call
# `load_session_history_async` directly; the sync repository twin is
# covered separately on the sync session.


def _async_engine(tmp_path):
    from sqlalchemy.ext.asyncio import create_async_engine

    return create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/d8.db")


async def _seed_turn_async(session, execution_id, runtime_id, answer):
    session.add(
        models.Execution(
            id=execution_id,
            mission_id=MISSION_ID,
            mission_version=1,
            session_id=SESSION_ID,
            status="SUCCEEDED",
            input={"message": f"turn {execution_id}"},
            mission_runtime_id=runtime_id,
        )
    )
    session.add(
        models.ExecutionResult(
            id=f"res_{execution_id}",
            execution_id=execution_id,
            output={"answer": answer},
            evidence=[],
        )
    )


async def _load_histories_async(tmp_path, seed, runtime_ids):
    """Seed once into a file-based async DB, then load once per
    runtime filter (same rows, different filters — the D8 proof)."""
    from sqlalchemy.ext.asyncio import AsyncSession

    from app.models.base import Base

    engine = _async_engine(tmp_path)
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with AsyncSession(engine) as session:
            await seed(session)
            await session.commit()
            out = {}
            for runtime_id in runtime_ids:
                out[runtime_id] = await session_service.load_session_history_async(
                    session,
                    SESSION_ID,
                    "exec-now",
                    mission_runtime_id=runtime_id,
                )
            return out
    finally:
        await engine.dispose()


def test_history_filter_by_runtime_generation(tmp_path):
    async def seed(session):
        await _seed_turn_async(session, "exec-g1-a", "runtime-gen1", "trả lời của gen 1 (a)")
        await _seed_turn_async(session, "exec-g1-b", "runtime-gen1", "trả lời của gen 1 (b)")
        await _seed_turn_async(session, "exec-g2-a", "runtime-gen2", "trả lời của gen 2 (a)")

    loaded = asyncio.run(
        _load_histories_async(tmp_path, seed, ["runtime-gen1", "runtime-gen2", None])
    )
    gen1 = loaded["runtime-gen1"]
    assert [t["execution_id"] for t in gen1["turns"]] == ["exec-g1-a", "exec-g1-b"]
    assert all("gen 2" not in t["summary"] for t in gen1["turns"])

    gen2 = loaded["runtime-gen2"]
    assert [t["execution_id"] for t in gen2["turns"]] == ["exec-g2-a"]

    # Unfiltered (legacy callers): the whole session, both generations.
    whole = loaded[None]
    assert [t["execution_id"] for t in whole["turns"]] == [
        "exec-g1-a",
        "exec-g1-b",
        "exec-g2-a",
    ]


def test_history_filter_excludes_unstamped_legacy_turns(tmp_path):
    async def seed(session):
        await _seed_turn_async(session, "exec-stamped", "runtime-gen1", "đã stamp runtime")
        # A pre-phase-4 turn: no mission_runtime_id on the row.
        await _seed_turn_async(session, "exec-legacy", None, "trả lời cũ")

    loaded = asyncio.run(_load_histories_async(tmp_path, seed, ["runtime-gen1"]))
    filtered = loaded["runtime-gen1"]
    assert [t["execution_id"] for t in filtered["turns"]] == ["exec-stamped"]


def test_history_filter_sync_repository_twin(db_session):
    """The sync `list_prior_turns` twin filters the same way (the
    worker's sync path and any sync caller use it)."""
    from app.repositories.session_repository import SessionRepository

    row1, _ = service.resolve_runtime_for_turn(
        db_session, mission_id=MISSION_ID, session_id=SESSION_ID
    )
    db_session.add(
        models.Execution(
            id="exec-sync-a",
            mission_id=MISSION_ID,
            mission_version=1,
            session_id=SESSION_ID,
            status="SUCCEEDED",
            input={"message": "a"},
            mission_runtime_id=row1.id,
        )
    )
    db_session.add(
        models.Execution(
            id="exec-sync-b",
            mission_id=MISSION_ID,
            mission_version=1,
            session_id=SESSION_ID,
            status="SUCCEEDED",
            input={"message": "b"},
            mission_runtime_id="runtime-other",
        )
    )
    db_session.commit()
    priors = SessionRepository(db_session).list_prior_turns(
        SESSION_ID, "exec-now", mission_runtime_id=row1.id
    )
    assert [e.id for e in priors] == ["exec-sync-a"]


# --- F5c: different mission → clarify ------------------------------------


def test_binding_for_other_mission_clarifies_naming_it():
    redis = FakeRedis()
    set_binding(SESSION_ID, "other_mission", "binding", client=redis)
    state = {
        "decision": "execute",
        "mission_id": MISSION_ID,
        "session_id": SESSION_ID,
        "mission": {"mission_id": MISSION_ID, "name": "Lark Me"},
    }
    deps = types.SimpleNamespace(db=None, redis_client=redis)
    ruled = resolve_mission_by_rules(state, deps)
    assert ruled is not None and ruled.get("other_mission_id") == "other_mission"
    out = resolve_mission_node(state, deps)
    assert out["decision"] == "clarify"
    assert out["mission_resolved"] is False
    assert out["fallback"] == "mission_undetermined"
    assert "other_mission" in out["reply"]
    # The reply names the other mission even when it is not in the
    # run's single-mission catalog.
    assert "other_mission" in mission_clarify_reply([{"mission_id": MISSION_ID}], "other_mission")


# --- F8: per-session thread + PostgresSaver wiring ------------------------


def test_resolve_run_thread_id_precedence():
    assert resolve_run_thread_id(None, {}, {}, explicit_thread_id="s:m:g2") == "s:m:g2"
    slim = {"mission_runtime": {"mission_id": "m", "session_id": "s", "thread_id": "s:m:g3"}}
    assert resolve_run_thread_id({"mission_id": "m"}, {"session_id": "s"}, slim) == "s:m:g3"
    assert resolve_run_thread_id({"mission_id": "m"}, {"session_id": "s"}, {}) == "s:m"
    # Session-less runs keep the per-execution thread (regression:
    # without this guard every session-less run of one mission shared
    # the ":<mission_id>" thread and resumed the previous run's saved
    # state instead of running).
    assert (
        resolve_run_thread_id({"mission_id": "m"}, {"session_id": ""}, {}, execution_id="exec-1")
        == "exec-1"
    )
    assert resolve_run_thread_id({"mission_id": "m"}, {}, {}, execution_id="exec-2") == "exec-2"


def test_agent_thread_id_per_session():
    assert agent_thread_id("exec-1", "lark-abc:agent_lark_me_mission") == (
        "lark-abc:agent_lark_me_mission:deep-agent"
    )
    # Legacy callers without a runtime thread keep the per-execution shape.
    assert agent_thread_id("exec-1") == "exec-1:deep-agent"


def test_run_mission_uses_runtime_thread_for_both_executions(monkeypatch):
    """Two executions in one runtime share one checkpointer thread;
    another runtime gets another thread (F8a). The config the graph
    is invoked with is the proof — no Postgres needed.

    The real mission graph cannot run in this env (its
    fault_analysis mission fails with "Capability not implemented"
    even at baseline — see test_mission_delete_and_checkpoint), so
    the graph itself is a fake: what is under test is
    `run_mission_async`'s thread selection, not the mission.
    """
    from tests.test_mission_graph import INPUT, MISSION

    class _DummySaver:
        async def aget_tuple(self, config):
            return None

    @contextmanager
    def _stub_checkpointer():
        yield _DummySaver()

    monkeypatch.setattr(mission_graph, "get_checkpointer", _stub_checkpointer)
    monkeypatch.setattr(mission_graph, "_checkpointer_setup_done", False)

    class _FakeGraph:
        def __init__(self):
            self.configs: list = []

        async def ainvoke(self, graph_input, config=None):
            self.configs.append(dict((config or {}).get("configurable") or {}))
            return {
                "status": "SUCCEEDED",
                "result": {"answer": "ok"},
                "errors": [],
                "evidence": [],
                "notes": [],
                "hook_events": [],
            }

    fake = _FakeGraph()
    monkeypatch.setattr(mission_graph, "build_mission_graph", lambda checkpointer=None: fake)

    for execution_id, thread in [
        ("exec-thread-a", "lark-abc:agent_lark_me_mission"),
        ("exec-thread-b", "lark-abc:agent_lark_me_mission"),
        ("exec-thread-c", "lark-abc:agent_lark_me_mission:g2"),
    ]:
        final = mission_graph.run_mission(
            MISSION, INPUT, execution_id, mission_runtime_thread_id=thread
        )
        assert final["status"] == "SUCCEEDED", f"errors: {final.get('errors')}"

    threads = [c.get("thread_id") for c in fake.configs]
    assert threads[0] == "lark-abc:agent_lark_me_mission"
    assert threads[1] == "lark-abc:agent_lark_me_mission"  # same runtime, same thread
    assert threads[2] == "lark-abc:agent_lark_me_mission:g2"  # other runtime, other thread
    assert "exec-thread-a" not in threads  # never per-execution anymore


def test_same_thread_second_invoke_returns_saved_state():
    """The LangGraph contract the per-session thread relies on: with
    a shared saver, invoking with no input on the same thread returns
    the saved state instead of re-running nodes. (Proved here on a
    minimal graph + MemorySaver — the real mission graph cannot run
    in this env, see the test above; the Postgres half of this
    contract is a smoke item for tran's machine.)"""
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph
    from typing_extensions import TypedDict

    class _State(TypedDict):
        count: int

    calls: list = []

    def _node(state):
        calls.append(1)
        return {"count": state.get("count", 0) + 1}

    graph = StateGraph(_State)
    graph.add_node("n", _node)
    graph.add_edge(START, "n")
    graph.add_edge("n", END)
    compiled = graph.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "lark-abc:agent_lark_me_mission"}}
    first = compiled.invoke({"count": 0}, config)
    assert first["count"] == 1
    assert len(calls) == 1
    second = compiled.invoke(None, config)
    assert second["count"] == 1  # saved state, node did NOT re-run
    assert len(calls) == 1
    other = compiled.invoke({"count": 0}, {"configurable": {"thread_id": "other:thread"}})
    assert other["count"] == 1
    assert len(calls) == 2  # a different thread runs fresh


def _fake_async_postgres_module():
    """Stand-in for the async PostgresSaver module (same shape as the
    sync fake in test_mission_delete_and_checkpoint.py, but the async
    API: `from_conn_string` is an async CM, `setup()` is async).

    `get_checkpointer_async` tries `langgraph.checkpoint.postgres.aio`
    first (that path IS importable in this venv — the real package
    registers it) and falls back to `langgraph_checkpoint_postgres.aio`,
    so the fake is injected under BOTH names.
    """
    module = types.ModuleType("langgraph.checkpoint.postgres.aio")
    created: list = []

    class FakeAsyncSaver:
        def __init__(self):
            self.setup_calls = 0
            self.closed = False

        async def setup(self):
            self.setup_calls += 1

        @classmethod
        @asynccontextmanager
        async def from_conn_string(cls, conn_string, *, pipeline=False):
            saver = cls()
            created.append(saver)
            try:
                yield saver
            finally:
                saver.closed = True

    module.AsyncPostgresSaver = FakeAsyncSaver
    module.created = created
    return module


def test_get_checkpointer_async_uses_postgres_saver_when_enabled(monkeypatch):
    """F8 wiring: CHECKPOINT_ENABLED=true + the postgres package →
    the async PostgresSaver (fake here — no Postgres server on this
    VM, so the real saver cannot connect; the fake proves the wiring
    path). The saver is set up once and closed when the context exits."""
    monkeypatch.setattr(settings, "checkpoint_enabled", True)
    monkeypatch.setattr(mission_graph, "_checkpointer_setup_done", False)
    fake = _fake_async_postgres_module()
    monkeypatch.setitem(sys.modules, "langgraph.checkpoint.postgres.aio", fake)
    monkeypatch.setitem(sys.modules, "langgraph_checkpoint_postgres.aio", fake)

    async def _run():
        async with mission_graph.get_checkpointer_async() as saver:
            return saver

    saver = asyncio.run(_run())
    assert saver is not None
    assert len(fake.created) == 1
    assert fake.created[0].setup_calls == 1
    assert fake.created[0].closed is True


def test_get_checkpointer_async_yields_none_when_flag_off(monkeypatch):
    """CHECKPOINT_ENABLED stays off by default (phase 4 only does
    plumbing): no saver, the graph runs stateless per run as before."""
    monkeypatch.setattr(settings, "checkpoint_enabled", False)

    async def _run():
        async with mission_graph.get_checkpointer_async() as saver:
            return saver

    assert asyncio.run(_run()) is None


def test_get_checkpointer_async_yields_none_without_postgres_dsn(monkeypatch):
    """Fail-closed: flag on but no Postgres to connect to → None (not
    a crash). In this env the package IS importable (via
    `langgraph.checkpoint.postgres.aio`) but DATABASE_URL is sqlite,
    so the real saver's from_conn_string raises on the DSN and the
    wiring yields None — the same fail-closed path as a missing
    package. A real Postgres DSN is a smoke item for tran's machine."""
    monkeypatch.setattr(settings, "checkpoint_enabled", True)
    monkeypatch.setattr(mission_graph, "_checkpointer_setup_done", False)
    monkeypatch.setitem(sys.modules, "langgraph_checkpoint_postgres.aio", None)
    sys.modules.pop("langgraph.checkpoint.postgres.aio", None)

    async def _run():
        async with mission_graph.get_checkpointer_async() as saver:
            return saver

    # The first import path (langgraph.checkpoint.postgres.aio) is the
    # real package here; the sqlite DSN makes its from_conn_string
    # raise, which the wiring turns into None.
    assert asyncio.run(_run()) is None


def test_interrupt_checkpointer_falls_back_to_memory_in_tests():
    """InMemorySaver when the flag is off (dev/test fallback): the
    interrupt path still has a saver to pause/resume against in the
    same process — resume only works in-process, never across restarts."""
    from runtime.interrupt import interrupt_checkpointer_async

    async def _run():
        async with interrupt_checkpointer_async() as saver:
            return saver

    assert asyncio.run(_run()) is not None


# --- Migration 0020 -------------------------------------------------------


def test_alembic_single_head_is_0020(tmp_path):
    result = _alembic(tmp_path, "heads")
    assert result.returncode == 0, result.stderr
    heads = [ln.split()[0] for ln in result.stdout.splitlines() if "(head)" in ln]
    assert heads == ["0020_mission_runtime_phase4"]


def test_alembic_0020_upgrade_then_downgrade_sqlite(tmp_path):
    result = _alembic(tmp_path, "upgrade", "0017_audit_resolved_upstream")
    assert result.returncode == 0, result.stdout + result.stderr
    result = _alembic(tmp_path, "stamp", "0018_drop_rag_tables")
    assert result.returncode == 0, result.stdout + result.stderr
    # Upgrade head runs 0019 + 0020 (0018 is Postgres-only, stamped).
    result = _alembic(tmp_path, "upgrade", "head")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _version(tmp_path) == [("0020_mission_runtime_phase4",)]
    db_path = _db_path(tmp_path)
    import sqlite3

    conn = sqlite3.connect(db_path)
    cols = {row[1] for row in conn.execute("PRAGMA table_info(mission_runtimes)").fetchall()}
    assert {"generation", "work_state"} <= cols
    exec_cols = {row[1] for row in conn.execute("PRAGMA table_info(executions)").fetchall()}
    assert "mission_runtime_id" in exec_cols
    conn.close()
    # Downgrade one step returns to 0019 (generation/work_state gone).
    result = _alembic(tmp_path, "downgrade", "0019_mission_runtime_todos")
    assert result.returncode == 0, result.stdout + result.stderr
    assert _version(tmp_path) == [("0019_mission_runtime_todos",)]


REPO = pathlib.Path(__file__).resolve().parents[1]


def _alembic(tmp_path, *args):
    env = dict(os.environ)
    env["DATABASE_URL"] = f"sqlite:///{_db_path(tmp_path)}"
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=REPO,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )


def _db_path(tmp_path):
    return str(tmp_path / "alembic0020.db")


def _version(tmp_path):
    import sqlite3

    conn = sqlite3.connect(_db_path(tmp_path))
    try:
        return conn.execute("SELECT version_num FROM alembic_version_agentic_runtime").fetchall()
    finally:
        conn.close()


def test_run_mission_new_turn_on_shared_thread_runs_fresh(monkeypatch):
    """F8 regression (live smoke 2026-12-09): with a per-session thread,
    a checkpoint left by an EARLIER execution must not turn the next
    turn into a resume (ainvoke(None) replays the saved final state).
    Only a checkpoint written by the same execution is resumed."""
    MISSION = {"mission_id": MISSION_ID, "name": "Lark Me"}
    INPUT = {"message": "hi"}

    class _Snap:
        def __init__(self, execution_id):
            self.checkpoint = {"id": "cp"}
            self.metadata = {"execution_id": execution_id}

    class _Saver:
        async def aget_tuple(self, config):
            return _Snap("exec-earlier-turn")

    @contextmanager
    def _stub_checkpointer():
        yield _Saver()

    monkeypatch.setattr(mission_graph, "get_checkpointer", _stub_checkpointer)
    monkeypatch.setattr(mission_graph, "_checkpointer_setup_done", False)

    class _FakeGraph:
        def __init__(self):
            self.inputs: list = []

        async def ainvoke(self, graph_input, config=None):
            self.inputs.append(graph_input)
            return {
                "status": "SUCCEEDED",
                "result": {"answer": "ok"},
                "errors": [],
                "evidence": [],
                "notes": [],
                "hook_events": [],
            }

    fake = _FakeGraph()
    monkeypatch.setattr(mission_graph, "build_mission_graph", lambda checkpointer=None: fake)

    thread = "lark-abc:agent_lark_me_mission"
    mission_graph.run_mission(MISSION, INPUT, "exec-new-turn", mission_runtime_thread_id=thread)
    assert fake.inputs[-1] is not None  # fresh run with the new turn's input
    mission_graph.run_mission(
        MISSION, INPUT, "exec-earlier-turn", mission_runtime_thread_id=thread
    )
    assert fake.inputs[-1] is None  # same execution's checkpoint -> resume


def test_new_turn_on_shared_thread_does_not_inherit_previous_turn_state():
    """F8 regression (live beat test 2026-12-09): every active round on
    the runtime's shared thread FAILED with the earlier rounds' errors
    ("Turn ended without executing any flow" x N) because a fresh
    ainvoke on an existing thread merges into the old channels — the
    ``add`` reducers appended to every earlier turn. A new turn must
    start from the state a brand-new thread would have."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph

    from runtime.state import MissionState

    def node(state):
        msg = (state.get("input") or {}).get("message")
        return {"errors": [f"error of {msg}"], "evidence": [msg], "todos": [msg]}

    g = StateGraph(MissionState)
    g.add_node("n", node)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    graph = g.compile(checkpointer=InMemorySaver())
    cfg = {"configurable": {"thread_id": "lark-abc:agent_lark_me_mission"}}

    first = {"execution_id": "e1", "input": {"message": "t1"}, "errors": [], "evidence": []}
    graph.invoke(first, cfg)
    second = {"execution_id": "e2", "input": {"message": "t2"}, "errors": [], "evidence": []}
    out = graph.invoke(mission_graph.fresh_turn_input(second), cfg)
    assert out["errors"] == ["error of t2"]
    assert out["evidence"] == ["t2"]
    assert out["todos"] == ["t2"]
    assert out["execution_id"] == "e2"

    # Without the fresh-turn input the old values leak (documents the bug).
    third = {"execution_id": "e3", "input": {"message": "t3"}, "errors": [], "evidence": []}
    leaked = graph.invoke(third, cfg)
    assert leaked["errors"] == ["error of t2", "error of t3"]


def test_run_mission_new_turn_on_shared_thread_resets_accumulators(monkeypatch):
    """run_mission feeds a NEW turn on a thread with an earlier turn's
    checkpoint through fresh_turn_input (reducers overwritten, stale
    plain channels cleared); a brand-new thread keeps the plain input."""
    from langgraph.types import Overwrite

    MISSION = {"mission_id": MISSION_ID, "name": "Lark Me"}
    INPUT = {"message": "hi"}

    class _Snap:
        checkpoint = {"id": "cp"}
        metadata = {"execution_id": "exec-earlier-turn"}

    snaps: list = [_Snap()]

    class _Saver:
        async def aget_tuple(self, config):
            return snaps[0]

    @contextmanager
    def _stub_checkpointer():
        yield _Saver()

    monkeypatch.setattr(mission_graph, "get_checkpointer", _stub_checkpointer)
    monkeypatch.setattr(mission_graph, "_checkpointer_setup_done", False)

    class _FakeGraph:
        def __init__(self):
            self.inputs: list = []

        async def ainvoke(self, graph_input, config=None):
            self.inputs.append(graph_input)
            return {"status": "SUCCEEDED", "result": {"answer": "ok"}, "errors": [],
                    "evidence": [], "notes": [], "hook_events": []}

    fake = _FakeGraph()
    monkeypatch.setattr(mission_graph, "build_mission_graph", lambda checkpointer=None: fake)
    thread = "lark-abc:agent_lark_me_mission"

    mission_graph.run_mission(MISSION, INPUT, "exec-new-turn", mission_runtime_thread_id=thread)
    sent = fake.inputs[-1]
    for key in ("errors", "evidence", "notes", "plan", "hook_events"):
        assert isinstance(sent[key], Overwrite), key
    assert sent["todos"] is None and sent["mission_runtime_id"] is None
    assert sent["interrupt"] is None
    assert sent["input"] == INPUT and sent["execution_id"] == "exec-new-turn"

    snaps[0] = None  # brand-new thread: plain input, no Overwrite needed
    mission_graph.run_mission(MISSION, INPUT, "exec-first", mission_runtime_thread_id=thread)
    assert not isinstance(fake.inputs[-1]["errors"], Overwrite)
