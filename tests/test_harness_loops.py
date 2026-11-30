"""Harness loops (P1) — schema, seed materialization, input validation.

Loops are declared in a mission's harness and materialize into
Schedule rows at seed time (design doc: vong-lap-harness §3.1–§3.4).
Tests run against an in-memory SQLite DB (see conftest); the seed
tests point ``load_missions.BASE`` at a tmp dir like
test_seed_isolation does.
"""

import pathlib

import pytest

from app import models
from app.services import execution_service, mission_service, schedule_service
from runtime.harness.loader import (
    harness_dict_from_model,
    parse_mission_harness,
    parse_mission_harness_lenient,
    reset_lenient_warnings_for_tests,
)
from runtime.harness.schema import MissionHarness
from seeds import load_missions

REAL_BASE = pathlib.Path(load_missions.__file__).resolve().parent

MISSION_TEMPLATE = """\
mission_id: {mission_id}
version: 1
name: Test Mission
objective: Test mission.
input_schema:
  type: object
  properties:
    message:
      type: string
    chat_id:
      type: string
    mode:
      type: string
      const: remind_tasks
  anyOf:
    - required: [message, chat_id]
    - required: [mode]
output_schema:
  type: object
  properties:
    answer:
      type: string
execution:
  mode: autonomous
  agent_id: test_agent
capabilities: [test_cap]
harness:
{loops_yaml}\
"""

GOOD_LOOP = """\
  loops:
    - id: loop_test_weekday
      cron: "0 2 * * 1-5"
      input:
        mode: remind_tasks
        recipients: task_assignees
        task_filter: {status: todo, due: overdue_or_today}
        scope: all_tasklists
      enabled: false
      description: "Remind unfinished tasks"
"""

GOOD_MISSION = MISSION_TEMPLATE.format(
    mission_id="test_mission", loops_yaml=GOOD_LOOP
)

OTHER_MISSION = MISSION_TEMPLATE.format(
    mission_id="other_mission", loops_yaml=""
)

CLASH_SCHEDULE = """\
id: loop_test_weekday
mission_id: test_mission
cron: "0 7 * * *"
enabled: false
"""

MISSION_PAYLOAD = {
    "id": "test_mission",
    "name": "Test Mission",
    "version": 1,
    "objective": "Test mission.",
    "input_schema": {
        "type": "object",
        "properties": {
            "message": {"type": "string"},
            "chat_id": {"type": "string"},
            "mode": {"type": "string", "const": "remind_tasks"},
        },
        "anyOf": [
            {"required": ["message", "chat_id"]},
            {"required": ["mode"]},
        ],
    },
    "output_schema": {"type": "object", "properties": {"answer": {"type": "string"}}},
    "execution_config": {"mode": "autonomous", "agent_id": "test_agent"},
    "capabilities": ["test_cap"],
    "agent_id": "test_agent",
}


def _write(base: pathlib.Path, group: str, name: str, content: str) -> None:
    directory = base / group
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(content, encoding="utf-8")


@pytest.fixture
def tmp_base(tmp_path, monkeypatch):
    monkeypatch.setattr(load_missions, "BASE", tmp_path)
    return tmp_path


# --- (a) loops parse + defaults ---


def test_loops_parse_and_defaults():
    harness = parse_mission_harness(
        {
            "loops": [
                {"id": "loop_a", "cron": "0 2 * * *"},
                {
                    "id": "loop_b",
                    "cron": "0 3 * * *",
                    "input": {"mode": "remind_tasks"},
                    "enabled": True,
                    "description": "d",
                },
            ]
        }
    )
    assert harness.version == 1  # additive section: no version bump
    assert len(harness.loops) == 2
    assert harness.loops[0].enabled is False
    assert harness.loops[0].input == {}
    assert harness.loops[0].description is None
    assert harness.loops[1].enabled is True
    assert harness.loops[1].input == {"mode": "remind_tasks"}
    assert harness.loops[1].description == "d"


def test_loops_default_empty():
    assert parse_mission_harness(None).loops == []
    assert parse_mission_harness({}).loops == []
    assert MissionHarness().loops == []


def test_loops_round_trip_through_db_dict():
    harness = parse_mission_harness(
        {
            "loops": [
                {
                    "id": "loop_a",
                    "cron": "0 2 * * *",
                    "input": {"mode": "remind_tasks"},
                }
            ]
        }
    )
    dumped = harness_dict_from_model(harness)
    assert dumped["loops"][0]["id"] == "loop_a"
    reparsed = parse_mission_harness_lenient(dumped)
    assert len(reparsed.loops) == 1
    assert reparsed.loops[0].input == {"mode": "remind_tasks"}


# --- (b) duplicate loop ids rejected ---


def test_duplicate_loop_ids_rejected():
    with pytest.raises(ValueError, match="duplicate loop id"):
        parse_mission_harness(
            {
                "loops": [
                    {"id": "loop_x", "cron": "0 2 * * *"},
                    {"id": "loop_x", "cron": "0 3 * * *"},
                ]
            }
        )


def test_empty_loop_id_rejected():
    with pytest.raises(ValueError, match="non-empty"):
        parse_mission_harness({"loops": [{"id": "  ", "cron": "0 2 * * *"}]})


def test_strict_parse_rejects_unknown_loop_field():
    with pytest.raises(ValueError):
        parse_mission_harness(
            {
                "loops": [
                    {
                        "id": "loop_a",
                        "cron": "0 2 * * *",
                        "future_flag": True,
                    }
                ]
            }
        )


def test_lenient_parse_strips_unknown_loop_field():
    reset_lenient_warnings_for_tests()
    harness = parse_mission_harness_lenient(
        {
            "loops": [
                {"id": "loop_a", "cron": "0 2 * * *", "future_flag": True}
            ]
        }
    )
    assert len(harness.loops) == 1
    assert harness.loops[0].id == "loop_a"


# --- (c) fresh seed materializes exactly one Schedule row ---


def test_seed_materializes_loop_schedule(db_session, tmp_base):
    _write(tmp_base, "missions", "test_mission.yaml", GOOD_MISSION)

    failures = load_missions.main()

    assert failures == []
    rows = db_session.query(models.Schedule).all()
    assert len(rows) == 1
    row = db_session.get(models.Schedule, "loop_test_weekday")
    assert row is not None
    assert row.mission_id == "test_mission"
    assert row.cron == "0 2 * * 1-5"
    assert row.input_data == {
        "mode": "remind_tasks",
        "recipients": "task_assignees",
        "task_filter": {"status": "todo", "due": "overdue_or_today"},
        "scope": "all_tasklists",
    }
    assert row.enabled is False
    assert row.tenant == "default"
    assert row.next_run_at is not None
    assert row.next_run_at.hour == 2 and row.next_run_at.minute == 0


# --- (d) re-seed keeps a stored enabled=true ---


def test_reseed_keeps_stored_enabled(db_session, tmp_base):
    _write(tmp_base, "missions", "test_mission.yaml", GOOD_MISSION)
    assert load_missions.main() == []
    row = db_session.get(models.Schedule, "loop_test_weekday")
    assert row.enabled is False
    first_next_run = row.next_run_at

    schedule_service.set_enabled(db_session, "loop_test_weekday", True)
    assert load_missions.main() == []

    db_session.refresh(row)
    assert row.enabled is True
    assert row.next_run_at == first_next_run


# --- (d2) re-seed keeps operator-owned input keys (AR-19 #3) ---

PRESERVE_LOOP = GOOD_LOOP.replace(
    "      enabled: false\n",
    "      preserve_input_keys: [recipients]\n      enabled: false\n",
)

FIXED_USER = {"type": "fixed_user", "open_id": "ou_test_operator"}


def _set_stored_input(db_session, schedule_id, **changes):
    row = db_session.get(models.Schedule, schedule_id)
    row.input_data = {**row.input_data, **changes}
    db_session.commit()
    return row


def test_reseed_keeps_preserved_input_keys(db_session, tmp_base):
    mission_path = tmp_base / "missions" / "test_mission.yaml"
    _write(
        tmp_base, "missions", "test_mission.yaml",
        MISSION_TEMPLATE.format(mission_id="test_mission", loops_yaml=PRESERVE_LOOP),
    )
    assert load_missions.main() == []
    row = db_session.get(models.Schedule, "loop_test_weekday")
    # Fresh row: the YAML value is the initial default.
    assert row.input_data["recipients"] == "task_assignees"

    # Operator changes recipients (and, wrongly, scope) via the API.
    _set_stored_input(
        db_session, "loop_test_weekday", recipients=FIXED_USER, scope="stale"
    )
    # The YAML changes a non-preserved key.
    mission_path.write_text(
        mission_path.read_text(encoding="utf-8").replace(
            "scope: all_tasklists", "scope: my_tasklists"
        ),
        encoding="utf-8",
    )
    assert load_missions.main() == []

    db_session.refresh(row)
    assert row.input_data["recipients"] == FIXED_USER  # stored value wins
    assert row.input_data["scope"] == "my_tasklists"  # YAML still owns the rest
    assert row.input_data["mode"] == "remind_tasks"


def test_reseed_without_preserve_keys_still_takes_yaml_input(db_session, tmp_base):
    """Unchanged default: a loop that lists no keys keeps YAML input."""
    _write(tmp_base, "missions", "test_mission.yaml", GOOD_MISSION)
    assert load_missions.main() == []
    _set_stored_input(db_session, "loop_test_weekday", recipients=FIXED_USER)
    assert load_missions.main() == []
    row = db_session.get(models.Schedule, "loop_test_weekday")
    db_session.refresh(row)
    assert row.input_data["recipients"] == "task_assignees"


def test_preserved_value_failing_validation_fails_seed(db_session, tmp_base):
    """The merged input is validated: a stored value that no longer
    passes the mission's input schema fails the seed loudly."""
    loop = GOOD_LOOP.replace(
        "      enabled: false\n",
        "      preserve_input_keys: [mode]\n      enabled: false\n",
    )
    _write(
        tmp_base, "missions", "test_mission.yaml",
        MISSION_TEMPLATE.format(mission_id="test_mission", loops_yaml=loop),
    )
    assert load_missions.main() == []
    _set_stored_input(db_session, "loop_test_weekday", mode="other_mode")

    failures = load_missions.main()

    assert len(failures) == 1
    assert "loop_test_weekday" in failures[0][0]
    assert "validation" in failures[0][1]


def test_preserve_key_must_be_in_loop_input():
    with pytest.raises(ValueError, match="preserve_input_keys"):
        parse_mission_harness(
            {
                "loops": [
                    {
                        "id": "loop_x",
                        "cron": "0 2 * * 1-5",
                        "input": {"mode": "remind_tasks"},
                        "preserve_input_keys": ["recipients"],
                    }
                ]
            },
            source="test",
        )


# --- (e) cron change on re-seed recomputes next_run_at ---


def test_cron_change_recomputes_next_run(db_session, tmp_base):
    mission_path = tmp_base / "missions" / "test_mission.yaml"
    _write(tmp_base, "missions", "test_mission.yaml", GOOD_MISSION)
    assert load_missions.main() == []
    row = db_session.get(models.Schedule, "loop_test_weekday")
    assert row.next_run_at.hour == 2

    mission_path.write_text(
        GOOD_MISSION.replace('"0 2 * * 1-5"', '"0 3 * * 1-5"'),
        encoding="utf-8",
    )
    assert load_missions.main() == []

    db_session.refresh(row)
    assert row.cron == "0 3 * * 1-5"
    assert row.next_run_at.hour == 3 and row.next_run_at.minute == 0


# --- (f) id collision with a file schedule fails loudly ---


def test_loop_id_collision_with_file_schedule_fails_loudly(
    db_session, tmp_base
):
    _write(tmp_base, "missions", "test_mission.yaml", GOOD_MISSION)
    _write(tmp_base, "missions", "other_mission.yaml", OTHER_MISSION)
    _write(tmp_base, "schedules", "clash.yaml", CLASH_SCHEDULE)

    failures = load_missions.main()

    assert len(failures) == 2  # loop pass + file-schedule pass, both loud
    assert all("collid" in error for _, error in failures)
    assert db_session.get(models.Schedule, "loop_test_weekday") is None
    # Per-file isolation: the missions themselves still seeded.
    assert db_session.get(models.Mission, "test_mission") is not None
    assert db_session.get(models.Mission, "other_mission") is not None


# --- (g) invalid cron fails the seed ---


def test_invalid_cron_fails_seed(db_session, tmp_base):
    bad = GOOD_MISSION.replace('"0 2 * * 1-5"', '"0 25 * * 1-5"')
    _write(tmp_base, "missions", "test_mission.yaml", bad)

    failures = load_missions.main()

    assert len(failures) == 1
    assert "loop_test_weekday" in failures[0][0]
    assert "cron" in failures[0][1].lower()
    assert db_session.get(models.Schedule, "loop_test_weekday") is None
    # The mission itself still seeded — only its loop failed.
    assert db_session.get(models.Mission, "test_mission") is not None


# --- (h) loop input failing input validation fails the seed ---


def test_loop_input_failing_validation_fails_seed(db_session, tmp_base):
    loops_yaml = """\
  loops:
    - id: loop_good
      cron: "0 2 * * 1-5"
      input: {mode: remind_tasks}
      enabled: false
    - id: loop_wrong_mode
      cron: "0 2 * * 1-5"
      input: {mode: other_mode}
      enabled: false
    - id: loop_empty_input
      cron: "0 2 * * 1-5"
      input: {}
      enabled: false
"""
    mission = MISSION_TEMPLATE.format(
        mission_id="test_mission", loops_yaml=loops_yaml
    )
    _write(tmp_base, "missions", "test_mission.yaml", mission)

    failures = load_missions.main()

    assert len(failures) == 2
    failed_ids = {source for source, _ in failures}
    assert failed_ids == {
        f"{tmp_base}/missions/test_mission.yaml loop loop_wrong_mode",
        f"{tmp_base}/missions/test_mission.yaml loop loop_empty_input",
    }
    # Per-loop isolation: the good loop still seeded.
    assert db_session.get(models.Schedule, "loop_good") is not None
    assert db_session.get(models.Schedule, "loop_wrong_mode") is None
    assert db_session.get(models.Schedule, "loop_empty_input") is None


# --- (i) interactive + scheduled inputs validate ---


def test_interactive_and_scheduled_inputs_validate(db_session):
    mission = mission_service.create_mission(
        db_session, dict(MISSION_PAYLOAD)
    )

    # Interactive form keeps its required fields.
    assert execution_service.validate_execution_input(
        mission, {"message": "hi", "chat_id": "c1"}
    ) == []
    assert execution_service.validate_execution_input(
        mission, {"message": "hi"}
    ) != []
    # Scheduled form: mode only is enough; full loop input validates.
    assert execution_service.validate_execution_input(
        mission, {"mode": "remind_tasks"}
    ) == []
    assert execution_service.validate_execution_input(
        mission,
        {
            "mode": "remind_tasks",
            "recipients": "task_assignees",
            "task_filter": {"status": "todo", "due": "overdue_or_today"},
            "scope": "all_tasklists",
        },
    ) == []
    # Neither form: fails. Wrong mode value: fails (const).
    assert execution_service.validate_execution_input(mission, {}) != []
    assert execution_service.validate_execution_input(
        mission, {"mode": "other"}
    ) != []


# --- real agent_lark_me mission file ---


def test_real_lark_mission_loop_parses_and_validates(db_session):
    path = REAL_BASE / "missions" / "agent_lark_me_mission.yaml"
    data = load_missions.load_mission_file(path)
    harness = data["execution_config"]["harness"]
    assert harness["version"] == 1
    assert len(harness["loops"]) == 2
    loop = harness["loops"][0]
    assert loop["id"] == "loop_lark_me_remind_weekday"
    assert loop["cron"] == "0 2 * * 1-5"
    assert loop["enabled"] is False
    assert loop["description"] == "Nhắc task đang làm dở mỗi sáng"
    assert loop["input"] == {
        "mode": "remind_tasks",
        "recipients": "task_assignees",
        "task_filter": {"status": "todo", "due": "overdue_or_today"},
        "scope": "all_tasklists",
    }
    # recipients is operator-owned after the first seed (AR-19 #3).
    assert loop["preserve_input_keys"] == ["recipients"]
    row = mission_service.upsert_mission(db_session, data)
    assert execution_service.validate_execution_input(row, loop["input"]) == []
    # Second loop (option A, 2026-11-29): membership sync, 09:05
    # weekdays, seeded disabled, sends no message.
    sync_loop = harness["loops"][1]
    assert sync_loop["id"] == "loop_lark_me_sync_membership"
    assert sync_loop["cron"] == "5 2 * * 1-5"
    assert sync_loop["enabled"] is False
    assert sync_loop["description"] == "Đồng bộ membership tasklist vào user service mỗi sáng"
    assert sync_loop["input"] == {
        "mode": "sync_membership",
        "scope": "all_tasklists",
    }
    assert execution_service.validate_execution_input(row, sync_loop["input"]) == []
    assert execution_service.validate_execution_input(
        row, {"message": "hi", "chat_id": "c1"}
    ) == []


def test_real_lark_mission_seed_materializes_loop(db_session):
    failures = load_missions.main(mission="agent_lark_me_mission")

    assert failures == []
    row = db_session.get(models.Schedule, "loop_lark_me_remind_weekday")
    assert row is not None
    assert row.mission_id == "agent_lark_me_mission"
    assert row.cron == "0 2 * * 1-5"
    assert row.enabled is False
    assert row.input_data["mode"] == "remind_tasks"


def test_real_lark_mission_reseed_keeps_fixed_user_recipients(db_session):
    """AR-19 #3: the user's remind recipients choice (fixed_user, set
    via PATCH) survives a re-seed of the real mission YAML."""
    assert load_missions.main(mission="agent_lark_me_mission") == []
    _set_stored_input(db_session, "loop_lark_me_remind_weekday", recipients=FIXED_USER)

    assert load_missions.main(mission="agent_lark_me_mission") == []

    row = db_session.get(models.Schedule, "loop_lark_me_remind_weekday")
    db_session.refresh(row)
    assert row.input_data["recipients"] == FIXED_USER
    assert row.input_data["mode"] == "remind_tasks"
