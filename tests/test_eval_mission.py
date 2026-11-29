"""Mission eval harness (scripts/eval_mission.py + scripts/eval_harness.py).

Replay mode only — the recorded LLM tapes under
scripts/eval_sets/recordings/ stand in for the model, and every Lark
tool is a fixture, so these tests need no LLM, no Lark and no MLflow
server (MLflow logging goes to a tmp sqlite store).
"""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MISSION = "agent_lark_me_mission"


def _load_eval_module():
    spec = importlib.util.spec_from_file_location(
        "eval_mission", ROOT / "scripts" / "eval_mission.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture()
def eval_module():
    return _load_eval_module()


@pytest.fixture()
def lark_eval(eval_module, db_session):  # noqa: ARG001 — db_session cleans the seeded rows
    from scripts.eval_harness import default_eval_set_path, load_eval_set

    eval_set = load_eval_set(default_eval_set_path(MISSION))
    mission = eval_module.load_mission(MISSION)
    return eval_module, mission, eval_set


def _case(eval_set, name):
    return next(c for c in eval_set["cases"] if c["name"] == name)


def test_eval_set_is_valid_and_every_case_has_a_recording():
    from runtime.security import validate_execution_input_data
    from scripts.eval_harness import default_eval_set_path, load_eval_set, recording_path

    eval_set = load_eval_set(default_eval_set_path(MISSION))
    assert eval_set["mission"] == MISSION
    mission_schema = {
        "input_schema": __import__("yaml").safe_load(
            (ROOT / "seeds" / "missions" / f"{MISSION}.yaml").read_text()
        )["input_schema"]
    }
    for case in eval_set["cases"]:
        assert case.get("expect"), case["name"]
        assert not validate_execution_input_data(mission_schema, case["input"]), case["name"]
        assert recording_path(MISSION, case["name"]).exists(), case["name"]


def test_load_eval_set_rejects_bad_files(tmp_path):
    from scripts.eval_harness import load_eval_set

    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps(
            {"mission": "m", "cases": [{"name": "a", "input": {}}, {"name": "a", "input": {}}]}
        )
    )
    with pytest.raises(ValueError, match="unique"):
        load_eval_set(bad)


def test_placeholders_resolve_relative_to_now():
    from scripts.eval_harness import resolve_placeholders

    now = 1_800_000_000.0
    out = resolve_placeholders({"a": "@rel_ms:-1", "b": ["@today_ms:0"], "c": "plain"}, "UTC", now)
    assert out["a"] == str(int((now - 86400) * 1000))
    assert int(out["b"][0]) <= now * 1000
    assert out["c"] == "plain"


def test_score_case_measures_forbidden_grounding_and_mentions():
    from scripts.eval_harness import score_case

    case = {
        "input": {"message_id": "om_1", "chat_id": "oc_1"},
        "expect": {
            "tools_called": ["lark_list_tasklists", "lark_reply_message"],
            "forbidden_tools": ["lark_send_message"],
            "max_calls": {"lark_reply_message": 1},
            "reply_mentions": ["SSL"],
        },
    }
    state = {"status": "SUCCEEDED", "result": {}}
    good = [
        {"tool": "lark_list_tasklists", "args": {}, "result": {"items": [{"guid": "tl-1"}]}},
        {
            "tool": "lark_reply_message",
            "args": {"message_id": "om_1", "text": "SSL quá hạn"},
            "result": {},
        },
    ]
    scores = score_case(case, state, good, ["lark_reply_message"])
    assert scores["passed"] == 1 and scores["grounded_id_rate"] == 1.0

    bad = good + [
        {
            "tool": "lark_send_message",
            "args": {"receive_id": "oc_invented", "text": "x"},
            "result": {},
        },
        {
            "tool": "lark_reply_message",
            "args": {"message_id": "om_1", "text": "again"},
            "result": {},
        },
    ]
    scores = score_case(case, state, bad, ["lark_reply_message"])
    assert scores["passed"] == 0
    assert scores["forbidden_tool_calls"] == 1
    assert scores["over_cap_calls"] == 1
    assert scores["grounded_id_rate"] < 1.0
    # A tasklist guid taken from an EARLIER tool result is grounded.
    later = good + [
        {
            "tool": "lark_list_tasklist_tasks",
            "args": {"path": {"tasklist_guid": "tl-1"}},
            "result": {},
        }
    ]
    assert score_case(case, state, later, ["lark_reply_message"])["grounded_id_rate"] == 1.0


def test_replay_case_runs_the_real_graph_with_fixtures(lark_eval):
    from runtime.tools.registry import registry

    eval_module, mission, eval_set = lark_eval
    before = registry.get("lark_reply_message").tool
    result = eval_module.run_case(mission, eval_set, _case(eval_set, "answer_chat"), "replay")
    assert result["status"] == "SUCCEEDED"
    assert result["passed"] == 1, result["failures"]
    reply = [c for c in result["calls"] if c["tool"] == "lark_reply_message"]
    assert reply and reply[0]["args"]["message_id"] == "om_eval_0003"
    # The fixture answered (no real Lark call) and the registry is restored.
    assert reply[0]["result"] == eval_set["tool_fixtures"]["lark_reply_message"]
    assert registry.get("lark_reply_message").tool is before


def test_mcp_reads_go_through_the_real_adapter_shim(lark_eval):
    eval_module, mission, eval_set = lark_eval
    result = eval_module.run_case(
        mission, eval_set, _case(eval_set, "task_query_no_access"), "replay"
    )
    listed = [c for c in result["calls"] if c["tool"] == "lark_list_tasklists"]
    assert listed
    assert result["passed"] == 1, result["failures"]


def test_stale_recording_fails_with_a_rerecord_hint(lark_eval, tmp_path):
    from scripts.eval_harness import recording_path

    eval_module, mission, eval_set = lark_eval
    tape = json.loads(recording_path(MISSION, "answer_chat").read_text())
    stale = copy.deepcopy(tape)
    stale["calls"][0]["tools"] = ["a_tool_that_no_longer_exists"]
    target = recording_path(MISSION, "answer_chat", tmp_path)
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(stale))
    result = eval_module.run_case(
        mission, eval_set, _case(eval_set, "answer_chat"), "replay", recordings_dir=tmp_path
    )
    assert result["passed"] == 0
    assert "re-record" in " ".join(result["failures"])


def test_missing_recording_is_a_failed_case(lark_eval, tmp_path):
    eval_module, mission, eval_set = lark_eval
    result = eval_module.run_case(
        mission, eval_set, _case(eval_set, "answer_chat"), "replay", recordings_dir=tmp_path
    )
    assert result["status"] == "NO_RECORDING" and result["passed"] == 0


def test_case_metrics_log_to_mlflow(lark_eval, tmp_path):
    import mlflow

    eval_module, mission, eval_set = lark_eval
    result = eval_module.run_case(mission, eval_set, _case(eval_set, "answer_chat"), "replay")
    tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"
    previous_uri = mlflow.get_tracking_uri()
    try:
        with eval_module.mlflow_session(True, tracking_uri, "eval-test", "session") as session:
            with eval_module.case_run(True, "answer_chat") as child:
                eval_module.log_case_metrics(result, MISSION, "replay")
            mlflow.log_metrics(eval_module.aggregate([result]))
        client = mlflow.tracking.MlflowClient()
        run = client.get_run(child.info.run_id)
        assert run.data.params["mission"] == MISSION
        assert run.data.metrics["passed"] == 1.0
        assert run.data.tags["mlflow.parentRunId"] == session.info.run_id
        assert client.get_run(session.info.run_id).data.metrics["pass_rate"] == 1.0
    finally:
        mlflow.set_tracking_uri(previous_uri)


def test_artifact_failure_only_warns(eval_module, monkeypatch, capsys):
    import mlflow

    def _boom(*a, **k):
        raise RuntimeError("Unable to locate credentials")

    monkeypatch.setattr(mlflow, "log_text", _boom)
    assert eval_module.safe_log_text("x", "report.md") is False
    assert "WARNING" in capsys.readouterr().out


def test_judge_base_url_matches_the_judge_adapter(eval_module, monkeypatch):
    import importlib.util as iu

    monkeypatch.setattr(eval_module, "_proxy_base_url", lambda: "https://llm.example/v1")
    real_find_spec = iu.find_spec
    monkeypatch.setattr(
        iu, "find_spec", lambda name, *a: None if name == "litellm" else real_find_spec(name, *a)
    )
    assert eval_module.judge_base_url() == "https://llm.example/v1/chat/completions"
    monkeypatch.setattr(
        iu,
        "find_spec",
        lambda name, *a: object() if name == "litellm" else real_find_spec(name, *a),
    )
    assert eval_module.judge_base_url() == "https://llm.example/v1"
