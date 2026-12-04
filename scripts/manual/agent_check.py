"""On-demand live-agent check — runs the live missions through the REAL
mission graph with the REAL configured LLM, then logs to MLflow.

WHEN: only when tran asks for a check — after an agent changes (mission
YAML / skill / agent code). There is deliberately NO automatic trigger:
no cron, no hook, no CI wiring, no schedule anywhere. This script runs
only when a human invokes it (``make agent-check`` or the module path).

HOW: seeds missions + agents into an in-memory SQLite DB (the same
pattern as the local live-run script and ``tests/conftest.py``), builds
each mission dict with ``mission_service.mission_to_dict`` (the DB-row
shape the worker uses — never the raw seed YAML), and calls
``runtime.mission_graph.run_mission``. The LLM provider / model come
from the environment through the repo's normal factory (LiteLLM proxy
or Cloudflare, per ``LLM_PROVIDER`` / ``LLM_MODEL`` in ``.env``) —
nothing about the provider, model, account or token is hardcoded here.
The check never touches the live Postgres: ``DATABASE_URL`` is forced
to in-memory SQLite below, before any repo import.

WHAT: one fixed probe case per live mission (archived agents —
fault_investigator / hotel_receptionist — are NOT covered; mock
coverage is ``make eval``'s job, so there is no ``--mock`` mode here).
Before any case runs, a pre-flight MCP health check
(:func:`check_mcp_servers`) probes every CONFIGURED MCP server once
(a single tool-list load, no LLM call): a down server is reported
with the capabilities that would be missing, named, so a later run
never fails cryptically on a missing tool. A server that answers also
reports its inventory — which served tools are mapped (registered)
and which are unmapped (denied by default) — so a missing capability
mapping surfaces here. A server whose URL is not configured is
skipped, not an error.

Verdict per case (see :func:`decide_verdict`):
- PASS — status SUCCEEDED and no known environmental limitation showed.
- LIMIT — SUCCEEDED or FAILED only because of a KNOWN environmental
  limitation (see :data:`KNOWN_LIMITATIONS`): missing Lark app
  credentials on this VM, or a missing Tavily key.
- FAIL — anything else.

Results: a Markdown table is printed first, then logged to MLflow
(experiment ``agent-check``: one parent run per check session, one
child run per case, ``report.md`` artifact on both). A logging failure
never masks the case results — the table is printed before logging,
and the exit code then reflects the verdicts, not the logging error.

Usage (repo root, project venv):
    .venv/bin/python scripts/manual/agent_check.py
    .venv/bin/python scripts/manual/agent_check.py --missions system_admin
    make agent-check
    make agent-check MISSIONS=system_admin TRACKING_URI=sqlite:////tmp/mlruns-agent-check/mlflow.db
    # (MLflow 3.x here rejects the file:// backend — use sqlite, see
    # docs/agent-check-pipeline.md.)

See docs/agent-check-pipeline.md for the full quy trình (WHEN / HOW /
WHAT / WHERE results live).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# Env for the in-memory run — set BEFORE any repo import, mirroring
# tests/conftest.py. DATABASE_URL is forced (not setdefault): the check
# must never seed into, or read executions from, the live Postgres.
# LLM settings are deliberately NOT set here: provider / model / keys
# come from the caller's environment / .env via the normal factory.
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ.setdefault("API_KEY", "")
os.environ["CELERY_BROKER_URL"] = "memory://"
os.environ["CELERY_RESULT_BACKEND"] = "cache+memory://"
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["CHECKPOINT_ENABLED"] = "false"
os.environ["HARNESS_SOURCE"] = "seed"

EXPERIMENT = "agent-check"

# Fixed probe cases — one per live mission. The agent_analytis probe
# is a REAL short research question, not arithmetic: the skill map in
# skills/agent-analytis/SKILL.md routes to the research flow only when
# the turn "cần nghiên cứu: tìm nguồn mới, trích xuất, phân tích"; an
# arithmetic question matches neither branch and the run ends with
# "Turn ended without executing any flow".
CASES: dict[str, dict] = {
    "agent_lark_me_mission": {
        "name": "lark_ping",
        "input": {
            "message": "ping",
            "chat_id": "live-test-chat",
            "chat_type": "p2p",
            "sender_id": {"open_id": "ou_live_test"},
            "message_id": "om_live_test",
        },
    },
    "system_admin": {
        "name": "admin_list_missions",
        "input": {"request": "Liệt kê các mission hiện có trong hệ thống."},
    },
    "agent_analytis_mission": {
        "name": "analytis_gold_price",
        "input": {
            "message": "Giá vàng SJC hôm nay là bao nhiêu? "
            "Tìm nguồn mới nhất trên web và tóm tắt ngắn gọn."
        },
    },
}

# Known environmental limitations — LIMIT, not FAIL. Each substring is
# the exact error text the tool raises (not a paraphrase):
# - runtime/integrations/lark_client.py: LARK_APP_ID / LARK_APP_SECRET
#   are not set on this VM, so Lark tools report "not configured" and
#   the run still SUCCEEDS with that note.
# - runtime/tools/tavily_tools.py: TAVILY_API_KEY is not set, so the
#   research flow's search returns the missing-key error instead of
#   live results.
KNOWN_LIMITATIONS = (
    "LARK_APP_ID / LARK_APP_SECRET are not set",
    "TAVILY_API_KEY is not set",
)


def decide_verdict(status: str, text: str) -> str:
    """Pure verdict function: PASS / LIMIT / FAIL for one case.

    ``text`` is the run's combined errors + notes + answer text.
    A known-limitation substring anywhere in it means the outcome is
    explained by the environment, so the case is LIMIT whether the run
    SUCCEEDED (limitation noted) or FAILED (blocked by it). Otherwise
    SUCCEEDED is PASS and anything else is FAIL.
    """
    haystack = text or ""
    if any(marker in haystack for marker in KNOWN_LIMITATIONS):
        return "LIMIT"
    if (status or "").upper() == "SUCCEEDED":
        return "PASS"
    return "FAIL"


# One probe attempt per MCP server, at most this long: a hung server
# must not stall the check (and the probe is a single tool-list load,
# never an LLM call).
MCP_PROBE_TIMEOUT_SECONDS = 30


def _mcp_result(
    server: str,
    status: str,
    verdict: str,
    duration: float,
    tool_calls: int,
    errors: list[str],
    notes: list[str],
) -> dict:
    """One MCP-server row in the same shape as a case result, so the
    verdict table, the Markdown report, MLflow logging and the exit
    code all treat it like any other check."""
    return {
        "mission": "mcp",
        "case": f"mcp_{server}",
        "status": status,
        "verdict": verdict,
        "success": 1 if verdict == "PASS" else 0,
        "duration_seconds": duration,
        "tool_calls": tool_calls,
        "errors": errors,
        "notes": notes,
        "answer": "",
    }


def _describe_error(exc: BaseException) -> str:
    """``Type: message`` of the root cause, unwrapping ExceptionGroups.

    anyio/MCP clients wrap connection failures in a TaskGroup
    ExceptionGroup whose own message ("unhandled errors in a TaskGroup")
    says nothing; the operator needs the leaf (ConnectError, ...).
    """
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"


def apply_mcp_url_overrides(pairs: list[str] | None) -> list[str]:
    """Point host-run MCP clients at host-reachable URLs (``server=url``).

    ``*_MCP_SERVER_URL`` in .env/compose usually holds the in-network
    address (``http://mcp-tools:3000/mcp``) which a host-run check cannot
    resolve. An override applies only to a server whose URL is still
    EMPTY on this host — an explicit setting always wins. Returns one
    note per override applied.
    """
    from runtime.tools import mcp_adapter

    notes: list[str] = []
    for pair in pairs or []:
        server, sep, url = pair.partition("=")
        server, url = server.strip(), url.strip()
        if not sep or not url or server not in mcp_adapter._MCP_SERVERS:
            raise ValueError(
                f"--mcp-url expects SERVER=URL with SERVER in "
                f"{sorted(mcp_adapter._MCP_SERVERS)}, got {pair!r}"
            )
        field = mcp_adapter._MCP_SERVERS[server][0]
        if (getattr(mcp_adapter.settings, field) or "").strip():
            continue
        setattr(mcp_adapter.settings, field, url)
        notes.append(f"MCP {server}: using host URL {url}")
    return notes


def check_mcp_servers() -> tuple[list[dict], list[str]]:
    """Pre-flight health check for every configured MCP server.

    Returns ``(results, skipped)``: one result row per CONFIGURED
    server (its ``*_MCP_SERVER_URL`` is set) and the names of the
    servers that were NOT configured (empty URL — not an error,
    skipped).

    Reachability is probed by reusing the adapter's own async loader
    (:func:`runtime.tools.mcp_adapter.aload_mcp_tools`) once per
    server. A server whose load raises is DOWN: every capability in
    its ``*_MCP_TOOL_CAPABILITIES`` map is reported missing by name,
    so the operator sees which mission capabilities would be absent
    instead of a later run failing cryptically on a missing tool. A
    server that answers but does not serve some mapped tool is
    PARTIAL: only the capabilities of the absent tools are reported
    missing. A server that serves every mapped tool is PASS. In both
    reachable cases the row also notes the inventory: served tools
    with no capability mapping are unmapped (denied by default) and
    are listed by name, so a missing mapping surfaces here.
    """
    from runtime.tools import mcp_adapter

    results: list[dict] = []
    skipped: list[str] = []
    for server in mcp_adapter._MCP_SERVERS:
        url, _, _ = mcp_adapter._server_config(server)
        if not (url or "").strip():
            skipped.append(server)
            continue
        mapping = mcp_adapter._capability_map(server)
        capabilities = sorted({m.capability for m in mapping.values()})
        start = time.monotonic()
        try:
            tools = asyncio.run(
                asyncio.wait_for(
                    mcp_adapter.aload_mcp_tools(server),
                    MCP_PROBE_TIMEOUT_SECONDS,
                )
            )
        except Exception as exc:  # noqa: BLE001 — any probe failure means DOWN
            duration = round(time.monotonic() - start, 2)
            missing = ", ".join(capabilities) if capabilities else "none mapped"
            kind = (
                "MCP client library unusable"
                if isinstance(exc, ImportError)
                else "unreachable"
            )
            results.append(
                _mcp_result(
                    server,
                    "DOWN",
                    "FAIL",
                    duration,
                    0,
                    [
                        f"MCP server {server} at {url} {kind}: "
                        f"{_describe_error(exc)}",
                        f"missing capabilities: {missing}",
                    ],
                    [],
                )
            )
            continue
        duration = round(time.monotonic() - start, 2)
        served = {t.name for t in tools}
        missing_tools = [name for name in mapping if name not in served]
        missing_caps = sorted({mapping[name].capability for name in missing_tools})
        # Inventory: served tools with no capability mapping are
        # denied by default — list them so a missing mapping surfaces.
        unmapped = sorted(served - set(mapping))
        unmapped_note = (
            f"unmapped (denied by default): {', '.join(unmapped)}"
            if unmapped
            else ""
        )
        if missing_tools:
            detail = ", ".join(
                f"{name} (capability {mapping[name].capability})"
                for name in missing_tools
            )
            results.append(
                _mcp_result(
                    server,
                    "PARTIAL",
                    "FAIL",
                    duration,
                    len(tools),
                    [
                        f"MCP server {server} at {url} reachable but "
                        f"missing tools: {detail}",
                        f"missing capabilities: {', '.join(missing_caps)}",
                    ],
                    [unmapped_note] if unmapped_note else [],
                )
            )
            continue
        pass_notes = [
            f"{len(tools)} MCP tool(s) loaded; capabilities: "
            f"{', '.join(capabilities) if capabilities else 'none mapped'}"
        ]
        if unmapped_note:
            pass_notes.append(unmapped_note)
        results.append(
            _mcp_result(
                server,
                "OK",
                "PASS",
                duration,
                len(tools),
                [],
                pass_notes,
            )
        )
    return results, skipped


def _answer(state: dict) -> str:
    """Short answer text out of a run_mission final state."""
    result = state.get("result") or {}
    out = result.get("output") if isinstance(result, dict) else result
    answer = ""
    if isinstance(out, dict):
        answer = str(out.get("answer") or out.get("final_answer") or "")
    elif isinstance(out, str):
        answer = out
    if not answer and isinstance(result, dict):
        answer = str(result)
    return answer[:600]


def _haystack(state: dict) -> str:
    """Combined errors + notes + answer + result text, for LIMIT matching.

    The tool error dicts (e.g. the Lark / Tavily missing-key errors)
    may surface inside the result rather than in errors/notes, so the
    stringified result is included too (bounded).
    """
    parts = list(state.get("errors") or []) + list(state.get("notes") or [])
    parts.append(_answer(state))
    parts.append(str(state.get("result") or "")[:4000])
    return "\n".join(str(p) for p in parts)


def count_tool_calls(state: dict) -> int:
    """Tool calls counted from the run's plan_trace (per-case metric).

    Each skill trace lists ``tools_by_node`` (node -> tools called) plus
    ``deviations`` (tools outside the map); both count. When the run
    produced no plan_trace (mapless mission / no tools), fall back to
    the result's ``actions_taken`` list.
    """
    result = state.get("result") or {}
    plan_trace = result.get("plan_trace") or {}
    total = 0
    for trace in plan_trace.values():
        if not isinstance(trace, dict):
            continue
        tools_by_node = trace.get("tools_by_node") or {}
        total += sum(len(v or []) for v in tools_by_node.values())
        total += len(trace.get("deviations") or [])
    if total:
        return total
    actions = result.get("actions_taken") or []
    return len(actions)


def run_case(mission: dict, case: dict, execution_id: str) -> dict:
    """Run one probe case through the real mission graph; return its result."""
    from runtime.mission_graph import run_mission

    start = time.monotonic()
    try:
        state = run_mission(
            mission, case["input"], execution_id,
            session_id=f"agent-check-{mission['mission_id']}",
        )
        status = state.get("status", "FAILED")
        errors = list(state.get("errors") or [])[:5]
        notes = list(state.get("notes") or [])[:5]
        answer = _answer(state)
        tool_calls = count_tool_calls(state)
        haystack = _haystack(state)
    except Exception as exc:  # noqa: BLE001 — one case failing must not kill the rest
        status = "EXCEPTION"
        errors = [f"{type(exc).__name__}: {exc}"[:500]]
        notes, answer, tool_calls = [], "", 0
        haystack = errors[0]
    duration = round(time.monotonic() - start, 2)
    return {
        "mission": mission["mission_id"],
        "case": case["name"],
        "status": status,
        "verdict": decide_verdict(status, haystack),
        "success": 1 if status == "SUCCEEDED" else 0,
        "duration_seconds": duration,
        "tool_calls": tool_calls,
        "errors": errors,
        "notes": notes,
        "answer": answer,
    }


def build_report(results: list[dict], model: str) -> str:
    """Markdown report: one row per case (also the MLflow artifact)."""
    lines = [
        "# Agent check",
        "",
        f"Model: `{model}` — {datetime.now(timezone.utc).isoformat(timespec='seconds')}",
        "",
        "| mission | case | verdict | status | duration (s) | tool calls | errors / notes |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        detail = "; ".join(str(e) for e in (r["errors"] + r["notes"])[:3])
        detail = detail.replace("|", "/").replace("\n", " ")[:300]
        lines.append(
            f"| {r['mission']} | {r['case']} | {r['verdict']} | {r['status']} | "
            f"{r['duration_seconds']} | {r['tool_calls']} | {detail} |"
        )
    lines.append("")
    counts = {v: sum(1 for r in results if r["verdict"] == v) for v in ("PASS", "LIMIT", "FAIL")}
    lines.append(
        f"Totals: {counts['PASS']} PASS, {counts['LIMIT']} LIMIT, {counts['FAIL']} FAIL "
        f"of {len(results)} case(s)."
    )
    return "\n".join(lines) + "\n"


def _log_text_or_warn(text: str, artifact_file: str) -> None:
    """Upload one text artifact; a failure only warns (the run stays valid)."""
    import mlflow

    try:
        mlflow.log_text(text, artifact_file)
    except Exception as exc:  # noqa: BLE001 — artifact store down / no S3 creds
        print(f"WARNING: could not upload MLflow artifact {artifact_file}: "
              f"{type(exc).__name__}: {str(exc)[:200]}")


def log_to_mlflow(
    results: list[dict],
    tracking_uri: str,
    model: str,
    run_name: str | None = None,
    experiment: str = EXPERIMENT,
    parent_run_id: str | None = None,
) -> str:
    """Log one check session to MLflow; returns the parent run id.

    Mirrors scripts/eval_mission.py's log_to_mlflow shape: experiment,
    params, metrics, report.md artifact — here as one parent run per
    session (run_name ``agent-check-<YYYYMMDD-HHMMSS>``) with one nested
    child run per case. With ``parent_run_id`` the session run opened
    before the cases (so their execution runs and traces nest under it)
    is reused instead of a new one.
    """
    import mlflow

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    run_name = run_name or datetime.now(timezone.utc).strftime("agent-check-%Y%m%d-%H%M%S")
    active = mlflow.active_run()
    if parent_run_id and active is not None and active.info.run_id == parent_run_id:
        session = active  # still open from _start_session_run; ends on exit
    elif parent_run_id:
        session = mlflow.start_run(run_id=parent_run_id)
    else:
        session = mlflow.start_run(run_name=run_name)
    with session as parent:
        mlflow.log_params(
            {
                "model": model,
                "missions": ",".join(r["mission"] for r in results),
                "cases": len(results),
            }
        )
        mlflow.log_metrics(
            {
                "passed": sum(1 for r in results if r["verdict"] == "PASS"),
                "limited": sum(1 for r in results if r["verdict"] == "LIMIT"),
                "failed": sum(1 for r in results if r["verdict"] == "FAIL"),
            }
        )
        _log_text_or_warn(build_report(results, model), "report.md")
        for r in results:
            with mlflow.start_run(run_name=r["case"], nested=True):
                mlflow.log_params(
                    {"mission": r["mission"], "case": r["case"], "model": model}
                )
                mlflow.log_metrics(
                    {
                        "success": r["success"],
                        "duration_seconds": r["duration_seconds"],
                        "tool_calls": r["tool_calls"],
                    }
                )
                _log_text_or_warn(build_report([r], model), "report.md")
        return parent.info.run_id


def _start_session_run(tracking_uri: str, experiment: str, run_name: str) -> str | None:
    """Open the session's parent run before the cases; None if MLflow is down.

    Left active, so each case's nested execution run and its traces land
    under it; log_to_mlflow reuses it after the cases.
    """
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment)
        return mlflow.start_run(run_name=run_name).info.run_id
    except Exception as exc:  # noqa: BLE001 — the cases still run without MLflow
        print(f"WARNING: could not open MLflow run at {tracking_uri}: {exc}")
        return None


def _end_session_run(status: str) -> None:
    try:
        import mlflow

        if mlflow.active_run() is not None:
            mlflow.end_run(status)
    except Exception:  # noqa: BLE001 — best effort
        pass


def _print_table(results: list[dict]) -> None:
    print("mission | case | verdict | status | duration (s) | tool calls")
    for r in results:
        print(
            f"{r['mission']} | {r['case']} | {r['verdict']} | {r['status']} | "
            f"{r['duration_seconds']} | {r['tool_calls']}"
        )


def _model_name() -> str:
    try:
        from app.config import settings

        return settings.llm_model
    except Exception:  # noqa: BLE001 — config import must not block the check
        return os.environ.get("LLM_MODEL", "unknown")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="On-demand live-agent check (real LLM, MLflow experiment "
        f"'{EXPERIMENT}'). No cron/hook/CI — runs only when invoked."
    )
    parser.add_argument(
        "--missions",
        default=",".join(CASES),
        help="comma-separated missions to check (default: all live missions)",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000"),
        help="MLflow tracking URI (default: $MLFLOW_TRACKING_URI or http://localhost:5000)",
    )
    parser.add_argument(
        "--experiment",
        default=EXPERIMENT,
        help=f"MLflow experiment (default: {EXPERIMENT})",
    )
    parser.add_argument(
        "--mcp-url",
        action="append",
        default=[],
        metavar="SERVER=URL",
        help="host-reachable MCP URL for a server whose *_MCP_SERVER_URL is "
        "empty on this host (repeatable; an explicit setting wins)",
    )
    args = parser.parse_args(argv)

    # .env supplies the artifact-store credentials boto3 reads from the
    # process env (settings only reads its own fields); never overrides
    # the forced in-memory env above or the caller's env, prints nothing.
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)
    # The executions' own runs and traces go to the check's experiment.
    os.environ["MLFLOW_TRACKING_URI"] = args.tracking_uri
    os.environ["MLFLOW_EXPERIMENT"] = args.experiment

    wanted = [m.strip() for m in args.missions.split(",") if m.strip()]
    unknown = [m for m in wanted if m not in CASES]
    if unknown:
        print(f"ERROR: unknown mission(s): {unknown} (known: {sorted(CASES)})")
        return 2
    if not wanted:
        print("ERROR: no missions selected.")
        return 2

    print("=== MCP servers ===", flush=True)
    try:
        for note in apply_mcp_url_overrides(args.mcp_url):
            print(note)
    except ValueError as exc:
        print(f"ERROR: {exc}")
        return 2
    try:
        mcp_results, mcp_skipped = check_mcp_servers()
    except Exception as exc:  # noqa: BLE001 — a broken probe must not mask the cases
        print(f"ERROR: MCP check itself failed: {type(exc).__name__}: {exc}")
        print("Continuing with the mission cases; exit code reflects their verdicts.")
        mcp_results, mcp_skipped = [], []
    for server in mcp_skipped:
        print(f"MCP {server}: not configured — skipped")
    for r in mcp_results:
        detail = "; ".join(r["errors"] + r["notes"])[:300]
        line = f"MCP {r['case']}: {r['status']} — {r['verdict']}"
        print(f"{line} — {detail}" if detail else line)
    print(flush=True)

    print("Seeding missions + agents into in-memory SQLite ...", flush=True)
    from seeds.load_missions import main as seed_main

    failures = seed_main()
    if failures:
        print(f"Seed failures (continuing with what seeded): {failures}", flush=True)

    from app import models
    from app.core.db import SessionLocal
    from app.services import mission_service

    db = SessionLocal()
    model = _model_name()
    # MCP rows go first: a DOWN server explains any case below that
    # then fails on a missing tool, and a FAIL row drives exit code 1
    # through the same rule as a failed case.
    results: list[dict] = list(mcp_results)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    parent_run_id = _start_session_run(args.tracking_uri, args.experiment, f"agent-check-{stamp}")
    for mission_id in wanted:
        case = CASES[mission_id]
        row = db.get(models.Mission, mission_id)
        if row is None:
            results.append(
                {
                    "mission": mission_id,
                    "case": case["name"],
                    "status": "NOT_FOUND",
                    "verdict": "FAIL",
                    "success": 0,
                    "duration_seconds": 0.0,
                    "tool_calls": 0,
                    "errors": [f"mission {mission_id} not found after seed"],
                    "notes": [],
                    "answer": "",
                }
            )
            continue
        mission = mission_service.mission_to_dict(row)
        print(f"=== {mission_id} ({case['name']}) ===", flush=True)
        results.append(run_case(mission, case, f"agent-check-{mission_id}-{stamp}"))

    # Print the verdict table FIRST: an MLflow failure below must never
    # mask the case results.
    print()
    _print_table(results)
    print()
    print(build_report(results, model))

    if not results:
        print("ERROR: no case ran, nothing to log.")
        return 2
    try:
        parent_run_id = log_to_mlflow(results, args.tracking_uri, model,
                                      experiment=args.experiment,
                                      parent_run_id=parent_run_id)
    except Exception as exc:  # noqa: BLE001 — MLflow down, missing boto3, ...
        print(f"ERROR: could not log to MLflow at {args.tracking_uri}: {exc}")
        print("Case results above are unaffected (exit code still reflects verdicts).")
        _end_session_run("FAILED")
    else:
        print(f"MLflow parent run: {parent_run_id}")
        print(f"Tracking URI: {args.tracking_uri}  experiment: {args.experiment}")
    if any(r["verdict"] == "FAIL" for r in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
