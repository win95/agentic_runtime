# Manual scripts

Small scripts to check a running stack by hand. They use the real API and the real
LLM, so they cost money; none of them run automatically. Run them from the repo root
with the project venv.

To try Lark_Assistant's chat and research without Docker or Lark, use
`scripts/try_lark_assistant.py` instead. It only needs `ANTHROPIC_API_KEY` and
`TAVILY_API_KEY`.

## Scripts

| Script | What it does | Needs |
|---|---|---|
| `agent_config_check.py` | Checks that runs use the config pinned in the active `AgentVersion`: seed YAML, agent row, version, tools, skills, hooks. Then runs two turns in one session and compares the MLflow trace with the pinned prompt, model and tools | Database; also API, worker and MLflow for the two turns |
| `agent_check.py` | Runs chosen missions through the mission graph with the real LLM on an in-memory database, and logs the verdicts to MLflow | LLM key, MLflow |
| `mlflow_report.py` | Read-only report on past runs in MLflow: status, latency, tokens, tools, hook failures. Writes `reports/<agent>-mlflow-report.md` and a CSV | MLflow |
| `lark_worker_ingest.py` | Loads Lark Bases, docs or a wiki space into the RAG service's worker collection | RAG service |
| `probe_llm.py` | One chat call (and one embedding with `--embed`) through `runtime/llm_factory.py` | LLM key |
| `probe_sandbox.py` | Creates an OpenSandbox sandbox, lists files, runs a command | Sandbox server |
| `bedrock_enable_models.sh` | Enables Bedrock models from the CLI | AWS login |

`_api.py` is the shared helper (`.env` loading, API calls, polling).

## Run

```bash
# Config check. --static-only skips the two live turns.
.venv/bin/python scripts/manual/agent_config_check.py --mission <mission_id> --static-only
.venv/bin/python scripts/manual/agent_config_check.py --mission <mission_id> --cleanup
.venv/bin/python scripts/manual/agent_config_check.py --mission <mission_id> --no-trace   # without MLflow

# Mission check
make agent-check MISSIONS=<mission_id>

# MLflow report. Without AGENT: all agents.
make mlflow-report AGENT=<agent_id>
.venv/bin/python scripts/manual/mlflow_report.py --since <YYYY-MM-DD> --session-prefix <prefix>
.venv/bin/python scripts/manual/mlflow_report.py --out "" --csv ""   # print only

# Lark sources into RAG
.venv/bin/python scripts/manual/lark_worker_ingest.py --base <app_token> --dry-run

# Probes: exit code 0 = works
.venv/bin/python scripts/manual/probe_llm.py --embed "hello"
.venv/bin/python scripts/manual/probe_sandbox.py
```

- The API scripts read `API_KEY` and `API_BASE_URL` (default `http://localhost:8000`)
  from `.env`; shell variables win.
- Every API call is logged with secrets masked. `MANUAL_LOG=0` turns this off;
  `MANUAL_LOG_MAX_CHARS` (4000) cuts long bodies.
- Only one worker may consume the `celery` queue during a check. If you run a local
  worker, stop the container first: `docker compose stop worker`.
- The live turns of `agent_config_check.py` go through `POST /executions`, so they do
  not show how `lark_assistant` answers in `POST /chat`. For that mission use
  `--static-only`.
- `mlflow_report.py` only counts sessions whose id starts with `lark-` unless
  `--session-prefix` says otherwise.

## Mission check: cases and verdicts

`agent_check.py` runs the cases in its `CASES` dict, which is **empty**: until a case
is added, `make agent-check` exits with code 2. Add one per mission:

```python
CASES = {"<mission_id>": {"name": "<case name>", "input": {...}}}
```

It seeds the missions into SQLite in memory and never touches Postgres. Before the
cases it checks each configured MCP server and lists the tools that have no
capability mapping.

| Verdict | Meaning |
|---|---|
| PASS | The run succeeded |
| LIMIT | Explained by missing Lark or Tavily credentials |
| FAIL | Anything else |

Exit code: 0 = no FAIL, 1 = at least one FAIL, 2 = wrong arguments or nothing to run.
Results go to the MLflow experiment `agent-check`. Without an MLflow server, add
`TRACKING_URI=sqlite:////tmp/mlruns-agent-check/mlflow.db` (MLflow 3 refuses
`file://`).

## New agent

Follow [docs/agents-harness.md](../../docs/agents-harness.md): `make new-agent
NAME=<name>`, edit the YAML, `make seed-agent AGENT=<agent_id> MISSION=<mission_id>`,
then `agent_config_check.py --mission <mission_id> --static-only`.
