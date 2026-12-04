# Manual API test scripts

Small scripts used to drive the running stack through the real API (not
mock LLM, not the eval harness). By default each `POST /executions` is a
**new execution / new conversation** — agents keep no memory between
calls, so name exact ids in the request text. Passing a shared
`session_id` is the exception: those executions form one conversation
and later runs see the prior turns (`docs/sessions.md`).

## Prerequisites

- Docker backing services up (`postgres`, `redis`, `qdrant`, `neo4j`, `minio`, `mlflow`).
- API on `http://localhost:8000` and a Celery worker consuming the queue.
- Only **one** worker should consume the `celery` queue. A leftover
  docker-compose `worker` container runs the image's old code (it fails
  today with `KeyError: app.worker.tasks.run_due_schedules` and old
  FalkorDB settings) and steals executions from the local worker. Stop it
  with `docker compose stop worker` before manual runs.
- Run from the repo root with the project venv: `.venv/bin/python ...`
- `API_KEY` and `API_BASE_URL` are read from the repo-root `.env`
  (existing environment variables win; `API_BASE_URL` defaults to
  `http://localhost:8000`).

## Adding a new agent

Use the declarative harness flow (``docs/agents-harness.md``): ``make
new-agent NAME=…``, edit the generated YAML, ``make seed-agent AGENT=…
MISSION=…``, then ``agent_config_check.py --static-only`` to validate harness +
pinning. **~5 steps** vs ~12–15 (estimate) Python/YAML touchpoints before harness.
Rebuild the Docker image (or mount ``seeds/`` and ``skills/``) after scaffolding.

## Scripts

| Script | What it does |
|---|---|
| `admin_bot.py` | Sends requests to the `system_admin` mission (admin_bot): health, list, create/update/delete mission, dispatch/cancel. `--suite` runs the canned read/write/refusal/injection cases against the throwaway mission `demo_admin_test`. `--dispatch-then-cancel` dispatches a long child execution and has the bot cancel it. |
| `fault_investigator.py` | Runs the seeded `fault_analysis` mission (agent `fault_investigator`, hybrid) and **asserts the payload** (PASS/FAIL per check, exit 1 on failure): `happy` (O21 month: 8 faults newest-first, 6 hybrid docs, 8 relations, root causes), `window` (single day, end-of-day inclusivity, start boundary, empty ranges), `asset` (O22/O23/O24/O20), `retrieval` (exact hybrid top-6 doc sets + graph-linked docs are retrieved), `invalid` (HTTP 422 with a detail naming the problem; a date with trailing text is a resilience warning), `unknown` (X99: no invented faults/relations). |
| `fault_autonomous.py` | Creates a throwaway mission with `mode=autonomous` so the Deep Agent/LLM path actually runs, then deletes its executions + mission rows from Postgres (`--keep` to leave them). |
| `skill_map_check.py` | Confirms the skill-map feature through the real LLM. `map` case: throwaway autonomous mission with `skills=["data-access"]`; validates `plan_trace["data-access"]` against `skills/data-access/SKILL.md` (visited/skipped partition the nodes, tools belong to their node, deviations are outside the map, every successful action is traced). `mapless` case: `skills=["fault-investigation"]` must produce **no** `plan_trace`. `--strict` also requires the agent to visit every tool-bearing node in map order with no deviations. Cleans up unless `--keep`. |
| `agent_turns.py` | Proves the agent loop runs **multiple model/tool turns inside one execution** (`system_admin`). Reads `llm_usage` + `audit_logs` from Postgres to print a timeline (model turn → its tools → next model turn) and checks: SUCCEEDED, `--min-turns` model calls (default 2), `--min-tools` tool calls (default 2), every audit row terminal. `--strict` also requires tools in ≥ 2 different model turns. `--request` overrides the admin request; `--cleanup` deletes the run's execution/result/usage/audit rows. |
| `session_conversation.py` | Drives a real **conversation across executions** using Option B sessions (`docs/sessions.md`): 3 turns share one `session_id`; the bot must recall a random code it was given in turn 1, then carry it across 2 prior turns; `GET /sessions/{id}` must list the executions oldest first. `--control` asks the same question in a fresh session (must not know the code). `--cleanup` deletes the session's rows. |
| `agent_config_check.py` | Asserts that runs use the config pinned in the active `AgentVersion`. Static: seed YAML ↔ `agents` row ↔ version snapshot, tool-manifest drift, `allowed_tools` in the registry, mission skills/hooks resolve, session limits parse. Live (2 turns, one fresh session): both runs record the version + no drift, `llm_usage` model matches, and the MLflow trace shows the system prompt **starts with** the pinned text, the pinned model/temperature, all `allowed_tools` at the model call (no registry tool leaks), the selected skills, and turn 2's session-history header with the agent's limits. `--no-trace` skips the MLflow assertions; `--cleanup` deletes the runs. |
| `hotel_reception.py` | Drives the `hotel_receptionist` agent end to end through the real API → worker → LLM → MCP client → mock PMS server. **Preflight** checks the pinned 17-tool contract, the `HOTEL_MCP_TOOL_CAPABILITIES` map, the server's tool list, and the capability gate. Scenarios: `availability`, `soldout`, `policy`, `task`, `booking` (confirmation gate: best-effort with the 3B model, direct `get_booking` cross-check, booking-code recall turn), `memory` (3-turn recall + `GET /sessions/{id}`), `journey` (full booking lifecycle incl. change dates + re-check), `task_full` (housekeeping task + status), `cancel` (free + one-night-fee cancellation), `multi_request` (availability → policy → booking in one session), `soldout_switch` (sold-out recovery to Deluxe), `payment` (bank-transfer payment in full: record PENDING → confirm CONFIRMED, booking PAID). Graders are outcome-based (architecture Phase 1): state verifiers + semantic checks in `verifiers.py`; trajectory findings are warnings only. `--scenario` is repeatable; `--session-id`, `--timeout`, `--cleanup` as usual. |
| `probe_payment.py` | Probes the hotel payment tools directly over MCP — no agent, no router: loads the tools the server exposes, applies the same default-deny `HOTEL_MCP_TOOL_CAPABILITIES` rule the runtime adapter applies (a missing payment mapping FAILs loudly instead of silently denying), then creates bookings directly via MCP and runs record PENDING → confirm CONFIRMED → PAID, partial payment, cancel refund (paid − POL-CANCEL fee), and the rejection cases (overpay, double confirm, bad method, zero amount, pay after cancel). 22 checks; exit 0 = all passed, 1 = a check failed, 2 = preflight (no URL / server unreachable / a needed tool not exposed). Needs the mock server running; `--mcp-url` overrides `$HOTEL_MCP_SERVER_URL`. Use it while the payment scenario is still blocked by the router — it proves the payment tools themselves work over the live MCP chain. |
| `verifiers.py` | Pure outcome graders for the hotel suite (no live stack needed): state verifiers (no booking created for a sold-out window, task row correct), semantic checks (unavailability + policy facts via small paraphrase sets — interim until the LLM judge model is chosen), scenario verdicts (state AND semantic), trajectory diagnostics. Unit tests in `tests/test_manual_verifiers.py`, including the do-nothing (must fail every verdict) and gold (must pass all) negative controls. |
| `mlflow_report.py` | Read-only analysis of the manual runs left in MLflow (any agent via `--agent` + `--session-prefix`; the hotel booking/memory sections render only when those scenarios are in the data): discovers the experiment, joins runs↔traces on `mlflow.sourceRun`, classifies each trace (scenario, turn index, status/version/drift, latency, tokens, contract vs built-in tools, hook failures, derailed prose), then writes a Markdown report + one-row-per-trace CSV. The contract comes from the agent YAML's `allowed_tools` (`--contract-tools` overrides). No API/worker/MCP needed; re-run after any test run or DB cleanup. Defaults: experiment `agentic-runtime`, agent `agent_lark_me`, session prefix `lark-`, no memory-recall scenario unless `--memory-code-regex` is given, outputs `reports/<agent>-mlflow-report.md` + `-traces.csv` (hotel: `--agent hotel_receptionist --session-prefix sess-hotel- --memory-code-regex 'HOTEL-[A-Z0-9]+'`). |
| `documents_ingest.py` | Covers the two features added in `0da4e6a`. **Document Management** through the real API: multipart upload (v1), metadata/list/download, immutable v2/v3 in MinIO, filename sanitisation, and the fail-closed ACL rules (owner vs grant, write implies read, service key sees only service-owned docs, every denial is a leak-free 404 — never 403). **Ingest + `DOCUMENTED_BY`**: one batch from a temp inbox with one document linked to `O21` and one unlinked; asserts both rows land in the four stores, the Qdrant payload carries `asset_id`, the canonical `(Asset, O21) —DOCUMENTED_BY→ (Document, id)` edge exists (L1), the projection queue drains, `neighbors(O21)` / `linked_documents(O21)` see it in Neo4j, and a forced re-run replays instead of duplicating. `--documents-only` / `--ingest-only` split the halves; `--keep` leaves the rows/objects/points. Needs the live stack (API, Postgres, MinIO, Qdrant, Neo4j, embeddings); the JWT half is SKIPped when `JWT_SECRET` is empty. |
| `ingest_batch.py` | Batch-ingest pipeline end to end, no API needed. **Dry-run** all five row types (faults, maintenance, sensor_readings, documents, relations) and assert nothing is written — including a bad row, malformed JSON, a non-array file and an unknown type. **Real batch**: all 9 rows land in Postgres/Qdrant/canonical, DOCUMENTED_BY is derived (linked vs plain doc), the projection queue drains and Neo4j sees the component, doc and edges. **Watermark + force**: a re-run skips SUCCEEDED files, a forced replay duplicates no rows/edges/versions/points. **PARTIAL + quarantine**: one good + one bad fault row → PARTIAL, the file is re-processed (not skipped), the quarantined rows are fixed in place and `retry_quarantine` loads them. **File failures**: malformed/unknown files record FAILED runs with errors and no quarantine. **MinIO inbox** (`MinioInboxSource`, object stays put, next pass skipped), the **`ingest_service` wrapper** (beat task path, settings override), and the **worker task** `app.worker.tasks.run_ingest_batch` executed inside the running container (SKIP if docker/worker is unavailable). Cleanup removes every tagged row/object/point/canonical version/Neo4j node, then compares Postgres/Qdrant/Neo4j totals with a baseline captured after the projection queue is settled. `--keep` leaves the artifacts. |
| `verify_retrieval_live.py` | Runs real questions through the **combined** path — a QueryPlan first (`build_query_plan`), then the hybrid retriever with that plan — against the real Qdrant + Neo4j + LiteLLM embeddings. No API/worker needed; talks to the stores directly. Default: 6 sample questions from the golden set. `--question` runs one ad-hoc question, `--golden-set` runs all 36, `--no-compare` skips the without-plan comparison, `--output` writes the verdicts JSON. Preflight fails fast with exit 2 when the embedding config or Qdrant is missing (same as `make eval-retrieval-live`). See "Notes from the retrieval + QU check" below for what it touches and how to read the output. |
| `guest_chat.py` | Chat CLI for the public guest API — the real chat interface for `hotel_reception`: `POST /guest/chat` (JWT) then polls `GET /executions/{id}/result` (404 = not ready yet) until the guest-safe answer arrives. REPL when run bare, one message + exit when given a message argument. Token via `--token` > `GUEST_JWT` > `--login` (prompts email/password, `POST {user-url}/auth/login`). Keeps `session_id` across turns (`--session` to resume, `--new` for a fresh conversation). Exit 0 ok, 1 execution failed / no result, 2 usage/auth/connection problem. |
| `analytis_chat.py` | REPL / one-shot CLI for `agent_analytis_mission` — same API flow as below; log HTTP chỉ khi `--verbose`. `--self-test` chạy cùng bộ assert với `analytis.py` (logic trong `analytis_common_1.py`). |
| `analytis.py` | Scenario suite (PASS/FAIL) cho `agent_analytis_mission`: preflight (worker, `API_KEY`, WARN `TAVILY`/`SANDBOX`), kịch bản `research_report` (câu hỏi mẫu giá cà phê robusta → export `.html`/`.csv`/`.md` + Chart.js). Mặc định bật log `_api` (`=== Q` / `=== A`, `>>>` / `<<<`); `--quiet` tắt. Lưu file dưới `--out-dir/<execution_id>/`. Exit 0 all passed, 1 check failed, 2 auth/preflight. |

`_api.py` is the shared helper (`.env` loading, JSON calls,
poll-until-terminal). By default every HTTP call logs `>>> METHOD URL` with
a redacted JSON body and `<<< HTTP status (elapsed)` with the response
(secrets such as `Authorization`, `X-API-Key`, and `password`/`token`
fields print as `***`). Set `MANUAL_LOG=0` or pass `--quiet` on scripts
that support it (e.g. `documents_ingest.py`) to disable. Truncate long
bodies with `MANUAL_LOG_MAX_CHARS` (default `4000`). Polling in
`wait_for()` logs the first poll, status changes only, and the final
terminal response. User turns print as `=== Q:` (full text) before the
`>>>` block; `GET .../result` adds `=== A [execution_id]:` with
`actions_taken` and terminal `status` after the `<<<` block.

## Examples

```bash
# Admin bot: one request
.venv/bin/python scripts/manual/admin_bot.py "Kiểm tra sức khỏe hệ thống"

# Admin bot: full read/write/refusal suite
.venv/bin/python scripts/manual/admin_bot.py --suite

# Admin bot: real dispatch + cancel
.venv/bin/python scripts/manual/admin_bot.py --dispatch-then-cancel

# Fault investigator: all assertion groups (happy, window, asset, retrieval,
# invalid, unknown) — exit 1 if any payload check fails
.venv/bin/python scripts/manual/fault_investigator.py --case all

# Fault investigator: only the validation rejects
.venv/bin/python scripts/manual/fault_investigator.py --case invalid

# Real LLM path (temporary autonomous mission, auto-cleanup)
.venv/bin/python scripts/manual/fault_autonomous.py

# Skill maps: plan_trace contract + a mapless skill (real LLM, auto-cleanup)
.venv/bin/python scripts/manual/skill_map_check.py

# Same, but exit 1 unless the agent follows the plan (all tool nodes, in order)
.venv/bin/python scripts/manual/skill_map_check.py --case map --strict

# Multi-turn: prove the agent loop (2+ model calls, 2+ tools) in one execution
.venv/bin/python scripts/manual/agent_turns.py

# Multi-turn: stricter thresholds, custom request, delete the run afterwards
.venv/bin/python scripts/manual/agent_turns.py --min-turns 3 --min-tools 4 --cleanup
.venv/bin/python scripts/manual/agent_turns.py --request "Kiểm tra sức khỏe hệ thống"

# Conversation across executions (Option B session, 3 turns + isolation control)
.venv/bin/python scripts/manual/session_conversation.py --control --cleanup

# Config check: seeds → agents row → version → the prompt/model/tools the LLM saw
.venv/bin/python scripts/manual/agent_config_check.py
.venv/bin/python scripts/manual/agent_config_check.py --cleanup
.venv/bin/python scripts/manual/agent_config_check.py --no-trace   # no MLflow

# Hotel receptionist: full preflight + all 6 scenarios (needs the mock MCP server)
.venv/bin/python scripts/manual/hotel_reception.py

# Hotel receptionist: one scenario, then clean its rows
.venv/bin/python scripts/manual/hotel_reception.py --scenario booking --cleanup

# Payment probe: no agent, no router — needs only the mock MCP server
# (start it first: python -m scripts.mock_hotel_mcp_server)
.venv/bin/python scripts/manual/probe_payment.py

# Hotel receptionist: pick scenarios (repeatable), custom session base, longer timeout
.venv/bin/python scripts/manual/hotel_reception.py \
    --scenario availability --scenario policy --timeout 600
.venv/bin/python scripts/manual/hotel_reception.py --session-id sess-hotel-demo

# MLflow report: regenerate from everything the hotel runs left behind
.venv/bin/python scripts/manual/mlflow_report.py
make mlflow-report

# MLflow report: one day only, or a different experiment / session prefix
.venv/bin/python scripts/manual/mlflow_report.py --since 2026-11-12
.venv/bin/python scripts/manual/mlflow_report.py \
    --experiment agentic-runtime --session-prefix sess-hotel-

# MLflow report: print to stdout, no files
.venv/bin/python scripts/manual/mlflow_report.py --out "" --csv ""

# Retrieval + QU: 6 sample questions through plan + hybrid, live stores
.venv/bin/python scripts/manual/verify_retrieval_live.py

# Retrieval + QU: one ad-hoc question (no gold expectation)
.venv/bin/python scripts/manual/verify_retrieval_live.py --question "O21 quá nhiệt?"

# Retrieval + QU: all 36 golden-set cases
.venv/bin/python scripts/manual/verify_retrieval_live.py --golden-set

# Retrieval + QU: skip the without-plan comparison, save verdicts
.venv/bin/python scripts/manual/verify_retrieval_live.py --no-compare \
    --output reports/retrieval.json

# Agent-analytis: scenario suite (log I/O mặc định bật; --quiet để tắt)
.venv/bin/python scripts/manual/analytis.py
.venv/bin/python scripts/manual/analytis.py --scenario research_report --timeout 600

# Agent-analytis: REPL / one message (dùng --verbose để xem log HTTP)
.venv/bin/python scripts/manual/analytis_chat.py --self-test

# Documents + ingest: full run (API ACL checks + ingest DOCUMENTED_BY + drain)
.venv/bin/python scripts/manual/documents_ingest.py

# Documents + ingest: one half only, or keep the rows for inspection
.venv/bin/python scripts/manual/documents_ingest.py --documents-only
.venv/bin/python scripts/manual/documents_ingest.py --ingest-only --keep

# Batch ingest: all row types, dry-run/watermark/quarantine/MinIO + worker task
.venv/bin/python scripts/manual/ingest_batch.py
.venv/bin/python scripts/manual/ingest_batch.py --keep   # leave artifacts
```

## Notes from the manual test session (2026-11-10)

- Hybrid `fault_analysis` never calls the LLM: it stops in the
  deterministic capability graph. Use `fault_autonomous.py` (or
  `make eval-real` for the eval harness) to exercise the agent loop.
- `scripts/eval_mission.py` sets `mission["execution_mode"]`, but
  `run_mission` reads `mission["execution"]["mode"]` — so all classic
  eval cases currently run hybrid, including the one named `autonomous`.
- Autonomous `fault_analysis` now ends SUCCEEDED: `deep_agent_node`
  fills the declared output-schema keys from the agent outcome (Option A,
  2026-11-11). Earlier it failed with
  `Result missing output-schema keys: ['root_causes', 'recommendations']`.
- Capability-only executions keep `agent_version = NULL` (Option C
  version resolution happens in `deep_agent_node`), so the API cannot
  say which agent config ran for a hybrid run that never escalated.
- `delete_mission` refuses when the mission has executions or schedules
  (`deleted: false, refused: true`) — the API returns 409 in that case.
- Cancelling an already-finished execution keeps its status
  (`cancelled: false`); small models may still claim "successfully
  cancelled" — check `actions_taken` and the DB status, not the prose.

## Notes from the skill-map check (2026-11-11)

- `skill_map_check.py` separates two questions. **Structural** checks
  (always enforced) prove the trace is a faithful function of the run's
  tool calls: `visited`/`skipped` partition the map nodes, `tools_by_node`
  only names each node's declared tools, deviations are tools outside the
  map, and every successful `actions_taken` entry appears in the trace.
  **Conformance** (reported, enforced only with `--strict`) asks whether
  the agent actually followed the map.
- `identify` and `synthesize` declare no tools, so they can never appear
  in `visited` — the trace is computed from tool calls. They are
  reasoning-only steps and always show under `skipped`; that is by design,
  not evidence that the agent skipped them.
- With the local `qwen2.5-3b` model the pilot run called all five
  tool-bearing `data-access` nodes (`search_fault_history`,
  `get_maintenance_records`, `get_sensor_data`,
  `query_asset_relationships`, `search_technical_documents`) but started
  at maintenance instead of faults and also called
  `calculate_failure_rate` (a deviation). So the structural contract
  passes while `--strict` fails on purpose — this is a model-quality
  signal, not a feature bug.
- The mapless case must SUCCEED with no `plan_trace` key: the map-less
  `fault-investigation` skill behaves exactly as before the feature.
- Hybrid `fault_analysis` never reaches the Deep Agent with the seed data
  (the capability graph already yields enough evidence), so both cases
  here create `mode=autonomous` missions; the map is exercised only on
  the autonomous path.

## Notes from the multi-turn check (2026-11-11)

- `agent_turns.py` measures the agent loop **inside one execution**
  using the middleware rows as evidence. Conversation memory **across**
  executions is now Option B sessions (`docs/sessions.md`): executions
  sharing a `session_id` are one conversation and later runs are shown
  the prior turns; without a `session_id` a run is still its own
  one-turn session, exactly as before. Use `session_conversation.py`
  to exercise that.
- `llm_usage.created_at` is written at `on_llm_end` (model call finished)
  and `audit_logs.created_at` when the tool starts, so sorting both gives
  `model turn 1 -> its tools -> model turn 2 -> ...`. A tool row belongs
  to the latest model call at or before it.
- With the local `qwen2.5-3b` model, a request needing four admin tools
  reliably produces **2 model calls** and **4 tool calls**: the model
  emits all four tool calls in one assistant message, then answers from
  their results. That passes the default checks, but `--strict` fails
  with `only 1 tool-bearing turn` because the tools were not split over
  two turns. This is a model-behaviour signal, not a runtime bug — do not
  treat `--strict` as the default gate.
- The final answer can still hallucinate details the tools never returned
  (e.g. inventing an `execution_id`), so check `actions_taken` and the
  audit rows, not the prose. A request that explicitly says "call one
  tool at a time" does not change qwen's batching.
- `--cleanup` removes `ExecutionResult`, `LLMUsage`, `AuditLog`, then the
  `Execution`; without it the run stays in the admin history like any
  other `system_admin` execution.

## Notes from the session conversation check (2026-11-11)

- `session_conversation.py` proves the session memory end to end: turn 2
  answers with the random code from turn 1, turn 3 carries it across two
  prior turns, and `GET /sessions/{id}` lists the three executions oldest
  first with `agent_id=admin_bot`, `mission_id=system_admin`.
- The `--control` run asks the same recall question in a fresh session;
  it must not know the code. That is the isolation check — without
  `session_id` there is no history to read.
- Each turn names a tool on purpose. `system_admin` declares the
  `stop_completion` hook: if the agent tries to finish with zero tool
  calls, the hook forces another model turn with a "gather evidence"
  nudge. `qwen2.5-3b` then calls `system_health` (the only no-arg tool)
  and its long output can drown out the recall. Naming a tool keeps the
  turn deterministic while still requiring the model to read history.
- Session history is the prior **input** + a result summary (answer,
  root causes/recommendations) + an evidence **count**, not the full
  evidence. The rerun therefore proves the stored turns are enough for
  continuity without re-reading the live stores.
- A session is bound to one agent + mission: joining it with a different
  pair is rejected with 422 (`docs/sessions.md`).
- `--cleanup` deletes the demo session's `ExecutionResult`/`LLMUsage`/
  `AuditLog`/`Execution` rows (and the control session when `--control`
  is set). Without it the conversation stays in the DB for inspection.

## Notes from the agent config check (2026-11-11)

- `agent_config_check.py` closes the "config vs. what ran" gap: a run can
  succeed while the prompt/model/tools the model saw differ from the
  active `AgentVersion` (edit the YAML without re-seeding, edit the
  `agents` row without creating a version, or point the runtime at a
  different model). The script asserts all four layers instead of only
  the execution status.
- **Prompt prefix** is read from the MLflow trace's `CHAT_MODEL` span,
  not reconstructed locally: the system prompt the model received must
  `startswith` the pinned `prompt_text`. The skills index and the
  session-history block are appended after it by design, so the check is
  a prefix, not equality.
- **Model/temperature** come from the same span (`mlflow.llm.model`,
  `invocation_params.temperature`), and `llm_usage.model` in Postgres is
  checked as the runtime's own record.
- **`allowed_tools`** must all be offered at the model call, and no
  *registry* tool outside the list may leak through the gate. The 8
  deepagents built-ins (`ls`, `read_file`, `write_file`, `edit_file`,
  `glob`, `grep`, `task`, `delete`) are not in the registry gate; the
  script reports them as a warning, not a failure (known behaviour, see
  `docs/agent-versioning.md`).
- **Session limits** are asserted on turn 2 of a fresh session: the
  header must name the agent's own caps (`limited to N turn(s) / M
  tokens for agent X`) and exactly one `<data source="session_history">`
  block must be present. This proves the agent/version limits are the
  ones applied, not the globals.
- Traces are found by `execution_id`: search the experiment's runs for
  `tags.execution_id`, then `search_traces(run_id=...)` (the autolog
  trace links to the run via `metadata["mlflow.sourceRun"]`). The script
  polls up to `--trace-wait` seconds because the tracking server can lag
  the execution's SUCCEEDED state.
- `--no-trace` runs the static + DB checks without MLflow (useful on a
  stack without tracing); the prompt/model/tools checks are then
  reported as skipped, not passed.

## Notes from the hotel reception check (2026-11-12)

- The agent is config-only; every action goes through the 17 MCP tools in
  `seeds/agents/hotel_receptionist.yaml` (`docs/hotel-reception.md`).
  `hotel_reception.py` needs the mock server too:

  ```bash
  export NO_PROXY=127.0.0.1,localhost
  export no_proxy=127.0.0.1,localhost
  .venv/bin/python -m scripts.mock_hotel_mcp_server   # 127.0.0.1:8082/mcp
  ```

  The API and worker read `.env` at startup, and pydantic does not export
  `NO_PROXY`, so export it in the shell that launches them and restart
  after changing any `*_MCP_*` value.
- `HOTEL_MCP_SERVER_URL`, `HOTEL_MCP_TRANSPORT=streamable_http`, and
  `HOTEL_MCP_TOOL_CAPABILITIES` (all 17 tool names → `hotel_reception`) live in
  the repo-root `.env`. A tool with no mapping is denied by default; the
  preflight asserts the mapping, the server's tool list, and that a
  non-hotel mission gets none of the tools.
- MCP tools are environment-dependent, so they are **not** part of the
  pinned built-in tool manifest (`compute_tool_manifest` skips
  `permission == "mcp"`). If they leaked in, every long-lived worker
  would report false `agent_version_drift` after the server connected.
- The mock keeps bookings/tasks in SQLite (`mock_hotel.db`, gitignored),
  so data survives a restart — a clean state needs
  `python -m scripts.mock_hotel_mcp_server --reseed`, restart alone no
  longer resets it. The booking scenario uses a random 2027–2029 window
  per run instead of a fixed pair of dates. Booking ids grow from
  `BK-1004`; the cross-check scans contiguously until the first missing
  id. Verify the store any time with
  `python -m scripts.mock_hotel_mcp_server --dump`.
- With the local `qwen2.5-3b` the final prose is unreliable: it sometimes
  reads a hallucinated `/large_tool_results/*.json`, calls the
  deepagents `task` tool with an unknown subagent, or echoes plan-node
  noise. Tool **arguments**, `audit_logs`, the direct MCP calls, and the
  rendered session history are the source of truth. Prose checks become
  WARN only when the answer is such noise; a normal answer that is wrong
  still fails. So a run can legitimately end
  `PASS — N passed, 0 failed, few warnings`.
- The booking gate is intentionally two turns: turn 1 asks only for a
  price and must not call `create_booking`/`cancel_booking`/
  `change_booking_dates`; turn 2 confirms and must call `create_booking`
  with the exact guest, room, dates, and guest count. A direct
  `get_booking` MCP call then proves the booking really exists and is
  `CONFIRMED` — a hallucinated `BK-*` code fails the check. It uses
  Deluxe (2,000,000 VND/night) because the 3B model reliably misroutes
  Standard price questions to policy/staff tools. Booking is
  best-effort with the 3B model: a model that never completes the
  booking, or omits the code from its prose, only WARNs — but booking
  before confirmation and a `create_booking` error still FAIL, and a
  booking that exists is always cross-checked strictly. Turn 3 then
  asks "Cho tôi xin mã booking vừa tạo": when the code reached the
  prior-turn history the agent must recall that exact code; when it
  never reached the conversation the turn only WARNs, since the
  session-history summary is the prose answer and the agent has no
  other way to know the code. Turn 3 must never book again.
- The small model sometimes books during the quote turn anyway, or ends
  it in hook feedback. The quote is therefore retried up to 4 times in
  fresh `<session>-qN` conversations with a new date window; the gate
  needs one attempt that neither writes nor derails. Confirmation also
  allows two natural follow-ups in the same session before the tool/
  audit/MCP checks are evaluated.
- `--reseed` the mock before a clean full run: preflight asserts exactly
  5 Deluxe rooms on 2026-12-20, and earlier ad-hoc bookings can reduce
  that count (restart alone no longer resets the SQLite store).
- `memory` proves recall across executions, not inside one: turn 2 must
  repeat the random `HOTEL-*` code from turn 1, and the script also
  renders the exact prior-turn block the runtime gave turn 2 and turn 3.
  That platform-side check keeps the proof even when the model's final
  answer is hook feedback.
- `--cleanup` deletes the run's `ExecutionResult`, `LLMUsage`,
  `AuditLog`, then `Execution` rows per session; MLflow traces are kept,
  and the mock's SQLite bookings/tasks persist — use `--reseed` on the
  mock for a clean state.

## Notes from the long-scenario additions (2026-11-13)

- Five longer scenarios share four helpers (`_confirm_booking`,
  `_book_confirmed_deluxe`, `_ask_booking_code`, `_cancel_booking_flow`,
  `_change_dates_flow`) so the old scenarios stay untouched: `journey`
  (quote → confirm → create → code recall → change dates → re-check),
  `task_full` (housekeeping, room 305, incl. the `task-status` node),
  `cancel` (free + one-night-fee, each only after confirmation),
  `multi_request` (availability → policy → booking in one session,
  proving the subgraph re-routes and the resume rule), `soldout_switch`
  (Suite sold out → Deluxe on other dates), `payment` (bank-transfer
  payment in full: record PENDING → confirm CONFIRMED, booking PAID).
- Every write gate (create / cancel / change) is two turns: an ask turn
  that must NOT call the write tool (FAIL if it does — same severity as
  booking before confirmation), then a confirm turn that must call it
  (one follow-up, then best-effort WARN when the 3B model never
  completes it; a tool error still FAILs). The store is the gate in
  every case (`get_booking` / `get_task` cross-check).
- `cancel` computes its late window from today at run time (check-in
  tomorrow → fee = one night, 2,000,000 VND); the free part uses a
  random future window like the booking scenario. The fee mention in
  the answer is checked only on coherent prose — the fee lives in the
  tool result the model may or may not quote.
- Known map gap the cancel/change ask turns surface: the
  `booking-change` node only has the write tools, so the agent cannot
  look the fee up itself before cancelling — it can only ask for
  confirmation. A turn A that answers the fee anyway did it from the
  policy doc via a re-route.
- The `multi_request` and `soldout_switch` quotes are single strict
  attempts (no `-qN` retries): the booking scenario already covers the
  flaky-quote retry path, and a retry in a fresh session would lose the
  conversation the scenario is testing.


## Notes from the MLflow report pipeline (2026-11-12)

`mlflow_report.py` turns the post-run analysis into a repeatable command.
It only reads MLflow, so it can run long after the API, worker and mock MCP
server are gone — and after `hotel_reception.py --cleanup` deleted the
Postgres rows (traces are the source of truth; cleanup never touches them).

Stages, one function each:

1. **discover** — resolve the experiment by name or id, list its runs and
   every trace (`--max-traces` caps both searches).
2. **join** — keep runs whose `tags.session_id` starts with
   `--session-prefix`, link each trace to its run via
   `mlflow.sourceRun`, and de-duplicate on `(run_id, execution_id)`.
3. **classify** — per trace: scenario (session suffix after the random
   id, with `-qN` retry suffixes removed), turn index inside the session,
   status / `agent_version` / drift, latency, tokens, span names split
   into contract vs built-in tools, `PostToolUseFailure` hook events,
   nested tool spans, model tool fan-out, derailed prose, explicit vs
   natural prompt, and the planted `HOTEL-*` memory code.
4. **aggregate** — per-scenario table, latency, tokens, tool usage, file
   tool noise, fan-out distribution, booking quote/confirm gate, memory
   recall, slowest/biggest outliers.
5. **render** — `reports/hotel-mlflow-report.md` plus
   `reports/hotel-mlflow-traces.csv` (one row per trace, all raw columns,
   including excluded scenarios).

Scope and definitions worth remembering:

- **Stat scope is the suite.** `adhoc` (exploratory probes) and `probe`
  (one-off wiring checks) are excluded from every statistic via
  `--exclude-scenarios` (default `adhoc,probe`); they still appear in the
  CSV and in the "toàn bộ" rows of section 1. Use
  `--exclude-scenarios ""` to analyse everything.
- **derail** is prose-only: the answer contains `tool_error_feedback`,
  `does not exist`, `deviation:`, `subagent`, or `plan nodes visited:`.
  It is a model-quality signal, not an execution failure.
- **hook feedback** counts traces with a `PostToolUseFailure` event whose
  decisions include `feedback`, i.e. the failure was fed back to the model.
- **nhiễu file** counts traces that called deepagents built-ins
  (`read_file`/`write_file`/…), which are outside the MCP capability gate.
- **booking** splits the first turn of each session (quote: clean if it
  only calls `check_room_availability`/`get_room_rates`, early write if it
  calls a write tool) from the remaining turns (confirm: did it call
  `create_booking`). Sessions are retried as `-qN`, so each attempt is its
  own session and is counted.
- **memory** plants the code in the first turn of a session and checks
  recall in the later turns' prose, in the rendered
  `<data source="session_history">` block, and per session.
- **nested tool spans** are instrumentation (`ToolNode` span → registered
  wrapper → inner tool): one MCP call yields two nested spans with the same
  `tool_call_id` and therefore two `audit_logs` rows. Section 12 reports
  them as a reading note, not as double execution.
- Numbers are data-derived, so a re-run after new tests changes them;
  the report prints the generation time, tracking URI, experiment and
  filters at the top so two reports can be compared honestly.

## Notes from the retrieval + QU check (2026-11-14)

`verify_retrieval_live.py` is the only runner that exercises the new
retrieval **together with** Question Understanding on the live
stores. `make eval-retrieval-live` runs the same golden set through
the retriever WITHOUT a plan.

What the new retrieval + QU touches, and what it does not:

- TOUCHED (library + live seams): `runtime/retrieval_*.py` (hybrid,
  fusion, PPR, expansion, query plan, intent, decompose, graph,
  linking, context, metrics, harness); `infra/qdrant_client.py`
  (the vector arm plus the live helpers `count_documents_per_node`,
  `get_document_links`, `get_document_payloads`);
  `ontology/knowledge/graph_query.py` (the graph arm: `neighbors`
  for live expansion / adjacency, `list_entity_keys` for the
  dynamic gazetteer); `scripts/eval_retrieval_live.py` (golden-set
  eval, retriever without a plan); `scripts/golden_set_fault_analysis.json`
  (the 36-case golden set).
- NOT TOUCHED: no mission, agent, API route, worker task or session
  code calls the hybrid retriever or builds a QueryPlan. The
  `fault_analysis` capability and the `retrieval_context` hook still
  use plain `repositories.search_documents` (vector only). The
  opt-in wiring (`execution.retrieval.hybrid` / `query_plan` on
  `fault_analysis`) is NOT done — see `docs/hybrid-retrieval.md`
  section 12. Until that lands, the new retrieval changes nothing
  in production behaviour; it is only reachable through this script
  and the live eval.

How to read the output:

- Preflight checks: Qdrant collection readable and non-empty, the
  embedding query model resolved, Neo4j reachable (a WARN, never a
  hard fail — graph-missing is a legitimate live state), and a
  non-empty gazetteer.
- Per question the script prints the gazetteer seeds (plus the
  plan's seeds when they differ), the graph-arm state (`ok` /
  `no_seed` / `no_expansion` / `unreachable`), the expansion size
  and adjacency source (`live` / `expansion-only` / `empty`), the
  plan (intent, confidence, `gated_off`, fallback reason, linked
  nodes, sub-questions, rewrite variants, gating), the top-6 with
  vec / graph / exact / final scores, then the same question
  WITHOUT a plan (`SAME` / `DIFFERS`) so the QU effect is visible.
- With a golden-set question it also prints the gold intent
  (`MATCH` / `MISMATCH`) and whether a gold chunk is in the top-6
  (`HIT` / `MISS`), then the verdict checks.

What FAILs the run (exit 1):

- an ANSWERABLE question (non-empty `gold_chunk_ids`) missed every
  gold chunk in the top-6;
- the plan lost a gold hit that the no-plan path found (a QU
  regression);
- retrieval returned zero documents for a question;
- `trace["graph_missing"]` disagrees with the seeds / expansion the
  retrieval actually used (a trace/reporting bug);
- a question raised (listed at the end);
- an empty gazetteer while Neo4j is reachable (linking is dead);
- intent accuracy below `--min-intent-accuracy`, only when that
  flag is passed.

What only WARNs (does not fail the run):

- an UNANSWERABLE question (empty `gold_chunk_ids`) returned
  documents — the retriever has no abstention layer;
- a seeded question expanded to 0 graph nodes (`no_expansion`);
- questions that linked no gazetteer seed at all (`no_seed`,
  reported as one aggregate linking-coverage WARN);
- intent accuracy as an observation (unless gated by the flag).

Exit codes: 0 = all checks passed (WARNs allowed), 1 = at least one
FAIL (labels listed at the end), 2 = preflight failed (missing
embedding config or Qdrant). A gated-open question may call the LLM
(live paraphrase / decomposition generators), so `--golden-set`
costs real proxy calls; the 6-question default keeps that cheap.

- `graph_missing` in the per-question output is the RETRIEVAL flag
  (`not seeds or not expansion["nodes"]`,
  `runtime/retrieval_hybrid.py`) — it does NOT mean Neo4j is down.
  Use the `graph:` line's `state=` to tell them apart: `no_seed`
  (linking found nothing), `no_expansion` (seeds have no usable
  neighbours), `unreachable` (Neo4j down; preflight also warns).
  Only preflight's `inventory["graph_missing"]` means "Neo4j
  unreachable".

## Notes from the Document Management + ingest check (2026-11-15)

`documents_ingest.py` is the first runner for the two features in
`0da4e6a` (migration `0012`). It talks to the live API for Document
Management and to the stores directly for the ingest half — the same
split as `verify_retrieval_live.py`, because neither feature is wired
into a mission yet.

What the run needs:

- `alembic upgrade head` (→ `0012`) so `documents` / `document_acls`
  exist; the script fails the preflight when they do not.
- The `documents` bucket. Compose creates it in `minio-setup`
  (`MINIO_DOCUMENTS_BUCKET`, default `documents`) — rerun that one-shot
  service after changing buckets: `docker compose up -d --force-recreate
  minio-setup`.
- An API image built from a commit that mounts the `/documents` router;
  the preflight reads `/openapi.json` and fails "documents router is
  mounted" against an older image.
- Real embeddings for the ingest half (`INGEST_USE_MINIO=false` +
  `INGEST_INBOX_DIR` on the host come from `.env`).

How the checks read:

- **Storage is per version.** `docs/{doc_id}/v{n}/{filename}`; a new
  upload is a new object, so the test re-downloads v1 after writing v2
  and asserts the bytes are still v1's. `GET /documents/{id}` and
  `/download` always follow the highest version.
- **ACL is fail-closed and leak-free.** A JWT user reads a doc when they
  own it or hold a grant (`write` implies `read`); a service-key call
  sees only `owner_user_id IS NULL`. Denied and missing are the same
  404 for every method — the script asserts 404 (never 403) on another
  user's doc, on the service key against a user-owned doc, and on a
  missing id, and that the denied doc is absent from `GET /documents`.
- **`DOCUMENTED_BY` direction is Asset → Document** (`rel:DOCUMENTED_BY:
  Asset:O21:Document:<doc_id>`), matching `seeds/demo_data.py` and the
  retrieval graph arm. A doc without `asset_id` gets no edge and no
  `asset_id` payload — the loader never invents a link; a doc whose
  `asset_id` is filled from the grounded linking table does get one.
- **Drain first, then read Neo4j.** Ingest writes canonical rows and a
  `pending` row in `ontology_projection_state`; beat drains every
  `PROJECTION_DRAIN_INTERVAL_SECONDS` (60s) or `python -m
  scripts.project_ontology_queue`. The script drains in-process and
  expects `status="synced"` with `projected_version ==
  canonical_version` before it reads `neighbors(O21)` /
  `linked_documents(O21)`. `neighbors` is undirected, so the edge shows
  up on both endpoints.
- **Replay is idempotent.** A forced re-run re-merges the canonical rows
  (one edge, not two) and skips the existing Qdrant point ids (uuid5 of
  `doc:<id>`), so the doc count does not grow. The ingest watermark
  normally skips the file entirely; `force=True` is what makes the
  repeat run exercise the loaders.
- Cleanup deletes this run's MinIO objects, `documents` +
  `document_acls` rows, Qdrant points, canonical Document endpoints /
  edges / versions / projection rows, ingest runs and quarantine rows.
  It never touches `O21` or the seeded corpus. Killed runs can leave
  `manual-doc-*` residue behind; `--keep` is for inspecting it on
  purpose.
