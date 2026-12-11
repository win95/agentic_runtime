# Adding an agent (declarative harness)

Each mission declares runtime policy in a **`harness:`** block (merged with
`runtime/harness/defaults.yaml` and validated at seed time).

Configure **`HARNESS_SOURCE`** (`db` | `seed`, default `db` in production).

| Policy | Source of truth |
|--------|-----------------|
| RBAC (`user_runnable`) — admin path only | The global harness index (`_get_index`, TTL 30s) — **`HARNESS_SOURCE=db`:** `missions.execution_config.harness` for rows in Postgres; per-row fallback to that mission's seed YAML only when the `harness` key is missing; invalid DB harness → default fallback (see "Failure semantics" below — NOT uniformly closed: `builtin_tools.deny` stays false, so built-ins stay allowed). **Empty table → no missions in index** (no RBAC grants). **`HARNESS_SOURCE=seed`:** all `seeds/missions/*.yaml`. The index is NO LONGER on the execution hot path (see "Load path" below). |
| Guest `/guest/chat` routing | A light scan (`_scan_guest_routing`): reads only the raw `guest_channel.exposes_public_chat` key per mission — db mode one `SELECT (id, execution_config)`, seed mode the seed YAMLs; a mission whose raw flags say anything is validated with one lenient parse, so a semantically invalid harness cannot route. Exactly one chat mission or `GuestChatMisconfiguredError`. |
| Per-execution deny / flow / budget / sandbox flags during a run | `load_mission_harness(mission_id)` — one load path, parsed once, cached per mission (see "Load path" below). The run's snapshot (`execution_config.harness`, same as DB after seed) is parsed instead when the execution carries it. |
| Guest tool registration (`reply_to_guest`, `confirm_booking_create`) | **One function per `HARNESS_SOURCE`** (`guest_output_capabilities()` in `runtime/harness/registry.py`): db mode reads the raw `guest_output` keys from DB rows; seed mode reads the seed YAMLs. No more two hardcoded paths. |
| No AgentVersion system prompt | The agent class's own fallback: `BaseAgent.fallback_system_prompt` reads the seed YAML; `AdminAgent` returns its own text (no `system_prompt_fallback` Literal anymore) |

## Load path (Plan B)

One load path: `load_mission_harness(mission_id)` in
`runtime/harness/registry.py`. `effective_harness(mission_id,
execution_config)` is a thin accessor over it.

- **Per mission, cached.** db mode reads the mission's DB row (one
  indexed SELECT); seed mode reads that mission's seed file only. The
  cache key is `(updated_at,)` (db — `onupdate` bumps it on any row
  change, so a re-seed is visible as soon as the row changes) or
  `(seed file mtime_ns, harness version)` (seed), plus the short TTL
  (`harness_index_ttl_seconds`, 30s) as a safety bound.
- **Parse once per run.** The mission graph resolves the harness once
  (in the deep-agent node) and passes the model down — `context["harness"]`,
  `HookMiddleware`/`HookContext`, and the `harness=` kwarg on
  `harness_requires_output_files` / `mission_denies_builtin_tools` /
  `builtin_deny_message` / `use_flow_subgraph_harness` /
  `effective_history_tokens` / `builtin_tools_exclusion` /
  `allowed_builtin_tool_names` / `use_flow_subgraph`. Call sites
  without the model (post-run notify in `app/worker/tasks.py`,
  sandbox service, artifact sink) still call `effective_harness`,
  which is cheap: the mission load is cached and snapshot parses are
  memoized by content hash, so the same snapshot dict parses once per
  process.
- **Snapshot semantics unchanged.** When the execution carries its
  own `execution_config.harness`, that dict is what is parsed
  (memoized); an invalid snapshot falls back to the mission load, not
  straight to default.
- **Guest routing / caps are NOT the index.** They come from the light
  raw scan (see the table above). The global index only serves admin
  lookups (`user_runnable_mission_ids`) and `GET /health`
  (`harness_index_degraded`).
- **No allowlist.** There is no `HARNESS_MISSION_ALLOWLIST` anymore:
  a split worker loads only its own mission through
  `load_mission_harness`, so no index filter is needed (see
  `docs/worker-per-agent.md`).

## Harness version & compatibility

`MissionHarness.version` is the schema version this code understands
(current: **1**). It travels YAML → DB through `model_dump` at seed
time, so a stored row records which schema wrote it. Rows / YAML
without `version` read as 1 (backward compatible — no migration).

| Where | Policy |
|-------|--------|
| Seed / load time (`make seed`, `load_mission_file`, `agent_config_check`) | **Strict**: unknown field or unknown version fails fast with an explicit error (`Unsupported harness version 2 ...`). A typo or a schema the code does not know must be caught before it reaches the DB. |
| Runtime read (`effective_harness`, per-mission load) | **Lenient**: unknown fields are dropped (warned about once per process per dotted path, e.g. `notifications.future_flag`); unknown versions are warned about once, then the known version-1 fields are read. A newer row must never kill a run on older code. Genuine semantic errors in known fields (deny without its message template, negative budget, bad `sink` value) still fail → fallback, below. |

When adding a harness field: bump nothing unless the meaning of a
known field changes — a new optional field keeps `version: 1`. Bump
`version` only when old code cannot read the row correctly anymore,
and update this section with what changed.

## Failure semantics (runtime)

Every runtime fallback to the default goes through
`fallback_harness(mission_id, reason)` — it logs the reason + mission
at warning level and returns the default harness. There is no silent
default anymore. (The one exception is the `execution_config` path,
which falls back to the mission load instead — see the table.)

| Path | Behaviour | Log |
|------|-----------|-----|
| Seed file invalid (`iter_seed_mission_harnesses`) | File skipped from the index / seed-mode load (mission loses its harness); other files unaffected | warning, naming the file + reason |
| DB index row invalid (`_load_index_from_db`) | Lenient parse; semantic error → default fallback for that row only | warning via `fallback_harness` |
| DB row has no `harness` key and no seed fallback | Default fallback for that row | warning via `fallback_harness` |
| `execution_config.harness` invalid during a run | Warn, then fall back to the mission load for that mission | warning (falls back to mission load, not straight to default) |
| Mission missing (no DB row / no seed file) / no mission id | Default fallback | warning via `fallback_harness` |
| Guest scan entry with raw guest flags but invalid harness | Entry ignored (no routing, no caps) — the old index build would have fallen back to the closed default | warning via `_guest_flags_validated` |

Default fallback value = `MissionHarness()` unchanged, and it is
deliberately NOT uniformly closed — do not assume "deny everything":

- closed: `security.user_runnable` false (JWT users cannot run the
  mission), `guest_channel.exposes_public_chat` false (no guest
  routing), `flow_subgraph.enabled` false (structured flow off),
  `guest_output.register_reply_tools` false, both `notifications`
  flags false, `output_files.required` false.
- OPEN: `builtin_tools.deny` false — deepagents built-ins stay
  allowed under the fallback. Changing any fallback flag needs an
  explicit decision, not a code tweak here.

`GET /health` reports `harness_index_degraded` when the DB index refresh failed
and a stale snapshot is served.

**`security.user_runnable` defaults to false.**

Docker images copy `seeds/` and `skills/` at build time — rebuild the image
(or mount the repo) after adding scaffolded files, then run `make seed`.

## Harness fields (mission YAML)

| Block | Purpose |
|-------|---------|
| `version` | Harness schema version this code understands (default `1`; stamped into DB rows at seed; see "Harness version & compatibility") |
| `security.user_runnable` | JWT `user` role may `POST /executions` for this mission |
| `guest_channel.exposes_public_chat` | Route `POST /guest/chat` here (exactly one mission) |
| `builtin_tools.deny` | Hide/deny deepagents built-ins (hotel) |
| `builtin_tools.deny_message_template` | Hook message (`{tool_name}` placeholder only) when deny is true |
| `flow_subgraph.enabled` | Use the structured flow router when skills are mapped |
| `flow_subgraph.max_steps` | Max node executions per run (route calls + flow executions), default `12` — see "Flow subgraph limits" below |
| `flow_subgraph.max_tool_calls_per_flow` | Max tool calls per flow execution, default `10` — see "Flow subgraph limits" below |
| `flow_subgraph.max_interrupts_per_run` | Max human-in-the-loop pauses (`interrupt_on`) per run, default `10` — see "Flow subgraph limits" below |
| `flow_subgraph.max_route_attempts` | Max route attempts per route node (first try + reprompts), default `2` — see "Flow subgraph limits" below |
| `router.model` | Fast pre-worker router model (null → `ROUTER_LLM_MODEL` → agent model). Classifies every chat turn; no keyword/regex routing |
| `router.canned_replies` | `{key: text}` fast answers the router model picks by `reply_key`; `{skill_list}` expands from the catalog |
| `router.fallback_decision` | `execute` (default) or `hold` when the router model gives no usable decision |
| `router.history_turns` / `router.history_tokens` | Router-only session history: the last N turns (default 3), one compact line each (user message → status: answer), capped at this many tokens (default ~307 — 30% of `prompt_tokens`; both derive from the window ratio). The deep agent keeps its own history budget |
| `loops[].preserve_input_keys` | Loop `input` keys whose stored Schedule value wins on re-seed (like `enabled`); the YAML value seeds a fresh row only |
| `guest_output.register_reply_tools` | Register `reply_to_guest` / booking confirmation tools (seed-time only) |
| `guest_output.capability` | Registry capability for those synthetic tools |
| `notifications.notify_admin_actions` | SUCCEEDED runs of this mission notify Slack when output has a non-empty `actions_taken` (admin actions; failures notify for every mission) |
| `context_budget.reclaim_retrieval_for_history` | Opt-in: move unused retrieval slice into history trim budget |
| `output_files.required` | Opt-in: `stop_completion` nudges the agent to write top-level report files under `/output` in the live sandbox before stopping (same `list_directory` + run start mtime logic as file export) |
| `output_artifacts.sink` | `none` (default) or `minio`: after the run, the worker uploads `output.files[]` to MinIO when the mission `output_schema` declares `files` (`minio` requires that field). `none` leaves inline content in the result row |
| `output_artifacts.strip_inline` | When `sink: minio`, drop each file's `content` after a successful upload (default true) |
| `output_artifacts.inline_fallback` | When upload fails, keep inline `content` and set `storage: inline` on that entry (default true); run status is unchanged |
| `sandbox.command_timeout_seconds` | Default per-command timeout when the model omits one (default `90`) |
| `sandbox.command_timeout_max_seconds` | Ceiling for model-requested timeouts (default `600`); must be ≥ `command_timeout_seconds` |
| `tool_calls.sequential` | Tool names that must not run in parallel within one model turn; later parallel calls get a deferral `ToolMessage` (enforced in middleware, not via model bind) |
| `tool_budget.tools` | Tool names subject to the shared execution result budget |
| `tool_budget.max_result_tokens` | Max estimated tokens of tool results charged per execution (main + subagents). Omitted = derive from the window ratio (~36.6% of the window, 93,750 at 256,000); `0` disables the budget; a value overrides the ratio |
| `tool_budget.max_calls` | Per-tool call caps for the execution (e.g. `tavily_search: 4`). MCP tool names are accepted as keys too — see "MCP call caps" below |

## Flow subgraph limits (harness expansion, 2026-12-08)

`harness.flow_subgraph` used to carry only `enabled`. The four limits
below are per-mission overrides; each default equals the constant the
code previously hardcoded, so omitting them changes nothing.

| Field | Default | Meaning |
|-------|---------|---------|
| `max_steps` | `12` | Node executions per run (route calls + flow executions). A multi-request turn is route → flow → route → flow, so 12 leaves headroom over the old node compiler's cap of 5. Reaching it at a `route` node ends the run with a "Plan step cap … reached" error |
| `max_tool_calls_per_flow` | `10` | Tool calls inside one flow execution (enforced by the `ToolCallCap` middleware). The flat 5 of the old node compiler was too small: one policy-lookup run spent 5 calls on search/read retries alone, and a booking flow legitimately needs check + quote + create |
| `max_interrupts_per_run` | `10` | Human-in-the-loop pauses (`execution.interrupt_on`) per run. Past this the run refuses to pause again ("Too many human-in-the-loop pauses") instead of looping on approvals forever |
| `max_route_attempts` | `2` | Route attempts per route node: the first route model call plus one reprompt when the first choice is missing/invalid. A second failure ends routing (`END`) and the run falls back to the clarification reply |

Example override in a mission YAML:

```yaml
harness:
  flow_subgraph:
    enabled: true
    max_steps: 8
    max_tool_calls_per_flow: 6
```

> Status (2026-12-08): these four fields are live in
> `runtime/harness/schema.py:70-77` (`FlowSubgraphHarness`, with
> validators at `:81-88`), shared defaults in
> `runtime/harness/defaults.yaml:13-16`, pinned explicitly in
> `seeds/missions/agent_lark_me_mission.yaml:140-143`, and plumbed at
> run time in `runtime/mission_graph.py:1268-1270` (into
> `build_flow_subgraph`) and `:1409` (interrupt cap). The module
> constants remain as the schema defaults' mirror / fallback:
> `MAX_FLOW_STEPS = 12` and `MAX_TOOL_CALLS_PER_FLOW = 10` and
> `MAX_ROUTE_ATTEMPTS = 2` (`runtime/subgraph/flow.py:142,150,157`),
> `MAX_INTERRUPTS_PER_RUN = 10` (`runtime/mission_graph.py:70`).
> Changing a schema default changes live behaviour — keep the two in sync.

## MCP call caps (`tool_budget.max_calls`)

`tool_budget.max_calls` accepts **MCP tool names as keys**, not only
builtin tools. Before this, MCP reads were uncapped in `max_calls`:
they were charged into the shared token pool (`mcp_budget`, see below)
but the pre-call `reserve_budget_call` was a no-op for them, exactly
like builtin reads. A cap entry makes the same pre-call gate apply:
`wrap_tool_call` (`runtime/hooks/middleware.py:503-537`) resolves the
tool's origin (`is_mcp_tool`), and a call past the cap is blocked
before it runs with a `BUDGET_EXHAUSTED` `ToolMessage` (no raise, no
retry into the cap).

```yaml
harness:
  tool_budget:
    max_calls:
      lark_send_message: 5        # builtin write tool
      lark_list_tasklists: 10     # MCP read tool (server lark)
      lark_list_tasklist_tasks: 10 # MCP read tool (server lark)
```

Notes:

- `tool_budget.tools` (the list) stays **builtin-only** — seed
  validation still rejects an MCP name there. Only `max_calls` keys
  accept MCP names; the gate keys on the tool's registry origin
  (`mcp:<server>`), not on the YAML list.
- Token charging is unchanged: every MCP result still counts toward
  `tool_budget.max_result_tokens` (`mcp_budget`) and is truncated or
  blocked pre-call when the shared pool is exhausted.
- **Cap value decided for agent_lark_me (2026-12-08, tran: "đặt 10
  hết"):** every MCP tool name in the capability maps is capped at 10
  per run in `seeds/missions/agent_lark_me_mission.yaml`
  (`tool_budget.max_calls`) — the 7 Lark reads, `search_worker_documents`
  (worker_rag), and the 2 `documents` RAG tools (capped although
  unreachable today). Until a mission sets one, MCP tools remain
  uncapped in `max_calls` (current behaviour for other missions).
- **Seed validation is STRICT:** `seeds/load_missions.py` fails the
  seed when a `max_calls` key names no tool — a misspelled key would
  otherwise silently cap nothing. A key is valid when it is a builtin
  registry tool or an MCP tool (in a configured
  `<NAME>_MCP_TOOL_CAPABILITIES` map, or in the known-MCP fallback
  list in `runtime/tools/mcp_adapter.py`).

## Tool timeout / retry (`ToolEntry`)

`ToolEntry.timeout_seconds` (default 60) and `retry_count` (default
1) are enforced in `HookMiddleware.wrap_tool_call` /
`awrap_tool_call` (`runtime/hooks/middleware.py`, via
`runtime/tool_call_enforcement.py`) — the single path every agent
tool call takes, so main agent, worker subagent and flow agents are
all covered, sync and async alike:

- Timeout is per attempt: sync runs the handler in a one-worker
  thread pool (`Future.result(timeout=...)`; `signal` was rejected
  — main-thread-only, and the agent runs on worker threads), async
  uses `asyncio.wait_for` (cancels the attempt). A timeout's outcome
  is unknown — the attempt may still complete in the background —
  so the agent sees a "timed out" error, not a success.
- Retry is transient-only (`TimeoutError` / `ConnectionError` and
  the equivalent httpx/requests/aiohttp timeout/connect classes)
  and READ-only: `retry_count` is retries after the first attempt.
  Write tools (`read_only=False`) and unknown tools are never
  retried — a timeout / reset after the server processed the request
  is indistinguishable from "never sent", so retrying could
  double-send (e.g. `lark_send_message`). A completed call returning
  an error `ToolMessage`, and any non-transient exception, are never
  retried; the last error is returned, never swallowed.

## Global limits (Settings / `.env.example`)

Limits that apply to **every** mission live in `Settings`
(`app/config.py`), not in mission YAML, so the operator can change
them with env vars. The following were previously hard to discover
(they existed in `Settings` but had no line in `.env.example`):

| Env var | Default | Meaning |
|---------|---------|---------|
| `GRAPH_RECURSION_LIMIT` | `80` | LangGraph recursion cap per flow (`recursion_limit` in `mission_graph.py`); 80 is above the historical 50 default to tolerate multi-tool flows |
| `LLM_REQUEST_TIMEOUT_SECONDS` | `120` | Timeout (seconds) per LLM request |
| `LLM_REQUEST_MAX_RETRIES` | `2` | Retries per LLM request |
| `HARNESS_INDEX_TTL_SECONDS` | `30` | How long the cached harness index is trusted (safety bound on the `(updated_at,)` / `(mtime_ns, version)` cache key) |
| `HARNESS_INDEX_DB_TIMEOUT_SECONDS` | `2.0` | How long a harness-index DB refresh may take before the index is treated as degraded (`GET /health` → `harness_index_degraded`) |
| `EXECUTION_STALE_RUNNING_SECONDS` | `7200` | `RUNNING` executions older than this are marked stale (reaper / reclaim) |
| `CELERY_VISIBILITY_TIMEOUT_SECONDS` | `0` | Celery visibility timeout; `0` = `EXECUTION_TIMEOUT_SECONDS + 600`. Must exceed worst-case task runtime so unacked work is not redelivered early |

Related global limits already in `.env.example`: `CHECKPOINT_ENABLED`
(`false`), `EXECUTION_TIMEOUT_SECONDS` (`3600`). Caveats: the Bedrock
provider path does not pass `LLM_REQUEST_TIMEOUT_SECONDS` /
`LLM_REQUEST_MAX_RETRIES` through (boto3 defaults apply there); the
router overrides both per call (`llm_request_max_retries: 0`, timeout
from its own deadline).

Agent fallback prompt (no AgentVersion): the agent class declares it
— `BaseAgent.fallback_system_prompt` reads the agent's seed YAML
(`system_prompt`); `AdminAgent` returns its own text without a file.
There is no `system_prompt_fallback` Literal anymore.

## Add a new agent (after)

1. `make new-agent NAME=my_agent` — agent + mission + `skills/.../SKILL.md`
2. Edit the new YAML: `allowed_tools`, objective, harness overrides if needed
3. `make seed-agent AGENT=my_agent MISSION=my_agent_mission`
4. Optional: map MCP tools per server in file chung `.env` (`<NAME>_MCP_TOOL_CAPABILITIES`)
5. `python scripts/manual/agent_config_check.py --static-only --mission …`
   (harness + seed/DB drift, no live LLM)

**Five steps**, one Python package touched only when you add genuinely new
runtime behavior.

## Before this refactor (rough estimate)

To add an agent you had to discover and edit many hardcoded touchpoints (~12–15
edits across Python, YAML, env, and docs).

## Still code-keyed (not in `harness:` yet)

| Concern | Location |
|---------|----------|
| Capability subgraph (`fault_analysis` only) | `runtime/mission_graph.py` |
| Admin Slack notifications | `runtime/notifications/slack.py` |
| Tool → capability registration (fault/admin/MCP) | `runtime/tools/*`, `<NAME>_MCP_TOOL_CAPABILITIES` |
| Manual / eval script mission constants | `scripts/manual/*.py`, etc. |