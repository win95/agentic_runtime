# Agents and the harness

The **harness** is the block of a mission YAML that says what a run may do: which
tools are hidden, how much it may spend, whether the router or the flow graph is
on. It is data, so adding an agent normally needs no Python.

Schema: `runtime/harness/schema.py`. Shared defaults: `runtime/harness/defaults.yaml`.
A mission overrides only what it needs.

## Add an agent

1. `make new-agent NAME=my_agent` creates the agent, its mission
   (`my_agent_mission`) and a skill from `seeds/templates/`.
2. Edit the YAML: objective, prompt, `capabilities`, `allowed_tools`, harness
   overrides.
3. If it uses MCP tools, map them in `.env` (`<NAME>_MCP_TOOL_CAPABILITIES`).
4. `make seed-agent AGENT=my_agent MISSION=my_agent_mission`
5. Check it without calling a model:
   `python scripts/manual/agent_config_check.py --static-only --mission my_agent_mission`

Docker images copy `seeds/` and `skills/` at build time, so rebuild the image after
adding files. Other fields of an agent are in
[`agent-definition.md`](agent-definition.md).

## Harness fields

| Field | Default | Purpose |
|---|---|---|
| `version` | `1` | Schema version, see below |
| `security.user_runnable` | `false` | Users with the `user` role may start this mission. Admins and API-key calls always may |
| `builtin_tools.deny` | `false` | Hide and block the deepagents built-ins (files, `execute`, `task`). Needs `deny_message_template`, which may use `{tool_name}` |
| `flow_subgraph.enabled` | `false` | Run the skill map as a graph ([`skill-maps.md`](skill-maps.md)) |
| `flow_subgraph.max_steps` | `12` | Route calls plus flow runs in one execution |
| `flow_subgraph.max_tool_calls_per_flow` | `10` | Tool calls inside one flow |
| `flow_subgraph.max_route_attempts` | `2` | Tries per routing decision before asking the user |
| `flow_subgraph.max_interrupts_per_run` | `10` | Pauses for approval ([`interrupt.md`](interrupt.md)); applies outside flow mode |
| `router.enabled` | `false` | Fast router in front of the worker ([`mission-runtime.md`](mission-runtime.md)) |
| `router.model` | `null` | Router model; empty = `ROUTER_LLM_MODEL`, then the agent's model |
| `router.fallback_decision` | `execute` | `execute` or `hold` when the model gives no usable answer |
| `router.canned_replies` | greeting, capabilities | Fixed answers the model may pick by key; `{skill_list}` is filled in |
| `router.hold_seconds` | `20` | How long unfinished messages are collected |
| `router.max_pending_turns`, `router.max_pending_chars` | `5`, `2000` | Limits of that collection |
| `router.prompt_tokens`, `router.history_tokens`, `router.history_turns` | `1024`, `307`, `3` | Size of the router prompt and its history |
| `router.route_timeout_seconds` | `3` | Time for one routing decision |
| `router.mode_pattern` | `mode == <name>` | Reads a scheduled mode from a branch condition in the skill map |
| `tool_budget.max_calls` | `{}` | Calls allowed per tool in one execution, e.g. `tavily_search: 4` |
| `tool_budget.max_result_tokens` | about 93,750 | Tokens of tool results per execution, main agent and subagents together. `0` = off |
| `tool_budget.tools` | `[]` | Built-in tools counted in that total. MCP results always count |
| `tool_calls.sequential` | `[]` | Tools that must not run in parallel in one turn |
| `context_budget.reclaim_retrieval_for_history` | `false` | Give the unused retrieval budget to history |
| `sandbox.command_timeout_seconds` | `90` | Command timeout when the model gives none |
| `sandbox.command_timeout_max_seconds` | `600` | Longest timeout the model may ask for |
| `output_files.required` | `false` | Remind the agent to write its report files in `/output` before it stops |
| `output_artifacts.sink` | `none` | `minio` uploads the files of the result; needs `files` in `output_schema` |
| `output_artifacts.strip_inline`, `output_artifacts.inline_fallback` | `true`, `true` | Drop inline content after upload; keep it when the upload fails |
| `notifications.notify_admin_actions` | `false` | Slack message when a successful run took actions |
| `notifications.lark_failure_notice` | `false` | Short error reply in the Lark chat when its run fails |
| `loops[]` | `[]` | Schedules: `id`, `cron`, `input`, `enabled` (default `false`), `description`, `preserve_input_keys` (input keys that a re-seed must not overwrite) |

`defaults.yaml` repeats the flow limits for the admin UI. Change them there and in
the schema together.

### Capping tool calls

```yaml
harness:
  tool_budget:
    max_calls:
      minio_upload_file: 5
      <mcp_tool_name>: 10
```

Keys may be built-in tools or MCP tools listed in a `<NAME>_MCP_TOOL_CAPABILITIES`
map. Seeding fails on an unknown name, because a misspelled key would cap nothing.
A call past the cap is refused before it runs and the agent is told so.

## How the harness is loaded

- **Seeding is strict.** An unknown field or version fails `make seed`.
- **Running is lenient.** Unknown fields are dropped with a warning, so a newer row
  does not break older code.
- `HARNESS_SOURCE=db` (default) reads the mission row; `seed` reads the YAML files.
- A run uses the harness stored with its execution, or else the mission's. It is
  resolved once per run and passed down.
- The parsed harness is cached per mission. A re-seed is picked up at once.

`version` changes only when old code would misread a new row. A new optional field
keeps version 1.

### When it cannot be read

| Problem | Result |
|---|---|
| Harness missing or invalid in the DB | The mission's seed file |
| Database unreachable | Last cached copy, then the seed file |
| None of these work | Schema defaults with the built-in tools denied, so a mission never gains tools by accident |
| List of `user_runnable` missions cannot be refreshed | Last good list, or nobody. `GET /health` shows `harness_index_degraded` |

## Tool timeout and retry

Every agent tool call goes through `HookMiddleware`
(`runtime/tool_call_enforcement.py`):

- **Timeout:** 60 seconds per attempt unless the tool sets `timeout_seconds`. The
  outcome of a timed-out call is unknown, and the agent is told so.
- **Retry:** one retry by default, only for connection errors and timeouts, and only
  for read-only tools. A write is never retried, because it may already have
  happened.
- **Repeats:** the third identical call in one run is refused.

## Limits for every mission

These live in `infra/config.py` and are set by environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `COST_CAP_EXECUTION_USD` | `0.50` | Budget of one run, shared by the agent and its subagents. Near the limit the agent is told to finish; at the limit it gets one last call to answer. `0` = off |
| `COST_CAP_EXECUTION_UNPRICED_TOKENS` | `300000` | The same budget for a model without a known price |
| `EXECUTION_TIMEOUT_SECONDS` | `3600` | Time limit of one execution |
| `EXECUTION_STALE_RUNNING_SECONDS` | `7200` | Age at which a `RUNNING` execution is marked `FAILED`. Capped below the Celery visibility timeout, so with the defaults it is 4,080 seconds |
| `CELERY_VISIBILITY_TIMEOUT_SECONDS` | `0` | `0` = `EXECUTION_TIMEOUT_SECONDS` + 600 |
| `LLM_REQUEST_TIMEOUT_SECONDS` | `120` | Per model request. Not applied on Bedrock |
| `LLM_REQUEST_MAX_RETRIES` | `2` | Per model request. Not applied on Bedrock |
| `HARNESS_INDEX_TTL_SECONDS` | `30` | How long cached harness data is trusted |

Daily cost caps are in [`mission-runtime.md`](mission-runtime.md).

## Not in the harness

| Concern | Where |
|---|---|
| Which tools belong to a capability | `runtime/tools/`, `<NAME>_MCP_TOOL_CAPABILITIES` |
| Queue of a mission | `app/services/execution_service.py` ([`worker-per-agent.md`](worker-per-agent.md)) |
| Slack message text | `runtime/notifications/slack.py` |
| Graphs written in Python for a capability (none registered) | `runtime/agents/registry.py` |
