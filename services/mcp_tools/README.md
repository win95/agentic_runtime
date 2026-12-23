# mcp-tools — official Lark MCP server

This directory holds **no custom server code**. It exists only to give
the `mcp-tools` compose service an image: `node:24-alpine` plus the
pinned official package `@larksuiteoapi/lark-mcp@0.5.1` (MIT, Beta),
installed globally at build time.

## What it serves (verified live, 2026-11-28)

Started with tenant-token mode against `https://open.larksuite.com`,
the server serves exactly these 5 tools (snake-case names):

| Served name | Our registry name | Capability |
| --- | --- | --- |
| `task_v2_tasklist_list` | `lark_list_tasklists` | lark_tasks |
| `task_v2_tasklist_tasks` | `lark_list_tasklist_tasks` | lark_tasks |
| `task_v2_task_get` | `lark_get_task` | lark_tasks |
| `im_v1_chat_get` | `lark_get_group` | lark_messaging |
| `im_v1_message_list` | `lark_get_history` | lark_messaging |

Since then the `-t` list also serves the two Lark Base (bitable) reads
(worker-lark inventory 2026-12-07: 7 served):

| Served name | Our registry name | Capability |
| --- | --- | --- |
| `bitable_v1_appTable_list` | `lark_list_base_tables` | lark_base |
| `bitable_v1_appTableRecord_search` | `lark_search_base_records` | lark_base |

The rename (served name → our name) lives in `LARK_MCP_TOOL_CAPABILITIES`
via the `"as"` field; see `.env.example`. A served tool with no entry
is denied, and the skill-map nodes that name its `"as"` name are
dropped — the startup config-drift check (below) reports that once.

## The missing 6th tool

`task.v2.task.list` (global task list, our `lark_list_tasks`) is
**user-token-only upstream** (`accessTokens: ['user']` in the 0.5.1
package) — in `--token-mode tenant_access_token` the server silently
drops it, and a server started with only that tool answers
`tools/list` with `Method not found`. It is therefore NOT in the
compose `-t` list and has no MCP mapping. In P1 the in-process
`lark_list_tasks` wrapper was deleted: a flow that needs tasks reads
per tasklist instead (`lark_list_tasklists` → `lark_list_tasklist_tasks`
per guid).

## Gating — who controls which tools

Two config domains, split by tool origin (2026-12-01):

- **Self-written tools** (in-process, function-calling: Tavily,
  MinIO; the custom Lark write tools were removed in favour of this
  server) are managed by YAML: agent
  `allowed_tools` + mission `tool_budget.tools`. Only writes are
  gated by `allowed_tools` (reads are read-open); the capability
  gate applies to all. A YAML name that is not a registered builtin
  tool fails `make seed` loudly — the YAML never lists MCP tools.
- **MCP tools** (the 5 above) are managed by the MCP layer: the
  server exposes them, `LARK_MCP_TOOL_CAPABILITIES` maps each served
  name to a capability (+ `read_only`, `timeout_seconds`,
  `requires_approval`, `"as"` rename). A served tool with no mapping
  is denied by default. `allowed_tools` never gates an MCP tool —
  the registry (`runtime/tools/registry.py::check`) and the
  `enforce_layer` hook skip the allowed_tools gate for origin
  `mcp:<server>`; the mission's `capabilities` still gate them.
- **Inventory:** every MCP load logs one line per server (served /
  registered / denied names); `make agent-check` reports the same
  inventory (mapped vs unmapped) in its MCP pre-flight rows, so a
  missing mapping surfaces there instead of later as a missing tool
  at runtime. To block an MCP tool, remove it from the capability
  map (or from the server's `-t` list) — no YAML or code change.
- **Budget (mcp_budget):** MCP results are charged into the same
  `max_result_tokens` pool as YAML-listed tools and truncated/blocked
  like them — the gate keys on the tool's registry origin
  (`runtime/tools/registry.py::is_mcp_tool`), not on
  `tool_budget.tools`. The pool size itself derives from the window
  ratio (`TOOL_RESULT_SHARE`, ~36.6% of `MAX_CONTEXT_TOKENS`) unless
  the mission overrides `max_result_tokens` in YAML.
  `SharedRunCounters.mcp_budget_tokens_used`
  tracks the MCP share of the pool for logs/audit; enforcement
  blocks/truncates on the common total. No call cap is added for
  MCP reads (the YAML has no read caps).

## Result shape — P1 shim in the adapter

The official server returns raw Lark API results. The adapter
(`runtime/tools/mcp_adapter.py`, `_shape_result`) restores the parts
of the in-process contract the skill flows rely on — additive only,
never overwriting keys the server already returns:

- Task lists (`lark_list_tasklists`, `lark_list_tasklist_tasks`):
  `items` (or `data.items`) is also exposed as `tasks`;
  `count` = number of items; `truncated` from `has_more` /
  `page_token`; `visibility_note` attached when the list is empty
  (same text as `lark_client.TASK_EMPTY_VISIBILITY_NOTE`); each
  task's raw `due` (`{timestamp, is_all_day}` or a bare ms number)
  becomes `due` (ISO string) + `due_ms` + `due_is_all_day`.
- Single task (`lark_get_task`): same due normalization.
- History (`lark_get_history`): the newest messages fitting the
  ~4,000-token budget are kept (oldest dropped first, D-LARK-20);
  `messages` / `count` / `truncated` / `note` mirror the old
  in-process shape. Message objects themselves stay raw.

Open gaps (NOT shimmed — the flows must tolerate them):

- One page per call: the server returns a single page; the agent
  must page with `page_token` itself. There is no 100-cap
  pagination like the in-process tools had.
- Task/message field shapes stay raw apart from the keys above
  (e.g. a message's sender is an object, `body.content` is a JSON
  string). The scope harvester (`runtime/agents/lark.py`) already
  accepts the raw shapes; the skill reads whatever keys exist.
- The shim is written against the API shapes the SDK documents, not
  verified against live server output — the post-pull live test
  (task-query + remind) is what confirms it.

## Healthcheck

A plain `GET /mcp` answers `405 Method Not Allowed` immediately
(verified live) — the compose healthcheck treats exactly that 405 as
"up". It creates no session.

## Operations (P4)

- **Logs:** `docker compose logs -f mcp-tools` (the server logs to
  stdout; nothing is written to a file inside the container).
- **Health:** `curl -i http://localhost:3003/mcp` must answer `405`
  (see above). Compose marks the service healthy on the same probe.
- **Restart:** `docker compose restart mcp-tools` (or `up -d`
  after editing the command). No worker restart is needed: the
  worker loads MCP tools fresh on every execution.
- **Add a new tool:** add its API name to the `-t` list in the
  `mcp-tools` command (`docker-compose.yml` + `docker-compose.dev.yml`),
  add one line to `LARK_MCP_TOOL_CAPABILITIES` in `.env` (served name
  → capability, plus `"as"` if our registry name differs), then
  restart the server and recreate the services that read `.env`
  (`up -d --force-recreate api worker worker-lark` — `env_file` is
  read at container creation, a plain restart keeps the old map); no
  re-seed. The agent
  also needs the tool's capability in the mission's `capabilities`.
  `allowed_tools` is NOT needed for MCP tools (it manages
  self-written tools only); a write's `read_only` /
  `requires_approval` come from its capability-map entry.
- **Config drift check:** at startup the API and every Celery worker
  compare the `*_MCP_TOOL_CAPABILITIES` maps (Lark, RAG, awing-base)
  with the tools the seeded skills/missions use
  (`runtime/tools/mcp_config_check.py`) and log ONE warning listing the
  missing tools, the skill nodes they break and the mission
  capabilities left with no tool, e.g.
  `[worker] Config drift: 2 tool(s) not available (...): lark_list_base_tables (used by <mission_id>/<skill> node <node>); ... | capabilities with no tool behind them: <mission_id>: lark_base. ...`.
  With no mission seeded (all removed 2026-12-23) there is nothing to
  compare, so the check stays silent.
  Static (no MCP call). `CONFIG_DRIFT_STRICT=true` fails startup on
  drift; `CONFIG_DRIFT_CHECK=false` turns it off.
- **Credentials:** the server uses the same `LARK_APP_ID` /
  `LARK_APP_SECRET` as worker-lark / lark-frame. Rotate both places together;
  a secret that only matches one side fails tenant-token auth.
- **Server down:** the adapter logs a warning and the run proceeds
  without the MCP tools — the agent then has no read tools and the
  run fails on the missing tool. `make agent-check` now reports
  which capability is missing instead (see
  `scripts/manual/agent_check.py`, MCP check); the live drill is:
  stop the service, run a task-query, confirm the failure names the
  missing capability, then `up -d` again.

## Standalone run (no Docker)

```sh
npm install -g @larksuiteoapi/lark-mcp@0.5.1
lark-mcp mcp -a "$LARK_APP_ID" -s "$LARK_APP_SECRET" \
  -d https://open.larksuite.com -m streamable --host 0.0.0.0 -p 3000 \
  --token-mode tenant_access_token -c snake \
  -t task.v2.tasklist.list,task.v2.tasklist.tasks,task.v2.task.get,im.v1.chat.get,im.v1.message.list
```
