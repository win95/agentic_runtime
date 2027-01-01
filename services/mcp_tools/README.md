# mcp-tools — official Lark MCP server

This directory holds **no server code**. It only gives the `mcp-tools` compose
service an image: `node:24-alpine` plus the pinned official package
`@larksuiteoapi/lark-mcp@0.5.1` (MIT, Beta), installed at build time.

It runs in tenant-token mode against `https://open.larksuite.com`: every call is
made as the Lark app, never as the person asking.

## What it serves

Seven read tools, chosen by the `-t` list of the service command in
`docker-compose.yml` (`docker-compose.dev.yml` reuses that service):

| Served name | Our registry name | Capability |
| --- | --- | --- |
| `task_v2_tasklist_list` | `lark_list_tasklists` | `lark_tasks` |
| `task_v2_tasklist_tasks` | `lark_list_tasklist_tasks` | `lark_tasks` |
| `task_v2_task_get` | `lark_get_task` | `lark_tasks` |
| `im_v1_chat_get` | `lark_get_group` | `lark_messaging` |
| `im_v1_message_list` | `lark_get_history` | `lark_messaging` |
| `bitable_v1_appTable_list` | `lark_list_base_tables` | `lark_base` |
| `bitable_v1_appTableRecord_search` | `lark_search_base_records` | `lark_base` |

The rename lives in `LARK_MCP_TOOL_CAPABILITIES` (field `"as"`, see
`.env.example`).

Two limits come from Lark, not from us:

- There is no "list every task" tool: `task.v2.task.list` takes user tokens only,
  and the server silently drops it in tenant mode. Tasks are read per tasklist
  (`lark_list_tasklists`, then `lark_list_tasklist_tasks`).
- There is no "list every Base" API. A Base is reachable only with its
  `app_token`.

## Gating — who controls which tools

| | Built-in tools (Tavily, MinIO) | MCP tools |
| --- | --- | --- |
| Declared in | Code; names in the agent and mission YAML | The server plus `<NAME>_MCP_TOOL_CAPABILITIES` |
| `allowed_tools` of the agent | Gates **writes** only | Never applies |
| `capabilities` of the mission | Applies | Applies |
| Unknown name | Seeding fails | A served tool without a map entry is denied |

- Each server has three env vars: `<NAME>_MCP_SERVER_URL`, `<NAME>_MCP_TRANSPORT`
  and `<NAME>_MCP_TOOL_CAPABILITIES`. Known servers: `LARK`, `RAG`, `AWING_BASE`,
  `FILES` (`runtime/tools/mcp_adapter.py`).
- A map entry sets `capability`, `read_only`, `requires_approval`,
  `timeout_seconds` and the optional `"as"`. Left out, a tool counts as a write
  that needs approval.
- To block an MCP tool, remove it from the map or from the `-t` list.
- **Budget:** MCP results use the same `max_result_tokens` pool as other tool
  results and are truncated or blocked with them. The pool is about 36.6% of
  `MAX_CONTEXT_TOKENS` unless the mission sets `max_result_tokens`.
- **Audit:** in worker executions each call the agent makes is one `audit_logs`
  row, with `resolved_args` and `upstream_tool`.

## Result shape

The server returns raw Lark results. `_shape_result` in
`runtime/tools/mcp_adapter.py` adds what the agents rely on and never overwrites a
key the server returned:

- `lark_list_tasklists` / `lark_list_tasklist_tasks`: the items also appear as
  `tasklists` / `tasks`, with `count` and `truncated`, and a `visibility_note` when
  the list is empty.
- Tasks (`lark_list_tasklist_tasks`, `lark_get_task`): `due` becomes an ISO string,
  plus `due_ms` and `due_is_all_day`.
- `lark_get_history`: the newest messages that fit about 4,000 tokens, as
  `messages`, with `count`, `truncated` and a `note` when older ones were dropped.

Base tools and all other fields stay raw. Each call returns one page: the agent
pages with `page_token` itself.

## Operations

- **Logs:** `docker compose logs -f mcp-tools`.
- **Health:** `curl -i http://localhost:3003/mcp` must answer `405`; the compose
  healthcheck uses the same probe. The host port is `MCP_TOOLS_PORT` (default 3003).
- **Exposure:** the server has no auth and answers with the tenant's Lark data, so
  its port is bound to `127.0.0.1`. Containers use `http://mcp-tools:3000/mcp`.
- **Credentials:** `LARK_APP_ID` from `.env` and the `lark_app_secret` Docker secret.
  Rotate them together with the other services that use the same app.
- **Restart:** `docker compose restart mcp-tools`, or `up -d mcp-tools` after editing
  the command. The worker loads the tool list on every execution; `POST /chat` keeps
  it for 5 minutes.
- **Server down:** the tool list is empty, a warning is logged, and the agent runs
  without these tools.

### Add a tool

1. Add its API name to the `-t` list in `docker-compose.yml`.
2. Add one entry to `LARK_MCP_TOOL_CAPABILITIES` in `.env`.
3. `docker compose up -d mcp-tools`, then
   `docker compose up -d --force-recreate api worker` (env files are read when a
   container is created, so a restart keeps the old map).
4. The mission needs the capability in `capabilities`. A new capability means
   re-seeding the mission; a tool under an existing one does not.

`POST /chat` binds only tools marked `read_only`.

### Config drift check

At startup the API and each Celery worker compare the capability maps with what the
missions in `seeds/missions/` and their skills use
(`runtime/tools/mcp_config_check.py`) and log one warning listing missing tools and
capabilities with no tool behind them. It makes no MCP call.
`CONFIG_DRIFT_STRICT=true` turns drift into a startup failure;
`CONFIG_DRIFT_CHECK=false` turns the check off.

Tests: `tests/test_lark_mcp_reads.py`, `tests/test_mcp_config_check.py`.

## Standalone run (no Docker)

```sh
npm install -g @larksuiteoapi/lark-mcp@0.5.1
APP_ID="$LARK_APP_ID" APP_SECRET="$LARK_APP_SECRET" lark-mcp mcp \
  -d https://open.larksuite.com -m streamable --host 127.0.0.1 -p 3003 \
  --token-mode tenant_access_token -c snake \
  -t task.v2.tasklist.list,task.v2.tasklist.tasks,task.v2.task.get,im.v1.chat.get,im.v1.message.list,bitable.v1.appTable.list,bitable.v1.appTableRecord.search
```
