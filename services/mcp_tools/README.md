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

The rename (served name → our name) lives in `LARK_MCP_TOOL_CAPABILITIES`
via the `"as"` field; see `.env.example`.

## The missing 6th tool

`task.v2.task.list` (global task list, our `lark_list_tasks`) is
**user-token-only upstream** (`accessTokens: ['user']` in the 0.5.1
package) — in `--token-mode tenant_access_token` the server silently
drops it, and a server started with only that tool answers
`tools/list` with `Method not found`. It is therefore NOT in the
compose `-t` list and has no MCP mapping; it stays in-process until
the P1 rework (per-tasklist reads instead).

## Known gap (no shim in P0)

The official server returns raw Lark API results: no
`visibility_note` on empty task results, `due` as the raw
`{timestamp, is_all_day}` object (not `due`/`due_ms`/`due_is_all_day`),
and one page per call (the agent must pass `page_size`/`page_token`
itself — no 100-cap pagination). See the P0 report for the full
assessment.

## Healthcheck

A plain `GET /mcp` answers `405 Method Not Allowed` immediately
(verified live) — the compose healthcheck treats exactly that 405 as
"up". It creates no session.

## Standalone run (no Docker)

```sh
npm install -g @larksuiteoapi/lark-mcp@0.5.1
lark-mcp mcp -a "$LARK_APP_ID" -s "$LARK_APP_SECRET" \
  -d https://open.larksuite.com -m streamable --host 0.0.0.0 -p 3000 \
  --token-mode tenant_access_token -c snake \
  -t task.v2.tasklist.list,task.v2.tasklist.tasks,task.v2.task.get,im.v1.chat.get,im.v1.message.list
```
