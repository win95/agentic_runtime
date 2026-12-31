# Deploy: Lark -> OpenMausBot bridge

This packages the “Option 2” flow: **OpenMausBot runs as a container** in
this repo, and **`lark-frame` only ingests Lark events** (verify / allowlist
or allow-all / @bot / dedupe / rate-limit) then forwards them to OpenMausBot's
webhook. The old `lark-frame -> platform /executions` path is NOT used.

## What was changed / added

Code/config (commit these):
- `docker-compose.openmausbot.yml` — standalone stack: `lark-redis`,
  `openmausbot`, `lark-frame` (fixed project name `agentic_runtime` so it
  reuses the same named volumes).
- `services/openmausbot/Dockerfile` — pins `openmausbot@0.1.201` and
  `@anthropic-ai/claude-code@2.1.341`, runs as non-root (`node`).
- `services/openmausbot/entrypoint.sh` — starts OpenMausBot, creates one
  `lark-frame-forward-<bot>` webhook per bot in `OMB_WEBHOOK_BOTS`, writes a
  `{default, routes}` credential manifest + Unix socket + a local API token
  to the shared run volume.
- `services/lark_frame/openmausbot.py` — posts events to the webhook over
  the Unix socket, retrying with the same delivery id. It also polls
  `/api/routines` for the run output and reads OpenMausBot's thread limit.
- `services/lark_frame/webhook.py`, `services/lark_frame/__main__.py` —
  forward to OpenMausBot when `LARK_FORWARD_OPENMAUSBOT=1`; supports
  `LARK_ALLOW_ALL=1` for whole-org sharing.
- `services/lark_frame/README.md` — forwarding-mode env docs.
- `scripts/mcp_host_proxy.py` — small proxy to expose a localhost-only MCP
  endpoint to Docker containers (only needed for awing-base as set up below).
- `docker-compose.yml` / `docker-compose.dev.yml` — the old lark-frame
  placement was removed/guarded so there is no second Lark consumer.

Runtime state (NOT in git, must be recreated on a new machine):
- Docker volumes: `openmausbot-data`, `openmausbot-run`, `claude-home`,
  `lark-redis-data`.
- `.env` secrets (`LARK_APP_ID`, `LARK_APP_SECRET`, `LARK_*`).
- Claude Code auth/config seeded into `claude-home`.
- Any MCP servers configured inside OpenMausBot (`/data/config.json`).

## Prerequisites

- Docker + Docker Compose plugin.
- A Lark Custom App (bot) with WebSocket/event subscription enabled for
  `im.message.receive_v1` (and card actions if used). Credentials:
  `LARK_APP_ID`, `LARK_APP_SECRET`.
- Claude Code auth on the host (`~/.claude`) OR an API-key setup supported
  by the Claude engine inside OpenMausBot. The Lark bots (`Lark_Assistant`,
  `Agent_CRM`) use the `claude` engine (`claude-sonnet-5-5`).

## 1) Configure `.env`

Minimum required (real values, do not commit):

```env
# Lark app
LARK_APP_ID=cli_xxx
LARK_APP_SECRET=xxx
LARK_TRANSPORT=websocket
LARK_BOT_OPEN_ID=ou_xxx          # bot's own open_id (recommended)

# Access control (pick one mode)
LARK_ALLOW_ALL=1                 # whole org can use the bot (after Lark app is published to org)
# LARK_ALLOW_ALL=0
# LARK_ALLOWLIST=ou_user1,ou_user2   # restrict to specific open_ids

# Optional
OPENMAUSBOT_PORT=8799            # host UI bind, 127.0.0.1 only
OPENMAUSBOT_BOT_NAME=Lark_Assistant        # default receiver
OPENMAUSBOT_WEBHOOK_BOTS=Lark_Assistant,Agent_CRM
# Mỗi bot Lark nối 1:1 một bot MausBot (không còn /crm):
# LARK_OPENMAUSBOT_ROUTES={"default":"Lark_Assistant","routes":[]}
# Identity/history (fail-open; gate off by default):
# JWT_SECRET=...  USER_SERVICE_API_KEY=...  # user-service in this compose
# LARK_USER_GATE=0   # 1 = block unknown/disabled users from Agent_CRM only
OPENMAUSBOT_REPLY_TIMEOUT=180
```

Notes:
- `LARK_ALLOW_ALL=1` means any Lark user who can reach the bot may trigger
  it. Rate limits (10/min/user) and group @bot mention rules still apply.
- Keep `LARK_ALLOW_ALL` off and use `LARK_ALLOWLIST` to restrict access.

## 2) Seed Claude auth volume (first run on a new machine)

The container runs as `node` and reads `/home/node/.claude`. Copy the host's
Claude auth/config into the named volume:

```sh
docker volume create agentic_runtime_claude-home
docker run --rm \
  -v agentic_runtime_claude-home:/home \
  -v "$HOME/.claude":/seed:ro \
  alpine:3.20 sh -c 'rm -rf /home/* /home/.[!.]* /home/..?* 2>/dev/null || true; cp -a /seed/. /home/; chmod -R a+rwX /home'
```

If you prefer not to copy host auth, configure Claude credentials inside the
container/volume by another supported method before use.

## 3) (Optional) Migrate existing OpenMausBot data

To keep existing bots/history/webhooks from a host install (`~/.openmausbot`):

```sh
docker volume create agentic_runtime_openmausbot-data
docker run --rm \
  -v agentic_runtime_openmausbot-data:/data \
  -v "$HOME/.openmausbot":/seed:ro \
  alpine:3.20 sh -c 'rm -rf /data/* /data/.[!.]* /data/..?* 2>/dev/null || true; cp -a /seed/. /data/; rm -f /data/openmausbot-server.lease /data/*.open; chmod -R a+rwX /data'
```

Skip this for a fresh install (OpenMausBot will initialize `/data`).

## 4) Start

```sh
docker compose -f docker-compose.openmausbot.yml up -d --build
docker compose -f docker-compose.openmausbot.yml ps
docker compose -f docker-compose.openmausbot.yml logs -f lark-frame
```

Health:
- OpenMausBot UI: `http://127.0.0.1:8799/` (local only)
- Frame health: `http://127.0.0.1:8003/healthz`
- Expect lark-frame log: `FeishuChannel: bot identity resolved ...` and
  `connected to wss://...`.

## 5) Publish / share the Lark bot

1. Lark Developer Console for the app: set **App Availability / Version
   Management & Release** to the target org/department (required for other
   users to find and use it).
2. DM: users message the bot directly. Group: add bot to group and **@mention**
   the bot (non-mentioned group messages are ignored).
3. Access mode:
   - whole org: `LARK_ALLOW_ALL=1` (restart lark-frame after change)
   - specific users: `LARK_ALLOW_ALL=0` and
     `LARK_ALLOWLIST=ou_a,ou_b` (comma-separated Lark `open_id`s).

Apply config changes:
```sh
docker compose -f docker-compose.openmausbot.yml up -d --force-recreate lark-frame
```

## 6) Verify end-to-end

Send a DM to the bot from an allowed user. In logs you should see:
`inbound` -> `openmausbot_forward` -> `openmausbot_run` -> `openmausbot_replied`.

Manual smoke (no Lark message needed, runs inside the frame container):
```sh
docker exec -i agentic_runtime-lark-frame-1 python - <<'PY'
from services.lark_frame import openmausbot as omb
r = omb.deliver('/run/openmausbot/webhooks.sock', '/run/openmausbot/webhook.json',
  {'event':'lark.message','chat_id':'oc_smoke','message_id':'smoke',
   'text':'Reply with exactly: OK','instruction':'Reply with exactly: OK'}, 'smoke')
print(r)
print(omb.wait_for_output('http://openmausbot:8799', r['runId'], timeout=120,
      token_file='/run/openmausbot/api-token'))
PY
```

## 7) Add awing-base MCP to OpenMausBot (optional, as used here)

`awing-base` MCP was tested at `http://127.0.0.1:8008/mcp` (host-local).
A container cannot reach host `127.0.0.1` directly.

Option A (recommended): bind awing-base to a host address reachable from
containers (or run it as a container on the same Docker network) and use
that URL.

Option B (host-local awing-base only): run the included proxy on the host,
then point OpenMausBot at the docker-bridge IP:

```sh
# expose 127.0.0.1:8008 as 10.200.2.1:18008 (adjust LISTEN_HOST to your docker bridge/gateway)
LISTEN_HOST=10.200.2.1 LISTEN_PORT=18008 TARGET_HOST=127.0.0.1 TARGET_PORT=8008 \
  nohup python3 scripts/mcp_host_proxy.py > /tmp/mcp_proxy_8008.log 2>&1 &
```

Then add the MCP in OpenMausBot (`/data/config.json`, `mcpServers`) and
restart `openmausbot`:

```json
"awing-base": {
  "type": "http",
  "url": "http://10.200.2.1:18008/mcp",
  "headers": {"Authorization": "Bearer <key of the bot>"},
  "enabled": true
}
```

```sh
docker compose -f docker-compose.openmausbot.yml restart openmausbot
```

The key comes from `awing-base/scripts/mint-mcp-jwt.sh agent-crm` (section 13).

Security note: the proxy has no auth; bind it only to a private docker-bridge
address, not `0.0.0.0`.

## 8) File download links for Agent_CRM (interim)

Real Lark file send is not built; the bot returns a presigned MinIO
download link in its reply text instead. The `file-link-mcp` service
exposes one MCP tool, `upload_file_for_download(path)`, which uploads a
file from the shared `openmausbot-output` volume to MinIO and returns a
presigned URL (TTL `MINIO_ARTIFACTS_PRESIGN_TTL_SECONDS`, default 24h).

- The bot writes files for the user to `/home/node/output/` (the shared
  volume; the wrapper reads it read-only at `/output`). The frame
  instruction for `Agent_CRM` already tells it to write there, call the
  tool, and include the returned link with its expiry.
- Limits: `FILE_LINK_MAX_BYTES` (default 10 MiB) and an extension
  allowlist (`FILE_LINK_ALLOWED_EXTENSIONS`, default
  csv/xlsx/xls/pdf/txt/md/json/xml/html/log/docx/pptx/png/jpg/jpeg/gif/zip;
  set `*` for permissive). Paths escaping the output volume are refused.
- Env (`.env`): `FILE_LINK_MCP_TOKEN` (required — empty means the
  wrapper refuses every upload with 401) plus the platform `MINIO_*`
  names (`MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`,
  `MINIO_BUCKET`, `MINIO_SECURE`, `MINIO_REGION`).
  `MINIO_PRESIGN_ENDPOINT` must be reachable from the user's browser,
  not just from containers. Wrapper down / MinIO down = the bot still
  replies in text, just without a link.
- Add the MCP in OpenMausBot (`/data/config.json`, `mcpServers`) and
  restart `openmausbot`. Attach it only to `Agent_CRM` if per-bot MCP
  is supported; if MCP config is global, `Lark_Assistant` also gets the
  upload tool (it can only upload files already in the output volume).

```json
"file-link": {
  "type": "http",
  "url": "http://file-link-mcp:8005/mcp",
  "headers": {"X-Api-Key": "<FILE_LINK_MCP_TOKEN>"},
  "enabled": true
}
```

## 9) Second Lark bot for Agent_CRM (one Lark bot per MausBot bot)

The frame serves a **second Lark Custom App** wired 1:1 to the
`Agent_CRM` MausBot bot. Users pick the bot in the Lark chat list: the
existing bot is `Lark_Assistant`, the new bot is `Agent_CRM`. There is
no `/crm` prefix routing; `Lark_Assistant` refuses CRM requests and
never forwards them to `Agent_CRM`.

Create the app in the Lark Developer Console:

1. Create a new Custom App, name it e.g. `Agent_CRM`, set its avatar.
2. Enable the **Bot** capability.
3. Mirror the scopes of the existing app. The frame itself needs:
   receive DM messages (`im:message.p2p_msg:readonly`), receive group
   @mentions (`im:message.group_at_msg:readonly`), send/reply as bot
   (`im:message:send_as_bot`), plus the contact scopes the identity
   enrichment uses (`contact:user.base:readonly`,
   `contact:user.email:readonly`). Mirroring the existing app is the
   authoritative list.
4. Event subscription: same mode as the existing app — WebSocket
   (long connection) with `im.message.receive_v1`, and card action
   callbacks if cards are used. No request URL in WebSocket mode.
   (Webhook mode instead: register the same `/lark/events` +
   `/lark/card` URLs and set `LARK_CRM_VERIFICATION_TOKEN` +
   `LARK_CRM_ENCRYPT_KEY`; keep its verification token distinct from
   the default app's — the token selects the app for card callbacks.)
5. Version Management & Release: publish a version and set **App
   Availability** to the target org/department. Restricting
   availability here is Lark-layer access control for the CRM bot —
   users outside it cannot even find the bot.
6. Add the bot to any group chats that should talk to CRM (group
   messages still need an @mention of that bot).

Configure `.env` and recreate only the frame:

```env
LARK_CRM_APP_ID=cli_xxx
LARK_CRM_APP_SECRET=xxx        # goes to the frame as a Docker secret
# LARK_CRM_BOT_NAME=Agent_CRM  # MausBot bot name (default)
# LARK_CRM_ALLOWLIST=ou_a,ou_b # only when LARK_ALLOW_ALL is off;
                               # open_ids differ per Lark app, so the
                               # default allowlist does not apply here
# LARK_CRM_BOT_OPEN_ID=ou_xxx  # optional @bot detection override
```

```sh
docker compose -f docker-compose.openmausbot.yml up -d --force-recreate lark-frame
docker compose -f docker-compose.openmausbot.yml logs -f lark-frame
curl localhost:8003/healthz   # "apps": {"default": {...}, "crm": {...}}
```

Verify: DM the new `Agent_CRM` bot a CRM question. The frame log shows `decision=openmausbot_route bot=Agent_CRM
app=crm`, and the reply comes from the new bot. A normal DM to the old
bot still routes `app=default bot=Lark_Assistant`.

Behaviour notes:

- Empty `LARK_CRM_APP_ID`/`LARK_CRM_APP_SECRET` = feature off, frame
  behaves exactly as the single-app build. Setting only one of the
  pair logs an error and disables the CRM bot; the default bot keeps
  serving. A wrong CRM secret likewise only takes the CRM bot down
  (WS retries with backoff, `/healthz` shows `crm.connected=false`).
- Identity/history/gate semantics are unchanged. `open_id` differs per
  Lark app; identity lookup is union-first so the same user row
  resolves from either bot. History is per bot+session.
  `LARK_USER_GATE=1` blocks unknown/disabled users from `Agent_CRM`
  through either entry point.
- Card actions on the CRM bot go to `Agent_CRM`; cards on the default
  bot keep the chat/sender routing rules.

## 10) Lark_Assistant on the agent runtime (optional)

`Lark_Assistant` can be answered by the agent runtime instead of OpenMausBot.
`Agent_CRM` stays on OpenMausBot and `docker-compose.openmausbot.yml` does not
change.

```text
Lark -> lark-frame -> POST http://api:8000/chat -> model + Lark and file tools
```

The turn runs inside the API request (`runtime/chat.py`): no execution row, no
Celery worker. Tools of the mission's `capabilities` are bound only when they
just read. The file tools (`execution.chat.user_capabilities`) may write, but
code pins them to the person asking and to this chat; the model cannot choose
another person. Nothing here reaches the CRM.
A turn is stopped after `CHAT_TIMEOUT_SECONDS` (170) and by the per-run cost
cap (`COST_CAP_EXECUTION_USD`). Past a daily cap (`COST_CAP_MISSION_DAY_USD`,
`COST_CAP_ACCOUNT_DAY_USD`) the bot says so until 00:00 UTC (7:00 in Vietnam).

1. In `.env`: `PLATFORM_POSTGRES_PASSWORD`, `MINIO_ROOT_USER`,
   `MINIO_ROOT_PASSWORD` and `NEO4J_PASSWORD`; compose does not start without them.
   Leave `POSTGRES_PASSWORD` alone, the bot stack's own Postgres uses it.
   Then in the platform stack: `docker compose up -d postgres redis mcp-tools api`
   (compose also starts what `api` depends on; `worker` is not needed). Set
   `MCP_TOOLS_PORT` when 3003 is taken. A new database needs
   `docker compose exec api python -m alembic upgrade head` first.
2. `docker compose exec api python -m seeds.load_missions --agent lark_assistant --mission lark_assistant`.
   Run it again after editing `seeds/agents/lark_assistant.yaml`.
3. In `.env.lark-frame`, then recreate `lark-frame`:

   ```env
   LARK_RUNTIME_BOTS={"Lark_Assistant":"lark_assistant"}
   PLATFORM_BASE_URL=http://api:8000
   PLATFORM_API_KEY=<API_KEY of the platform>
   ```

### Files, reports, buttons and charts

These work as on `Agent_CRM`: files and pictures sent 1-1, Excel/CSV export,
Lark Docs edited together, meeting summaries, tables, charts and buttons.

- Start the file service: `docker compose --profile assistant-files up -d assistant-files`.
  It is the `file-link-mcp` image acting as the **default** Lark app, with its own
  Drive folder `Lark_Assistant/`. `FILE_LINK_MCP_TOKEN` must be set in `.env`. It
  shares the `openmausbot-input` volume with `lark-frame`.
  `LARK_WEB_DOMAIN` (`https://<company>.larksuite.com`) in `.env` builds folder links
  without asking Lark each time.
- Lark has no API for a folder's sharing settings: the person can invite others to
  their folder. Files the bot makes are closed one by one. To forbid sharing outside
  the company, turn it off in the Lark Admin console.
- Frame flags: `LARK_FILE_INTAKE=1`, `LARK_RICH_REPLIES=1`, `LARK_CRM_BUTTONS=1`.
  Buttons apply to both bots and need card callbacks on the Lark app.
- Greeting and suggestions: `LARK_WELCOME=1`, `LARK_FOLLOW_UPS=1`. In the Lark
  Developer Console of the default app, under *Events & Callbacks*, add
  `im.chat.access_event.bot_p2p_chat_entered_v1` and `im.chat.member.bot.added_v1`.
- Bot menu (no code): *Bot > Custom menu*, each item with the action **send a text
  message**, e.g. "Bạn làm được gì?", "Thư mục file của tôi ở đâu?", "Bắt đầu lại".
- Publish a new app version after console changes.
- Lark permissions of the default app, as **tenant** (bot) scopes, then publish a new
  app version: `drive:drive`, `docx:document`, `drive:export:readonly`. Without them
  Drive folders and Lark Docs fail, and exported files are sent into the chat instead.

### Web search and research

Both use Tavily: set `TAVILY_API_KEY` in the platform's `.env`. To try them in a
terminal without Docker or Lark: `python scripts/try_lark_assistant.py`.

- **Web search** is part of the chat turn (capability `web_research`): up to 4
  searches, no page opened. The model cites results by number and the code writes the
  source list (`runtime/web_sources.py`), so every link was really found.
- **Research** takes 1–5 minutes, so it is a mission on the worker
  (`runtime/research.py`): plan, up to 3 researchers in parallel, one check for gaps,
  report. It costs about $0.02–0.05 on Haiku 5.5 and is bound by
  `COST_CAP_EXECUTION_USD`. Only the topic is sent; it never sees chats, files or Lark
  data. To turn it on:

  1. `docker compose up -d worker`
  2. `docker compose exec api python -m seeds.load_missions --agent lark_research --mission lark_research`
  3. In `.env.lark-frame`: `LARK_RESEARCH_MISSION=lark_research` and
     `FILES_MCP_SERVER_URL=http://assistant-files:8005/mcp`, then recreate `lark-frame`.

  Search terms and topics leave the company. The bot is told to keep customer names
  and internal data out of them; that is an instruction, not a filter.

To go back to OpenMausBot, remove `LARK_RUNTIME_BOTS` and recreate
`lark-frame`. The bot's instructions are in `seeds/agents/lark_assistant.yaml`
here and in its soul on OpenMausBot; keep both in step while both are in use.

## 11) Schedules of Agent_CRM, results in Lark groups (optional)

A schedule belongs to the bot, not to a person. OpenMausBot runs it and
`lark-frame` posts the result in a Lark group (`services/lark_frame/bot_schedule.py`).

1. **An identity for the bot.** `awing-base` refuses a CRM call without a
   `requester`, and a schedule has nobody asking. Set `AWING_BOT_REQUESTER` in
   `awing-base/config/awing-base.env` to a random value and restart `awing-base`:

   ```bash
   echo "AWING_BOT_REQUESTER=agent-crm-$(openssl rand -hex 16)"
   ```

   This identity needs no **Staff** row, reads the whole CRM and writes nothing:
   awing-base refuses every create, update and delete made with it.
   Treat the value as a password: it belongs in that file and in the schedule
   prompts, never in the bot's SOUL or in a chat. Whoever can open OpenMausBot
   can read it there.
2. **The groups.** Add the bot *AI Assistant CRM* to each group. Everyone in the
   group reads the result, whatever their own role on Lark Base allows.
3. In `.env.lark-frame`, then recreate `lark-frame`:

   ```env
   LARK_SCHEDULE_CHATS={"sale":"oc_xxx","leader":"oc_yyy"}
   ```

4. In OpenMausBot, **Automations > Schedule**, bot `Agent_CRM`. The name starts with
   the label, e.g. `[sale] Lịch hẹn hôm nay`. Timezone `Asia/Ho_Chi_Minh`. The
   instructions start with the bot's identity:

   ```text
   Lượt chạy theo lịch. Người dùng hiện tại: Agent_CRM (<AWING_BOT_REQUESTER>).
   Mã trong ngoặc là requester của bot, dùng thay cho email. Không nhắc lại mã này trong câu trả lời.
   Liệt kê lịch hẹn hôm nay của cả đội: gọi activity_list với from_date và to_date đều là hôm nay, limit 200, không truyền owner. Sắp theo giờ, kèm người phụ trách và khách hàng.
   Chỉ đọc, không tạo hay sửa dữ liệu.
   ```

5. Press **Run now**: the result reaches the group within about 30 seconds of the
   run's end.

**Seen and managed on Lark.** Send `/calendar_bot` to *AI Assistant CRM* (in a group,
@-mention it): a card lists the schedules, their next run and how the last one went.
CRM admins (`LARK_CRM_ADMIN_EMAILS`, or the `crm_admin` permission in `user-service`)
also get **Chạy ngay** and **Tạm dừng** / **Bật lại**; anyone else tapping them is refused.
Schedules without a label are listed only for an admin asking in a private chat.
Creating and editing a schedule stays in OpenMausBot.

**Errors go to the CRM admins**, in a private message with **Chạy lại** and **Tạm dừng
lịch**: the run failed, was missed or waits for an answer in OpenMausBot, it ended
empty, its label has no group, or Lark refused the post three times. At most one
message an hour per schedule. Without a CRM admin nobody is told: look for
`decision=schedule_alert … sent=False`. Each admin must have the app available to them
on Lark to receive it.

Only finished runs with a result are posted. Look for `decision=schedule_…` in the
`lark-frame` log: `schedule_no_result` (failed, missed or cancelled),
`schedule_nothing_new`, `schedule_no_chat` (unknown label), `schedule_post_failed` (the
bot is not in the group). Results from before the feature was first turned on, or more
than 12 hours old, are not posted.

## 12. Agent_CRM: buttons, typing reaction and Lark Calendar

**In `.env`** (compose passes them to `lark-frame`; recreate it after a change):

- `LARK_CRM_BUTTONS=1`: the choices of an answer (confirm a write, pick a free slot)
  become buttons. In a group only the person who asked can tap. Applies to both bots.
- `LARK_TYPING_REACTION=OnIt`: that emoji sits on the message while the bot works.
  Applies to both bots; each app needs `im:message.reactions:write_only`.

**In `awing-base`'s `config/awing-base.env`** (restart `awing-base` after a change):

- `AWING_CALENDAR_SYNC=1`: a Meeting or Call saved through the bot becomes an event on
  the CRM app's own calendar and its owner is invited; Lark notifies them. Moving it,
  changing the owner, cancelling before the start and deleting follow. A Task, a past
  or a finished activity gets no event. Activities that already exist get one the
  next time the bot writes them; edits made by hand in Lark Base are not followed.
- `AWING_CALENDAR_FREEBUSY=1`: free-slot suggestions skip the owner's busy time and a
  preview warns when the owner is busy. Only busy hours are read, never titles.
- The link between activity and event is in `~/.local/share/awing-base/calendar_map.json`:
  include it in backups.

A calendar failure never blocks the CRM write; the bot says the event was not synced.

## 13. Who is asking, and who may call awing-base

The model fills in the tool arguments, so an email in `requester` proves nothing. Two
checks stand outside the model.

**Signed requester.** `lark-frame` knows the sender from Lark. It adds a code to
Agent_CRM's prompt, `<email>~<expiry>~<signature>`, valid 30 minutes
(`CRM_REQUESTER_TTL_SECONDS`). The bot copies it into `requester` (CRM tools) and `email`
(file tools); `awing-base` and `file-link-mcp` verify it. Codes are removed from the
answer before it is sent or logged.

| Where | Variable |
|---|---|
| `.env` | `CRM_REQUESTER_KEY` = `openssl rand -hex 32`; `CRM_REQUESTER_ENFORCE=1` for `file-link-mcp` |
| `awing-base/config/awing-base.env` | `AWING_REQUESTER_KEY` = the same value; `AWING_REQUESTER_ENFORCE=1` |

Without the two `ENFORCE` flags a bare email is still accepted. Never put the key in the
bot's container, its SOUL or a schedule prompt. When `user-service` is down there is no
email to sign, so CRM questions are refused until it is back.

**A key for each caller.** `awing-base` does not start over HTTP without
`config/jwt/key`. Mint the keys on the machine that runs it:

```bash
cd awing-base && ./scripts/gen-jwt-key.sh      # once
export AWING_MCP_JWT_TTL_SECONDS=31536000      # one year; note the date
./scripts/mint-mcp-jwt.sh agent-crm            # OpenMausBot, mcpServers headers (section 7)
./scripts/mint-mcp-jwt.sh lark-frame service   # .env.lark-frame: AWING_BASE_MCP_TOKEN
```

Only the `service` key reads the full Staff and role lists; do not give it to the bot.

**Turning it on without a gap.** Update `awing-base` with `AWING_MCP_ALLOW_OPEN=1` and the
requester key but no `ENFORCE`; give every caller its key; update `lark-frame`,
`file-link-mcp` and the SOUL; try a question, a write and a schedule; then remove
`AWING_MCP_ALLOW_OPEN`, set the two `ENFORCE` flags and restart. To go back, undo that
last step.

`crm-notifier` needs `AWING_BASE_MCP_TOKEN` and `CRM_REQUESTER_KEY` too; the compose file
does not pass them, so add them in an override file when that service is used.

## Operations / caveats

- **Single consumer rule:** never run this `lark-frame` and the legacy
  `docker-compose.dev.yml` lark-frame (profile `legacy-lark-frame`) at the
  same time — two consumers on one Lark app cause duplicate/missed handling.
- **Volumes:** `openmausbot-data` holds bots/webhooks/config; `claude-home`
  holds Claude auth; `openmausbot-run` holds the generated webhook
  credential/socket/token (ephemeral, regenerated on start).
- **Secrets:** never commit `.env`, webhook secrets, or `/data` contents.
- **Conversation memory:** the frame keeps per bot+session history in Redis
  (char cap `LARK_HISTORY_MAX_CHARS`, default 7000, no turn cap; sliding TTL
  `LARK_HISTORY_TTL_SECONDS`, default 24h) and appends it to the instruction.
  Send `bắt đầu lại` or `/reset` to clear one bot's history. Redis down =
  empty history, the bot still answers.
- **Identity:** the frame looks the sender up in `user-service`
  (by-identity, union first) and appends name/email/role to the instruction.
  Enrich-only and fail-open: service down / no row / no key = empty identity,
  the bot still answers. `LARK_USER_GATE=1` additionally blocks verified
  unknown (404) / disabled (403) users from `Agent_CRM` only; outages still
  fail open. First run needs the user-service migration + user rows (see the
  compose header); identity rows are separate from the main stack unless
  `USER_SERVICE_DATABASE_URL` points at its DB.
- **Bot rename order:** rename bots inside OpenMausBot FIRST
  (`Lark_Assistant` / `Agent_CRM`), then recreate `openmausbot` +
  `lark-frame` so env names, manifest and routes agree. Attach the
  awing-base MCP only to `Agent_CRM` if per-bot MCP is supported.
- **No typing indicator:** reply is sent when the run finishes (timeout
  `OPENMAUSBOT_REPLY_TIMEOUT`, default 180s). Max reply 4000 chars.
- **Shared backend:** all allowed Lark users share the selected OpenMausBot
  bot + its MCP/tool permissions. Restrict with `LARK_ALLOWLIST` if needed.

## Capacity and waiting turns

OpenMausBot runs at most `threads.maxConcurrentPerBot` turns of one bot at
the same time.

- **Where it is set:** in `/data/config.json` on the `openmausbot-data`
  volume, or in the UI under Settings → Parallel → "Threads per bot".
- **Allowed range:** 1–16.
- **When unset:** OpenMausBot uses `min(16, max(3, round(RAM / 2 GiB)))`.
  That is 3 on a 6 GB machine.

To change it, follow these steps:

1. Back up `config.json`.
2. Edit `config.json`, or change the value in the UI.
3. Restart `openmausbot` while no runs are in flight.
4. Check the new value with `GET /api/config`. Use the token in
   `/run/openmausbot/api-token`.

Each extra thread costs more RAM. After raising it, watch RAM and the
`[perf] main thread blocked` lines in the `openmausbot` log.

lark-frame keeps the extra turns waiting in line instead of passing them to
OpenMausBot. See `services/lark_frame/README.md`, "How turns wait (capacity)":

- **Per user:** one running turn and up to 3 waiting, per bot.
- **Per bot:** the limit is read from `threads.maxConcurrentPerBot` every
  10 minutes, so there is nothing to change in lark-frame after step 3. Up
  to 20 turns wait.
- **Wait limit:** a turn waits at most 5 minutes in either line.
- **What users see:** people who wait are told so, for example "Bot đang
  bận, câu của bạn đang đứng thứ N". A full line gets "Hệ thống đang quá
  tải".
- **Hand-off:** a slow hand-off is retried up to 3 times, 30 s each, with
  the same delivery id. OpenMausBot returns the run it already started, so a
  slow disk never leaves an answer unsent and never starts the run twice.

To check the load:

```sh
curl -s localhost:8003/healthz | python3 -m json.tool   # "bot_queue": {"limit": 5, "bots": {...}}
docker compose -f docker-compose.openmausbot.yml logs lark-frame | grep -E 'bot_queue_|user_queue_|deliver_retry'
```

Frequent `bot_queue_wait` / `bot_queue_full` lines mean the bot is short of
threads. Raise the thread count if there is RAM to spare; otherwise add RAM
first. Frequent `openmausbot_deliver_retry` lines point at the host, usually
disk I/O, rather than at OpenMausBot.

## Redeploy on another machine (checklist)

- [ ] Copy repo (at least: `docker-compose.openmausbot.yml`,
      `services/openmausbot/`, `services/lark_frame/`, `scripts/mcp_host_proxy.py`, `docs/`).
- [ ] Create `.env` with Lark creds + allow mode.
- [ ] Seed `agentic_runtime_claude-home` from a machine with Claude auth.
- [ ] (Optional) seed `agentic_runtime_openmausbot-data`.
- [ ] `docker compose -f docker-compose.openmausbot.yml up -d --build`.
- [ ] Publish Lark app to org; confirm WS connected and a DM round-trip works.
- [ ] (Optional) reconfigure MCP endpoints for the new machine's network.
