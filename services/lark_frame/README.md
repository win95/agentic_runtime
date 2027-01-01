# Lark frame — webhook / WebSocket front door for Lark bots

The frame receives Lark events, checks them (signature, allowlist, @bot, dedupe,
rate limit), and hands each turn to whatever answers that bot. It never runs an
agent itself.

| Path | Used when | Who sends the answer |
| --- | --- | --- |
| Agent runtime chat (`POST /chat`) | The bot is listed in `LARK_RUNTIME_BOTS` | The frame |
| OpenMausBot | `LARK_FORWARD_OPENMAUSBOT=1`, for every other bot | The frame |
| Platform mission (`POST /router/route`, else `POST /executions`) | Forwarding is off; runs `LARK_MISSION_ID` | The mission itself; the frame only sends the router's fast answer |

The Lark MCP tools are read-only, so a mission on the third path needs its own way
to reply in Lark; neither seeded mission has one.

## Run

```bash
# from the repo root, with the repo .venv
LARK_APP_ID=cli_... LARK_APP_SECRET=... \
  LARK_VERIFICATION_TOKEN=... LARK_ENCRYPT_KEY=... \
  PLATFORM_BASE_URL=http://localhost:8000 PLATFORM_API_KEY=... \
  LARK_ALLOWLIST=<open_id> \
  python -m services.lark_frame
```

The frame also loads the repo-root `.env` at startup (same file the
platform reads — `LARK_APP_ID`, `LARK_APP_SECRET`, `PLATFORM_API_KEY`,
`LARK_ALLOWLIST`, ...), so the vars above can live there instead of
on the command line. Shell env wins over file values; a missing file
is silently ignored.

- Webhook mode (default): serves `POST /lark/events` + `POST /lark/card`
  on `FRAME_HOST:FRAME_PORT` (default `0.0.0.0:8000`). Register the two
  URLs in the Lark console (Event Subscriptions → Request URL, Bot →
  Callback Configuration).
- WebSocket mode: `LARK_TRANSPORT=websocket` — outbound WS, no public
  URL needed. The console event subscription stays enabled, but the
  two URLs are not registered.

## Docker Compose

`docker-compose.openmausbot.yml` (repo root) runs the frame with the services it
needs: `lark-redis`, `user-postgres`, `user-service`, `openmausbot`,
`file-link-mcp`. It is separate from the platform stack.

```sh
docker compose -f docker-compose.openmausbot.yml up -d --build
docker compose -f docker-compose.openmausbot.yml logs -f lark-frame
curl localhost:8003/healthz
docker compose -f docker-compose.openmausbot.yml down   # keeps volumes
```

First run on a new machine needs the `claude-home` volume seeded from the host's
`~/.claude` (see the comment on that volume in the compose file). Deploy steps:
`docs/openmausbot-lark-deploy.md`.

The code is mounted read-only and there is no reload: restart `lark-frame` after
editing it. After editing an env file, recreate it (`up -d --force-recreate lark-frame`).

`docker-compose.dev.yml` has the frame on the platform-mission path, behind the
`legacy-lark-frame` profile. Never run both: two consumers on one Lark app split the
messages between them.

## Environment

| Var | Required | Notes |
| --- | --- | --- |
| `LARK_APP_ID` / `LARK_APP_SECRET` | yes | The default bot's own Custom App. Never in chat, never in the repo. |
| `LARK_VERIFICATION_TOKEN` | webhook | For the `url_verification` challenge. The frame does not start in webhook mode without it. |
| `LARK_ENCRYPT_KEY` | webhook | Event encryption and the SHA256 signature. The frame does not start in webhook mode without it. |
| `PLATFORM_BASE_URL` | runtime and platform paths | Platform API, default `http://localhost:8000`. |
| `PLATFORM_API_KEY` | runtime and platform paths | The platform's `API_KEY`. Never in chat, never in the repo. |
| `LARK_MISSION_ID` | platform path | Mission to enqueue for routed messages. No default; when neither this nor `OPENMAUSBOT_WEBHOOK_SOCKET` is set the frame logs an error at startup. |
| `LARK_ALLOWLIST` | conditional | Comma-separated sender `open_id`s. Required when `LARK_ALLOW_ALL` is off; ignored when on. |
| `LARK_ALLOW_ALL` | no | `1`/`true` = allow any Lark user who can reach the bot (whole org share). Rate limits and group @bot checks still apply. Keep off and use `LARK_ALLOWLIST` to restrict to specific people. |
| `LARK_BOT_OPEN_ID` | no | Override for @bot detection; unset = fetched via `bot/v3/info` at startup, loose mode (any mention routes) when that fails. |
| `LARK_TRANSPORT` | no | `webhook` (default) or `websocket`. |
| `FRAME_HOST` / `FRAME_PORT` | no | Default `0.0.0.0:8000`. |
| `FRAME_HEALTH_PORT` | no | Health-only server in `websocket` mode, default `8003` (`FRAME_PORT` 8000 is taken by the platform). |
| `REDIS_URL` | no | Durable dedupe (seen-set). Unset = in-memory (lost on restart). |

### Bots answered by OpenMausBot or the agent runtime

With `LARK_FORWARD_OPENMAUSBOT=1` (set in `docker-compose.openmausbot.yml`) the frame
POSTs each turn to OpenMausBot's webhook through a shared Unix socket, waits for the
run, and replies in Lark. Bots listed in `LARK_RUNTIME_BOTS` go to `POST /chat`
instead; the waiting lines, history and conversation log are the same.

| Var | Required | Notes |
| --- | --- | --- |
| `LARK_FORWARD_OPENMAUSBOT` | no | `1` enables the OpenMausBot bridge. Default off. |
| `OPENMAUSBOT_WEBHOOK_SOCKET` | yes when forwarding | Unix socket path shared from the `openmausbot` container (`/run/openmausbot/webhooks.sock`). |
| `OPENMAUSBOT_WEBHOOK_CREDENTIAL` | no | JSON file with the generated webhook path/secret, default `/run/openmausbot/webhook.json`. The compose uses the manifest `/run/openmausbot/webhooks.json` (`{"default": ..., "routes": {"Bot": {...}}}`). |
| `OPENMAUSBOT_API_BASE` | no | OpenMausBot UI/API base, default `http://openmausbot:8799`. |
| `OPENMAUSBOT_API_TOKEN` | no | Bearer token file for reading run results, default `/run/openmausbot/api-token`. |
| `OPENMAUSBOT_REPLY_TIMEOUT` | no | Max seconds to wait for a bot answer, default `180`. |
| `OPENMAUSBOT_DELIVER_TIMEOUT` | no | Seconds to wait for OpenMausBot to accept a message, per attempt, default `30`. |
| `OPENMAUSBOT_DELIVER_ATTEMPTS` | no | Attempts on a timeout or connection error, default `3`. Every attempt reuses the delivery id, so OpenMausBot returns the run it already started instead of starting a second one. |
| `LARK_USER_MAX_INFLIGHT` | no | Turns one user may have running on one bot at once, default `1`; `0` turns the per-user line off. |
| `LARK_USER_MAX_QUEUED` | no | Turns of one user that may wait behind the running ones, default `3`. One more is refused with a notice. |
| `LARK_USER_QUEUE_TIMEOUT` | no | Seconds a waiting turn waits before the user is asked to resend, default `300`. |
| `LARK_RATE_LIMIT_PER_MINUTE` | no | Messages per user per minute per bot, default `10`. |
| `LARK_BOT_MAX_INFLIGHT` | no | Turns handed to one OpenMausBot bot at once, default `5`. Re-read every 10 min from OpenMausBot's `threads.maxConcurrentPerBot` when that is set, so the two stay equal. `0` turns the per-bot line off. |
| `LARK_BOT_MAX_QUEUED` | no | Turns that may wait for a bot slot, default `20`. One more gets "Hệ thống đang quá tải". |
| `LARK_BOT_QUEUE_TIMEOUT` | no | Seconds a turn waits for a bot slot before the user is asked to resend, default `300`. |
| `LARK_HANDLER_THREADS` | no | Worker threads per Lark app, default `32`. They run the checks before a turn starts (identity lookup, Staff gate, card dispatch); the turn itself then runs on its own thread. |
| `LARK_RUNTIME_BOTS` | no | Bots answered by the agent runtime instead of OpenMausBot, as JSON `{"<bot name>": "<mission id>"}`, e.g. `{"Lark_Assistant":"lark_assistant"}`. Needs `PLATFORM_BASE_URL` (`http://api:8000` when both compose stacks run on one host) and `PLATFORM_API_KEY`. The frame sends the message, the sender's name and this chat's history to `POST /chat` and delivers the answer; lines, history, `/reset`, bot-to-bot calls and the conversation log work as for OpenMausBot. When the runtime is down the user gets a notice, never an OpenMausBot answer. Rich-text messages (bold, lists, pictures with text) are read, and a type the bot cannot read (voice, video, ...) gets a one-line notice in 1-1 chats. With `LARK_FILE_INTAKE=1` the default app also takes files and pictures sent 1-1 once its default bot is listed here; pictures and PDFs up to 5 MB go to the model directly. Empty (default) = every bot on OpenMausBot. |
| `LARK_OPENMAUSBOT_ROUTES` | no | JSON routing rules for the default Lark bot, default `{"default":"Lark_Assistant","routes":[]}` (each Lark bot maps 1:1 to one MausBot bot). Optional rules may match `chat_id` or `sender` (or a `prefix`); first match wins. |
| `USER_SERVICE_URL` / `USER_SERVICE_API_KEY` | no | Identity enrichment via user_service by-identity (union first, then open_id). Empty or unreachable = empty identity, forwarding continues (fail-open). |
| `LARK_USER_GATE` | no | Default off (open). `staff` lets into `Agent_CRM` only the people in the CRM **Staff** table (email or Lark account), as answered by user_service (needs `USER_SERVICE_URL`/`USER_SERVICE_API_KEY` and `AWING_BASE_MCP_URL` to feed it). `1` blocks verified unknown/disabled user_service users instead. Both apply to `Agent_CRM` only, fail open when their source is down, and do not dedupe-mark blocked messages. |
| `LARK_PROVISION_EMAIL_DOMAINS` | no | Default `awing.vn`. An unknown sender whose Lark contact email ends with one of these (comma-separated) domains is created in user_service and linked by `union:<union_id>`, so both bots see their name/email from the first message. Empty = off. Ignored while `LARK_USER_GATE=1` (identity gate) is on; still on with `staff`. |
| `LARK_HISTORY_MAX_CHARS` / `LARK_HISTORY_TTL_SECONDS` | no | Per bot+session history in Redis, char cap only (default 7000), sliding TTL (default 86400). `bắt đầu lại` / `/reset` clears one bot's history. |
| `LARK_CONVERSATION_LOG_URL` / `LARK_CONVERSATION_LOG_RETENTION_DAYS` | no | Postgres URL for the durable turn log (`conversation_log.py`); the database is created on first use. The OpenMausBot compose sets it to the `bot_data` database on `user-postgres`; set it empty to turn the log off. Rows older than the retention (default 180 days, `0` = keep) are deleted once a day. With the log on, user feedback is stored in `turn_feedback`: emoji reactions on bot answers (value = Lark `emoji_type`; removal sets `removed_at`), a message starting `Góp ý:` (stored, acknowledged, **not** sent to the bot; tied to the bot message it replies to, else to the sender's latest turn in that chat), CRM choice-button taps and `bắt đầu lại`/`/reset`. Reactions need the events `im.message.reaction.created_v1` / `deleted_v1` subscribed (with the permission Lark asks for) on each app. |
| `LARK_CRM_APP_ID` / `LARK_CRM_APP_SECRET` | no | Second Lark Custom App wired 1:1 to the CRM MausBot bot — users pick that bot in the Lark chat list. Both or neither; partial config disables it with a log error. Empty = single-app behaviour. See deploy doc section 9. |
| `LARK_CRM_BOT_NAME` | no | MausBot bot the CRM app forwards to, default `Agent_CRM`. |
| `LARK_CRM_ALLOWLIST` | conditional | Sender `open_id`s for the CRM app (they differ per Lark app). Required when `LARK_ALLOW_ALL` is off; `LARK_ALLOW_ALL` covers both apps. |
| `LARK_CRM_BOT_OPEN_ID` | no | CRM bot's own open_id override for @bot detection; unset = fetched at startup. |
| `LARK_CRM_VERIFICATION_TOKEN` / `LARK_CRM_ENCRYPT_KEY` | webhook | The CRM app's own webhook verification values. Keep the token distinct from the default app's — it selects the app for card callbacks. |

`LARK_USER_GATE=staff`: user_service is the CRM authorization center. lark-frame copies the Staff table into it (`crm_lookup(kind=staff)` → `PUT /admin/crm/staff`, at start and every 10 min while the CRM app is configured), and right after it the Base permission roles (`crm_lookup(kind=roles)` → `PUT /admin/crm/roles`; the CRM app needs `base:role:read`; one failing does not stop the other) and asks it who is in (`GET /authz/crm/subject`, cached 1 min); awing-base asks it whose data a person may see (services/user_service/README.md, "CRM authorization"). A blocked sender gets one line, plus the "Gửi yêu cầu cấp quyền" button when `LARK_ACCESS_REQUEST=1`; that button and the admin's answer pass the gate. "Đã thêm xong" syncs Staff now and asks again: the requester is told only once they are in it, otherwise the admin sees "chưa thấy … trong bảng Staff" and can tap again. CRM admins and ops-alert recipients = the env lists plus user_service permissions `crm_admin` / `ops_alert` (see services/user_service/README.md).

With `LARK_CRM_SCOPE=1` (turn it on together with `AWING_AUTHZ_ENFORCE=1` on awing-base, once the Base roles have members), for each Agent_CRM turn (messages and card actions; not bot-to-bot turns) the frame also adds the person's data scope after the identity line: "Phạm vi dữ liệu CRM của bạn: …", the `summary` of `GET /authz/crm/scope` (cached 1 min): the person's roles on the CRM Base and what each table lets them read / edit. Agent_CRM uses it to refuse over-scope questions; awing-base enforces the same role rules in its tools. When user_service does not answer, the line is left out and the turn goes on.

user_service is optional. When it is not configured, down, or has no record for the sender, the identity line ("Người dùng hiện tại: name (email)") is built from the Lark contact directory instead, for every sender. For Agent_CRM the line also carries the signed code of `CRM_REQUESTER_KEY`; without an email there is no code, and awing-base then refuses the CRM call. `LARK_USER_GATE=1` blocks unknown/disabled user_service accounts; `staff` asks user_service whether the sender is in the Staff copy.

### How turns wait (capacity)

The frame controls how many turns reach OpenMausBot, so a busy bot makes people wait in line rather than fail. Every hand-off goes through `forward_to_openmausbot`, which covers messages and card actions. A turn passes these checks in order:

| Step | Limit | When it is full |
| --- | --- | --- |
| Lark SDK chat queue (WS mode) | One handler at a time per chat. A handler only runs the checks below and starts the turn on its own thread, so it returns within a few seconds. | The next event in that chat waits for that handler. |
| Handler threads | `LARK_HANDLER_THREADS` (32) per Lark app, for those checks (identity lookup, Staff gate). Waiting turns do not hold them. | The Lark SDK waits for a free thread. |
| Rate limit | `LARK_RATE_LIMIT_PER_MINUTE` (10) per user per bot. | The turn is dropped. The user gets a notice the first time in each window. |
| Per-user line | `LARK_USER_MAX_INFLIGHT` (1) running and `LARK_USER_MAX_QUEUED` (3) waiting per user per bot. Bot-to-bot (peer) turns skip it. | Waiting: "Mình đang trả lời câu trước của bạn…". Line full: refused. After `LARK_USER_QUEUE_TIMEOUT`: the user is asked to resend. |
| Per-bot line | `LARK_BOT_MAX_INFLIGHT` (5) running and `LARK_BOT_MAX_QUEUED` (20) waiting per OpenMausBot bot. | Waiting: "Bot đang bận, câu của bạn đang đứng thứ N…", unless the user already got the per-user notice; peers get no notice. Line full: "Hệ thống đang quá tải…". After `LARK_BOT_QUEUE_TIMEOUT`: the user is asked to resend. |
| Hand-off | `OPENMAUSBOT_DELIVER_TIMEOUT` (30 s) × `OPENMAUSBOT_DELIVER_ATTEMPTS` (3). | The frame retries with the same delivery id. OpenMausBot dedupes on that id, so a slow accept never starts a second run. The "OpenMausBot chưa trả lời được" notice appears only after the last attempt fails. |

Both lines are FIFO and release their slot when the turn ends, including on error.

The per-bot limit should equal OpenMausBot's own thread limit, `threads.maxConcurrentPerBot`. The frame reads that value from `GET /api/config` at startup and every 10 minutes after that. If the value is unset or cannot be read, the frame keeps its current limit.

A turn refused at either line is written to the conversation log with status `queue_full`, `queue_timeout`, `bot_queue_full` or `bot_queue_timeout`. The frame log shows the same events as `decision=user_queue_*`, `bot_queue_*` and `openmausbot_deliver_retry`.

### UX features (all default off)

| Var | Effect |
| --- | --- |
| `LARK_RICH_REPLIES=1` | Markdown answers go out as Card 2.0: bold/lists render, GFM tables become card tables, a fenced `chart` block (`type: bar\|line\|pie`, `title: …`, then `label \| value` or `label \| series \| value` lines) becomes a chart, or a table when a line does not fit; long answers split over several cards. Off: plain text, split at ~3800 chars (never cut). |
| `LARK_TYPING_REACTION=OnIt` | Emoji on the user's message while the bot works, removed when it answers. Needs the reaction scope on each app. |
| `LARK_FRIENDLY_ERRORS=1` + `LARK_OPS_ALERT_EMAILS` | Runtime failures ("This run didn't finish…", no output, deliver error, awing-base down) become one Vietnamese line for the user and a DM to the admins (one per kind per 15 min). |
| `LARK_FILE_INTAKE=1` | Files and pictures sent 1-1 are saved to the shared input volume (`LARK_FILE_INTAKE_DIR`, default `/input`; up to `LARK_FILE_INTAKE_MAX_BYTES`, default 20 MB) and the bot is told about them. |
| `LARK_BOT_DIALOG=1` | Experiment: the two bots @-call each other in a group with `[[HOI_BOT: …]]`, at most `LARK_BOT_DIALOG_MAX_TURNS` (6) turns. |
| `LARK_WELCOME=1` | Bots on the agent runtime, WebSocket transport: a greeting when someone opens an empty 1-1 chat and when the bot joins a group. Needs the events `im.chat.access_event.bot_p2p_chat_entered_v1` and `im.chat.member.bot.added_v1`. |
| `LARK_RESEARCH_MISSION` | Bots on the agent runtime: mission id (`lark_research`) that turns on web research. The bot agrees on a topic, answers `[[NGHIEN_CUU: topic]]`, and the frame runs the mission through `POST /executions`, waits, and sends a summary plus a Lark Doc of the asker's (`FILES_MCP_SERVER_URL` + `FILE_LINK_MCP_TOKEN`), or the whole report when there is no Doc. One research per person at a time; running ones survive a frame restart (Redis). Needs the `worker`. Empty (default) = off. |
| `LARK_FOLLOW_UPS=1` | Bots on the agent runtime, 1-1 chats: `[[GOI_Y: A \| B]]` -> up to three Lark follow-up bubbles; a tap sends the text as the user. Such an answer is a plain reply, not a thread reply, because Lark only takes bubbles under the latest message. |
| `LARK_SCHEDULE_CHATS` | JSON `{"<label>": "oc_<chat id>"}`. Results of the CRM bot's own OpenMausBot schedules are posted by the CRM app in the chat whose label starts the schedule's name (`[sale] …`). A labelled run that fails, is missed or cannot be posted is reported to the CRM admins in private; "nothing new" is only logged. Also turns on `/calendar_bot` (a card with the schedules; CRM admins get run now / pause / resume). A person who replies under such a post gets it as context. |
| `LARK_CRM_BUTTONS=1` | `[[NUT: A \| B]]` at the end of an answer -> one-tap buttons; only the person the bot answered may tap, once per card; the card shows "Đã chọn: X", the bot receives `[Bấm nút] X` with the text of that card. Needs card callbacks on the CRM app. |
| `LARK_ACCESS_REQUEST=1` + `LARK_CRM_ADMIN_EMAILS` (+ `LARK_CRM_STAFF_URL`) | `[[XIN_QUYEN]]` -> "Gửi yêu cầu cấp quyền"; admins get the requester's name/email with "Mở bảng Staff" (link), "Đã thêm xong" and "Từ chối". The admin adds the Staff row on Lark Base (no write tool), then "Đã thêm xong" syncs Staff into user_service and checks the row exists and tells the requester. |
| `AWING_BASE_MCP_URL` | Reads the Staff table to sync into user_service; also adds `awing_base` (true/false, checked once a minute) to `/healthz`. Compose default `http://host.docker.internal:8008/mcp`. |
| `AWING_BASE_MCP_TOKEN` | Key for awing-base (JWT with scope `service`): the Staff / role sync and the health check send it. |
| `CRM_REQUESTER_KEY` | Signs who is asking for the tools of Agent_CRM (`requester_token.py`), at least 32 characters, same value as `AWING_REQUESTER_KEY` on awing-base. Empty = the bot only gets the email. `CRM_REQUESTER_TTL_SECONDS` (1800) = how long a code is valid. |

Without a flag the directive is removed and replaced by text, so a soul that emits it never leaks `[[…]]`. Bot open_ids that fail at startup are retried every 60 s.

Proactive reminders live in `services/crm_notifier` (own compose profile `crm-notifier`, `CRM_NOTIFY_ENABLED=1`, dry-run by default).

With the manifest form, the frame selects a bot by name and posts to that
bot's webhook. Bot names must match `name` in OpenMausBot's `/data/bots.json`;
`OMB_WEBHOOK_BOTS` in the compose lists the bots whose webhooks are created.

## Health

- `GET /healthz` — liveness: `{"status": "ok", "transport": ..., "uptime_seconds": N, "apps": {"default": {"connected": ..., "fixed_bot": ..., "last_event_age_seconds": ...}, "crm": {...}}}`. Per Lark app: WS liveness (`null` = unknown yet / webhook mode) and seconds since its last inbound event. Status stays `ok` when one app is down — the other keeps serving. `"bot_queue": {"limit": 5, "bots": {"Agent_CRM": {"running": 2, "waiting": 0}}}` shows the per-bot line: the current limit and, per bot that has had a turn, how many are running and waiting.
- `GET /readyz` — 200 only when the platform's `GET /health` answers.
- In `websocket` mode the two endpoints run on a separate health-only server (`FRAME_HEALTH_PORT`, default `8003`), started before the WS connects — so `/healthz` answers even while the WS is down/reconnecting. It serves no POST routes (`/lark/events` is 404 there).

## Files

| File | What |
| --- | --- |
| `routing.py` | Pure routing logic (no I/O): allowlist, @bot, rate limit, session id, seen-set, and `UserTurnGate`, the FIFO line used for both the per-user and the per-bot limit. Shared by both transports. |
| `openmausbot.py` | Hand-off to OpenMausBot: webhook delivery over the Unix socket, with retries that reuse the delivery id; polling for run output; reading `threads.maxConcurrentPerBot`. |
| `platform.py` | Outbound HTTP (urllib): `/chat`, `/router/route`, `/executions`, user sync, platform health, the frame's own Lark sends, bot identity. |
| `webhook.py` | `ThreadingHTTPServer` + per-app verification (SHA256, `app_id`, token, AES decrypt) + card dispatch; app identity threaded through routing/identity/history/reply. |
| `channel.py` | WS mode via `lark_oapi.channel.FeishuChannel`, one supervised connection per Lark app (default + optional CRM app), each on its own event loop with its own handler pool (`LARK_HANDLER_THREADS`). |
| `conversation_log.py` | Durable turn log in Postgres: `conversation_turns` (one row per forwarded turn: bot, app, event, status, chat/thread ids, user open_id/email/name, question, raw answer with directives, run_id, latency, the bot's reply message_ids), `bot_messages` (bot's Lark message_id → turn) and `turn_feedback` (reaction / comment / button / reset). One writer thread; a write failure only logs and never delays a reply. |
| `reply_delivery.py` / `lark_cards.py` | How an answer reaches Lark: cards, tables, charts, buttons, friendly errors, typing reaction; parsing of the `[[…]]` directives. |
| `chat_welcome.py` | Runtime bots: greeting, follow-up bubbles, rich-text messages, notice for unreadable types. |
| `deep_research.py` | Runtime bots: starts the research mission, waits, delivers the report. |
| `bot_schedule.py` | CRM bot: polls finished schedule runs of OpenMausBot, posts them in Lark groups, reports the ones that gave nothing. |
| `schedule_admin.py` | CRM bot: the `/calendar_bot` card, its admin buttons, and the alerts to CRM admins. |
| `crm_actions.py` | Card buttons: CRM choices, access request and the admin's answer. |
| `bot_dialog.py` | Bot-to-bot calls in a group. |
| `requester_token.py` | CRM bot: signs who is asking, and removes the code from answers. |
| `mcp_client.py` | Small MCP client for awing-base and the file service. |
| `log_redaction.py` | Masks credentials in logged URLs. |
| `mausbot_context.py` | Identity lookup (user_service, cached, fail-open) + per bot+session history (Redis, char cap). |
| `__main__.py` | Env → config → transport switch. |

## Notices the frame writes itself

- The refusal (sender not allowed, 1 per hour per user).
- The rate-limit notice (first drop in a window).
- The platform-down notice (first in 5 minutes per user).
- The line notices: waiting, line full, wait timed out (see "How turns wait").
- Greetings, unreadable-type notices, research progress and access-request cards, when
  their flag is on.

Everything else it sends is the bot's own answer. On the platform-mission path the
worker can also send a failure notice, when the mission sets
`notifications.lark_failure_notice`.
