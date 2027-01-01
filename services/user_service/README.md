# User service

User accounts, login (JWT), Lark identities, bot permissions and CRM
authorization. Same repo, fully self-contained: it never imports the platform
app (`app/`), and the platform never imports it, so it can deploy and change its
schema on its own.

## Contract with the platform

- **Database:** same Postgres server, own database `user_service`, own tables and
  own Alembic chain.
- **JWT secret:** the same `JWT_SECRET` in both. This service signs HS256 tokens,
  the platform verifies them. Empty secret = login returns 503 and the platform
  ignores Bearer tokens.
- **Token payload:** `sub`, `email`, `role`, `iat`, `exp`. The platform reads `sub`
  (owner of the run) and `role`.
- **Service key:** `USER_SERVICE_API_KEY`, sent as `X-Service-Key` by the platform
  API, lark-frame, crm-notifier, the file service and awing-base.

How a user reaches an agent: `POST /auth/login` here, then `POST /executions` on the
platform with `Authorization: Bearer <token>`.

- The run gets `user_id` from `sub`. The user sees only their own runs; another
  user's run answers 404. An invalid Bearer token is a 401 and never falls through
  to the API key.
- A non-admin may run only missions with `security.user_runnable: true` in their
  harness; others answer 404.
- Calls with `X-API-Key` see every run and may leave `user_id` empty. `POST /chat`
  takes the API key only.

## Run locally

```bash
pip install -r services/user_service/requirements.txt
# Database: own DB on the shared Postgres server (see below).
# JWT_SECRET must match the platform API's JWT_SECRET.
uvicorn services.user_service.main:app --host 0.0.0.0 --port 8001
```

Or with Docker: `docker compose up -d --build user-service` (the
`user-service` container in docker-compose.yml).

## Database

Own database `user_service` on the shared Postgres server — never the
platform's `agentic_runtime` database. On a fresh compose volume the
`docker/postgres/01-create-user-service-db.sql` init script creates it;
on an existing volume (or local Postgres) create it once yourself:

```bash
createdb user_service
```

Migrations (own chain, own version table
`alembic_version_user_service`):

```bash
make migrate-users        # alembic upgrade head, from services/user_service
```

## First admin

```bash
cp .env.user-service.example .env.user-service   # set ADMIN_EMAIL, ADMIN_PASSWORD
make seed-admin
```

Idempotent: re-running promotes the user to admin if the email already
exists, and refuses to run without both values.

## API

| Method | Path | Auth | Description |
| --- | --- | --- | --- |
| POST | `/auth/register` | — | `{email, password}` → 201 user (open registration) |
| POST | `/auth/login` | — | `{email, password}` → `{access_token, token_type, expires_in}` |
| GET | `/auth/me` | Bearer | Current user |
| GET | `/admin/users` | Bearer + admin | List users |
| PATCH | `/admin/users/{id}` | Bearer + admin | `{is_active: bool}` (an admin cannot disable themself) |
| POST | `/admin/users` | Service key | Create a user with one linked identity |
| GET | `/admin/users/by-identity` | Service key | Find a user by `provider` + `external_id`; also returns `permissions` |
| POST | `/admin/users/{id}/identities` | Service key | Link one more identity: 201 new, 200 already linked, 409 belongs to another user |
| GET, PATCH | `/admin/users/{id}/profile` | Service key | Display name and contact email |
| POST | `/admin/lark/tasklist-memberships` | Service key | Lark tasklist memberships |
| GET | `/admin/permissions`, `/admin/permissions/{p}` | Service key | Bot permissions (below) |
| PUT, DELETE | `/admin/permissions/{p}/{email}` | Service key | Grant, revoke |
| GET, PUT | `/admin/crm/staff`, `/admin/crm/roles` | Service key | Copies of the CRM Staff table and Base roles (below) |
| GET | `/authz/crm/subject`, `/authz/crm/scope` | Service key | Who the person is; what data they may see |
| POST | `/authz/crm/check` | Service key | One CRM decision (below) |
| GET | `/health` | — | `{"status": "ok"}` |

Tokens last 24h by default (`JWT_EXPIRE_HOURS`).

Rate limits (`rate_limit.py`, Redis db 2): login 5/min per email + IP, checked before
the password so a 429 does not reveal whether the email exists; register 5/min per
IP. Redis down = no limit (logged).

Not provided: refresh tokens, password reset, email verification, OAuth login,
per-user cost caps, CORS. `user_id` marks who owns a run; it is not a tenant
boundary.

## Lark users

A Lark `open_id` differs per app, `union_id` is the same across the apps of one
tenant. So a sender is looked up by union first, then by `open_id`, and the identity
that was missing is linked to the user that was found. Two accounts are never merged
(409). The union identity is stored as provider `lark`, external_id
`union:<union_id>`.

- `POST /lark/users/sync` on the platform (`app/routers/lark.py`) does this for the
  platform path and creates an unknown sender as `lark-<open_id>@lark.local` with an
  unusable password.
- lark-frame looks senders up itself for the bots it serves
  (`services/lark_frame/mausbot_context.py`).

## Bot permissions

`user_permissions` is the one place that says who may do what with the Lark bots.
lark-frame and crm-notifier read it (cached 5 min); their env lists
(`LARK_CRM_ADMIN_EMAILS`, `LARK_OPS_ALERT_EMAILS`, `CRM_NOTIFY_*`) remain a fallback
when this service is down.

| Permission | Meaning |
| --- | --- |
| `crm_admin` | Gets "request access" cards for Agent_CRM; CRM bot admin |
| `ops_alert` | Gets bot incident alerts (`LARK_FRIENDLY_ERRORS`) |
| `crm_notify` | Gets crm-notifier reminders when `CRM_NOTIFY_RECIPIENTS` is empty |

Who may use Agent_CRM is **not** a permission here: it is the CRM **Staff** table
(see "CRM authorization" below).

## CRM authorization

This service is the one place that decides who may use Agent_CRM and whose CRM
data a person may see or edit. The rules live in `crm_authz.py` only.

- **Source:** the Staff table on Lark Base. lark-frame reads it through awing-base
  (`crm_lookup(kind=staff)`) at start and every 10 minutes, and replaces the copy
  here with `PUT /admin/crm/staff` (tables `crm_staff`, `crm_staff_leaders`).
  An empty list is refused (409) while rows are stored.
- **Base permission roles** (tables `crm_roles`, `crm_role_members`):
  the advanced-permission roles set on the CRM Base are the source of the CRM data
  rules. lark-frame copies them with the Staff table (`crm_lookup(kind=roles)` →
  `PUT /admin/crm/roles`): each role's rules as Lark returns them (JSON) and its
  members (person, chat, department, …). System roles take the Base collaborators
  (`edit` → Editor, `view` → Reader); `full_access` collaborators are the role
  `full_access`. An empty list is refused (409); roles missing from a read that
  reported `errors` are kept. `GET /admin/crm/roles` lists them.
- **Data rules** (`GET /authz/crm/scope?email=&open_id=`, `crm_role_rules.py`): the
  roles naming the person (directly; chats and departments are not expanded),
  merged per Lark table: `tables` (rules of listed tables) and `defaults` (system
  roles: Editor edits, Reader reads, `full_access` manages every unlisted table).
  Each rule keeps Lark's meaning: `perm`, `read_all` / `read` (filter groups),
  `edit_all` / `edit`, `ops` (add / delete), `field_mode` / `fields`, `views`;
  a person-column filter without values is marked `me`. `me` carries the person's
  open_id, email and names (Staff and Lark names, for lookups showing a name).
  Several roles = union. No role = no data. Also Vietnamese texts: `summary` (the
  bot's "Phạm vi dữ liệu CRM" line), `read_denied`, `write_denied`, `blocked`.
  awing-base applies the rules to rows on the Agent_CRM server
  (`AWING_AUTHZ_ENFORCE=1`); nobody gets more through the bot than Lark Base gives.
- **Checks** (`POST /authz/crm/check`, `action`), from the Staff copy:
  - `use_bot`: the person is in Staff (lark-frame door gate).
  - `access_person`: own data; or the requester is a BU Leader and the owner is in
    the same `Dept` or lists that leader in `CRM · Leader BU`.
  - `dept_summary`: a BU Leader, for their own `Dept`.
  The last two serve the activity tools only where the role rules are not enforced.
  `reason` is a Vietnamese sentence the bot shows as is.
- **Callers:** lark-frame (`GET /authz/crm/subject`, door gate
  `LARK_USER_GATE=staff`, "Đã thêm xong") lets people through when this service
  does not answer, and puts `summary` into each Agent_CRM turn. awing-base
  (`AWING_USER_SERVICE_URL` / `AWING_USER_SERVICE_API_KEY`) asks `scope` and refuses
  everything when it gets no answer. Who the requester is comes from a code that
  lark-frame signs, not from the model (`docs/openmausbot-lark-deploy.md`, section 13).

Manage (inside the container):

```bash
docker exec agentic_runtime-user-service-1 python -m services.user_service.manage list
docker exec agentic_runtime-user-service-1 python -m services.user_service.manage grant a@awing.vn crm_admin ops_alert
docker exec agentic_runtime-user-service-1 python -m services.user_service.manage revoke a@awing.vn ops_alert
docker exec agentic_runtime-user-service-1 python -m services.user_service.manage staff
docker exec agentic_runtime-user-service-1 python -m services.user_service.manage check leader@awing.vn member@awing.vn
docker exec agentic_runtime-user-service-1 python -m services.user_service.manage scope member@awing.vn   # rules per table
docker exec agentic_runtime-user-service-1 python -m services.user_service.manage roles [member@awing.vn]
```

The bot sees a person's permissions in its "Người dùng hiện tại" line.

## Tests

`pytest services/user_service/tests` (SQLite, no Postgres needed).
