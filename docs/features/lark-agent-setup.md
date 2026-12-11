# Cài đặt Agent Lark (`agent_lark_me`)

## Mục đích

Tài liệu này hướng dẫn cài đặt agent Lark từ đầu tới khi chạy được:
tạo app Lark, cấu hình scope, chạy các service bằng compose, seed,
và kiểm tra live. Đọc kèm [lark-agent.md](lark-agent.md) (tính năng),
[mcp-integration.md](mcp-integration.md) (tool đọc qua MCP) và
[lark-agent-harness.md](lark-agent-harness.md) (harness vận hành agent).

Quy ước: mọi lệnh chạy từ thư mục gốc của repo `agentic_runtime`
(nhánh `mcp-lark` cho agent Lark). `.env` và các file
`.env.<service>` là file local, không commit.

## 1. Kiến trúc triển khai

Bảng dưới đối chiếu với `docker-compose.yml` ở nhánh `mcp-lark`
(remote, đã gồm PR #21). Lưu ý: `docker-compose.yml` **local vẫn
chưa có** 3 service `rag-mcp-server` / `rag-worker` / `rag-beat`
(pre-PR-21) — đừng ngạc nhiên khi `docker compose config` local
không thấy chúng; pull nhánh mới nhất trước khi chạy stack RAG.

| Service (compose) | Vai trò | Cổng / địa chỉ |
|---|---|---|
| `postgres` | DB chính (`agentic_runtime`) + user service (`user_service`) + RAG service (`rag_service`, xem `docker/postgres/02-create-rag-db.sql`) | 5432 |
| `redis` | Broker Celery platform (DB 0/1) + user-service rate limit (DB 2) + Celery RAG service (DB 3/4) | 6379 |
| `qdrant` | Vector store — chỉ rag service đọc trực tiếp | 6333 |
| `neo4j` | Knowledge graph — chỉ rag service đọc trực tiếp | 7474 / 7687 (bolt) |
| `minio` | Object store (artifact + documents bucket) | 9000 / 9001 (console) |
| `minio-setup` | One-shot: tạo bucket lúc stack lên | — |
| `opensandbox-server` | Sandbox server cho worker sinh file | 8080 |
| `api` | API platform (`POST /executions`, router nhanh) | 8000 |
| `user-service` | Tài khoản/JWT + membership sync (option A) — `services/user_service/Dockerfile` | 8001 |
| `worker` | Worker chung, queue `celery` (mọi mission khác) | — |
| `worker-lark` | Worker chạy mission `agent_lark_me_mission` (queue `lark`) | — |
| `mcp-tools` | Server MCP chính thức của Lark (`@larksuiteoapi/lark-mcp@0.5.1`), tenant token | host 3003 → container 3000 |
| `rag-mcp-server` | RAG service: REST + MCP (`/mcp`) — retrieval (Qdrant + Neo4j), document store, ingest, projection drain; `services/rag_mcp_server/Dockerfile` | 8002 |
| `rag-worker` | Celery worker của rag service (batch ingest) | — |
| `rag-beat` | Celery beat của rag service (ingest định kỳ + projection drain) | — |
| `beat` | Beat platform: chạy lịch loop (nhắc task, đồng bộ membership) | — |
| `seed` | One-shot, profile `setup`: `python -m seeds.seed_demo_data` | — |
| `lark-frame` | Nhận tin Lark qua WebSocket, gọi API — **chỉ trong `docker-compose.dev.yml`**, không có trong compose chính; health port 8003 | 8003 (dev compose) |

Luồng tin: Lark (WebSocket) → `lark-frame` → `POST /executions`
(API, `X-API-Key`) → Celery `run_execution` → `worker-lark` →
mission graph → tool (in-process / MCP) → trả lời trong thread.

`worker-lark` gọi MCP server qua địa chỉ nội bộ
`http://mcp-tools:3000/mcp` (`LARK_MCP_SERVER_URL` trong compose);
`lark-frame` gọi API qua `http://host.docker.internal:8000`
(`PLATFORM_BASE_URL`). Frame và worker **không** dùng `localhost`
cho nhau trong compose.

### 1.1. Sơ đồ stack Lark (cổng + luồng gọi)

```text
Lark (WebSocket, im.message.receive_v1)
  │
  ▼
lark-frame :8003 (dev compose) ── POST /executions (X-API-Key) ──▶ api :8000
                                                                      │ Celery, redis :6379/0
                                                                      ▼
                                                              worker-lark (queue lark)
                                                                │
                      RAG: worker KHÔNG đọc Qdrant/Neo4j trực tiếp (PR #21 hard-cut)
                                                                │
                ┌───────────────────┼───────────────────┬───────────────┐
                ▼                   ▼                   ▼               ▼
   rag-mcp-server :8002   mcp-tools :3003        user-service   opensandbox-server
   /mcp (streamable_http) (host) → :3000/mcp     :8001          :8080
   RAG_MCP_SERVER_URL     LARK_MCP_SERVER_URL    USER_SERVICE_  SANDBOX_DOMAIN
   - pre-retrieval hook   7 tool đọc Lark        URL            (sandbox worker)
     (rag_hybrid_search /  (lark_tasks,          membership
     rag_vector_search)    lark_messaging,       sync (A)
   - tool search_worker_   lark_base)
     documents (worker_rag)
                │
                ▼
   rag-mcp-server đọc trực tiếp: qdrant :6333 (collection
   lark_worker_documents) · neo4j :7687 (bolt) · postgres
   (DB rag_service) · minio :9000 (documents) · redis db 3/4
   (rag-worker / rag-beat: batch ingest + projection drain)

   worker-lark còn dùng chung: postgres :5432 · redis :6379/0-1 ·
   minio :9000 (upload file worker, link presigned 24h)
```

Nguồn cho sơ đồ: `docker-compose.yml` remote `mcp-lark`
(cổng + `depends_on` + env `RAG_MCP_SERVER_URL` /
`LARK_MCP_SERVER_URL` / `USER_SERVICE_URL` / `SANDBOX_DOMAIN` của
`worker-lark` và `api`), `services/rag_mcp_server/mcp/server.py`
(5 tool MCP: `rag_hybrid_search`, `rag_vector_search`,
`search_worker_documents`, `rag_ingest_batch`, `rag_project_drain`),
`runtime/hooks/builtin.py` (hook pre-retrieval gọi
`runtime/rag_mcp_client.py`) và `runtime/mission_graph.py`
(worker có thêm capability `worker_rag`).

## 2. Console Lark — app agent

App agent là app riêng, **không phải** app kết nối của Muse.

- App ID: `cli_ab83a3e21b389e25`. Bot open_id: `ou_e7db7444869d04366eb6f4388e111f72`
  (frame tự lấy qua `bot/v3/info` lúc khởi động; `LARK_BOT_OPEN_ID`
  có thể để trống).
- Bật **Bot capability**; bật event **`im.message.receive_v1`**
  (Messenger → Receive messages). Chế độ WebSocket
  (`LARK_TRANSPORT=websocket`) nên **không** cần Event Request URL,
  Verification Token, Encrypt Key hay Card callback URL — chỉ dùng cho
  webhook.
- Sau mỗi lần đổi scope: tạo version mới → **Publish**. Bản test có
  hiệu lực ngay; bản release cần tenant admin duyệt.

### 2.1. Scope cần có (13 + Base)

| Scope | Dùng cho | Lỗi khi thiếu |
|---|---|---|
| `im:message:send_as_bot` | Gửi tin/card với tư cách bot | Bot không gửi được tin nào |
| `im:message.p2p_msg:readonly` | Nhận DM gửi tới bot | Bot không nhận được DM |
| `im:message` | Scope bao trùm đọc + gửi DM và group | Tin group có thể bị chặn |
| `im:message:readonly` | `lark_get_history` (đọc lịch sử chat) | Flow resolve không tóm tắt được lịch sử |
| `im:message.group_at_msg:readonly` | Nhận event @mention bot trong group | Bot không nhận tin group |
| `im:chat` | `lark_get_group`, `lark_update_group` | Không đọc/đổi tên group |
| `im:chat:create` | `lark_create_group` (flow alert) | Không tạo được group sự cố |
| `im:chat.members:write_only` | `lark_add_members` (flow alert) | Tạo group nhưng không thêm được ai |
| `task:tasklist:read` | `lark_list_tasklists`, `lark_list_tasklist_tasks` | Đọc task lỗi `99991679` |
| `task:task:read` | `lark_get_task` (chi tiết 1 task) | Không đọc được nội dung task |
| `im:resource` | `lark_upload_image` | Không gửi được ảnh |
| `im:message.group_msg` | Đọc lịch sử group (`lark_get_history` trong group) — **sensitive scope**, có thể cần tenant admin duyệt khi publish | Không đọc được lịch sử group |
| `calendar:calendar.free_busy:read` | `lark_calendar_freebusy` | Calendar-query lỗi `99991672` |
| Scope Base (thêm 2026-12-02, tên chính xác cần đối chiếu trong console — nhiều khả năng `bitable:app:readonly`) | `lark_list_base_tables`, `lark_search_base_records` (capability `lark_base`) | Đọc Base lỗi `99991679` |

**Đã xác minh live 2026-12-02:** đọc tasklist (không còn `99991679`),
đọc lịch free/busy (không còn `99991672`), đọc Base CRM 0.5 TEST
(18 bảng). Riêng `task:task:read` (chi tiết task) chưa có lần gọi
live nào — lần đầu agent gọi `lark_get_task` sẽ là bằng chứng.

**Không cần:** `task:task:write`, `task:tasklist:write` (agent chỉ
đọc task), bất kỳ scope `contact:*` nào (code không gọi endpoint
contact), `im:chat.members:read` (không có tool đọc thành viên).

### 2.2. Chia sẻ dữ liệu với bot (ngoài console)

Chỉ thêm scope là **chưa đủ** — phải chia sẻ dữ liệu với bot trong
chính app Lark:

- **Tasklist:** mở từng tasklist cần nhắc trong app Lark Tasks →
  Share → thêm bot của app `cli_ab83a3e21b389e25` làm collaborator.
  Tasklist chưa share thì agent thấy `count: 0` (kèm `visibility_note`).
- **Base:** mở Base → Share → thêm bot làm collaborator. Agent chỉ
  đọc được Base khi biết `app_token` (lấy từ URL `/base/<app_token>`).
  **Lark không có API liệt kê tất cả Base** — `GET /bitable/v1/apps`
  trả 404, server MCP chính thức cũng không có tool list Base. Muốn
  kiểm tra bot thấy Base nào, gọi `bitable.v1.app.get` /
  `bitable.v1.appTable.list` với đúng `app_token` đó.

## 3. Biến môi trường (`.env` chung + `.env.<service>`)

Env tách theo service: `.env` là file chung (biến dùng chung); biến
chỉ một service đọc nằm trong file riêng của nó. Tạo cả hai:

```bash
cp .env.example .env
cp .env.seed.example .env.seed                 # model riêng lúc seed (WORKER_LLM_MODEL, ADMIN_LLM_MODEL)
cp .env.worker.example .env.worker             # INGEST_* (worker sinh file dùng MinIO)
cp .env.worker-lark.example .env.worker-lark   # comment-only, không có biến riêng
cp .env.mcp-tools.example .env.mcp-tools       # comment-only
```

Các biến bắt buộc cho agent Lark (file chung `.env`, trừ chỗ ghi rõ):

```bash
# App Lark (agent) — secret KHÔNG commit, KHÔNG gửi qua chat.
# LARK_APP_SECRET đặt trong .env (nguồn duy nhất của Docker secret);
# compose blank nó khỏi env mọi service, các service đọc qua
# /run/secrets/lark_app_secret (LARK_APP_SECRET_FILE) — không bao giờ
# viết plain vào file .env.<service> nào.
LARK_APP_ID=cli_ab83a3e21b389e25
LARK_APP_SECRET=<app-secret>
LARK_TRANSPORT=websocket
LARK_ALLOWLIST=ou_5edaa016c1177a86ef2e39425573c594   # open_id người được phục vụ
# LARK_BOT_OPEN_ID=ou_e7db7444869d04366eb6f4388e111f72  # để trống cũng được (frame tự fetch)

# LLM — 2 đường (xem docs/anthropic-direct.md):
# - Agent Lark (lark_me/worker): Claude trực tiếp qua Anthropic API.
LLM_MODEL=claude-haiku-5-5
ANTHROPIC_API_KEY=<anthropic-console-key>
# - Provider global cho admin_bot/embedding/router (mặc định litellm
#   theo .env.example; trên máy này LLM_PROVIDER=cloudflare).
LLM_PROVIDER=cloudflare
LLM_ENABLE_THINKING=false
CLOUDFLARE_ACCOUNT_ID=37dbf93de9a945e85dedeca4334f216c
CLOUDFLARE_API_TOKEN=<workers-ai-token>

# .env.seed — model riêng chỉ seed đọc (seed pin vào AgentVersion):
WORKER_LLM_MODEL=claude-haiku-5-5
ADMIN_LLM_MODEL=@cf/google/gemma-4-26b-a4b-it

# MCP — server Lark chính thức; map tool → capability (xem §4)
LARK_MCP_SERVER_URL=http://mcp-tools:3000/mcp   # trong compose; host chạy tay dùng http://localhost:3003/mcp
LARK_MCP_TRANSPORT=streamable_http
LARK_MCP_TOOL_CAPABILITIES={...}   # .env.example đã có đủ 7 tool (xem §4)
```

`LARK_ALLOWLIST` để trống thì frame từ chối mọi người gửi
(fail fast). `LARK_VERIFICATION_TOKEN` / `LARK_ENCRYPT_KEY` (nằm trong
`.env.lark-frame`, dev-only) chỉ dùng cho chế độ webhook — ở chế độ
WebSocket để trống.

## 4. Tool đọc qua MCP — 7 tool, 3 capability

Server `mcp-tools` phục vụ tool đọc; tool ghi chạy in-process.
`-t` trong cả hai file compose phải liệt kê đủ 7 tool sau
(nếu thiếu, tool đó không được serve — agent không bao giờ thấy nó):

| Server tool (MCP) | Tên agent dùng (`"as"`) | Capability | Đọc/ghi |
|---|---|---|---|
| `task.v2.tasklist.list` | `lark_list_tasklists` | `lark_tasks` | đọc |
| `task.v2.tasklist.tasks` | `lark_list_tasklist_tasks` | `lark_tasks` | đọc |
| `task.v2.task.get` | `lark_get_task` | `lark_tasks` | đọc |
| `im.v1.chat.get` | `lark_get_group` | `lark_messaging` | đọc |
| `im.v1.message.list` | `lark_get_history` | `lark_messaging` | đọc |
| `bitable.v1.appTable.list` | `lark_list_base_tables` | `lark_base` | đọc |
| `bitable.v1.appTableRecord.search` | `lark_search_base_records` | `lark_base` | đọc |

Ánh xạ nằm trong `LARK_MCP_TOOL_CAPABILITIES` (file chung `.env`): mỗi entry có
`capability` + `as` + `read_only: true` + `timeout_seconds` +
`requires_approval: false`. Tool nào không có mapping thì adapter
**từ chối mặc định** (default deny) — không bao giờ tới tay agent.

Lưu ý: `task.v2.task.list` (danh sách task toàn cục) chỉ chạy với
user token nên không tồn tại qua MCP; flow đọc theo từng tasklist.
Server down thì adapter trả danh sách rỗng, run tiếp tục ở chế độ
degraded (fail-open ở bước load) — xem drill ở §7.

## 5. Worker `agent_lark_worker` — prerequisite, seed, ingest đầu tiên

Worker sinh file là subagent của `agent_lark_me` — không có mission
riêng, không mở cho user gọi trực tiếp. Nó chỉ chạy khi `lark_me` giao
việc qua tool `task` (`subagent_type="lark-worker"`). Muốn worker làm
được việc, cần đủ 4 điều kiện sau (thiếu cái nào thì worker báo rõ
lỗi đó, không gửi file giả):

### 5.1. Sandbox đang chạy (worker subagent)

- Server OpenSandbox đang chạy trước (xem
  [sandbox.md](../sandbox.md)).
- `.env` (file chung): `SANDBOX_ENABLED=true` + `SANDBOX_API_KEY` đã set (server
  từ chối khởi động nếu thiếu key). `SANDBOX_ENABLED=false` (mặc định)
  thì worker fallback về in-memory backend — viết được file trong
  state nhưng không `execute` được, nên việc sinh file sẽ fail rõ ràng.
- Worker dùng sandbox riêng của nó (một sandbox cho mỗi session,
  resolve theo `session_id` của phiên `lark_me`); `lark_me` vẫn
  `sandbox: false` nên không bao giờ chạm vào sandbox đó.

### 5.2. MinIO đã cấu hình trong env API/worker

- `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, bucket
  (`MINIO_BUCKET`) phải set trong env của tiến trình API/worker — cùng
  MinIO platform đã dùng cho artifact sink, không cần MinIO mới.
  `infra.minio_client` raise "MinIO not configured" nếu thiếu key.
- MinIO bắt buộc cho worker vì hai chiều: worker upload file sinh ra
  bằng tool `minio_upload_file`; `lark_send_file` chưa build nên agent
  gọi hiện không tải bytes từ MinIO về để gửi — file đi bằng link
  presigned MinIO 24h qua model relay. MinIO chết thì worker báo rõ
  không upload được (fallback sandbox backend hoặc báo lỗi), không gửi
  file giả.

### 5.3. Qdrant đang chạy + collection riêng cho worker

- Qdrant chạy ở `QDRANT_URL` (mặc định `http://localhost:6333` theo
  `app/config.py`); collection Qdrant riêng cho worker —
  `lark_worker_documents` (`QDRANT_WORKER_COLLECTION`, mặc định trong
  code nên không set env vẫn chạy) — đã tạo (1024-dim, embedding
  `@cf/qwen/qwen3-embedding-0.6b`). Chưa có collection / chưa ingest
  thì RAG trả rỗng, worker vẫn chạy được với search + MCP + sinh file.
- Lưu ý: Qdrant chưa bao giờ được seed live — lần seed đầu tiên làm
  trên máy tran.

### 5.4. Biến model riêng của worker (không bắt buộc)

```bash
# WORKER_LLM_MODEL / WORKER_LLM_TEMPERATURE — model + temperature riêng
# cho agent_lark_worker. Để trống thì fallback về LLM_MODEL chung /
# temperature 0.0 (seed loader truyền LLM_MODEL làm default).
# Hiện tại: WORKER_LLM_MODEL=claude-haiku-5-5 (Anthropic trực tiếp; xem §5.4b).
WORKER_LLM_MODEL=claude-haiku-5-5
WORKER_LLM_TEMPERATURE=
```

### 5.4b. Đường Anthropic trực tiếp (agent_lark_me + agent_lark_worker)

`agent_lark_me` (`${LLM_MODEL}`) và `agent_lark_worker`
(`${WORKER_LLM_MODEL}`) chạy Claude **trực tiếp qua Anthropic Messages
API** — YAML seed của 2 agent này đặt `provider: anthropic`, nên
factory bỏ qua `LLM_PROVIDER` và gọi Anthropic API thẳng. Điền
`claude-haiku-5-5` vào cả 2 biến và `ANTHROPIC_API_KEY` (key Anthropic
console — dùng cho đường trực tiếp, không phải key proxy), rồi
`pip install -e ".[anthropic]"`. `admin_bot` (`${ADMIN_LLM_MODEL}`) Ở
LẠI provider global (mặc định LiteLLM theo `.env.example`; trên máy
tran `LLM_PROVIDER=cloudflare` nên đi Cloudflare/gemma), không chạy
Claude. Sau khi đổi model, re-seed (`make seed-agent AGENT=<id>`) để
tạo AgentVersion mới. Xem `docs/anthropic-direct.md`.

### 5.5. Seed worker

```bash
make seed-agent AGENT=agent_lark_worker   # tạo AgentVersion cho worker
make seed                                  # mission lark_me với khai báo subagents: + retrieval:
docker compose restart worker-lark
```

Worker không có mission YAML — chỉ seed agent, rồi seed lại mission
`lark_me` (khai báo `subagents:` + `retrieval:`) và restart
worker-lark như §6.

### 5.6. Ingest tài liệu đầu tiên (RAG)

Tài liệu vào document store trước (quản lý version + file gốc trong
MinIO), rồi ingest vào collection `lark_worker_documents` qua
`ingest/sources.py::DocumentStoreSource` (đọc từ document store —
cầu nối upload→RAG; file upload qua document store được batch ingest
tự nhận, không cần bỏ tay vào inbox). Ba nguồn v1:

- **File upload tay:** upload qua `document_service`
  (`upload_document` / `upload_new_version`), rồi chạy batch ingest
  cho worker (lệnh dưới).
- **Lark Base:** đọc records qua Lark API (`runtime/integrations/
  lark_knowledge.py`) → đưa vào document store. Base nào muốn ingest
  thì share với bot như Base CRM đã làm (bot chỉ thấy cái được share).
- **Lark Docs/wiki:** đọc qua Lark Docs API → đưa vào document store.

Lệnh ingest (chạy trong môi trường có DB + Qdrant + Lark creds):

```bash
# Chỉ chạy batch store -> Qdrant (sau khi đã upload tài liệu tay):
.venv/bin/python scripts/manual/lark_worker_ingest.py --ingest-only
# Ingest 1 Base rồi chạy batch:
.venv/bin/python scripts/manual/lark_worker_ingest.py --base <app_token>
# Ingest Docs/wiki rồi chạy batch:
.venv/bin/python scripts/manual/lark_worker_ingest.py --doc <document_id> --wiki-space <space_id>
```

Batch có watermark (tài liệu không đổi thì bỏ qua, version mới thì
ingest lại); `--force` chạy lại tất cả, `--dry-run` chỉ kiểm tra.
Task Celery `app.worker.tasks.run_lark_worker_ingest` chạy cùng batch
nhưng **chưa lên lịch beat** — operator tự trigger cho tới khi tran
quyết lịch.

## 6. Seed + khởi động

```bash
# 1. Seed — YAML → DB (mission, agent, schedule). YAML đổi mà không
#    seed thì runtime không thấy (runtime chạy từ DB snapshot).
make seed
# Chỉ seed riêng agent này (khuyên dùng khi chỉ sửa agent Lark):
make seed-agent AGENT=agent_lark_me MISSION=agent_lark_me_mission
# Kiểm tra trước khi seed thật (không chạm DB):
make seed-dry-run

# 2. Khởi động — compose chính + frame (dev compose)
docker compose up -d
docker compose -f docker-compose.dev.yml up -d lark-frame mcp-tools
# Sau khi đổi code YAML/skill: seed lại rồi RESTART worker-lark
# (model/config pin vào AgentVersion lúc seed; code đổi cần restart).
docker compose restart worker-lark

# 3. Kiểm tra service sống
curl -i http://localhost:3003/mcp    # phải trả 405 = MCP server sống
curl http://localhost:8003/healthz  # frame sống
curl http://localhost:8000/health   # API sống
```

**Loop nhắc task / đồng bộ membership** được seed ở trạng thái
**DISABLED**; sau đó DB là nguồn sự thật (seed lại giữ `enabled` đã
lưu). Chỉ bật sau khi đã chạy tay 1 lần và kiểm tra output
(`PATCH /schedules/{id}`).

## 7. Kiểm tra live

```bash
make agent-check        # live check: MCP inventory + 1 run task-query; ghi MLflow
```

Manual test (mỗi test chỉ cần PASS để xác nhận live, không test kỹ):

| Test | Hỏi bot | Kết quả mong đợi |
|---|---|---|
| task-query | "liệt kê task của tôi" | Gọi `lark_list_tasklists`; `count: 0` + `visibility_note` nếu chưa share tasklist nào |
| calendar-query | "ngày mai tôi rảnh lúc nào?" | Gọi `lark_calendar_freebusy`; trả khoảng bận/rảnh (chỉ khoảng thời gian, không tiêu đề) |
| base-query | "liệt kê các bảng trong Base CRM 0.5 TEST (app_token …)" | Gọi `lark_list_base_tables` rồi `lark_search_base_records`; trả danh sách bảng + số record |
| file-send (worker) | "gửi tôi file CSV …" (vd file thống kê đơn giản) | `lark_me` giao worker qua `task` (`lark-worker`); worker sinh file, upload lên MinIO (kiểm tra object key có trong MinIO); bot gửi file đính kèm, tên + dung lượng đúng, bấm mở/tải được; file cũng có trong execution result (`result["files"]`) |
| Drill server-down | `docker compose stop mcp-tools` → `make agent-check` | Phải báo DOWN + nêu đúng capability thiếu → `docker compose up -d mcp-tools` |

Kết quả đã xác minh trên VM 2026-12-01/02 (log trong
`~/workspace/native-stack/logs/`): task-query SUCCEEDED (count 0 —
chưa share tasklist); base-query SUCCEEDED (18 bảng, Deal Management
0 record — bảng test trống thật); calendar-query SUCCEEDED (ngày
03/12 không có khung bận — rảnh cả ngày).

## 8. Xử lý sự cố

| Triệu chứng | Nguyên nhân thường gặp | Cách xử |
|---|---|---|
| `99991679` khi đọc task/Base | Thiếu scope (`task:tasklist:read` / scope Base) hoặc scope chưa publish | Thêm scope trong console → tạo version → Publish; với Base, kiểm tra đã share Base với bot chưa |
| `99991672` khi hỏi lịch | Thiếu `calendar:calendar.free_busy:read` | Thêm scope → Publish |
| `10014` (app secret invalid) | `LARK_APP_SECRET` sai / placeholder | Đặt giá trị thật vào `LARK_APP_SECRET` trong `.env` (nguồn của Docker secret, xem §3), restart service dùng nó |
| `99992354` khi reply | `message_id` test là giả | Bình thường trong manual test (không có tin thật để reply); bỏ qua |
| Agent không thấy tool MCP | `-t` trong compose thiếu tool đó, hoặc thiếu mapping trong `LARK_MCP_TOOL_CAPABILITIES` | Bổ sung cả hai chỗ, restart `mcp-tools` + `worker-lark` |
| Tin gửi 2 lần | Frame `REDIS_URL` / `CELERY_BROKER_URL` không trỏ cùng Redis với API broker | Đặt `CELERY_BROKER_URL` trong compose trỏ cùng server Redis (DB 0) |
| `make seed` xong agent vẫn chạy config cũ | Model/config pin vào AgentVersion lúc seed; code đổi cần restart | `make seed` rồi `docker compose restart worker-lark` |
| Đổi `MAX_CONTEXT_TOKENS` mà ngân sách không đổi | Giá trị session-history đã resolve thành số tuyệt đối lúc seed | Seed lại để tính lại các giá trị dẫn xuất |
