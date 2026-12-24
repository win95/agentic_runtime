# Worker riêng theo agent

Trước đây mọi execution chạy chung một worker pool, một queue `celery`,
một registry tool global, một harness index toàn mission. Lỗi của agent
này hiện trong log của agent khác: ví dụ một agent không dùng MCP
nhưng mỗi run vẫn gọi `load_mcp_tools()` tới mock server `:8082` và log
warning khi server đó chết; một mission lỗi harness thì flood log của
mọi mission khác mỗi lần index refresh (30s).

Hướng đi: mỗi agent tách riêng queue + worker process/container + env
+ log của nó; các agent **chỉ dùng chung harness** (schema + loader),
còn kết nối thì khác nhau — đúng thực tế hệ thống vốn phát triển rời rạc
theo từng agent. Tách dần từng agent một, không tách hết cùng lúc.

## Map queue hiện tại

| Mission | Queue | Worker |
|---|---|---|
| Mọi mission (mặc định) | `celery` | `worker` |

Hiện cả `MISSION_QUEUE_MAP` lẫn `AGENT_QUEUE_MAP` đều rỗng (`{}`). Service
`worker-lark` (`-Q lark`) đã gỡ khỏi `docker-compose.yml` 2026-12-24: các
agent từng route sang queue `lark` đã gỡ 2026-12-23, nên nó không còn
nhận execution nào. Cấu hình Lark của nó (`LARK_APP_ID`,
`LARK_MCP_SERVER_URL`, `AWING_BASE_MCP_SERVER_URL`, `USER_SERVICE_URL`)
đã gộp vào `worker` chung.

Routing ở một chỗ duy nhất: `MISSION_QUEUE_MAP` / `AGENT_QUEUE_MAP`
trong `app/services/execution_service.py`, hàm
`queue_for_mission(mission_id, agent_id)` (mission override trước, rồi
agent). Không có trong map nào → queue `celery`. Cả `POST /executions` và
resume lẫn schedule (beat → `create_execution` → `dispatch_execution`)
đều đi qua đó.

`worker` (`docker-compose.yml`): ngoài env store chung, có
`LARK_APP_ID` (để trống được) + Docker secret `lark_app_secret` đọc qua
`LARK_APP_SECRET_FILE` — compose không interpolate giá trị, xem
`runtime/env_secrets.py` — cho `lark_client` (gửi / cập nhật / trả lời
tin) và failure notifier opt-in; `LARK_MCP_SERVER_URL` trỏ tới service
`mcp-tools` (tool READ của Lark, vận hành xem
`services/mcp_tools/README.md`). Harness không lọc bằng env: worker chỉ
load harness của mission nó đang chạy, qua
`load_mission_harness(mission_id)` (per-mission lazy load trong
`runtime/harness/registry.py`), nên lỗi harness của mission khác không
flood log của nó.

Lưu ý về `env_file`: mỗi service app load hai file —
`env_file: [.env, .env.<service>]` (file riêng thắng khi trùng).
Map `LARK_MCP_TOOL_CAPABILITIES` (live default trong `.env.example`)
nằm ở file chung `.env` và phải có trong `.env` thật, nếu không adapter
từ chối hết tool MCP và agent mất tool đọc. URL thì compose set tường
minh nên thắng giá trị `.env`. Đừng cố lọc biến theo worker ở tầng
env_file — gate capability của mission mới là chỗ chặn tool.

Kiểm tra lệch cấu hình lúc khởi động: API (lifespan) và mỗi Celery
worker (`worker_init`) so map `*_MCP_TOOL_CAPABILITIES` với tool mà skill
map / mission seed dùng (`runtime/tools/mcp_config_check.py`) và log MỘT
warning: tool thiếu (node nào bị drop), capability không còn tool nào
(vd thiếu 2 entry `bitable_*` → capability `lark_base` của một mission).
Chỉ đọc config, không gọi MCP. Mặc định chỉ cảnh báo;
`CONFIG_DRIFT_STRICT=true` thì fail startup. Sửa `.env` (hay
`.env.<service>` của service đó) xong phải
`up -d --force-recreate` (env_file đọc lúc tạo container).

Vẫn dùng chung: harness (schema + loader code), Postgres / Redis /
MinIO, API, beat. **Qdrant / Neo4j thì KHÔNG còn dùng chung trực
tiếp** (PR #21 hard-cut platform RAG): worker không bao giờ
chạm Qdrant/Neo4j — RAG đi qua `rag-mcp-server` (`:8002/mcp`,
`RAG_MCP_SERVER_URL` trong compose): hook pre-retrieval
(`runtime/hooks/builtin.py` → `runtime/rag_mcp_client.py`,
`arag_hybrid_search` / `arag_vector_search`) và tool
`search_worker_documents` của worker (capability `worker_rag`, xem
`runtime/agent_node/worker.py`) đều là tool MCP do rag service phục vụ.
Chỉ `rag-mcp-server` (và `rag-worker` / `rag-beat`) mới nói chuyện
trực tiếp với Qdrant `:6333` / Neo4j `:7687`; tên collection
`lark_worker_documents` do rag service sở hữu
(`services/rag_mcp_server/config.py`: `qdrant_worker_collection`).
Worker vẫn cần đủ env store chung (Postgres/Redis/MinIO) vì code
graph chạm tới chúng; RAG đi qua rag service.

## Tách một agent ra worker riêng

1. Thêm mission vào `MISSION_QUEUE_MAP` (hoặc agent vào `AGENT_QUEUE_MAP`).
2. Thêm service compose mới: copy service `worker`, đổi tên, đổi
   `-Q celery` thành `-Q <queue>`, thêm env riêng của agent đó (và
   file `.env.<service>` nếu cần). Worker mới tự load harness của
   mission nó qua `load_mission_harness`, không cần cấu hình lọc gì thêm.
3. Deploy + kiểm tra routing: dừng worker mới rồi gửi một execution
   của mission đó — execution phải nằm ở `QUEUED`
   (`GET /executions?status=QUEUED`); chạy lại worker → run chạy tiếp.
   Run của mission không có trong map vẫn phải hiện trong log worker
   chung.

## Lark app scopes

Tool Lark đến từ Lark MCP (`mcp-tools`); scope cần thiết theo capability:

| Capability | Tool | Lark scope (ít nhất một) |
|---|---|---|
| `lark_tasks` | `lark_list_*` / `lark_get_task` | `task:tasklist:read`, `task:task:read` |

## Lệnh ops

```bash
docker compose up -d --build worker
docker compose logs -f worker
```

## Rủi ro đã biết

`reap_stale_executions` (chạy mỗi 300s) đánh FAILED execution RUNNING
quá hạn (không chạy lại — worker nhận lại task của run đó cũng chỉ đánh
FAILED), **không** reap QUEUED. Routing sai → execution nằm QUEUED cho tới
khi có người nhìn log. Sau mỗi lần deploy routing, kiểm tra thủ công
`GET /executions?status=QUEUED` + log worker mới. Watchdog / cảnh báo
queue-depth là việc follow-up, chưa làm trong lần tách này.
