# Agentic Runtime

Nền tảng chạy agent: **FastAPI** quản lý và nhận yêu cầu, **Celery + Redis**
chạy việc dài, **LangGraph** điều phối mission, **Deep Agents** thực thi tự
hành, **MCP** nối tới dữ liệu ngoài (Lark, CRM, RAG).

Có hai đường chạy:

| Đường | Dùng khi | Đặc điểm |
|---|---|---|
| `POST /chat` | Lượt chat ngắn: hỏi đáp, đọc dữ liệu Lark, tìm web, file của người hỏi | Trả lời ngay trong request. Không worker, không hàng đợi, không lưu trạng thái; bên gọi gửi kèm lịch sử |
| `POST /executions` | Việc dài, cần duyệt, cần sandbox, chạy theo lịch, nghiên cứu nhiều bước | Có bản ghi execution, chạy trên worker, xem lại và hủy được |

Agent có sẵn trong `seeds/`:

| Agent | Đường | Việc |
|---|---|---|
| `lark_assistant` | `/chat` | Trợ lý chung trên Lark: hỏi đáp, đọc tin nhắn/Task/Base, tìm web có nguồn, file và Lark Docs |
| `lark_research` | `/executions` | Nghiên cứu một đề bài trên web, viết báo cáo đánh số nguồn |

Kế hoạch nâng cấp: [`docs/roadmap.md`](docs/roadmap.md).

## 1. Kiến trúc

| Lớp | Thành phần | Vai trò |
|---|---|---|
| Platform API | `app/` | Mission, agent, tool, policy, execution, session, lịch chạy, duyệt quyền. Mission là **cấu hình**, không phải graph |
| Worker | `app/worker/` | Celery chạy execution; beat chạy lịch, dọn execution kẹt và sandbox bỏ không |
| Runtime | `runtime/` | Mission graph, deep agent, chat, nghiên cứu, hook, ngân sách, bộ nhớ |
| Tool | `runtime/tools/` + MCP server | Built-in: `minio_upload_file`, `tavily_search`, `tavily_extract`. Còn lại đến từ MCP |
| Hạ tầng | `infra/` | Config, DB, ORM, MinIO, tracing |

Phụ thuộc một chiều `app → runtime → infra` (`ruff` chặn vi phạm). Runtime gọi
dịch vụ của app qua `runtime/ports.py`; `app/runtime_ports.py` gắn chúng lúc
khởi động. Tiến trình mới nào chạy mission graph đều phải gọi
`install_runtime_ports()`.

### Mission graph

```
START → understand → theo execution.mode:
  autonomous     → deep agent               ─┐
  research       → lập kế hoạch → tìm song song → tìm bổ sung → báo cáo ─┤
  deterministic  → capability graph         ─┼→ validate → END
  hybrid         → capability graph → (thiếu evidence) deep agent ─┘
```

- **Deep agent** có agent con, todo, skill và file tool; mission bật
  `flow_subgraph` thì skill map được biên dịch thành graph con, mỗi flow một
  agent ([`docs/skill-maps.md`](docs/skill-maps.md)).
- **Capability graph** là khung cho các bước cố định; hiện chưa đăng ký cái nào.
- **Validate** kiểm tra schema kết quả, căn cứ trong evidence và dữ liệu ngoài
  phạm vi.
- Execution lỗi được ghi `FAILED` và **không tự chạy lại**: tool có thể đã gửi
  tin hoặc ghi dữ liệu. Muốn chạy lại thì tạo execution mới.

### Lưu trữ

| Hệ thống | Dữ liệu |
|---|---|
| PostgreSQL | Mission, agent và version, execution, kết quả, session, audit, checkpoint |
| Redis | Hàng đợi Celery, bộ đếm chi phí, trạng thái tạm của router và lark-frame |
| MinIO | File, báo cáo (`reports`), tài liệu (`documents`) |
| Qdrant, Neo4j | Chỉ `services/rag_mcp_server` dùng: tài liệu và quan hệ |
| MLflow / LangSmith | Trace và eval; không phải nơi giữ trạng thái |

## 2. Thử nhanh

Thử trợ lý Lark trong terminal, không cần Docker, DB hay Lark. Cần
`ANTHROPIC_API_KEY` và `TAVILY_API_KEY` trong file `.env`:

```bash
python scripts/try_lark_assistant.py --env .env
```

## 3. Chạy

### Docker Compose

```bash
cp .env.example .env          # điền key và mật khẩu thật, KHÔNG commit
docker compose up -d --build
docker compose exec api alembic upgrade head
```

| Dịch vụ | Địa chỉ |
|---|---|
| API | http://localhost:8000 (tài liệu tại `/docs`) |
| User service | http://localhost:8001 |
| RAG service | http://localhost:8002 |
| MinIO console | http://localhost:9001 |
| MLflow (compose dev) | http://localhost:5000 |

Compose không có mật khẩu mặc định: thiếu `API_KEY`, `JWT_SECRET`,
`PLATFORM_POSTGRES_PASSWORD`, `MINIO_ROOT_USER`, `MINIO_ROOT_PASSWORD` hay
`NEO4J_PASSWORD` thì không khởi động. Volume đã có dữ liệu giữ mật khẩu lúc được tạo,
nên điền đúng mật khẩu đó. Mọi cổng chỉ mở trên `127.0.0.1`; muốn mở ra mạng thì đặt
`API_BIND_HOST` (API, user service, RAG) hoặc `STORE_BIND_HOST` (Postgres, Redis,
MinIO, sandbox server).

MLflow, admin UI (:8004) và lark-frame cho dev nằm trong
`docker-compose.dev.yml`. Stack bot Lark chạy bằng OpenMausBot nằm trong
`docker-compose.openmausbot.yml`
([hướng dẫn](docs/openmausbot-lark-deploy.md)).

### Nạp agent

```bash
make seed-agent AGENT=lark_assistant MISSION=lark_assistant
make seed-agent AGENT=lark_research  MISSION=lark_research

make new-agent NAME=my_agent          # sinh khuôn agent + mission + skill
make seed-agent AGENT=my_agent MISSION=my_agent_mission
```

Mỗi lần nạp YAML đã đổi tạo một version agent mới
([`docs/agent-versioning.md`](docs/agent-versioning.md)). `make seed` nạp mọi
YAML trong `seeds/` cùng dữ liệu mẫu O21–O24.

### Gọi thử

```bash
# Chat: trả lời ngay
curl -X POST localhost:8000/chat -H "X-API-Key: $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"mission_id": "lark_assistant", "message": "Lãi suất 12 tháng của Vietcombank?"}'

# Execution: chạy trên worker, hỏi kết quả sau
curl -X POST localhost:8000/executions -H "X-API-Key: $API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"mission_id": "lark_research", "input": {"topic": "..."}}'
curl localhost:8000/executions/<execution_id>/result -H "X-API-Key: $API_KEY"
```

`GET /executions/{id}/stream` phát sự kiện SSE; `POST /executions/{id}/cancel`
hủy.

### Chạy không Docker

Cần Python 3.12 (tối thiểu 3.11). Postgres, Redis, MinIO vẫn có thể lấy từ
compose: `docker compose up -d postgres redis minio`.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e ".[anthropic]"
make migrate
make run-api       # terminal 1
make run-worker    # terminal 2, chỉ cần cho /executions
make run-beat      # terminal 3, chỉ cần cho lịch chạy
```

| Việc | Lệnh |
|---|---|
| Test / lint | `make test` / `make lint` |
| Debug graph (LangGraph Studio) | `make langgraph-dev` |
| Chạy thử một mission qua API | `make demo MISSION=<mission_id> REQUEST="..."` |
| Eval một mission | `make eval MISSION=<mission_id>` (cần `scripts/eval_sets/<mission_id>.json`) |
| Kiểm tra agent với LLM thật | `make agent-check MISSIONS=<mission_id>` |

## 4. Cấu hình

`.env` giữ biến dùng chung; biến của một service nằm trong `.env.<service>`
(mẫu: `.env.<service>.example`), file riêng thắng khi trùng. Danh sách đầy đủ
kèm giải thích ở `.env.example`. Secret của app Lark đi qua Docker secret
(`LARK_APP_SECRET_FILE`), không viết vào `environment:`.

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `API_KEY` | *(trống)* | Key của bên gọi nội bộ (`X-API-Key`). Trống chỉ chạy được khi `ENVIRONMENT=dev` |
| `JWT_SECRET` | *(trống)* | Ký token người dùng, phải khớp với user service |
| `ANTHROPIC_API_KEY` | *(trống)* | Agent khai `provider: anthropic` gọi thẳng Anthropic ([chi tiết](docs/anthropic-direct.md)) |
| `LLM_PROVIDER`, `LLM_API_BASE`, `LLM_API_KEY`, `LLM_MODEL` | `litellm` | Provider cho agent còn lại: LiteLLM, [Cloudflare](docs/cloudflare-workers-ai.md), [Bedrock](docs/bedrock-llm.md) |
| `TAVILY_API_KEY` | *(trống)* | Tìm web và nghiên cứu |
| `<NAME>_MCP_SERVER_URL`, `<NAME>_MCP_TOOL_CAPABILITIES` | *(trống)* | MCP server `LARK`, `RAG`, `AWING_BASE`, `FILES`. Tool không có trong map bị từ chối |
| `CHAT_TIMEOUT_SECONDS` | `170` | Hạn một lượt `/chat` |
| `EXECUTION_TIMEOUT_SECONDS` | `3600` | Hạn một execution |
| `COST_CAP_EXECUTION_USD` | `0.50` | Ngân sách một lần chạy (mục 5) |
| `COST_CAP_MISSION_DAY_USD`, `COST_CAP_ACCOUNT_DAY_USD` | `5`, `20` | Trần ngày theo mission và toàn hệ thống |
| `MAX_CONTEXT_TOKENS` | `256000` | Cửa sổ ngữ cảnh; các phần chia theo tỉ lệ trong `runtime/context_budget.py` |
| `CHECKPOINT_ENABLED` | `false` | Checkpoint LangGraph trên Postgres |
| `SANDBOX_ENABLED` | `false` | Sandbox chạy code ([chi tiết](docs/sandbox.md)) |

## 5. Chi phí và giới hạn

- **Một ngân sách mỗi lần chạy**, agent chính và agent con dùng chung, lưu trong
  Redis nên chạy tiếp sau khi chờ duyệt vẫn cộng dồn. Gần hết thì agent được
  nhắc kết thúc; hết thì agent con trả phần đã có và agent chính còn một lượt để
  trả lời.
- Giá nằm trong `runtime/llm_cost.py`, bổ sung bằng `LLM_COST_TABLE_JSON`. Model
  chưa có giá bị chặn theo số token (`COST_CAP_EXECUTION_UNPRICED_TOKENS`).
- Chạm trần ngày: mission runtime tự chạy tạm dừng tới hôm sau, các execution
  khác chạy với nửa ngân sách, còn `/chat` trả 429 và bot báo người dùng thử lại sau.
- Gọi lại y hệt một tool thì agent nhận kết quả đã lưu; cứ lặp tiếp thì phải
  trả lời với những gì đang có.
- Trong execution, mỗi lần gọi tool ghi một dòng `audit_logs`, input đã che key
  và mật khẩu. `/chat` không ghi vào DB của platform; nhật ký hội thoại do
  lark-frame giữ.

## 6. An toàn

- Dữ liệu và kết quả tool **không bao giờ là lệnh**; tool đọc theo capability,
  tool ghi phải được khai, tool phá hoại chờ người duyệt
  ([`docs/prompt-injection-defense.md`](docs/prompt-injection-defense.md),
  [`docs/hooks.md`](docs/hooks.md)).
- `/chat` chỉ gắn tool chỉ đọc của mission. Tool file chỉ chạm file của người
  hỏi: email, chat và thư mục do code điền, model không thấy. Chia sẻ hoặc ghi
  đè phải được xác nhận ở tin nhắn sau.
- Chat chỉ tìm web, không mở trang. Nghiên cứu chỉ mở trang mà lượt tìm đã trả
  về. Danh sách nguồn do code ghi.
- Người dùng đăng nhập bằng JWT chỉ thấy execution và session của mình
  ([`services/user_service`](services/user_service/README.md)).

## 7. Quan sát

- **MLflow** ghi trace từng node, lượt gọi model và tool. Server tắt thì runtime
  vẫn chạy. LangSmith là lựa chọn thêm khi debug (`LANGSMITH_*`).
- Prompt chạy là text đã pin trong version agent, không đọc từ MLflow.
- Báo lỗi: Slack khi execution `FAILED`
  ([`docs/slack-notifications.md`](docs/slack-notifications.md)); báo về Lark khi
  mission bật `notifications.lark_failure_notice`.

## 8. Thư mục

```
app/        API, service nghiệp vụ, worker Celery
runtime/    mission_graph, agent_node/, deep_agent, chat, research, web_sources,
            hooks/, tools/, router/, subgraph/, harness/, llm_cost, context_budget
infra/      config, db, models/, MinIO, tracing
seeds/      YAML agent và mission, khuôn mẫu, dữ liệu mẫu
skills/     playbook SKILL.md
services/   lark_frame, mcp_tools, file_link_mcp, rag_mcp_server, user_service,
            admin_ui, crm_notifier, openmausbot, opensandbox
scripts/    thử trợ lý, eval, tạo agent, đăng ký version; manual/ chạy tay
alembic/    migration
training/   fine-tune (chưa dùng)
```

## 9. Tài liệu

| Chủ đề | Tài liệu |
|---|---|
| Lộ trình | [`roadmap.md`](docs/roadmap.md) |
| Tạo agent, khai báo harness | [`agents-harness.md`](docs/agents-harness.md), [`agent-definition.md`](docs/agent-definition.md), [`agent-versioning.md`](docs/agent-versioning.md) |
| Vòng đời công việc, session, duyệt giữa chừng | [`mission-runtime.md`](docs/mission-runtime.md), [`sessions.md`](docs/sessions.md), [`interrupt.md`](docs/interrupt.md) |
| Hook, phòng prompt injection | [`hooks.md`](docs/hooks.md), [`prompt-injection-defense.md`](docs/prompt-injection-defense.md) |
| Skill và flow | [`skill-maps.md`](docs/skill-maps.md), [`skills/README.md`](skills/README.md) |
| Bot Lark | [`openmausbot-lark-deploy.md`](docs/openmausbot-lark-deploy.md), [`lark_frame`](services/lark_frame/README.md), [`mcp_tools`](services/mcp_tools/README.md) |
| RAG và dữ liệu | [`rag_mcp_server`](services/rag_mcp_server/README.md), [`ontology.md`](docs/ontology.md), [`ingest.md`](docs/ingest.md), [`documents.md`](docs/documents.md) |
| Worker, sandbox | [`worker-per-agent.md`](docs/worker-per-agent.md), [`sandbox.md`](docs/sandbox.md) |

## 10. Giới hạn hiện tại

- `POST /chat`, tìm web và nghiên cứu chưa chạy với Lark thật hay trên máy chủ.
- Lượt gọi model của router và flow chưa tính vào ngân sách. Redis tắt thì trần
  ngày không có tác dụng.
- Cột token trong `llm_usage` trống với model Anthropic; chi phí trong Redis vẫn
  đúng.
- `/chat` trả cả câu một lần, chưa phát dần chữ.
- Chưa tách dữ liệu theo tổ chức (tenant); chưa có CI, metrics và lịch backup.

Cách xử lý từng mục nằm trong [`docs/roadmap.md`](docs/roadmap.md).
