# API Contract — Admin UI backend (kỳ 1, chỉ đọc)

Service: `services/admin_ui/` — FastAPI standalone, serve static tại `/`,
API đọc tại `/api/`. Port **8004**, bind mặc định `127.0.0.1` (chỉ nội bộ).

## Quy ước chung (bắt buộc, frontend dựa vào)

- **Tất cả endpoint đều GET.** Không có POST/PUT/PATCH/DELETE — thử ghi
  bất kỳ `/api/*` nào cũng trả **405** (không có route).
- **Envelope duy nhất** cho mọi endpoint:

```json
{"data": ..., "source": "<nguồn đọc>", "retrieved_at": "<ISO-8601 UTC>",
 "unavailable": null | "<lý do>"}
```

- **HTTP 200 ngay cả khi nguồn vắng.** DB vắng (VM không có Postgres),
  Redis vắng, log chưa cấu hình (`ADMIN_UI_LOG_PATH` trống), platform API
  vắng → `data` rỗng/null + `unavailable` nêu lý do. Không 500, không crash.
- `data` là `null` chỉ khi không đọc được gì; kết quả một phần vẫn giữ
  phần đọc được và ghi phần thiếu vào `unavailable`.
- Không secret nào xuất hiện trong response — `/api/settings` chỉ hiện
  tên biến + đã set/chưa set với secret.
- Không hard-code limit/model/mission: mọi giá trị đọc fresh từ nguồn
  tại thời điểm request (DB / YAML / `.env` / code / Redis / log).
- `retrieved_at` là thời điểm backend trả response (UTC, ISO-8601).

## Endpoints

### `GET /api/health`

Trạng thái service + DB/Redis/API có tới được không.

```json
{"data": {"service": "admin-ui", "status": "ok | degraded",
          "checks": {
            "database": {"reachable": true, "detail": "SELECT 1 ok (1 row)"},
            "redis": {"reachable": false, "detail": "không tới được Redis (...)"},
            "platform_api": {"reachable": true,
                             "detail": "GET http://localhost:8000/health -> HTTP 200 status=ok"}}},
 "source": "admin-ui self-check + GET http://localhost:8000/health",
 "retrieved_at": "...", "unavailable": "redis: ..." | null}
```

`status` = `ok` khi cả 3 check đều reachable, ngược lại `degraded`.

### `GET /api/overview`

Số liệu dashboard. Phần nào không đọc được thì `null` (không bịa 0).

```json
{"data": {
   "missions_loaded": 2 | null,
   "runtimes_active": 1 | null,
   "todos_pending_approval": 2 | null,
   "pending_approval_todos": 2 | null,          // alias
   "executions_today": {"total": 5, "by_status": {"SUCCEEDED": 4, "FAILED": 1},
                        "fast_answers": 2} | null,
   "executions_today_succeeded": 4 | null,      // alias
   "executions_today_failed": 1 | null,         // alias
   "executions_today_fast": 2 | null,           // alias
   "worker_budget_decided": false,              // true chỉ khi có mission YAML
                                                 // khai execution.worker_budget;
                                                 // null khi không đọc được YAML
   "warnings": ["<lý do từng phần vắng>"],
   "drift": {"harness_index_degraded": false | null,
             "log_lines": ["<dòng log chứa 'drift'>"],
             "note": "drift chỉ log lúc API/worker khởi động..."}},
 "source": "bảng missions/mission_runtimes/mission_runtime_todos/executions + GET {api}/health + log",
 "retrieved_at": "...", "unavailable": "<các lý do nối nhau>" | null}
```

`executions_today` đếm theo `created_at >= 00:00 UTC hôm nay`.
`worker_budget_decided=false` là trạng thái hiện tại (YAML đang comment —
mặc định 10 calls / 0 tokens, chưa được tran quyết).

### `GET /api/missions`

List mission — DB trước, YAML bù những mission DB chưa có.

```json
{"data": [{"id": "agent_lark_me_mission", "name": "...", "objective": "...",
           "agent_id": "agent_lark_me", "capabilities": ["lark_messaging", "..."],
           "version": 1,
           "input_schema": {...}, "output_schema": {...},
           "execution_config": {...}, "harness": {...},
           "origin": "db" | "yaml",
           "yaml_path": "seeds/missions/agent_lark_me_mission.yaml" | null}],
 "source": "bảng missions + seeds/missions/*.yaml", ...}
```

`harness` = `execution_config.harness` (DB) hoặc khối `harness` trong YAML.

### `GET /api/agents`

List agent + versions lồng trong từng agent.

```json
{"data": [{"id": "agent_lark_me", "name": "...", "provider": "anthropic",
           "model": "claude-haiku-5-5", "temperature": 0.2,
           "allowed_tools": ["..."], "session_history": {"max_turns": 10, "max_tokens": 4096},
           "provider_note": null,
           "versions": [{"version": 3, "provider": "anthropic", "model": "...",
                         "temperature": 0.2, "is_active": true,
                         "manifest_sha256": "...", "git_sha": "...",
                         "source": "seed", "session_history": {...}}],
           "origin": "db" | "yaml"}],
 "source": "bảng agents + agent_versions (+ seeds/agents/*.yaml khi DB vắng)", ...}
```

- Khi DB vắng: đọc `seeds/agents/*.yaml`, `versions: []`.
- `provider_note` = `"nhãn legacy = provider global, không phải provider thật"`
  khi `provider == "openai"` (vd `admin_bot`), ngược lại `null`.

### `GET /api/runtimes?limit=50`

List runtime, mới nhất trước, kèm đếm todo. `limit` 1–200, mặc định 50.

```json
{"data": [{"id": "...", "mission_id": "...", "session_id": "...",
           "generation": 1, "thread_id": "...", "source": "mode|binding|...",
           "status": "active|completed|deactivated|expired",
           "setup_todos": ["..."], "work_state": {...},
           "is_active": false, "last_tick_at": "...", "last_refresh_at": "...",
           "rounds_completed": 0, "deactivated_reason": null,
           "created_at": "...", "updated_at": "...",
           "todo_counts": {"open": 3, "pending_approval": 1, "completed": 0, "total": 4}}],
 "source": "bảng mission_runtimes + mission_runtime_todos", ...}
```

### `GET /api/runtimes/{id}/todos`

Todo list của một runtime (chỉ xem — kỳ 1 không duyệt F11 trên UI).

```json
{"data": {"runtime": {"id": "...", "mission_id": "...", "session_id": "...",
                      "status": "active", "is_active": false, "generation": 1},
          "todos": [{"id": 1, "runtime_id": "...", "content": "...",
                     "content_hash": "...", "status": "pending|in_progress|completed|pending_approval|rejected",
                     "priority": 0, "origin": "setup|agent|approved",
                     "reason": null, "proposed_by": null, "chat_id": null,
                     "card_message_id": null, "decision_note": null,
                     "created_at": "...", "updated_at": "..."}]},
 "source": "bảng mission_runtime_todos", ...}
```

Runtime id không tồn tại → HTTP 200, `data: []`,
`unavailable: "runtime {id} không có trong bảng mission_runtimes"`.

### `GET /api/executions?limit=20`

`limit` 1–100, mặc định 20.

```json
{"data": {"items": [ // từ platform API: ExecutionRead; từ DB fallback: row executions
                      {"id": "...", "mission_id": "...", "session_id": "...",
                       "status": "QUEUED|RUNNING|SUCCEEDED|FAILED|CANCELLED",
                       "agent_id": "...", "created_at": "...", "finished_at": "...",
                       "error": null, ...}],
          "via": "platform_api" | "db" | null},
 "source": "GET http://localhost:8000/executions?limit=20"
            // hoặc "bảng executions (platform API vắng: ...)" khi fallback,
 "retrieved_at": "...",
 "unavailable": "platform API vắng (...) — đọc trực tiếp từ DB" | null}
```

Platform API được gọi **server-side** bằng API key (`ADMIN_UI_API_KEY`,
mặc định `API_KEY` trong `.env`) — key không bao giờ ra browser.
`via: null` + `items: []` khi cả API lẫn DB đều vắng.

### `GET /api/limits`

Bảng limits gộp — **array row phẳng**, mỗi row đủ 9 trường:

```json
{"data": [{"group": "flow_subgraph|tool_budget|router|loops|worker_budget|env|context_budget|timeout_retry|circuit_breaker|llm_cost",
           "name": "agent_lark_me_mission.harness.flow_subgraph.max_steps",
           "value": 12 | "execute" | {"cron": "0 2 * * 1-5", "enabled": false, ...} | null,
           "unit": "tokens" | "calls/run" | "giây" | "lần" | "USD" | "USD/ngày" | "DM/user/ngày" | "round" | "ngày" | "×" | "",
           "source": "seeds/missions/agent_lark_me_mission.yaml",
           "change_where": "sửa seeds/missions/agent_lark_me_mission.yaml rồi re-seed (make seed)",
           "effective_when": "sau re-seed",
           "note": null | "không khai trong YAML — lấy default chung" | "CẢ HAI GIÁ TRỊ ĐỀU LÀ MẶC ĐỊNH CHƯA ĐƯỢC TRAN QUYẾT — YAML đang comment",
           "default": null | 3 | 0.50 | 5.0 | 20.0 | 512 | 4000 | 8192 | 600000}],
 "source": "seeds/missions/*.yaml + runtime/harness/defaults.yaml + .env/.env.example + runtime/context_budget.py + runtime/tool_call_enforcement.py + runtime/mission_runtime.py + runtime/llm_cost.py",
 ...}
```

- Nhóm `flow_subgraph`/`tool_budget`/`router`/`loops`: từng mission YAML
  (giá trị thiếu → default chung `runtime/harness/defaults.yaml`, ghi rõ trong `note`).
- Nhóm `worker_budget`: YAML có `execution.worker_budget` thì lấy đó;
  không có thì lấy `.env` `MISSION_RUNTIME_WORKER_MAX_*` + note "chưa được tran quyết".
- Nhóm `env`: `MISSION_RUNTIME_*`, `HARNESS_*`, `EXECUTION_*`,
  `GRAPH_RECURSION_LIMIT`, `CHECKPOINT_ENABLED`, `LLM_REQUEST_*`,
  `MAX_CONTEXT_TOKENS` — giá trị live từ env, fallback `.env.example`;
  `change_where` = sửa `.env`, `effective_when` = sau restart.
  Nhóm env còn có các cap mới (nhóm 1/2/3/4/6/7, 2026-12-10/11):
  `MISSION_RUNTIME_ACTIVE_NO_PROGRESS_LIMIT` (3 round),
  `MISSION_RUNTIME_SCHEDULED_DM_PER_USER_PER_DAY` (3 DM/user/ngày),
  `COST_CAP_EXECUTION_USD` (0.50), `COST_CAP_MISSION_DAY_USD` (5.0),
  `COST_CAP_ACCOUNT_DAY_USD` (20.0), `COST_CAP_DEGRADED_WORKER_BUDGET_RATIO` (0.5),
  `FRESHNESS_WORK_STATE_MAX_AGE_DAYS` (1.0),
  `ADAPTIVE_WORKER_BUDGET_FACTOR` (1.5),
  `ADAPTIVE_WORKER_BUDGET_CEILING_TOKENS` (600000),
  `ROUTER_LLM_MAX_TOKENS` (512), `AGENT_LLM_MAX_TOKENS` (4000),
  `WORKER_LLM_MAX_TOKENS` (8192) — `default` là default của code
  (`app/config.py` Settings), hiện cả khi biến chưa đặt ở đâu.
- Nhóm `context_budget`: tỉ lệ cửa sổ từ `runtime/context_budget.py`
  (share × `MAX_CONTEXT_TOKENS` hiện tại) + fixed caps
  (`ROUTER_PROMPT_TOKENS=1024`, `ROUTER_HISTORY_TOKENS=307`, ...);
  đổi code → deploy, đổi window → restart.
- Nhóm `timeout_retry`: `DEFAULT_TOOL_TIMEOUT_SECONDS=60`,
  `DEFAULT_TOOL_RETRY_COUNT=1` từ `runtime/tool_call_enforcement.py`
  (chỉ read tool retry, lỗi transient; write tool retry 0).
- Nhóm `circuit_breaker`: `BUDGET_STOP_BREAKER_LIMIT=2` từ
  `runtime/mission_runtime.py` (hằng số, không phải env — sửa code rồi deploy).
- Nhóm `llm_cost`: bảng giá từ `runtime/llm_cost.py:DEFAULT_COST_TABLE`
  (Haiku input 0.10 / output 0.50 USD/1M tokens, tier long-context ×5
  khi prompt >100k tokens); override bằng env `LLM_COST_TABLE_JSON`.
- `value: null` + `note` khi không xác định được — không bịa số.

### `GET /api/cost`

Chi phí LLM hôm nay (UTC) + DM usage so với cap — đọc counter Redis, chỉ đọc.

```json
{"data": {"date": "2026-12-11",
           "caps": {"execution_usd": 0.50, "mission_day_usd": 5.0,
                    "account_day_usd": 20.0, "dm_per_user_per_day": 3},
           "account": {"spent_cents": 123, "spent_usd": 1.23,
                       "cap_usd": 20.0, "pct": 6.2} | null,
           "missions": [{"mission_id": "agent_lark_me_mission", "spent_cents": 45,
                         "spent_usd": 0.45, "cap_usd": 5.0, "pct": 9.0}],
           "dm": [{"user_id": "ou_...", "sent_today": 2, "cap": 3}]},
 "source": "Redis (llm:cost:* / lark:dm_cap:*) + .env/.env.example (caps, fallback default của code)",
 ...}
```

- `account`: `null` khi chưa có chi phí nào hôm nay (key chưa tồn tại là
  bình thường). `missions`/`dm`: rỗng khi chưa có gì hôm nay.
- Counter chi phí là USD cents (`INCRBY` mỗi execution, nhóm 1);
  counter DM là số tin (`INCR` mỗi DM của run theo lịch/active).
  Chỉ key của đúng ngày hôm nay (UTC) mới được tính.
- Redis vắng → `account: null`, `missions: []`, `dm: []` + `unavailable`
  nêu lý do, vẫn HTTP 200 — không 500.

### `GET /api/router`

```json
{"data": {
   "rules": [{"order": "1", "rule": "mode|flush|card|binding|single_mission|clarify",
              "description": "...",
              "source": "runtime/router/resolve_mission.py:resolve_mission_by_rules"}],
   "router_configs": [{"mission_id": "...", "config": {"enabled": true, "hold_seconds": 20,
                        "max_pending_turns": 5, "max_pending_chars": 2000,
                        "route_timeout_seconds": 5, "fallback_decision": "execute",
                        "canned_replies": {...}},
                       "yaml_path": "seeds/missions/..."}],
   "config": [...],                       // alias của router_configs
   "router_model": "claude-haiku-5-5" | null,
   "router_model_note": "ROUTER_LLM_MODEL rỗng → dùng model của agent version..." | null,
   "bindings": [{"key": "router:mission-binding:{session_id}", "session_id": "...",
                 "mission_id": "...", "source": "...", "at": "..."}] | null,
   "pending_turns": [{"key": "router:pending:{mission}:{session}",
                      "mission_id": "...", "session_id": "...",
                      "turn_count": 2, "turns": [{...}]}] | null,
   "metrics": {"total": 12, "matched_lines": 12,
               "decisions": {"execute": 9, "fast_answer": 3}, "decision_rate": {...},
               "fallback_count": 1, "fallback_rate": 0.08,
               "p95_latency_ms": 412.5, "prompt_tokens_total_est": 1234} | null,
   "decisions": {...},                    // alias của metrics.decisions
   "p95_latency_ms": 412.5 | null,        // alias
   "fallback_rate": 0.08 | null,          // alias
   "execute_pct": 75.0 | null,            // alias: decision_rate.execute × 100
   "recent_logs": ["<dòng log chứa 'router'>"],
   "metrics_note": "tổng hợp từ log (dòng 'router.metrics') — KHÔNG phải số live: counter E3 chỉ nằm trong bộ nhớ tiến trình API, reset khi restart"},
 "source": "runtime/router/resolve_mission.py + seeds/missions/*.yaml + Redis (router:mission-binding:* / router:pending:*) + log (router.metrics)",
 ...}
```

- `bindings`/`pending_turns` = `null` + lý do trong `unavailable` khi Redis vắng.
- `metrics` = `null` khi chưa cấu hình `ADMIN_UI_LOG_PATH` hoặc không đọc
  được log. Không có endpoint live nào cho metrics E3 — số này tổng hợp
  từ log, ghi rõ trong `metrics_note`.

### `GET /api/schedules`

```json
{"data": {"schedules": [{"id": "...", "mission_id": "...", "cron": "0 2 * * 1-5",
                         "input_data": {...}, "enabled": false, "tenant": "default",
                         "source": "loop|file|null", "next_run_at": "...",
                         "last_run_at": "...", "last_error": null, ...}],
          "loops": [{"mission_id": "...", "id": "loop_lark_me_remind_weekday",
                     "cron": "0 2 * * 1-5", "enabled": false,
                     "description": "Nhắc task đang làm dở mỗi sáng",
                     "input": {...}, "yaml_path": "seeds/missions/...",
                     "note": "xóa loop khỏi YAML KHÔNG xóa Schedule row — disable/delete qua API schedules"}],
          "via": "platform_api" | "db"},
 "source": "GET http://localhost:8000/schedules (fallback bảng schedules) + seeds/missions/*.yaml",
 ...}
```

### `GET /api/tools`

```json
{"data": {"registry": [{...ToolRead...}] | null,   // GET {api}/tools
          "db_tools": [{...}] | null,             // GET {api}/tools/db
          "tools": [{...}] | null,                // alias của registry
          "mcp": {"lark": {"server_url": "...", "transport": "streamable_http",
                           "capabilities": {...} | null,
                           "capabilities_note": null | "chưa cấu hình hoặc parse lỗi — xem .env"},
                  "rag": {...}},
          "drift": {"log_lines": ["<dòng log chứa 'drift'>"],
                    "note": "drift chỉ log 1 lần lúc API/worker khởi động (run_startup_config_check) — đây là các dòng log gần nhất, không phải trạng thái live; RAG pool stats chỉ nằm trong bộ nhớ worker, không có số live"}},
 "source": "GET {api}/tools + GET {api}/tools/db + .env (LARK_MCP_* / RAG_MCP_*) + log (drift)",
 ...}
```

`registry`/`db_tools` = `null` + lý do khi platform API vắng (từng cái độc lập).

### `GET /api/settings`

```json
{"data": {"variables": [{"name": "MAX_CONTEXT_TOKENS",
                         "is_secret": false, "secret": false,
                         "is_set": true, "set": true,
                         "value": 256000, "example_value": 256000,
                         "defined_in": [".env"]},
                        {"name": "ANTHROPIC_API_KEY",
                         "is_secret": true, "secret": true,
                         "is_set": true, "set": true,
                         "value": null, "example_value": null,
                         "defined_in": [".env"]}],
          "env_split_note": "thứ tự ưu tiên: shell env > .env.<service> > .env (xem scripts/run-service.sh); secret chỉ hiện tên + đã set/chưa set"},
 "source": ".env.example + .env.admin-ui.example + .env + .env.<service> (chỉ tên, không giá trị secret)",
 ...}
```

- Mẫu biến lấy từ `.env.example` + `.env.admin-ui.example`.
- Secret = tên chứa `KEY`/`SECRET`/`TOKEN`/`PASSWORD` (trừ `*_FILE` — đó
  là đường dẫn file, không phải secret). Secret luôn có `value: null`
  và `example_value: null` dù đã set.
- `defined_in`: các file `.env*` nào chứa `NAME=` (hoặc `["environment"]`
  khi chỉ có trong shell env).

## Ví dụ nhanh (service đang chạy ở 127.0.0.1:8004)

```bash
curl -s http://127.0.0.1:8004/api/health
curl -s http://127.0.0.1:8004/api/overview
curl -s "http://127.0.0.1:8004/api/executions?limit=5"
curl -s http://127.0.0.1:8004/api/limits | head -c 2000
```

## Những gì KHÔNG có trong contract kỳ 1 (cố ý)

- Không endpoint ghi nào (xem đầu file).
- Không LLM usage / audit log / LTM / `/permissions` — chưa có trong
  brief kỳ 1; nguồn DB tương ứng (`llm_usage`, `audit_logs`,
  `long_term_memories`, `permission_requests`) chưa được expose.
- Không số live cho router metrics E3 và RAG pool stats — cả hai chỉ
  nằm trong bộ nhớ tiến trình (API / worker); UI hiển thị số tổng hợp
  từ log + ghi rõ, hoặc báo không có số.
- Không `GET /router/metrics` — chỉ thêm nếu tran quyết cần số live.
