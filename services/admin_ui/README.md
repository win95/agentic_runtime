# Admin UI — giao diện quản lý Agent + Harness (kỳ 1, chỉ đọc)

App admin riêng, chạy cùng máy với API (quyết định tran 2026-12-09, §8b).
Kỳ 1: **chỉ đọc, 0 API mới**. UI không có nút ghi nào hoạt động — mọi nút
thao tác (thêm/xóa mission, activate version, deactivate runtime,
cancel/resume execution, enable/disable schedule, xóa binding, re-seed)
đều bị tắt kèm ghi chú "kỳ 1 chỉ đọc".

## Chạy

Backend (nhánh song song xây) serve file tĩnh tại `/` và API tại `/api/`.
Frontend là 1 file duy nhất, không build step:

```
services/admin_ui/static/index.html
```

Mở bằng trình duyệt tới địa chỉ service (vd `http://127.0.0.1:<port>/`).
Mở file trực tiếp bằng `file://` sẽ hiện empty state "Không kết nối được
API" ở mọi màn — đúng thiết kế, vì fetch `/api/*` cần cùng origin.

Chạy bằng Docker (dev flow — platform API, Postgres, Redis chạy trên
host, admin-ui chạy trong container; service nằm trong
`docker-compose.dev.yml`, không phải compose chính):

```
docker compose -f docker-compose.dev.yml up -d --build admin-ui
curl http://127.0.0.1:8004/api/health
```

Mở `http://127.0.0.1:8004/` bằng trình duyệt. Service nối tới host qua
`host.docker.internal` (API :8000, Postgres :5432, Redis :6379/0) — xem
`docker-compose.dev.yml`. Port chỉ bind loopback (`127.0.0.1:8004`) vì
kỳ 1 không có đăng nhập riêng. Cần platform API + Postgres + Redis trên
host đã chạy trước (xem prerequisites ở đầu file dev compose).

## Contract API (đã đối chiếu với `services/admin_ui/API_CONTRACT.md`)

Nhánh backend đã viết `API_CONTRACT.md` (xuất hiện lúc 07:26, sau khi
frontend bắt đầu). Đã đối chiếu toàn bộ file với frontend — **không còn
lệch**: envelope, 12 endpoint, từng field `data` (kể cả alias
`pending_approval_todos`, `decisions/p95_latency_ms/fallback_rate/
execute_pct`, `config` = alias `router_configs`, `tools` = alias
`registry`, `secret`/`set` alias), quy tắc partial-data
(`data` từng phần + `unavailable`), và danh sách "không có trong
contract kỳ 1" (LLM usage / audit log / LTM / `/permissions`, số live
router E3 / RAG pool) đều khớp với những gì frontend render. Hai chỗ
lệch nhỏ phát hiện lúc đối chiếu đã sửa: (1) `value` dạng object ở
nhóm limits `loops` (`{cron, enabled, ...}`) giờ render JSON thay vì
`[object Object]`; (2) màn Router giờ hiện `metrics_note`.

Tất cả GET, base `/api/`, envelope:

```json
{"data": ..., "source": "<nguồn>", "retrieved_at": "<ISO>", "unavailable": null | "<lý do>"}
```

| Màn | Endpoint |
|---|---|
| Tổng quan | `GET /api/health`, `/api/overview`, `/api/missions`, `/api/runtimes`, `/api/executions?limit=5`, `/api/router` |
| Missions | `GET /api/missions` |
| Agents & Versions | `GET /api/agents` |
| Runtimes & Todos | `GET /api/runtimes`, `GET /api/runtimes/{id}/todos` |
| Executions | `GET /api/executions?limit=50` |
| Harness Limits | `GET /api/limits` |
| Router | `GET /api/router` |
| Schedules & Loops | `GET /api/schedules` |
| Tools / MCP / Lark | `GET /api/tools` |
| Cài đặt | `GET /api/settings` (chỉ tên secret, không giá trị) |

## Giả định về hình dạng `data` (quan trọng cho nhánh backend)

Lúc viết frontend, backend chưa xong và `API_CONTRACT.md` chưa tồn tại.
Sau đó nhánh backend đã viết file này — đã đối chiếu toàn bộ (xem
§ Contract API ở trên): **không còn lệch nào**. Phần dưới giữ lại để
ghi rõ lớp phòng thủ của frontend khi `data` về khác hình dạng:

- **Envelope — đã khớp:** `envelope.py` trả đúng
  `{data, source, retrieved_at, unavailable}`, HTTP 200 cả khi nguồn
  down. Frontend xử lý cả trường hợp này lẫn HTTP lỗi / không phải JSON.
- **`/api/limits` — đã khớp shape thật:** `limits.py:build_limits` trả
  flat list rows `{group, name, value, unit, source, change_where,
  effective_when, note}`. Frontend nhóm theo `group` và render 1 bảng
  mỗi nhóm (cột Tên / Giá trị / Nguồn / Đổi ở đâu / Hiệu lực khi nào /
  Ghi chú). Ngoài ra vẫn chấp nhận dạng nhóm `{group, rows}`, row phẳng
  khác, và object.
- **`/api/router` — đã khớp shape thật:** `sources.py:parse_router_metrics`
  trả `{total, matched_lines, decisions: {quyết định: count},
  decision_rate: {quyết định: 0..1}, fallback_count, fallback_rate: 0..1,
  p95_latency_ms, prompt_tokens_total_est}` (tổng hợp từ log, KHÔNG phải
  số live). Frontend tính `% execute` từ `decision_rate.execute` hoặc
  `decisions.execute/total`, đổi `fallback_rate` 0..1 thành `%`.
- Các endpoint còn lại chưa có code backend để đối chiếu lúc viết —
- Trường nào thiếu thì hiện `—` kèm ghi chú, không bịa số.
- `/api/limits`: chấp nhận 3 dạng — array nhóm `{group/title, rows}`,
  array row phẳng, hoặc object `{nhóm: [...]}` / `{scalar: ...}`.
- `/api/overview`: đọc các key `pending_approval_todos`,
  `executions_today(_succeeded/_fast/_failed)`, `drift`,
  `tasklist_count`, `worker_budget_decided`, `warnings` nếu có; thiếu thì
  suy ra từ endpoint khác (đếm `pending_approval` qua `/todos` từng
  runtime, tối đa 10 runtime) hoặc hiện `—`.
- `/api/router`: đọc `decisions/execute_pct/p95_latency_ms/fallback_rate/
  pending_turns/bindings/config/recent_logs` nếu có; thiếu thì ghi rõ
  "tổng hợp từ log — không có số live".
- `/api/settings`: chấp nhận list `{name, value, secret, set, description,
  effective}` hoặc object `{TÊN_BIẾN: giá trị}`; secret chỉ hiện tên +
  trạng thái đã set/chưa set.

Nếu backend chốt `data` theo một dạng duy nhất, frontend vẫn chạy đúng
nhờ lớp phòng thủ trên — nhưng nên đối chiếu lại với `API_CONTRACT.md`
khi file đó có.

## Empty state / lỗi

- `unavailable` khác null, hoặc fetch lỗi / trả về không phải JSON →
  hộp đỏ "Không lấy được dữ liệu — \<lý do\>" + nguồn.
- **`data` từng phần + `unavailable` (quy tắc của `envelope.py`): render
  phần đọc được, hiện lý do thiếu dưới dạng cảnh báo vàng "Lưu ý: …"
  ngay trên bảng — không giấu data.** Ví dụ: DB down nhưng YAML còn thì
  màn Missions vẫn hiện 2 mission kèm cảnh báo "DB: …"; `/api/health`
  vẫn hiện status `degraded` + từng check kèm lý do.
- `data` rỗng → hộp "Chưa có dữ liệu / Chưa có …" + ghi chú "đây là trạng
  thái bình thường, không phải lỗi" khi phù hợp.
- LLM usage, audit log, LTM, phê duyệt phá hoại (`/permissions`) chưa có
  endpoint trong contract kỳ 1 → hiện hộp "Chưa có dữ liệu qua API kỳ 1"
  với nguồn DB tương ứng, không hiện số giả.

## Quyết định đã áp dụng (2026-12-09)

- **F11 duyệt bằng card Lark — UI chỉ xem.** Không nút Duyệt/Từ chối,
  không gọi API approve/deny. Mockup gốc
  (`.../giao-dien-quan-ly-agent-harness/mockup.html`) đã được cập nhật
  theo đúng quyết định này (xem báo cáo bàn giao).
- Todo: chỉ show list, không thêm/sửa.
- Không hard-code số liệu mẫu vào UI thật — mọi số đều từ API; các bảng
  tham chiếu theo code (rules resolve_mission, beat, skill map, env split)
  được ghi rõ là "theo code", không phải dữ liệu live.

## Kiểm tra (đã chạy trên VM, không có trình duyệt)

- `node --check` trên JS tách từ `index.html`: OK.
- HTML parse (python `html.parser`): không tag thừa/thiếu.
- Harness Node (`/tmp/test_admin_ui.js`, không commit) chạy JS thật với
  DOM/fetch stub theo đúng shape backend: **38/38 checks pass** — 10 màn
  render đúng, todos, mission/exec detail, versions, bộ lọc fast-answer,
  3 dạng dữ liệu limits, partial-data (data + unavailable), empty mode
  và down mode.
- **Chạy thử backend thật** (`python -m services.admin_ui`, cổng 8937):
  `/` serve đúng `index.html`; 12/12 endpoint trả envelope. Dữ liệu thật
  từ YAML render đúng (missions, agents, limits, router rules, schedules
  loops, tools MCP, settings). DB/Redis/platform API down trên VM →
  frontend hiện đúng partial-data + cảnh báo (xem § Empty state).
  Harness Node chạy JS thật với fetch tới backend thật: missions/agents/
  router render bảng + cảnh báo, schedules hiện loops, tools-extra hiện
  `lark_list_tasklists`, health badge hiện `degraded`.
- **Lỗi backend phát hiện (không thuộc frontend, đã báo — ĐÃ SỬA, verify 2026-12-09):** với `no_proxy`
  mặc định của VM (chứa IPv6 bracket), 5 endpoint 500
  (`httpx.InvalidURL: Invalid port: ':1]'` từ `platform_get` —
  đúng quirk đã ghi trong `TOOLS.md`). Frontend xử lý được (hiện hộp
  "Không lấy được dữ liệu — Trả về không phải JSON (HTTP 500)"), nhưng
  nhánh backend đã sửa `platform_get` dùng `httpx.Client(trust_env=False)`
  (`services/admin_ui/sources.py:207`, client httpx duy nhất của service).
  Verify lại với env mặc định (không set `NO_PROXY` tay): 12/12 endpoint
  trả 200, 0 lỗi 500.
- Chưa verify bằng trình duyệt thật (VM không có Chrome) — cần mở thử
  trên máy có trình duyệt khi deploy.

## Backend (nhánh song song, 2026-12-09)

Backend serve file tĩnh này tại `/` và API đọc tại `/api/` — xem
`API_CONTRACT.md` (danh sách endpoint + shape response + ví dụ) và
`README.md` trong `services/admin_ui/` (cách chạy, port 8004).

Các alias đã thêm ở backend để khớp đúng key frontend đọc (cùng giá trị,
tên thứ hai): `/api/overview` có `pending_approval_todos`,
`executions_today_succeeded/_failed/_fast`, `worker_budget_decided`,
`warnings`; `/api/router` có `decisions`, `p95_latency_ms`,
`fallback_rate`, `execute_pct`, `config`, `recent_logs`; `/api/tools`
có `tools` (alias của `registry`); `/api/settings` có `secret`/`set`
(alias của `is_secret`/`is_set`).
