# Mission runtime

**Mission runtime là công việc đang làm dở của một mission trong một session.**
Mission nói *làm gì*, execution là *một lần chạy*; mission runtime nằm ở giữa và
giữ kế hoạch (todo) cùng trạng thái làm việc (work state), để lần chạy sau làm
tiếp được việc của lần chạy trước.

Code chính: `runtime/mission_runtime.py` (khái niệm, luật thuần),
`app/services/mission_runtime_service.py` (đọc/ghi DB, chế độ active),
`runtime/agent_node/mission_runtime_io.py` (nạp và lưu quanh một lần chạy).

## Khi nào có mission runtime

| Đường chạy | Có mission runtime? |
|---|---|
| Execution chạy trên worker (`POST /executions`, `/threads/{id}/runs`, schedule, router) | Có. Worker tạo hoặc nối runtime trước khi chạy graph |
| `POST /chat` (mission `lark_assistant`, `runtime/chat.py`) | Không. Không có execution, todo hay work state |

`lark_research` chạy trên worker nên có dòng runtime, nhưng
`runtime/research.py` không dùng todo.

Hiện chưa mission nào trong `seeds/missions/` bật router, flow, worker subagent,
`setup_todos` hay chế độ active. Các phần đó bật theo từng mission.

## Ba tầng

| Tầng | Là gì | Định danh | Lưu ở |
|---|---|---|---|
| **Mission** | Định nghĩa tĩnh: mục tiêu, skill, tool, giới hạn, agent | `mission_id` | `seeds/missions/*.yaml` → bảng `missions` |
| **Mission runtime** | Công việc của mission đó trong một session | `(session_id, mission_id, generation)` | `mission_runtimes`, `mission_runtime_todos` |
| **Execution** | Một lần chạy: một lượt chat, một lần theo lịch, một lần bấm card | `execution_id` | `executions`, `execution_results` |

- Một session gắn với một agent và một mission ([`sessions.md`](sessions.md)). Khi
  công việc cũ hết hạn hoặc đã đóng, cùng session đó có generation mới.
- `executions.mission_runtime_id` cho biết lần chạy thuộc runtime nào.
- Mission runtime không phải session (nơi hội thoại), không phải checkpoint
  (trạng thái graph của một lần chạy), không phải Schedule (giờ chạy cố định).

## Bất biến

1. Chưa xác định được mission thì hỏi lại người dùng, không đoán rồi chạy.
2. Chưa xác định được runtime thì không gọi worker/subagent.
3. Mỗi runtime có đúng một todo list; mọi execution của nó dùng chung list đó.
4. Work state mang kế hoạch và ngữ cảnh, không mang sự thật hiện tại: dữ liệu
   sống phải đọc lại bằng tool trước khi hành động.
5. Lỗi khi đọc hay ghi mission runtime không làm hỏng execution, chỉ ghi log.

## Vòng đời

`resolve_runtime_for_turn` chạy ở đầu mỗi execution:

| Runtime mới nhất của `(session, mission)` | Kết quả |
|---|---|
| Chưa có | Tạo generation 1 (`created`) |
| `active`, hoạt động cuối trong `MISSION_RUNTIME_SESSION_MAX_AGE_DAYS` ngày | Làm tiếp (`continued`) |
| `active` nhưng quá hạn | Chuyển sang `expired`, tạo generation mới |
| `completed`, `deactivated` hoặc `expired` | Tạo generation mới |

Generation mới bắt đầu với work state rỗng và `setup_todos` của mission. Todo của
generation cũ được giữ lại để tra cứu.

**Lịch sử hội thoại.** Worker chỉ nạp các lượt thuộc generation hiện tại.

**Thread của checkpointer** theo generation, không theo execution:
`{session_id}:{mission_id}` cho generation 1, thêm `:g{n}` cho generation sau.
Lần chạy không có session dùng `execution_id`. Checkpoint chỉ được chạy tiếp khi
chính execution đó đã ghi nó; lượt mới trên cùng thread luôn chạy từ đầu
(`runtime/mission_graph.py`).

**Tiếp tục công việc** luôn là một execution mới trong cùng runtime. Execution đã
`SUCCEEDED`, `FAILED` hay `CANCELLED` không mở lại. Ngoại lệ là `INTERRUPTED`:
execution đó được chạy tiếp tại chỗ ([`interrupt.md`](interrupt.md)).

## Router và gate

### Lớp 1: router

`POST /router/route` chạy khi mission bật `harness.router.enabled` (mặc định
tắt). Router tắt hoặc lỗi thì frame gửi thẳng execution.

```text
understand → resolve_mission → write_plan → execute
```

Router cũng có thể trả lời nhanh (`fast_answer`) hoặc gom tin (`hold`).

`resolve_mission` chỉ dùng luật, không gọi model, theo thứ tự:

1. `mode` trong input có trong catalog của mission.
2. Lượt flush của tin đang gom.
3. `mission_id` trong card action.
4. Mission đã gắn với session trong Redis (`router:mission-binding:{session_id}`,
   giữ 7 ngày). Gắn với mission khác thì hỏi lại và nêu tên mission đó.
5. Catalog chỉ có một mission.

Không khớp luật nào thì hỏi lại. Mỗi request chỉ nạp một mission; router không tự
chuyển sang mission khác.

Trước khi tạo execution, `runtime/router/task_gate.py` kiểm tra flow chạy được,
flow `resume` đã có lượt trước, và input khớp `input_schema`. Không đạt thì hỏi
lại.

`write_plan` tạo 3–7 bước bằng luật (từ `execution.setup_todos`, ý định, flow,
bước kiểm tra và trả lời) rồi ghi vào todo list, bỏ qua bước trùng nội dung. Bản
ghi gọn `{mission_id, session_id, thread_id, source}` đi theo
`input["mission_runtime"]`.

### Lớp 2: hook

`HookMiddleware` (`runtime/hooks/middleware.py`) chặn tool `task` khi:

- runtime chưa xác định: input không có bản ghi từ router, `mode`, `card_action`
  hay `incident_ref`. Vì vậy một `POST /executions` trơn không gọi được subagent;
- `subagent_type` không phải `general-purpose` hay mục nào trong
  `execution.subagents`;
- worker đã hết ngân sách riêng.

## Worker subagent

Mission khai báo agent phụ trong `execution.subagents`. Runtime dùng mục đầu tiên
có `agent_id`; agent đó phải có version đang bật.

- Agent chạy tự do: worker được dựng ngay từ đầu.
- Flow: chỉ dựng khi flow được chọn có liệt kê tool `task`. Dựng không được thì
  lượt đó dừng và báo lỗi, không trả lời thay.
- Worker dùng chung ngân sách tiền của lần chạy (`COST_CAP_EXECUTION_USD`) với
  agent chính, cộng thêm giới hạn riêng `MISSION_RUNTIME_WORKER_*`. Mission đổi
  giới hạn riêng bằng `execution.worker_budget`. Giới hạn tính cho cả lần chạy,
  không phải từng lần gọi `task`.
- File worker ghi ra được tự tải lên MinIO khi worker kết thúc, tối đa 10 file một
  lần chạy (`runtime/worker_upload.py`), và trả về trong `worker_files`.

## Todo

Mỗi todo có nội dung, trạng thái, thứ tự và nguồn gốc (`setup`, `agent`,
`approved`). Trong một runtime, nội dung không được trùng (so bằng hash).

| Trạng thái | Nghĩa |
|---|---|
| `pending`, `in_progress` | Còn phải làm |
| `completed` | Agent báo đã xong |
| `pending_approval` | Agent đề xuất, chờ người duyệt |
| `rejected` | Người duyệt từ chối |

Agent thấy todo đang mở trong prompt và cập nhật bằng `write_todos`. Cuối lần
chạy, `sync_todos_from_agent` gộp list của agent vào DB:

- trạng thái chỉ đi tới, không lùi;
- todo mà agent không nhắc tới vẫn giữ nguyên;
- thứ tự của agent được áp dụng cho các todo mà nó nhắc tới;
- việc ngoài `setup_todos`, hoặc vượt `MISSION_RUNTIME_TODO_MAX`, thành
  `pending_approval`.

**Duyệt bằng card Lark.** Có `chat_id` thì mỗi đề xuất gửi một card với nút
`todo_approve` / `todo_reject`. Bấm nút tạo một execution chỉ ghi quyết định,
không chạy agent (`runtime/agent_node/todo_approval.py`). Quyết định bị bỏ qua khi
card thuộc chat khác, todo không còn chờ duyệt, runtime đã đóng hoặc list đã đầy.

## Work state

Lưu cuối mỗi lần chạy vào `mission_runtimes.work_state` và hiện cho lần chạy sau:

| Trường | Nội dung |
|---|---|
| `artifacts` | Tối đa 10 file gần nhất, chỉ file có MinIO key hoặc URL |
| `last_outcome` | Kết quả lần trước, tối đa 2.000 ký tự |
| `last_execution_id` | Execution đã ghi trạng thái này |

- Artifact lấy từ `files` trong kết quả, nên mission phải khai báo `files` trong
  `output_schema`.
- Cả khối không vượt `MISSION_RUNTIME_WORK_STATE_MAX_CHARS`; vượt thì cắt kết quả
  cũ trước, rồi tới artifact cũ nhất.
- Quá `FRESHNESS_WORK_STATE_MAX_AGE_DAYS` ngày thì khối có dòng nhắc là dữ liệu cũ.

## Chế độ active

Runtime active tự làm hết todo mà không chờ tin nhắn. Bật tắt bằng API key:

| Endpoint | Việc |
|---|---|
| `GET /mission-runtimes/active` | Liệt kê runtime đang active |
| `POST /mission-runtimes/{id}/activate` | Bật. Runtime `expired` trả 409. Bật lại thì đếm chu kỳ từ đầu |
| `POST /mission-runtimes/{id}/deactivate` | Tắt, có thể kèm `{"reason": "..."}` |

**Round** là một execution làm một todo (`mode: active_round`). **Chu kỳ** là chuỗi
round liên tiếp cho tới khi hết việc.

1. Beat chạy `tick_active_runtimes` mỗi `MISSION_RUNTIME_ACTIVE_TICK_MINUTES`
   phút. Mỗi runtime có một khóa Redis; không lấy được khóa thì bỏ qua lượt đó.
2. Tick gửi round đầu tiên. Round xong thì worker gửi luôn round kế tiếp, không
   chờ tick.
3. Chu kỳ kết thúc khi list hết việc, đủ số round tối đa, hoặc mọi todo còn lại
   đều bị kẹt. Runtime nghỉ rồi mở lại `setup_todos` cho chu kỳ sau.
4. Runtime tự tắt khi đủ số chu kỳ (`max_cycles_reached`), hoặc khi chu kỳ mới
   không có việc và không có gì chờ duyệt (`setup_exhausted`).

Dùng một beat task quét thay cho vòng lặp trong task, vì task Celery có giới hạn
thời gian và execution chạy quá lâu bị đánh `FAILED`.

**Todo bị kẹt** không được gửi tiếp cho tới chu kỳ sau. Todo bị coi là kẹt khi hai
round liên tiếp dừng vì hết ngân sách, hoặc
`MISSION_RUNTIME_ACTIVE_NO_PROGRESS_LIMIT` round liên tiếp không tiến triển. Todo
hết ngân sách nhưng có tiến triển được tăng ngân sách worker 1,5 lần ở chu kỳ sau.

**Trần tiền ngày.** Chạm `COST_CAP_MISSION_DAY_USD` hoặc `COST_CAP_ACCOUNT_DAY_USD`
thì round tạm dừng tới hôm sau và `POST /chat` trả 429; execution khác, kể cả theo
lịch, vẫn chạy với ngân sách nhân `COST_CAP_DEGRADED_WORKER_BUDGET_RATIO`.

## Cấu hình

Khai báo ở `infra/config.py`, đổi bằng biến môi trường:

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `MISSION_RUNTIME_SESSION_MAX_AGE_DAYS` | `1` | Không hoạt động quá số ngày này thì mở generation mới |
| `MISSION_RUNTIME_TODO_MAX` | `20` | Trần todo khi agent đề xuất hoặc người duyệt |
| `MISSION_RUNTIME_WORK_STATE_MAX_CHARS` | `8000` | Cỡ tối đa của work state |
| `FRESHNESS_WORK_STATE_MAX_AGE_DAYS` | `1.0` | Tuổi work state bắt đầu bị nhắc là cũ |
| `MISSION_RUNTIME_WORKER_MAX_TOOL_CALLS` | `100` | Tool call của worker trong một lần chạy |
| `MISSION_RUNTIME_WORKER_MAX_RESULT_TOKENS` | `0` | Token kết quả tool của worker; `0` = tắt |
| `MISSION_RUNTIME_ACTIVE_TICK_MINUTES` | `5` | Nhịp quét của beat |
| `MISSION_RUNTIME_ACTIVE_CYCLE_REST_MINUTES` | `60` | Nghỉ giữa hai chu kỳ |
| `MISSION_RUNTIME_ACTIVE_MAX_CYCLES` | `5` | Số chu kỳ trước khi tự tắt |
| `MISSION_RUNTIME_ACTIVE_MAX_TODOS_PER_CYCLE` | `20` | Số round tối đa một chu kỳ |
| `MISSION_RUNTIME_ACTIVE_NO_PROGRESS_LIMIT` | `3` | Số round không tiến triển trước khi coi là kẹt |
| `COST_CAP_EXECUTION_USD` | `0.50` | Ngân sách một lần chạy, gồm cả worker |
| `COST_CAP_MISSION_DAY_USD` | `5.0` | Trần một ngày của một mission |
| `COST_CAP_ACCOUNT_DAY_USD` | `20.0` | Trần một ngày toàn hệ thống |

## Giới hạn hiện tại

- Execution lỗi không tự chạy lại; tiếp tục bằng một lượt mới.
- Execution `INTERRUPTED` để quá hạn session thì không duyệt tiếp được, vì lượt
  chạy tiếp rơi vào thread của generation mới.
- Runtime tắt vì đủ chu kỳ thì lượt sau của người dùng bắt đầu generation mới,
  không còn work state cũ.
- Khi router tắt hoặc lỗi, execution gửi thẳng không gọi được subagent.
- Agent đề xuất lại đúng nội dung đã bị từ chối thì lần đồng bộ todo đó không lưu
  được, kể cả các todo vừa xong.
- Chế độ active chỉ hợp với mission nhận được input của round. `lark_research` bắt
  buộc có `topic` nên không chạy được ở chế độ này.
