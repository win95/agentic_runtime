# Harness cho Agent Lark (`agent_lark_me`)

## Mục đích

Tài liệu này mô tả harness vận hành agent Lark **end-to-end**: một
tin nhắn đi từ Lark tới câu trả lời như thế nào, router và flow làm
gì, tool được cấp và tính ngân sách ra sao, loop chạy định kỳ thế nào,
và thêm một capability / flow / tool mới bằng những bước nào. Đây là
bản đồ vận hành; tài liệu tham chiếu cấu hình nằm ở
[agents-harness.md](../agents-harness.md) (khối `harness:` trong YAML,
load path, version, failure semantics).

## 1. Đường đi của một tin nhắn

```
Lark (WebSocket) → lark-frame → POST /executions (API, X-API-Key)
  → Celery run_execution → worker-lark → run_mission
  → mission graph: understand → capability → flow subgraph
  → deep agent (gọi tool) → reply trong thread
```

- **Frame** (`services/lark_frame/`): chỉ nhận text, bỏ tin của chính
  bot, group chỉ route khi có @mention, kiểm allowlist, giới hạn
  10 tin/phút/người gửi, `session_id = "lark-" + sha1(chat_id|open_id)[:16]`,
  dedupe sau khi enqueue thành công. Card action đi qua
  `route_message(via_card_action=True)` và bypass router nhanh.
- **API** (`POST /executions`): tạo Execution row + Celery task
  `run_execution` (timeout 5s ở frame). Worker nhận → load session
  history → `run_mission` → mission graph → lưu result + report
  (MinIO) + SSE + báo lỗi qua Lark khi FAILED.
- **Mission graph**: `understand_mission` (thuần Python, không LLM,
  không tool, không I/O — đọc mission + input, ghi field thiếu vào
  `errors` mà không dừng) → `route_after_understand`: autonomous thì
  đi thẳng `deep_agent`, deterministic/hybrid thì qua `capability` →
  flow subgraph → deep agent của flow đó.

## 2. Router nhanh (fast router) + route trong graph

Có **hai lớp routing**, không thay thế nhau:

- **Fast router (API, `POST /router/route`)**: 1 call model nhanh
  phân loại mỗi lượt chat trước khi vào worker. Model:
  `harness.router.model` =
  `@cf/meta/llama-3.1-8b-instruct-fp8-fast` (đổi từ granite ngày
  2026-11-30 sau khi probe chứng minh granite phân loại 0/3 và
  hallucinate). Prompt gọn (compact, PR #16) + fix `reply_key`:
  `reply_key` chỉ được chọn khi decision là `fast_answer` VÀ câu trả
  lời soạn sẵn trả lời đúng lượt này; key greeting chỉ cho lời chào
  trơ trọi; validator loại `reply_key` lạc khi decision không phải
  `fast_answer`. Model lỗi/timeout/quá 3s → fallback `execute`
  (fail-open — không Workers Paid, không router qua proxy; quyết định
  2026-11-30 "Giữ fail-open"). Tin giữ tối đa 20s (`hold_seconds`),
  tối đa 5 lượt chờ; hết hạn thì flush thành 1 execution gộp, lượt
  trước nằm trong `router_prior_turns` (message chỉ giữ lượt mới
  nhất — Layer-1 giới hạn mọi string field 500 ký tự, tổng JSON
  ≤ 8.192 ký tự). Router trả `router_flow` làm gợi ý; graph validate
  lại, không tin mù.
- **Route trong graph** (node `route` trong skill map): LLM của agent
  tự chọn flow theo `goal` + `branches` trong `skills/agent-lark/SKILL.md`.
  Không còn routing bằng keyword/regex (bỏ từ PR #15).

## 3. Mission + agent (YAML là nguồn sự thật cho config)

| File | Nội dung chính |
|---|---|
| `seeds/missions/agent_lark_me_mission.yaml` | `capabilities`, `harness:` (router, loops, tool_budget, security), `tool_budget.tools` |
| `seeds/agents/agent_lark_me.yaml` | `allowed_tools` (9 tool tự viết), `system_prompt`, `model` |

- **`capabilities`** (mission): `lark_messaging`, `lark_tasks`,
  `lark_calendar`, `lark_sync`, `lark_base`. Capability quyết định
  tool nào được load: MCP tool chỉ load khi capability của nó nằm
  trong mission (`mission_uses_mcp_tools`); tool tự viết chỉ dùng
  khi capability khớp.
- **`allowed_tools`** (agent, 9 tool tự viết — chỉ tool tự viết mới
  nằm đây; tool MCP **không** nằm trong danh sách này):
  `lark_create_group`, `lark_send_message`, `lark_send_card`,
  `lark_add_members`, `lark_reply_message`, `lark_update_group`
  (6 ghi, capability `lark_messaging`) + `lark_upload_image`
  + `lark_calendar_freebusy` + `lark_sync_tasklist_members`.
- **`tool_budget.tools`** (mission, 8 tên tự viết) + `max_result_tokens`:
  bỏ pin → tự suy ra từ tỉ lệ cửa sổ (~36,6%, 93.750 token ở 256.000);
  `0` = tắt, `> 0` = ghi đè. **MCP tool không nằm trong danh sách
  này** mà vẫn bị tính ngân sách qua `mcp_budget` (xem §5).
- **Seed là cầu nối YAML → DB**: `make seed` upsert mission/agent/
  schedule, snapshot AgentVersion; runtime chạy từ DB snapshot, YAML
  đổi mà không seed thì không có hiệu lực. Model/config pin vào
  AgentVersion lúc seed → đổi model phải seed lại + restart worker.

## 4. Skill map + flows

`skills/agent-lark/SKILL.md` (map `route` → các flow). Mỗi flow có
`goal` + danh sách `tools` riêng — deep agent của flow đó **chỉ**
được gọi đúng các tool trong danh sách (map parser loại tool lạ với
cảnh báo; tool MCP được chấp nhận vì adapter load MCP trước khi parse
map và reset cache `known_tools`).

| Flow | Khi vào | Tools |
|---|---|---|
| `route` | Mọi lượt — chọn đúng 1 flow, không gọi tool | `[]` |
| `alert-create` | User ra lệnh báo sự cố | `lark_create_group`, `lark_add_members` |
| `alert-send` | Sau khi tạo group sự cố | `lark_send_message` |
| `task-query` | Hỏi về task/tasklist | `lark_list_tasklists`, `lark_list_tasklist_tasks`, `lark_get_task`, `lark_reply_message` |
| `card` | Yêu cầu gửi card | `lark_send_card` |
| `calendar-query` | Hỏi lịch rảnh/bận | `lark_calendar_freebusy`, `lark_reply_message` |
| `base-query` | Hỏi dữ liệu trong Base | `lark_list_base_tables`, `lark_search_base_records`, `lark_reply_message` |
| `answer` | Hỏi/chat chung | `lark_reply_message` |
| `alert-resolve` | Lệnh đã xử lý / bấm nút Đã xử lý | `lark_get_history`, `lark_send_message`, `lark_update_group` |
| `task-remind` | `mode == remind_tasks` (loop định kỳ) | `lark_list_tasklists`, `lark_list_tasklist_tasks`, `lark_get_task`, `lark_send_message` |
| `task-sync` | `mode == sync_membership` (loop định kỳ) | `lark_list_tasklists`, `lark_list_tasklist_tasks`, `lark_sync_tasklist_members` |

- **Scope tool** (`LarkAgent.scope_tool`, `runtime/agents/lark.py`):
  tool Lark chỉ chạm chat của chính run (chat input + group run tự
  tạo); `open_id` người hỏi được inject, không phải tham số model.
  Nhờ đó `lark_calendar_freebusy` chỉ đọc lịch của chính người đang
  chat, và nhắc task chỉ DM đúng chủ task đã đọc trong cùng lần chạy.
- **History**: `route_history_tokens: 0` (router chỉ thấy catalog);
  flow `answer` giữ `history_tokens: 1536` (số tuyệt đối; share `"3/32"` sẽ thành 24.000 ở cửa sổ 256k).
  Turn bị trim sẽ được encode vào LTM trước khi xóa (chỉ main agent).

  > Hiệu chỉnh 2026-12-08: router hiện có history, `route_history_tokens: 1024` (code + skills/agent-lark/SKILL.md). Con số 0 ở trên thuộc thời router mù lịch sử, không còn áp dụng.

## 5. Tools — tự viết vs MCP (tool split)

Từ 2026-12-01, cấu hình tool chia hai loại, quản lý khác nhau:

- **Tool tự viết (function calling):** quản lý bằng YAML —
  `allowed_tools` (agent) + `tool_budget.tools` (mission). Seed
  validate **to** (fail loudly) nếu tên thiếu hoặc là tên MCP.
  Gating: chỉ tool **ghi** mới bị `allowed_tools` chặn; tool **đọc**
  mở (capability khớp là đủ).
- **Tool MCP (đọc, từ server Lark chính thức):** lấy **đủ** từ server,
  chặn bằng cấu hình env map `LARK_MCP_TOOL_CAPABILITIES` (xem
  [lark-agent-setup.md](lark-agent-setup.md) §4). Tool không có
  mapping bị từ chối mặc định; server down → load trả `[]`, run tiếp
  tục degraded (fail-open ở bước load) — `make agent-check` phải báo
  DOWN + nêu đúng capability thiếu. MCP tool chỉ đọc (`read_only`).
- **`mcp_budget`:** kết quả tool MCP vẫn tính vào `max_result_tokens`
  chung (pool chia sẻ `tool_budget_tokens_used`), đồng thời cộng dồn
  vào subtotal `mcp_budget_tokens_used` (chỉ để theo dõi/log, không
  phải pool riêng — pool riêng sẽ cho MCP + builtin mỗi bên xài 6.000
  = 12.000, sai ý đồ). Hết pool thì chặn trước khi gọi; vượt pool thì
  cắt ngắn kết quả. Log 3 dòng (charged/truncated/blocked) đều mang
  subtotal `mcp_budget`.
- **Enforce layer thứ hai:** `runtime/hooks/builtin.py::enforce_layer`
  áp cùng luật origin như `registry.check` — sửa một chỗ phải sửa cả
  hai.
- **Kết quả MCP:** decode + shim cộng thêm key (`count`, `truncated`,
  `visibility_note`, `due` ISO) — không ghi đè shape gốc. Mỗi lần
  gọi chỉ 1 trang; agent tự phân trang bằng `page_token`.

## 6. Ngân sách token — cửa sổ 256.000 (Gemma 4 26B A4B)

`MAX_CONTEXT_TOKENS = 256.000` (catalog Cloudflare của
`@cf/google/gemma-4-26b-a4b-it`). Hai loại ngân sách trong
`runtime/context_budget.py`: **tỉ lệ cửa sổ** (đổi cửa sổ thì ăn theo)
và **trần cố định** (không phình theo cửa sổ vì phình = tốn tiền /
chậm / nới giới hạn bảo mật). Các số là *trần*, một lượt chat Lark
thường chỉ dùng ~5–6k token prompt.

| Hạng mục | Cơ sở | Giá trị |
|---|---|---|
| System prompt | 1/32 | 8.000 |
| Tool definitions | 1/16 | 16.000 |
| Skills | 1/16 | 16.000 |
| Retrieval | 1/4 | 64.000 |
| History (turn của run + session + LTM) | 1/4 | 64.000 |
| Live turns (danh nghĩa) | 3/32 | 24.000 |
| KV cache | 1/16 | 16.000 |
| Tool result (`TOOL_RESULT_SHARE`) | 375/1024 (~36,6%) | 93.750 |
| **Auto-trim (80% cửa sổ đầy)** | 4/5 | **204.800** |
| Execution input | cố định | 2.048 (= 8.192 byte, giới hạn abuse) |
| **Output reserve (`max_tokens`)** | cố định | **8.192** (reasoning + tool call; 5/32 sẽ là 40.000) |
| Session history (mặc định) / LTM | cố định | 2.048 / 512 |
| Route instruction | cố định | 2.048 |
| Router prompt / history | cố định | 1.024 / 307 |

Session history của agent ghim trong YAML bằng **số tuyệt đối**
(`max_turns: 10, max_tokens: 4096`); chuỗi share `"1/4"` giờ là 64.000.

**Reasoning theo vai trò** (`runtime/llm_factory.py`, luôn gửi tường
minh `chat_template_kwargs.enable_thinking`): router = tắt (cố định),
agent chính (kể cả remind/sync) = `AGENT_LLM_ENABLE_THINKING` (mặc
định bật), mọi lời gọi khác (flow route classifier, retrieval
expansion) = `LLM_ENABLE_THINKING` (mặc định tắt).

`AGENT_LLM_THINKING_MODE` (`auto` | `always` | `first_turn` | `off`,
mặc định `auto`) quyết định agent suy luận ở lượt nào của một vòng
tool. `auto` = bật mọi lượt và để Gemma tự điều chỉnh độ sâu suy
luận (lượt dễ chỉ ~0–20 token; đo 2026-12-03), đồng thời kẹp
`max_completion_tokens` ở `AUTO_THINKING_MAX_TOKENS` (2.048) để một
lượt không runaway hết reserve 8.192. `always` = bật mọi lượt, đủ
reserve. `first_turn` = bật cho tới khi request đã có kết quả tool
(`role=tool`), các lượt sau tắt. Cloudflare không có mức
`reasoning_effort` số cho Gemma, và thêm tool/cờ để agent "xin suy
luận lượt sau" không sạch hơn `auto` (thêm tool, model có thể quên
hoặc xin suốt). Trace MLflow chỉ hiện cờ tĩnh (`invocation_params`);
mỗi lượt có log `llm thinking=<bool> policy=<mode> in_tool_loop=<bool>`.

**Built-in deepagents bị ẩn cho Lark:** `LarkAgent.hidden_builtin_tools`
(`ls`, `read_file`, `write_file`, `edit_file`, `delete`, `glob`, `grep`,
`task`) bị `_ToolExclusionMiddleware` ẩn khỏi request model và chặn lúc
gọi — bớt ~10,5k ký tự (~2k token input) mỗi lượt. Khai báo theo class
agent (không cần reseed); agent khác mặc định giữ nguyên built-in;
`harness.builtin_tools.deny` của mission vẫn ẩn cả 9.

**Cơ chế auto-trim:** hook `before_model` chạy trước mỗi lần gọi
model; khi tổng prompt vượt 80% cửa sổ (204.800 token), trim các turn
cũ nhất (đã encode vào LTM trước) cho tới khi vừa. Nếu không còn turn
nào trim được mà tổng vẫn vượt → log cảnh báo, run vẫn tiếp tục
(trim không bao giờ làm fail run). Log phân biệt trigger nào đang
siết ("total prompt ~X -> ~Y tokens vs 80% window cap 204800").

**Lưu ý đã thấy live:** thêm tool làm `tool_definitions` vượt ngân
sách (1.223/1.024 sau khi thêm 2 tool Base) — chỉ cảnh báo, run vẫn
SUCCEEDED. `system_prompt` cũng vượt nhẹ (514/512, có từ trước).
Giá trị session-history lưu trong DB là số tuyệt đối đã resolve lúc
seed — đổi cửa sổ phải seed lại để tính lại.

> Hiệu chỉnh 2026-12-08: router caps trong bảng trên ghi "cố định" — thực tế chỉ `ROUTER_PROMPT_TOKENS` (1.024) là trần cố định; `ROUTER_HISTORY_TOKENS` (307) là share 3/10 của trần đó (audit-ratio, `runtime/context_budget.py:145,201-204`). Session history hiện ghim tuyệt đối 4096 cho `agent_lark_me` (và `agent_lark_worker` / `admin_bot` sau quyết định C9 cùng ngày); chuỗi share `"1/4"` = 64.000 ở cửa sổ 256k, không còn dùng.

## 7. Loops (vòng lặp định kỳ)

| Loop | Cron | Việc làm |
|---|---|---|
| `loop_lark_me_remind_weekday` | `0 2 * * 1-5` (09:00 thứ 2–6) | Nhắc task chưa xong: đọc tasklists → lọc → 1 DM mỗi chủ task |
| `loop_lark_me_sync_membership` | `5 2 * * 1-5` (09:05 thứ 2–6) | Đồng bộ membership tasklist vào bảng `tasklist_memberships` (user-service DB) |

- Cả hai được seed ở trạng thái **DISABLED**; bật bằng API sau khi
  chạy tay 1 lần và kiểm tra output. `preserve_input_keys` giữ giá
  trị đã lưu khi seed lại (vd `recipients` của loop remind).
- **Phạm vi nhắc:** chỉ DM chủ task đã đọc trong cùng lần chạy
  (+ `fixed_user`/`fixed_chat` trong input). Không DM người được
  giao task đã xong, không DM người lạ.
- **Đồng bộ an toàn:** đọc lỗi/trang dở thì từ chối sync (fail-closed);
  đọc sạch 0 task mà DB đã có thành viên thì endpoint trả **409**
  (không sync về rỗng) — tasklist trống thật phải xóa trực tiếp trong DB.
  Lần chạy sync **không gửi tin nhắn nào** — có tin xuất hiện là bug.
- Beat chạy `run_due_schedules` mỗi 60s; dispatcher không bao giờ
  dispatch trùng.

## 8. Thêm capability / flow / tool mới

1. **Tool tự viết:** viết tool trong `runtime/tools/` → thêm tên vào
   agent `allowed_tools` (+ mission `tool_budget.tools` nếu muốn tính
   ngân sách) → `make seed-agent` → test tay.
2. **Tool MCP đọc mới:** thêm tool vào `-t` của service `mcp-tools`
   (cả hai file compose) **và** thêm entry vào
   `LARK_MCP_TOOL_CAPABILITIES` (`.env` + `.env.example`, với
   `capability` + `as` + `read_only` + `timeout_seconds`) → thêm
   capability đó vào mission `capabilities` → `make seed` → restart
   `worker-lark` + `mcp-tools` → manual test (tool phải xuất hiện
   trong inventory của `make agent-check`).
3. **Flow mới:** thêm node + branch vào `skills/agent-lark/SKILL.md`
   (đặt branch trước branch `answer` chung chung) → `make seed` →
   manual test (plan trace phải ghi `visited <flow-mới>`).
4. **Capability mới:** thêm vào mission `capabilities`; nếu là MCP
   thì phải có entry trong env map (không thì `mission_uses_mcp_tools`
   vẫn false và tool không load).

## 9. Giới hạn đã biết (chưa làm)

- Router mù lịch sử (`route_history_tokens: 0` — đánh đổi có chủ ý).

  > Hiệu chỉnh 2026-12-08: router hiện có history, `route_history_tokens: 1024` (code + skills/agent-lark/SKILL.md). Con số 0 ở trên thuộc thời router mù lịch sử, không còn áp dụng.
- Fast router chưa có số đo trên fp8-fast + prompt gọn (số 4/4 của
  tran đo bằng qwen3-8b qua proxy LiteLLM) — cần re-probe sau khi
  seed + restart (3 prompt P1/P2/P3, khung giờ quota sáng sớm).
- `lark_send_card` ngoài cap dẫn xuất từ context (remind run 16 + 2 = 18).
- Calendar fallback có thể truyền `user_id`/`union_id` làm
  `user_open_id` (Lark từ chối — phải dùng `_sender_open_id()`).
- `task:task:read` (chi tiết task) chưa có lần gọi live nào.
- Drill server-down (`stop mcp-tools` → `make agent-check` báo DOWN)
  chưa chạy trên máy tran.
