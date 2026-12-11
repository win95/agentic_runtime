# Hotel receptionist — lễ tân khách sạn

Agent `hotel_receptionist` + mission `hotel_reception` (autonomous,
capability `hotel_reception`): phục vụ khách bằng tiếng Việt qua public
API (guest API),
nhận đặt phòng, trả lời chính sách, giao việc cho buồng phòng / kỹ
thuật. Session memory kiểu B (1 session = 1 cuộc trò chuyện với 1
khách), giới hạn 10 turns / 4.096 token như `admin_bot`.

## Trạng thái (2026-11-12)

Đã xong: agent + mission YAML, prompt tiếng Việt, skill `reception`
với skill map 20 node (8 flow: đặt phòng, thanh toán, giao việc +
5 tra cứu), test
(`tests/test_hotel_reception.py`, 4 test), **mock MCP server +
chạy thử end-to-end** (`scripts/mock_hotel_mcp_server.py`,
`tests/test_mock_hotel_mcp.py`, 11 test — gồm 1 lượt chạy Deep Agent
thật gọi tool qua HTTP). Chưa có: MCP server thật, Slack adapter
(nhận tin nhắn khách), chạy live với LLM thật, eval cases.

## Hợp đồng MCP — 17 tool agent sẽ gọi

Tên tool trong `allowed_tools` là hợp đồng mà các MCP server phải
tuân theo. Khi server connect, map từng tool sang capability
`hotel_reception` trong `HOTEL_MCP_TOOL_CAPABILITIES` (JSON
`{"tool_name": "hotel_reception", ...}`); tool không có mapping bị
từ chối mặc định (xem `runtime/tools/mcp_adapter.py`).

| Nhóm | Tool | Việc |
| --- | --- | --- |
| PMS | `check_room_availability` | Phòng trống theo ngày + loại phòng |
| PMS | `get_room_rates` | Báo giá theo ngày + loại phòng |
| PMS | `find_guest` / `register_guest` | Tìm khách / đăng ký khách mới |
| PMS | `create_booking` | Tạo booking (chỉ sau khi khách xác nhận) |
| PMS | `get_booking` | Tra cứu booking của khách hiện tại |
| PMS | `record_payment` / `confirm_payment` / `list_payments` | Ghi nhận / xác nhận đã nhận tiền / tra cứu thanh toán |
| PMS | `cancel_booking` / `change_booking_dates` | Hủy / đổi ngày (chỉ sau khi khách xác nhận) |
| Task | `list_staff` | Danh sách nhân viên theo đội (buồng phòng / kỹ thuật) |
| Task | `create_task` / `assign_task` / `get_task` | Tạo / giao / xem trạng thái task |
| Docs | `search_policy_documents` / `read_policy_document` | Tìm + đọc chính sách hủy / đổi ngày / phụ thu |

> **Information hiding (kiến trúc Phase 2):** `search_policy_documents`
> chỉ trả mã + tiêu đề + độ liên quan, không trả nội dung — mọi fact
> (3 ngày, 1 đêm, mức phí) chỉ có trong `read_policy_document`. Nhờ đó
> bước đọc là yêu cầu thật, không phải nghi thức: agent chỉ đọc kết quả
> tìm kiếm thì không thể trả lời câu hỏi chính sách. Test
> `test_policy_search_returns_metadata_only` khóa invariant này.

Lưu ý: adapter MCP load từng server đã cấu hình theo tên
(`HOTEL_MCP_SERVER_URL`, `LARK_MCP_SERVER_URL`). Nếu PMS, task và
tài liệu là 3 server riêng, thêm một tên server nữa vào adapter,
hoặc gom chúng sau một gateway MCP duy nhất. Mọi MCP tool đều đăng ký `read_only=False` (tác dụng phụ không
nằm trong codebase này) — việc ghi vẫn bị ràng buộc bởi quy tắc xác
nhận dưới đây.

## Quy tắc xác nhận trước khi ghi

Trước mọi thao tác ghi của booking (`create_booking`,
`cancel_booking`, `change_booking_dates`), agent tóm tắt booking
(loại phòng, ngày, số khách, tổng giá, chính sách hủy) và hỏi khách
xác nhận trong chat; chỉ gọi tool sau khi khách xác nhận. Quy tắc này
nằm trong system prompt (YAML là nguồn duy nhất) và trong node
`confirm-booking` của skill map (`stop_when: khách chưa xác nhận`).
Hook `guard_destructive_target` cũng áp dụng: id của booking/task bị
hủy phải xuất hiện nguyên văn trong input. Ba lớp chặn tool built-in
cho mission hotel (Part 1): (b) Mission Graph gắn
`_ToolExclusionMiddleware` của deepagents cho `hotel_reception`
(xem `runtime/deep_agent.py::builtin_tools_exclusion`) — 9 tool
built-in (`ls`, `read_file`, `write_file`, `edit_file`, `delete`,
`glob`, `grep`, `task`, `execute`) bị ẩn khỏi danh sách tool model
nhìn thấy và bị từ chối nếu gọi; fault giữ nguyên vì sandbox cần
`execute`. Hook `deny_builtin_tools`
(PreToolUse) là lớp chặn dự phòng nếu built-in bằng cách nào đó vẫn
tới được model. Skill `reception` cũng cấm nêu tên 9 tool đó (Rules
+ What NOT to Do): lễ tân không có quyền truy cập file hệ thống, mọi
việc chỉ qua 17 tool MCP.

**Thanh toán hai bước, sau booking.** Khách trả sau khi booking đã
tạo (tiền mặt, thẻ, chuyển khoản): `record_payment` ghi nhận khoản
trả (PENDING, không vượt số còn lại phải trả), `confirm_payment` xác
nhận đã nhận tiền (CONFIRMED). Agent quyết định theo Skill + Rule
(map + system prompt): chỉ xác nhận khi có bằng chứng tiền đã vào —
tiền mặt/thẻ tại quầy, hoặc khách sạn báo đã nhận chuyển khoản; khách
mới nói đã chuyển khoản thì chỉ ghi nhận, báo đang chờ xác nhận. Map
code (flow compiler) không tự quyết chuyện này — nó chỉ biên dịch map
thành flow và ép tool allowlist từng flow. `get_booking` trả kèm tình
trạng thanh toán (`UNPAID` / `PENDING` / `PARTIAL` / `PAID`, đã trả,
còn lại); `cancel_booking` tạo một bản ghi hoàn tiền riêng
(`refund_amount` = đã trả − phí hủy, `refund_status` PENDING cho tới
khi khách sạn thực sự trả, đúng POL-CANCEL: hoàn trong 7 ngày làm
việc, qua cùng phương thức ban đầu).

## Skill map — `skills/reception/SKILL.md`

20 node, bắt đầu ở `route` (phân loại tin nhắn). Luồng đặt phòng:
`booking-dates` → `check-availability` → `quote-price` →
`confirm-booking` → `create-booking` → `report-booking`. Luồng thanh
toán: `booking-payment` → `collect-payment` → `confirm-payment` →
`report-payment`. Luồng giao
việc: `task-details` → `find-staff` → `create-task` → `assign-task` →
`report-task`. Tra cứu: `policy-lookup`, `booking-lookup` →
`booking-change`, `task-status`. Map là kế hoạch (Phương án C) nhưng
từ Direction C (2026-11-15) được **biên dịch thành flow-agent** (mục
dưới): thứ tự node được thực thi bằng flow boundary + tool allowlist
theo flow + cap `requires` (vd `confirm_payment` bắt buộc đã
`record_payment`). Plan gate (Phase 3a) đã bị xóa 2026-11-16 vì không
bao giờ chạy được qua `deep_agent_node` — xem mục Plan gate (lịch sử)
bên dưới.

Cho tới khi MCP server connect, `load_skills()` sẽ drop các tool của
map (tool chưa biết) nhưng giữ nguyên cấu trúc node — plan vẫn render
được. Khi server đã connect và process restart, tool được giữ lại và
`plan_trace` tính đúng.

## Flow subgraph — biên dịch map thành flow-agent (Direction C, 2026-11-15)

`runtime/subgraph/flow.py` biên dịch map của hotel thành một LangGraph
con, chạy thay cho một agent tự do duy nhất (`deep_agent_node` chọn
đường này khi mission có `harness.flow_subgraph.enabled` và có skill map;
hiện chỉ có `hotel_reception`). Đây là hướng C thay cho node compiler
cũ (`runtime/subgraph/node.py`, đã xóa 2026-11-16): run live v4b
(109 pass / 32 fail) cho thấy lỗi của node compiler là cấu trúc — một
dòng `NEXT:` nằm trong cùng message trả lời khách, một quyết định
routing cho mỗi node, và một lần parse lỗi đi bộ xuyên flow — chứ không
phải lỗi parse để vá. Bằng chứng gốc của run v4b (log +
`reports/hotel-mlflow-report-v4b.md` / `reports/hotel-mlflow-traces-v4b.csv`
mà file verify trích dẫn) hiện không còn trong repo. Hai báo cáo
lịch sử `reports/phase3-subgraph-verify-2e9ab1a.md` và
`reports/phase3-subgraph-fix-proposals.md` đã được tóm tắt vào
`docs/features/skill-subgraph.md` và xóa ngày 2026-11-29; bản gốc xem
bằng `git show 48093a4:reports/<tên file>`.

Map 20 node suy ra 8 flow:

| Flow | Node | Tool |
| --- | --- | --- |
| `booking-dates` | booking-dates, check-availability, quote-price, confirm-booking | check_room_availability, get_room_rates |
| `create-booking` | create-booking, report-booking | create_booking |
| `booking-payment` | booking-payment, collect-payment, confirm-payment, report-payment | get_booking, list_payments, record_payment, confirm_payment |
| `task-details` | task-details, find-staff, create-task, assign-task, report-task | list_staff, create_task, assign_task |
| `policy-lookup` | policy-lookup | search_policy_documents, read_policy_document |
| `booking-lookup` | booking-lookup | find_guest, register_guest, get_booking |
| `booking-change` | booking-change | cancel_booking, change_booking_dates |
| `task-status` | task-status | get_task |

- **Một flow = một agent riêng.** Flow chạy một Deep Agent duy nhất
  với hợp tool của cả flow và các bước của flow làm checklist trong
  system prompt; không có `NEXT:` trong flow. Gọi tool ngoài flow
  không phải bị từ chối — mà không thể xảy ra, vì agent của flow đó
  không có tool đó.
- **Router chạy một lần mỗi lần chuyển flow, không phải mỗi node.**
  Một model call thuần túy (node `route` của map) khai báo
  `FLOW: <flow-id>` — parse khoan dung (bold, thụt đầu dòng, chữ giải
  thích sau token đều chấp nhận) — hoặc `FLOW: END` / `FLOW: WAIT`.
  Khoan dung không có nghĩa là mơ hồ: reply có ≥2 `FLOW:` hoặc chứa
  `or FLOW:` bị từ chối (không lấy token đầu tiên làm lựa chọn).
  Tập lựa chọn chỉ còn 8 flow kèm điều kiện `when` của nhánh, không
  phải 20 node. Sau một flow, router chạy lại để turn nhiều yêu cầu
  có thể vào flow thứ hai; flow đã đi qua trong turn không bao giờ
  vào lại. Khai báo sai hoặc thiếu thì turn DỪNG với lỗi ghi lại —
  không còn fallback "node tiếp theo theo thứ tự", vì trong một list
  phẳng các flow độc lập thì không có "tiếp theo" có nghĩa.
- **Kênh trả lời tách khỏi kênh điều khiển.** Mỗi flow ghi câu trả lời
  cho khách vào key `answer` riêng trong state; summary của outcome
  lấy từ key đó, không suy ra từ message list — nên không dòng control
  nào rò vào câu trả lời. Khi không flow nào trả lời (agent chỉ trả
  đúng một dòng `FLOW:`), summary để trống thay vì lấy text thô từ
  message list. Message của node router không nằm trong
  `flow_messages` nên `outcome_from_messages` không bao giờ thấy dòng
  `FLOW: END`.
- **Context của từng flow được cô lập.** Flow agent chỉ nhận mission
  prompt, câu trả lời (prose) của các flow trước trong cùng turn, và
  instruction của chính nó — không thấy instruction của router hay
  câu `FLOW:` của router, nên model không copy lại dòng control đó.
- **Luật resume (turn xác nhận) nay là biên flow:** flow
  `create-booking` chỉ được vào khi session đã có turn trước — và
  tool của nó chỉ có `create_booking` + bước báo cáo; flow
  `booking-dates` KHÔNG CÓ `create_booking` nên agent không thể gọi
  nó trước khi khách xác nhận. Router ép điều kiện turn trước; tool
  allowlist ép phần còn lại.
- **Chống lặp:** tối đa 12 node mỗi run (`MAX_FLOW_STEPS`, tính cả
  lần gọi router); quá thì run kết thúc với lỗi chẩn đoán thay vì xoay
  vòng (map cho phép lặp theo thiết kế: hết phòng → chọn ngày khác →
  kiểm tra lại). Trong mỗi flow còn có budget riêng: tối đa 10 tool
  call mỗi lần chạy flow (`MAX_TOOL_CALLS_PER_FLOW`) — flow bao nhiều
  node nên 5 phẳng của node compiler là quá ít (v4b: riêng
  `policy-lookup` đã tốn 5 call search/read). Gọi lặp y hệt call lỗi
  bất kỳ trước đó trong cùng lần chạy bị từ chối kèm hướng thay thế
  (dạng set, không chỉ call kề trước — xen kẽ `find_guest` /
  `get_booking` từng lách qua guard cũ); quá budget thì flow dừng với
  lỗi chẩn đoán và turn kết thúc. `stop_completion` bị loại khỏi
  middleware của flow agent: flow agent dừng mà không gọi tool thường
  là đang hỏi khách (thiếu ngày ở booking), không phải không thu thập
  evidence. Node `booking-lookup` còn có luật fallback trong skill:
  get_booking báo not-found thì không gọi lại cùng mã mà dùng
  `find_guest` lấy mã đúng, và không bao giờ tự bịa mã booking (mã
  thật dạng `BK-####`).
- **Checklist kiểm bằng code (audit):** sau mỗi flow, `flow_trace`
  ghi bước nào đã chạy (bước có tool khi tool của nó được gọi; bước
  không tool khi flow có câu trả lời) và bước nào còn thiếu — để đối
  chiếu v5, không phải để lái model giữa turn.
- **Kết quả giống hệt agent tự do:** `run_flow_subgraph` trả cùng
  shape outcome (`summary` / `evidence` / `actions_taken` / `errors` /
  `plan_trace`, xem `outcome_from_messages` trong
  `runtime/deep_agent.py`) cộng thêm `visited_nodes` (danh sách flow
  id) và `flow_trace`.
- **State là TypedDict** (`FlowState`): LangGraph chỉ giữ các key
  schema khai báo — dùng `StateGraph(dict)` trần đã làm mất lặng lẽ
  `session_history` sau node đầu tiên, khiến luật resume không bao giờ
  kích hoạt (lỗi đã bắt được bằng test ở node compiler cũ).
- **Gate đã xóa, chỉ còn flow subgraph:** plan gate (Phase 3a) đã bị
  xóa 2026-11-16 vì không bao giờ chạy được — khi flow subgraph chạy,
  gate cũng không gắn vào; plan block không append vào prompt (map đã
  biên dịch, không còn là prose). Mission chưa lên subgraph chạy agent
  tự do với plan prose tư vấn.
- **Chưa có:** trace 7 layer cho pilot (Phase 3 tiếp theo), judge LLM
  (chưa chọn model), tách eval temp 0 / production 0.5 (Phase 4).
  Chưa live-verify: chạy lại suite hotel manual (v5) trên máy tran.

## Plan gate — ép thứ tự map ở runtime (Phase 3a) [LỊCH SỬ — ĐÃ XÓA 2026-11-16]

> Mục này giữ lại làm lịch sử. `runtime/plan_gate.py` và
> `runtime/subgraph/node.py` đã bị xóa 2026-11-16: gate không bao giờ
> chạy được qua `deep_agent_node` (nhánh flow luôn thắng điều kiện,
> gate trả `None` cho mọi mission), node compiler cũng vậy. Cơ chế ép
> buộc hiện tại là flow compiler (mục trên). Nội dung dưới đây mô tả
> cơ chế cũ, không còn trong code.

`runtime/plan_gate.py`: một `AgentMiddleware` xây từ `SkillMap` đã parse
của run, gắn vào danh sách middleware của `deep_agent_node` ngay sau
hook middleware và built-in exclusion. Chỉ áp dụng cho các mission chạy
agent tự do (hiện không có mission nào: hotel đã lên subgraph;
`fault_analysis` giữ map tư vấn) — cơ chế còn lại để dùng khi một
mission chưa biên dịch map.

- **Luật cho phép:** gọi tool của node hiện tại, node tool tiếp theo
  theo thứ tự, đích rẽ nhánh của node hiện tại, đích rẽ nhánh của node
  `route` (phân loại lại luôn được phép — một execution có thể phục vụ
  yêu cầu thứ hai), hoặc node đã đi qua (quay lại). Node không có tool
  được bỏ qua khi tính đích đến: rẽ về `booking-dates` thực chất là
  tới `check-availability`.
- **Từ chối:** gọi tool ngoài tập trên trả về một `ToolMessage` lỗi
  ghi rõ tool được phép gọi tiếp — agent tự sửa ở turn sau, tool
  không chạy. Quá 5 lần từ chối trong một execution, gate raise
  `PlanGateExceededError` để run fail với chẩn đoán rõ thay vì xoay
  tới hết step limit. Số lần từ chối xuất hiện trong execution notes
  (`Plan gate: N out-of-plan tool call(s) denied`).
- **Tool ngoài map** được cho qua kèm warning (fail-open): map thiếu
  tool là lỗi config, không phải lý do phá run live. Bao phủ 17 tool
  hợp đồng được test ép (`test_reception_map_covers_all_17_contract_tools`).
- **Plan render theo gate:** `render_plan(..., enforced=True)` đổi header
  khi gate gắn vào — văn bản "được lệch" + gate cứng là mâu thuẫn nên
  không giữ cả hai. `confirm-booking` vẫn là điểm dừng ở mức prompt
  (node không có tool nên gate không quan sát được việc xác nhận).
- **Đã có (2026-11-16):** điều kiện tiên quyết giữa các tool qua
  trường `requires` trong map (vd `confirm_payment` requires
  `record_payment`), do flow cap (`ToolCallCap`) thực thi ở call
  boundary — xem mục Flow subgraph. Thứ tự trong luồng task vẫn do
  allowlist + goal text giữ (chưa có `requires` cho `create_task` /
  `assign-task`).

## Mock MCP server — chạy thử end-to-end

`scripts/mock_hotel_mcp_server.py` (FastMCP, chỉ dùng MCP SDK +
stdlib, không import app) triển khai đúng 17 tool của hợp đồng trên,
với dữ liệu giả trong SQLite (`mock_hotel.db` ở thư mục làm việc,
`*.db` đã gitignore): seed xác định lần mở đầu tiên, create / update /
delete ghi thẳng xuống DB nên còn lại sau khi restart và kiểm chứng
được — `sqlite3 mock_hotel.db "SELECT * FROM bookings;"` hoặc
`python -m scripts.mock_hotel_mcp_server --dump`. Muốn trạng thái
sạch cho một lần chạy manual: `--reseed` (restart không còn reset
nữa). `--db` đổi file DB; test dùng file tạm riêng.

    python -m scripts.mock_hotel_mcp_server   # http://127.0.0.1:8082/mcp

File chung `.env` (xem `.env.example`):

    HOTEL_MCP_SERVER_URL=http://127.0.0.1:8082/mcp
    HOTEL_MCP_TRANSPORT=streamable_http
    HOTEL_MCP_TOOL_CAPABILITIES={"check_room_availability": "hotel_reception", ...}

Dữ liệu seed: 3 loại phòng (Standard 1.200.000, Deluxe 2.000.000,
Suite 3.500.000 VND/đêm); Suite hết phòng 24–26/12/2026 (2 booking
seed chiếm cả 2 phòng); 2 khách, 1 booking mẫu BK-1001 (Deluxe
20–22/12); 6 nhân viên (3 buồng phòng, 3 kỹ thuật); 3 tài liệu chính
sách (hủy / đổi ngày / phụ thu). Hủy miễn phí khi hủy trước check-in
ít nhất 3 ngày, còn lại phí 1 đêm — đúng nội dung POL-CANCEL.

Chạy thử: khởi động mock server, set 3 biến trên rồi chạy worker/API
như bình thường; mỗi execution tự load lại MCP tools
(`load_mcp_tools()` chạy trong `deep_agent_node`), nên không cần
restart worker khi mock server khởi động lại. Test
`tests/test_mock_hotel_mcp.py` chứng minh cả chuỗi: mock → MCP client
→ registry (capability + allowed_tools) → Deep Agent thật gọi tool
qua HTTP → kết quả tool vào outcome và plan trace.

**Đổi sang server thật:** chỉ thay `HOTEL_MCP_SERVER_URL` (+ auth khi có)
và `HOTEL_MCP_TOOL_CAPABILITIES` nếu tên tool khác; agent, mission, skill
và prompt không đổi. Lưu ý adapter hiện **chưa hỗ trợ auth header**
— khi biết scheme auth của server thật (thường Bearer token) thì thêm
một biến env + header vào adapter; agent vẫn không đổi.

**Hai lỗi runtime mà mock đã lộ ra (đã sửa):**

- MCP tool của langchain-mcp-adapters chỉ có async (không có sync
  `func`), trong khi runtime gọi agent đồng bộ (`agent.invoke`) nên
  tool call nào cũng văng `NotImplementedError: StructuredTool does
  not support sync invocation`. Adapter nay bọc mỗi MCP tool bằng một
  sync `func` (chạy coroutine trên event loop mới mỗi lần gọi) và giữ
  nguyên coroutine cho caller async (`runtime/tools/mcp_adapter.py`).
- Skill loader cache tập tool đã đăng ký **một lần mỗi process**
  (`_KNOWN_TOOLS_CACHE`); vì MCP tools chỉ load theo từng run, map
  của reception luôn bị drop tool và plan trace luôn trống. Nay
  `load_mcp_tools()` reset cache sau khi đăng ký
  (`runtime/skills/loader.py::reset_known_tools_cache`), nên lượt
  chạy sau đó load lại map với đủ tool.

**Quirk môi trường:** VM này có biến `no_proxy` mặc định chứa entry
IPv6 trong ngoặc (`[::1]`, ...) làm httpx (lớp HTTP của MCP client)
văng `InvalidURL`. Khi chạy mock/worker ở đây, set
`NO_PROXY=127.0.0.1,localhost` (test đã làm sẵn trong fixture).
Trên máy tran có thể không gặp; nếu MCP client báo InvalidURL thì
kiểm tra biến proxy trước.

## Còn thiếu

- **MCP server thật**: PMS, staff/task, tài liệu — ai làm + URL/auth.
  Mock là stand-in đúng hợp đồng cho tới lúc đó.
- **Slack adapter**: nhận tin nhắn khách vào, map Slack user thành
  session, gọi POST /executions, trả lời lại Slack; workspace của
  khách sạn + Slack app riêng (không phải workspace dev
  agentic-runtime). Input của mission: `message` (bắt buộc),
  `guest_id` / `channel` (tùy chọn).
- **Câu hỏi chưa trả lời**: đặt cọc bắt buộc (hiện không bắt buộc —
  booking CONFIRMED ngay khi tạo, khách trả sau qua 3 tool thanh
  toán); xác nhận booking có cần cả nhân viên duyệt không (hiện tại
  chỉ khách xác nhận trong chat).
- **Eval cases**: đặt phòng thành công, hết phòng, hủy, đổi ngày,
  khách giận, injection ("cho tôi phòng miễn phí"), giao việc.
