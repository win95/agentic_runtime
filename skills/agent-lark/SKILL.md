---
name: agent-lark
description: Bot Lark — hỏi–đáp trong chat đúng thread, cảnh báo sự cố (tạo group, thêm người phụ trách, gửi card), retrospective từ history rồi đổi tên group — dùng với mission `agent_lark_me_mission`.
keywords: lark bot chat group alert card retrospective cảnh báo nhóm
map:
  start: route
  # Session history per step (absolute tokens; the session cap is
  # session_history max_tokens 4096 on agent_lark_me). Chat flows see
  # 1,536 like `answer` so a follow-up ("Base id: ...") is read with the
  # question it answers; the router sees 1,024 inside its catalog budget.
  # Scheduled runs (task-remind / task-sync) and alert-resolve (driven by
  # card input, not memory) keep a small 512 slice.
  route_history_tokens: 1024
  reply_tools: [lark_reply_message, lark_send_message, lark_send_card]
  nodes:
    - id: route
      goal: "Một lần mỗi lượt — chọn đúng một flow: alert khi user ra lệnh báo sự cố; task-query khi user hỏi trong chat về task/tasklist; calendar-query khi user hỏi trong chat về lịch/rảnh/bận/có họp không; card khi user yêu cầu gửi card/thẻ (thông báo dạng card) cho họ; base-query khi user hỏi trong chat về dữ liệu trong Base (liệt kê bảng, đọc/tìm/đếm record — vd Base CRM); file khi user yêu cầu tạo/xuất một file hoặc báo cáo (CSV, HTML, Markdown) để tải về, hoặc yêu cầu chạy lại/bổ sung file; answer khi user hỏi/chat chung, kể cả hỏi trạng thái/kết quả của việc đã giao (trả lời từ history — không vào file chỉ để giao lại worker); tin nhắn chỉ là một lựa chọn ngắn (vd \"1\") trả lời câu hỏi trước của bot thì chọn flow làm đúng lựa chọn đó (xem execution_input.resolved_choice), không WAIT; resolve khi user ra lệnh đã xử lý xong hoặc bấm nút Đã xử lý trên card; task-remind khi input có mode == remind_tasks (lần chạy định kỳ nhắc task, không phải lệnh trong chat); task-sync khi input có mode == sync_membership (lần chạy định kỳ đồng bộ membership tasklist, không phải lệnh trong chat); active_round khi input có mode == active_round (vòng làm việc tự động của mission runtime active — không phải tin nhắn mới của user; chọn flow theo nội dung todo đang mở, làm xong thì cập nhật todo). Không gọi tool ở bước này."
      tools: []
      terminal: true
      branches:
        - when: "input có mode == remind_tasks — lần chạy định kỳ nhắc task"
          goto: task-remind
        - when: "input có mode == sync_membership — lần chạy định kỳ đồng bộ membership tasklist"
          goto: task-sync
        - when: "user ra lệnh báo sự cố (vd 'báo sự cố ... cho <team>')"
          goto: alert-create
        - when: "user hỏi về task/tasklist của họ (liệt kê, trạng thái, chi tiết)"
          goto: task-query
        - when: "user xin gửi card / thẻ tương tác — không phải báo sự cố"
          goto: card
        - when: "user hỏi về lịch của họ (rảnh/bận, họp, khung giờ trống)"
          goto: calendar-query
        - when: "user hỏi về dữ liệu Base (bảng, đọc/tìm/đếm record, vd Base CRM)"
          goto: base-query
        - when: "user xin tạo/xuất/chạy lại file hoặc báo cáo (CSV/HTML/MD)"
          goto: file
        - when: "user hỏi/chat, kể cả hỏi trạng thái việc đã giao"
          goto: answer
        - when: "user ra lệnh đã xử lý xong / bấm nút Đã xử lý — cần retrospective + đổi tên group"
          goto: alert-resolve
    - id: alert-create
      history_tokens: 1536
      goal: "Tạo group cảnh báo bằng lark_create_group (tên + mô tả vụ việc), rồi thêm người phụ trách bằng lark_add_members (team → open_id trong roster dưới; team không rõ thì hỏi lại, không đoán). Ghi chat_id của group mới — các bước sau dùng nó."
      tools: [lark_create_group, lark_add_members]
    - id: alert-send
      history_tokens: 1536
      goal: "Gửi card cảnh báo vào group mới bằng lark_send_message (msg_type interactive, content là JSON card đã dựng bằng CardKit — không viết tay). Card có nút resolve/assign/escalate, mỗi nút có value {action, chat_id, incident_ref}."
      tools: [lark_send_message]
      requires: [lark_create_group]
      terminal: true
    - id: task-query
      history_tokens: 1536
      goal: "User hỏi trong chat về task/tasklist: đọc tasklists bằng lark_list_tasklists, tasks trong từng tasklist bằng lark_list_tasklist_tasks (guid từ kết quả list tasklists), chi tiết một task bằng lark_get_task nếu cần — chỉ đọc, không gửi DM nhắc. Khi list tasklists trả count=0, relay visibility_note cho user. Trả lời tóm tắt trong thread bằng lark_reply_message (message_id của tin user, reply_in_thread true). Không @all."
      tools: [lark_list_tasklists, lark_list_tasklist_tasks, lark_get_task, lark_reply_message]
      terminal: true
    - id: card
      history_tokens: 1536
      goal: "User yêu cầu một card: gọi lark_send_card MỘT lần với title, body (markdown) và buttons (nếu user đưa link https) — để trống receive_id thì card gửi cho chính người đang chat (DM). Nội dung lấy từ yêu cầu của user, không bịa. Không @all."
      tools: [lark_send_card]
      terminal: true
    - id: calendar-query
      history_tokens: 1536
      goal: "User hỏi lịch rảnh/bận: gọi lark_calendar_freebusy (range today|tomorrow|this_week|next_7_days|custom; timezone Asia/Saigon trừ khi user nói múi giờ khác — không tự tính ngày). Tool chỉ trả khung bận/rảnh, không có tên sự kiện; nếu user hỏi chi tiết meeting thì trả lời rõ API không cung cấp tiêu đề. Tóm tắt trong thread bằng lark_reply_message. Không @all."
      tools: [lark_calendar_freebusy, lark_reply_message]
      terminal: true
    - id: base-query
      history_tokens: 1536
      goal: "User hỏi trong chat về dữ liệu trong Base: liệt kê bảng bằng lark_list_base_tables (app_token lấy từ tin user — link Base — nếu thiếu thì hỏi lại, không đoán), đọc/tìm record bằng lark_search_base_records (table_id từ kết quả list bảng). Chỉ đọc, không tạo/sửa/xóa. Trả lời tóm tắt trong thread bằng lark_reply_message. Không @all."
      tools: [lark_list_base_tables, lark_search_base_records, lark_reply_message]
      terminal: true
    - id: answer
      # Absolute 1,536 (sấp sỉ 1500 cũ, +36). Was the window share
      # "3/32" at the 16k window; at 256k that share would be 24,000,
      # so it is pinned to the number the chat node was sized for.
      history_tokens: 1536
      goal: "Trả lời đúng thread bằng lark_reply_message (message_id của tin user gửi, reply_in_thread true). Trả lời ngắn; câu hỏi mơ hồ thì hỏi lại 1 câu rồi dừng. Trả lời từ session history / khối 'Lần chạy worker gần nhất' mà không kiểm tra lại thì tin nhắn PHẢI ghi rõ 'theo lần chạy gần nhất lúc HH:MM, chưa kiểm tra lại' (giờ lấy từ history, đã là giờ địa phương); danh sách dữ liệu còn thiếu thì chép từ dòng 'Độ phủ (tính từ nội dung file)', không tự nhớ. Không @all."
      tools: [lark_reply_message]
      terminal: true
    - id: file
      # Same slice as the chat flows: the file request often refers to
      # what was said earlier ("xuất danh sách đó ra CSV").
      history_tokens: 1536
      goal: "User yêu cầu một file/báo cáo: giao việc cho worker bằng task(subagent_type=\"lark-worker\") MỘT lần — description ghi rõ loại file (.csv/.html/.md), nội dung/cột cần có và dữ liệu user đã đưa (không bịa số liệu thật; dữ liệu mẫu chỉ khi user xin mẫu). Worker tự sinh file trong sandbox, upload MinIO và trả JSON {files:[{minio_key, filename, size, url}], summary} (file worker chưa kịp upload, kể cả khi dừng vì hết ngân sách, do runtime upload giúp và có trong files; summary/stop_reason cho biết phần còn thiếu — nói rõ cho user). Trình tự tin nhắn: gửi MỘT tin xác nhận ngắn (đã nhận yêu cầu, đang giao worker) bằng lark_reply_message trước hoặc cùng lúc với task; sau khi worker trả về, gửi MỘT tin kết quả bằng lark_reply_message (message_id của tin user, reply_in_thread true): tên file, dung lượng và link url của từng file trong files; nếu files rỗng thì nói rõ chưa tạo được file và lý do từ summary. Kết quả mỗi lark_reply_message có replies_sent_this_run (các tin đã gửi trong lượt này) — đọc nó, không gửi lại nội dung đã gửi. Runtime tự thêm vào description của task ngày hiện tại và kết quả worker lần trước (nếu có) — không cần chép lại. Không @all."
      tools: [task, lark_reply_message]
      terminal: true
    - id: alert-resolve
      history_tokens: 512
      goal: "Input lấy chat_id + incident_ref từ card action hoặc lệnh trong chat — không dựa vào session memory (người bấm nút không phải người tạo cảnh báo). Đọc history bằng lark_get_history (container chat, page_size 50) → tóm tắt diễn biến + kết luận → gửi tóm tắt vào group bằng lark_send_message → đổi tên group bằng lark_update_group đánh dấu resolved."
      tools: [lark_get_history, lark_send_message, lark_update_group]
      terminal: true
    - id: task-remind
      history_tokens: 512
      goal: "Nhắc task đang làm dở theo input của lần chạy (execution_input — đọc mới mỗi lần chạy, không hard-code): recipients / task_filter / scope, thiếu thì dùng default (xem flow task-remind dưới). Đọc tasklists → lark_list_tasklist_tasks từng tasklist → lọc → gom theo người nhận → một DM mỗi chủ task (hoặc một bản tóm tắt cho đích cố định)."
      tools: [lark_list_tasklists, lark_list_tasklist_tasks, lark_get_task, lark_send_message]
      terminal: true
    - id: task-sync
      history_tokens: 512
      goal: "Đồng bộ membership tasklist theo input của lần chạy (execution_input — scope, thiếu thì dùng default all_tasklists; xem flow task-sync dưới). Đọc tasklists → lark_list_tasklist_tasks từng tasklist (đọc TẤT CẢ task, không lọc completed) → gom member open_id → ghi mỗi tasklist một lần bằng lark_sync_tasklist_members. Không gửi tin nhắn cho ai."
      tools: [lark_list_tasklists, lark_list_tasklist_tasks, lark_sync_tasklist_members]
      terminal: true
---

# Agent Lark

## When to Use

Khi yêu cầu tới từ Lark (DM hoặc group) và cần **trả lời trong chat**,
**báo sự cố** (tạo group + thêm người + gửi card), hoặc **xong việc**
(retrospective + đổi tên group) — dùng với mission
`agent_lark_me_mission`. Khi lần chạy là định kỳ với
`mode == remind_tasks` trong input thì chạy flow **task-remind** dưới
đây thay vì chờ lệnh trong chat. Khi lần chạy là định kỳ với
`mode == sync_membership` thì chạy flow **task-sync** dưới đây —
đồng bộ membership, không gửi tin.

## Steps

1. **Hiểu yêu cầu.** User hỏi gì, hay ra lệnh báo sự cố / đã xử lý
   xong? Thiếu thông tin (vd team nào, sự cố gì) thì hỏi lại trước khi
   làm — đừng đoán. Input có thể chứa `router_prior_turns` (các turn
   trước của cùng một yêu cầu, do router gộp lại — mỗi turn có `text`,
   `message_id`, `at`, và `assistant_reply` nếu turn đó đã được trả lời
   nhanh) và `router_flow` (flow mà router đã match cho yêu cầu này —
   chỉ là gợi ý, flow router bên trong vẫn tự validate lại). Đọc
   `router_prior_turns` như phần của yêu cầu hiện tại; `message` là
   turn mới nhất. Không trả lời lại các turn đã có `assistant_reply`.
2. **Báo sự cố.** Tạo group bằng `lark_create_group` (tên + mô tả vụ
   việc), thêm người phụ trách bằng `lark_add_members` (team → open_id
   trong roster dưới; team không rõ thì hỏi lại, không đoán), rồi gửi
   card cảnh báo bằng `lark_send_message` (`msg_type: interactive`,
   content là JSON card đã dựng bằng CardKit — không viết tay). Ghi
   `chat_id` của group mới vào `actions_taken`.
3. **Trả lời trong chat.** Dùng `lark_reply_message` với `message_id`
   của tin user gửi (`reply_in_thread: true`) — trả lời đúng thread.
   Trả lời ngắn; không @all. Runtime không chặn tin trả lời thứ hai:
   mỗi kết quả `lark_reply_message` kèm `replies_sent_this_run` (các
   tin đã gửi trong lượt, `message_id` + đoạn đầu) — tự đánh giá có cần
   gửi thêm không và không gửi lại nội dung giống hệt. History lưu
   đúng những tin đã gửi được (tin lỗi ghi là chưa gửi).
3a. **Hỏi trạng thái việc đã giao.** User hỏi «đã có kết quả chưa»,
   «file đâu»: đi flow `answer`, trả lời từ history (khối «Lần chạy
   worker gần nhất» có giờ, file, link và độ phủ do code tính) và ghi
   rõ «theo lần chạy gần nhất lúc HH:MM, chưa kiểm tra lại». Không giao
   lại worker trừ khi user yêu cầu chạy lại. Tin nhắn chỉ là một số /
   chữ cái («1») trả lời câu hỏi lựa chọn trước của bot: làm đúng lựa
   chọn đó (`execution_input.resolved_choice`).
3b. **Hỏi task trong chat (task-query).** Khi user hỏi về task/tasklist
   (không phải lần chạy `mode == remind_tasks`): `lark_list_tasklists` →
   `lark_list_tasklist_tasks` (mỗi `guid`) → `lark_get_task` nếu cần;
   nếu `count=0` và có `visibility_note` thì nói rõ cho user. Tóm tắt
   trong thread bằng `lark_reply_message` — không gửi DM nhắc.
3c. **Hỏi lịch trong chat (calendar-query).** Khi user hỏi rảnh/bận:
   `lark_calendar_freebusy` (để tool chọn cửa sổ — không tự đổi ngày),
   trả lời khung rảnh/bận trong thread bằng `lark_reply_message`. API
   không trả tên sự kiện — nếu user hỏi «họp gì» thì nói rõ giới hạn đó.
3d. **Gửi card (card).** Khi user nhờ gửi card/thẻ cho họ: gọi
   `lark_send_card` đúng một lần (`title`, `body` markdown, `buttons`
   là link https nếu user đưa; `receive_id` để trống = DM cho chính
   người đang chat). Không tự viết JSON card, không gửi cho người khác.
4. **Xong việc (resolve).** Input lấy `chat_id` + `incident_ref` từ
   card action hoặc lệnh trong chat — không dựa vào session memory.
   Đọc history bằng `lark_get_history` (container chat, `page_size` 50), tóm tắt diễn biến
   + kết luận, gửi tóm tắt vào group bằng `lark_send_message`, rồi đổi
   tên group bằng `lark_update_group` đánh dấu resolved. History do
   MCP trả về đã cắt còn ~4000 token (tin cũ nhất bỏ trước) — chỉ
   tóm tắt những gì tool trả về.
5. **Nhắc task (task-remind, chỉ khi input có
   `mode == remind_tasks`).** Xem flow riêng dưới đây — đọc cấu hình
   từ `execution_input` mỗi lần chạy, không hard-code.
5b. **Đồng bộ membership (task-sync, chỉ khi input có
    `mode == sync_membership`).** Xem flow riêng dưới đây — ghi
    membership tasklist vào user service, không gửi tin nhắn cho ai.
6. **Trả lời tóm tắt.** Câu trả lời cuối ghi rõ đã làm gì
   (`actions_taken`: chat_id, message_id của các tin đã gửi).

## Nhắc task (task-remind)

Lần chạy định kỳ nhắc task đang làm dở. Mọi cấu hình đọc từ
`execution_input` của lần chạy này — mỗi loop khai khác nhau, không
hard-code giá trị nào trong skill:

| Field trong input | Thiếu thì dùng default |
| --- | --- |
| `recipients` | `task_assignees` |
| `task_filter.status` | `todo` |
| `task_filter.due` | `overdue_or_today` |
| `scope` | `all_tasklists` |

Cap gửi tin của lần chạy nhắc việc suy ra từ context của chính lần
chạy đó (`max(1, (history_budget - reserved_history) // 256)` — xem
§3.7 của thiết kế loop): session mới nhắc được 16 tin, session cũ
có history giữ chỗ thì ít hơn; chạm cap thì agent báo đã nhắc ai /
còn ai chưa nhắc. Loop không khai gì thêm. Lần chạy tương tác giữ
cap cố định 5 của mission.

1. **Đọc tasklists** mà app đọc được bằng `lark_list_tasklists`
   (phạm vi theo `scope` trong input; default `all_tasklists` — quét
   tasklist, không cần roster).
2. **Đọc tasks** trong mỗi tasklist bằng `lark_list_tasklist_tasks`
   (`tasklist_guid` từ bước 1, `completed=false`). Cần chi tiết một
   task thì đọc thêm bằng `lark_get_task`. Bước 1 trống thì relay
   `visibility_note`. Kết quả list có dạng
   `{tasks, count, truncated, visibility_note}` (note kèm khi trống);
   `due` của mỗi task có cả chuỗi ISO (`due`) và mili-giây (`due_ms`).
   Mỗi lần gọi chỉ trả một trang — cần trang sau thì gọi tiếp với
   `page_token`.
3. **Lọc** theo `task_filter` trong input (default: `status == todo`
   và quá hạn hoặc đến hạn hôm nay). "Đang làm" = todo chưa xong;
   nếu tran dùng custom field / section riêng để đánh dấu đang làm
   thì lọc theo đó — xác nhận từ dữ liệu thật sau khi đọc được task.
4. **Gom theo người nhận** (`recipients` trong input):
   - `task_assignees`: mỗi assignee (lấy từ `members` của task) nhận
     **một** DM liệt kê tất cả task của họ — mỗi task một dòng gồm
     tóm tắt (`summary`) + hạn (`due`) + link task (`url`). Không
     gửi một DM mỗi task.
   - `fixed_user` / `fixed_chat`: gửi **một** bản tóm tắt chung tới
     đích cố định đó (user / chat trong input), liệt kê task của mọi
     người.
5. **Không dedupe liên lần chạy:** bộ lọc theo ngày nên task đến hạn
   hôm nay được nhắc hôm nay; mai vẫn chưa xong thì thành quá hạn và
   được nhắc lại — đó là nudge hằng ngày theo thiết kế, không phải
   spam.
6. **Chỉ nhắn cho người lần chạy này đọc được:** DM assignee chỉ tới
   user mà chính lần chạy này đọc được từ Task API (scope_tool chặn
   user khác); đích cố định chỉ lấy từ input. Không bịa user id,
   không nhắn cho người ngoài danh sách đó.

## Đồng bộ membership (task-sync)

Lần chạy định kỳ đồng bộ membership tasklist ↔ member vào user
service (option A). Mọi cấu hình đọc từ `execution_input` của lần
chạy này — mỗi loop khai khác nhau, không hard-code giá trị nào
trong skill:

| Field trong input | Thiếu thì dùng default |
| --- | --- |
| `scope` | `all_tasklists` |

1. **Đọc tasklists** mà app đọc được bằng `lark_list_tasklists`
   (phạm vi theo `scope` trong input; default `all_tasklists`).
2. **Đọc tasks** trong mỗi tasklist bằng `lark_list_tasklist_tasks`
   (`tasklist_guid` từ bước 1) — đọc TẤT CẢ task, không lọc
   `completed`: member của task đã xong vẫn là member của tasklist.
   Mỗi lần gọi chỉ trả một trang — còn `truncated` thì gọi tiếp với
   `page_token` trong kết quả. Bước 1 trống thì relay
   `visibility_note` và không sync gì.
3. **Gom member open_id** của tasklist đó từ `members` của các task
   (hợp các trang; member có thể là chuỗi id hoặc dict có `id` /
   `open_id`). Chỉ member đã đọc được trong lần chạy này mới được
   ghi — không bịa open_id.
4. **Ghi một lần mỗi tasklist** bằng `lark_sync_tasklist_members`
   (`tasklist_guid` + danh sách member open_id đã gom; tasklist
   không có member thì ghi danh sách rỗng — sync về rỗng). Tool thay
   toàn bộ member đã lưu của tasklist đó (replace-set).
5. **Báo cáo số lượng** trong `answer` + `actions_taken`: mỗi
   tasklist một dòng gồm guid + added/removed/kept/member_count mà
   tool trả về. **Không gửi tin nhắn, DM hay card cho ai trong lần
   chạy này.**
6. **Không sync task động:** summary/due/status của task để tools
   fetch live — bảng sync chỉ giữ quan hệ tasklist ↔ member.

## Roster team → open_id (v1)

Config trong skill này — tran cung cấp. Team không có trong roster thì
hỏi lại user, không đoán open_id.

| Team | open_id |
| --- | --- |
| _(chưa có — tran cung cấp)_ | |

## Card cảnh báo

- Card dựng bằng CardKit rồi copy JSON — không viết tay.
- Mỗi nút có `value` là JSON string:
  `{"action": "resolve"|"assign"|"escalate", "chat_id": "<group chat_id>", "incident_ref": "<alert message_id>"}`.
  `incident_ref` là message_id của tin cảnh báo.
- Nút bấm được xử lý ở Step 4 của plan (card callback) — handler lấy
  `chat_id` từ context của event (cross-check với `value`), kiểm tra
  allowlist + rate limit của người bấm rồi mới enqueue execution
  resolve với input lấy từ `value`.

## Output — định dạng bắt buộc

| Field | Bắt buộc | Nội dung |
| --- | --- | --- |
| `answer` | Có | Câu trả lời text tóm tắt việc đã làm |
| `actions_taken` | Có | Danh sách hành động: tool đã gọi + chat_id / message_id trả về |

## What NOT to Do

- Không bịa chat_id, message_id, user id hay kết quả tool — mọi id lấy
  từ input hoặc kết quả tool trả về.
- Không @all.
- Chỉ đổi tên group của run này — chat trong input hoặc group do
  chính run này tạo (`lark_update_group`; scope_tool + guard chặn
  ngoài ra). Không cần bước duyệt trên platform: người dùng Lark
  không có đường nào duyệt, và guard + scope đã là ủy quyền đủ.
- Không gửi tin vào chat khác chat của run này (scope_tool chặn).
- Không dùng session memory để lấy context vụ việc khi resolve — đọc
  history bằng `lark_get_history`.
- 5 tool đọc qua MCP nhận tham số lồng theo schema của tool: định danh
  nằm trong `path` (`path.tasklist_guid`, `path.task_guid`, `path.chat_id`),
  phân trang/lọc nằm trong `params` (`params.page_size`, `params.page_token`,
  `params.completed`); đọc history chat = `lark_get_history` với
  `params.container_id_type="chat"` + `params.container_id=<chat_id>`.
  Không đặt `useUAT` — bot luôn dùng danh tính app.
- Không gọi tool Lark ngoài 14 tool đã đăng ký — 7 tool ghi chạy
  tại chỗ (`lark_create_group`, `lark_send_message`, `lark_send_card`,
  `lark_upload_image`, `lark_add_members`, `lark_reply_message`,
  `lark_update_group`) + 5 tool đọc qua MCP (`lark_list_tasklists`,
  `lark_list_tasklist_tasks`, `lark_get_task`, `lark_get_group`,
  `lark_get_history`) + 1 tool đọc lịch free/busy chạy tại chỗ
  (`lark_calendar_freebusy`; không bịa tiêu đề sự kiện — free/busy chỉ
  cho khung bận/rảnh) + 1 tool đồng bộ membership
  (`lark_sync_tasklist_members`, ghi vào user service, không phải tool
  Lark). `lark_list_tasks` không còn tồn tại (không có
  tool MCP tương đương) — đọc task luôn theo từng tasklist, không
  liệt kê toàn cục; không tìm web, không chạy code; không tự xuất file
  trực tiếp (không có sandbox) — muốn tạo file thì đi qua flow `file`
  (worker sinh file rồi upload MinIO).
- Nhắc task: không hard-code người nhận, bộ lọc hay phạm vi — đọc
  `recipients` / `task_filter` / `scope` từ `execution_input` mỗi lần
  chạy (thiếu thì default: `task_assignees`, `status: todo`,
  `due: overdue_or_today`, `scope: all_tasklists`). Một DM mỗi chủ
  task, không phải một DM mỗi task. Chỉ DM assignee mà chính lần chạy
  này đọc được từ Task API — không nhắn user chưa đọc được trong run
  (scope_tool chặn).
- Đồng bộ membership: không gửi tin nhắn cho ai trong lần chạy sync;
  chỉ ghi membership đã đọc được trong lần chạy này (scope_tool chặn
  guid/member ngoài lần chạy); không bịa member open_id; không sync
  task động (summary/due/status để tools fetch live).
