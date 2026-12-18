---
name: agent-manager-crm
description: Quản lý/điều hành sale trên CRM Awing (Lark Base) qua MCP awing-base — tra cứu/tạo/cập nhật dữ liệu CRM, audit, KPI, pipeline — dùng với mission `agent_manager_crm_mission`.
keywords: crm manager sale awing base pipeline kpi audit
map:
  start: route
  # Session history per step (absolute tokens; the session cap is
  # session_history max_tokens 4096 on agent_manager_crm). Chat flows see
  # 1,536 so a follow-up ("xác nhận ghi") is read with the dry-run it
  # confirms; the router sees 1,024.
  route_history_tokens: 1024
  reply_tools: [lark_reply_message]
  nodes:
    - id: route
      goal: "Một lần mỗi lượt — chọn đúng một flow: crm-query khi user hỏi/tra cứu/audit/báo cáo KPI hoặc pipeline trên CRM Awing (chỉ đọc); crm-write khi user yêu cầu tạo/cập nhật/xoá record CRM, hoặc xác nhận một thay đổi đã xem dry-run ở lượt trước; answer khi user chào hỏi/chat chung hoặc hỏi lại kết quả đã trả lời (trả lời từ history); active_round khi input có mode == active_round (vòng tự động của mission runtime — chọn flow theo todo đang mở). Không gọi tool ở bước này."
      tools: []
      terminal: true
      branches:
        - when: "user hỏi/tra cứu/audit/KPI/pipeline trên CRM — chỉ đọc"
          goto: crm-query
        - when: "user yêu cầu tạo/cập nhật/xoá record CRM, hoặc xác nhận thay đổi đã xem dry-run"
          goto: crm-write
        - when: "user chào hỏi/chat chung hoặc hỏi lại kết quả đã có"
          goto: answer
    - id: crm-query
      history_tokens: 1536
      goal: "Đọc playbook bằng base_skill() (việc quản lý thêm base_manager_skill()), bootstrap bằng base_inventory với catalog_alias=\"sales-crm-full\", rồi đọc dữ liệu bằng base_record_read / base_record_relations / base_analytics / base_explore / base_cbc_guide / base_schema — MỌI call truyền catalog_alias=\"sales-crm-full\". Chỉ đọc. Kết luận có bằng chứng (record_id/số liệu/thời điểm) và kết thúc bằng hành động có owner + deadline + thước đo. Trả lời tóm tắt trong thread bằng lark_reply_message (message_id của tin user, reply_in_thread true). Không @all."
      tools: [base_skill, base_manager_skill, base_inventory, base_cbc_guide, base_schema, base_explore, base_record_read, base_record_relations, base_analytics, lark_reply_message]
      terminal: true
    - id: crm-write
      history_tokens: 1536
      goal: "Đọc playbook bằng base_skill(), bootstrap bằng base_inventory (catalog_alias=\"sales-crm-full\"), base_schema(table, sync_from_api=true) để biết field writable, đọc record hiện tại bằng base_record_read nếu sửa. Lượt chưa có xác nhận: gọi base_record_mutate(..., dry_run=true) rồi gửi bản xem trước bằng lark_reply_message và hỏi user xác nhận — DỪNG, không ghi thật. Chỉ khi user đã xác nhận rõ thay đổi đã xem ở lượt trước mới gọi base_record_mutate(dry_run=false). Xoá: chỉ khi user nêu rõ record_id và xác nhận, gọi base_record_delete(confirm=true) — tool có thể bị giữ chờ admin duyệt; khi đó báo request id cho user, không gọi lại. Kết quả trả lời trong thread bằng lark_reply_message. Không @all."
      tools: [base_skill, base_inventory, base_schema, base_record_read, base_record_mutate, base_record_delete, lark_reply_message]
      terminal: true
    - id: answer
      history_tokens: 1536
      goal: "Trả lời đúng thread bằng lark_reply_message (message_id của tin user, reply_in_thread true). Trả lời ngắn; câu hỏi mơ hồ thì hỏi lại 1 câu rồi dừng. Trả lời từ session history mà không kiểm tra lại thì ghi rõ 'theo lần trả lời trước, chưa kiểm tra lại'. Không bịa số liệu CRM. Không @all."
      tools: [lark_reply_message]
      terminal: true
---

# Agent-Manager-Crm

## When to Use

Khi yêu cầu liên quan tới CRM Awing (Lark Base) — tra cứu/tạo/cập nhật
dữ liệu CRM, audit, KPI, pipeline, 1:1 với sale — dùng với mission
`agent_manager_crm_mission`. Mọi thao tác đi qua duy nhất MCP server
`awing-base`; không dùng tool nào khác cho dữ liệu CRM. Yêu cầu tới từ
Lark (input có `chat_id` + `message_id`) thì trả lời trong đúng thread
bằng `lark_reply_message`.

## Steps

1. **Đọc playbook trước khi làm việc.** Gọi `base_skill()` để đọc
   playbook vận hành. Nếu là việc quản lý/điều hành (audit, KPI,
   pipeline, 1:1) thì gọi thêm `base_manager_skill()`. Playbook sống
   trong MCP server — luôn đọc bản mới từ tool, không dựa vào bản nhớ
   sẵn trong skill này.
2. **Bootstrap.** Gọi `base_inventory({catalog_alias: "sales-crm-full"})`
   để biết catalog/bảng/tool đang có. Mọi thao tác thật sau đó đều
   truyền `catalog_alias="sales-crm-full"` tường minh — mặc định của
   server cũng là `sales-crm-full` (quyết định 2026-12-11, không còn
   fail-safe chỉ-đọc); vẫn không dựa vào mặc định. `sales-crm-cbc`
   chỉ dùng khi user yêu cầu rõ.
3. **Đọc dữ liệu.** Dùng `base_record_read` (list/get/search),
   `base_record_relations` (graph/cbc/cluster/label),
   `base_analytics` (views/data_query), `base_explore` và
   `base_cbc_guide` theo playbook. Mọi id/số liệu lấy từ kết quả tool
   trả về — không bịa.
4. **Trước khi ghi.** Gọi `base_schema(table, sync_from_api=true)` và
   chỉ ghi field writable. Mọi ghi dùng
   `base_record_mutate(..., dry_run=true)` trước để xem trước thay đổi;
   ghi thật chỉ khi user xác nhận rõ sau khi đã thấy dry-run.
5. **Xoá.** Không xoá record trừ khi user nêu rõ `record_id` và xác
   nhận, rồi dùng `base_record_delete(confirm=true)`. Tool này cần admin
   duyệt (Permissions API): bị giữ chờ duyệt thì báo request id cho
   user, không gọi lại.
5a. **Trả lời trong Lark.** Dùng `lark_reply_message` với `message_id`
   của tin user (`reply_in_thread: true`); tối đa 3 tin mỗi lượt, đọc
   `replies_sent_this_run` để không gửi lại. Dry-run thì gửi bản xem
   trước và dừng — ghi thật ở lượt sau khi user xác nhận.
6. **Kết luận quản lý.** Mọi kết luận phải có bằng chứng
   (record_id/số liệu/thời điểm) và kết thúc bằng hành động có
   owner + deadline + thước đo. Không kết luận từ số liệu chưa đọc.

## Output — định dạng bắt buộc

| Field | Bắt buộc | Nội dung |
| --- | --- | --- |
| `answer` | Có | Câu trả lời text tóm tắt việc đã làm |
| `actions_taken` | Có | Danh sách hành động: tool đã gọi + kết quả trả về |

## What NOT to Do

- Không gọi tool CRM khi chưa đọc playbook (`base_skill()`) và chưa
  bootstrap (`base_inventory` với `catalog_alias="sales-crm-full"`).
- Không bỏ `catalog_alias="sales-crm-full"` ở bất kỳ call thật nào —
  mặc định server cũng là `sales-crm-full` (không còn fail-safe
  chỉ-đọc), vẫn truyền tường minh, không dựa vào mặc định;
  `sales-crm-cbc` chỉ dùng khi user yêu cầu rõ.
- Không ghi thật khi chưa dry-run trước và chưa có xác nhận rõ của user.
- Không xoá record khi chưa có xác nhận rõ của user.
- Không ghi field không writable (xem `base_schema` trước khi ghi).
- Không bịa id, số liệu hay kết quả tool — mọi con số lấy từ kết quả
  tool trả về; tool lỗi thì nói rõ chưa làm được, đừng đoán.
- Không kết luận quản lý thiếu bằng chứng, không kết thúc thiếu hành
  động có owner + deadline + thước đo.
