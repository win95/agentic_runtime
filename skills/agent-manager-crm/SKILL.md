---
name: agent-manager-crm
description: Quản lý/điều hành sale trên CRM Awing (Lark Base) qua MCP awing-base — tra cứu/tạo/cập nhật dữ liệu CRM, audit, KPI, pipeline — dùng với mission `agent_manager_crm_mission`.
keywords: crm manager sale awing base pipeline kpi audit
---

# Agent-Manager-Crm

## When to Use

Khi yêu cầu liên quan tới CRM Awing (Lark Base) — tra cứu/tạo/cập nhật
dữ liệu CRM, audit, KPI, pipeline, 1:1 với sale — dùng với mission
`agent_manager_crm_mission`. Mọi thao tác đi qua duy nhất MCP server
`awing-base`; không dùng tool nào khác cho dữ liệu CRM.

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
5. **Xoá.** Không xoá record trừ khi user xác nhận rõ và dùng
   `base_record_delete(confirm=true)`.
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
