# Tích hợp MCP (Lark MCP chính thức)

## Mục đích
Các tool **đọc** của Lark (task, group, lịch sử chat) được phục vụ bởi
server MCP chính thức của Lark thay vì code tự viết; tool ghi vẫn chạy
in-process.

## Thành phần chính
- **Service `mcp-tools`:** `services/mcp_tools/` — image
  `node:24-alpine` + `@larksuiteoapi/lark-mcp@0.5.1`, chế độ tenant
  token; cổng host `3003` (`http://localhost:3003/mcp`), trong mạng
  compose worker dùng địa chỉ nội bộ.
- **7 tool đọc** (đổi tên qua trường `"as"` trong
  `LARK_MCP_TOOL_CAPABILITIES`): `lark_list_tasklists`,
  `lark_list_tasklist_tasks`, `lark_get_task` (capability `lark_tasks`),
  `lark_get_group`, `lark_get_history` (capability `lark_messaging`),
  `lark_list_base_tables`, `lark_search_base_records` (capability
  `lark_base` — thêm 2026-12-02).
- **Adapter chung:** `runtime/tools/mcp_adapter.py` — cấu hình chỉ qua
  env `<NAME>_MCP_SERVER_URL` / `_TRANSPORT` / `_TOOL_CAPABILITIES`;
  tool không có mapping capability bị TỪ CHỐI; `_shape_result` bổ sung
  (không ghi đè) các khóa skill cần: `tasks`, `count`, `truncated`,
  `due`/`due_ms`, cắt lịch sử theo ~4.000 token.
- **Audit:** mỗi lần gọi tool mà agent thấy ghi đúng 1 dòng
  `audit_logs`, kèm `resolved_args` + `upstream_tool` (migration
  `alembic/versions/0017_audit_resolved_upstream.py`).

## Chạy / test
```bash
curl -i http://localhost:3003/mcp        # phải trả 405 = server sống
.venv/bin/python -m pytest -q tests/test_lark_mcp_reads.py tests/test_agent_check_mcp.py
make agent-check                          # probe MCP qua cổng host 3003
```
Drill: dừng `mcp-tools` → `make agent-check` phải báo DOWN và nêu đúng
capability thiếu (`lark_messaging`, `lark_tasks`) → bật lại → PASS.

## Quyết định chính
- `task.v2.task.list` (danh sách task toàn cục) chỉ chạy với user token
  nên không dùng; flow đọc theo từng tasklist.
- Lark không có API liệt kê Base (`GET /bitable/v1/apps` trả 404,
  server MCP cũng không có tool list Base) — Base chỉ tới được bằng
  `app_token`; `-t` của service `mcp-tools` và env map phải có cả hai
  tool Base thì agent mới thấy chúng.
- MCP là phần mở rộng tùy chọn: server không có / không tới được thì
  adapter trả danh sách rỗng, không làm crash agent.
- Mỗi lần gọi chỉ 1 trang; agent tự phân trang bằng `page_token`.
