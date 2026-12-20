# Skill awing-base / awing-manager lệch so với Base thật (kiểm tra 18/12/2026)

Đã đối chiếu bằng `base_inventory` + `base_schema(sync_from_api=true)` trên MCP
`awing-base` đang chạy (catalog `sales-crm-full`). Repo skill:
`Lark-awing/mcp-servers/awing-base/skills/`.

## Sai dữ liệu (bot sẽ hỏi sai field)

| Chỗ | Skill nói | Base thật |
|---|---|---|
| Số bảng | 18 bảng (có 6 bảng `*_test`) | 14 bảng, thêm `doanh_thu_gross_aap`, `deal_management_metrics` |
| Table ID (SKILL.md, tables.md, recipes.md §7) | `tblTap3bFsgJTVko`, `tbl2Rpt8Pyfr0aWm`, … | Đổi hết, ví dụ deal = `tblHgm06LeDFakQD`, pipeline = `tbloHFI3M2X8YWNS`. Recipe §7 ghi cứng ID cũ |
| KPI (`key_performance_index`) | `KH Q1..Q4`, `TH Qx (file)`, `A Pipeline Qx`, `% Qx (Pipeline)` | `KPI Q1..Q4`, `A-Q1..A-Q4`, `% KPI Qx`, `OKR Q1..Q4`, `% OKR Qx`, `Tỉ lệ đạt KPI (%)` |
| Chuyển bước deal | Ghi `Stage` / `Status` trực tiếp (recipe §6, awing-manager) | Field `Yêu cầu chuyển bước`: "Automation chuyển cột Stage theo giá trị này. Không sửa tay." |
| Stage | user-guide: NEW…SUCCESS, RENEW, IN PROGRESS, REVIEW; tables.md: …WON, CLOSED | Không nhất quán; awing-manager dùng WON/CLOSED cho "deal ù". Cần lấy danh sách option thật |
| Deal: field bắt buộc khi tạo | recipe §6 không có PIC | Quy tắc nghiệp vụ bắt buộc PIC. Recipe nên có `PIC (Person)` |
| Pipeline | Không nhắc | Có thêm `Sale Quarter` (ghi được), `Trùng kỳ`, `Khóa kỳ`, `PIC khác Deal` (formula) — dùng được để chẩn đoán (C12) |
| `staff` | "search Họ tên" | `search_fields=[]` → mode `search` cần `search_field`, hoặc dùng `list` + filter |

## Viết cho IDE, chưa cho bot chat

- Nhắc `opencode mcp list`, "chờ OpenCode reconnect"; recipes viết dạng Code Mode
  (`tools["awing-base"]…`) thay vì gọi tool thường.
- "Bản đồ tool (9)" nhưng server có 13 tool (thêm `base_skill`,
  `base_manager_skill`, `mcp_tools_bot_skill`, `base_cbc_guide`…).
- Bootstrap mỗi phiên (`base_inventory` + `base_cbc_guide` + `base_schema`) quá nặng
  cho mỗi tin Lark → nên đổi thành "khi cần".
- Quy tắc xoá mâu thuẫn: awing-base cho xoá với `confirm=true`, awing-manager nói
  không xoá. Qua Lark nên cấm xoá.

## Lỗi phía MCP server

- `base_schema` đánh dấu `writable` cho field hệ thống: `Created By` (created_by),
  `Modified Date` / `Modified` (updated_at), `Người tạo`, `Người sửa cuối`
  (updated_by). Nên xếp vào `computed`.
- `base_schema` không trả danh sách option của select/stage → bot không biết giá
  trị hợp lệ của `Stage`, `Month of Sale`, `Yêu cầu chuyển bước`.
