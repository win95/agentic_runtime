# Lịch Lark — free/busy

## Mục đích
Trả lời câu hỏi kiểu "Hôm nay tôi bận lúc nào?" bằng khoảng bận trên
lịch chính của người đang chat với bot (chỉ khoảng thời gian, không lộ
tiêu đề / nội dung sự kiện).

## Thành phần chính
- Tool `lark_calendar_freebusy`: `runtime/tools/lark_calendar_tools.py`
  (capability `lark_calendar`, chỉ đọc).
- Gọi API qua `runtime/integrations/lark_client.get_freebusy`.
- Node `calendar-query` trong `skills/agent-lark/SKILL.md`
  (`lark_calendar_freebusy` + `lark_reply_message`).
- Người được tra **không** phải tham số: `LarkAgent.scope_tool` inject
  `open_id` của người gửi.

## Chạy / test
```bash
.venv/bin/python -m pytest -q tests/test_lark_calendar_client.py \
  tests/test_lark_calendar_tools.py tests/test_lark_calendar_query_flow.py
```
Live: cần bật scope `calendar:calendar.free_busy:read` cho app Lark,
sau đó hỏi bot "Hôm nay tôi bận lúc nào?" và kiểm tra trace MLflow.
**Đã xác minh live 2026-12-02:** scope có hiệu lực, manual test
SUCCEEDED (111,32s) — agent route đúng `calendar-query`, gọi
`lark_calendar_freebusy`, ngày 03/12 không có khung bận (rảnh cả ngày).
Driver test: `~/workspace/native-stack/run_calendar_query.py` (chạy tay,
không commit — xem [lark-agent-setup.md](lark-agent-setup.md) §6).

## Quyết định chính
- Model không tự tính khung giờ: `range` / `start`+`end` được diễn giải
  tất định theo `timezone` (mặc định Asia/Saigon).
- Trạng thái: code + unit test xong; **đã test live 2026-12-02**
  (scope có hiệu lực, M4 đóng).
