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

## Quyết định chính
- Model không tự tính khung giờ: `range` / `start`+`end` được diễn giải
  tất định theo `timezone` (mặc định Asia/Saigon).
- Trạng thái (2026-11-29): code + unit test xong; **chưa test live** vì
  chưa bật scope lịch.
