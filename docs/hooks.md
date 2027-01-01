# Hook — can thiệp vào một lần chạy agent

Hook là hàm Python chạy tại các thời điểm cố định của một lần chạy: trước và sau
khi gọi tool, khi bắt đầu, khi agent muốn dừng. Hook có thể chặn tool, gửi nhắc
nhở, bắt chạy tiếp hoặc chặn input. Code ở `runtime/hooks/`: `events.py` (sự
kiện), `registry.py` (đăng ký, matcher), `middleware.py` (`HookMiddleware`, gắn
vào agent), `builtin.py` (hook có sẵn).

## Sự kiện

| Sự kiện | Khi nào | Hook làm được gì |
|---|---|---|
| `UserPromptSubmit` | Trước khi dựng agent | Chặn input: execution `FAILED`, agent và tool không chạy |
| `SessionStart` | Agent bắt đầu | Chèn thêm ngữ cảnh vào lượt model đầu tiên |
| `PreToolUse` | Trước khi gọi tool | Chặn; tool không chạy, agent nhận lý do |
| `PostToolUse` | Tool trả kết quả | Nối nhắc nhở vào kết quả |
| `PostToolUseFailure` | Tool lỗi hoặc ném exception | Như trên; lỗi thành kết quả, không làm hỏng lần chạy |
| `Stop` | Agent muốn dừng | Bắt chạy thêm một lượt, tối đa `stop_max_continues` (mặc định 3) |
| `SessionEnd` | Kết thúc | Chỉ ghi log |

`Notification`, `PermissionRequest`, `PreCompact`, `SubagentStart` và
`SubagentStop` có tên trong `events.py` nhưng chưa nơi nào phát.

## Hook có sẵn

| Tên | Sự kiện | Tác dụng |
|---|---|---|
| `validate_input` | UserPromptSubmit | Kiểm tra input: kích thước, định dạng, field bắt buộc |
| `retrieval_context` | SessionStart | Tìm tài liệu trước khi agent chạy (mục dưới) |
| `enforce_layer` | PreToolUse | Chặn tool không đăng ký, sai capability, hoặc tool ghi chưa được khai |
| `enforce_write_preconditions` | PreToolUse | Chặn tool ghi khi tham số không đúng schema |
| `block_dangerous_tool_call` | PreToolUse | Chặn tham số chứa `rm -rf`, `DROP TABLE`, `curl … \| sh`… |
| `guard_destructive_target` | PreToolUse | Chặn tool phá hoại khi id đích không có trong input |
| `request_permission` | PreToolUse | Tool phá hoại phải chờ người duyệt (mục dưới) |
| `deny_builtin_tools` | PreToolUse | Chặn file tool và `task` của deepagents khi harness bật `builtin_tools.deny` |
| `limit_large_report_write` | PreToolUse | Khi harness bật `output_files.required`: chặn ghi thẳng file báo cáo dài |
| `injection_feedback` | PostToolUse | Nhắc agent khi kết quả tool chứa chữ giống mệnh lệnh |
| `tool_error_feedback` | PostToolUseFailure | Nhắc agent báo lỗi, không bịa dữ liệu |
| `stop_completion` | Stop | Bắt chạy tiếp khi agent dừng mà chưa gọi tool nào |
| `audit` | SessionStart, SessionEnd | Ghi log |

## Hook chạy ở đâu

- **Deep agent trên worker:** mission không khai `hooks:` thì chạy tất cả. Khai
  danh sách trong `execution:` thì chỉ chạy các tên đó; tên lạ bị bỏ qua kèm
  cảnh báo.
- **Agent con:** các hook về tool áp dụng như agent chính.
- **`POST /chat` và nghiên cứu:** danh sách riêng trong code, `CHAT_HOOKS`
  (`runtime/chat.py`) và `RESEARCH_HOOKS` (`runtime/research.py`). Không có
  `stop_completion`, vì phần lớn câu trả lời chat không cần tool.

```yaml
execution:
  hooks: [audit, enforce_layer, block_dangerous_tool_call, validate_input]
  stop_max_continues: 3
```

Bỏ bớt hook là bỏ bớt lớp bảo vệ, nên chỉ khai danh sách khi có lý do rõ.

## Việc khác của HookMiddleware

Ngoài chạy hook, `HookMiddleware` còn giữ các giới hạn của một lần chạy:

- **Ngân sách:** tính tiền từng lượt model, nhắc khi gần hết, cho một lượt cuối
  khi đã hết (`runtime/llm_cost.py`).
- **Lặp tool:** gọi lại y hệt thì nhận kết quả đã lưu; cứ lặp tiếp thì được một
  lượt cuối để trả lời rồi dừng.
- **Hạn mức tool** theo `tool_budget` của harness.
- **Cắt lịch sử:** bỏ các lượt cũ nhất khi vượt ngân sách ngữ cảnh, không bỏ
  system prompt.

## Người duyệt

`request_permission` áp dụng cho tool có `destructive_target_args` và không tắt
`requires_approval`, khai trong `<NAME>_MCP_TOOL_CAPABILITIES`.

1. Agent gọi tool → bị chặn, tạo một yêu cầu duyệt (hết hạn sau 24 giờ).
2. Người duyệt gọi `POST /permissions/{id}/approve` → execution gốc chạy lại, và
   lần chạy đó được dùng quyền này đúng một lần trong 60 phút.
3. Từ chối thì không chạy lại.

Không đọc được kho yêu cầu duyệt thì tool bị chặn. Cách duyệt khác, dừng giữa
chừng rồi chạy tiếp tại chỗ, nằm ở [`interrupt.md`](interrupt.md).

## Lấy dữ liệu trước (`retrieval_context`)

Chỉ chạy khi mission khai `retrieval:`. Hook tìm tài liệu qua RAG service và chèn
vào lượt model đầu tiên:

```yaml
execution:
  retrieval:
    sources: [documents]   # nguồn duy nhất hiện có
    hybrid: true           # thêm quan hệ từ Neo4j; bỏ qua thì chỉ tìm vector
```

RAG lỗi thì khối ghi `unavailable`, lần chạy vẫn tiếp tục. Khối dài quá thì bỏ
nguyên dòng từ cuối; giới hạn lấy từ `runtime/context_budget.py`, đổi bằng
`max_chars`.

## Thêm hook

```python
from runtime.hooks import HookDecision, HookEvent

def my_hook(context):
    if context.tool_name == "delete_record":
        return HookDecision.deny("Xóa cần người thứ hai xem lại")
    return None

hook_registry.register(HookEvent.PRE_TOOL_USE, my_hook, name="my_hook")
```

Matcher để trống hoặc `"*"` là mọi tool, tên chính xác là một tool, còn lại là
regex. Regex sai không khớp gì cả. Hook chỉ dành cho một số mission thì tự kiểm
tra harness bên trong hàm.

## Quan sát và giới hạn

- `MissionState.hook_events` có một bản ghi cho mỗi lần phát; `notes` của
  execution có một dòng tóm tắt khi hook can thiệp.
- Hook ném exception thì bị bỏ qua kèm cảnh báo, không làm hỏng lần chạy. Ngoại
  lệ là `request_permission`: lỗi thì chặn.
- Mission `deterministic` không chạy agent nên không có hook về tool và `Stop`.
