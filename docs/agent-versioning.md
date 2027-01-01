# Agent versioning

Hành vi của một agent do bốn thứ quyết định: system prompt, model, danh sách tool
được phép, và bản thân các tool (tên, mô tả, schema, quyền). Chỉ ghim prompt thì
chưa đủ: đổi một dòng mô tả tool cũng đổi cách agent chọn tool.

Vì vậy version là **toàn bộ cấu hình agent, như một đơn vị**. Mỗi `AgentVersion`
là một snapshot không đổi gồm:

- prompt (nguyên văn) và số version trên MLflow Prompt Registry, nếu có;
- provider, model, temperature;
- `allowed_tools`, giới hạn đọc lịch sử `session_history` (NULL = dùng mức chung);
- tool manifest: tên, mô tả, capability, permission, input schema, implementation,
  timeout, retry, `read_only`, kèm SHA-256;
- `git_sha` lúc chụp (NULL khi chụp ngoài git checkout, ví dụ trong container).

## Deploy và quay lui

```bash
# Sửa seeds/agents/<agent_id>.yaml rồi tạo version mới, active luôn:
python scripts/register_agent_version.py --agent-id <agent_id>
python scripts/register_agent_version.py --all

# Tạo nhưng chưa active / kèm đăng ký prompt lên MLflow:
python scripts/register_agent_version.py --agent-id <agent_id> --no-activate
python scripts/register_agent_version.py --agent-id <agent_id> --register-prompt
```

`make seed`, `make seed-agent` và `python -m seeds.load_missions` cũng tạo version.
Seed lại mà cấu hình không đổi thì không có version mới; đổi thì thành version mới
và active luôn.

Quay lui qua API (cần `X-API-Key`):

```text
GET  /agents/{agent_id}/versions            danh sách, mới nhất trước
GET  /agents/{agent_id}/versions/{version}
POST /agents/{agent_id}/versions/{version}/activate
```

Model được ghim lúc seed. Hai agent đang có ghi thẳng `model: claude-haiku-5-5`
trong YAML; template của `make new-agent` ghi `${LLM_MODEL}`, loader thay bằng giá
trị trong env lúc seed. Đổi env rồi mà chưa seed lại thì version vẫn giữ model cũ.

## Runtime dùng version thế nào

- **Prompt** chạy là text đã ghim trong version. Runtime không bao giờ đọc prompt từ
  MLflow.
- **Model** là `provider`, `model`, `temperature` của version; base URL và key vẫn
  lấy từ env.
- **`allowed_tools`** chặn thật trong `runtime/tools/registry.py::check`, nhưng chỉ
  với tool **built-in có ghi**. Tool đọc không cần khai. Tool MCP do capability map
  và `capabilities` của mission quyết định (`services/mcp_tools/README.md`).
- **Drift:** hash manifest hiện tại khác hash đã ghim thì ghi cảnh báo và
  `agent_version_drift=true`. Lần chạy vẫn tiếp tục bằng tool hiện tại.

Khi agent không có version active:

| Đường chạy | Kết quả |
|---|---|
| `POST /chat` | Trả 409 |
| Mission `mode: research` | Execution FAILED, lỗi "no active agent version" |
| Mission khác | Vẫn chạy: model từ env, prompt mặc định `DEFAULT_SYSTEM_PROMPT` (`runtime/deep_agent.py`), không có cổng `allowed_tools`, có ghi chú trong execution |

Mỗi execution ghi `agent_version` và `agent_version_drift`. `agent_version` NULL
nghĩa là không có version active hoặc mission không khai agent. `POST /chat` không
tạo execution nên không lưu hai giá trị này.

## MLflow Prompt Registry

`python scripts/register_prompts.py --prompt <agent_id>` đưa `system_prompt` trong
YAML lên MLflow để xem và so sánh. Sửa prompt trên MLflow không đổi gì ở runtime:
phải sửa YAML rồi tạo version mới.

## Giới hạn

- Manifest chỉ gồm tool built-in. Tool MCP phụ thuộc server đang cấu hình nên không
  được ghim, và đổi chúng không tính là drift.
- Drift chỉ được ghi nhận, không chặn lần chạy.
- Version không lưu danh sách skill; skill lấy theo mission.
