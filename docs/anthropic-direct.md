# Anthropic trực tiếp — agent có `provider: anthropic`

Agent khai `provider: anthropic` trong YAML gọi Claude thẳng qua Anthropic Messages
API, không qua LiteLLM. Hai agent đang có (`lark_assistant`, `lark_research`) đều
dùng cách này với `claude-haiku-5-5`. Agent khác, router và embedding dùng provider
chung (`LLM_PROVIDER`).

## Cài đặt

1. `ANTHROPIC_API_KEY` trong `.env`.
2. `pip install -e ".[anthropic]"`.
3. Trong `seeds/agents/<agent_id>.yaml`: `provider: anthropic` và `model:` là id của
   Anthropic API (ví dụ `claude-haiku-5-5`).
4. `make seed-agent AGENT=<agent_id> MISSION=<mission_id>`, vì model được ghim vào
   AgentVersion.
5. Khởi động lại `api` và `worker` nếu đổi `.env`.

Thiếu key thì factory báo lỗi rõ (`require_llm_config`), không chuyển sang provider
khác.

## Chọn provider theo agent

- YAML → `AgentVersion.provider` → `runtime/agent_node/version.py`
  (`version_model_config`) đặt `agent_llm_provider` trên một bản copy của Settings →
  `runtime/llm_factory.py::effective_llm_provider`.
- `provider: openai` nghĩa là "provider chung" (LiteLLM, Bedrock hoặc Cloudflare theo
  `LLM_PROVIDER`), không phải OpenAI.
- **Không override `llm_provider` trên bản copy.** Base URL và key suy ra từ nó, nên
  đổi nó sẽ trỏ nhầm endpoint. Chỉ đặt `agent_llm_provider`.
- **Router luôn ở provider chung.** Model của nó lấy theo thứ tự:
  `harness.router.model` của mission, `ROUTER_LLM_MODEL`, model của AgentVersion,
  `LLM_MODEL`. Agent chạy Anthropic thì tên model Claude có thể không có trên
  provider chung; khi đó phải đặt một trong hai giá trị đầu, nếu không router lỗi và
  chuyển mọi lượt sang worker. `POST /chat` và nghiên cứu không dùng router.
- Flow subgraph (`runtime/subgraph/flow.py`) phân loại bằng chính model của agent.

## Tham số gửi đi

| Tham số | Giá trị |
|---|---|
| `temperature`, `top_p`, `top_k` | Không gửi cho Haiku 5.5, nên temperature trong YAML không có tác dụng. Model Claude khác vẫn nhận temperature |
| `effort` | `low`, để giữ mức suy luận thấp nhất |
| `max_tokens` | Theo vai trò: router `ROUTER_LLM_MAX_TOKENS` (512), agent `AGENT_LLM_MAX_TOKENS` (4000), worker `WORKER_LLM_MAX_TOKENS` (8192). Nghiên cứu đặt mức riêng cho từng bước trong `runtime/research.py` |
| `cache_control` | `ephemeral` trên mọi lệnh gọi |

Context mỗi lần chạy bị giới hạn 256.000 token (`MAX_CONTEXT_TOKENS`), thấp hơn
cửa sổ của model, để giữ chi phí.

## Prompt cache

API cache phần đầu ổn định dài nhất: system prompt, định nghĩa tool và phần đầu hội
thoại chưa đổi. Phần thay đổi (lịch sử, tài liệu tìm được) nên đứng sau phần ổn định,
vì cache dừng ở token đầu tiên khác đi.

Kiểm tra: gọi hai lần cùng phần đầu trong 5 phút và đọc `usage` của response. Lần đầu
có `cache_creation_input_tokens`, lần sau có `cache_read_input_tokens`.

## Chi phí

`runtime/llm_cost.py` tính tiền từng lệnh gọi. Giá Haiku 5.5 cho 1 triệu token:

| | Prompt đến 100.000 token | Prompt dài hơn |
|---|---|---|
| Input / output | $0,10 / $0,50 | $0,50 / $2,50 |

Đọc cache tính 0,1 lần giá input, ghi cache 1,25 lần.

| Trần | Biến | Mặc định |
|---|---|---|
| Mỗi lần chạy | `COST_CAP_EXECUTION_USD` | $0,50 |
| Mỗi mission mỗi ngày | `COST_CAP_MISSION_DAY_USD` | $5 |
| Toàn hệ thống mỗi ngày | `COST_CAP_ACCOUNT_DAY_USD` | $20 |

Bộ đếm nằm trong Redis (`llm:run_cost:<execution_id>`, `llm:cost:mission:<id>:<ngày>`,
`llm:cost:account:<ngày>`).

## Giới hạn

- Vượt trần ngày thì mission runtime ở chế độ active dừng lại đến hôm sau, còn execution do
  người dùng gọi vẫn chạy với ngân sách worker giảm một nửa
  (`COST_CAP_DEGRADED_WORKER_BUDGET_RATIO`). `POST /chat` cộng tiền vào bộ đếm nhưng
  chỉ bị chặn bởi trần mỗi lần chạy.
- Redis dừng thì không đếm được và không chặn được chi phí.
- Model không có trong bảng giá không được cộng vào trần ngày bằng USD; chỉ có trần
  token cho mỗi lần chạy (`COST_CAP_EXECUTION_UNPRICED_TOKENS`).
- Cột token của bảng `llm_usage` trống với model Anthropic, vì
  `runtime/middleware/callbacks.py` chỉ đọc `llm_output["token_usage"]`. Chi phí
  không bị ảnh hưởng.
