# Anthropic trực tiếp (direct API) — agent có `provider: anthropic`

Agent nào khai `provider: anthropic` trong YAML seed sẽ chạy Claude
**trực tiếp qua Anthropic Messages API** (không qua LiteLLM proxy);
agent khác ở lại provider global. Hiện chưa có agent nào được seed
(các agent `agent_lark_me` / `agent_lark_worker` / `admin_bot` đã gỡ
2026-12-23) — tạo agent mới bằng `make new-agent NAME=...` (template
mặc định `provider: openai` = global), sửa YAML sang `anthropic` nếu
muốn, rồi `make seed-agent AGENT=... MISSION=...`.

## Setup

File chung `.env`:

```env
LLM_MODEL=claude-haiku-5-5
ANTHROPIC_API_KEY=<key Anthropic console>
```

Model riêng cho từng agent có thể đặt qua placeholder `${...}` trong
YAML seed; seed loader vẫn cấp sẵn `${WORKER_LLM_MODEL}` /
`${ADMIN_LLM_MODEL}` (đọc từ `.env.seed`, để trống thì fallback về
`LLM_MODEL`). Model được pin vào AgentVersion lúc seed, runtime không
đọc các biến này.

Rồi `pip install -e ".[anthropic]"` (đã có trong `pyproject.toml`),
seed lại agent (provider đổi thì snapshot đổi → AgentVersion mới),
restart worker/API. Thiếu `ANTHROPIC_API_KEY` thì factory fail closed
với lỗi rõ ràng (`require_llm_config`), không fallback lặng lẽ sang
provider khác.

## Thiết kế provider theo agent

- Provider của agent nằm trong YAML seed (`seeds/agents/*.yaml`,
  scaffold từ `seeds/templates/agent.yaml.tpl`, field `provider:`) → lưu vào DB (`Agent.provider` /
  `AgentVersion.provider`) → snapshot so sánh provider nên đổi YAML
  + re-seed tự tạo version mới.
- Runtime **không** đọc `agent.provider` trực tiếp để chọn model.
  `runtime/agent_node/version.py` (`version_model_config`) copy `Settings` qua `model_copy` và set
  field riêng `agent_llm_provider` từ `agent_version.provider`
  (main agent) / `worker_version.provider` (worker). Factory tính
  provider hiệu dụng = `agent_llm_provider` (nếu có) else
  `llm_provider` global (`runtime/llm_factory.py:
  effective_llm_provider`).
- Quy ước: YAML `provider: openai` là label cũ, nghĩa là "provider
  global OpenAI-compatible" (LiteLLM proxy / Cloudflare) — map về
  global, không phải provider thật tên openai.
- **Không bao giờ override trực tiếp field `llm_provider`** của
  Settings copy: `resolved_llm_api_base` / `resolved_llm_api_key`
  suy ra từ `llm_provider`, override nó sẽ làm các agent khác trỏ
  nhầm base URL / key.
- **Router cố tình ở lại provider global**
  (`runtime/router/model.py` không set `agent_llm_provider`). Nhưng
  lưu ý: router fallback lấy model từ AgentVersion của agent — sau
  re-seed đó là `claude-haiku-5-5`, tên model KHÔNG hợp lệ trên
  provider global (Cloudflare). Trước khi restart phải set
  `ROUTER_LLM_MODEL` thành một model Workers AI hợp lệ (vd
  `@cf/google/gemma-4-26b-a4b-it`) hoặc `harness.router.model`
  trong mission YAML, nếu không router fail-open về `execute` cho
  mọi turn (chậm, tốn worker execution).
- **Flow-router theo provider của agent**: flow route classifier
  (`runtime/subgraph/flow.py`) dùng chung `model_config` với agent
  nên cũng chạy Claude — chấp nhận có chủ ý (nó phân loại bằng
  chính model của agent).
- **Embedding không đổi**: vẫn provider global (Cloudflare /
  proxy). Đường Anthropic chỉ phục vụ chat model.

## Model: claude-haiku-5-5

- Direct-API id `claude-haiku-5-5`, public từ 7/10/2026. Context
  window 1M tokens, max output 128K.
- Giá 2 tầng theo độ dài prompt: ≤100K tokens là $0.10/$0.50 per
  MTok (input/output); >100K nhảy 5x lên $0.50/$2.50.
- **Runtime vẫn cap context 256K** (`MAX_CONTEXT_TOKENS` trong
  `runtime/context_budget.py`, không đổi theo quyết định 2026-12-08):
  bảo thủ, an toàn, và có lợi cho chi phí — prompt không bao giờ
  vượt 256K, nhưng prompt >100K vẫn tính giá tầng cao.
- Tokenizer mới đếm ~30% token nhiều hơn Haiku 4.5 — budget ước
  tính cũ (dựa trên tiktoken/Gemma) sẽ lệch thấp.

## Temperature / thinking (Haiku 5.5)

- Model card bảo **omit temperature / top_p / top_k** cho Haiku 5.5.
  langchain-anthropic 1.7.10 chỉ tự strip 3 tham số này cho
  `claude-fable-5*`, KHÔNG strip cho Haiku 5.5 — nên factory
  (`_anthropic_chat_kwargs`) không truyền chúng (để None, lib tự
  lược None khỏi payload trước khi gọi API — đã verify bằng
  `_get_request_payload` offline: payload không có 3 key này).
  `WORKER_LLM_TEMPERATURE` / version temperature bị bỏ qua trên
  đường Anthropic cho model này. Model Claude khác (không phải
  Haiku 5.5) vẫn nhận `cfg.llm_temperature`.
- **Thinking: không bật tường minh.** Factory set `effort="low"`
  (`output_config.effort`) — mức reasoning tối thiểu. Hai điểm
  CHƯA XÁC MINH (không có key thật trên VM để gọi API):
  1. Profile của lib cho `claude-haiku-5-5` KHÔNG khai báo
     `reasoning_effort_levels` (khác `claude-sonnet-5-5` có
     low..max), nên chưa rõ API có chấp nhận
     `output_config.effort` trên Haiku 5.5 không. Dấu hiệu lỗi
     đầu tiên: HTTP 400 nhắc `output_config`/`effort` — fix một
     dòng: bỏ kwarg `effort` trong `_anthropic_chat_kwargs`.
  2. Chưa rõ thinking có tắt hoàn toàn được trên Haiku 5.5 không
     (Sonnet 5.5 thì không tắt được, theo Models API).
     `effort="low"` là knob gần nhất, không phải công tắc off đã
     kiểm chứng.
- Không gửi `extra_body.chat_template_kwargs` trên đường này
  (switch kiểu Qwen/Gemma, vô nghĩa với Claude).
- `max_tokens` trên đường Anthropic = full output reserve
  (8,192), KHÔNG áp cap 2,048 của policy `auto` — cap đó sinh ra
  để bound token thinking của Gemma, không áp dụng cho Claude.

## Prompt caching (KV cache)

- Factory tự gửi top-level `cache_control: {"type": "ephemeral"}`
  (TTL 5m, refresh miễn phí khi hit) trên MỌI call đường Anthropic
  (`_SystemFirstChatAnthropic` inject ở các choke point
  `_generate` / `_agenerate` / `_stream` / `_astream`). API tự
  cache prefix ổn định dài nhất: system prompt + tool definitions
  + phần đầu conversation chưa đổi. Ngưỡng tối thiểu Haiku 5.5 là
  512 token; prompt ngắn hơn thì không tạo cache entry (không lỗi).
  Tối đa 4 breakpoint; write 1.25x (5m) / 2x (1h), read 0.1x.
- Vì sao không gắn breakpoint tay vào block system: `create_deep_agent`
  ép `system_prompt` về `str` (nối chuỗi với base prompt trong
  deepagents), runtime ráp system prompt bằng chuỗi — factory không
  biết ranh giới block ổn định/động. Cache theo prefix của API đạt
  hiệu quả tương đương cho phần đầu ổn định (prompt_text + identity
  + plan); phần history/LTM/retrieval gắn sau trong cùng chuỗi
  system chỉ được cache tới token đầu tiên thay đổi.
- Worker hưởng lợi nhất: system prompt của worker chỉ là
  `prompt_text` thuần, ổn định tuyệt đối xuyên invocation trong một
  run → toàn bộ system string cache được.
- **Cách verify (live)**: gọi agent 2 lần cùng prefix trong 5 phút,
  đọc `usage` của response — lần 1 có
  `cache_creation_input_tokens > 0`, lần 2+ có
  `cache_read_input_tokens > 0`. Log response_metadata của LangChain
  (`response_metadata["usage"]`) hoặc bật LangSmith tracing.
- Chỉ bật cho provider anthropic — đường Cloudflare/LiteLLM không
  bị ảnh hưởng.
