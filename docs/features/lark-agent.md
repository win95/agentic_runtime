# Agent Lark (`agent_lark_me`)

## Mục đích
Bot Lark (app "AAMP CLI") trả lời người dùng trong DM / group: tra task
quá hạn / đến hạn, gửi card, tạo group cảnh báo, đóng sự cố, nhắc task,
hỏi lịch bận. Chỉ người trong allowlist mới được phục vụ.

## Thành phần chính
- **Frame nhận tin:** `services/lark_frame/` (service compose
  `lark-frame`; transport `webhook` mặc định hoặc `websocket` qua
  `LARK_TRANSPORT`). Kiểm allowlist → `POST /lark/users/sync`
  (`app/routers/lark.py`, lazy sync user) → `POST /executions`.
- **Worker:** service `worker-lark` chạy mission `agent_lark_me_mission`
  (`seeds/missions/agent_lark_me_mission.yaml`, agent
  `seeds/agents/agent_lark_me.yaml`).
- **Chính sách agent:** `runtime/agents/lark.py` (`LarkAgent.scope_tool`)
  — tool Lark chỉ được chạm chat của chính run (chat input + group run
  tự tạo); `open_id` người hỏi được inject, không phải tham số model.
- **Skill map:** `skills/agent-lark/SKILL.md` — node `route` →
  `task-query`, `card`, `calendar-query`, `base-query`, `answer`, `alert-create` /
  `alert-send`, `alert-resolve`, `task-remind`, `task-sync`. Chạy bằng flow subgraph
  (`harness.flow_subgraph.enabled: true`).
- **Tool ghi (in-process):** `runtime/tools/lark_tools.py` —
  `lark_create_group`, `lark_send_message`, `lark_send_card`,
  `lark_upload_image`, `lark_add_members`, `lark_reply_message`,
  `lark_update_group` (capability `lark_messaging`).
- **Tool đọc:** qua MCP (xem [mcp-integration.md](mcp-integration.md)).
- **Card:** `runtime/integrations/lark_card.py` dựng JSON card từ
  title + markdown + nút link; model không tự viết markup.
- **Client + thông báo lỗi:** `runtime/integrations/lark_client.py`
  (SDK `lark-oapi`, lỗi API → dict có cấu trúc),
  `runtime/integrations/lark_notify.py` (báo 1 tin khi run FAILED, chỉ
  khi harness bật `notifications.lark_failure_notice`).

## Chạy / test
```bash
make seed-agent AGENT=agent_lark_me MISSION=agent_lark_me_mission   # chỉ seed agent này
.venv/bin/python -m pytest -q tests/test_lark_*.py
.venv/bin/python scripts/manual/lark_me_test.py --self-test           # kiểm tra tay, không sửa gì
make agent-check                                                       # live check, ghi MLflow
```

## Quyết định chính
- Không seed toàn bộ (`make seed`) cho agent này; chỉ `seed-agent`.
- Loop mới tạo lần đầu ở trạng thái DISABLED; sau đó DB là nguồn sự thật: seed lại giữ
  `enabled` đã lưu và các key trong `preserve_input_keys` (remind loop: `recipients`,
  đổi bằng `PATCH /schedules/{id}`).
- Fast router (AR-19): không còn routing bằng keyword/regex. Mỗi tin (sau validate,
  `mode` theo lịch và giới hạn pending) được phân loại bằng 1 call model nhanh
  `harness.router.model` (`@cf/meta/llama-3.1-8b-instruct-fp8-fast` — đổi từ
  granite ngày 2026-11-30 sau khi probe chứng minh granite phân loại 0/3;
  null → `ROUTER_LLM_MODEL` → model của agent). Prompt gọn (PR #16) + fix
  `reply_key` (chỉ khi `fast_answer` và trả lời đúng lượt này). Câu trả lời
  soạn sẵn nằm ở `router.canned_replies` (model chọn `reply_key`); model
  lỗi/timeout → `router.fallback_decision` (mặc định `execute`).
  Deep agent vẫn dùng model của agent version (gemma-4).
- Base (2026-12-02): capability `lark_base`, flow `base-query`
  (`lark_list_base_tables` + `lark_search_base_records` qua MCP) — đọc
  Base khi biết `app_token`; Lark không có API liệt kê Base.
- Không sandbox (mission chỉ gọi Lark API).
- Tối ưu context (nhánh `lark-optimize`): ngân sách lịch sử khai báo
  trong skill map (`history_tokens`, `route_history_tokens: 0` — router
  chỉ thấy catalog); mission chỉ load skill nó khai báo.
- `harness.security.user_runnable: false` — chỉ API key dịch vụ (frame)
  chạy được mission.
