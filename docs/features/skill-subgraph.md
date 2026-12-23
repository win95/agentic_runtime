# Skill map → flow subgraph

> 2026-12-23: các agent/mission nhắc tên bên dưới (hotel, agent Lark) đã
> bị gỡ khỏi repo; phần bài học và quyết định giữ lại làm lịch sử thiết kế.
> Hiện chưa có mission nào bật `flow_subgraph`.

## Mục đích
Biến skill map (kế hoạch trong `SKILL.md`) thành LangGraph subgraph do
code điều khiển, để agent không đi sai node, không ghi khi chưa được
xác nhận, và không trả control line cho người dùng.

## Thành phần chính
- `runtime/subgraph/flow.py`, `runtime/subgraph/common.py` — flow
  compiler (đường subgraph duy nhất còn lại).
- Skill map trong `skills/*/SKILL.md`;
  bật bằng `harness.flow_subgraph.enabled: true` trong mission.
- `ToolCallCap` — thứ tự node (`requires`) và trần tool-call theo flow.
- Doc: `docs/skill-maps.md`.

## Chạy / test
```bash
.venv/bin/python -m pytest -q tests/test_skill_maps.py tests/test_skill_subgraph.py \
  tests/test_flow_router_structured.py
make agent-check MISSIONS=<mission_id>
```

## Bài học từ đợt kiểm chứng Phase 3 (2026-11-14, pilot hotel)
Tóm tắt 2 báo cáo đã xóa (`reports/phase3-subgraph-verify-2e9ab1a.md`,
`reports/phase3-subgraph-fix-proposals.md`; xem lại bằng
`git show 48093a4:reports/<tên file>`):
- Kết quả run v4b: 109 pass / 32 fail; chỉ 17/32 câu trả lời có nghĩa;
  vòng lặp tool đã được chặn (tối đa 15 dòng audit thay vì ~160).
- Nguyên nhân gốc: regex `NEXT:` từ chối dòng có giải thích
  (`NEXT: WAIT — …`) → router rơi về "node kế tiếp" → bỏ qua `WAIT`,
  vượt qua bước xác nhận, đi tiếp sau node terminal và trả control line
  làm câu trả lời.
- Đề xuất theo thứ tự: P0 (parse `NEXT` chịu phần giải thích; parse lỗi
  thì dừng, không đoán node; node terminal không rơi xuống node kế) →
  P1 (budget tool-call theo node, repeat-guard nhớ mọi call lỗi, tách
  control plane khỏi câu trả lời) → P2 (route tất định bằng code, siết
  prompt node, bớt `stop_completion`).

## Quyết định chính
- 2026-11-15 (Direction C): chuyển từ "một agent mỗi node" sang "một
  agent mỗi flow" — lỗi của node compiler là cấu trúc, không phải bug
  parse để vá.
- 2026-11-16: xóa node compiler và plan gate (code chết); mission không
  dùng subgraph chỉ còn plan block tư vấn.
- Router chọn flow qua tool route có cấu trúc; flow terminal có `reply_tools`
  kết thúc lượt ngay sau khi trả lời, không gọi router lần hai.
