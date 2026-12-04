# Tóm tắt tính năng (docs/features)

Bản tóm tắt ngắn bằng tiếng Việt cho từng mảng tính năng. Mỗi file gồm:
mục đích, thành phần chính + đường dẫn, cách chạy / test, quyết định
chính. Chi tiết đầy đủ vẫn nằm ở các doc gốc trong `docs/` và README.

Thư mục này ra đời trong đợt dọn repo 2026-11-29: các file phụ trợ sinh
ra trong quá trình code (báo cáo kiểm chứng, doc theo phase) được tóm
tắt vào đây rồi xóa. Bản gốc vẫn đọc được bằng
`git show 48093a4:<đường dẫn cũ>`.

| Tính năng | File | Doc chi tiết |
|---|---|---|
| Agent Lark (`agent_lark_me`) | [lark-agent.md](lark-agent.md) | `services/lark_frame/README.md`, `skills/agent-lark/SKILL.md` |
| Tích hợp MCP (Lark MCP chính thức) | [mcp-integration.md](mcp-integration.md) | `services/mcp_tools/README.md` |
| Lịch Lark (free/busy) | [lark-calendar.md](lark-calendar.md) | `runtime/tools/lark_calendar_tools.py` |
| Audit & observability (MLflow) | [observability-audit.md](observability-audit.md) | `docs/agent-check-pipeline.md` |
| Skill map → flow subgraph | [skill-subgraph.md](skill-subgraph.md) | `docs/skill-maps.md`, `docs/hotel-reception.md` |
| Hybrid retrieval (vector + graph) | [hybrid-retrieval.md](hybrid-retrieval.md) | `docs/hybrid-retrieval.md` |

Lệnh test chung (giống nhau trước/sau mỗi thay đổi):

```bash
.venv/bin/python -m pytest -q --continue-on-collection-errors
```
