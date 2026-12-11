# Missions Runtime Active (`missions_runtime_mission`)

Mission beat-driven: khám phá Lark Base **Activity**, đối chiếu calendar + Lark task.
Dùng agent `agent_lark_me` + skill `agent-lark`. Kết quả trong `work_state` / execution output.

## Lark Base

| Key | Value |
|-----|--------|
| URL | https://qjpwp72tlaxx.jp.larksuite.com/base/DCE0bCzXYapvV0sePoOjk3napKf?table=blkpNkB7txKpgEor |
| `app_token` | `DCE0bCzXYapvV0sePoOjk3napKf` |
| Bảng ưu tiên | **Activity** (`table_id` = `tbl…` sau `lark_list_base_tables`) |

Tham số `table=blkpNkB7txKpgEor` trên URL là block UI — không dùng làm `table_id` API.

### Khám phá Base (operator)

Cần `LARK_APP_ID` / `LARK_APP_SECRET` trong `.env` (cùng app như `agent_lark_me`).

```bash
.venv/bin/python -c "
from runtime.integrations.lark_knowledge import list_base_tables
import json
print(json.dumps(list_base_tables(app_token='DCE0bCzXYapvV0sePoOjk3napKf'), indent=2, ensure_ascii=False))
"
```

Ghi `table_id` bảng Activity vào `work_state` sau round 1; chỉnh `execution.base_config` trong
[`seeds/missions/missions_runtime_mission.yaml`](../seeds/missions/missions_runtime_mission.yaml) nếu cần thêm field mapping.

## Seed

```bash
.venv/bin/python -m seeds.load_missions
alembic upgrade head   # mission_runtimes tables (0020)
```

## Session scheduler

Dùng **một session cố định** (pattern `^[A-Za-z0-9_-]{1,64}$`):

`session_id`: `active_missions_runtime`

## Bootstrap runtime + bật active

Tiền đề: Celery worker + beat, `MISSION_RUNTIME_ACTIVE_TICK_MINUTES=5`, API key.

1. Tạo runtime row (một execution — `write_plan` / `ensure_runtime`):

```bash
curl -sS -X POST "$PLATFORM_BASE_URL/executions" \
  -H "X-API-Key: $API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "mission_id": "missions_runtime_mission",
    "session_id": "active_missions_runtime",
    "input": { "mode": "active_round", "message": "bootstrap" }
  }'
```

2. Lấy `mission_runtime_id` từ DB hoặc admin UI; hoặc list runtimes rồi activate:

```bash
curl -sS -H "X-API-Key: $API_KEY" "$PLATFORM_BASE_URL/mission-runtimes/active"
curl -sS -X POST -H "X-API-Key: $API_KEY" \
  "$PLATFORM_BASE_URL/mission-runtimes/<runtime_id>/activate"
```

3. Beat tick ~5 phút/lần, tối đa 5 chu kỳ hoàn thành (`MISSION_RUNTIME_ACTIVE_MAX_CYCLES`), mỗi chu kỳ tối đa 20 todo, nghỉ 1h giữa các chu kỳ rồi check lại mission từ đầu.

4. Theo dõi: `mission_runtime_todos`, `mission_runtimes.work_state`, executions `input.mode == active_round`.

5. Tắt tay: `POST /mission-runtimes/{id}/deactivate` body `{"reason":"manual"}`.

## Giới hạn

- Base/calendar: **đọc only** (xem [`docs/mission-runtime.md`](mission-runtime.md)).
- Lark frame mặc định vẫn `agent_lark_me_mission` — mission này không cần đổi `LARK_MISSION_ID`.