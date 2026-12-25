# Admin UI — theo dõi agent và harness (chỉ đọc)

App riêng, chạy cạnh API. Nó đọc Postgres, Redis, platform API, YAML trong `seeds/`
và cấu hình, rồi hiện lên một trang web. Không có nút nào ghi dữ liệu: các nút thao
tác hiện ra nhưng bị tắt.

App không có đăng nhập, nên chỉ mở ở `127.0.0.1`. Không publish cổng này ra ngoài.

## Chạy

Cần platform API (:8000), Postgres (:5432) và Redis (:6379) đang chạy trên máy.

```bash
make run-admin-ui                                                 # chạy trên máy
docker compose -f docker-compose.dev.yml up -d --build admin-ui   # hoặc bằng Docker
curl http://127.0.0.1:8004/api/health
```

Mở `http://127.0.0.1:8004/`. Biến riêng nằm trong `.env.admin-ui` (tạo từ
`.env.admin-ui.example`). Số liệu lấy từ log (router, drift) chỉ có khi đặt
`ADMIN_UI_LOG_PATH`.

## Màn hình và endpoint

Mọi endpoint là GET, chi tiết ở [API_CONTRACT.md](API_CONTRACT.md).

| Màn | Endpoint |
|---|---|
| Tổng quan | `/api/health`, `/api/overview`, `/api/missions`, `/api/runtimes`, `/api/executions?limit=5`, `/api/router` |
| Missions | `/api/missions` |
| Agents & Versions | `/api/agents` |
| Runtimes & Todos | `/api/runtimes`, `/api/runtimes/{id}/todos` |
| Executions | `/api/executions?limit=50` |
| Harness Limits | `/api/limits` |
| Chi phí | `/api/cost` |
| Router | `/api/router` |
| Schedules & Loops | `/api/schedules` |
| Tools / MCP / Lark | `/api/tools` |
| Cài đặt | `/api/settings` (secret chỉ hiện tên và trạng thái đã đặt hay chưa) |

Lượt chat của Lark_Assistant (`POST /chat`) không tạo execution: xem tiền của nó ở
màn Chi phí, còn nội dung ở nhật ký hội thoại của `services/lark_frame`.

## Khi thiếu dữ liệu

- Nguồn nào không đọc được thì API vẫn trả 200, kèm lý do trong `unavailable`. Trang
  hiện phần đọc được và một dòng cảnh báo.
- Trường thiếu hiện `—`; không bịa số.
- Việc chờ duyệt chỉ xem được ở đây; duyệt bằng card Lark.

## Sửa code

Frontend là một file, không có bước build: `static/index.html`. Đổi hình dạng response
thì sửa cả `API_CONTRACT.md`. Một số trường có hai tên (alias) vì trang đọc tên thứ
hai; xem contract trước khi bỏ. Test: `tests/test_admin_ui.py`.
