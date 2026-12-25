# Worker riêng theo agent

Mặc định mọi execution vào queue `celery` và chạy trên service `worker`. Khi một
agent cần chạy tách (việc quá dài, cần cấu hình riêng, không muốn lẫn log), cho nó
một queue và một worker riêng. Hiện chưa agent nào tách.

## Định tuyến

`app/services/execution_service.py` quyết định queue ở một chỗ, hàm
`queue_for_mission`:

1. `MISSION_QUEUE_MAP`: theo mission.
2. `AGENT_QUEUE_MAP`: theo agent.
3. Không có trong cả hai: queue `celery`.

API, lịch chạy và lượt chạy tiếp sau khi duyệt đều đi qua hàm này.

`POST /chat` chạy trong tiến trình `api`, không qua queue.

## Tách một agent

1. Thêm mission vào `MISSION_QUEUE_MAP`, hoặc agent vào `AGENT_QUEUE_MAP`.
2. Trong `docker-compose.yml`, chép service `worker`, đổi tên, đổi `-Q celery`
   thành `-Q <queue>` và đặt biến môi trường riêng.
3. Build lại image rồi khởi động lại `api`, `worker` (nơi gửi các lịch chạy) và worker mới.
4. Kiểm tra:
   - dừng worker mới rồi gửi một execution của mission đó: nó phải đứng ở `QUEUED`
     (`GET /executions/{id}`);
   - bật lại worker: execution chạy tiếp;
   - mission khác vẫn chạy trên `worker` chung.

Worker chỉ đọc harness của mission nó đang chạy, nên không cần lọc gì thêm.

## Cấu hình của worker

- Mỗi service đọc `.env` rồi `.env.<service>`; file riêng thắng khi trùng. Giá trị
  đặt thẳng trong `docker-compose.yml` thắng cả hai.
- Các map `*_MCP_TOOL_CAPABILITIES` nằm trong `.env` chung. Thiếu map thì tool MCP
  bị từ chối.
- Tool nào agent được dùng do `capabilities` của mission quyết định, không phải do
  biến môi trường của worker.
- Secret của app Lark đến từ Docker secret `lark_app_secret`
  (`runtime/env_secrets.py`).
- Sửa `.env` xong phải tạo lại container: `docker compose up -d --force-recreate worker`.

Khi khởi động, API và worker so các map đó với tool mà mission và skill cần, rồi
ghi một cảnh báo nếu lệch (`runtime/tools/mcp_config_check.py`). Đặt
`CONFIG_DRIFT_STRICT=true` để dừng luôn khi lệch.

## Phần vẫn dùng chung

Postgres, Redis, MinIO, API và beat. Worker không nối thẳng tới Qdrant hay Neo4j:
mọi truy vấn tài liệu đi qua `rag-mcp-server`.

## Rủi ro

Không có cảnh báo cho execution kẹt ở `QUEUED`. Định tuyến tới queue không có worker
thì execution nằm đó mãi: tác vụ dọn dẹp chỉ xử lý execution `RUNNING` quá hạn. Sau
mỗi lần đổi định tuyến, kiểm tra bằng tay như bước 4.
