# Batch ingest

Dữ liệu vào RAG service theo lô: một job đọc file JSON trong inbox, kiểm tra
từng dòng rồi ghi vào kho. Chạy lại không nhân đôi dữ liệu. Code nằm ở
`services/rag_mcp_server/rag/ingest/`.

## Luồng

```
inbox (thư mục local, hoặc bucket MinIO)
   │  rag-beat hẹn giờ mỗi INGEST_INTERVAL_SECONDS, rag-worker chạy
   ▼
run.py: tên file → loại dòng; schemas.py kiểm tra từng dòng
   ▼
loaders.py ghi vào kho
   ├─ dòng lỗi → bảng ingest_quarantine (giữ nguyên JSON + lỗi)
   └─ mỗi file → một dòng ingest_runs (SUCCEEDED / PARTIAL / FAILED)
```

## Định dạng file

Một file là một JSON array, mỗi phần tử là một dòng. Phần tên trước dấu `-`
đầu tiên quyết định loại: `faults.json`, `faults-2026-11.json`. File mẫu nằm
trong `services/rag_mcp_server/rag/ingest/samples/`.

| File | Trường | Kho đích |
|---|---|---|
| `faults` | id, asset_id, code, title, description?, severity? (low/medium/high), occurred_at, resolved_at?, technician?, action? | Postgres `fault_history` |
| `maintenance` | id, asset_id, date, action, technician?, notes? | Postgres `maintenance_records` (đang lỗi, xem Giới hạn) |
| `sensor_readings` | id, asset_id, metric (lower_snake_case), value, unit?, at | Postgres `sensor_readings` |
| `documents` | id, title, content (tối đa 10.000 ký tự), category?, asset_id?, component_id?, building_id?, node_ids? | Qdrant `technical_documents` |
| `relations` | from_id, from_label, relation (UPPER_SNAKE_CASE), to_id, to_label | Ontology (Neo4j + trạng thái ở Postgres) |

Ngày viết ISO (`2026-11-03T09:15:00`). `resolved_at` không được trước
`occurred_at`. Các bảng Postgres nằm trong database `rag_service`.

Tài liệu có `asset_id` được ghi thêm quan hệ `DOCUMENTED_BY` (Asset →
Document), để hybrid search đi từ tài sản tới được tài liệu.

## Chạy

```bash
make ingest-dry-run   # chỉ kiểm tra định dạng, không ghi gì
make ingest           # chạy inbox một lần

# Chạy lại các dòng trong quarantine sau khi sửa:
python -m services.rag_mcp_server.rag.ingest.run --retry
# Chạy lại cả file đã SUCCEEDED:
python -m services.rag_mcp_server.rag.ingest.run --force
# Một file lẻ, không qua inbox:
python -m services.rag_mcp_server.rag.ingest.run --file /đường/dẫn/faults-2026-11.json
# Đọc inbox từ MinIO:
python -m services.rag_mcp_server.rag.ingest.run --minio
```

Ngoài lịch và lệnh trên, MCP tool `rag_ingest_batch` cũng chạy một lượt. Không
có REST endpoint cho việc này.

## Chạy lại và sửa lỗi

- **File đã SUCCEEDED bị bỏ qua** ở lần sau, tính theo tên file. Sửa nội dung
  thì phải đổi tên file hoặc dùng `--force`.
- **File PARTIAL được chạy lại** mỗi lượt cho tới khi hết lỗi.
- **Ghi không trùng:** Postgres cập nhật theo `id`, quan hệ cập nhật theo hai
  đầu. Qdrant bỏ qua `id` đã có, nên sửa nội dung tài liệu mà giữ `id` cũ thì
  Qdrant vẫn giữ bản cũ, kể cả khi dùng `--force`; hãy dùng `id` mới.
- **Quarantine:** sửa JSON ngay trong bảng `ingest_quarantine` rồi chạy
  `--retry`. Thành công thì status chuyển từ `pending` sang `retried`.
- **FAILED** nghĩa là cả file không đọc được: sai loại, sai JSON, hoặc không
  phải array.
- **Qdrant hoặc model embedding hỏng** thì mọi dòng của file `documents` vào
  quarantine và file là PARTIAL.
- File trong inbox không bị xóa sau khi xử lý; tự dọn khi cần.

## Biến môi trường

Đọc bởi `services/rag_mcp_server/config.py`.

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `INGEST_INTERVAL_SECONDS` | `1800` | Chu kỳ chạy |
| `INGEST_INBOX_DIR` | `services/rag_mcp_server/rag/ingest/inbox` | Thư mục inbox local |
| `INGEST_USE_MINIO` | `false` | Đọc inbox từ MinIO theo lịch |
| `INGEST_MINIO_BUCKET` | `ingest-inbox` | Bucket inbox |

## Giới hạn

- **`maintenance` chưa ghi được dòng nào.** File dùng `date`, `action`,
  `notes`, còn bảng có `performed_at`, `title`, `description`, nên mọi dòng
  vào quarantine.
- **`--retry` luôn ghi tài liệu vào collection mặc định**, kể cả dòng vốn
  thuộc collection của worker.
- Trong compose, `rag-worker` đọc thư mục inbox nằm trong image, không phải
  thư mục trong repo; `documents` và inbox MinIO chưa chạy được trong
  container (xem "Known limits" trong `services/rag_mcp_server/README.md`).
