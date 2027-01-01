# Document Management

Quản lý tài liệu: file gốc nằm trên MinIO, metadata, version và quyền nằm
trên PostgreSQL (database `rag_service`). Thuộc RAG service
(`services/rag_mcp_server`, cổng 8002).

## Thiết kế

| Tầng | Chi tiết |
|---|---|
| MinIO | Bucket `documents` (`MINIO_DOCUMENTS_BUCKET`). Mỗi version là một object bất biến: `docs/{doc_id}/v{n}/{filename}`. Upload mới là object mới, không ghi đè. |
| PostgreSQL | Bảng `documents`: một row cho một version, unique `(doc_id, version)`. Bảng `document_acls`: quyền cấp thêm (`doc_id`, `principal_user_id`, `permission` là `read` hoặc `write`). Migration `services/rag_mcp_server/alembic/versions/0001_rag_tables.py`. |
| Service | `services/rag_mcp_server/rag/app/services/document_service.py` |
| API | `services/rag_mcp_server/rag/app/routers/documents.py` |

MinIO được ghi trước, row DB ghi sau: lỗi MinIO thì không có row nào trỏ tới
object thiếu; lỗi DB thì còn lại một object mồ côi, vô hại. Giới hạn upload
50 MB (`MAX_CONTENT_BYTES`).

## Quyền: thiếu quyền thì coi như không có

Luật nằm ở `check_access_async`; router chỉ dịch kết quả thành mã HTTP.

- Người dùng (JWT) đọc và ghi khi là owner (`owner_user_id` bằng `sub` của
  JWT) hoặc được cấp quyền. Quyền `write` bao gồm `read`.
- Gọi bằng service key thì chỉ thấy tài liệu của service (`owner_user_id` là
  NULL). Service key không xem được tài liệu của người dùng.
- Không có quyền và không tồn tại trả về cùng một lỗi 404, không bao giờ 403,
  để không lộ việc tài liệu có tồn tại.
- Chỉ owner được cấp quyền; với tài liệu của service thì là service key.

Upload bằng JWT thì owner là `sub`; bằng service key thì owner là NULL.

## API

Xác thực bằng `Authorization: Bearer <JWT>` hoặc `X-API-Key`
(`RAG_SERVICE_API_KEY`). JWT cần `JWT_SECRET` trùng với user service.

| Method | Endpoint | Ghi chú |
|---|---|---|
| POST | `/documents` | multipart `file` (kèm `title`, `asset_id` nếu có), trả 201, version 1 |
| GET | `/documents` | version mới nhất của mọi tài liệu người gọi đọc được |
| GET | `/documents/{doc_id}` | metadata version mới nhất |
| GET | `/documents/{doc_id}/download` | nội dung version mới nhất |
| POST | `/documents/{doc_id}/versions` | multipart `file`, tạo version mới (cần quyền `write`) |
| POST | `/documents/{doc_id}/grants` | body `{principal_user_id, permission}`, chỉ owner |

## Giới hạn

- Upload không đưa tài liệu vào tìm kiếm. Chỉ tài liệu của service được
  embed, vào collection của worker, khi chạy
  `scripts/manual/lark_worker_ingest.py`; file phải là văn bản UTF-8.
- Tìm kiếm chưa kiểm tra quyền: chunk trong Qdrant trả về cho mọi người gọi.
  Muốn nối quyền vào tìm kiếm thì trước hết phải chốt agent hỏi với danh tính
  của ai.
- Chưa thu hồi được quyền đã cấp, chưa xóa được tài liệu, chưa có link tải
  trực tiếp từ MinIO.
- Upload và tải về chưa chạy được trong container `rag-mcp-server` (xem
  "Known limits" trong `services/rag_mcp_server/README.md`).
