# Quy ước comment trong code

## Một dòng

- **Module, class, function:** docstring hoặc comment tối đa **một dòng**.
- Không dùng banner `# --- Phase … ---`.
- Chi tiết thiết kế (F5, F11, …) nằm trong `docs/`, không trong code.

## Single-call (tên symbol duy nhất trong repo)

Khi `scripts/comment_audit.py` xác định symbol chỉ có **một** call site AST:

```python
def helper(...):
    """Gọi từ: app/services/foo.py::bar."""
```

## Framework entry

Route FastAPI / Celery task:

```python
"""Gọi từ: framework (route/task entry)."""
```

## Công cụ

```bash
.venv/bin/python -m scripts.comment_audit
.venv/bin/python -m scripts.comment_apply reports/comment-audit-YYYY-MM-DD.json
.venv/bin/python -m scripts.comment_apply reports/comment-audit-YYYY-MM-DD.json --prefix app/services
```

Sau apply: `ruff check` và pytest theo thư mục đã sửa.