"""Who is asking: the CRM Staff row (Dept, open_id) kept by user-service."""

from __future__ import annotations

import json
import logging
import os
import time
from urllib.parse import urlencode

import urllib3

from services.file_link_mcp.lark_workspace import LarkError

logger = logging.getLogger(__name__)
_http = urllib3.PoolManager(timeout=urllib3.Timeout(connect=2.0, read=4.0), retries=False)
_cache: dict[str, tuple[float, dict]] = {}
CACHE_SECONDS = 60


def person(email: str) -> dict:
    """``{in_staff, open_id, dept, name…}``; LarkError when it cannot be checked."""
    email = (email or "").strip().lower()
    if "@" not in email:
        raise LarkError("cần email người dùng hiện tại")
    hit = _cache.get(email)
    if hit and hit[0] > time.time():
        return hit[1]
    base, key = os.environ.get("USER_SERVICE_URL", "").rstrip("/"), os.environ.get("USER_SERVICE_API_KEY", "")
    try:
        if not base or not key:
            raise ValueError("USER_SERVICE_URL / USER_SERVICE_API_KEY chưa cấu hình")
        r = _http.request("GET", f"{base}/authz/crm/subject?{urlencode({'email': email})}", headers={"X-Service-Key": key})
        if r.status != 200:
            raise ValueError(f"HTTP {r.status}")
        out = json.loads(r.data)
    except Exception as exc:  # noqa: BLE001 — unknown person = no access
        logger.warning("user-service subject lookup failed: %s", exc)
        raise LarkError("chưa kiểm tra được phòng ban của người hỏi, thử lại sau") from exc
    _cache[email] = (time.time() + CACHE_SECONDS, out)
    return out


def in_dept(email: str, dept: str) -> bool:
    p = person(email)
    want = (dept or "").strip().casefold()
    return bool(p.get("in_staff") and want and str(p.get("dept") or "").strip().casefold() == want)
