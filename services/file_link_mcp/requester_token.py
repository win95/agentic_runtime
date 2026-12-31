"""Who is asking: the signed code lark-frame puts in Agent_CRM's prompt.

    <email>~<expiry, unix seconds>~<first 32 hex of HMAC-SHA256>

Format and reason: services/lark_frame/requester_token.py.

Env:
- ``CRM_REQUESTER_KEY``      same key as lark-frame (at least 32 characters)
- ``CRM_REQUESTER_ENFORCE``  1 = a bare email is refused. Leave it off on
  assistant-files: there the agent runtime itself fills in the email.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import time

KEY_MIN_LENGTH = 32
_CODE = re.compile(r"([^\s~@]+@[^\s~@]+)~(\d{10})~([0-9a-f]{32})")

UNSIGNED = 'email phải là mã requester trong dòng "Người dùng hiện tại", chép nguyên. Email trần không dùng được.'
EXPIRED = "Mã requester đã hết hạn: dùng mã trong tin nhắn hiện tại; không có thì nhờ người dùng nhắn lại."
INVALID = 'Mã requester không hợp lệ: chép nguyên mã trong dòng "Người dùng hiện tại".'


class Refused(ValueError):
    """The person could not be verified; the message is for the bot."""


def _enforced() -> bool:
    return os.environ.get("CRM_REQUESTER_ENFORCE", "").strip().lower() in ("1", "true", "yes", "on")


def resolve(value: str) -> str:
    """Service call: a tool's ``email`` argument -> the verified email."""
    raw = (value or "").strip().strip("`\"'")
    if not raw:
        return ""
    if "~" not in raw:
        if _enforced():
            raise Refused(UNSIGNED)
        return raw
    found = _CODE.fullmatch(raw)
    key = os.environ.get("CRM_REQUESTER_KEY", "").strip()
    if not found or len(key) < KEY_MIN_LENGTH:
        raise Refused(INVALID)
    email, expires, signature = found.group(1).lower(), found.group(2), found.group(3)
    expected = hmac.new(key.encode(), f"crm-requester.v1\n{email}\n{expires}".encode(), hashlib.sha256).hexdigest()[:32]
    if not hmac.compare_digest(signature, expected):
        raise Refused(INVALID)
    if int(expires) < time.time():
        raise Refused(EXPIRED)
    return email
