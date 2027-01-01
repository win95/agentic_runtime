"""Signed requester: proof, for the CRM tools, of who sent the message.

The model fills in the ``requester`` / ``email`` arguments of the tools, so a
bare email proves nothing. This frame knows the sender from Lark and signs a
short-lived code; the bot copies it; awing-base and file-link-mcp verify it:

    <email>~<expiry, unix seconds>~<first 32 hex of HMAC-SHA256>

signed text: ``crm-requester.v1\\n<email>\\n<expiry>``. The key
(CRM_REQUESTER_KEY) is shared with those two services and never given to the
bot's container.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import time

KEY_MIN_LENGTH = 32
TTL_SECONDS = 1800

# Also a cut or altered copy: whatever follows an email like this is ours.
_IN_TEXT = re.compile(r"([^\s~@|<>()\[\]`\"']+@[^\s~@|<>()\[\]`\"']+)~\d{9,}(?:~[0-9A-Za-z]*)?")


def sign(key: str, email: str, ttl: int = TTL_SECONDS) -> str:
    """Service call: the code for this person, "" without a key or an email."""
    email = (email or "").strip().lower()
    if not key or "@" not in email or "~" in email:
        return ""
    expires = str(int(time.time()) + max(60, int(ttl)))
    text = f"crm-requester.v1\n{email}\n{expires}"
    return f"{email}~{expires}~{hmac.new(key.encode(), text.encode(), hashlib.sha256).hexdigest()[:32]}"


def scrub(text: str) -> str:
    """Service call: codes in a bot answer -> the plain email."""
    return _IN_TEXT.sub(r"\1", text) if text and "~" in text else text
