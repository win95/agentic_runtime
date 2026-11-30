"""Mask secret query parameters in log lines (websocket URLs, etc.).

The Lark SDK logs its websocket endpoint verbatim on connect and
disconnect (``connected to wss://...?...&access_key=...&ticket=...``).
Those query parameters are connection credentials, so the frame masks
them before any handler writes the line. The filter rewrites the
record's message once, on the logger that created it, so the SDK's own
``[Lark]`` handler and the root handlers both see the masked text.
"""

from __future__ import annotations

import logging
import re

# Query parameter names whose value is a credential. Matched as whole
# names (case-insensitive), so ``device_id`` / ``service_id`` stay
# readable for debugging.
SECRET_QUERY_PARAMS: tuple[str, ...] = (
    "access_key",
    "access_token",
    "app_secret",
    "key",
    "password",
    "secret",
    "sign",
    "signature",
    "ticket",
    "token",
)

MASK = "***"

_PARAM_RE = re.compile(
    r"(?P<sep>[?&;])(?P<name>"
    + "|".join(re.escape(name) for name in SECRET_QUERY_PARAMS)
    + r")=(?P<value>[^&#\s'\"]*)",
    re.IGNORECASE,
)


def redact_secret_params(text: str) -> str:
    """``text`` with every secret query parameter's value masked."""
    if not text or "=" not in text:
        return text
    return _PARAM_RE.sub(lambda m: f"{m.group('sep')}{m.group('name')}={MASK}", text)


class SecretParamRedactingFilter(logging.Filter):
    """Logging filter applying :func:`redact_secret_params` to records."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            message = record.getMessage()
        except Exception:  # noqa: BLE001 — never drop a log line
            return True
        redacted = redact_secret_params(message)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


_FILTER = SecretParamRedactingFilter()


def install_secret_redaction(*logger_names: str) -> None:
    """Attach the filter to the SDK logger(s) and to every root handler.

    Logger-level filters only see records created on that logger, so
    the SDK's ``Lark`` logger gets one (covers its own handler and the
    propagated copy); root handlers get one too, for any other logger
    that might print a credential-bearing URL. Idempotent.
    """
    for name in logger_names or ("Lark",):
        target = logging.getLogger(name)
        if _FILTER not in target.filters:
            target.addFilter(_FILTER)
    for handler in logging.getLogger().handlers:
        if _FILTER not in handler.filters:
            handler.addFilter(_FILTER)
