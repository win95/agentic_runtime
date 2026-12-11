"""Mask secret query parameters in log lines (websocket URLs, etc.)."""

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
    """Attach the filter to the SDK logger(s) and to every root handler."""
    for name in logger_names or ("Lark",):
        target = logging.getLogger(name)
        if _FILTER not in target.filters:
            target.addFilter(_FILTER)
    for handler in logging.getLogger().handlers:
        if _FILTER not in handler.filters:
            handler.addFilter(_FILTER)
