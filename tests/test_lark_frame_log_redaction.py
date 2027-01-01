"""lark-frame log redaction: credential query params never reach a log line."""

import logging

from services.lark_frame.log_redaction import (
    MASK,
    install_secret_redaction,
    redact_secret_params,
)

# Same shape as the SDK's connect line (values are fakes).
SDK_URL = (
    "wss://msg-frontier-sg.larksuite.com/ws/v2?fpid=493&aid=552564"
    "&device_id=7713958709285654278&access_key=deadbeefcafef00d"
    "&service_id=335546&ticket=tkt-secret-123"
)


def test_redacts_access_key_and_ticket_keeps_ids():
    out = redact_secret_params(f"connected to {SDK_URL}")
    assert "deadbeefcafef00d" not in out
    assert "tkt-secret-123" not in out
    assert f"access_key={MASK}" in out
    assert f"ticket={MASK}" in out
    # Non-secret ids stay readable for debugging.
    assert "device_id=7713958709285654278" in out
    assert "service_id=335546" in out
    assert "fpid=493" in out


def test_redacts_other_token_params_case_insensitive():
    out = redact_secret_params("GET /x?Token=abc&sign=s1&app_secret=zz&page=2")
    assert "abc" not in out and "s1" not in out and "zz" not in out
    assert "page=2" in out


def test_does_not_touch_param_names_that_only_contain_a_secret_word():
    text = "/x?monkey=1&tokens_used=5&device_key_id=7"
    assert redact_secret_params(text) == text


def test_filter_masks_sdk_logger_and_propagated_root_copy():
    sdk_logger = logging.getLogger("Lark")
    records: list[str] = []

    class Capture(logging.Handler):
        def emit(self, record):
            records.append(self.format(record))

    own = Capture()
    root_handler = Capture()
    root = logging.getLogger()
    old_level = sdk_logger.level
    sdk_logger.addHandler(own)
    root.addHandler(root_handler)
    sdk_logger.setLevel(logging.INFO)
    try:
        install_secret_redaction("Lark")
        sdk_logger.info("[Lark] connected to %s", SDK_URL)
        sdk_logger.info("[Lark] disconnected to " + SDK_URL)
    finally:
        sdk_logger.removeHandler(own)
        root.removeHandler(root_handler)
        sdk_logger.setLevel(old_level)
    assert records, "nothing logged"
    for line in records:
        assert "deadbeefcafef00d" not in line
        assert "tkt-secret-123" not in line
        assert f"access_key={MASK}" in line
