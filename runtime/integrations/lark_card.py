"""Build a Lark interactive card (JSON) from structured arguments.

Pure functions — no network, no credentials. The agent supplies a
title, a markdown body and optional link buttons; this module owns the
card JSON, so the model never hand-writes card markup (and cannot put
callback payloads, scripts or arbitrary components into a card).
"""

from __future__ import annotations

import json

# Header colours the Lark card schema accepts.
TEMPLATES = frozenset(
    {
        "blue", "wathet", "turquoise", "green", "yellow", "orange",
        "red", "carmine", "violet", "purple", "indigo", "grey",
    }
)
MAX_TITLE_CHARS = 100
MAX_BODY_CHARS = 3000
MAX_BUTTONS = 4
MAX_BUTTON_TEXT_CHARS = 30


def build_card(
    title: str,
    body: str,
    template: str = "blue",
    buttons: list[dict] | None = None,
) -> tuple[str | None, str | None]:
    """Return ``(card_json, None)`` or ``(None, error)``.

    ``buttons`` is a list of ``{"text": str, "url": "https://..."}``
    link buttons (at most 4); anything else is rejected.
    """
    title = (title or "").strip()
    body = (body or "").strip()
    if not title:
        return None, "title must not be empty"
    if not body:
        return None, "body must not be empty"
    if len(title) > MAX_TITLE_CHARS:
        return None, f"title is too long ({len(title)} chars, max {MAX_TITLE_CHARS})"
    if len(body) > MAX_BODY_CHARS:
        return None, f"body is too long ({len(body)} chars, max {MAX_BODY_CHARS})"
    if template not in TEMPLATES:
        return None, f"unknown template '{template}' (allowed: {sorted(TEMPLATES)})"

    elements: list[dict] = [{"tag": "div", "text": {"tag": "lark_md", "content": body}}]
    if buttons:
        if not isinstance(buttons, list) or len(buttons) > MAX_BUTTONS:
            return None, f"buttons must be a list of at most {MAX_BUTTONS} items"
        actions = []
        for b in buttons:
            if not isinstance(b, dict):
                return None, "each button must be an object {text, url}"
            text = str(b.get("text") or "").strip()
            url = str(b.get("url") or "").strip()
            if not text or len(text) > MAX_BUTTON_TEXT_CHARS:
                return None, f"button text must be 1-{MAX_BUTTON_TEXT_CHARS} chars"
            if not url.lower().startswith("https://"):
                return None, "button url must start with https://"
            actions.append(
                {
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": text},
                    "type": "default",
                    "url": url,
                }
            )
        elements.append({"tag": "action", "actions": actions})

    card = {
        "config": {"wide_screen_mode": True},
        "header": {
            "title": {"tag": "plain_text", "content": title},
            "template": template,
        },
        "elements": elements,
    }
    return json.dumps(card, ensure_ascii=False), None
