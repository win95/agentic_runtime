"""Admin UI entrypoint — ``python -m services.admin_ui``.

Binds the host/port from the environment (``ADMIN_UI_HOST`` /
``ADMIN_UI_PORT``, defaults 127.0.0.1:8004 — internal-only; the
service has no login of its own in kỳ 1, so it must not be published
to the public internet).
"""

from __future__ import annotations

import uvicorn

from services.admin_ui.config import get_settings
from services.admin_ui.main import create_app


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        create_app(), host=settings.host, port=settings.port, log_level="info"
    )


if __name__ == "__main__":
    main()
