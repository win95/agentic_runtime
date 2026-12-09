"""Admin UI entrypoint — ``python -m services.admin_ui``."""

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
