"""Read a secret from ``NAME`` or from the file named by ``NAME_FILE``."""

from __future__ import annotations

import os
from pathlib import Path


def getenv_secret(name: str, default: str = "") -> str:
    """Value of secret ``name``: ``$NAME_FILE``'s content, else ``$NAME``."""
    file_path = os.environ.get(f"{name}_FILE", "").strip()
    if file_path:
        try:
            return Path(file_path).read_text(encoding="utf-8").strip()
        except OSError as exc:
            raise RuntimeError(
                f"{name}_FILE points at {file_path!r}, which cannot be read: "
                f"{exc.strerror or exc}"
            ) from exc
    return os.environ.get(name, default).strip()
