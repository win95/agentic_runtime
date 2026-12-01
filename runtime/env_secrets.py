"""Read a secret from ``NAME`` or from the file named by ``NAME_FILE``.

The ``*_FILE`` convention (as in the official Postgres/MySQL images)
lets a container receive a secret as a Docker secret mounted under
``/run/secrets/`` instead of a plain environment variable, so the value
never shows in ``docker compose config`` or ``docker inspect``.

``NAME_FILE`` wins over ``NAME`` when it is set: compose still inlines
``.env`` into every service through ``env_file``, so services that get
the secret as a file blank the plain variable. A ``NAME_FILE`` that
points at a missing/unreadable file is a deployment error and raises —
silently falling back would hide a broken mount.
"""

from __future__ import annotations

import os
from pathlib import Path


def getenv_secret(name: str, default: str = "") -> str:
    """Value of secret ``name``: ``$NAME_FILE``'s content, else ``$NAME``.

    Surrounding whitespace (the trailing newline of a secret file) is
    stripped. Error messages name the variable and path, never the value.
    """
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
