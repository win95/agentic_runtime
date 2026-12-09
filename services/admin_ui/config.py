"""Admin UI settings — read fresh from the environment on every call.

Kỳ 1 (read-only monitor): no login of its own, no writes. Every value
here is a *read* pointer (where to read the DB / Redis / platform API /
log / repo files from). Secrets are never stored here — the platform
API key is read from the environment (``ADMIN_UI_API_KEY`` falling back
to the platform's ``API_KEY``) and is only ever sent server-side as an
``X-API-Key`` header, never to the browser.

Env-file loading mirrors ``services/lark_frame/__main__.py``: the
repo-root ``.env`` and ``.env.admin-ui`` are loaded when present
(shell env wins — ``override=False``). ``scripts/run-service.sh
admin-ui`` does the same loading for ``make run-admin-ui``; this loader
only covers the direct-``uvicorn`` path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

_ENV_FILES_LOADED = False


def repo_root() -> Path:
    """Repo root (``services/admin_ui/`` lives two levels below it).

    ``ADMIN_UI_REPO_ROOT`` overrides it (tests / a checkout laid out
    differently). Resolved from this file's location, never the CWD.
    """
    override = os.environ.get("ADMIN_UI_REPO_ROOT")
    if override:
        return Path(override)
    return Path(__file__).resolve().parents[2]


def _parse_env_text(text: str) -> dict[str, str]:
    """Minimal ``KEY=VALUE`` parser (stdlib fallback when dotenv is absent).

    Skips blank lines / ``#`` comments / ``export `` prefixes; strips
    matching single/double quotes. One-line JSON values (e.g.
    ``LARK_MCP_TOOL_CAPABILITIES``) survive untouched.
    """
    values: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        name, _, value = line.partition("=")
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if name:
            values[name] = value
    return values


def load_env_files() -> None:
    """Load repo-root ``.env`` + ``.env.admin-ui`` once (shell env wins)."""
    global _ENV_FILES_LOADED
    if _ENV_FILES_LOADED:
        return
    _ENV_FILES_LOADED = True
    root = repo_root()
    try:
        from dotenv import load_dotenv
    except ImportError:
        load_dotenv = None  # type: ignore[assignment]
    for filename in (".env", ".env.admin-ui"):
        path = root / filename
        if not path.is_file():
            continue
        if load_dotenv is not None:
            load_dotenv(path, override=False)
        else:
            for name, value in _parse_env_text(path.read_text()).items():
                os.environ.setdefault(name, value)


@dataclass(frozen=True)
class AdminUISettings:
    """Everything the admin-ui backend needs to *read* from."""

    host: str = "127.0.0.1"
    port: int = 8004
    database_url: str = ""
    redis_url: str = ""
    api_base_url: str = "http://localhost:8000"
    api_key: str = ""
    log_path: str = ""
    root: Path = Path(".")

    @property
    def missions_dir(self) -> Path:
        return self.root / "seeds" / "missions"

    @property
    def agents_dir(self) -> Path:
        return self.root / "seeds" / "agents"

    @property
    def harness_defaults_path(self) -> Path:
        return self.root / "runtime" / "harness" / "defaults.yaml"

    @property
    def env_example_path(self) -> Path:
        return self.root / ".env.example"

    @property
    def env_path(self) -> Path:
        return self.root / ".env"

    @property
    def admin_ui_env_example_path(self) -> Path:
        return self.root / ".env.admin-ui.example"

    @property
    def admin_ui_env_path(self) -> Path:
        return self.root / ".env.admin-ui"

    @property
    def static_dir(self) -> Path:
        return self.root / "services" / "admin_ui" / "static"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default) or default


def get_settings() -> AdminUISettings:
    """Build settings from the *current* environment (fresh every call).

    Precedence mirrors the platform split (``scripts/run-service.sh``):
    shell env > ``.env.admin-ui`` > ``.env``. ``ADMIN_UI_*`` names win
    over the shared platform names they override.
    """
    load_env_files()
    root = repo_root()
    database_url = _env("ADMIN_UI_DATABASE_URL") or _env("DATABASE_URL")
    redis_url = (
        _env("ADMIN_UI_REDIS_URL")
        or _env("CELERY_BROKER_URL")
        or _env("REDIS_URL")
    )
    try:
        port = int(_env("ADMIN_UI_PORT", "8004"))
    except ValueError:
        port = 8004
    return AdminUISettings(
        host=_env("ADMIN_UI_HOST", "127.0.0.1"),
        port=port,
        database_url=database_url,
        redis_url=redis_url,
        api_base_url=(
            _env("ADMIN_UI_API_BASE_URL")
            or _env("PLATFORM_BASE_URL")
            or "http://localhost:8000"
        ),
        api_key=_env("ADMIN_UI_API_KEY") or _env("API_KEY"),
        log_path=_env("ADMIN_UI_LOG_PATH") or _env("ADMIN_UI_API_LOG_PATH"),
        root=root,
    )
