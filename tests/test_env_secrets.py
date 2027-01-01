"""NAME / NAME_FILE secret reading + the compose wiring of LARK_APP_SECRET.

Compose hands LARK_APP_SECRET to its consumers as a Docker secret
(/run/secrets/lark_app_secret via LARK_APP_SECRET_FILE) and blanks the
plain variable that `env_file: .env` would inline, so the value never
shows in `docker compose config` / `docker inspect`. No network, no
Docker: the compose checks parse the YAML files only.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from runtime.env_secrets import getenv_secret

REPO_ROOT = Path(__file__).resolve().parents[1]
COMPOSE_FILES = ("docker-compose.yml", "docker-compose.dev.yml")
SECRET_FILE = "/run/secrets/lark_app_secret"
# Every service that reads the Lark app secret.
CONSUMERS = {
    "docker-compose.yml": {"worker", "mcp-tools", "assistant-files"},
    "docker-compose.dev.yml": {"lark-frame", "mcp-tools"},
}


# --- getenv_secret ---------------------------------------------------------

def test_file_wins_over_plain_variable(tmp_path, monkeypatch):
    secret = tmp_path / "s"
    secret.write_text("from-file\n")
    monkeypatch.setenv("DEMO_SECRET", "from-env")
    monkeypatch.setenv("DEMO_SECRET_FILE", str(secret))
    assert getenv_secret("DEMO_SECRET") == "from-file"


def test_plain_variable_when_no_file(monkeypatch):
    monkeypatch.delenv("DEMO_SECRET_FILE", raising=False)
    monkeypatch.setenv("DEMO_SECRET", "  from-env  ")
    assert getenv_secret("DEMO_SECRET") == "from-env"


def test_blank_file_variable_falls_back_to_plain(monkeypatch):
    monkeypatch.setenv("DEMO_SECRET_FILE", "   ")
    monkeypatch.setenv("DEMO_SECRET", "from-env")
    assert getenv_secret("DEMO_SECRET") == "from-env"


def test_default_when_neither_is_set(monkeypatch):
    monkeypatch.delenv("DEMO_SECRET", raising=False)
    monkeypatch.delenv("DEMO_SECRET_FILE", raising=False)
    assert getenv_secret("DEMO_SECRET") == ""
    assert getenv_secret("DEMO_SECRET", "fallback") == "fallback"


def test_unreadable_file_raises_without_falling_back(tmp_path, monkeypatch):
    missing = tmp_path / "absent"
    monkeypatch.setenv("DEMO_SECRET", "plain-value-must-not-leak")
    monkeypatch.setenv("DEMO_SECRET_FILE", str(missing))
    with pytest.raises(RuntimeError) as excinfo:
        getenv_secret("DEMO_SECRET")
    message = str(excinfo.value)
    assert "DEMO_SECRET_FILE" in message
    assert str(missing) in message
    assert "plain-value-must-not-leak" not in message


# --- consumers read the file ----------------------------------------------

def test_lark_client_reads_app_secret_file(tmp_path, monkeypatch):
    from runtime.integrations import lark_client

    secret = tmp_path / "lark_app_secret"
    secret.write_text("file-secret\n")
    monkeypatch.setenv("LARK_APP_ID", "cli_test")
    monkeypatch.setenv("LARK_APP_SECRET", "")
    monkeypatch.setenv("LARK_APP_SECRET_FILE", str(secret))
    client = lark_client._build_client()
    assert client._config.app_id == "cli_test"
    assert client._config.app_secret == "file-secret"


def test_lark_client_without_secret_raises(monkeypatch):
    from runtime.integrations import lark_client

    monkeypatch.setenv("LARK_APP_ID", "cli_test")
    monkeypatch.setenv("LARK_APP_SECRET", "")
    monkeypatch.delenv("LARK_APP_SECRET_FILE", raising=False)
    with pytest.raises(RuntimeError, match="LARK_APP_SECRET"):
        lark_client._build_client()


def test_lark_frame_config_reads_app_secret_file(tmp_path, monkeypatch):
    from services.lark_frame.__main__ import load_config

    secret = tmp_path / "lark_app_secret"
    secret.write_text("frame-file-secret\n")
    monkeypatch.setenv("LARK_APP_ID", "cli_frame")
    monkeypatch.setenv("LARK_APP_SECRET", "")
    monkeypatch.setenv("LARK_APP_SECRET_FILE", str(secret))
    monkeypatch.setenv("LARK_TRANSPORT", "websocket")
    config = load_config()
    assert config.app_id == "cli_frame"
    assert config.app_secret == "frame-file-secret"


# --- compose wiring ---------------------------------------------------------

def _compose(name: str) -> dict:
    return yaml.safe_load((REPO_ROOT / name).read_text())


def _reads_dotenv(service: dict) -> bool:
    for entry in service.get("env_file") or []:
        path = entry["path"] if isinstance(entry, dict) else entry
        if Path(path).name == ".env":
            return True
    return False


@pytest.mark.parametrize("name", COMPOSE_FILES)
def test_compose_never_interpolates_the_app_secret(name):
    text = (REPO_ROOT / name).read_text()
    # `$$` (escaped, resolved inside the container) is fine; a single `$`
    # makes compose substitute the value into the rendered config.
    for marker in ("${LARK_APP_SECRET", "$LARK_APP_SECRET"):
        idx = text.find(marker)
        while idx != -1:
            assert idx > 0 and text[idx - 1] == "$", (
                f"{name}: compose interpolates LARK_APP_SECRET at offset {idx}"
            )
            idx = text.find(marker, idx + 1)


@pytest.mark.parametrize("name", COMPOSE_FILES)
def test_compose_secret_comes_from_dotenv_variable(name):
    secrets = _compose(name)["secrets"]
    assert secrets["lark_app_secret"] == {"environment": "LARK_APP_SECRET"}


@pytest.mark.parametrize("name", COMPOSE_FILES)
def test_every_dotenv_service_blanks_the_plain_secret(name):
    services = _compose(name)["services"]
    readers = {n for n, s in services.items() if _reads_dotenv(s)}
    assert readers, f"{name}: no service reads .env?"
    for svc_name in readers:
        env = services[svc_name].get("environment") or {}
        assert env.get("LARK_APP_SECRET") == "", (
            f"{name}:{svc_name} inlines .env but does not blank LARK_APP_SECRET"
        )


@pytest.mark.parametrize("name", COMPOSE_FILES)
def test_consumers_mount_the_secret_and_point_at_it(name):
    services = _compose(name)["services"]
    for svc_name, service in services.items():
        mounts = {
            s if isinstance(s, str) else s["source"]
            for s in service.get("secrets") or []
        }
        env = service.get("environment") or {}
        if svc_name in CONSUMERS[name]:
            assert mounts == {"lark_app_secret"}, f"{name}:{svc_name}"
            assert env.get("LARK_APP_SECRET_FILE") == SECRET_FILE, f"{name}:{svc_name}"
        else:
            assert "lark_app_secret" not in mounts, f"{name}:{svc_name} is not a consumer"
            assert "LARK_APP_SECRET_FILE" not in env, f"{name}:{svc_name}"
