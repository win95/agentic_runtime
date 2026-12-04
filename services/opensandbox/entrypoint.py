"""Start opensandbox-server with the user's ~/.sandbox.toml plus the few
settings that differ when the server itself runs in a container.

The mounted config (OPENSANDBOX_BASE_CONFIG, read-only) is never edited:
the merged result is written to a private temp file and handed to the
server through SANDBOX_CONFIG_PATH. The api_key stays in the user's file.

Container-only overrides (all env-tunable):
- docker.host_ip      sandboxes publish ports on the Docker *host*; from
                      inside this container they answer at the host
                      gateway (OPENSANDBOX_DOCKER_HOST_IP, default
                      host.docker.internal, mapped by compose extra_hosts).
- proxy.resolve_internal=false
                      sandboxes sit on the default bridge while this
                      container sits on the compose network; Docker does
                      not route between the two, so the proxy must use
                      the host-mapped port instead of the sandbox's
                      internal IP.
- store.path          sqlite state lives on the /data volume rather than
                      the container user's home.
"""
from __future__ import annotations

import os
import sys
import tempfile
import tomllib

import tomli_w

BASE_CONFIG = os.environ.get("OPENSANDBOX_BASE_CONFIG", "/etc/opensandbox/sandbox.toml")


def merge_overrides(cfg: dict, env: dict[str, str]) -> dict:
    docker = cfg.setdefault("docker", {})
    docker["host_ip"] = env.get("OPENSANDBOX_DOCKER_HOST_IP", "host.docker.internal")
    cfg.setdefault("proxy", {})["resolve_internal"] = False
    store = cfg.setdefault("store", {})
    if store.get("type", "sqlite") == "sqlite":
        store["path"] = env.get("OPENSANDBOX_STORE_PATH", "/data/opensandbox.db")
    cfg.setdefault("server", {})["host"] = "0.0.0.0"
    return cfg


def main() -> None:
    try:
        with open(BASE_CONFIG, "rb") as fh:
            cfg = tomllib.load(fh)
    except FileNotFoundError:
        sys.exit(
            f"opensandbox: base config {BASE_CONFIG} not found - mount ~/.sandbox.toml "
            "there (docker-compose.yml: OPENSANDBOX_CONFIG_FILE)."
        )
    cfg = merge_overrides(cfg, dict(os.environ))
    fd, path = tempfile.mkstemp(prefix="sandbox.", suffix=".toml")
    with os.fdopen(fd, "wb") as out:  # mkstemp creates the file 0600
        tomli_w.dump(cfg, out)
    os.environ["SANDBOX_CONFIG_PATH"] = path
    os.execvp("opensandbox-server", ["opensandbox-server"])


if __name__ == "__main__":
    main()
