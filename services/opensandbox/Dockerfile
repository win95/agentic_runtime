# OpenSandbox lifecycle server (replaces the host-run `uvx opensandbox-server`).
#
# The server creates sandboxes as sibling containers through the host
# Docker socket (mounted by docker-compose.yml), so this image only needs
# the server package — no Docker CLI/daemon inside. Version pinned in
# requirements.txt. Config: the user's ~/.sandbox.toml, mounted read-only
# and merged with container-only overrides by entrypoint.py.
FROM python:3.12-slim

WORKDIR /app
COPY services/opensandbox/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY services/opensandbox/entrypoint.py ./entrypoint.py
RUN mkdir -p /data

EXPOSE 8080
# Runs as root on purpose: the Docker socket is root-equivalent anyway and
# its gid differs per host.
ENTRYPOINT ["python", "/app/entrypoint.py"]
