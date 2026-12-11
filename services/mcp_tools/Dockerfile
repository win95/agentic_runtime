# Official Lark MCP server — NO custom code in this directory.
#
# The image only installs the pinned official npm package
# (@larksuiteoapi/lark-mcp@0.5.1, MIT, Beta) at build time, so the
# container starts without registry access at runtime. The server is
# configured entirely by the compose `command:` (official CLI flags) —
# see docker-compose.yml `mcp-tools`.
#
# Pinned 0.5.1: verified 2026-11-28 as the npm `latest` (and `beta`)
# dist-tag via the npm registry; the CLI reference and tools list were
# read from the 0.5.1 tarball, and the served tool names were listed
# live from the running server.
#
# Why a build-time install instead of `npx -y` at container start:
# npx silently no-ops on this project's dev VM (exits 0, runs nothing,
# never installs the package), while `npm install` works. The Docker
# image ships stock npm so npx would probably work there, but the
# build-time install is deterministic either way.
FROM node:24-alpine

RUN npm install -g @larksuiteoapi/lark-mcp@0.5.1

EXPOSE 3000
