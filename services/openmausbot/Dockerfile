# OpenMausBot container for the agentic_runtime stack.
# Pinned to the version used by the host instance during the migration.
FROM node:24-bookworm-slim

ENV DEBIAN_FRONTEND=noninteractive \
    OMB_PORT=8799 \
    OMB_WEBHOOK_PORT=8800 \
    OMB_DATA_DIR=/data \
    OMB_WEBHOOK_RUN_DIR=/run/openmausbot

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl gosu \
    && rm -rf /var/lib/apt/lists/* \
    && npm install -g openmausbot@0.1.201 @anthropic-ai/claude-code@2.1.341 \
    && mkdir -p /data /run/openmausbot

COPY services/openmausbot/entrypoint.sh /usr/local/bin/openmausbot-entrypoint.sh
RUN chmod 0755 /usr/local/bin/openmausbot-entrypoint.sh
# Bot tasks run as node (uid 1000) and write user files here for
# file-link-mcp; a fresh named volume copies this ownership.
RUN mkdir -p /home/node/output && chown node:node /home/node/output

EXPOSE 8799 8800

ENTRYPOINT ["/usr/local/bin/openmausbot-entrypoint.sh"]
