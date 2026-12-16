#!/bin/sh
# Start OpenMausBot and publish the generated webhook credential on the
# shared run volume so lark-frame can post to its loopback Unix socket.
set -eu

DATA_DIR="${OMB_DATA_DIR:-/data}"
RUN_DIR="${OMB_WEBHOOK_RUN_DIR:-/run/openmausbot}"
PORT="${OMB_PORT:-8799}"
BASE="http://127.0.0.1:${PORT}"
BOT_NAME="${OMB_BOT_NAME:-MausBot}"

mkdir -p "$DATA_DIR" "$RUN_DIR"

# Claude Code refuses --dangerously-skip-permissions under root. Fix the
# volume ownership and re-exec as the image's unprivileged node user.
if [ "$(id -u)" -eq 0 ]; then
    chown -R node:node "$DATA_DIR" "$RUN_DIR" "${HOME}/.claude" 2>/dev/null || true
    exec gosu node "$0" "$@"
fi

openmausbot serve --port "$PORT" --data-dir "$DATA_DIR" --no-open --lan &
server_pid=$!

cleanup() {
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" 2>/dev/null || true
}
trap cleanup TERM INT EXIT

node - "$BASE" "$RUN_DIR" "$BOT_NAME" <<'NODE'
const fs = require('node:fs/promises');
const path = require('node:path');

const [base, runDir, botName] = process.argv.slice(2);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function api(pathname, options = {}, attempts = 60) {
  let lastError;
  for (let i = 0; i < attempts; i += 1) {
    try {
      const response = await fetch(`${base}${pathname}`, options);
      if (response.ok) return response;
      lastError = new Error(`${pathname}: HTTP ${response.status}`);
    } catch (error) {
      lastError = error;
    }
    await sleep(500);
  }
  throw lastError ?? new Error(`${pathname}: API never became ready`);
}

async function jsonApi(pathname, options) {
  const response = await api(pathname, options);
  return response.json();
}

async function main() {
  await api('/api/webhooks');

  const bots = await jsonApi('/api/bots');
  const bot =
    bots.bots?.find((item) => item.name === botName) ??
    bots.bots?.find((item) => item.defaultBot && Object.keys(item.defaultBot).length > 0) ??
    bots.bots?.[0];
  if (!bot?.id) throw new Error('OpenMausBot has no bot to receive Lark messages');

  const current = await jsonApi('/api/webhooks');
  for (const webhook of current.webhooks ?? []) {
    if (webhook.name === 'lark-frame-forward') {
      await api(`/api/webhooks/${encodeURIComponent(webhook.id)}`, { method: 'DELETE' });
    }
  }

  const created = await jsonApi('/api/webhooks', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      name: 'lark-frame-forward',
      prompt:
        'Bạn nhận một tin nhắn từ Lark. Trả lời ngắn gọn bằng tiếng Việt, ' +
        'chỉ gửi nội dung tin nhắn cho người dùng, không thêm tiêu đề hay giải thích.',
      botId: bot.id,
      runOn: 'maus',
      delivery: 'run',
      enabled: true,
    }),
  });

  const credential = created.credential;
  if (!credential?.url) throw new Error('OpenMausBot did not return a webhook credential');
  const parsed = new URL(credential.url);
  const payload = {
    url: credential.url,
    endpoint: credential.endpointUrl,
    secret: credential.secret,
    path: parsed.pathname,
    botId: bot.id,
  };
  const target = path.join(runDir, 'webhook.json');
  await fs.writeFile(target, `${JSON.stringify(payload, null, 2)}\n`, { mode: 0o644 });
  console.log(`openmausbot webhook ready for ${bot.name} at ${credential.endpointUrl}`);
}

main().catch((error) => {
  console.error('openmausbot bootstrap failed:', error.message ?? error);
  process.exit(1);
});
NODE

# The frame polls /api/routines from another container, which OpenMausBot
# treats as non-loopback; a local API token is the supported way in.
rm -f "$RUN_DIR/api-token"
openmausbot token create lark-frame --out "$RUN_DIR/api-token" --expires 180d >/dev/null

wait "$server_pid"
