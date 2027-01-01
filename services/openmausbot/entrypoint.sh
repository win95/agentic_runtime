#!/bin/sh
# Start OpenMausBot and publish the generated webhook credentials on the
# shared run volume so lark-frame can post to its loopback Unix socket.
set -eu

DATA_DIR="${OMB_DATA_DIR:-/data}"
RUN_DIR="${OMB_WEBHOOK_RUN_DIR:-/run/openmausbot}"
PORT="${OMB_PORT:-8799}"
BASE="http://127.0.0.1:${PORT}"
# Default bot for Lark messages; additional bots can be listed in
# OMB_WEBHOOK_BOTS so the frame can route by rule without a restart.
BOT_NAME="${OMB_BOT_NAME:-Lark Assistant}"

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

node - "$BASE" "$RUN_DIR" "$BOT_NAME" "${OMB_WEBHOOK_BOTS:-$BOT_NAME}" <<'NODE'
const fs = require('node:fs/promises');
const path = require('node:path');

const [base, runDir, botName, botNamesCsv] = process.argv.slice(2);
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const slug = (name) => name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'bot';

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
  const botList = bots.bots ?? [];
  const byName = new Map(botList.map((b) => [b.name, b]));

  const wantedNames = (botNamesCsv || botName)
    .split(',').map((s) => s.trim()).filter(Boolean);
  if (!wantedNames.includes(botName)) wantedNames.unshift(botName);

  const selected = [];
  for (const name of wantedNames) {
    const bot = byName.get(name);
    if (bot && !selected.find((x) => x.id === bot.id)) selected.push(bot);
  }
  if (!selected.length) {
    const fallback =
      botList.find((item) => item.defaultBot && Object.keys(item.defaultBot).length > 0) ??
      botList[0];
    if (fallback) selected.push(fallback);
  }
  if (!selected.length) throw new Error('OpenMausBot has no bot to receive Lark messages');
  const defaultBot = selected.find((b) => b.name === botName) ?? selected[0];

  // Recreate our managed hooks on each boot: the 0.1.201 API only returns
  // the secret at creation time, and the frame reads the fresh manifest.
  const current = await jsonApi('/api/webhooks');
  for (const webhook of current.webhooks ?? []) {
    if (webhook.name.startsWith('lark-frame-forward') || webhook.name === 'lark-forward') {
      await api(`/api/webhooks/${encodeURIComponent(webhook.id)}`, { method: 'DELETE' });
    }
  }

  // CRM replies (reports, schedules, write previews) need room; other
  // bots stay short. Matches the frame's CRM bot names.
  const crmNames = new Set(['Agent_CRM', 'Agent CRM', process.env.LARK_CRM_BOT_NAME || 'Agent_CRM']);
  const promptFor = (bot) => crmNames.has(bot.name)
    ? 'Bạn nhận một tin nhắn từ Lark gửi Agent_CRM. Trả lời bằng tiếng Việt, ' +
      'chỉ gửi nội dung tin nhắn cho người dùng, không kể lại quá trình gọi tool. ' +
      'Báo cáo, danh sách, lịch và bản xem trước khi ghi thì trình bày đủ theo hướng dẫn của bạn.'
    : 'Bạn nhận một tin nhắn từ Lark. Trả lời ngắn gọn bằng tiếng Việt, ' +
      'chỉ gửi nội dung tin nhắn cho người dùng, không thêm tiêu đề hay giải thích.';

  const routes = {};
  for (const bot of selected) {
    const created = await jsonApi('/api/webhooks', {
      method: 'POST',
      headers: { 'content-type': 'application/json' },
      body: JSON.stringify({
        name: `lark-frame-forward-${slug(bot.name)}`,
        prompt: promptFor(bot),
        botId: bot.id,
        runOn: 'maus',
        delivery: 'run',
        enabled: true,
      }),
    });
    const credential = created.credential;
    if (!credential?.url) throw new Error(`No webhook credential for bot ${bot.name}`);
    const parsed = new URL(credential.url);
    routes[bot.name] = {
      name: bot.name,
      botId: bot.id,
      url: credential.url,
      endpoint: credential.endpointUrl,
      secret: credential.secret,
      path: parsed.pathname,
    };
    console.log(`openmausbot webhook ready for ${bot.name}`);
  }

  const defaultCred = routes[defaultBot.name];
  await fs.mkdir(runDir, { recursive: true });
  await fs.writeFile(path.join(runDir, 'webhook.json'), `${JSON.stringify(defaultCred, null, 2)}\n`, { mode: 0o644 });
  await fs.writeFile(
    path.join(runDir, 'webhooks.json'),
    `${JSON.stringify({ default: defaultBot.name, routes }, null, 2)}\n`,
    { mode: 0o644 },
  );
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
