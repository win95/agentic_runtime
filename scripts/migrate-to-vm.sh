#!/usr/bin/env bash
# Chuyển stack docker-compose.openmausbot.yml từ máy này sang VM.
#
#   scripts/migrate-to-vm.sh rehearsal   # copy dữ liệu khi máy này VẪN chạy;
#                                        # VM chỉ bật hạ tầng (không OpenMausBot/lark-frame)
#   scripts/migrate-to-vm.sh final       # dừng stack máy này, copy sạch, bật toàn bộ trên VM
#
# Không chạy OpenMausBot ở 2 nơi cùng lúc: chung phiên đăng nhập Claude
# (claude-home) và routine hẹn giờ; lark-frame 2 nơi thì chia đôi WebSocket Lark.
set -euo pipefail

MODE="${1:?rehearsal|final}"
VM="${VM:-ubuntu@172.30.0.76}"
VM_DIR="${VM_DIR:-/home/ubuntu/agentic-system/agentic_runtime}"
PROJECT=agentic_runtime
COMPOSE="docker compose -f docker-compose.openmausbot.yml"
VOLUMES=(user-postgres-data lark-redis-data openmausbot-data claude-home
         omb-minio-data openmausbot-output openmausbot-input)
INFRA=(lark-redis user-postgres user-service omb-minio file-link-mcp)
HERE="$(cd "$(dirname "$0")/.." && pwd)"

log() { printf '\n== %s\n' "$*"; }

copy_volume() {
  local v="$1" src="${PROJECT}_$1"
  docker run --rm -v "${src}:/d:ro" alpine tar -C /d -czf - . |
    ssh -o BatchMode=yes "$VM" "set -e
      docker volume inspect ${src} >/dev/null 2>&1 || docker volume create \
        --label com.docker.compose.project=${PROJECT} \
        --label com.docker.compose.volume=${v} ${src} >/dev/null
      docker run --rm -i -v ${src}:/d alpine sh -c \
        'find /d -mindepth 1 -delete; tar -C /d --numeric-owner -xzf -'"
  echo "  ${v}: ok"
}

case "$MODE" in
  rehearsal)
    log "Dừng hạ tầng trên VM (nếu đang chạy) trước khi ghi đè volume"
    ssh -o BatchMode=yes "$VM" "cd $VM_DIR && $COMPOSE stop ${INFRA[*]} openmausbot lark-frame 2>/dev/null || true"
    log "Lưu Redis trên máy này"
    docker exec ${PROJECT}-lark-redis-1 redis-cli SAVE >/dev/null
    ;;
  final)
    log "Dừng stack trên máy này"
    (cd "$HERE" && $COMPOSE stop)
    ssh -o BatchMode=yes "$VM" "cd $VM_DIR && $COMPOSE stop 2>/dev/null || true"
    ;;
  *) echo "MODE phải là rehearsal|final" >&2; exit 2 ;;
esac

log "Copy volume sang VM"
for v in "${VOLUMES[@]}"; do copy_volume "$v"; done

log "Đổi URL MCP của OpenMausBot sang host.docker.internal"
ssh -o BatchMode=yes "$VM" "docker run --rm -v ${PROJECT}_openmausbot-data:/d alpine sh -c \
  \"sed -i -E 's#http://[0-9.]+:(8008|3003)/mcp#http://host.docker.internal:\\\\1/mcp#g' /d/config.json\" &&
  docker run --rm -v ${PROJECT}_openmausbot-data:/d:ro alpine grep -oE 'http://[a-z0-9.:-]+/mcp' /d/config.json"

if [[ "$MODE" == rehearsal ]]; then
  log "Bật hạ tầng trên VM: ${INFRA[*]}"
  ssh -o BatchMode=yes "$VM" "cd $VM_DIR && $COMPOSE up -d ${INFRA[*]} && sleep 15 && $COMPOSE ps"
else
  log "Bật toàn bộ stack trên VM"
  ssh -o BatchMode=yes "$VM" "cd $VM_DIR && $COMPOSE up -d && sleep 40 && $COMPOSE ps"
  echo
  echo "Máy này đã dừng (không xoá gì). Quay lại: cd $HERE && $COMPOSE start"
fi
