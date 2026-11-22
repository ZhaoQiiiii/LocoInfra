#!/usr/bin/env bash
# GPU 机器上（重新）启动 ARDY 服务：停掉旧进程 → 后台启动（脱离 ssh 会话）→ 等 /health 就绪。
#   ARDY_ROOT=<ARDY 仓库根目录> bash infra/q1infra/ardy/restart_server.sh [run_server.sh 的参数，如 --compile]
# 日志与 pid 默认放在 $ARDY_ROOT 下（ARDY_LOG / ARDY_PIDFILE 可改）；端口不是 8771 时设 ARDY_PORT 并传 --port。
set -uo pipefail
: "${ARDY_ROOT:?请设置 ARDY_ROOT=<ARDY 仓库根目录>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIDFILE=${ARDY_PIDFILE:-$ARDY_ROOT/ardy_server.pid}
LOG=${ARDY_LOG:-$ARDY_ROOT/ardy_server.log}
PORT=${ARDY_PORT:-8771}
if [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null; then
  kill "$(cat "$PIDFILE")"
  sleep 3
fi
setsid nohup bash "$HERE/run_server.sh" "$@" > "$LOG" 2>&1 < /dev/null &
echo $! > "$PIDFILE"
for _ in $(seq 1 60); do
  sleep 5
  if curl -s -m 2 "127.0.0.1:$PORT/health" > /dev/null; then
    grep -a "\[ardy\]" "$LOG"
    exit 0
  fi
done
echo "服务 300 s 内没就绪，看 $LOG"
exit 1
