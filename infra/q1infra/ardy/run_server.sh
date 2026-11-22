#!/usr/bin/env bash
# GPU 机器上启动 ARDY 实时生成服务（部署见 setup_gpu.sh）。GPU 机器上要有一份 LocoInfra（只用到
# infra/q1infra、infra/.deps/GMR 和 q1/q1_v3），路径按本脚本位置推出，也可用 $LOCOINFRA 指定。
#
#   ARDY_ROOT=<ARDY 仓库根目录> bash infra/q1infra/ardy/run_server.sh [--port 8771] [--compile]
set -euo pipefail
LOCOINFRA=${LOCOINFRA:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"}
: "${ARDY_ROOT:?请设置 ARDY_ROOT=<ARDY 仓库根目录>}"
ARDY_VENV=${ARDY_VENV:-$ARDY_ROOT/.venv}
export ARDY_CKPT=${ARDY_CKPT:-$ARDY_ROOT/ckpts}
export TEXT_ENCODERS_DIR="$ARDY_CKPT/text_encoders" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$LOCOINFRA/infra:$LOCOINFRA/infra/.deps/GMR${PYTHONPATH:+:$PYTHONPATH}"
# 容器的 CPU 配额常远小于 nproc 报的核数：线程池按 nproc 开会互相抢配额，拖慢逐帧 IK（重定向在 CPU 上）
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} MKL_NUM_THREADS=${MKL_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-4}
exec "$ARDY_VENV/bin/python" "$LOCOINFRA/infra/q1infra/ardy/ardy_server.py" "$@"
