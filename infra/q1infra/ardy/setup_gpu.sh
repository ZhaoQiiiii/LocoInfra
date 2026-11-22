#!/usr/bin/env bash
# 在 GPU 机器上部署 ARDY 实时动作生成服务的环境与权重（实测 RTX 4090 24 GB；权重约 20 GB 磁盘）。
#
#   git clone https://github.com/nv-tlabs/ardy.git
#   ARDY_ROOT=$PWD/ardy bash <LocoInfra>/infra/q1infra/ardy/setup_gpu.sh
#
# 【需要使用者处理】
#   * ARDY 代码为 Apache-2.0，模型权重为 NVIDIA Open Model License；文本编码器是 LLM2Vec 适配器叠在
#     meta-llama/Meta-Llama-3-8B-Instruct 上，基座受 Meta Llama 3 社区许可约束，Hugging Face 上需要先申请访问。
#     使用前请自行阅读并遵守这些许可；
#   * ARDY_ROOT：ARDY 仓库根目录（必填）；ARDY_VENV：虚拟环境（默认 $ARDY_ROOT/.venv）；
#     ARDY_CKPT：权重目录（默认 $ARDY_ROOT/ckpts，磁盘不够时指到大盘），其下 models/ 放 ARDY 权重、text_encoders/ 放文本编码器；
#   * 权重默认从 Hugging Face 下载（基座要先 huggingface-cli login）；MS_SOURCE=1 改从 ModelScope 下载
#     （ARDY 用 NVIDIA 的 nv-community 镜像，Llama 基座用 LLM-Research 镜像，LLM2Vec 适配器只有社区上传的副本，
#     下完按 Hugging Face 公布的 sha256 逐个核对，见 verify_hf.py）；
#   * torch 默认装 CUDA 12.8 版，TORCH_INDEX 可换成别的 wheel 源。
set -euo pipefail
: "${ARDY_ROOT:?请设置 ARDY_ROOT=<ARDY 仓库根目录>}"
ARDY_VENV=${ARDY_VENV:-$ARDY_ROOT/.venv}
ARDY_CKPT=${ARDY_CKPT:-$ARDY_ROOT/ckpts}
MODELS=${ARDY_MODELS:-"ARDY-SOMA-RP-30FPS-Horizon60"}
TORCH_INDEX=${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

command -v uv >/dev/null || { echo "需要 uv：https://docs.astral.sh/uv/" >&2; exit 1; }
[ -x "$ARDY_VENV/bin/python" ] || uv venv --python 3.10 "$ARDY_VENV"
PY="$ARDY_VENV/bin/python"
# 可选的 TensorRT 加速固定 CUDA 12，所以装 cu128 版 torch
uv pip install --python "$PY" "torch==2.8.0" --index-url "$TORCH_INDEX"
# 动作后处理（去滑步）是 C++ 扩展，实时流不用，跳过编译
ARDY_SKIP_MOTION_CORRECTION=1 uv pip install --python "$PY" -e "$ARDY_ROOT" modelscope "huggingface_hub[cli]"
# 服务端流式重定向（q1infra.retarget.stream → GMR）：IK 相关版本与本机 infra/.venv 一致
uv pip install --python "$PY" mink==1.3.0 mujoco daqp==0.10.3 "qpsolvers==4.13.0" rich loop_rate_limiters imageio tqdm
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

TE="$ARDY_CKPT/text_encoders"
LLAMA="$TE/meta-llama/Meta-Llama-3-8B-Instruct"
ADAPTERS="LLM2Vec-Meta-Llama-3-8B-Instruct-mntp LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised"
mkdir -p "$TE/McGill-NLP" "$TE/meta-llama" "$ARDY_CKPT/models"
if [ "${MS_SOURCE:-0}" = 1 ]; then
  MS="$ARDY_VENV/bin/modelscope"
  for m in $MODELS; do
    "$MS" download --model "nv-community/$m" --local_dir "$ARDY_CKPT/models/$m"
  done
  for a in $ADAPTERS; do
    "$MS" download --model "oneyoungmean/$a" --local_dir "$TE/McGill-NLP/$a"
    "$PY" "$HERE/verify_hf.py" "McGill-NLP/$a" "$TE/McGill-NLP/$a"
  done
  "$MS" download --model LLM-Research/Meta-Llama-3-8B-Instruct --exclude "original/*" "*.safetensors" --local_dir "$LLAMA"
  for i in 1 2 3 4; do  # 16 GB 权重：分段并发 + 断点续传 + sha256（官方 CLI 的并发遇到超时会整体放弃）
    "$PY" "$HERE/pdl.py" LLM-Research/Meta-Llama-3-8B-Instruct "model-0000$i-of-00004.safetensors" "$LLAMA"
  done
else
  HF="$ARDY_VENV/bin/huggingface-cli"
  for m in $MODELS; do
    "$HF" download "nvidia/$m" --local-dir "$ARDY_CKPT/models/$m"
  done
  for a in $ADAPTERS; do
    "$HF" download "McGill-NLP/$a" --local-dir "$TE/McGill-NLP/$a"
  done
  "$HF" download meta-llama/Meta-Llama-3-8B-Instruct --exclude "original/*" --local-dir "$LLAMA"
fi

# 本地目录里有 config.json 时，transformers 认为基座权重和适配器在同一目录（不按 adapter_config 去找基座），
# 所以把 Llama 权重软链进 mntp 目录；它的 config.json 就是同一个 Llama 结构，_name_or_path 保持原名（LLM2Vec 按它选提示模板）
for f in "$LLAMA"/model-0000?-of-00004.safetensors "$LLAMA"/model.safetensors.index.json; do
  ln -sfn "$f" "$TE/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp/$(basename "$f")"
done
echo "完成。启动服务：ARDY_ROOT=$ARDY_ROOT bash <LocoInfra>/infra/q1infra/ardy/run_server.sh"
