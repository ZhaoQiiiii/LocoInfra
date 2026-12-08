# 运行指令

数据路径：`infra/data/{lafan1,amass,body_models}`

## 环境

```bash
# 国内服务器下载加速（按需）：PyPI 镜像 + GitHub 代理，缓存放到大盘
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple
export UV_CACHE_DIR=/inno/cache/uv
export TMPDIR=/inno/tmp
export GIT_CONFIG_COUNT=1
export GIT_CONFIG_KEY_0='http.https://github.com.proxy'
export GIT_CONFIG_VALUE_0='http://127.0.0.1:17890'

# CPU：数据处理 + 部署（Python 3.11；克隆 GMR / any4hdmi / mjlab）
bash infra/setup.sh

# GPU：训练（Python 3.12 + torch cu130）
cd infra/SuperMimic-Q1
uv sync --group dev
uv pip install onnx onnxruntime
cd ../..
```

## 最小验证

```bash
# 1. 重定向 → infra/jobs/<job>/retarget
cd infra
bin/q1py -m q1infra.retarget --bvh data/lafan1/walk1_subject1.bvh --job smoke_lafan1_walk5s --end-sec 5

# 2. 可行性检查
bin/q1py -m q1infra.feasibility jobs/smoke_lafan1_walk5s/retarget

# 3. 优化 → infra/jobs/<job>/check/motion
bin/q1py -m q1infra.feasibility.optimize jobs/smoke_lafan1_walk5s/retarget

# 4. 转训练格式 → data/npz/<name>/*.npz
cd SuperMimic-Q1
SUPERMIMIC_ROBOT=q1 .venv/bin/python scripts/data/any4hdmi_to_npz.py \
    --datasets ../jobs/smoke_lafan1_walk5s/check/motion \
    --output-dir data/npz/smoke_lafan1_walk5s

# 5. 训练侧测试 + Q1 环境冒烟
SUPERMIMIC_ROBOT=q1 env -u PYTHONPATH .venv/bin/pytest tests -q -m "not slow"
SUPERMIMIC_ROBOT=q1 .venv/bin/python scripts/q1_smoke.py --npz-dir data/npz/smoke_lafan1_walk5s
cd ../..

# 6. 部署侧闭环自检（复制权重包，避免改动 weights/）
cp -a weights/dual_v3b infra/jobs/smoke_dual_v3b
infra/bin/q1py -m runtime.selfcheck --package infra/jobs/smoke_dual_v3b \
    --clips infra/SuperMimic-Q1/data/npz/smoke_lafan1_walk5s/smoke_lafan1_walk5s.npz \
    --switch-clip infra/SuperMimic-Q1/data/npz/smoke_lafan1_walk5s/smoke_lafan1_walk5s.npz

# 结果 → infra/jobs/smoke_dual_v3b/runtime_selfcheck.json
```

## 训练

```bash
cd infra/SuperMimic-Q1

# 单段
scripts/train/single.sh smoke data/npz/smoke_lafan1_walk5s --schedule.no-stop-on-pass --schedule.max-hours 1.5

# 基础模型两阶段
scripts/train/base_ref.sh base_ref data/npz/<lib>
scripts/train/base_dual.sh base_dual data/npz/<lib> logs/base_ref/ckpt_latest.pt
```
