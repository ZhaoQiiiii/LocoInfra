# LocoInfra 从数据到训练指导手册

> 适用场景：想自己收集/准备数据、训练模型，边学边做，**暂时不涉及真机硬件**。
>
> 仓库：`/home/wzq/workspace/LocoInfra`（GitHub: `brucecai-2001/LocoInfra`）
> 训练底座：SuperMimic 的开源复现 [SuperMimic-Reproduced](https://github.com/CuboiLeo/SuperMimic-Reproduced)（MIT，原版面向 Unitree G1），已适配 Q1。
> 整理日期：2026-12-03

---

## 1. 这个仓库在做什么

一句话：把"人的动作数据"变成"人形机器人能执行的控制器"，全流程开源。

完整链路：

```text
人体动作（BVH / SMPL-X / SMPL+H / 视频）
  → 重定向成 Q1 关节轨迹（50 Hz）
  → 可行性检查 + 轨迹优化
  → 动作库（any4hdmi）
  → motion.npz
  → SuperMimic 训练（可微世界模型 + 想象中 BPTT）
  → 评测与验收
  → ONNX 权重包
  → 50 Hz 运行时（仿真 / 真机）
```

模型有两种用法：

- **照着参考做**：`E_ref` 读完整参考动作，机器人跟着做；
- **听命令做**：`E_tele` 只读速度、高度、躯干倾斜、双手位置等稀疏命令。

两个 Encoder 共享一个 Decoder，Decoder 只由参考跟踪训练。

---

## 2. 阶段总览

| 阶段 | 做什么 | 输入 → 输出 | 硬件 |
|---|---|---|---|
| Phase 0 | 环境准备 | — → `.venv` / `.deps` | CPU / GPU |
| Phase 1 | 数据处理 | 人体动作 → 动作库 | CPU |
| Phase 2 | 转训练格式 | 动作库 → `motion.npz` | CPU |
| Phase 3 | 训练 | `motion.npz` → 检查点 | NVIDIA GPU |
| **Phase 4** | **评测（主暂停点）** | 检查点 → 评测报告 | GPU |
| Phase 5 | 导出 + 仿真自检（可选） | 检查点 → ONNX 包 | GPU / CPU |
| Phase 6 | 真机部署 | 权重包 → 真机 | **真机（暂停）** |
| Phase 7 | 应用 | 视频 / 文字 / 手柄 | 按需 |

**纯软件闭环停在 Phase 4；想让模型"可交付"，加做 Phase 5 的仿真自检即可。Phase 6 及真机相关全部推迟。**

---

## 3. Phase 0：环境准备

两个互相独立的环境：

```bash
# CPU 侧：数据处理 + 部署
bash infra/setup.sh
# 按固定 commit 克隆 GMR / any4hdmi / mjlab 到 infra/.deps，
# 建 infra/.venv（Python 3.11），安装 requirements

# GPU 侧：训练
cd infra/SuperMimic-Q1
uv sync --group dev            # Python 3.12、torch(CUDA 13)、mujoco、warp、mjlab
uv pip install onnx onnxruntime
```

验证：

```bash
cd infra/SuperMimic-Q1
SUPERMIMIC_ROBOT=q1 env -u PYTHONPATH .venv/bin/pytest tests -q
```

注意：

- 需要 [uv](https://docs.astral.sh/uv/)；
- 训练建议 4096 并行环境约 20 GB 显存；RTX 4090 24 GB 可行但要压参数（见第 11 节）；
- 系统 `PYTHONPATH` 带 ROS 的 Python 3.10 包会让 pytest 崩溃，命令前加 `env -u PYTHONPATH`；
- 4090 是 Ada（sm_89），在 CUDA 13 支持范围内，驱动需要跟上 CUDA 13（约 580 系列及以上）。

---

## 4. Phase 1：数据处理（CPU）

目的：把人的动作换算成 Q1 能做的动作，并筛掉做不了的片段。

```bash
cd infra

# 1) 重定向：BVH → Q1 qpos（50 Hz）
bin/q1py -m q1infra.retarget --bvh data/lafan1/walk1_subject1.bvh --job walk1_s1 --end-sec 30 --render

# 2) 可行性检查：关节限位、穿模、接触、滑脚/悬空、逆动力学力矩、根部力平衡
bin/q1py -m q1infra.feasibility jobs/walk1_s1/retarget

# 3) 轨迹联合优化修复 → check/motion
bin/q1py -m q1infra.feasibility.optimize jobs/walk1_s1/retarget

# 4) 可视化检查
bin/q1view jobs/walk1_s1/check/motion

# 5) 批量建库（any4hdmi：manifest.json + motions/*.npz）
bin/q1py -m q1infra.dataset --name my_lib --bvh 'data/lafan1/walk*.bvh' -j 8
```

产物位置：

- 单段任务：`infra/jobs/<job>/retarget`、`infra/jobs/<job>/check/motion`
- 动作库：`infra/datasets/<name>/`

要点：

- 仓库发布的实验用了约 **33 小时**动作库（AMASS 14 子集 + LAFAN1 / ACCAD），训练集 9587 段、留出集 302 段；
- 自己开始时不用这么大，先用几段 LAFAN 走路跑通即可；
- 可行性检查报告的 `rejected` 片段不要硬训，先看查看器。

**自己的视频数据**：走 GVHMR 分支（`apps.track_web` 背后），视频 → SMPL-X → 同一条重定向 / 检查 / 优化流水线。仍然不需要机器人硬件，但要额外安装 GVHMR 和 SMPL-X 模型。

---

## 5. Phase 2：转训练格式

```bash
cd infra/SuperMimic-Q1

SUPERMIMIC_ROBOT=q1 .venv/bin/python scripts/data/any4hdmi_to_npz.py \
    --datasets ../jobs/walk1_s1/check/motion --output-dir data/npz/walk1_s1

# 大批量用并行版；显式 --holdout 才会生成留出集
SUPERMIMIC_ROBOT=q1 .venv/bin/python scripts/data/any4hdmi_to_npz_parallel.py \
    --datasets ../datasets/my_lib --output-dir data/npz/my_lib --workers 20 --holdout 0.03
```

产物：`data/npz/<name>/*.npz`。

留出集只在并行版显式传 `--holdout` 时生成（默认 `0.0`，单数据集版没有这个参数）：`--holdout 0.03` 按固定种子留出 3% 的动作，写到 `<output-dir>_holdout`，用于测泛化。

---

## 6. Phase 3：训练（NVIDIA GPU）

算法是 SuperMimic：先学一个可微世界模型，再让策略在世界模型里"想象"32 步、沿梯度反传（BPTT）。

| 脚本 | 用途 |
|---|---|
| `scripts/train/single.sh <run> <npz_dir> [clip ...]` | 单段动作，验证工具链 / 做技能 |
| `scripts/train/base_ref.sh <run> <npz_dir>` | 第一阶段：`E_ref` + Decoder |
| `scripts/train/base_dual.sh <run> <npz_dir> <base_ref ckpt>` | 第二阶段：加入 `E_tele`；命令批次冻结 Decoder，参考批次继续训练 `E_ref` + Decoder |

```bash
cd infra/SuperMimic-Q1

# 单段（建议先跑这个，约 1–1.5 h）
scripts/train/single.sh walk1_s1 data/npz/walk1_s1

# 基础模型两阶段
scripts/train/base_ref.sh base_ref data/npz/my_lib
scripts/train/base_dual.sh base_dual data/npz/my_lib logs/base_ref/ckpt_latest.pt
```

产物：`logs/<run>/ckpt_latest.pt` + `logs/<run>/eval/` + TensorBoard。

注意：

- `single.sh` 默认"不摔且回报 ≥ 0.80 就停"，实践上会停得偏早，建议：
  `--schedule.no-stop-on-pass --schedule.max-hours 1.5`
- `base_dual.sh` 默认 `--schedule.max-hours 6.5`，在较慢的 GPU 上可能没跑完迭代就停，需要时调大；
- 多卡：`torchrun --nproc-per-node N .venv/bin/sm-train ...`，学习率 × √N；单卡不需要。

---

## 7. Phase 4：评测（主暂停点）

所有评测都在真实仿真里跑，不看世界模型的想象结果。

```bash
scripts/eval_library.py       # 留出集整条播放（E_ref / E_tele）
scripts/eval_benchmark.py     # 整条确定性播放
scripts/eval_tele.py          # 命令阶跃：速度 / 高度 / 躯干 / 双手
scripts/eval_push.py          # 推搡恢复
scripts/eval_tele_robust.py   # 推搡 + kp/kd/惯量/力矩偏移下的鲁棒性
scripts/q1_dr_check.py        # 随机化上下文 / 命令与传感器延迟 / 执行器模型自检
scripts/eval_report.py        # 单段完整验收 → report.json / report.html / 回放视频
```

以上脚本都需要 `--ckpt` 等参数（`q1_dr_check.py` 需要 `--npz-dir`，多数脚本默认 `cuda:0`）；完整示例见 `docs/training.md` 4.1 节。

参考验收数字（发布模型 `dual_v3b`，仿真）：

| 测试 | 结果 |
|---|---|
| 留出集 `E_ref` 跟踪 | 回报 0.883，摔倒 5.0% |
| 留出集 `E_tele` | 回报 0.738，手位置误差 3.3 cm |
| 速度命令 | 0 摔倒，相对误差中位数 3.4% |
| 下蹲 / 躯干 / 双手 | 0 摔倒，误差 1.1 cm / 0.034 rad / 2.7 cm |
| 推搡 0.5–2.0 m/s | 全部恢复 |
| 电机参数 ±20% | 0 摔倒 |

**到这里就可以暂停：你已经有检查点和评测结论，可以判断模型学得好不好。**

---

## 8. Phase 5（可选）：导出 + 仿真自检

不碰硬件，但能验证"导出的东西真能独立跑"。

```bash
cd infra/SuperMimic-Q1

SUPERMIMIC_ROBOT=q1 .venv/bin/python scripts/export_base_package.py \
    --ckpt logs/base_dual/ckpt_latest.pt --out ../jobs/base_dual/artifact_base \
    --eval-dir logs/base_dual/eval

cd ../..
infra/bin/q1py -m runtime.selfcheck \
    --package infra/jobs/base_dual/artifact_base \
    --clips <motion.npz> --switch-clip <motion.npz>
```

`<motion.npz>` 用 Phase 2 生成的 `data/npz/<name>/*.npz`。

权重包内容：

- `policy_ref.onnx`（`obs` 720 + `body_ref` 222 → 动作）
- `policy_tele.onnx`（`obs` 720 + `slots` 19 + `mask` 6 → 动作）
- `decoder.onnx`（切换用法时插值 `z`）
- `deploy.yaml`（输入拼法、PD、关节顺序等全部部署信息）
- `scene.xml`（训练同款仿真场景）
- `meta.json` + 评测报告

导出时会用 512 组随机输入与 PyTorch 对拍，误差 ≥ 1e-5 直接中止。

运行时只依赖 `numpy` / `mujoco` / `onnxruntime` / `pyyaml`，不 import 训练代码。

---

## 9. 到这里为止，不需要做的事

- ❌ 真机部署：厂商 SDK（PrimeBot SDK / `aimdk_msgs`）、急停、吊带、安全场地；
- ❌ 手柄遥操作真机部分；
- ⏸ 视频 / 实时生成应用：在仿真里也能跑，但要额外装 GVHMR / ARDY，学习阶段可以后置；
- ⏸ 起身 / 趴下技能：属于应用层，训练方法相同，可后置。

> 真机有风险。仿真结果不保证在真机上成立；将来上真机时务必使用吊带、急停和空旷场地。

---

## 10. 推荐学习顺序（边学边做）

1. **跑通单段**（约 1–1.5 h）
   `retarget → feasibility → optimize → any4hdmi_to_npz → single.sh → eval_report.py`
   目标：熟悉每一步的输入输出和日志。
2. **加数据建小库**
   用十几段 LAFAN 走路 / 转身 / 下蹲，建 `datasets/my_lib`，转 npz。
3. **训基础模型**
   `base_ref.sh` → 看 `eval_library.py` 回报 → `base_dual.sh` → 看 `E_tele` 指标。
4. **迭代**
   效果不好时按顺序排查：
   - 数据：可行性检查是否大量 `rejected`、动作类型是否太单一；
   - 训练：训练回报、`wm nse8`、`imag_ret`、存活率是否正常；
   - 评测：确认是跟踪不好还是摔倒。
5. **可选：导出并仿真自检**，确认部署链路。
6. **暂停**，等有硬件需求再进入 Phase 6。

---

## 11. 显存与参数速查（RTX 4090 24 GB）

### 4096 不是必须的

关键参数相互独立：

| 参数 | 默认 | 作用 |
|---|---|---|
| `--env.num-envs` | 4096 | 并行环境数、数据采集吞吐、显存 |
| `--policy-trainer.batch-size` | 4096 | 每次想象的轨迹数，决定策略梯度噪声 |
| `--wm-trainer.batch-size` | 2048 × 10 | 世界模型梯度 batch |

减 `num-envs` **不会缩小梯度 batch**，所以 2048 训练稳定性不变；变化的是数据吞吐和学习动态。

### 4090 建议

```bash
scripts/train/base_ref.sh base_ref data/npz/my_lib --env.num-envs 2048
scripts/train/base_dual.sh base_dual data/npz/my_lib logs/base_ref/ckpt_latest.pt --env.num-envs 2048
```

- 4096 下实测约 20 GB（5090 / H800），4090 24 GB 大概率能起但余量小；
- 2048 预计 12–15 GB，比较舒服；3072 是折中；
- **不要先降 `policy-trainer.batch-size` / `wm-trainer.batch-size`**，那才真正影响稳定性；
- 4090 上训练时间比 5090/H800 慢一截，发布模型的完整路径约 35–36 h（训练记录 35.9 h），4090 按 50–70 h 估算；
- 想要同等总经验，可把 `--schedule.total-iterations` 和 `--schedule.max-hours` 按比例放大；
- 训练时无头运行，不要同时开 ARDY 服务（常驻 Llama-3-8B + ARDY，抢显存）。

---

## 12. 常见坑

1. **pytest 崩溃**：`PYTHONPATH` 带 ROS 包 → 加 `env -u PYTHONPATH`。
2. **显存不足**：先降 `--env.num-envs`，不要先降模型 batch。
3. **训练被时间截断**：检查 `--schedule.max-hours` 是否小于达到 `total-iterations` 所需时间。
4. **单段训练过早停止**：加 `--schedule.no-stop-on-pass --schedule.max-hours 1.5`。
5. **数据和许可**：LAFAN1、AMASS、SMPL-X 各有许可限制；仓库权重仅限非商业使用。
6. **训练部分来源**：`infra/SuperMimic-Q1` 改写自 SuperMimic-Reproduced，保留其 MIT 版权声明。
7. **动作库变更后**：旧检查点仍可续训，但采样统计会重置，属于正常行为。

---

## 13. 产物与目录速查

```text
infra/jobs/<job>/retarget/            重定向结果
infra/jobs/<job>/check/motion/        优化后的轨迹
infra/datasets/<name>/                any4hdmi 动作库
infra/SuperMimic-Q1/data/npz/<name>/  训练格式
infra/SuperMimic-Q1/logs/<run>/       检查点、eval、TensorBoard
infra/jobs/<run>/artifact_base/       ONNX 权重包（导出后）
weights/dual_v3b/                     官方发布的基础模型权重（仅限非商业）
```

---

## 14. 参考文档

- `README.md`：总览、快速开始
- `docs/overview.md`：流水线、术语表、Q1 约束
- `docs/data.md`：重定向、可行性检查、any4hdmi、建库
- `docs/training.md`：SuperMimic 原理、Q1 适配、随机化、训练流程
- `docs/deployment.md`：权重包、`deploy.yaml`、运行时 API
- `docs/apps.md`：视频学动作、ARDY 实时生成、手柄遥操作
- `docs/results.md`：实验数字与已知局限
