# 应用：视频学动作、实时动作生成与手柄遥操作

> 一句话：参考动作不一定来自动捕。**视频学动作**从一段视频重建人体动作，走"重定向 → 可行性检查与优化 → 转训练格式"的流水线后交给基础动作模型的 `E_ref` 直接跟踪（不需要重新训练）；**实时动作生成**让 GPU 上的 ARDY 按文字描述和键盘速度命令一段一段地生成人体动作，边生成边重定向成 Q1 参考，`E_ref` 在 MuJoCo 里实时跟着做。
>
> 代码：`infra/q1infra/video/`（视频 → 人体动作）、`apps/track_web/`（视频学动作网页）、`infra/q1infra/ardy/`（ARDY 生成服务）、`infra/q1infra/retarget/stream.py`（流式重定向）、`apps/ardy_live/`（实时动作生成网页）、`apps/ref/`（参考库）。手柄遥操作见 [第 5 节](#5-手柄遥操作)（`apps/teleop/`）。

本文中标 **🛠️ 需要你自己处理** 的步骤，仓库没有、也不能替你完成（第三方模型、许可、权重、硬件），请按说明自行准备。

## 1. 整体结构

```mermaid
flowchart LR
  V["视频"] --> G["GVHMR<br/>视频 → SMPL-X"]
  F["动作文件<br/>BVH / SMPL-X / qpos / motion.npz"] --> R
  G --> R["重定向 → 检查与优化 → motion.npz"]
  R --> REF["参考库 apps/ref/"]
  R --> E["基础模型 E_ref 直接跟踪<br/>CPU MuJoCo"]
  E --> W["网页：三栏对照视频 + 误差曲线"]
  T["描述 + 键盘速度"] --> A["ARDY 服务（GPU）<br/>逐窗生成 SOMA 人体动作<br/>+ 流式重定向成 Q1 qpos"]
  A --> S["流式参考 50 Hz"]
  S --> L["E_ref 实时跟踪<br/>CPU MuJoCo"]
  L --> LW["网页：实时画面"]
```

| 应用 | 入口 | 默认端口 | 网页里能上传 / 输入 |
|---|---|---|---|
| 动作跟踪 | `infra/bin/q1py -m apps.track_web` | 8765 | 10 s 以内的视频、LAFAN1 BVH、SMPL-X / AMASS npz、Q1 qpos npz、`motion.npz` |
| 实时动作生成 | `infra/bin/q1py -m apps.ardy_live` | 8767 | 英文动作描述（可随时改）、键盘速度命令（WASD 移动、QE 转向） |

动作跟踪网页只用 Python 标准库的 HTTP 服务，单页前端 `apps/track_web/index.html`；一次跑一个任务，其余排队；每个任务是一个子进程，崩溃不影响网页；失败后可以"重试"，已完成的中间结果（GVHMR、重定向）会复用。实时动作生成没有任务队列：控制循环在主线程以 50 Hz 实时跑，网页只是看画面和改命令。

## 2. 共同前提

**基础模型权重包**：可以直接用仓库发布的 `weights/dual_v3b`（仅限非商业用途，见 [`weights/`](../weights/README.md)），也可以按 [训练与评测](training.md) 自己训练，再用 `export_base_package.py` 导出（见 [导出与部署](deployment.md#11-基础动作模型)）。启动网页时用 `--package` 指定。

其余环境与数据处理相同：`bash infra/setup.sh`。动作跟踪网页的流水线子进程会自动把 `infra/SuperMimic-Q1/src` 加进 `PYTHONPATH`（只用到其中的 `motion.npz` 转换函数，不需要 GPU 和 mjlab）。

**参考库 `apps/ref/`**：网页生成的参考自动存成 `apps/ref/<来源>/<任务 id>.npz`（来源为 `track_web` / `skills`），旁边的同名 `.json` 记录输入、可行性和 `E_ref` 跟踪结果。`infra/bin/q1py -m apps.ref` 列出全部参考。参考可以直接交给运行时播放（[导出与部署](deployment.md#3-运行时-runtime)）。数据不入库。

任务目录在 `infra/jobs/web_<时间>_<名字>/`，可用 `--jobs-dir` 改。实时动作生成的参考是流式的，不存进参考库。

## 3. 视频学动作

### 3.1 流程

1. **截取**：网页里设起止点，截到 10 s 以内；
2. **提取**（GVHMR）：先统一成 30 fps（GVHMR 默认按 30 fps 理解输入），依次做人体检测跟踪（YOLOv8）、2D 关键点（ViTPose）、特征（HMR2）、相机运动估计（勾选"固定机位"时跳过），由 GVHMR 输出世界坐标系下的 SMPL-X 人体动作；
3. **质量门槛**：肩、髋、膝、踝 8 个关键点置信度都 > 0.5 才算"这一帧全身可见"；全身可见帧 ≥ 90% 且时长 ≥ 2 s 才放行（网页可勾选"门槛不过也继续"）；
4. **坐标转换**：GVHMR 是 Y 轴朝上，我们用 Z 轴朝上，整个人绕 x 轴转 90°。旋转要绕骨盆的静止位置转，否则根位置会偏：\(\text{trans}'=R(J_0+\text{trans})-J_0\)，\(J_0\) 是该体型下的骨盆静止位置；存成 AMASS 格式的 SMPL-X npz；
5. 之后与 SMPL-X 输入完全相同：重定向（默认把着地脚放平）→ 检查与优化（被判 `rejected` 时退回原轨迹）→ `motion.npz` → `E_ref` 跟踪。

### 3.2 安装 GVHMR

**🛠️ 需要你自己处理：GVHMR 及其模型文件。** GVHMR 是第三方项目，有自己的许可和依赖，仓库不包含。

1. 克隆 [GVHMR](https://github.com/zju3dv/GVHMR) 到 `infra/.deps/GVHMR`（或任意位置，用 `--gvhmr-root` / `$GVHMR_ROOT` 指定）；
2. 按 GVHMR 官方说明安装依赖，建议装在它自己的虚拟环境 `infra/.deps/GVHMR/.venv`（或用 `--gvhmr-python` / `$GVHMR_PYTHON` 指定 Python）；
3. 按 GVHMR 官方说明下载它的模型权重到 `inputs/checkpoints/`，其中 **SMPL / SMPL-X 人体模型需要你在官网注册后自行下载**；
4. **SMPL-X 模型同时要放一份到 `infra/data/body_models/smplx/`**：坐标转换要用它按体型算骨盆静止位置。

我们验证过的版本（供参考）：CUDA 机器按 GVHMR 官方环境；macOS（Apple Silicon，Python 3.10）用 torch 2.3.1 / torchvision 0.18.1、numpy 1.23.5、lightning 2.3.0、ultralytics 8.2.42、`av==13.0.0`、`pycolmap==3.10.0`（新版接口不兼容）、`setuptools<70`（Lightning 需要 `pkg_resources`），chumpy / cython_bbox 用 `--no-build-isolation` 安装，pytorch3d v0.7.8 从源码编译。

GVHMR 代码里写死了 CUDA。`gvhmr_infer.py` 在非 CUDA 设备上会在进程内把 `.cuda()`、YOLO 的设备、`torch.load` 的设备映射改到所选设备，GVHMR 仓库本身不用改。macOS 上检测、关键点、特征走 MPS，GVHMR 主网络改在 CPU 上跑（它在 torch 2.3 的 MPS 上会卡死在 GPU 同步里，CPU 上不到 1 s）。与 CUDA 结果对比：关节角平均差 0.002 rad、平移 7 mm。

### 3.3 使用

网页：

```bash
infra/bin/q1py -m apps.track_web --package <权重包目录> [--host 0.0.0.0] [--gvhmr-device auto|cuda|mps|cpu]
# 浏览器打开 http://localhost:8765
```

找不到 GVHMR 时网页照常启动，只是不接受视频，只接受动作文件。

命令行（只做到重定向，产物与 [数据处理](data.md#2-重定向把人的动作换算到-q1) 相同）：

```bash
cd infra
bin/q1py -m q1infra.video clip.mp4 --job my_video [--static-cam] [--f-mm 24] [--start-sec 1 --end-sec 9] [--render]
# GVHMR 装在另一台 GPU 机器上：视频和推理脚本经 rsync 传过去，结果拉回本机
bin/q1py -m q1infra.video clip.mp4 --job my_video --host <ssh 主机> \
    --remote-gvhmr-root <远程 GVHMR 目录> --remote-gvhmr-python <远程 Python>
```

**🛠️ 需要你自己处理（远程模式）**：配置好到 GPU 机器的 ssh 免密登录，远程机器上装好 GVHMR。

拍摄建议：全身始终入镜、单人、光线充足；固定机位时勾选"固定机位"；知道焦距时填等效全画幅焦距（如手机主摄 24 mm）。

## 4. 实时动作生成

### 4.1 流程

1. **生成**（GPU）：[ARDY](https://github.com/nv-tlabs/ardy) 是 NVIDIA 的自回归扩散人体动作模型，按文字描述（和可选的运动学约束）一窗一窗往下生成。默认用 `ARDY-SOMA-RP-30FPS-Horizon60`：SOMA 30 关节骨架、30 fps，每窗以已生成序列末尾 4 帧为历史，生成接下来 60 帧（2 s）；文本编码器是叠在 Llama-3-8B-Instruct 上的 LLM2Vec。
2. **按播放进度续写**：服务端为每个会话保存已生成的序列。客户端每次 `/step` 带上正在播放的帧号 `played` 和提前量 `lead`，服务端保留 `[0, played + lead]`，接着生成下一窗，覆盖掉其后还没播放的部分。新的描述 / 速度命令从 `played + lead + 1` 帧起生效，所以提前量也就是命令的响应延迟。
3. **速度命令**：键盘给的 `[vx, vy, wz]`（Q1 尺度、机器人航向系）先除以根缩放（约 0.41）换回人体尺度，在 1 s 内从当前速度线性过渡到目标，每 10 帧放一个带朝向的地面路径点作为 ARDY 的约束，并多看 1 s 作为未来约束；描述只决定步态风格。
4. **流式重定向**（服务端 CPU，`infra/q1infra/retarget/stream.py`）：与离线重定向同一套缩放、IK 和"着地脚放平"，区别是按段推入、可从任意已推入的帧起覆盖（IK 热启动退回覆盖点前一帧的解）、贴地平移只在第一段上定一次。SOMA → Q1 的 IK 配置由 `soma_config.py` 生成：SOMA 静止姿态是标准 T 字，关节改成 SMPL-X 的名字后复用 SMPL-X 的配置生成方法。返回 Q1 qpos 和人体关节位置。
5. **流式参考**（本机，`apps/ardy_live/stream_ref.py`）：把源帧率的 qpos 增量地插值到 50 Hz，算出与离线 `motion.npz` 相同的 `E_ref` 参考特征；某段被覆盖后，受影响的 50 Hz 帧全部重算。
6. **实时跟踪**（本机 CPU）：控制循环 50 Hz。剩余参考不够（≤ 提前量 + 15 帧）或命令变了，就在后台线程发一次 `/step`；提前量按实测往返延迟自动取：\(\text{lead} \ge (\text{延迟} + 0.25\,\text{s}) \times \text{帧率} + \text{E\_ref 要看的未来帧}\)。摔倒判定与训练终止相同，摔倒 2 s 后自动重开会话。

与视频学动作不同，实时生成**不做可行性检查和轨迹优化**（参考是边生成边播的），也不存进参考库。网页默认是"一次性动作"：一条描述（站立以外）执行 4 s 后自动换回 `A person stands still.`，站立且没有速度命令时锁住地面位置和朝向，免得原地漂移；按住速度键期间不计时。画面三栏：ARDY 生成的人体 | Q1 参考（运动学）| `E_ref` 物理仿真。

### 4.2 部署 ARDY 服务

**🛠️ 需要你自己处理：ARDY 的许可、GPU 和权重。**

- **许可**：ARDY 代码为 Apache-2.0，模型权重为 [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-agreement/)；文本编码器的基座 [Meta-Llama-3-8B-Instruct](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) 受 Meta Llama 3 社区许可约束，Hugging Face 上要先申请访问。请在使用前自行阅读并遵守；
- **硬件**：NVIDIA GPU（我们在 RTX 4090 24 GB 上测试），权重约 20 GB 磁盘；服务端的流式重定向跑在 CPU 上，CPU 越快命令响应越快；
- **网络**：GPU 机器要能访问 Hugging Face（或 ModelScope）下载权重。

```bash
# GPU 机器上
git clone https://github.com/nv-tlabs/ardy.git
git clone https://github.com/brucecai-2001/LocoInfra.git
bash LocoInfra/infra/setup.sh                                          # 服务端只用到其中的 infra/.deps/GMR
huggingface-cli login                                                  # Llama 3 基座需要已获批的账号
ARDY_ROOT=$PWD/ardy bash LocoInfra/infra/q1infra/ardy/setup_gpu.sh     # 建 $ARDY_ROOT/.venv、下载权重到 $ARDY_ROOT/ckpts/
# 磁盘不够时：ARDY_CKPT=/大盘/ardy_ckpts；改从 ModelScope 下载：MS_SOURCE=1

# 启动服务（默认只听 127.0.0.1:8771）
ARDY_ROOT=$PWD/ardy bash LocoInfra/infra/q1infra/ardy/run_server.sh [--port 8771] [--compile]
# 或放到后台、脱离 ssh 会话，并等到 /health 就绪：
ARDY_ROOT=$PWD/ardy bash LocoInfra/infra/q1infra/ardy/restart_server.sh
```

服务启动时加载一次模型和文本编码器（`--compile` 时首次加载还要多花几分钟编译），之后每次 `/step` 只做一窗生成和重定向。Llama 基座还没下完时，可以先用 `infra/q1infra/ardy/smoke_notext.py` 做不带文本的冒烟测试（逐窗生成、速度约束、流式重定向和耗时）。接口：

| 接口 | 说明 |
|---|---|
| `GET /health` | 模型、GPU、帧率、窗口长度、扩散步数、显存、会话数 |
| `POST /session` | 新会话（`{"seed": ...}` 可选），返回 `id`、`fps` |
| `POST /step` | JSON：`id`、`played`、`lead`、`text`、`vel`（可选）、`cfg`（文本 / 约束引导权重，默认 `[2, 2]`）；还可带关键帧约束 `keys` 和重定向侧的掌心锚定 `anchors`（操作物体时用，格式见 `ardy_server.py` 文件头）。返回 npz：`start`、`qpos`（N × 29）、`human`（N × 30 × 3）、`fps`、`gen_ms`、`retarget_ms`、`err_cm` |

**🛠️ 需要你自己处理：显存调度。** 服务常驻 Llama-3-8B 文本编码器和 ARDY 模型，与训练在同一台机器上时要算进显存预算，或者训练前先停掉服务。

### 4.3 使用

```bash
# 服务在另一台 GPU 机器：先把端口转发到本机
ssh -N -L 8771:127.0.0.1:8771 <GPU 主机> &
infra/bin/q1py -m apps.ardy_live --package weights/dual_v3b [--host 0.0.0.0]
# 浏览器打开 http://localhost:8767；服务地址不是 http://127.0.0.1:8771 时用 --url 或 $ARDY_URL

# 无界面脚本（测试 / 录像）："描述 [| vx vy wz] @ 秒"，用分号隔开，每段打印请求、迟到、摔倒和关节误差
infra/bin/q1py -m apps.ardy_live --script 'A person walks forward. @ 6; A person walks forward. | 0.4 0 0.6 @ 5' --video out.mp4
```

网页上：输入框里写描述（英文，"A person …" 开头最好）或点预设；按住 W / S 前后、A / D 侧移、Q / E 转向，滑条调速度大小；"松开后原地站住"打开时松键给零速度，关掉则撤掉约束只按描述生成；"一次性动作"可关掉（或启动时加 `--keep`），这样会一直按最后一条描述做下去。其他选项：`--oneshot-s`（一次性动作时长）、`--seed`、`--cfg 文本 约束`。

**延迟**：新描述大约在提前量（网页上实时显示，通常约 1 s）之后开始生效，从上一个动作过渡还要 1–2 s。实测（RTX 4090）每窗生成约 110 ms，服务端 CPU 上每窗 60 帧的逐帧 IK 要 0.25–0.4 s，是往返里最大的一项；同样的 IK 在 Apple M 系列上约 1.6 ms / 帧。

**输入约束**：只描述单人的身体动作；不支持物体和场景交互、多人。Q1 自身的限制照旧（体型小、没有手腕、踝力矩小、腰不能前后弯），生成的动作没有经过可行性检查，跟不住时机器人会摔倒并自动重开。

## 5. 手柄遥操作

用 Xbox 布局的手柄实时驱动基础模型的 `E_tele`：左摇杆前后 / 左右走，右摇杆转身，十字键 ↑↓ 调高度（下蹲）、←→ 调速度系数，Y 高度回正，BACK 急停切阻尼。机器人从趴姿开始：L2+A 起身 → 行走 → L2+B 站直后趴下。仿真和真机是同一个状态机（`apps/teleop/machine.py`）。默认用发布的基础模型 `weights/dual_v3b` 和起身 / 趴下技能 `weights/getup_vpd_ft`（[验收结果](../weights/README.md#getup_vpd_ft)），开箱可用。

### 5.1 仿真

```bash
infra/bin/q1py -m apps.teleop                                     # 开窗口，GLFW 读手柄（Mac / Linux）
infra/bin/q1py apps/teleop/sim.py                                 # 同上，另有键盘控制和命令 / 实测速度箭头
infra/bin/q1py -m apps.teleop --script 'idle:1,getup:12,fwd:3,turn_l:2,squat:1,rise:1,liedown:14'   # 无界面自测
```

换成自己训练的技能包用 `--skill <技能包>`。找不到技能包时从站姿开始，只能行走（L2+A / START 回到站姿）。

### 5.2 起身 / 趴下技能

> **来源说明**：这两条参考轨迹**不是我们自己设计或动捕的**，而是重建自 Q1 运控内置的"俯卧起身""站立趴下"两个动作的参考轨迹文件。做法如下：
>
> 1. 用厂商售后提供的 SSH 密钥、以普通开发者账户登录作者自己的 Q1，按 SDK 文档的方法把运控配置目录里这两个动作的参考轨迹文件（CSV）拷到本地；
> 2. 文件只含骨盆系速度、重力方向、高度和关节角，我们据此重建出完整轨迹：角速度积分得到朝向、线速度积分得到水平位置、按本模型几何贴地重算高度，首尾补静止段，再转成训练格式；
> 3. 在真机上通过 SDK 公开接口（`SetMcAction`：`STAND_UP` / `LIE_FACE_DOWN`）执行厂商动作并录包，只用来核对重建结果（躯干倾角与真机 IMU 平均差 2.1° / 1.6°），以及读出厂商执行这两个动作时的 PD 增益（即 `Q1_PD=vendor_getup`）。
>
> 仓库只发布重建后的两条轨迹和在其上训练的我们自己的策略（`weights/getup_vpd_ft`）；**厂商的原始文件、厂商的策略模型及运控里的其他动作都不随仓库分发**。动作编排本身的权利归厂商所有。
>
> **如果这部分内容损害了厂商的权益，请在 [GitHub Issues](https://github.com/brucecai-2001/LocoInfra/issues) 联系我，我会下架起身 / 趴下的参考轨迹、技能权重及相关功能。**

参考轨迹随仓库发布在 `apps/ref/skills/`：`getup_facedown`（俯卧起身，9.1 s）、`liedown_facedown`（站立趴下，8.5 s），50 Hz 的 `motion.npz`，首尾带静止段。发布的 `weights/getup_vpd_ft` 就是在它们上训练的。想自己训练（GPU，约 1.5 + 1.5 h，再按需续训）：

```bash
cd infra/SuperMimic-Q1
scripts/train/getup.sh getup_v1
scripts/train/getup.sh getup_v2 --resume logs/getup_v1/ckpt_latest.pt \
    --reward.w-extra-contact -2 --reward.w-impact -5 --schedule.max-hours 1.5
# 可选：换成低增益预设续训（getup_vpd_ft 的做法；训练、评测、导出都要带同一个 Q1_PD）
Q1_PD=vendor_getup scripts/train/getup.sh getup_vpd_ft --resume logs/getup_v2/ckpt_latest.pt \
    --reward.w-extra-contact -2 --reward.w-impact -5
Q1_PD=vendor_getup SUPERMIMIC_ROBOT=q1 .venv/bin/python scripts/export_package.py --ckpt logs/getup_vpd_ft/ckpt_latest.pt \
    --motion-npz ../../apps/ref/skills/getup_facedown.npz --out ../jobs/getup/artifact
```

用 `--skill infra/jobs/getup/artifact` 交给遥操作。第二轮的两项接触惩罚很关键：不加时策略会在起身最后一下用膝盖约 2 m/s 砸地借力，加上后近地最大下落速度降到约 0.6 m/s，结果见 [实验结果](results.md#22-单段动作验收)。`Q1_PD=vendor_getup` 是 Q1 厂商起身 / 趴下用的低增益（髋膝 30、踝 20、腰 roll 80 / yaw 30、臂 20），检查点会记录预设，评测、导出时不一致直接报错；技能包与基础模型增益不同时，切换时增益与关节目标都在 0.4 s 内线性过渡。

### 5.3 真机（Q1 / PrimeBot SDK）

**🛠️ 需要你自己处理**：PrimeBot SDK（ROS 2 Humble + `aimdk_msgs`）、吊带与急停。本仓库不附带 SDK。

```bash
# 运控板上：APP 开发者模式选「低层运控开发」、关掉高层运控；吊带兜住
source /opt/ros/humble/setup.bash && source <SDK 工作空间>/install/setup.bash
python3 -m apps.teleop --backend real --dry-run                           # 演练：指令发到假话题，电机不动
python3 -m apps.teleop --backend real --speed-scale 0.5
python3 -m apps.teleop.getup_test                                         # 不接手柄，单独测起身 / 趴下
python3 apps/teleop/autostart/install.py                                  # 可选：开机自启（重启后生效）
```

真机后端 `runtime.PrimeBotBackend` 只用 SDK 文档里的接口：订阅 `/aima/hal/joint/state`、`/aima/hal/imu/state`，以 500 Hz 发布 `/aima/hal/joint/command`（策略目标零阶保持，每帧位置增量 ≤ 0.2 rad）；收、发各占一个子进程和一个大核。关节或 IMU 断流超过 0.1 s、策略超时、进程退出、起身前插值时关节偏离指令过大，都会自动切阻尼。检测到厂商运控在运行时拒绝启动。每个阶段有语音提示（机器人扬声器），活动记录默认写到 `/robot/persist/log/kabutack_teleop/rec/`，用 `python -m apps.teleop.recorder <目录>` 查看。

> ⚠️ 真机运行有摔倒、损坏设备和伤人的风险。请阅读 README 中的免责声明，先 `--dry-run`、再吊带下低速测试。

## 6. 两种来源的对比

| | 视频学动作 | 实时动作生成 |
|---|---|---|
| 参考来源 | 真人示范，动作一定是人能做的 | 模型生成，可能有滑脚、不合物理的过渡 |
| 时长 | 10 s 以内的一段 | 不限，边生成边播 |
| 质量把关 | 全身可见率、时长；可行性检查与轨迹优化 | 无（流式），只有跟踪时的摔倒判定 |
| 交互 | 上传后等结果（离线） | 随时改描述、键盘给速度，约 1 s 生效 |
| 需要 GPU | 推荐（macOS MPS 也能跑，10 s 视频约 2 分钟） | 必须（服务端） |

实测结果见 [实验结果](results.md#24-直接跟踪新动作不微调)：网球发球视频直接跟踪关节误差 0.083 rad。

## 7. 已知局限

- 只做"直接跟踪"，还没有"跟不好时只微调 `E_ref`"的闭环；
- 动作跟踪网页只有视频回放，没有浏览器里的 3D 交互查看；
- 生成动作偶尔不听描述或有不合物理的过渡，不能把生成结果当作真机安全的依据；实时生成目前只在仿真里跑，还没有接真机后端；
- 实时生成的命令响应约 1 s，主要耗在服务端 CPU 上的逐帧 IK；本地的流式参考只增不减（每小时约 100 MB），长时间运行需要重开会话；
- 视频学动作的参考首尾没有自动补站姿，机器人从参考首帧姿态直接开始。
