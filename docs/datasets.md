# 数据集

> 仓库不附带人体动作数据集，需自行下载。

| 数据集 | 描述 | 用途 | 链接 |
|---|---|---|---|
| LAFAN1 | Ubisoft La Forge 动捕数据集，BVH；77 段、5 个 subject、约 4.6 小时，含走 / 跑 / 跳 / 舞蹈 / 打斗等 | `base_v2`、`E_ref` 高动态子集 | <https://github.com/ubisoft/ubisoft-laforge-animation-dataset> |
| AMASS（SMPL+H G） | 多个动捕数据集统一成 SMPL+H 参数的集合；本仓库使用其中 15 个子集 | `amass_v1`、ACCAD 进入 `base_v2` | <https://amass.is.tue.mpg.de/>（需注册） |

AMASS 使用的 15 个子集：ACCAD、BMLmovi、BMLrub、CMU、DanceDB、EKUT、Eyes_Japan、HDM05、HUMAN4D、HumanEva、KIT、MoSh、SFU、TotalCapture、Transitions。

两个数据集均为非商业许可，请从官网下载并按其要求引用。
