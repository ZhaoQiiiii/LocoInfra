"""生成 SOMA（ARDY / Kimodo 的 30 关节骨架）→ Q1 的 GMR IK 配置（q1_soma_ik_config.json）。

做法与 SMPL-X 配置（smplx_config.py）相同：SOMA 零旋转时每个关节的全局朝向都等于身体朝向，canonical 轴也一样
（x 左、y 上、z 前），所以把 SOMA 关节改成 SMPL-X 的关节名、静止关节点转到 Q1 世界朝向后，直接交给
smplx_config.make_config。SOMA 静止姿态是标准 T 字（手臂水平、腿竖直），比 SMPL-X 零姿态更接近 Q1 的 T-pose。

只保留重定向用到的关节；Neck2（Neck1 与 Head 之间）、眼、下颌、手指末端不要，Head 的父节点改成 Neck1。

重新生成（在 infra/ 下）：bin/q1py -m q1infra.retarget.soma_config [--arm-twist-deg ...]
SOMA 静止关节点 soma30_rest_joints.npz 取自 ARDY 的 ardy/assets/skeletons/somaskel30/joints.p（--from-ardy 重新提取）。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from q1infra.retarget.smplx_config import R_FACE, make_config

HERE = Path(__file__).parent
SOMA_CONFIG = HERE / "q1_soma_ik_config.json"
SOMA_REST = HERE / "soma30_rest_joints.npz"
ARM_TWIST_DEG = 0.0

SOMA30_PARENTS = {
    "Hips": None, "Spine1": "Hips", "Spine2": "Spine1", "Chest": "Spine2", "Neck1": "Chest", "Neck2": "Neck1", "Head": "Neck2",
    "Jaw": "Head", "LeftEye": "Head", "RightEye": "Head",
    "LeftShoulder": "Chest", "LeftArm": "LeftShoulder", "LeftForeArm": "LeftArm", "LeftHand": "LeftForeArm",
    "LeftHandThumbEnd": "LeftHand", "LeftHandMiddleEnd": "LeftHand",
    "RightShoulder": "Chest", "RightArm": "RightShoulder", "RightForeArm": "RightArm", "RightHand": "RightForeArm",
    "RightHandThumbEnd": "RightHand", "RightHandMiddleEnd": "RightHand",
    "LeftLeg": "Hips", "LeftShin": "LeftLeg", "LeftFoot": "LeftShin", "LeftToeBase": "LeftFoot",
    "RightLeg": "Hips", "RightShin": "RightLeg", "RightFoot": "RightShin", "RightToeBase": "RightFoot",
}
SOMA30_NAMES = list(SOMA30_PARENTS)  # ARDY somaskel30 的关节顺序

SOMA_TO_SMPLX = {
    "Hips": "pelvis", "Spine1": "spine1", "Spine2": "spine2", "Chest": "spine3", "Neck1": "neck", "Head": "head",
    "LeftShoulder": "left_collar", "LeftArm": "left_shoulder", "LeftForeArm": "left_elbow", "LeftHand": "left_wrist",
    "RightShoulder": "right_collar", "RightArm": "right_shoulder", "RightForeArm": "right_elbow", "RightHand": "right_wrist",
    "LeftLeg": "left_hip", "LeftShin": "left_knee", "LeftFoot": "left_ankle", "LeftToeBase": "left_foot",
    "RightLeg": "right_hip", "RightShin": "right_knee", "RightFoot": "right_ankle", "RightToeBase": "right_foot",
}


def kept_parents() -> dict[str, str | None]:
    """保留关节（SMPL-X 名）→ 最近的保留祖先；键顺序保证父节点在前。"""
    out: dict[str, str | None] = {}
    for soma in SOMA30_NAMES:
        if soma not in SOMA_TO_SMPLX:
            continue
        p = SOMA30_PARENTS[soma]
        while p is not None and p not in SOMA_TO_SMPLX:
            p = SOMA30_PARENTS[p]
        out[SOMA_TO_SMPLX[soma]] = None if p is None else SOMA_TO_SMPLX[p]
    return out


def soma_rest_joints() -> dict[str, np.ndarray]:
    """保留关节的静止位置（SMPL-X 名，Q1 世界朝向：面朝 +x、z 朝上）。"""
    d = np.load(SOMA_REST)
    names = [str(n) for n in d["names"]]
    return {SOMA_TO_SMPLX[n]: R_FACE.apply(d["joints"][i]) for i, n in enumerate(names) if n in SOMA_TO_SMPLX}


def extract_from_ardy(ardy_root: Path) -> None:
    import torch

    j = torch.load(ardy_root / "ardy" / "assets" / "skeletons" / "somaskel30" / "joints.p").squeeze().numpy()
    assert j.shape == (len(SOMA30_NAMES), 3), j.shape
    np.savez(SOMA_REST, names=np.array(SOMA30_NAMES), joints=j.astype(np.float64))
    print("wrote", SOMA_REST)


def main() -> None:
    from q1infra.retarget.gmr_q1 import Q1_MJCF

    p = argparse.ArgumentParser(description="生成 SOMA → Q1 的 GMR IK 配置")
    p.add_argument("--arm-twist-deg", type=float, default=ARM_TWIST_DEG, help="上臂绕自身轴的扭转（左右镜像）")
    p.add_argument("--from-ardy", type=Path, default=None, help="ARDY 仓库根目录：重新提取 SOMA 静止关节点")
    a = p.parse_args()
    if a.from_ardy is not None:
        extract_from_ardy(a.from_ardy)
    cfg = make_config(Q1_MJCF, None, a.arm_twist_deg, human=soma_rest_joints())
    cfg["arm_twist_deg"] = a.arm_twist_deg
    SOMA_CONFIG.write_text(json.dumps(cfg, indent=4, ensure_ascii=False) + "\n")
    print("wrote", SOMA_CONFIG)


if __name__ == "__main__":
    main()
