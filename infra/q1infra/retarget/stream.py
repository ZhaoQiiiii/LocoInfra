"""流式重定向：ARDY / Kimodo 的 SOMA 30 关节输出（Y 朝上、+z 前）逐段 → Q1 qpos（源帧率）。

与离线 _retarget（gmr_q1.py）同一套缩放（HumanScaler）、IK（Q1Retargeting，着地脚放平）和贴地，区别：
- 按段推入，每段可以从任意已推入的帧号开始覆盖（自回归生成重新规划时，未播放的帧会被替换），
  IK 的热启动退回到覆盖点前一帧的解；
- 着地脚放平的局部地面 / 速度用"已推入的前 FLAT_CONTEXT_S + 本段"估计；
- 贴地平移在第一段上按"最低脚底点 5% 分位落到 z = 0"定一次，之后固定（不随段变化，避免高度跳变）；
- 不做骨盆下限抬高（要整段多轮重解）。

手部锚定（操作物体时用，push 的 anchors 参数）：人体动作只给出"大致怎么够"，掌心落在物体上的厘米级精度由 IK 保证。
每帧可带三种锚定，依次叠加 sep → abs → rel，各带混合权重 w ∈ [0, 1]（0 = 不改）：
- sep (w, d)：两掌心间距改成 d，中点和连线方向仍跟人体；
- abs {w, left, right}：掌心放到给定的世界坐标（Q1 参考系，含贴地平移；伸手去抓时用）；
- rel {w, left, right[, left_elbow, right_elbow][, yaw]}：掌心放到相对骨盆的位置 [前, 左, 离地高度]（骨盆航向系，按当前解的骨盆位姿换算；
  抱着物体时用——物体跟着身体走，不该钉在世界里）。abs 权重保持 1、rel 权重 0 → 1，就是从世界里的抓取位平滑过渡到抱持位。
  带肘时肘也放到给定位置、位置权重提到 ANCHOR_ELBOW_W（前臂的朝向由任务层定：Q1 没有腕，夹东西的是整根前臂）。
掌心 = *_wrist_yaw_link 系里的 PALM 点；IK 任务跟踪的是腕原点，按当前解的腕朝向换算，锚定帧解两遍让朝向收敛。
锚定期间腕的位置权重提到 ANCHOR_POS_W、肘的位置权重乘 ANCHOR_ELBOW（肘目标仍来自人体，会和改过的腕目标打架），
骨盆的位置权重提到 ANCHOR_PELVIS：手够不到时让手臂和躯干去够，不许把骨盆拖走（不保的话骨盆被拖偏 4–5 cm，
保住后 0.5 cm）；剩下够不到的部分留在 anchor_err 里。
"""

from __future__ import annotations

import json

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation as R

from q1infra.retarget.gmr_q1 import (
    IK_CONFIGS, Q1_MJCF, ROBOT_NAME, SIDES, SOLE_GEOM_PATTERN, HumanMotion, Q1Retargeting, _sole_bottom_z, build_scaler,
    flat_weights, register_q1,
)
from q1infra.retarget.smplx_config import R_FACE
from q1infra.retarget.soma_config import SOMA30_NAMES, SOMA_TO_SMPLX, kept_parents, soma_rest_joints

FLAT_CONTEXT_S = 0.5
KEEP_S = 20.0  # 只保留最近这么多秒的解（覆盖点总在末尾附近）
PALM = np.array([0.051, 0.0, 0.0])  # 掌心（掌部碰撞盒中心）在 *_wrist_yaw_link 系
WRISTS = ("left_wrist", "right_wrist")  # 人体腕（SMPL-X 名），对应 Q1 的 *_wrist_yaw_link
ELBOWS = ("left_elbow", "right_elbow")
ANCHOR_POS_W = 200.0
ANCHOR_ELBOW = 0.2
ANCHOR_ELBOW_W = 60.0
ANCHOR_PELVIS = 600.0


class StreamRetargeter:
    def __init__(self, fps: float, flat_feet: bool = True):
        register_q1()
        cfg = json.loads(IK_CONFIGS["soma"].read_text())
        self.fps, self.flat_feet = float(fps), flat_feet
        self.parents = kept_parents()
        self.scaler = build_scaler(cfg, HumanMotion([], self.parents, soma_rest_joints(), self.fps), mj.MjModel.from_xml_path(str(Q1_MJCF)))
        self.rt = Q1Retargeting(src_human="soma", tgt_robot=ROBOT_NAME, actual_human_height=None, verbose=False)
        m = self.rt.model
        self.sole_ids = [g for g in range(m.ngeom) if SOLE_GEOM_PATTERN.match(m.geom(g).name or "")]
        self.feet = [cfg["ik_match_table1"][f"{s}_ankle_roll_link"][0] for s in SIDES]
        self.tracked = {b: v[0] for t in ("ik_match_table1", "ik_match_table2") for b, v in cfg[t].items() if v[1] > 0}
        self.tracked_ids = {b: m.body(b).id for b in self.tracked}
        self.cols = [(SOMA30_NAMES.index(s), n) for s, n in SOMA_TO_SMPLX.items()]
        self.q0 = self.rt.configuration.q.copy()
        self.wrist_ids = [m.body(f"{s}_wrist_yaw_link").id for s in SIDES]
        self.pelvis_id = m.body("pelvis").id
        # 锚定时要临时改权重的任务：(任务, 原位置权重)
        tables = ((self.rt.human_body_to_task1, self.rt.ik_match_table1), (self.rt.human_body_to_task2, self.rt.ik_match_table2))
        base = lambda table, human: next(e[1] for e in table.values() if e[0] == human)  # noqa: E731
        self.wrist_tasks = [(tasks[h], base(table, h)) for tasks, table in tables for h in WRISTS if h in tasks]
        self.elbow_tasks = [(tasks[h], base(table, h)) for tasks, table in tables for h in ELBOWS if h in tasks]
        self.pelvis_tasks = [(tasks["pelvis"], base(table, "pelvis")) for tasks, table in tables if "pelvis" in tasks]
        self.reset()

    def reset(self) -> None:
        self.base = 0  # self.raw[0] 的绝对帧号
        self.scaled: list[dict] = []
        self.raw: list[np.ndarray] = []  # IK 解（未贴地）
        self.sole: list[float] = []
        self.ground_shift: float | None = None
        self.rt.configuration.update(self.q0)

    @property
    def end(self) -> int:
        """下一帧的绝对帧号。"""
        return self.base + len(self.raw)

    def frames(self, pos: np.ndarray, rot: np.ndarray) -> list[dict[str, list[np.ndarray]]]:
        """SOMA 30 关节 posed_joints (T,30,3)、global_rot_mats (T,30,3,3) → 每帧 {SMPL-X 关节名: [位置, wxyz]}（Q1 世界）。"""
        p = np.einsum("ij,tkj->tki", R_FACE.as_matrix(), pos)
        q = (R_FACE * R.from_matrix(rot.reshape(-1, 3, 3))).as_quat(scalar_first=True).reshape(len(rot), -1, 4)
        return [{n: [p[t, i], q[t, i]] for i, n in self.cols} for t in range(len(pos))]

    def _palms(self) -> np.ndarray:
        """当前 IK 解的两掌心位置 (2, 3)（未贴地）。"""
        d = self.rt.configuration.data
        return np.stack([d.xpos[b] + d.xmat[b].reshape(3, 3) @ PALM for b in self.wrist_ids])

    def _anchored(self, frame: dict, a: dict) -> tuple[dict, np.ndarray, float, float, float]:
        """按锚定改腕目标：返回（新帧, 掌心目标 (2,3), 最大权重, 掌心目标离"跟人体"的平均距离, 肘锚定的权重）。"""
        d = self.rt.configuration.data
        off = [d.xmat[b].reshape(3, 3) @ PALM for b in self.wrist_ids]  # 腕原点 → 掌心（世界系，按当前解的腕朝向）
        human = np.stack([np.asarray(frame[n][0]) + o for n, o in zip(WRISTS, off)])
        tgt, w_max, w_elbow, elbows = human.copy(), 0.0, 0.0, None
        if a.get("sep") is not None:
            w, dist = a["sep"]
            u = tgt[0] - tgt[1]
            u = u / max(float(np.linalg.norm(u)), 1e-6)
            mid = tgt.mean(0)
            tgt += w * (np.stack([mid + 0.5 * dist * u, mid - 0.5 * dist * u]) - tgt)
            w_max = max(w_max, w)
        if a.get("abs") is not None:
            w, left, right = (a["abs"][s] for s in ("w", "left", "right"))
            goal = np.stack([left, right]).astype(np.float64)
            goal[:, 2] -= self.ground_shift or 0.0
            tgt += w * (goal - tgt)
            w_max = max(w_max, w)
        if a.get("rel") is not None:
            r = a["rel"]
            w, left, right, elb = r["w"], r["left"], r["right"], [r[s] for s in ("left_elbow", "right_elbow") if s in r]
            p0, Rp = d.xpos[self.pelvis_id], d.xmat[self.pelvis_id].reshape(3, 3)
            # 航向：给了固定朝向就用它；否则取骨盆侧向轴的水平投影（弯腰前倾时前向轴的投影不可靠）
            yaw = r["yaw"] if "yaw" in r else np.arctan2(-Rp[0, 1], Rp[1, 1])
            c, s = np.cos(yaw), np.sin(yaw)
            world = lambda v: np.array([p0[0] + c * v[0] - s * v[1], p0[1] + s * v[0] + c * v[1], v[2] - (self.ground_shift or 0.0)])  # noqa: E731
            tgt += w * (np.stack([world(left), world(right)]) - tgt)
            w_max = max(w_max, w)
            if elb:
                w_elbow, elbows = w, [world(v) for v in elb]
        out = dict(frame)
        for n, o, t in zip(WRISTS, off, tgt):
            out[n] = [t - o, frame[n][1]]
        if elbows is not None:
            for n, e in zip(ELBOWS, elbows):
                out[n] = [np.asarray(frame[n][0]) + w_elbow * (e - np.asarray(frame[n][0])), frame[n][1]]
        return out, tgt, w_max, float(np.linalg.norm(tgt - human, axis=1).mean()), w_elbow

    def _solve(self, frame: dict, a: dict | None, stats: dict) -> np.ndarray:
        if not a:
            return self.rt.retarget(frame)
        for _ in range(2):  # 第二遍用第一遍解出的腕朝向重新换算掌心 → 腕
            f, tgt, w, pull, we = self._anchored(frame, a)
            for task, c in self.wrist_tasks:
                task.set_position_cost(c + w * (ANCHOR_POS_W - c))
            for task, c in self.elbow_tasks:  # 肘：没给目标时放松（人体的肘会和改过的腕打架），给了就跟紧
                task.set_position_cost(c * (1.0 - (w - we) * (1.0 - ANCHOR_ELBOW)) + we * (ANCHOR_ELBOW_W - c))
            for task, c in self.pelvis_tasks:
                task.set_position_cost(c + w * (max(ANCHOR_PELVIS, c) - c))
            q = self.rt.retarget(f)
        for task, c in self.wrist_tasks + self.elbow_tasks + self.pelvis_tasks:
            task.set_position_cost(c)
        if w > 0.5:
            stats["n"] += 1
            stats["pull"] += pull
            stats["err"] += float(np.linalg.norm(self._palms() - tgt, axis=1).mean())
        return q

    def push(self, start: int, pos: np.ndarray, rot: np.ndarray, anchors: list[dict | None] | None = None) -> tuple[np.ndarray, dict]:
        """从绝对帧号 start 起写入 / 覆盖一段，返回这一段的 Q1 qpos (T, nq)（已贴地）与各刚体的平均跟踪误差（m）。
        anchors：每帧一个手部锚定 {"sep": (w, d), "abs": {w, left, right}, "rel": {w, left, right, …}} 或 None（见文件头）；有锚定帧时误差里多两项：
        anchor_err（解出的掌心离锚定目标）、anchor_pull（锚定目标离人体动作给的掌心，即 IK 被拉偏了多少）。"""
        if not self.base <= start <= self.end:
            raise ValueError(f"start {start} 不在 [{self.base}, {self.end}] 内")
        i = start - self.base
        del self.scaled[i:], self.raw[i:], self.sole[i:]
        self.rt.configuration.update(self.raw[-1] if self.raw else self.q0)

        new = [self.scaler.scale_frame(f, self.parents) for f in self.frames(pos, rot)]
        if self.flat_feet:
            ctx = self.scaled[max(0, i - int(round(FLAT_CONTEXT_S * self.fps))):]
            flat = flat_weights(ctx + new, self.feet, self.fps)[len(ctx):]
        else:
            flat = [{} for _ in new]
        if anchors is None:
            anchors = [None] * len(new)
        data = self.rt.configuration.data
        err = {b: 0.0 for b in self.tracked}
        stats = {"n": 0, "pull": 0.0, "err": 0.0}
        for f, w, a in zip(new, flat, anchors):
            self.rt.flat = w
            self.raw.append(self._solve(f, a, stats))
            self.sole.append(_sole_bottom_z(self.rt.model, data, self.sole_ids))
            target = self.rt.scaled_human_data
            for b, h in self.tracked.items():
                err[b] += float(np.linalg.norm(data.xpos[self.tracked_ids[b]] - target[h][0])) / len(new)
        if stats["n"]:
            err["anchor_err"], err["anchor_pull"] = stats["err"] / stats["n"], stats["pull"] / stats["n"]
        self.scaled += new
        if self.ground_shift is None:
            self.ground_shift = -float(np.percentile(self.sole[i:], 5))
        out = np.array(self.raw[i:])
        out[:, 2] += self.ground_shift

        drop = len(self.raw) - int(KEEP_S * self.fps)
        if drop > 0:
            del self.scaled[:drop], self.raw[:drop], self.sole[:drop]
            self.base += drop
        return out, err
