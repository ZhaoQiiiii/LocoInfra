"""流式参考：服务端推来的 Q1 qpos（源帧率，按段覆盖）→ 50 Hz 的 E_ref 参考输入，与 BodyRef 同一套特征和对齐。

离线流程（convert_qpos_to_npz → motion.npz → BodyRef）在整段上插值、求速度；这里按绝对时间增量地做同样的事：
50 Hz 第 i 帧取源时间 i / 50 s 处的 qpos（位置、关节线性插值，根朝向 slerp），关节角速度、根线速度用 50 Hz 网格上的
中心差分（np.gradient），根角速度用前后两帧四元数的 SO(3) 中心差分（世界系），躯干朝向由正运动学得到。
某段源帧被覆盖后，用到这些源帧的 50 Hz 帧全部重算。
"""

from __future__ import annotations

import math

import mujoco
import numpy as np

from runtime.body_ref import quat_mul, quat_to_mat, yaw_quat
from runtime.package import Package

OUT_HZ = 50.0


def _slerp(q0: np.ndarray, q1: np.ndarray, w: np.ndarray) -> np.ndarray:
    dot = np.sum(q0 * q1, -1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    dot = np.abs(dot)
    th = np.arccos(np.clip(dot, -1.0, 1.0))
    s = np.sin(th)
    lin = dot > 0.9995
    w0 = np.where(lin, 1 - w, np.sin((1 - w) * th) / np.where(lin, 1.0, s))
    w1 = np.where(lin, w, np.sin(w * th) / np.where(lin, 1.0, s))
    q = w0 * q0 + w1 * q1
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _rotvec(q: np.ndarray) -> np.ndarray:
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1)
    ang = 2.0 * np.arctan2(s, q[..., 0])
    return v * np.where(s > 1e-9, ang / np.where(s > 1e-9, s, 1.0), 2.0)[..., None]


def _qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


class StreamRef:
    def __init__(self, pkg: Package, model: mujoco.MjModel, src_fps: float):
        """model：只含机器人的 MJCF（与参考同一关节顺序），用来算躯干朝向。"""
        spec = pkg.ref_spec
        self.K = int(spec["future_frames"])
        self.anchor = bool(spec.get("anchor_ori"))
        self.q0 = pkg.default_joint_pos
        self.src_fps = float(src_fps)
        self.model, self.data = model, mujoco.MjData(model)
        self.torso = model.body("torso_link").id
        self.src: list[np.ndarray] = []  # 源帧 qpos (29,)
        self.feat: list[np.ndarray] = []  # 50 Hz 参考特征（54 维）
        self.root_pos: list[np.ndarray] = []
        self.root_quat: list[np.ndarray] = []
        self.anchor_quat: list[np.ndarray] = []
        self.joint_pos: list[np.ndarray] = []
        self.root_lin_vel: list[np.ndarray] = []
        self.root_ang_vel_w: list[np.ndarray] = []
        self.joint_vel: list[np.ndarray] = []
        self.align = np.array([1.0, 0.0, 0.0, 0.0])

    # ------------------------------------------------------------------ 帧号换算
    def src_index(self, i: int) -> int:
        """50 Hz 第 i 帧所在的源帧号（向下取整）。"""
        return int(math.floor(i * self.src_fps / OUT_HZ + 1e-9))

    @property
    def T(self) -> int:
        """已算好的 50 Hz 帧数。"""
        return len(self.feat)

    def _computable(self) -> int:
        """能算的 50 Hz 帧数：第 i 帧的速度要用到 i + 1 帧，i + 1 帧插值要用到其后一个源帧。"""
        n = len(self.src)
        if n < 2:
            return 0
        last_t = (n - 1) / self.src_fps  # 最后一个源帧的时间
        return max(0, int(math.floor(last_t * OUT_HZ + 1e-9)))  # i + 1 ≤ floor(last_t * 50)

    # ------------------------------------------------------------------ 写入
    def push(self, start: int, qpos: np.ndarray) -> None:
        """源帧 [start, start + N) 写入 / 覆盖，重算受影响的 50 Hz 帧。"""
        if start > len(self.src):
            raise ValueError(f"源帧不连续：已有 {len(self.src)} 帧，新段从 {start} 开始")
        del self.src[start:]
        self.src += [np.asarray(q, dtype=np.float64) for q in qpos]
        # 第 i 帧依赖时间 (i - 1) / 50 … (i + 1) / 50 的源帧，最晚用到源帧 ceil((i + 1) * src / 50)
        first = max(0, int(math.floor((start - 1) * OUT_HZ / self.src_fps)) - 1)
        first = min(first, self.T)
        for lst in (self.feat, self.root_pos, self.root_quat, self.anchor_quat, self.joint_pos, self.root_lin_vel,
                    self.root_ang_vel_w, self.joint_vel):
            del lst[first:]
        end = self._computable()
        if end > first:
            self._compute(first, end)

    def _interp(self, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        src = np.asarray(self.src)
        f = np.clip(idx / OUT_HZ * self.src_fps, 0.0, len(src) - 1)
        i0 = np.floor(f).astype(int)
        i1 = np.minimum(i0 + 1, len(src) - 1)
        w = (f - i0)[:, None]
        pos = src[i0, :3] * (1 - w) + src[i1, :3] * w
        joints = src[i0, 7:] * (1 - w) + src[i1, 7:] * w
        quat = _slerp(src[i0, 3:7] / np.linalg.norm(src[i0, 3:7], axis=-1, keepdims=True),
                      src[i1, 3:7] / np.linalg.norm(src[i1, 3:7], axis=-1, keepdims=True), w)
        return pos, quat, joints

    def _compute(self, a: int, b: int) -> None:
        dt = 1.0 / OUT_HZ
        idx = np.arange(max(0, a - 1), b + 1, dtype=np.float64)  # 前后各多一帧做中心差分
        pos, quat, joints = self._interp(idx)
        off = a - int(idx[0])
        sl = slice(off, off + (b - a))

        def grad(x):
            g = np.gradient(x, dt, axis=0) if len(x) > 1 else np.zeros_like(x)
            return g[sl]

        lin, jv = grad(pos), grad(joints)
        qp, qn = np.concatenate([quat[:1], quat[:-1]]), np.concatenate([quat[1:], quat[-1:]])
        span = np.full(len(quat), 2.0)
        span[0] = span[-1] = 1.0
        ang = (_rotvec(_qmul(qn, qp * np.array([1.0, -1.0, -1.0, -1.0]))) / (span[:, None] * dt))[sl]
        pos, quat, joints = pos[sl], quat[sl], joints[sl]
        g = np.array([0.0, 0.0, -1.0])
        for k in range(b - a):
            self.data.qpos[:3], self.data.qpos[3:7], self.data.qpos[7:] = pos[k], quat[k], joints[k]
            mujoco.mj_kinematics(self.model, self.data)
            Rm = quat_to_mat(quat[k])
            yaw = math.atan2(Rm[1, 0], Rm[0, 0])
            c, s = math.cos(yaw), math.sin(yaw)
            lh = np.array([c * lin[k, 0] + s * lin[k, 1], -s * lin[k, 0] + c * lin[k, 1], lin[k, 2]])
            self.feat.append(np.concatenate([joints[k] - self.q0, jv[k], Rm.T @ g, Rm.T @ ang[k], lh, pos[k, 2:3]]).astype(np.float32))
            self.anchor_quat.append(self.data.xquat[self.torso].copy())
            self.root_pos.append(pos[k])
            self.root_quat.append(quat[k])
            self.joint_pos.append(joints[k])
            self.root_lin_vel.append(lin[k])
            self.root_ang_vel_w.append(ang[k])
            self.joint_vel.append(jv[k])

    # ------------------------------------------------------------------ 与 BodyRef 相同的接口
    def start(self, robot_torso_quat: np.ndarray, frame: int = 0) -> None:
        M = quat_to_mat(robot_torso_quat) @ quat_to_mat(self.anchor_quat[frame]).T
        self.align = yaw_quat(float(np.arctan2(M[1, 0] - M[0, 1], M[0, 0] + M[1, 1])))

    def goal(self, i: int, robot_torso_quat: np.ndarray) -> np.ndarray:
        idx = np.minimum(np.arange(i + 1, i + 1 + self.K), self.T - 1)
        g = np.concatenate([self.feat[j] for j in idx])
        if not self.anchor:
            return g
        Rr, Rf = quat_to_mat(robot_torso_quat), quat_to_mat(quat_mul(self.align, self.anchor_quat[idx[0]]))
        return np.concatenate([g, (Rr.T @ Rf)[:, :2].reshape(-1)]).astype(np.float32)
