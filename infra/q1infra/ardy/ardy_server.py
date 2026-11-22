"""ARDY 实时动作生成服务（GPU 机器常驻）：自回归扩散逐窗生成 SOMA 人体动作，服务端直接重定向成 Q1 qpos。

    ARDY_ROOT=<ARDY 仓库根目录> bash infra/q1infra/ardy/run_server.sh [--port 8771] [--compile]

客户端（apps/ardy_live）按自己的播放进度拉取：每次 /step 带上正在播放的帧号 played 和要保留的提前量 lead，
服务端保留已生成序列的 [0, played + lead]，以它末尾 HISTORY 帧为历史生成接下来 HORIZON 帧（SOMA 模型 2 s），
覆盖掉其后未播放的部分，再流式重定向（q1infra.retarget.stream）返回 Q1 qpos。描述 / 速度命令随请求下发，
从 played + lead + 1 帧起生效（提前量由客户端按实测延迟给）。

GET  /health   → 模型、GPU、帧率、窗口长度、显存、会话数
POST /session  → {"id"}：新会话（之前的帧全部丢弃，机器人从原点、朝 +x 开始）
POST /step     → 请求 JSON：
        id            会话
        played        客户端正在播放的帧号（源帧率；会话第一步忽略）
        lead          保留的提前量（帧），默认 6
        text          动作描述（变了才重新编码，有缓存）
        vel           速度命令 [vx, vy, wz]（Q1 尺度，m/s、rad/s，机器人航向系）；不给 = 只按描述生成
        cfg           [文本, 约束] 引导权重，默认 [2, 2]；steps 扩散步数，默认模型自带
        keys          关键帧约束（操作物体时用，见下）
        anchors       重定向侧的手部锚定（见下）
    返回 npz：start（这段第一帧的帧号）、qpos (N,29) Q1（根位置、wxyz、22 关节）、human (N,30,3) SOMA 关节（Q1 世界）、
        fps、total（会话总帧数）、gen_ms、retarget_ms、err_cm（JSON：各刚体平均跟踪误差；有关键帧 / 锚定时多几项，见下）
    出错时返回 JSON {"error": ...}（输入问题 400，其余 500）。

操作物体的两层约束，坐标都在 Q1 参考世界系（返回的 qpos 所在的系：米、弧度、z 朝上），帧号都是会话绝对帧号：

keys     [{frame, root: [x, y], yaw, root_z, left: [x, y, z], right: [x, y, z]}, …]   → ARDY 的生成条件
         那一帧骨盆的地面位置 root（必给）、朝向 yaw、高度 root_z、左右腕位置（都可省；给手时 yaw、root_z 必给）。
         根按根缩放换回人体尺度；腕按 hand_map.json 的仿射映射换回人体腕（在重定向数据上最小二乘标定，
         误差 2–5 cm）。落在已定稿部分（≤ played + lead）的关键帧忽略；生成窗口之后的作为未来约束（最远 10 s）。
anchors  {"abs": [{frame, left, right, w}, …], "sep": [{frame, sep, w}, …], "rel": [{frame, left, right, w}, …]}   → 重定向 IK 的腕目标
         三条分段线性轨迹（按 frame 排序，首尾之外不起作用）：abs = 左右掌心的位置，sep = 两掌心间距，
         rel = 左右掌心相对骨盆的位置（[前, 左, 离地高度]，骨盆航向系；抱着东西时用；可再带 left_elbow / right_elbow，
         整条轨迹要么都带要么都不带；
         再带 yaw 时"前、左"按这个固定朝向算、不跟骨盆的朝向——骨盆原地转体时手不跟着甩），w = 混合权重。
         语义见 q1infra/retarget/stream.py。ARDY 的条件只能做到"大致够到"，掌心落在物体上的精度靠这一层。

err_cm 多出的项：key_root / key_hand（生成的人体在关键帧上离约束多远，人体尺度）、anchor_err / anchor_pull。
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

INFRA = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(INFRA))

from q1infra.retarget.smplx_config import R_FACE  # noqa: E402
from q1infra.retarget.stream import StreamRetargeter  # noqa: E402

DEFAULT_MODEL = "ARDY-SOMA-RP-30FPS-Horizon60"
HISTORY_FRAMES = 4  # 与 ARDY 演示的默认值相同：短历史，换描述 / 命令后响应快
MAX_SESSIONS = 4
KEEP_S = 20.0  # 会话只留最近这么多秒的已生成序列（历史只用末尾几帧，速度命令只看最近 5 帧）
WAYPOINT_EVERY = 10  # 速度命令：每隔几帧放一个地面路径点（含朝向），与演示相同
VEL_RAMP_S = 1.0  # 速度命令：从当前速度线性过渡到目标的时间
VEL_FUTURE_S = 1.0  # 路径点比生成窗口多看这么远（作为未来约束）
HAND_MAP = Path(__file__).with_name("hand_map.json")
HAND_JOINTS = {"left": "LeftHand", "right": "RightHand"}


class BadRequest(Exception):
    pass


def _vec(x, n: int, what: str) -> np.ndarray:
    try:
        v = np.asarray(x, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        raise BadRequest(f"{what} 应为 {n} 个数") from None
    if v.shape != (n,) or not np.isfinite(v).all():
        raise BadRequest(f"{what} 应为 {n} 个数")
    return v


def parse_keys(raw) -> list[dict]:
    keys = []
    for k in raw or []:
        if not isinstance(k, dict) or "frame" not in k or "root" not in k:
            raise BadRequest("keys 的每一项要有 frame 和 root")
        key = {"frame": int(k["frame"]), "root": _vec(k["root"], 2, "keys.root")}
        for name in ("yaw", "root_z"):
            if k.get(name) is not None:
                key[name] = float(k[name])
        for side in HAND_JOINTS:
            if k.get(side) is not None:
                if "yaw" not in key or "root_z" not in key:
                    raise BadRequest("keys 里给手的位置时，yaw 和 root_z 也要给")
                key[side] = _vec(k[side], 3, f"keys.{side}")
        keys.append(key)
    return keys


def parse_anchors(raw) -> dict[str, list[dict]]:
    """→ {"abs": [...], "sep": [...], "rel": [...]}，各按 frame 排序。"""
    raw = raw or {}
    if not isinstance(raw, dict):
        raise BadRequest("anchors 应为 {abs: [...], sep: [...], rel: [...]}")
    out = {"abs": [], "sep": [], "rel": []}
    for kind in ("abs", "rel"):
        for a in raw.get(kind) or []:
            out[kind].append({"frame": int(a["frame"]), "w": float(a.get("w", 1.0)),
                              "left": _vec(a["left"], 3, f"anchors.{kind}.left"), "right": _vec(a["right"], 3, f"anchors.{kind}.right")})
            if kind == "rel" and a.get("left_elbow") is not None:
                out[kind][-1].update({s: _vec(a[s], 3, f"anchors.rel.{s}") for s in ("left_elbow", "right_elbow")})
            if kind == "rel" and a.get("yaw") is not None:
                out[kind][-1]["yaw"] = float(a["yaw"])
    if len({"left_elbow" in a for a in out["rel"]}) > 1 or len({"yaw" in a for a in out["rel"]}) > 1:
        raise BadRequest("anchors.rel 的肘、yaw 要么每个节点都给，要么都不给")
    for a in raw.get("sep") or []:
        out["sep"].append({"frame": int(a["frame"]), "w": float(a.get("w", 1.0)), "sep": float(a["sep"])})
    for track in out.values():
        track.sort(key=lambda a: a["frame"])
    return out


def _track_at(track: list[dict], t: int, fields: tuple[str, ...]) -> dict | None:
    """分段线性轨迹在第 t 帧的值；首尾之外为 None。"""
    if not track or t < track[0]["frame"] or t > track[-1]["frame"]:
        return None
    j = next(i for i, a in enumerate(track) if a["frame"] >= t)
    b = track[j]
    a = track[j - 1] if j > 0 and b["frame"] > t else b
    u = 0.0 if a is b else (t - a["frame"]) / (b["frame"] - a["frame"])
    return {f: (1 - u) * a[f] + u * b[f] for f in fields}


def anchors_for(anchors: dict[str, list[dict]], start: int, n: int) -> list[dict | None] | None:
    """绝对帧 start … start + n − 1 各自的锚定（给 StreamRetargeter.push）。"""
    if not any(anchors.values()):
        return None
    out = []
    for t in range(start, start + n):
        a = {}
        v = _track_at(anchors["sep"], t, ("w", "sep"))
        if v is not None and v["w"] > 0:
            a["sep"] = (float(np.clip(v["w"], 0.0, 1.0)), v["sep"])
        for kind in ("abs", "rel"):
            extra = tuple(s for s in ("left_elbow", "right_elbow", "yaw") if anchors[kind] and s in anchors[kind][0])
            v = _track_at(anchors[kind], t, ("w", "left", "right", *extra))
            if v is not None and v["w"] > 0:
                a[kind] = {**v, "w": float(np.clip(v["w"], 0.0, 1.0))}
        out.append(a or None)
    return out


class Session:
    """已生成序列只留最近 KEEP_S 秒（base = 留下的第一帧的帧号）；对外的帧号都是绝对帧号。"""

    def __init__(self, sid: str, fps: float, seed: int):
        self.id, self.seed, self.steps = sid, seed, 0
        self.keep = int(KEEP_S * fps)
        self.base = 0
        self.motion: torch.Tensor | None = None  # [1, T, D] 归一化特征（绝对坐标）
        self.root = np.zeros((0, 2))  # 每帧髋部地面位置 (x, z)（ARDY 坐标）
        self.heading = np.zeros(0)  # 每帧朝向角（ARDY：0 = 朝 +z；等于 Q1 世界偏航）
        self.retarget = StreamRetargeter(fps)
        self.lock = threading.Lock()

    @property
    def total(self) -> int:
        return self.base + (0 if self.motion is None else int(self.motion.shape[1]))

    def append(self, h_end: int, new: torch.Tensor, root: np.ndarray, heading: np.ndarray) -> None:
        """保留到绝对帧 h_end，接上新生成的帧，再裁掉 KEEP_S 秒以前的。"""
        k = h_end + 1 - self.base
        self.motion = new if self.motion is None else torch.cat([self.motion[:, :k], new], dim=1)
        self.root = np.concatenate([self.root[:k], root])
        self.heading = np.concatenate([self.heading[:k], heading])
        drop = self.motion.shape[1] - self.keep
        if drop > 0:
            self.motion, self.root, self.heading = self.motion[:, drop:], self.root[drop:], self.heading[drop:]
            self.base += drop


class Ardy:
    def __init__(self, model_name: str, ckpt_dir: Path, compile_: bool):
        from ardy.model.load_model import load_model, load_text_encoder

        t0 = time.time()
        self.device = "cuda"
        self.text_encoder = load_text_encoder(mode="local", device=self.device)
        self.model = load_model(model_name, device=self.device, text_encoder=self.text_encoder, checkpoints_dir=str(ckpt_dir))
        if compile_:
            self.model.compile_denoiser()
            self.model.warmup()
        self.name = model_name
        self.rep = self.model.motion_rep
        self.fps = float(self.rep.fps)
        self.nfpt = int(self.model.num_frames_per_token)
        self.horizon = int(self.model.gen_horizon_len)
        self.max_window = int(10 * self.fps) // self.nfpt * self.nfpt
        self.num_steps = int(self.model.diffusion.num_base_steps)
        sk = self.rep.skeleton
        self.hips = sk.hip_joint_idx  # [右, 左]
        self.root_idx = sk.root_idx
        self.gpu_lock = threading.Lock()
        self.text_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self.root_scale = StreamRetargeter(self.fps).scaler.root_scale
        self.load_hand_map()
        print(f"[ardy] {model_name} 加载完成 {time.time() - t0:.0f} s：{self.fps:.0f} fps，窗口 {self.horizon} 帧，"
              f"{self.num_steps} 步，根缩放 {self.root_scale:.3f}", flush=True)

    def load_hand_map(self) -> None:
        """Q1 腕 ↔ 人体腕的仿射映射（没有标定文件时退回按根缩放的均匀映射）及手关节在特征里的位置。"""
        if HAND_MAP.exists():
            m = json.loads(HAND_MAP.read_text())
            self.hand_A_inv, self.hand_b = np.linalg.inv(np.asarray(m["A"])), np.asarray(m["b"])
        else:
            self.hand_A_inv, self.hand_b = np.eye(3) / self.root_scale, np.zeros(3)
        self.hand_idx = {side: int(self.rep.skeleton.bone_index[j]) for side, j in HAND_JOINTS.items()}

    def health(self) -> dict:
        return {
            "model": self.name, "gpu": torch.cuda.get_device_name(0), "fps": self.fps, "horizon": self.horizon,
            "history": HISTORY_FRAMES, "steps": self.num_steps, "root_scale": self.root_scale,
            "mem_gb": round(torch.cuda.memory_allocated() / 1e9, 1), "sessions": len(self.sessions), "busy": self.gpu_lock.locked(),
        }

    def encode(self, text: str) -> torch.Tensor:
        if text not in self.text_cache:
            feat, _ = self.model._encode_text([text])
            self.text_cache[text] = feat
            while len(self.text_cache) > 64:
                self.text_cache.popitem(last=False)
        self.text_cache.move_to_end(text)
        return self.text_cache[text]

    def new_session(self, req: dict) -> dict:
        sid = uuid.uuid4().hex[:12]
        seed = int(req["seed"]) if req.get("seed") is not None else int(time.time()) % 100000
        self.sessions[sid] = Session(sid, self.fps, seed)
        while len(self.sessions) > MAX_SESSIONS:
            self.sessions.popitem(last=False)
        return {"id": sid, "fps": self.fps, "horizon": self.horizon, "root_scale": self.root_scale}

    # ------------------------------------------------------------------ 速度命令 → 地面路径点

    def velocity_constraints(self, s: Session, h_end: int, rel0: int, n_frames: int, vel) -> list:
        """从第 h_end 帧的髋部位置 / 朝向出发，按命令积分出未来路径（人体尺度），每 WAYPOINT_EVERY 帧一个带朝向的路径点。
        rel0 = 窗口第一帧的绝对帧号；返回 Root2DConstraintSet（帧号相对窗口）。"""
        from ardy.constraints import Root2DConstraintSet

        vx, vy, wz = (float(v) for v in vel)
        vx, vy = vx / self.root_scale, vy / self.root_scale
        dt = 1.0 / self.fps
        j = h_end - s.base
        k = min(5, j)
        p = s.root[j].copy()
        th = float(s.heading[j])
        if k > 0:
            v0 = (s.root[j] - s.root[j - k]) / (k * dt)
            w0 = float(np.angle(np.exp(1j * (s.heading[j] - s.heading[j - k])))) / (k * dt)
        else:
            v0, w0 = np.zeros(2), 0.0
        idx, pts, hds = [], [], []
        ramp = max(1, int(round(VEL_RAMP_S * self.fps)))
        for i in range(1, n_frames - (h_end - rel0)):
            a = min(1.0, i / ramp)
            w = (1 - a) * w0 + a * wz
            th += w * dt
            fwd, left = np.array([math.sin(th), math.cos(th)]), np.array([math.cos(th), -math.sin(th)])
            p = p + ((1 - a) * v0 + a * (vx * fwd + vy * left)) * dt
            if i % WAYPOINT_EVERY == 0:
                idx.append(h_end - rel0 + i)
                pts.append(p.copy())
                hds.append(th)
        if not idx:
            return []
        f = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=self.device)  # noqa: E731
        return [Root2DConstraintSet(self.rep.skeleton, torch.tensor(idx), f(pts), global_root_heading=f(hds))]

    # ------------------------------------------------------------------ 关键帧约束（Q1 参考世界系）→ ARDY 条件

    def key_targets(self, s: Session, key: dict) -> dict:
        """一个关键帧在 ARDY 坐标（x 左、y 上、z 前，人体尺度）下的目标：root (3,)（y 没给时为 nan）、yaw、各手 (3,)。"""
        sc, gs = self.root_scale, s.retarget.ground_shift or 0.0
        x, y = key["root"]
        root_h = np.array([x / sc, y / sc, (key["root_z"] - gs) / sc if "root_z" in key else np.nan])  # Q1 世界朝向、人体尺度
        out = {"root": root_h[[1, 2, 0]], "yaw": key.get("yaw")}
        if "yaw" in key:
            c, sn = math.cos(key["yaw"]), math.sin(key["yaw"])
            Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        for side, mirror in (("left", 1.0), ("right", -1.0)):
            if side not in key:
                continue
            d = Rz.T @ (key[side] - np.array([x, y, key["root_z"]]))  # Q1 腕相对骨盆，航向系
            d[1] *= mirror
            h = self.hand_A_inv @ (d - self.hand_b)
            h[1] *= mirror
            out[side] = (root_h + Rz @ h)[[1, 2, 0]]
        return out

    def key_conditions(self, s: Session, keys: list[dict], h_start: int, hist_len: int, obs: torch.Tensor, mask: torch.Tensor) -> list:
        """把落在窗口里（历史之后）的关键帧写进未归一化的 obs / mask [T, D]；返回 [(窗口内帧号, 目标)]。"""
        sl = self.rep.slice_dict
        r0, h0, j0 = sl["root_pos"].start, sl["global_root_heading"].start, sl["local_joints_positions"].start
        used = []
        for key in keys:
            t = key["frame"] - h_start
            if not hist_len <= t < obs.shape[0]:
                continue
            tg = self.key_targets(s, key)
            root = tg["root"]
            cols, vals = [r0, r0 + 2], [root[0], root[2]]
            if not np.isnan(root[1]):
                cols.append(r0 + 1)
                vals.append(root[1])
            if tg["yaw"] is not None:
                cols += [h0, h0 + 1]
                vals += [math.cos(tg["yaw"]), math.sin(tg["yaw"])]
            for side, j in self.hand_idx.items():
                if side in tg:  # 非根关节的位置相对"根的地面投影"存（x、z 相对，y 绝对），特征里不含根关节所以下标减 1
                    p = tg[side] - np.array([root[0], 0.0, root[2]])
                    cols += [j0 + 3 * (j - 1) + a for a in range(3)]
                    vals += list(p)
            obs[t, cols] = torch.tensor(vals, dtype=obs.dtype, device=obs.device)
            mask[t, cols] = 1.0
            used.append((t, tg))
        return used

    # ------------------------------------------------------------------ 一步自回归生成

    @torch.no_grad()
    def step(self, req: dict) -> dict:
        s = self.sessions.get(str(req.get("id")))
        if s is None:
            raise BadRequest("会话不存在（服务重启过或已过期），重新 /session")
        self.sessions.move_to_end(s.id)  # 超额时淘汰最久没用的，不是最早建的（几个客户端并行跑多回合时，长回合的会话不该被挤掉）
        text = " ".join(str(req.get("text") or "").split())
        if not text:
            raise BadRequest("text 为空")
        vel = req.get("vel")
        if vel is not None and len(vel) != 3:
            raise BadRequest("vel 应为 [vx, vy, wz]")
        cfg = req.get("cfg") or [2.0, 2.0]
        n_steps = int(req.get("steps") or self.num_steps)
        keys, anchors = parse_keys(req.get("keys")), parse_anchors(req.get("anchors"))
        used = []
        with s.lock, self.gpu_lock:
            t0 = time.perf_counter()
            T = s.total
            if T == 0:
                h_end, hist, hist_len, h_start = -1, None, 0, 0
            else:
                played = int(req.get("played", T - 1))
                lead = int(req.get("lead", 6))
                h_end = max(min(T - 1, played + lead), s.base + self.nfpt - 1)
                hist_len = min(h_end + 1 - s.base, HISTORY_FRAMES) // self.nfpt * self.nfpt
                h_start = h_end - hist_len + 1
                hist = s.motion[:, h_start - s.base:h_end + 1 - s.base]
            n_frames = hist_len + self.horizon
            mask = obs = None
            keys = [k for k in keys if k["frame"] > h_end] if T > 0 else []
            if (vel is not None or keys) and T > 0:
                want = n_frames + (VEL_FUTURE_S * self.fps if vel is not None else 0)
                want = max([want] + [k["frame"] - h_start + 1 for k in keys])  # 窗口之后的关键帧作为未来约束
                n_frames = min(self.max_window, int(math.ceil(want / self.nfpt)) * self.nfpt)
                cons = self.velocity_constraints(s, h_end, h_start, n_frames, vel) if vel is not None else []
                obs, mask = self.rep.create_conditions_from_constraints(cons, length=n_frames, to_normalize=False, device=self.device)
                used = self.key_conditions(s, keys, h_start, hist_len, obs, mask)
                if cons or used:
                    obs = self.rep.normalize(obs) * mask
                    obs, mask = obs[None], mask[None]
                    obs[:, :hist_len] = 0.0
                    mask[:, :hist_len] = 0.0
                else:
                    obs = mask = None
                    n_frames = hist_len + self.horizon
            torch.manual_seed(s.seed * 1000 + s.steps)
            feat = self.encode(text)
            samples = self.model.autoregressive_step(
                num_frames=n_frames, num_denoising_steps=n_steps, motion_mask=mask, observed_motion=obs,
                cfg_weight=(float(cfg[0]), float(cfg[1])), text_feat=feat,
                text_pad_mask=torch.ones(feat.shape[:2], device=self.device, dtype=torch.bool),
                init_history_sequence=hist,
                init_global_translation=None if hist is not None else torch.zeros(1, 3, device=self.device),
                init_first_heading_angle=None if hist is not None else torch.zeros(1, device=self.device),
            )
            out = self.rep.inverse(self.rep.unnormalize(samples), is_normalized=False)
            new = samples[:, hist_len:]
            pj = out["posed_joints"][0, hist_len:].float().cpu().numpy()
            gr = out["global_rot_mats"][0, hist_len:].float().cpu().numpy()
            d = pj[:, self.hips[0]] - pj[:, self.hips[1]]
            s.append(h_end, new, pj[:, self.root_idx][:, [0, 2]], np.arctan2(d[:, 2], -d[:, 0]))
            s.steps += 1
            torch.cuda.synchronize()
            t1 = time.perf_counter()
        qpos, err = s.retarget.push(h_end + 1, pj, gr, anchors_for(anchors, h_end + 1, len(pj)))
        t2 = time.perf_counter()
        # 生成的人体在关键帧上离约束多远（只看落在这次新生成部分里的关键帧；人体尺度）
        kr, kh = [], []
        for t, tg in used:
            j = t - hist_len
            if j < len(pj):
                kr.append(float(np.linalg.norm(pj[j, self.root_idx][[0, 2]] - tg["root"][[0, 2]])))
                kh += [float(np.linalg.norm(pj[j, self.hand_idx[side]] - tg[side])) for side in HAND_JOINTS if side in tg]
        if kr:
            err["key_root"] = float(np.mean(kr))
        if kh:
            err["key_hand"] = float(np.mean(kh))
        human = np.einsum("ij,tkj->tki", R_FACE.as_matrix(), pj)
        extra = "".join(f"，{name} {100 * err[name]:.1f} cm" for name in ("key_root", "key_hand", "anchor_err", "anchor_pull") if name in err)
        print(f"[ardy] {s.id} 第 {s.steps} 步：{h_end + 1}–{s.total - 1} 帧，{'速度 ' + str(vel) if vel else '文本'} "
              f"{text[:40]!r}，生成 {1e3 * (t1 - t0):.0f} ms，重定向 {1e3 * (t2 - t1):.0f} ms{extra}", flush=True)
        return {
            "start": np.int64(h_end + 1), "qpos": qpos.astype(np.float32), "human": human.astype(np.float32), "fps": np.float32(self.fps),
            "total": np.int64(s.total), "gen_ms": np.float32(1e3 * (t1 - t0)), "retarget_ms": np.float32(1e3 * (t2 - t1)),
            "err_cm": json.dumps({k: round(v * 100, 1) for k, v in err.items()}),
        }


def make_handler(ar: Ardy):
    class Handler(BaseHTTPRequestHandler):
        server_version = "ArdyQ1/1.0"
        protocol_version = "HTTP/1.1"  # keep-alive：每 2 s 一次请求，省掉建连

        def log_message(self, fmt, *args):
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", code)

        def do_GET(self):
            if self.path == "/health":
                return self._json(ar.health())
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
                if self.path == "/session":
                    return self._json(ar.new_session(req))
                if self.path != "/step":
                    return self._json({"error": "not found"}, 404)
                res = ar.step(req)
            except (BadRequest, json.JSONDecodeError, ValueError) as e:
                return self._json({"error": str(e)}, 400)
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                return self._json({"error": f"{type(e).__name__}: {e}"}, 500)
            buf = io.BytesIO()
            np.savez(buf, **res)
            self._send(buf.getvalue(), "application/octet-stream")

    return Handler


def main() -> None:
    p = argparse.ArgumentParser(description="ARDY 实时动作生成服务（输出 Q1 qpos）")
    p.add_argument("--host", default="127.0.0.1", help="默认只听本机，客户端经 ssh -L 转发访问")
    p.add_argument("--port", type=int, default=8771)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--ckpt-dir", type=Path, default=None, help="ARDY 权重目录，默认 $ARDY_CKPT/models")
    p.add_argument("--compile", action="store_true", help="torch.compile 去噪网络（首次加载多花几分钟）")
    a = p.parse_args()
    if a.ckpt_dir is None:
        if not os.environ.get("ARDY_CKPT"):
            p.error("给 --ckpt-dir，或设置 $ARDY_CKPT（run_server.sh 会设）")
        a.ckpt_dir = Path(os.environ["ARDY_CKPT"]) / "models"
    ar = Ardy(a.model, a.ckpt_dir, a.compile)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(ar))
    srv.daemon_threads = True
    print(f"[ardy] 监听 http://{a.host}:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
