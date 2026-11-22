"""实时会话：GPU 上的 ARDY 流式生成参考 → 本地 E_ref 在 MuJoCo 里实时跟踪（50 Hz，CPU）。

控制循环（主线程，实时）每步：50 Hz 第 i 帧 → 源帧号 played；参考的剩余量不够（≤ 提前量 + REFILL_MARGIN）或命令
（描述 / 速度）变了，就在后台线程发一次 /step（played、lead、text、vel）；结果回来后从 start 帧起覆盖参考。
提前量 lead（源帧）按实测往返延迟取：lead ≥ (延迟 + LEAD_MARGIN_S) × 帧率 + E_ref 要看的未来帧，保证新段在机器人
播到 start 之前到达；新命令从 start 帧起生效，所以 lead 也是命令的响应延迟。

ARDY 一直在往下生成，每段都按当前描述：网页模式默认"一次性动作"，描述（站立以外）生效后 oneshot_s 秒自动换回
IDLE_TEXT，不然会一直按最后一条描述做下去；按住速度键期间不计时。

画面三栏：ARDY 生成的人体 | Q1 参考（运动学） | E_ref 物理仿真。摔倒判定与训练终止相同，摔倒后自动重开会话。
"""

from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import mujoco
import numpy as np

from apps.ardy_live.client import ArdyClient, ServiceError
from apps.ardy_live.stream_ref import StreamRef
from runtime import Package, Session
from runtime.body_ref import quat_to_mat
from runtime.selfcheck import HEIGHT_THR, TILT_THR

PROJECT = Path(__file__).resolve().parents[2]
Q1_MJCF = PROJECT / "q1" / "q1_v3" / "xml" / "q1_v3_collision.xml"
H, W = 480, 400  # 每栏
# 人体栏的相机与机器人栏一致（方位角 160°、俯角 12°）；人约是 Q1 的两倍高，距离按比例放大
AZIMUTH, ELEVATION, FOVY, DISTANCE = 160.0, -12.0, 45.0, 4.4
BG_TOP, BG_BOTTOM, GRID = (38, 44, 56), (18, 20, 26), (70, 78, 94)  # RGB
REFILL_MARGIN = 15  # 源帧：剩余 ≤ 提前量 + 这么多就补货；只影响请求频率，不影响命令延迟
LEAD_MARGIN_S = 0.25  # 换新描述那一步多一次文本编码（~0.1 s），服务器 CPU 上的重定向耗时也有 ±0.1 s 的波动
RESTART_AFTER_FALL_S = 2.0
IDLE_TEXT = "A person stands still."  # 带 "looks around" 时模型会转身、挪步
IDLE_VEL = (0.0, 0.0, 0.0)  # 站立描述且没有速度命令时，锁住地面位置和朝向，免得原地漂移转身
ONESHOT_S = 4.0
SOMA_PARENTS = [-1, 0, 1, 2, 3, 4, 5, 6, 6, 6, 3, 10, 11, 12, 13, 13, 3, 16, 17, 18, 19, 19, 0, 22, 23, 24, 0, 26, 27, 28]
SOMA_SIDE = ["c"] * 10 + ["l"] * 6 + ["r"] * 6 + ["l"] * 4 + ["r"] * 4
COLORS = {"l": (255, 156, 91), "r": (92, 135, 242), "c": (232, 224, 220)}  # BGR


def _camera(azimuth: float, elevation: float):
    az, el = np.radians(azimuth), np.radians(elevation)
    fwd = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross(fwd, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    return fwd, right, np.cross(right, fwd)


@dataclass
class Command:
    text: str
    vel: tuple[float, float, float] | None = None  # Q1 尺度，机器人航向系
    version: int = 0


@dataclass
class Stats:
    state: str = "starting"  # starting / running / fallen / error / paused
    error: str = ""
    t: float = 0.0
    steps: int = 0
    requests: int = 0
    late: int = 0  # 新段到达时机器人已经播过 start 帧
    starved: int = 0  # 参考用完（E_ref 看到的未来帧被截断）的控制步数
    falls: int = 0
    rtt_ms: float = 0.0
    gen_ms: float = 0.0
    retarget_ms: float = 0.0
    lead: int = 0
    ahead_s: float = 0.0
    joint_err: float = 0.0
    err_cm: dict = field(default_factory=dict)
    text: str = ""
    vel: list | None = None
    oneshot: bool = False
    oneshot_s: float = 0.0
    oneshot_left_s: float | None = None  # 当前描述还剩多久回到站立；None = 不会自动回
    server: dict = field(default_factory=dict)


class Live:
    def __init__(self, package: Path, url: str, text: str, seed: int | None = None, cfg=None, render: bool = True):
        self.pkg = Package.load(package)
        self.run = Session(self.pkg)
        self.client = ArdyClient(url)
        self.fk_model = mujoco.MjModel.from_xml_path(str(Q1_MJCF))
        self.seed, self.cfg = seed, cfg
        self.cmd = Command(text)
        self.cmd_lock = threading.Lock()
        self.stats = Stats(text=text)
        self.dt = self.pkg.control_dt
        self.K = int(self.pkg.ref_spec["future_frames"])
        self.paused = False
        self.reset_requested = True
        self.results: queue.Queue = queue.Queue()
        self.inflight = False
        self.render_on = render
        self.jpeg: bytes | None = None
        self.frame_cond = threading.Condition()
        self.frames: list[np.ndarray] = []  # 录像用（脚本模式）
        self.record = False
        # 一次性动作：描述（站立以外）执行 oneshot_s 秒后自动换回 IDLE_TEXT；按住速度键时计时不走
        self.oneshot, self.oneshot_s = False, ONESHOT_S
        self.text_t = time.perf_counter()
        if render:
            m = self.run.robot.model
            self.renderer = mujoco.Renderer(m, H, W)
            self.ghost = mujoco.MjData(m)
            self.cams = []
            for _ in range(2):
                c = mujoco.MjvCamera()
                c.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                c.trackbodyid = self.run.robot.pelvis
                c.distance, c.elevation, c.azimuth = 2.2, -12.0, 160.0
                self.cams.append(c)

    # ------------------------------------------------------------------ 命令（网页线程调用）
    def set_text(self, text: str) -> None:
        text = " ".join(text.split())
        if not text:
            return
        with self.cmd_lock:
            self.text_t = time.perf_counter()
            if text != self.cmd.text:
                self.cmd.text, self.cmd.version = text, self.cmd.version + 1

    def set_oneshot(self, on: bool, seconds: float | None = None) -> None:
        with self.cmd_lock:
            self.oneshot = on
            if seconds is not None:
                self.oneshot_s = float(seconds)
            self.text_t = time.perf_counter()

    def _oneshot_tick(self) -> None:
        """描述生效（提前量之后）再过 oneshot_s 秒，换回站立。"""
        st = self.stats
        st.oneshot, st.oneshot_s = self.oneshot, self.oneshot_s
        with self.cmd_lock:
            now = time.perf_counter()
            if self.cmd.vel is not None:
                self.text_t = now
            active = self.oneshot and self.cmd.text != IDLE_TEXT
            left = self.text_t + self.stats.lead / self.fps + self.oneshot_s - now if active else None
        st.oneshot_left_s = None if left is None else max(0.0, left)
        if left is not None and left <= 0:
            self.set_text(IDLE_TEXT)

    def set_vel(self, vel) -> None:
        v = None if vel is None else tuple(round(float(x), 3) for x in vel)
        with self.cmd_lock:
            if v != self.cmd.vel:
                self.cmd.vel, self.cmd.version = v, self.cmd.version + 1

    def restart(self) -> None:
        self.reset_requested = True

    # ------------------------------------------------------------------ 会话
    def _start(self) -> None:
        self.reset_requested = False
        self.stats.state = "starting"
        self.inflight = False
        self.sid = None
        while not self.results.empty():
            self.results.get_nowait()
        try:
            self.stats.server = self.client.health()
            s = self.client.new_session(self.seed)
            self.sid, self.fps = s["id"], float(s["fps"])
            with self.cmd_lock:
                cmd = Command(self.cmd.text, None, self.cmd.version)
            r = self.client.step(self.sid, 0, 0, cmd.text, None, self.cfg)
        except ServiceError as e:
            self.stats.state, self.stats.error = "error", str(e)
            return
        self.sent_version = cmd.version - 1 if self.cmd.vel is not None else cmd.version  # 速度命令在第二步起生效
        self.ref = StreamRef(self.pkg, self.fk_model, self.fps)
        self.ref.push(r["start"], r["qpos"])
        self.human = list(r["human"])
        self.human_z = float(np.percentile(r["human"][..., 2].min(1), 5)) - 0.04
        self.lat = r["rtt_ms"] / 1e3
        self._note(r)
        ref = self.ref
        self.run.robot.set_state(ref.root_pos[0], ref.root_quat[0], ref.joint_pos[0], ref.root_lin_vel[0], ref.root_ang_vel_w[0], ref.joint_vel[0])
        self.run.begin()
        ref.start(self.run.robot.torso_quat())
        self.i, self.fell_t = 0, None
        self.stats.state, self.stats.error = "running", ""

    def _lead(self) -> int:
        return int(math.ceil((self.lat + LEAD_MARGIN_S) * self.fps + (self.K + 1) * self.fps / 50.0))

    def _request(self, played: int, lead: int, cmd: Command) -> None:
        sid = self.sid

        def work():
            try:
                self.results.put((sid, self.client.step(sid, played, lead, cmd.text, cmd.vel, self.cfg)))
            except ServiceError as e:
                self.results.put((sid, e))

        self.inflight = True
        self.stats.requests += 1
        threading.Thread(target=work, daemon=True).start()

    def _note(self, r: dict) -> None:
        s = self.stats
        s.rtt_ms, s.gen_ms, s.retarget_ms, s.err_cm = r["rtt_ms"], r["gen_ms"], r["retarget_ms"], r["err_cm"]

    def _poll(self) -> None:
        """收结果、按需发请求。"""
        played = self.ref.src_index(self.i)
        while not self.results.empty():
            sid, r = self.results.get_nowait()
            if sid != self.sid:  # 重开会话前发出的请求，结果作废
                continue
            self.inflight = False
            if isinstance(r, Exception):
                self.stats.state, self.stats.error = "error", str(r)
                return
            if self.ref.src_index(self.i) >= r["start"]:
                self.stats.late += 1
            self.ref.push(r["start"], r["qpos"])
            del self.human[r["start"]:]
            self.human += list(r["human"])
            rtt = r["rtt_ms"] / 1e3
            self.lat = max(rtt, 0.8 * self.lat + 0.2 * rtt)
            self._note(r)
        with self.cmd_lock:
            vel = IDLE_VEL if self.cmd.vel is None and self.cmd.text == IDLE_TEXT else self.cmd.vel
            cmd = Command(self.cmd.text, vel, self.cmd.version)
        ahead = len(self.ref.src) - 1 - played
        lead = self._lead()
        self.stats.lead, self.stats.ahead_s = lead, ahead / self.fps
        self.stats.text, self.stats.vel = cmd.text, None if cmd.vel is None else list(cmd.vel)
        if not self.inflight and (ahead <= lead + REFILL_MARGIN or cmd.version != self.sent_version):
            self.sent_version = cmd.version
            self._request(played, lead, cmd)

    # ------------------------------------------------------------------ 控制循环
    def tick(self) -> None:
        if self.reset_requested:
            self._start()
        st = self.stats
        if st.state in ("error", "starting"):
            time.sleep(0.2)
            if st.state == "error":
                self.reset_requested = True
            return
        if self.paused:
            st.state = "paused"
            return
        if st.state == "paused":
            st.state = "running"
        self._oneshot_tick()
        self._poll()
        if st.state == "error":
            return
        ref, run, i = self.ref, self.run, self.i
        if i + 1 + self.K > ref.T:
            st.starved += 1
            if i + 2 > ref.T:  # 连下一帧都没有：原地等
                return
        run.apply(*run.model.act_ref(run.obs(), ref.goal(i, run.robot.torso_quat())))
        f = i + 1
        d = run.robot.data
        g = np.array([0.0, 0.0, -1.0])
        tilt = abs((quat_to_mat(ref.root_quat[f]).T @ g)[2] - (d.xmat[run.robot.pelvis].reshape(3, 3).T @ g)[2])
        dz = abs(run.robot.pelvis_height() - ref.root_pos[f][2])
        st.joint_err = 0.95 * st.joint_err + 0.05 * float(np.abs(d.qpos[run.robot.q_adr] - ref.joint_pos[f]).mean())
        if st.state == "running" and (dz > HEIGHT_THR or tilt > TILT_THR):
            st.state, st.falls, self.fell_t = "fallen", st.falls + 1, time.perf_counter()
        if st.state == "fallen" and time.perf_counter() - self.fell_t > RESTART_AFTER_FALL_S:
            self.reset_requested = True
        self.i, st.steps, st.t = f, st.steps + 1, f * self.dt

    def loop(self, stop: threading.Event | None = None, duration: float | None = None, on_tick=None) -> None:
        """实时循环；duration 给定时跑这么多仿真秒后返回（不计开始前的等待）。"""
        t_next = time.perf_counter()
        n = 0
        while stop is None or not stop.is_set():
            if on_tick is not None:
                on_tick(self)
            self.tick()
            if self.render_on and n % 2 == 0 and self.stats.state in ("running", "fallen", "paused"):
                self._render()
            n += 1
            if duration is not None and self.stats.t >= duration:
                return
            t_next += self.dt
            sleep = t_next - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            elif sleep < -0.5:
                t_next = time.perf_counter()

    # ------------------------------------------------------------------ 画面
    def _human_panel(self, p: np.ndarray) -> np.ndarray:
        fwd, right, up = _camera(AZIMUTH, ELEVATION)
        focal = (H / 2) / np.tan(np.radians(FOVY / 2))
        img = np.linspace(BG_TOP[::-1], BG_BOTTOM[::-1], H).astype(np.uint8)[:, None].repeat(W, 1).copy()
        p = p.copy()
        p[:, 2] -= self.human_z
        look = p[0].copy()

        def proj(x):
            dd = x - look
            z = dd @ fwd + DISTANCE
            return np.stack([W / 2 + focal * (dd @ right) / z, H / 2 - focal * (dd @ up) / z], -1), z

        cx, cy = np.floor(look[:2])
        for k in range(-6, 7):
            for a, b in (([cx + k, cy - 6, 0], [cx + k, cy + 6, 0]), ([cx - 6, cy + k, 0], [cx + 6, cy + k, 0])):
                uv, z = proj(np.linspace(a, b, 13))
                for j in range(12):
                    if z[j] > 0.3 and z[j + 1] > 0.3:
                        cv2.line(img, tuple(int(v) for v in uv[j]), tuple(int(v) for v in uv[j + 1]), GRID[::-1], 1, cv2.LINE_AA)
        uv, z = proj(p)
        for j in np.argsort(-z):
            if SOMA_PARENTS[j] >= 0:
                cv2.line(img, tuple(int(v) for v in uv[SOMA_PARENTS[j]]), tuple(int(v) for v in uv[j]), COLORS[SOMA_SIDE[j]], 5, cv2.LINE_AA)
        r = max(4, int(focal * 0.08 / z[6]))
        cv2.circle(img, tuple(int(v) for v in uv[6]), r, COLORS["c"], -1, cv2.LINE_AA)
        return img

    def _render(self) -> None:
        ref, run, f = self.ref, self.run, min(self.i, self.ref.T - 1)
        g, rb = self.ghost, run.robot
        g.qpos[rb.fq:rb.fq + 3], g.qpos[rb.fq + 3:rb.fq + 7], g.qpos[rb.q_adr] = ref.root_pos[f], ref.root_quat[f], ref.joint_pos[f]
        mujoco.mj_forward(rb.model, g)
        panels = []
        hf = min(ref.src_index(f), len(self.human) - 1)
        panels.append(self._human_panel(self.human[hf]))
        for data, cam in ((g, self.cams[0]), (rb.data, self.cams[1])):
            self.renderer.update_scene(data, cam)
            panels.append(np.ascontiguousarray(self.renderer.render()[..., ::-1]))
        img = np.concatenate(panels, axis=1)
        for k, label in enumerate(("ARDY human", "Q1 reference", "E_ref physics")):
            cv2.putText(img, label, (k * W + 10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 235, 235), 1, cv2.LINE_AA)
        st = self.stats
        line = st.text[:70] + (f"   vel {st.vel}" if st.vel else "")
        cv2.putText(img, line, (10, H - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 230, 120), 1, cv2.LINE_AA)
        if st.state == "fallen":
            cv2.putText(img, "FELL - restarting", (2 * W + 10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 60, 255), 2, cv2.LINE_AA)
        if self.record:
            self.frames.append(img[..., ::-1].copy())
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.frame_cond:
                self.jpeg = buf.tobytes()
                self.frame_cond.notify_all()
