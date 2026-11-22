"""Q1 实时动作生成：GPU 上的 ARDY 按文本 / 速度命令流式生成人体动作并重定向成 Q1 参考，
本地只发请求，用基础模型 E_ref 在 MuJoCo 里实时跟踪（CPU）。网页上改描述、用键盘给速度。

GPU 机器（部署见 docs/apps.md 与 infra/q1infra/ardy/setup_gpu.sh）：
    bash infra/q1infra/ardy/run_server.sh
本机：
    ssh -N -L 8771:127.0.0.1:8771 <GPU 主机> &      # 服务默认只听 GPU 机器本机
    infra/bin/q1py -m apps.ardy_live --package weights/dual_v3b     # 网页 http://localhost:8767
无界面脚本（测试 / 录像）："描述 [| vx vy wz] @ 秒" 用分号隔开：
    infra/bin/q1py -m apps.ardy_live --script 'A person walks forward. @ 6; A person walks forward. | 0.4 0 0.6 @ 5' --video out.mp4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT))

from apps.ardy_live.live import IDLE_TEXT, ONESHOT_S, Live  # noqa: E402

PRESETS = [
    {"label": "站立", "text": IDLE_TEXT},
    {"label": "向前走", "text": "A person walks forward casually."},
    {"label": "挥手", "text": "A person waves with the right hand."},
    {"label": "边走边挥手", "text": "A person walks forward while waving with the right hand."},
    {"label": "原地踏步", "text": "A person marches in place, swinging the arms."},
    {"label": "深蹲", "text": "A person does squats."},
    {"label": "开心地走", "text": "A happy person walks forward with a bounce in their step."},
    {"label": "疲惫地走", "text": "A tired person walks forward slowly."},
    {"label": "左右张望", "text": "A person stands and turns their head to look left and right."},
    {"label": "鼓掌", "text": "A person claps their hands."},
    {"label": "打太极", "text": "A person performs slow tai chi movements."},
    {"label": "跳舞", "text": "A person dances happily."},
]


def parse_script(s: str) -> list[tuple[str, tuple | None, float]]:
    segs = []
    for part in filter(None, (p.strip() for p in s.split(";"))):
        body, _, sec = part.rpartition("@")
        text, _, vel = body.partition("|")
        v = tuple(float(x) for x in vel.split()) if vel.strip() else None
        if v is not None and len(v) != 3:
            raise SystemExit(f"速度要三个数（vx vy wz）：{part!r}")
        segs.append((text.strip(), v, float(sec)))
    return segs


def run_script(live: Live, script: str, video: Path | None) -> None:
    segs = parse_script(script)
    bounds, t = [], 0.0
    for seg in segs:
        t += seg[2]
        bounds.append(t)
    live.set_text(segs[0][0])
    live.set_vel(segs[0][1])
    live.record = video is not None
    cur = {"k": 0, "log": []}
    snap = lambda: {"t": live.stats.t, "requests": live.stats.requests, "late": live.stats.late, "falls": live.stats.falls,  # noqa: E731
                    "starved": live.stats.starved}
    cur["s0"], errs, rtts = snap(), [], []

    def on_tick(lv: Live) -> None:
        st = lv.stats
        if st.state == "running":
            errs.append(st.joint_err)
            rtts.append(st.rtt_ms)
        k = cur["k"]
        if k < len(segs) - 1 and st.t >= bounds[k]:
            s1 = snap()
            row = {"segment": segs[k][0][:60], "vel": segs[k][1], **{x: s1[x] - cur["s0"][x] for x in ("requests", "late", "falls", "starved")},
                   "joint_err": round(sum(errs) / max(1, len(errs)), 4), "rtt_ms": round(sum(rtts) / max(1, len(rtts)))}
            print(json.dumps(row, ensure_ascii=False), flush=True)
            cur["log"].append(row)
            errs.clear()
            rtts.clear()
            cur["k"], cur["s0"] = k + 1, s1
            lv.set_text(segs[k + 1][0])
            lv.set_vel(segs[k + 1][1])

    live.loop(duration=bounds[-1], on_tick=on_tick)
    s1 = snap()
    k = cur["k"]
    print(json.dumps({"segment": segs[k][0][:60], "vel": segs[k][1], **{x: s1[x] - cur["s0"][x] for x in ("requests", "late", "falls", "starved")},
                      "joint_err": round(sum(errs) / max(1, len(errs)), 4), "rtt_ms": round(sum(rtts) / max(1, len(rtts)))}, ensure_ascii=False))
    st = live.stats
    print(f"[ardy_live] 结束：{st.t:.1f} s，请求 {st.requests}，迟到 {st.late}，断供 {st.starved} 步，摔倒 {st.falls}，"
          f"生成 {st.gen_ms:.0f} ms，往返 {st.rtt_ms:.0f} ms，提前量 {st.lead} 帧", flush=True)
    if video is not None and live.frames:
        import imageio

        video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(video, live.frames, fps=25, codec="libx264", quality=8, macro_block_size=16)
        print("video:", video)


def main() -> None:
    p = argparse.ArgumentParser(description="Q1 实时动作生成（ARDY 流式参考 + E_ref 跟踪）")
    p.add_argument("--package", type=Path, default=PROJECT / "weights" / "dual_v3b", help="统一权重包目录")
    p.add_argument("--url", default=os.environ.get("ARDY_URL", "http://127.0.0.1:8771"), help="ARDY 生成服务地址（也可用 $ARDY_URL）")
    p.add_argument("--host", default="127.0.0.1", help="网页监听地址；局域网访问用 0.0.0.0")
    p.add_argument("--port", type=int, default=8767)
    p.add_argument("--text", default=IDLE_TEXT, help="开始时的描述")
    p.add_argument("--keep", action="store_true", help="网页模式：一直按最后一条描述做（默认每条执行一段时间后回到站立）")
    p.add_argument("--oneshot-s", type=float, default=ONESHOT_S, help="网页模式：每条描述执行多少秒后回到站立")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--cfg", type=float, nargs=2, default=None, metavar=("TEXT", "CONSTRAINT"), help="引导权重，默认 2 2")
    p.add_argument("--script", default=None, help="无界面脚本：'描述 [| vx vy wz] @ 秒; …'")
    p.add_argument("--video", type=Path, default=None, help="脚本模式下录 mp4")
    a = p.parse_args()

    if not (a.package / "deploy.yaml").exists():
        sys.exit(f"{a.package} 不是权重包（缺 deploy.yaml）")
    live = Live(a.package, a.url, a.text, a.seed, a.cfg, render=a.script is None or a.video is not None)
    if a.script:
        run_script(live, a.script, a.video)
        return
    from apps.ardy_live.server import serve_background

    live.set_oneshot(not a.keep, a.oneshot_s)
    serve_background(live, a.host, a.port, PRESETS)
    shown = "localhost" if a.host in ("0.0.0.0", "127.0.0.1", "") else a.host
    print(f"[ardy_live] http://{shown}:{a.port}  权重包 {a.package}  ARDY {a.url}", flush=True)
    try:
        live.loop()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
