"""不加载文本编码器的冒烟测试（文本嵌入全零 = 无条件生成）：测逐窗生成、速度约束、流式重定向和耗时。
Llama 基座还没下完时也能跑。GPU 机器上：

    cd <LocoInfra> && PYTHONPATH=$PWD/infra:$PWD/infra/.deps/GMR ARDY_CKPT=$ARDY_ROOT/ckpts \\
        $ARDY_ROOT/.venv/bin/python infra/q1infra/ardy/smoke_notext.py
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ardy_server  # noqa: E402
from ardy_server import DEFAULT_MODEL, Ardy  # noqa: E402


class NoText(Ardy):
    def __init__(self, ckpt_dir: Path):
        from ardy.model.load_model import load_model

        self.device = "cuda"
        self.model = load_model(DEFAULT_MODEL, device=self.device, text_encoder=False, checkpoints_dir=str(ckpt_dir))
        self.name, self.rep = DEFAULT_MODEL, self.model.motion_rep
        self.fps, self.nfpt, self.horizon = float(self.rep.fps), int(self.model.num_frames_per_token), int(self.model.gen_horizon_len)
        self.max_window = int(10 * self.fps) // self.nfpt * self.nfpt
        self.num_steps = int(self.model.diffusion.num_base_steps)
        sk = self.rep.skeleton
        self.hips, self.root_idx = sk.hip_joint_idx, sk.root_idx
        self.gpu_lock, self.text_cache, self.sessions = threading.Lock(), OrderedDict(), OrderedDict()
        self.root_scale = ardy_server.StreamRetargeter(self.fps).scaler.root_scale
        print("nfpt", self.nfpt, "horizon", self.horizon, "steps", self.num_steps, "root_scale", round(self.root_scale, 3),
              "llm_shape", self.model.denoiser.model.llm_shape)

    def encode(self, text):
        return torch.zeros(1, 1, 4096, device=self.device)


ar = NoText(Path(os.environ["ARDY_CKPT"]) / "models")
sid = ar.new_session({"seed": 0})["id"]
played, rows = 0, []
for k in range(8):
    vel = None if k < 3 else [0.4, 0.0, 0.5 if k >= 5 else 0.0]
    r = ar.step({"id": sid, "played": played, "lead": 12, "text": "x", "vel": vel})
    q = r["qpos"]
    rows.append((k, int(r["start"]), len(q), float(r["gen_ms"]), float(r["retarget_ms"])))
    played = int(r["start"]) + 40
s = ar.sessions[sid]
print("steps (k, start, n, gen ms, retarget ms):", rows)
d = np.diff(s.root, axis=0) * ar.fps
print("root speed (human) per 30 frames:", np.round(np.linalg.norm(d, axis=1)[::30], 2))
print("heading per 30 frames:", np.round(s.heading[::30], 2))
print("gpu mem GB", round(torch.cuda.max_memory_allocated() / 1e9, 2))
t0 = time.perf_counter()
for _ in range(5):
    ar.step({"id": sid, "played": s.total - 20, "lead": 12, "text": "x"})
print(f"mean step {1e3 * (time.perf_counter() - t0) / 5:.0f} ms (incl. retarget)")
