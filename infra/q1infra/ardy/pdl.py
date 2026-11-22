"""ModelScope 大文件并发分段下载（断点续传、分段重试、下完核对 sha256）：

    python pdl.py <model_id> <文件名> <本地目录> [--workers 16]

ModelScope 单连接只有 2–5 MB/s，官方 CLI 的分块并发遇到超时会整体放弃；这里每段独立重试。
已有的 <文件>.incomplete（官方 CLI 顺序写的前缀）直接沿用。文件大小与 sha256 取自 ModelScope 的文件列表 API。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path

API = "https://www.modelscope.cn/api/v1/models/{model}/repo/files?Revision=master&Recursive=true"
URL = "https://www.modelscope.cn/models/{model}/resolve/master/{name}"
CHUNK = 1 << 20


def meta(model: str, name: str) -> tuple[int, str]:
    with urllib.request.urlopen(API.format(model=model), timeout=60) as r:
        files = json.loads(r.read())["Data"]["Files"]
    f = next(f for f in files if f["Path"] == name or f["Name"] == name)
    return int(f["Size"]), f["Sha256"]


def fetch(url: str, part: Path, a: int, b: int, done: list, i: int) -> None:
    """[a, b) 写进 part，断了从 part 现有长度续上。"""
    while True:
        have = part.stat().st_size if part.exists() else 0
        if a + have >= b:
            return
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a + have}-{b - 1}"})
            with urllib.request.urlopen(req, timeout=30) as r, part.open("ab") as f:
                while chunk := r.read(CHUNK):
                    f.write(chunk)
                    done[i] += len(chunk)
        except Exception as e:  # noqa: BLE001
            print(f"[pdl] 段 {i} 重试（{type(e).__name__}: {e}）", flush=True)
            time.sleep(2)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("name")
    p.add_argument("dir", type=Path)
    p.add_argument("--workers", type=int, default=16)
    a = p.parse_args()
    size, sha = meta(a.model, a.name)
    out = a.dir / a.name
    if out.exists() and out.stat().st_size == size:
        print(f"[pdl] {a.name} 已存在", flush=True)
        return
    prefix = a.dir / f"{a.name}.incomplete"
    base = min(prefix.stat().st_size, size) if prefix.exists() else 0
    seg = -(-(size - base) // a.workers)
    parts = [(a.dir / f"{a.name}.pdl{i}", base + i * seg, min(size, base + (i + 1) * seg)) for i in range(a.workers)]
    url = URL.format(model=a.model, name=a.name)
    done = [0] * len(parts)
    ths = [threading.Thread(target=fetch, args=(url, pt, s, e, done, i), daemon=True) for i, (pt, s, e) in enumerate(parts) if e > s]
    t0 = time.time()
    for t in ths:
        t.start()
    while any(t.is_alive() for t in ths):
        time.sleep(10)
        got = base + sum(pt.stat().st_size for pt, _, _ in parts if pt.exists())
        print(f"[pdl] {a.name} {got / 1e9:.2f} / {size / 1e9:.2f} GB，{sum(done) / (time.time() - t0) / 1e6:.1f} MB/s", flush=True)
    tmp = a.dir / f"{a.name}.pdl"
    h = hashlib.sha256()
    with tmp.open("wb") as f:
        for src in ([prefix] if base else []) + [pt for pt, s, e in parts if e > s]:
            with src.open("rb") as g:
                if src == prefix:
                    remaining = base
                    while remaining:
                        chunk = g.read(min(CHUNK * 64, remaining))
                        remaining -= len(chunk)
                        f.write(chunk)
                        h.update(chunk)
                else:
                    while chunk := g.read(CHUNK * 64):
                        f.write(chunk)
                        h.update(chunk)
    if h.hexdigest() != sha or tmp.stat().st_size != size:
        sys.exit(f"[pdl] {a.name} sha256 / 大小不对（{tmp.stat().st_size} B），删掉 *.pdl* 重下")
    os.replace(tmp, out)
    for pt, _, _ in parts:
        pt.unlink(missing_ok=True)
    prefix.unlink(missing_ok=True)
    for stale in a.dir.glob(f"{a.name}_*_*"):  # 官方 CLI 分块并发留下的残片
        stale.unlink()
    print(f"[pdl] {a.name} 完成，sha256 一致，{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
