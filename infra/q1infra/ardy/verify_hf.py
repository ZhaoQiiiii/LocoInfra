"""核对本地目录里的大文件与 Hugging Face 仓库公布的 sha256 一致（镜像副本防篡改 / 防下坏）：

    python verify_hf.py <org/repo> <本地目录>

只查 Hugging Face 用 LFS 存的文件（权重、tokenizer）；元数据从 $HF_ENDPOINT（默认 huggingface.co）的 API 取，体量很小。
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.request
from pathlib import Path


def main() -> None:
    repo, local = sys.argv[1], Path(sys.argv[2])
    ep = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    with urllib.request.urlopen(f"{ep}/api/models/{repo}/tree/main", timeout=60) as r:
        tree = json.loads(r.read())
    bad = []
    for f in tree:
        lfs = f.get("lfs")
        if not lfs:
            continue
        p = local / f["path"]
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        ok = h.hexdigest() == lfs["oid"]
        print(f"{'ok ' if ok else 'BAD'} {f['path']} {f['size']} B")
        if not ok:
            bad.append(f["path"])
    if bad:
        sys.exit(f"{repo}: sha256 不一致 {bad}")


if __name__ == "__main__":
    main()
