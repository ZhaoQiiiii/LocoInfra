"""ARDY 生成服务（infra/q1infra/ardy/ardy_server.py）的客户端：长连接 HTTP，/session、/step、/health。"""

from __future__ import annotations

import http.client
import io
import json
import threading
import time
import urllib.parse

import numpy as np


class ServiceError(Exception):
    pass


class ArdyClient:
    def __init__(self, url: str, timeout: float = 30.0):
        u = urllib.parse.urlparse(url if "://" in url else f"http://{url}")
        self.url, self.host, self.port, self.timeout = url.rstrip("/"), u.hostname, u.port or 80, timeout
        self.conn: http.client.HTTPConnection | None = None
        self.lock = threading.Lock()  # 一条长连接，后台请求线程和重开会话可能同时用

    def _request(self, method: str, path: str, body: dict | None = None) -> tuple[bytes, str]:
        with self.lock:
            return self._request_locked(method, path, body)

    def _request_locked(self, method: str, path: str, body: dict | None) -> tuple[bytes, str]:
        data = None if body is None else json.dumps(body).encode()
        for attempt in (0, 1):  # 长连接被服务端关掉时重连一次
            if self.conn is None:
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
            try:
                self.conn.request(method, path, body=data, headers={"Content-Type": "application/json"} if data else {})
                r = self.conn.getresponse()
                payload, ctype = r.read(), r.getheader("Content-Type", "")
            except (http.client.HTTPException, OSError) as e:
                self.conn.close()
                self.conn = None
                if attempt:
                    raise ServiceError(f"连不上 ARDY 服务 {self.url}（{e}）：在 GPU 机器上启动 run_server.sh，"
                                       "本机用 ssh -N -L 8771:127.0.0.1:8771 <GPU 主机> 转发") from e
                continue
            if r.status != 200:
                try:
                    msg = json.loads(payload).get("error", "")
                except ValueError:
                    msg = payload[:200].decode(errors="replace")
                raise ServiceError(f"ARDY 服务出错（HTTP {r.status}）：{msg}")
            return payload, ctype
        raise AssertionError

    def health(self) -> dict:
        return json.loads(self._request("GET", "/health")[0])

    def new_session(self, seed: int | None = None) -> dict:
        return json.loads(self._request("POST", "/session", {"seed": seed})[0])

    def step(self, sid: str, played: int, lead: int, text: str, vel=None, cfg=None, keys=None, anchors=None) -> dict:
        """keys / anchors：操作物体时的关键帧约束与手部锚定（Q1 参考世界系，格式见 ardy_server.py）；实时网页不用。"""
        t0 = time.perf_counter()
        req = {"id": sid, "played": int(played), "lead": int(lead), "text": text}
        if vel is not None:
            req["vel"] = [float(v) for v in vel]
        if cfg is not None:
            req["cfg"] = [float(c) for c in cfg]
        if keys:
            req["keys"] = keys
        if anchors:
            req["anchors"] = anchors
        payload, _ = self._request("POST", "/step", req)
        d = np.load(io.BytesIO(payload))
        out = {k: d[k] for k in d.files}
        for k in ("start", "total"):
            out[k] = int(out[k])
        for k in ("fps", "gen_ms", "retarget_ms"):
            out[k] = float(out[k])
        out["err_cm"] = json.loads(str(out["err_cm"]))
        out["rtt_ms"] = 1e3 * (time.perf_counter() - t0)
        return out
