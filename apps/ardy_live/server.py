"""实时生成网页的 HTTP 服务（后台线程；控制循环在主线程）。

GET  /               页面
GET  /stream.mjpg    画面（MJPEG，约 25 帧/s）
GET  /api/state      状态 JSON（会话、延迟、提前量、缓冲、跟踪误差、服务端信息）
POST /api/text       {"text": ...}        换描述（从下一段起生效）
POST /api/vel        {"vel": [vx, vy, wz] | null}   速度命令（Q1 尺度、机器人航向系）；null = 只按描述
POST /api/oneshot    {"on": bool, "seconds": 1–30}  一次性动作：每条描述执行这么久后回到站立；关掉 = 一直按最后一条描述
POST /api/restart    重开会话（机器人回到参考首帧）
POST /api/pause      {"paused": bool}
"""

from __future__ import annotations

import json
import threading
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from apps.ardy_live.live import Live

INDEX = Path(__file__).with_name("index.html")
MAX_TEXT = 300


def make_handler(live: Live, presets: list[dict]):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, body: bytes, ctype: str, code: int = 200):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", code)

        def do_GET(self):
            if self.path == "/":
                return self._send(INDEX.read_bytes(), "text/html; charset=utf-8")
            if self.path == "/api/state":
                return self._json(asdict(live.stats) | {"paused": live.paused, "presets": presets})
            if self.path.startswith("/stream.mjpg"):
                return self._mjpeg()
            self._json({"error": "not found"}, 404)

        def _mjpeg(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            last = None
            try:
                while True:
                    with live.frame_cond:
                        live.frame_cond.wait_for(lambda: live.jpeg is not None and live.jpeg is not last, timeout=2.0)
                        jpg = live.jpeg
                    if jpg is None or jpg is last:
                        continue
                    last = jpg
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_POST(self):
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}")
            except ValueError:
                return self._json({"error": "请求不是 JSON"}, 400)
            if self.path == "/api/text":
                text = " ".join(str(body.get("text") or "").split())
                if not text:
                    return self._json({"error": "描述为空"}, 400)
                if len(text) > MAX_TEXT:
                    return self._json({"error": f"描述太长（{len(text)} 字符）"}, 400)
                live.set_text(text)
            elif self.path == "/api/vel":
                vel = body.get("vel")
                if vel is not None and (len(vel) != 3 or not all(isinstance(v, (int, float)) for v in vel)):
                    return self._json({"error": "vel 应为 [vx, vy, wz] 或 null"}, 400)
                live.set_vel(vel)
            elif self.path == "/api/oneshot":
                sec = body.get("seconds")
                if sec is not None and not (isinstance(sec, (int, float)) and 1.0 <= sec <= 30.0):
                    return self._json({"error": "seconds 应在 1–30 之间"}, 400)
                live.set_oneshot(bool(body.get("on")), sec)
            elif self.path == "/api/restart":
                live.restart()
            elif self.path == "/api/pause":
                live.paused = bool(body.get("paused"))
            else:
                return self._json({"error": "not found"}, 404)
            self._json({"ok": True})

    return Handler


def serve_background(live: Live, host: str, port: int, presets: list[dict]) -> ThreadingHTTPServer:
    srv = ThreadingHTTPServer((host, port), make_handler(live, presets))
    srv.daemon_threads = True
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
