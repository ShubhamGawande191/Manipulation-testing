"""Loopback viewer with optional follower checks and supervised motion."""

import argparse
import base64
import json
import threading
import time
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2

from .assets import FILES


class Feed:
    """One reader per configured port, shared across tabs and released when idle."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.reader = None
        self.latest = None
        self.requested = 0

    def snapshot(self):
        with self.lock:
            self.requested = time.monotonic()
            if not self.path.exists():
                return None
            if not self.reader or not self.reader.is_alive():
                self.latest = None
                self.reader = threading.Thread(target=self.capture, daemon=True)
                self.reader.start()
            if self.latest:
                stamp, data = self.latest
                if self.requested - stamp < 1:
                    return data
        return None

    def capture(self):
        camera = cv2.VideoCapture(str(self.path), cv2.CAP_V4L2)
        try:
            camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            while time.monotonic() - self.requested < 3:
                ok, frame = camera.read()
                if not ok or frame.shape[:2] != (480, 640):
                    break
                ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    self.latest = time.monotonic(), jpeg.tobytes()
                time.sleep(0.06)
        finally:
            self.latest = None
            camera.release()


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path not in ("/simulate", "/find-cube", "/follower", "/transfer", "/teleop"):
            self.send_error(404)
            return
        host = f"127.0.0.1:{self.server.server_port}"
        if (
            self.headers.get("Host") != host
            or self.headers.get("Origin") != f"http://{host}"
            or self.headers.get("Content-Type") != "application/json"
        ):
            self.send_error(403)
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 1024:
                raise ValueError("Invalid request size.")
            command = json.loads(self.rfile.read(size))
            if not isinstance(command, dict):
                raise ValueError("Expected a JSON object.")
            if self.path in ("/follower", "/transfer"):
                panel = getattr(self.server, "panel", None)
                if panel is None:
                    raise RuntimeError("Follower disconnected. Start with --follower.")
                if self.path == "/transfer":
                    result = panel.cube_request(
                        command, self.server.feeds["/workspace.jpg"].snapshot
                    )
                else:
                    result = panel.request(command)
            elif self.path == "/teleop":
                teleop = getattr(self.server, "teleop", None)
                if teleop is None:
                    raise RuntimeError("Teleoperation is off. Start with --teleop.")
                result = teleop.command(command)
            elif self.path == "/find-cube":
                from .cube import locate

                jpeg = self.server.feeds["/workspace.jpg"].snapshot()
                if not jpeg:
                    raise ValueError("Waiting for workspace camera. Try again.")
                result = {"point": locate(jpeg), "jpeg": base64.b64encode(jpeg).decode()}
            else:
                from .twin import run

                result = run(command)
            status = 200
        except (TypeError, ValueError, OverflowError) as exc:
            result = {"error": str(exc)}
            status = 400
        except (RuntimeError, OSError, ConnectionError) as exc:
            status = 409
            result = {"error": str(exc)}
        except ImportError:
            status = 503
            result = {"error": "Simulation unavailable. Install the sim extra."}
        data = json.dumps(result).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        host = f"127.0.0.1:{self.server.server_port}"
        if self.headers.get("Host") != host or self.headers.get("Sec-Fetch-Site") in (
            "cross-site",
            "same-site",
        ):
            self.send_error(403)
            return
        self.path = self.path.split("?")[0]
        teleop = getattr(self.server, "teleop", None)
        if self.path == "/teleop":
            data = Path(__file__).with_name("teleop.html").read_bytes()
            if getattr(self.server, "live", False):
                data = data.replace(b"simulation only, no motor is connected", b"LIVE, TORQUE ON")
                data = data.replace(b"<body>", b'<body data-live="1">')
            mime = "text/html; charset=utf-8"
        elif self.path == "/teleop.json":
            data = json.dumps(teleop.history if teleop else []).encode()
            mime = "application/json"
        elif self.path in ("/teleop.jpg", "/teleop-wrist.jpg"):
            view = "wrist" if "wrist" in self.path else "workspace"
            data = teleop.frames.get(view) if teleop else None
            if getattr(self.server, "live", False):  # always the camera, also during a move
                data = self.server.feeds[f"/{view}.jpg"].snapshot()
            mime = "image/jpeg"
        elif self.path == "/":
            data = Path(__file__).with_name("index.html").read_bytes()
            if getattr(self.server, "live", False):
                data = (
                    data.replace("LOCAL · NO MOTION".encode(), b"LIVE / TORQUE ON")
                    .replace(b'id="mode">NO MOTION', b'id="mode">LIVE / TORQUE ON')
                    .replace(b'id="halt" hidden', b'id="halt"')
                    .replace(
                        b"This server cannot move the arm.",
                        b"Physical session enabled. Keep clear.",
                    )
                )
            if getattr(self.server, "cube_transfer", False):
                data = data.replace(
                    b"Read the six servos to check a single target.",
                    b"Use the workspace transfer controls above.",
                ).replace(b'id="refresh"', b'id="refresh" hidden')
            mime = "text/html; charset=utf-8"
        elif self.path in FILES and FILES[self.path].is_file():
            path = FILES[self.path]
            data = path.read_bytes()
            mime = {
                ".mjs": "text/javascript",
                ".js": "text/javascript",
                ".wasm": "application/wasm",
            }.get(path.suffix, "application/octet-stream")
        elif self.path in self.server.feeds:
            data = self.server.feeds[self.path].snapshot()
            mime = "image/jpeg"
        else:
            self.send_error(404)
            return
        self.send_response(200 if data else 204)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Length", str(len(data or b"")))
        self.end_headers()
        if data:
            self.wfile.write(data)

    def log_message(self, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument(
        "--follower", action="store_true", help="Allow encoder reads and dry-run joint commands"
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Supervised physical session starting with a raised tool",
    )
    parser.add_argument(
        "--cube-transfer", action="store_true", help="Scope --live to one cube transfer"
    )
    parser.add_argument(
        "--teleop",
        action="store_true",
        help="Drive step by step at /teleop, as a person or an agent. The twin, or with --live the "
        "arm of the supervised session",
    )
    parser.add_argument("--mpc", action="store_true", help="With --teleop: plan the moves (twin)")
    args = parser.parse_args()
    if args.mpc and (args.live or not args.teleop):
        parser.error("--mpc needs --teleop and works only in the twin")
    if args.cube_transfer and args.teleop:
        parser.error("Choose --cube-transfer or --teleop")
    if args.cube_transfer and not args.live:
        parser.error("--cube-transfer requires --live")
    from robot_manipulator.cameras import load_camera_config

    cameras = load_camera_config()
    with ExitStack() as stack:
        server = stack.enter_context(ThreadingHTTPServer(("127.0.0.1", args.port), Handler))
        server.live = args.live
        server.cube_transfer = args.cube_transfer
        if args.live:
            from .follower import supervised_session

            try:
                server.panel = stack.enter_context(supervised_session(transfer=args.cube_transfer))
            except RuntimeError as exc:
                parser.error(str(exc))
        elif args.follower:
            from .follower import Panel

            server.panel = Panel()
        server.feeds = {
            f"/{name}.jpg": Feed(cameras[name]["path"]) for name in ("workspace", "wrist")
        }
        if args.teleop:
            from .teleop import Teleop

            server.teleop = Teleop(
                panel=server.panel if args.live else None, feeds=server.feeds, mpc=args.mpc
            )
        page = "teleop" if args.teleop else ""
        print(f"Open http://127.0.0.1:{server.server_port}/{page}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
