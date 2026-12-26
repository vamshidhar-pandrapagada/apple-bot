"""Experiment 1: when does the robot drop the apple?   uv run lab/grip.py   then open http://127.0.0.1:8714

Runs the real pick-up simulation with your settings. Free: Claude is never called. Every run is kept in lab/notebook.json."""
import base64
import io
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import mujoco
import numpy as np
from PIL import Image

import door
from arm import LEVEL, scenery

PORT, FPS, SIZE = 8714, 15, (960, 640)
NOTEBOOK, LOCK = HERE / "notebook.json", threading.Lock()
LIMITS = {"grams": (50, 1500), "friction": (0.02, 1.0), "squeeze": (1, 60)}


class Closeup:
    """Films the hand from the moment it moves towards the cabinet."""

    def __init__(self):
        self.renderer, self.frames, self.view, self.start = None, [], mujoco.MjvCamera(), None
        self.view.azimuth, self.view.elevation, self.view.distance = 60, -16, 1.0

    def __call__(self, m, d):
        tip, up = door.tip_of(m, d), LEVEL["upper"]
        if self.start is None:
            if tip[0] < -0.42 or tip[1] > -0.06:     # still standing back, looking
                return
            self.start = d.time
        if (d.time - self.start) * FPS < len(self.frames):
            return
        if self.renderer is None:
            self.renderer = mujoco.Renderer(m, SIZE[1], SIZE[0])
            self.view.lookat[:] = 0.5 * tip + 0.5 * np.array([0.08, -0.2, up - 0.2])
        want = 0.5 * tip + 0.5 * np.array([0.08, -0.2, up - 0.2])
        self.view.lookat[:] += (want - self.view.lookat) / FPS / 0.6
        self.renderer.update_scene(d, self.view)
        out = io.BytesIO()
        Image.fromarray(self.renderer.render()).save(out, "JPEG", quality=85)
        self.frames.append(base64.b64encode(out.getvalue()).decode())

    def close(self):
        if self.renderer:
            self.renderer.close()


def notes() -> list:
    return json.loads(NOTEBOOK.read_text()) if NOTEBOOK.exists() else []


def attempt(grams: float, friction: float, squeeze: float) -> dict:
    """One real attempt at picking up the apple from an open cabinet."""
    usual, film = door.GENTLE, Closeup()
    door.GENTLE = squeeze
    try:
        r = door.attempt(door.Door(apple_mass=grams / 1000, apple_grip=friction, height=LEVEL["upper"]), frame=film,
                         scene=door.Scene(around=scenery(1)), ajar=90, then="fetch")
    finally:
        door.GENTLE = usual
        film.close()
    return {"result": "carried" if r.apple == "fetched" else "dropped", "weight": round(grams / 1000 * 9.81, 1),
            "held": round(r.load, 1), "film": film.frames, "fps": FPS}


def run(grams: float, friction: float, squeeze: float, guess: str) -> dict:
    """An attempt that goes in the notebook."""
    r = attempt(grams, friction, squeeze)
    note = {"grams": grams, "friction": friction, "squeeze": squeeze, "guess": guess, "result": r["result"],
            "weight": r["weight"], "held": r["held"], "at": time.strftime("%Y-%m-%d %H:%M")}
    NOTEBOOK.write_text(json.dumps(notes() + [note], indent=1))
    return {**note, "film": r["film"], "fps": r["fps"]}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, body, kind="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, (HERE / "grip.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/notes":
            self.reply(200, notes())
        else:
            self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if self.headers.get("Content-Type") != "application/json" or self.path != "/run":
            return self.reply(404, {"error": "Not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            settings = {k: float(body[k]) for k in LIMITS}
            if any(not low <= settings[k] <= high for k, (low, high) in LIMITS.items()) or body["guess"] not in ("carried", "dropped"):
                return self.reply(400, {"error": "Those settings are outside the sliders' range."})
            with LOCK:
                self.reply(200, run(**settings, guess=body["guess"]))
        except (KeyError, TypeError, ValueError):
            self.reply(400, {"error": "The page sent something the lab could not read. Reload it and try again."})

    def log_message(self, *_):
        pass


if __name__ == "__main__":
    print(f"Lab ready at http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
