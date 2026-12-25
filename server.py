"""Serve the kitchen on this computer only.   uv run server.py   then open http://127.0.0.1:8712"""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import anthropic

from arm import FPS, HELP, TROUBLES, Arm, still
from brain import BrainError, Robot
from kitchen import CABINETS, LANDMARKS, Kitchen

PORT = int(os.environ.get("PORT", 8712))
PAGE = Path(__file__).with_name("index.html")


class Game:
    """One kitchen, one robot, one person."""

    def __init__(self, make_robot=Robot):
        self.make_robot = make_robot
        self.lock = threading.Lock()
        self.reset()

    def reset(self, apple_in=None):
        self.kitchen = Kitchen(apple_in, arm=Arm(film=True))
        self.robot = self.make_robot(self.kitchen)
        # The person can see where the apple is. The robot is never sent this.
        return {"cabinets": CABINETS, "landmarks": LANDMARKS, "apple_in": self.kitchen.apple_in,
                "still": still(), "fps": FPS}

    def set_trouble(self, trouble):
        """Make the errand awkward, or put everything right. The robot is not told."""
        self.kitchen.arm.fix()
        self.kitchen.arm.trouble = {self.kitchen.apple_in: trouble}
        return {}

    def help(self, action):
        """The person lends a hand at the apple's cabinet. The robot is not told; they have to say so."""
        self.kitchen.arm.help(self.kitchen.apple_in, action)
        return {}

    def step(self, heard=None):
        step = self.robot.step(heard)
        return {**vars(step), "waiting": step.waiting, "opened": self.kitchen.opened}


def friendly(error: Exception) -> str:
    if isinstance(error, anthropic.AuthenticationError):
        return "Claude rejected the API key. Set a working ANTHROPIC_API_KEY and restart the server."
    if isinstance(error, anthropic.RateLimitError):
        return "Claude is rate limiting this key. Wait a minute and try again."
    if isinstance(error, anthropic.APIStatusError):
        return f"Claude returned an error: {error.message}"
    if isinstance(error, anthropic.APIConnectionError):
        return "Couldn't reach Claude. Check your internet connection and try again."
    if isinstance(error, BrainError):
        return str(error)
    # The SDK raises a plain error when it finds no credentials at all.
    return f"The robot couldn't think: {error}"


def make_handler(game: Game):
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
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            else:
                self.reply(404, {"error": "Not found"})

        def do_POST(self):
            # Requiring JSON stops other websites from posting here and spending the API key.
            if self.headers.get("Content-Type") != "application/json":
                return self.reply(415, {"error": "Send JSON"})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or "{}")
                with game.lock:
                    if self.path == "/reset":
                        apple_in = body.get("apple_in")
                        if apple_in is not None and apple_in not in CABINETS:
                            return self.reply(400, {"error": "No such cabinet"})
                        return self.reply(200, game.reset(apple_in))
                    if self.path == "/trouble":
                        if body.get("trouble") not in TROUBLES:
                            return self.reply(400, {"error": "No such trouble"})
                        return self.reply(200, game.set_trouble(body["trouble"]))
                    if self.path == "/help":
                        if body.get("action") not in HELP:
                            return self.reply(400, {"error": "No such help"})
                        return self.reply(200, game.help(body["action"]))
                    if self.path == "/step":
                        return self.reply(200, game.step(body.get("heard")))
                self.reply(404, {"error": "Not found"})
            except Exception as error:
                self.reply(502, {"error": friendly(error)})

        def log_message(self, *_):
            pass

    return Handler


def serve(game: Game, port=PORT):
    print(f"Kitchen ready at http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), make_handler(game)).serve_forever()


if __name__ == "__main__":
    serve(Game())
