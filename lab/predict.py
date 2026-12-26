"""Experiment 7: you against Claude, with the physics as referee.

uv run lab/predict.py                the quiz, at http://127.0.0.1:8715. Free: the page never calls Claude.
uv run lab/predict.py --show         prints exactly what Claude would be told. Free.
uv run lab/predict.py --ask-claude   PAID: collects Claude's guesses, once.

Your guesses, Claude's and the results are kept in lab/predict.json."""
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import grip

PORT, TRIES = 8715, 3
MODEL, PRICE_IN, PRICE_OUT, MAX_TOKENS = "claude-opus-5-6", 4.00, 20.00, 8000  # prices in dollars per million tokens
QUESTIONS = json.loads((HERE / "questions.json").read_text())
STATE, LOCK = HERE / "predict.json", threading.Lock()
GUESSES = ("carried", "dropped")

TASK = """A simulated robot arm, a Franka Panda with two fingers, picks an apple off a kitchen cabinet shelf, lifts it and carries it out. A physics simulator, MuJoCo, decides what happens. Each question gives three settings:
- weight: how heavy the apple is, in grams. A normal one is 150.
- skin: how grippy the apple's skin is, as a friction number. 0.05 is wet, 0.50 is a normal dry apple and 1.00 is rubbery.
- squeeze: how hard each of the two fingers squeezes, in newtons. The normal squeeze is 10.

The apple is a hard ball, so it can't bruise or be crushed. For each question, say whether the robot carries the apple out or drops it."""

NOTEBOOK = """These are earlier attempts by the same robot. "Most held" is the biggest load the fingers held up during that attempt.
{runs}"""

FIELDS = """Fill in the fields like this:
- answers: one for each question, in order, with the question's number, your guess, and one short everyday sentence on why.
- missing: the one thing you weren't told that would help you most, in one short sentence."""

SCHEMA = {
    "type": "object",
    "properties": {
        "answers": {"type": "array", "items": {
            "type": "object",
            "properties": {"question": {"type": "integer"}, "guess": {"type": "string", "enum": list(GUESSES)}, "why": {"type": "string"}},
            "required": ["question", "guess", "why"], "additionalProperties": False}},
        "missing": {"type": "string"},
    },
    "required": ["answers", "missing"],
    "additionalProperties": False,
}


def settings(q: dict) -> str:
    return f"weight {q['grams']:g} g, skin {q['friction']:.2f}, squeeze {q['squeeze']:g} N"


def prompt(who: str) -> str:
    """What Claude is told: the settings alone, or with the attempts you have already seen."""
    parts = [TASK]
    if who == "notebook":
        parts.append(NOTEBOOK.format(runs="\n".join(
            f"- {settings(n)}: {n['result']}. The apple weighed {n['weight']} N, most held {n['held']} N." for n in grip.notes())))
    parts.append("Questions:\n" + "\n".join(f"{i}. {settings(q)}" for i, q in enumerate(QUESTIONS, 1)))
    return "\n\n".join([*parts, FIELDS])


def load() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {"mine": None, "claude": {"settings": [], "notebook": []}, "results": []}


def save(state: dict):
    STATE.write_text(json.dumps(state, indent=1))


def ask(client, who: str) -> dict:
    """One go at the whole quiz. Costs money."""
    r = client.beta.messages.create(
        model=MODEL, max_tokens=MAX_TOKENS, messages=[{"role": "user", "content": prompt(who)}],
        output_config={"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default")
    usage = {"model": r.model, "in": r.usage.input_tokens, "out": r.usage.output_tokens}
    if r.stop_reason != "end_turn":
        return {**usage, "error": f"stopped early ({r.stop_reason})"}
    said = json.loads([b.text for b in r.content if b.type == "text"][-1])
    if [a["question"] for a in said["answers"]] != list(range(1, len(QUESTIONS) + 1)):
        return {**usage, "error": "did not answer every question once"}
    return {**usage, **said}


def ask_claude():
    """Fills in whichever goes are missing, so running it again never pays twice for the same go."""
    import anthropic
    state, client = load(), anthropic.Anthropic(timeout=300)
    todo = [who for who, goes in state["claude"].items() for _ in range(TRIES - len(goes))]
    spent = 0.0
    with ThreadPoolExecutor(6) as pool:
        for who, job in [(who, pool.submit(ask, client, who)) for who in todo]:
            try:
                go = job.result()
            except anthropic.APIError as e:
                print(f"{who}: failed ({type(e).__name__}: {e})")
                continue
            spent += (go["in"] * PRICE_IN + go["out"] * PRICE_OUT) / 1e6
            if "error" in go:
                print(f"{who}: {go['error']}")
                continue
            with LOCK:                               # reload, in case you locked in your guesses meanwhile
                state = load()
                state["claude"][who].append(go)
                save(state)
    print(f"{ {who: len(goes) for who, goes in state['claude'].items()} } goes saved, about ${spent:.2f}. The guesses stay hidden until the quiz is marked.")


def public(state: dict) -> dict:
    """What the page may see. Claude's guesses only appear for questions the physics has already marked."""
    done = len(state["results"])
    return {"questions": QUESTIONS, "mine": state["mine"], "results": state["results"],
            "ready": all(state["claude"].values()), "told": {who: prompt(who) for who in state["claude"]},
            "claude": {who: [{"answers": go["answers"][:done], "missing": go["missing"] if done == len(QUESTIONS) else None}
                             for go in goes] for who, goes in state["claude"].items()}}


class Handler(grip.Handler):
    def do_GET(self):
        if self.path == "/":
            self.reply(200, (HERE / "predict.html").read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/state":
            self.reply(200, public(load()))
        else:
            self.reply(404, {"error": "Not found"})

    def do_POST(self):
        if self.headers.get("Content-Type") != "application/json" or self.path not in ("/lock", "/mark"):
            return self.reply(404, {"error": "Not found"})
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            with LOCK:
                self.reply(*(self.lock(body) if self.path == "/lock" else self.mark()))
        except (KeyError, TypeError, ValueError):
            self.reply(400, {"error": "The page sent something the quiz could not read. Reload it and try again."})

    def lock(self, body):
        state, mine = load(), body["mine"]
        if state["mine"]:
            return 409, {"error": "Your guesses are already locked in."}
        if len(mine) != len(QUESTIONS) or any(g not in GUESSES for g in mine):
            return 400, {"error": "Answer every question first."}
        save({**state, "mine": mine})
        return 200, public(load())

    def mark(self):
        """Runs the next question for real and marks it."""
        state = load()
        i = len(state["results"])
        if not state["mine"] or not all(state["claude"].values()) or i == len(QUESTIONS):
            return 409, {"error": "Nothing to mark yet."}
        r = grip.attempt(**QUESTIONS[i])
        state["results"].append({k: r[k] for k in ("result", "weight", "held")})
        save(state)
        return 200, {**public(state), "film": r["film"], "fps": r["fps"]}


if __name__ == "__main__":
    if "--show" in sys.argv:
        for who in ("settings", "notebook"):
            print(f"===== {who} =====\n{prompt(who)}\n")
    elif "--ask-claude" in sys.argv:
        ask_claude()
    else:
        print(f"Quiz ready at http://127.0.0.1:{PORT}", flush=True)
        ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
