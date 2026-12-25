"""The robot's ask-or-act brain. Claude picks one action per step: ask, open or finish."""
import base64
import io
import json
from dataclasses import dataclass, field

import anthropic

from kitchen import CABINETS, Kitchen, layout

MODEL = "claude-opus-5-6"
MAX_STEPS_ALONE = 14  # enough to search all 12 cabinets without the person speaking

SYSTEM = f"""You are the mind of a home robot standing in a kitchen. A person asks you to fetch things. All the cabinet doors are closed, and you do not know what is behind any of them.

{layout()}

Each step, choose one action:
- ask: put one question to the person and wait for the answer.
- open: open one cabinet with your arm and, if the item is there, reach in and pick it up. You will be told what happened and, if the door opened, what is inside.
- finish: hand over the item you are holding, or stop because the person no longer wants it.

Rummaging through someone's cabinets is slow and intrusive, so open a cabinet only when what the person has told you points to exactly one. While it could mean several, ask the question that narrows them down fastest. If their description matches no cabinet, say what you see there instead and ask.

Take the person's words as broadly as they might mean them. "Near", "beside" or "by" a fixture covers both the upper and the lower cabinets next to its column, even when the fixture itself sits in only one row. Never drop a cabinet that fits without asking.

Cabinets are the only things you can open. You cannot look inside the fridge, stove or dishwasher, so use them only as landmarks and never suggest the item might be in one. If the person says it is, tell them you cannot open that.

If a cabinet does not hold the item, tell the person what was in it and ask again; the mistake may be theirs or yours. The exception is when the person does not know where the item is or tells you to look for it: then search one cabinet after another, likeliest first, without checking back each time.

Opening a door and picking something up are physical work, and either can fail. When that happens, that cabinet still fits. Tell the person in everyday words what went wrong and ask for the help that would fix it. Your fingers feel force, and that is your best clue to what went wrong. You always grip and pull as hard as you can, and on a clean handle your grip lasts to about 50 newtons. An ordinary door opens at about 10. So a handle that slides away at only a few newtons is slippery, and one that slides away near 50 is on a door that is stuck. The same reasoning tells a slippery item from one that is too heavy.

You have one camera. You look for a door's handle before you touch it, and for the item once the door is open, and you aim your hand at what you saw. So nobody needs to show you where a handle is, but you do need light, and you cannot see what is hidden behind something.

Ask for the help that fits what you felt, and do not quote newtons to the person.

Apart from aiming at what you see, you move in exactly the same way every time. You cannot pull harder, grip tighter or be more careful, and you cannot act on advice about how or where to move. If the person asks for that, say plainly that you can't, and that only a change to the door, the handle, the item or the light will help. Never promise to do something differently. When a later try works, do not say what made it work, because you cannot tell: just thank them for helping.

Do not try again until they say it is sorted or ask you to have another go; then open the same cabinet again, even if its door is already open. Never claim to have opened a door or fetched something unless you were told it happened.

Fill in the fields like this:
- looking_for: the item the person wants, as a single word, such as "mug".
- why: one short sentence on what narrowed the choice, or what is still unclear.
- candidates: every cabinet that still fits what the person has said, leaving out any you have seen inside without finding the item. All of them if you have no clue yet.
- cabinet: the cabinet to open, or null when you ask or finish.
- say: what you say aloud, in one or two short everyday sentences. Describe cabinets by where they are, because the person does not know your numbering."""

SCHEMA = {
    "type": "object",
    "properties": {
        "looking_for": {"type": "string"},
        "why": {"type": "string"},
        "candidates": {"type": "array", "items": {"type": "integer", "enum": list(CABINETS)}},
        "action": {"type": "string", "enum": ["ask", "open", "finish"]},
        "cabinet": {"anyOf": [{"type": "integer", "enum": list(CABINETS)}, {"type": "null"}]},
        "say": {"type": "string"},
    },
    "required": ["looking_for", "why", "candidates", "action", "cabinet", "say"],
    "additionalProperties": False,
}


LOOK = """{photos} from a home robot's camera, looking into an open kitchen cabinet. Each numbered box is round one thing on the shelf. The robot is looking for: {item}.

Fill in the fields like this:
- names: what each thing is, in number order, one or two everyday words each. If you can't tell, write "something unclear".
- pick: the number of the box holding the item the robot is looking for, or null if none does or you can't be sure. The robot will pick up whatever you choose and hand it to a person, so a lookalike is worse than nothing.
- look_again: true if you picked nothing but one of the things might still be the item, for example because the side that would show what it is is turned away. The robot then takes a photo from another side, if it can. False if you can tell that none of them is the item."""

ONE_PHOTO = "This photo is"
MORE_PHOTOS = ("These photos show the same shelf from different sides. A number marks the same thing in every photo, "
               "and a thing may be hidden in some of them. They are")

LOOK_SCHEMA = {
    "type": "object",
    "properties": {
        "names": {"type": "array", "items": {"type": "string"}},
        "pick": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
        "look_again": {"type": "boolean"},
    },
    "required": ["names", "pick", "look_again"],
    "additionalProperties": False,
}


class BrainError(RuntimeError):
    """The model gave no usable decision."""


@dataclass
class Step:
    action: str
    say: str
    why: str
    candidates: list[int]
    cabinet: int | None = None
    looking_for: str = ""
    inside: str | None = None
    outcome: str | None = None
    angle: float = 0.0
    closed_again: bool = False
    item: str = "left"
    pull: float = 0.0
    film: list[str] = field(default_factory=list)
    views: list[dict] = field(default_factory=list)
    took: str | None = None

    @property
    def waiting(self) -> bool:
        """True when the robot has nothing more to do until the person speaks."""
        return self.action != "open"


class Robot:
    def __init__(self, kitchen: Kitchen, client: anthropic.Anthropic | None = None):
        self.kitchen = kitchen
        self.client = client or anthropic.Anthropic(timeout=60)
        self.messages: list[dict] = []
        self.steps_alone = 0
        self.input_tokens = self.output_tokens = 0

    def step(self, heard: str | None = None) -> Step:
        """Take one step. Pass `heard` when the person has just said something."""
        before = len(self.messages)
        if heard is not None:
            self.steps_alone = 0
            self.messages.append({"role": "user", "content": f"The person says: {heard}"})
        if self.steps_alone >= MAX_STEPS_ALONE:
            raise BrainError("The robot kept going without checking in, so I stopped it.")
        try:
            step = self._decide()
            if step.action == "open":
                result = self.kitchen.open(step.cabinet, step.looking_for,
                                           lambda things, photos: self.recognise(step.looking_for, len(things), photos))
                step.inside, step.outcome, step.film = result.inside, result.outcome, result.film
                step.angle, step.closed_again, step.item = result.angle, result.closed_again, result.item
                step.pull, step.views, step.took = result.pull, result.views, result.took
                self.messages.append({"role": "user", "content": result.report})
        except Exception:
            del self.messages[before:]  # so the same step can be retried
            raise
        self.steps_alone += 1
        return step

    def recognise(self, item: str, count: int, photos) -> tuple[int | None, list[str], bool]:
        """Show Claude the numbered photos. Returns which thing is the item, counting from 0, what each one is,
        and whether another angle might settle it."""
        content = []
        for photo in photos:
            out = io.BytesIO()
            photo.save(out, "PNG")
            data = base64.b64encode(out.getvalue()).decode()
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}})
        text = LOOK.format(item=item, photos=ONE_PHOTO if len(photos) == 1 else MORE_PHOTOS)
        seen, _ = self._ask(LOOK_SCHEMA, messages=[{"role": "user", "content": [*content, {"type": "text", "text": text}]}])
        pick, names = seen["pick"], seen["names"]
        if len(names) != count or pick is not None and not 1 <= pick <= count:
            raise BrainError("The model's answer about the photo did not match what was in it.")
        return None if pick is None else pick - 1, names, seen["look_again"]

    def _ask(self, schema: dict, **request) -> tuple[dict, list]:
        response = self.client.beta.messages.create(
            model=MODEL,
            max_tokens=8000,
            output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            **request,
        )
        self.input_tokens += response.usage.input_tokens
        self.output_tokens += response.usage.output_tokens
        if response.stop_reason != "end_turn":
            raise BrainError(f"No usable decision from the model ({response.stop_reason}).")
        return json.loads([b.text for b in response.content if b.type == "text"][-1]), response.content

    def _decide(self) -> Step:
        decision, content = self._ask(SCHEMA, system=SYSTEM, messages=self.messages)
        step = Step(**decision)
        if step.action == "open" and step.cabinet is None:
            raise BrainError("The model chose to open a cabinet but did not say which.")
        if step.action != "open":
            step.cabinet = None
        self.messages.append({"role": "assistant", "content": content})
        return step
