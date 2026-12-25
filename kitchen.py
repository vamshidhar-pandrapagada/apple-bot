"""The simulated kitchen: one wall, 12 closed cabinets, and an apple in one of them.

`layout()` is what the robot can see. `contents` is the hidden truth; it is only
revealed one cabinet at a time, through `open()`.
"""
import random
from dataclasses import dataclass, field

# Column 0 is the far left of the wall, column 8 the far right.
CABINETS = {
    1: ("upper", 1), 2: ("upper", 2), 3: ("upper", 4),
    4: ("upper", 6), 5: ("upper", 7), 6: ("upper", 8),
    7: ("lower", 1), 8: ("lower", 2), 9: ("lower", 3),
    10: ("lower", 4), 11: ("lower", 6), 12: ("lower", 7),
}
LANDMARKS = {
    "fridge": ("full height", 0),
    "window": ("upper", 3),
    "sink": ("counter", 3),
    "extractor hood": ("upper", 5),
    "stove": ("lower", 5),
    "dishwasher": ("lower", 8),
}
OTHER_THINGS = ["plates", "mugs", "pans", "spices", "cereal", "pasta",
                "glasses", "tinned beans", "cleaning spray", "bowls", "baking trays"]


def layout() -> str:
    """Describe only what is visible with every door closed."""
    lines = ["Columns run left to right, 0 to 8, as you face the wall.", "", "Fixtures:"]
    lines += [f"- {name}: {level}, column {col}" for name, (level, col) in LANDMARKS.items()]
    lines += ["", "Closed cabinets:"]
    lines += [f"- cabinet {n}: {level} row, column {col}" for n, (level, col) in CABINETS.items()]
    return "\n".join(lines)


@dataclass
class Opening:
    """What came of trying a door. `inside` is None if the robot could not see in."""
    inside: str | None
    report: str                                     # what the robot's brain is told
    outcome: str = "opened"
    angle: float = 90.0                             # degrees the door swung
    closed_again: bool = False
    item: str = "left"                              # the wanted item: left, unseen, beyond, fetched, missed or dropped
    pull: float = 0.0                               # newtons, the hardest the arm pulled on the handle
    film: list[str] = field(default_factory=list)   # JPEG frames, base64
    views: list[dict] = field(default_factory=list) # what the robot's own camera saw, and at which frame
    took: str | None = None                         # what is really in its hand; the robot's brain is not told


class Kitchen:
    """Without an arm, doors open on command. With one, they open only if the arm manages it."""

    def __init__(self, apple_in: int | None = None, seed: int | None = None, arm=None):
        rng = random.Random(seed)
        things = OTHER_THINGS[:]
        rng.shuffle(things)
        self.apple_in = apple_in or rng.choice(list(CABINETS))
        self.contents = {n: "an apple" if n == self.apple_in else things.pop() for n in CABINETS}
        self.opened: list[int] = []
        self.arm = arm

    def open(self, cabinet: int, looking_for: str = "apple", choose=None) -> Opening:
        contents = self.contents[cabinet]
        word = looking_for.lower().strip().rstrip("s")
        wanted = bool(word) and word in contents
        if self.arm:
            result = self.arm.open(cabinet, contents, word, choose)
        else:
            result = Opening(contents, f"You opened cabinet {cabinet}. Inside: {contents}."
                             + (" You picked it up and are holding it." if wanted else ""),
                             item="fetched" if wanted else "left")
        if result.inside and cabinet not in self.opened:
            self.opened.append(cabinet)
        return result
