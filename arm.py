"""Puts the simulated arm to work in the 12-cabinet kitchen: opening doors, taking out the apple, filming it."""
import base64
import io
from dataclasses import replace
from functools import lru_cache

import mujoco
from PIL import Image

from door import (APPLE_AT, HANDLE_OUT, OPEN_ENOUGH, HEIGHT, RADIUS, WIDTH, Door, Plan, Reacher, Scene, attempt, build,
                  hand_pose)
from kitchen import CABINETS, LANDMARKS, Opening

COLUMN = WIDTH + 0.02                      # metres between neighbouring cabinets
LEVEL = {"upper": 1.60, "lower": 0.60}     # height of the middle of each row of doors
SEE_INSIDE = 45                            # degrees a door must open before the robot can see in
FPS, SIZE = 12, (640, 420)

# Ways the errand can be awkward. The robot is not told; it only finds out by trying.
TROUBLES = {
    "none": Door(),
    "oily": Door(grip=0.05),
    "jammed": Door(catch=80),
    "misplaced": Door(handle_error=0.04),
    "wet": Door(apple_grip=0.05),
}

SOMETHING = '<geom type="box" size=".06 .09 .05" pos=".14 0 {z}" rgba=".9 .78 .5 1"/>'  # anything but the apple


def box(x, y, z, sx, sy, sz, rgba):
    return f'<geom type="box" pos="{x} {y} {z}" size="{sx} {sy} {sz}" rgba="{rgba}"/>'


def scenery(cabinet: int) -> str:
    """Everything else in the kitchen, placed relative to this cabinet's hinge. The other doors stay shut."""
    here = CABINETS[cabinet][1]
    white, wood, half = ".95 .96 .97 1", ".18 .36 .45 1", WIDTH / 2
    middle = lambda col: (here - col) * COLUMN - half
    parts = []
    for n, (level, col) in CABINETS.items():
        if n == cabinet:
            continue
        y, z = middle(col), LEVEL[level]
        bar = middle(col) + half - RADIUS
        parts.append(box(0.18, y, z, 0.18, half, HEIGHT / 2, wood))
        parts.append(f'<geom type="capsule" size=".006" fromto="{-HANDLE_OUT} {bar} {z - .08} {-HANDLE_OUT} {bar} {z + .08}" rgba=".9 .92 .93 1"/>')
    fixed = {name: middle(col) for name, (_, col) in LANDMARKS.items()}
    parts += [
        box(0.19, fixed["fridge"], 0.95, 0.19, half, 0.95, white),
        box(0.19, fixed["stove"], 0.60, 0.19, half, 0.30, white),
        box(-0.002, fixed["stove"], 0.56, 0.003, 0.14, 0.13, ".17 .24 .27 1"),
        box(0.19, fixed["dishwasher"], 0.60, 0.19, half, 0.30, white),
        box(0.19, fixed["extractor hood"], 1.42, 0.19, half, 0.06, white),
        box(0.24, fixed["extractor hood"], 1.70, 0.10, 0.08, 0.22, white),
        box(0.37, fixed["window"], 1.60, 0.006, half, 0.30, ".75 .88 .95 1"),
        box(0.19, fixed["sink"], 0.945, 0.10, 0.15, 0.004, ".45 .55 .6 1"),
        box(0.40, (here - 4) * COLUMN - half, 1.0, 0.01, 4.5 * COLUMN, 1.0, ".88 .92 .94 1"),      # wall
        box(0.18, (here - 4.5) * COLUMN - half, 0.92, 0.20, 4 * COLUMN, 0.018, ".93 .91 .86 1"),  # counter
        box(0.22, (here - 4.5) * COLUMN - half, 0.15, 0.16, 4 * COLUMN, 0.14, ".5 .57 .6 1"),     # plinth
    ]
    return "\n".join(parts)


# What a person can do to help. Each does only what it says, so the wrong help changes nothing.
CURES = {"wipe": "oily", "free": "jammed", "mark": "misplaced", "dry": "wet"}
HELP = (*CURES, "crack", "open", "front")

HAPPENED = {
    "slipped": "You gripped the handle and pulled, but it slid out of your fingers. "
               "The hardest you pulled before it slid was about {pull:.0f} newtons.",
    "missed": "You closed your gripper where the handle seemed to be, but there was nothing in it.",
    "stuck": "You held the handle and pulled as hard as you could, but the door would not move any further.",
}


class Camera:
    def __init__(self, cabinet: int):
        self.view = mujoco.MjvCamera()
        upper = CABINETS[cabinet][0] == "upper"
        self.view.lookat[:] = [-0.25, -0.15, 1.35 if upper else 0.75]
        self.view.distance, self.view.azimuth, self.view.elevation = 2.3, 48, -14
        self.renderer, self.frames = None, []

    def shoot(self, m, d):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(m, SIZE[1], SIZE[0])
        self.renderer.update_scene(d, self.view)
        out = io.BytesIO()
        Image.fromarray(self.renderer.render()).save(out, "JPEG", quality=80)
        self.frames.append(base64.b64encode(out.getvalue()).decode())

    def __call__(self, m, d):
        if d.time * FPS >= len(self.frames):
            self.shoot(m, d)

    def close(self):
        if self.renderer:
            self.renderer.close()


class Arm:
    """Opens cabinets for a Kitchen. `trouble` maps cabinet numbers to entries in TROUBLES."""

    def __init__(self, trouble: dict[int, str] | None = None, film: bool = False):
        self.trouble, self.film = trouble or {}, film
        self.ajar: dict[int, float] = {}
        self.apple_at: dict[int, tuple] = {}     # where the apple is, if the arm has moved it

    def fix(self):
        """A person sorts everything out: doors open easily and the apple is dry and back in its place."""
        self.trouble, self.apple_at = {}, {}

    def help(self, cabinet: int, action: str):
        """A person lends a hand at one cabinet."""
        if CURES.get(action) == self.trouble.get(cabinet, "none"):
            del self.trouble[cabinet]
        elif action == "crack":
            self.ajar[cabinet] = max(15.0, self.ajar.get(cabinet, 0.0))
        elif action == "open":
            self.ajar[cabinet] = 85.0
        elif action == "front":
            self.apple_at.pop(cabinet, None)

    def door(self, cabinet: int) -> Door:
        return replace(TROUBLES[self.trouble.get(cabinet, "none")], height=LEVEL[CABINETS[cabinet][0]])

    def open(self, cabinet: int, contents: str, wanted: bool) -> Opening:
        """Pull the door. If what is inside is not wanted, push it shut again."""
        has_apple = "apple" in contents
        apple = self.apple_at.get(cabinet, tuple(APPLE_AT)) if has_apple else None
        reachable = has_apple and max(abs(a - b) for a, b in zip(apple, APPLE_AT)) < 0.03
        shelf = "" if has_apple else SOMETHING.format(z=-HEIGHT / 2 + 0.068)
        camera = Camera(cabinet) if self.film else None
        already_open = self.ajar.get(cabinet, 0.0) >= OPEN_ENOUGH
        r = attempt(self.door(cabinet), frame=camera, scene=Scene(apple, shelf, scenery(cabinet)),
                    ajar=self.ajar.get(cabinet, 0.0), then="close" if not wanted else "fetch" if reachable else "stop")
        if camera:
            camera.close()
        self.ajar[cabinet] = r.left_at if r.left_at > 2 else 0.0
        inside = contents if r.angle >= SEE_INSIDE else None
        if r.outcome == "opened":
            report = (f"The door of cabinet {cabinet} was already open." if already_open else
                      f"You opened cabinet {cabinet}.") + f" Inside: {contents}."
            if has_apple and r.apple != "fetched":
                self.apple_at[cabinet] = r.apple_at
            if wanted:
                report += " " + self.picked(r, has_apple, reachable)
            else:
                report += " You closed it again." if r.left_at < 2 else " You could not close it fully."
        else:
            report = f"You tried to open cabinet {cabinet}. {HAPPENED[r.outcome].format(pull=r.pull)} "
            report += (f"It is open far enough to see inside: {contents}." if inside else
                       "It is slightly open, but you cannot see inside." if r.left_at > 2 else
                       "The door is still shut and you have not seen inside.")
        return Opening(inside, report, r.outcome, r.angle, r.outcome == "opened" and r.left_at < 2,
                       r.apple, r.pull, camera.frames if camera else [])

    @staticmethod
    def picked(r, has_apple, reachable) -> str:
        if not has_apple:
            return "You have not picked it up, because apples are the only thing you know how to pick up."
        if r.apple == "fetched":
            return "You reached in, picked it up and are holding it outside the cabinet."
        x, _, z = r.apple_at
        where = ("on the kitchen floor" if x < 0 or z < APPLE_AT[2] - 0.05 else
                 "still in its place" if max(abs(a - b) for a, b in zip(r.apple_at, APPLE_AT)) < 0.03 else
                 "inside the cabinet, but it has rolled out of your reach")
        what = ("You did not try to pick it up." if not reachable else
                "You reached in and closed your fingers, but came up empty." if r.apple == "missed" else
                "You started to lift it, but it slid out of your fingers. "
                f"The most weight your fingers carried before it slid was about {r.load:.0f} newton{'s' * (round(r.load) != 1)}. "
                "An ordinary apple weighs about 1.5, and with a good grip your fingers can carry about 9.")
        return f"{what} The apple is now {where}. You are not holding anything."


@lru_cache
def still() -> str:
    """One picture of the whole kitchen with every door shut, for before anything happens."""
    door, plan = Door(height=LEVEL["lower"]), Plan()
    m = build(door, plan, Scene(None, "", scenery(9)))
    d = mujoco.MjData(m)
    position, rotation = hand_pose(0, plan.turn, back=0.3)
    q, *_ = Reacher(m).solve(position + [0, 0, door.height], rotation, rounds=200)
    d.qpos[[m.jnt_qposadr[j] for j in Reacher.cols(m)]] = q
    mujoco.mj_forward(m, d)
    camera = Camera(9)
    camera.view.lookat[:], camera.view.distance = [0, -0.4, 0.95], 3.6
    camera.shoot(m, d)
    camera.close()
    return camera.frames[0]
