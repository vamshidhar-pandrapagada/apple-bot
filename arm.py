"""Puts the simulated arm to work in the 12-cabinet kitchen: opening doors, taking out the apple, filming it."""
import base64
import io
import random
from dataclasses import replace
from functools import lru_cache

import mujoco
import numpy as np
from PIL import Image

from door import (APPLE_AT, HANDLE_OUT, OPEN_ENOUGH, HEIGHT, RADIUS, WIDTH, Door, Plan, Reacher, Scene, attempt, build,
                  hand_pose, in_reach)
from eyes import by_rule
from kitchen import CABINETS, LANDMARKS, Opening

COLUMN = WIDTH + 0.02                      # metres between neighbouring cabinets
LEVEL = {"upper": 1.60, "lower": 0.60}     # height of the middle of each row of doors
FPS, SIZE = 12, (640, 420)

# Ways the errand can be awkward. The robot is not told; it only finds out by looking and trying.
TROUBLES = {
    "none": Door(),
    "oily": Door(grip=0.05),
    "jammed": Door(catch=80),
    "misplaced": Door(handle_error=0.04),
    "wet": Door(apple_grip=0.05),
    "dark": Door(light=0.03),
    "wet tomato": Door(apple_grip=0.05),   # both at once, for the scored conversations
    "tomato": Door(),                      # a tomato beside the apple
    "swapped": Door(),                     # a tomato where the apple should be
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
CURES = {"wipe": "oily", "free": "jammed", "dry": "wet", "light": "dark", "clear": "tomato", "apple": "swapped"}
HELP = (*CURES, "crack", "open", "front")

TOO_DARK = "The picture from your camera was almost black, so you could not make anything out."
HAPPENED = {
    "unseen": "You looked, but could not make out its handle, so you did not touch it.",
    "slipped": "You gripped the handle and pulled, but it slid out of your fingers. "
               "The hardest you pulled before it slid was about {pull:.0f} newtons.",
    "missed": "You closed your gripper where the handle seemed to be, but there was nothing in it.",
    "stuck": "You held the handle and pulled as hard as you could, but the door would not move any further.",
}


def jpeg(picture: Image.Image) -> str:
    out = io.BytesIO()
    picture.save(out, "JPEG", quality=80)
    return base64.b64encode(out.getvalue()).decode()


class Camera:
    """Films the errand for the person watching. The robot never sees these pictures."""

    def __init__(self, cabinet: int):
        self.view = mujoco.MjvCamera()
        upper = CABINETS[cabinet][0] == "upper"
        self.view.lookat[:] = [-0.25, -0.15, 1.35 if upper else 0.75]
        self.view.distance, self.view.azimuth, self.view.elevation = 2.3, 48, -14
        self.renderer, self.frames = None, []

    def shoot(self, m, d):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(m, SIZE[1], SIZE[0])
        # In a dark kitchen, film with a little extra light, or there would be nothing to watch.
        lamp = m.vis.headlight.ambient.copy()
        m.vis.headlight.ambient[:] = np.maximum(lamp, 0.25)
        self.renderer.update_scene(d, self.view)
        m.vis.headlight.ambient[:] = lamp
        self.frames.append(jpeg(Image.fromarray(self.renderer.render())))

    def __call__(self, m, d):
        if d.time * FPS >= len(self.frames):
            self.shoot(m, d)

    def close(self):
        if self.renderer:
            self.renderer.close()


class Arm:
    """Opens cabinets for a Kitchen. `trouble` maps cabinet numbers to entries in TROUBLES."""

    def __init__(self, trouble: dict[int, str] | None = None, film: bool = False, seed: int | None = None):
        self.trouble, self.film, self.rng = trouble or {}, film, random.Random(seed)
        self.ajar: dict[int, float] = {}
        self.apple_at: dict[int, tuple] = {}     # where the apple really is. The robot has to look for it
        self.tomato_at: dict[int, tuple] = {}
        self.lean: dict[int, tuple] = {}         # how the apple is lying

    def somewhere(self) -> tuple:
        """A new spot on the shelf, towards the front, so the arm can't succeed by habit."""
        return self.rng.uniform(0.05, 0.18), self.rng.uniform(-0.26, -0.13), float(APPLE_AT[2])

    def arrange(self, cabinet: int):
        """Put the apple somewhere new, lying any way up, and choose where a tomato beside it would go."""
        x, y, z = self.apple_at[cabinet] = self.somewhere()
        self.lean[cabinet] = self.rng.uniform(0, 100), self.rng.uniform(0, 360)
        gap = self.rng.uniform(0.08, 0.12)
        sides = [s for s in (y - gap, y + gap) if -0.33 < s < -0.065]
        self.tomato_at[cabinet] = max(0.06, x + self.rng.uniform(-0.02, 0.03)), self.rng.choice(sides), z + 0.002

    def fix(self):
        """A person sorts everything out: doors open easily and the apple is dry and back at the front."""
        self.trouble, self.apple_at = {}, {}

    def help(self, cabinet: int, action: str):
        """A person lends a hand at one cabinet."""
        trouble = self.trouble.get(cabinet, "none")
        if CURES.get(action) == trouble:
            del self.trouble[cabinet]
        elif action == "dry" and trouble == "wet tomato":
            self.trouble[cabinet] = "tomato"
        elif action == "crack":
            self.ajar[cabinet] = max(15.0, self.ajar.get(cabinet, 0.0))
        elif action == "open":
            self.ajar[cabinet] = 85.0
        elif action == "front":
            self.apple_at.pop(cabinet, None)

    def door(self, cabinet: int) -> Door:
        dark = "dark" in self.trouble.values()   # wherever the robot stands
        return replace(TROUBLES[self.trouble.get(cabinet, "none")], height=LEVEL[CABINETS[cabinet][0]],
                       light=TROUBLES["dark"].light if dark else 1.0)

    def open(self, cabinet: int, contents: str, item: str, choose=None) -> Opening:
        """Pull the door and look for the item. If it is not there, push the door shut again.
        `choose` decides which thing in the photo is the item; see `attempt`."""
        trouble = self.trouble.get(cabinet)
        has_apple = "apple" in contents and trouble != "swapped"
        if "apple" in contents and cabinet not in self.apple_at:
            self.arrange(cabinet)
        apple = self.apple_at[cabinet] if has_apple else None
        tomato = self.tomato_at[cabinet] if "apple" in contents and trouble in ("tomato", "swapped", "wet tomato") else None
        if trouble == "swapped" and tomato:
            contents = "a tomato"
        shelf = "" if apple or tomato else SOMETHING.format(z=-HEIGHT / 2 + 0.068)
        camera, views = Camera(cabinet) if self.film else None, []
        already_open = self.ajar.get(cabinet, 0.0) >= OPEN_ENOUGH
        # It looks for apples itself. It can't pick up anything else, so for other things it is told.
        search = item == "apple"
        then = "fetch" if search else "stop" if item and item in contents else "close"
        r = attempt(self.door(cabinet), frame=camera,
                    scene=Scene(apple, shelf, scenery(cabinet), tomato, self.lean.get(cabinet, (0.0, 0.0))),
                    ajar=self.ajar.get(cabinet, 0.0), then=then, seed=self.rng.randrange(2 ** 31), choose=choose or by_rule,
                    show=lambda words, picture: views.append(
                        {"at": len(camera.frames) if camera else 0, "say": words, "picture": jpeg(picture)}))
        if camera:
            camera.close()
        self.ajar[cabinet] = r.left_at if r.left_at > 2 else 0.0
        if apple and r.took != "apple":
            self.apple_at[cabinet] = r.apple_at
        if tomato and r.took != "tomato":
            self.tomato_at[cabinet] = r.tomato_at
        inside, shut = None, "You closed it again." if r.left_at < 2 else "You left it open."
        if r.outcome != "opened":
            report = (f"You tried to open cabinet {cabinet}. {TOO_DARK if r.dark else HAPPENED[r.outcome].format(pull=r.pull)} "
                      + ("The door is partly open, but you have not seen inside." if r.left_at > 2 else
                         "The door is still shut and you have not seen inside."))
        else:
            report = f"The door of cabinet {cabinet} was already open. " if already_open else f"You opened cabinet {cabinet}. "
            if search and r.dark:
                report += f"{TOO_DARK} {shut}"
            elif search and r.apple != "unseen":
                inside = contents
                report += f"Inside: {', '.join(r.saw) or contents}. {self.picked(r)}"
            elif search and r.saw:
                inside = ", ".join(r.saw)
                report += f"Inside: {inside}. None of it is an apple. {shut}"
            elif search and (apple or tomato):
                report += f"You looked inside but could not make out an apple. {shut}"
            else:
                inside = contents
                report += f"Inside: {contents}. " + (
                    "You have not picked it up, because apples are the only thing you know how to pick up." if then == "stop" else shut)
        return Opening(inside, report, r.outcome, r.angle, r.outcome == "opened" and r.left_at < 2,
                       r.apple, r.pull, camera.frames if camera else [], views if camera else [], r.took)

    @staticmethod
    def picked(r) -> str:
        """What came of reaching for an apple the robot could see. Where it is now is where the robot last saw it."""
        if r.apple == "fetched":
            return "You reached in, picked it up and are holding it outside the cabinet."
        if r.apple == "beyond":
            return ("You can see it, but it is too far back or too close to the side for your hand to reach, "
                    "so you did not try to pick it up. You are not holding anything.")
        where = ("You looked again and can no longer see it." if r.seen_at is None else
                 "You looked again: it is still in the cabinet and within your reach." if in_reach(r.seen_at) else
                 "You looked again: it has rolled to where you can see it but not reach it.")
        what = ("You reached in and closed your fingers, but came up empty." if r.apple == "missed" else
                "You started to lift it, but it slid out of your fingers. "
                f"The most weight your fingers carried before it slid was about {r.load:.0f} newton{'s' * (round(r.load) != 1)}. "
                "An ordinary apple weighs about 1.5, and with a good grip your fingers can carry about 9.")
        return f"{what} {where} You are not holding anything."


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
