"""A robot arm opens a cabinet door in MuJoCo and takes out the apple. Neither the door nor the apple
has a motor: they move only when something pushes, pulls or carries them.

    uv run door.py            one attempt, saved as door.gif
    uv run door.py --limits   make the errand harder until the arm fails
"""
import argparse
import math
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path

import mujoco
import numpy as np

PANDA = Path(__file__).with_name("panda")
WIDTH, HEIGHT, THICK = 0.40, 0.60, 0.018      # door size, metres
HANDLE_R, HANDLE_OUT = 0.006, 0.045           # bar radius, gap from door to bar
RADIUS = WIDTH - 0.04                         # hinge to handle
REACH = 0.1034                                # hand frame to the middle of the fingertip pads
FINGER_FORCE = 40.0                           # newtons per finger; the real gripper manages about 70
OPEN_ENOUGH = 70                              # degrees
APPLE_R = 0.033                               # a smallish apple; the gripper opens 8 cm at most
APPLE_AT = np.array([0.10, -WIDTH / 2, -HEIGHT / 2 + 0.018 + APPLE_R])  # from the hinge, at door height
GENTLE = 10.0                                 # newtons per finger for holding fruit


@dataclass(frozen=True)
class Door:
    """What the arm is up against. The defaults are meant to be an ordinary kitchen cabinet."""
    mass: float = 3.0            # kg
    catch: float = 10.0          # newtons at the handle to break the magnetic catch
    hinge_friction: float = 0.3  # newton metres
    grip: float = 0.6            # friction between fingertip and handle; 1 is rubbery, 0.1 is greasy
    height: float = 0.60         # metres from the floor to the middle of the door
    apple_mass: float = 0.15     # kg
    apple_grip: float = 0.5      # friction between fingertip and apple; a wet one is about 0.05
    handle_error: float = 0.0    # metres sideways between where the robot thinks the handle is and where it is


@dataclass(frozen=True)
class Plan:
    """How the robot stands and moves. Positions are relative to the hinge."""
    stand_x: float = -0.75       # back from the door
    stand_y: float = 0.10        # positive is towards the hinge, out of the door's way
    stand_z: float = -0.55       # shoulder base relative to the handle
    turn: float = 0.25           # how much the hand turns with the door; the rest is the bar rolling in its grip
    swing: float = 85.0          # degrees to pull through
    pull_time: float = 5.0
    close_gripper: bool = True
    slant: float = 18.0          # degrees: reach for the apple from the side away from the open door


@dataclass
class Result:
    angle: float                 # degrees the door really opened, read from the hinge
    left_at: float               # degrees it was left open at the end
    outcome: str                 # opened, slipped, missed or stuck
    say: str
    peak_grip: float             # newtons, largest squeeze measured on the handle
    touched_by: set
    pull: float = 0.0            # newtons, hardest steady pull on the handle
    load: float = 0.0            # newtons, most apple weight the fingers carried
    apple: str = "left"          # left, fetched, missed or dropped
    apple_at: tuple | None = None  # where the apple really ended up, from the hinge at door height
    bumps: set = field(default_factory=set)  # parts of the arm, other than fingers, that hit something




@dataclass(frozen=True)
class Scene:
    """Extra scenery, in MuJoCo XML. `around` is placed relative to the hinge, at floor height."""
    apple: tuple | None = tuple(APPLE_AT)  # where it starts, from the hinge at door height; None for no apple
    inside: str = ""
    around: str = ""


def build(door: Door, plan: Plan = Plan(), scene: Scene = Scene()) -> mujoco.MjModel:
    xml = (PANDA / "panda.xml").read_text()
    xml = re.sub(r"<keyframe>.*?</keyframe>", "", xml, flags=re.S)
    xml = xml.replace('meshdir="assets"', f'meshdir="{PANDA / "assets"}"')
    xml = xml.replace('<option integrator="implicitfast"/>',
                      '<option integrator="implicitfast" cone="elliptic" impratio="10" timestep="0.002"/>'
                      '<asset><texture type="skybox" builtin="flat" rgb1=".85 .9 .92" rgb2=".85 .9 .92" width="8" height="48"/></asset>'
                      '<visual><global offwidth="640" offheight="480"/><headlight ambient=".45 .45 .45" diffuse=".5 .5 .5"/></visual>')
    # The supplied gripper squeezes with under a newton on a thin bar. Give it a realistic force.
    old = 'gainprm="0.01568627451 0 0" biasprm="0 -100 -10"'
    assert old in xml and 'forcerange="-100 100" ctrlrange="0 255"' in xml
    xml = xml.replace('forcerange="-100 100" ctrlrange="0 255"',
                      f'forcerange="{-2 * FINGER_FORCE} {2 * FINGER_FORCE}" ctrlrange="-0.04 0.04"')
    xml = xml.replace(old, 'gainprm="4000 0 0" biasprm="0 -4000 -120"')
    # Stiff contacts, or a 40 N squeeze would sink the fingertips millimetres into each other.
    finger = '<joint axis="0 1 0" type="slide" range="0 0.04"/>'
    assert finger in xml
    xml = xml.replace(finger, finger.replace("/>", ' solreflimit=".004 1" solimplimit=".98 .995 .001"/>'))
    # The supplied fingertips are clusters of small boxes, and a thin bar locks into the grooves between
    # them, so even an oiled handle would hold. Use one flat pad per finger, so friction does the holding.
    xml, dropped = re.subn(r'<geom class="fingertip_pad_collision_[2-5]"/>', "", xml)
    pad = '<geom type="box" size="0.0085 0.004 0.0085" pos="0 0.0055 0.0445"/>'
    assert dropped == 8 and pad in xml
    xml = xml.replace(pad, pad.replace("0.0055", "0.004"))
    # The base glides on stiff, ideal rails instead of wheels.
    base_h = (door.height + plan.stand_z) / 2
    xml = xml.replace("</actuator>", "".join(
        f'<position name="base_{a}" joint="base_{a}" kp="200000" kv="4000"/>' for a in "xyz") + "</actuator>")
    stand = f"{plan.stand_x} {plan.stand_y} {door.height + plan.stand_z}"
    xml = xml.replace('<body name="link0" childclass="panda">', f'<body name="link0" childclass="panda" pos="{stand}">'
                      + "".join(f'<joint name="base_{a}" type="slide" axis="{v}" range="-3 3"/>'
                                for a, v in zip("xyz", ("1 0 0", "0 1 0", "0 0 1")))
                      + f'<geom type="cylinder" size=".09 {base_h + .3}" pos="0 0 {-base_h - .3}" mass="0"'
                        ' rgba=".95 .95 .95 1" contype="0" conaffinity="0"/>')
    half_w, half_h = WIDTH / 2, HEIGHT / 2
    wood, dark = 'rgba=".18 .36 .45 1"', 'rgba=".85 .88 .9 1"'
    # The hinge is at the origin. The closed door runs along -y and swings towards -x, where the robot is.
    x, y, z = np.add(scene.apple or (0, 0, 0), [0, 0, door.height])
    apple = f"""<body name="apple" pos="{x} {y} {z}"><freejoint name="apple"/>
      <geom name="apple" type="sphere" size="{APPLE_R}" mass="{door.apple_mass}" rgba=".82 .2 .18 1" condim="6" priority="1"
            friction="{door.apple_grip} .005 .002" solref=".004 1" solimp=".95 .99 .001"/></body>""" if scene.apple else ""
    parts = f"""
    <light pos="-1.5 -1 2.5" dir=".6 .4 -1" diffuse=".5 .5 .5"/>
    <geom name="floor" type="plane" size="3 3 .1" rgba=".73 .79 .82 1"/>
    <body name="cabinet" pos="{THICK + 0.004} {-half_w} {door.height}">
      <geom type="box" size=".009 {half_w} {half_h}" pos=".36 0 0" {dark}/>
      <geom type="box" size=".18 .009 {half_h}" pos=".18 {half_w - .009} 0" {dark}/>
      <geom type="box" size=".18 .009 {half_h}" pos=".18 {-half_w + .009} 0" {dark}/>
      <geom type="box" size=".18 {half_w} .009" pos=".18 0 {half_h - .009}" {dark}/>
      <geom type="box" size=".18 {half_w} .009" pos=".18 0 {-half_h + .009}" {dark}/>
      {scene.inside}
    </body>
    {apple}
    {scene.around}
    <body name="door" pos="0 0 {door.height}">
      <joint name="hinge" type="hinge" axis="0 0 -1" range="0 1.92" damping=".4" frictionloss="{door.hinge_friction}"/>
      <geom name="panel" type="box" size="{THICK / 2} {half_w - .002} {half_h}" pos="{THICK / 2} {-half_w} 0" mass="{door.mass}" {wood}/>
      <geom name="handle" type="capsule" size="{HANDLE_R}" fromto="{-HANDLE_OUT} {-RADIUS} -.08 {-HANDLE_OUT} {-RADIUS} .08"
            mass=".1" rgba=".9 .92 .93 1" priority="1" condim="4" friction="{door.grip} .003 .0001"
            solref=".004 1" solimp=".98 .995 .001"/>
      <geom type="capsule" size=".005" fromto="0 {-RADIUS} -.075 {-HANDLE_OUT} {-RADIUS} -.075" mass=".02" rgba=".9 .92 .93 1"/>
      <geom type="capsule" size=".005" fromto="0 {-RADIUS} .075 {-HANDLE_OUT} {-RADIUS} .075" mass=".02" rgba=".9 .92 .93 1"/>
    </body>"""
    return mujoco.MjModel.from_xml_string(xml.replace("<worldbody>", "<worldbody>" + parts, 1))


def handle_at(angle: float) -> np.ndarray:
    """Where the handle is, relative to the hinge, when the door is open by `angle` radians."""
    c, s = math.cos(angle), math.sin(angle)
    x, y = -HANDLE_OUT, -RADIUS
    return np.array([c * x + s * y, -s * x + c * y, 0])


def hand_pose(angle: float, turn: float, back: float = 0.0):
    """Fingertip position and hand rotation for a door angle. `back` retreats from the handle."""
    a = -angle * turn
    forward = np.array([math.cos(a), math.sin(a), 0])
    side = np.array([math.sin(a), -math.cos(a), 0])
    return handle_at(angle) - back * forward, np.column_stack([[0, 0, 1], side, forward])


class Reacher:
    """Turns a wanted hand pose into joint angles, on a private copy so it cannot nudge the real scene."""
    REST = np.array([0, 0.2, 0, -2.0, 0, 2.2, 0.785])

    def __init__(self, model):
        self.model, self.data = model, mujoco.MjData(model)
        self.hand = model.body("hand").id
        self.low, self.high = model.jnt_range[self.cols(model)].T
        self.q = self.REST.copy()

    @staticmethod
    def cols(model):
        return [model.joint(f"joint{i}").id for i in range(1, 8)]

    def solve(self, position, rotation, rounds=8, base=(0, 0, 0)):
        m, d = self.model, self.data
        qadr = [m.jnt_qposadr[j] for j in self.cols(m)]
        dofs = [m.jnt_dofadr[j] for j in self.cols(m)]
        jp, jr, turn = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros(3)
        quat, now, wrong = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(quat, rotation.flatten())
        for _ in range(rounds):
            d.qpos[qadr] = self.q
            d.qpos[[m.joint(f"base_{a}").qposadr[0] for a in "xyz"]] = base
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            tip = d.xpos[self.hand] + REACH * d.xmat[self.hand].reshape(3, 3)[:, 2]
            mujoco.mj_jac(m, d, jp, jr, tip, self.hand)
            mujoco.mju_negQuat(now, d.xquat[self.hand])
            mujoco.mju_mulQuat(wrong, quat, now)
            mujoco.mju_quat2Vel(turn, wrong, 1.0)
            error = np.concatenate([position - tip, turn])
            J = np.vstack([jp, jr])[:, dofs]
            pinv = J.T @ np.linalg.inv(J @ J.T + 1e-4 * np.eye(6))
            step = pinv @ error + (np.eye(7) - pinv @ J) @ (0.1 * (self.REST - self.q))
            self.q = np.clip(self.q + np.clip(step, -0.2, 0.2), self.low + 0.02, self.high - 0.02)
        return self.q.copy(), float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]))


def ease(t: float) -> float:
    t = min(max(t, 0.0), 1.0)
    return t * t * (3 - 2 * t)


SAY = {
    "opened": "Got it, the door is open.",
    "missed": "I closed my gripper but there was nothing in it. Is the handle where I think it is?",
    "slipped": "I had hold of the handle, but it slipped out of my grip.",
    "stuck": "I'm holding the handle, but the door won't move any further. Could you give me a hand?",
}


def scene_has(m, body: str) -> bool:
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, body) >= 0


class Body:
    """The simulated robot: moves hand and base along a path while the world pushes back."""

    def __init__(self, m, d, door, frame):
        self.m, self.d, self.door, self.frame = m, d, door, frame
        self.reach = Reacher(m)
        self.arm = [m.jnt_qposadr[j] for j in Reacher.cols(m)]
        self.weigh = [m.jnt_dofadr[j] for j in Reacher.cols(m)] + [m.joint(f"base_{a}").dofadr[0] for a in "xyz"]
        self.fingers = [m.joint(f"finger_joint{i}").qposadr[0] for i in (1, 2)]
        self.rails = [m.actuator(f"base_{a}").id for a in "xyz"]
        self.hinge = m.joint("hinge").id
        self.hinge_q, self.hinge_v = m.joint("hinge").qposadr[0], m.joint("hinge").dofadr[0]
        self.handle, self.door_body = m.geom("handle").id, m.body("door").id
        self.fingertips = {m.body("left_finger").id, m.body("right_finger").id}
        links = {m.body(f"link{i}").id for i in range(1, 8)} | {m.body("hand").id}
        self.links = links
        self.apple = m.body("apple").id if scene_has(m, "apple") else -1
        self.now = np.zeros(2)                   # pull and load, averaged over about 50 ms like a real force sensor
        self.felt = np.zeros(2)                  # the most of each so far
        self.best, self.peak, self.touched, self.bumps = 0.0, 0.0, set(), set()
        self.wanted = None                       # where the hand should be right now
        self.here = None                         # (position, rotation, base) last asked for

    def place(self, position, rotation, base):
        """Start with the hand already here."""
        q, *_ = self.reach.solve(position, rotation, rounds=200, base=base)
        self.d.qpos[self.arm], self.d.qpos[self.fingers] = q, 0.04
        self.d.qpos[[self.m.joint(f"base_{a}").qposadr[0] for a in "xyz"]] = base
        self.here = (position, rotation, np.array(base, float))
        self.d.ctrl[:7], self.d.ctrl[7], self.d.ctrl[self.rails] = q, 0.04, base

    @property
    def gap(self):
        return float(self.d.qpos[self.fingers].sum())

    @property
    def lag(self):
        return float(np.linalg.norm(self.wanted - tip_of(self.m, self.d)))

    def go(self, seconds, path=None, closed=False, watch=None):
        """Follow `path(0..1)`, or hold still. Stops early, and returns why, if `watch()` objects."""
        begin = self.d.time
        while self.d.time < begin + seconds:
            if round(self.d.time / self.m.opt.timestep) % 5 == 0:
                if path:
                    self.here = path(ease((self.d.time - begin) / seconds))
                self.wanted, rotation, base = self.here
                self.d.ctrl[:7], *_ = self.reach.solve(self.wanted, rotation, base=base)
                self.d.ctrl[self.rails] = base
                self.d.ctrl[7] = -0.04 if closed else 0.04
                why = watch() if watch else None
                if why:
                    self.d.ctrl[:7] = self.d.qpos[self.arm]  # stop pulling and hold still
                    self.coast(0.8)
                    return why
            self.tick()
        return None

    def coast(self, seconds):
        for _ in range(round(seconds / self.m.opt.timestep)):
            self.tick()

    def tick(self):
        m, d = self.m, self.d
        d.qfrc_applied[self.weigh] = d.qfrc_bias[self.weigh]  # the real arm cancels its own weight
        opened = math.degrees(d.qpos[self.hinge_q])
        # The magnetic catch lets go by 2 degrees.
        d.qfrc_applied[self.hinge_v] = -self.door.catch * RADIUS * max(0.0, 1 - opened / 2)
        mujoco.mj_step(m, d)
        self.best = max(self.best, opened)
        force, feel = np.zeros(6), np.zeros(2)
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            b1, b2 = m.geom_bodyid[g1], m.geom_bodyid[g2]
            mujoco.mj_contactForce(m, d, i, force)
            if force[0] < 0.01:
                continue
            if (b1 in self.fingertips) != (b2 in self.fingertips):
                # The force the finger puts on whatever it touches, in room coordinates.
                push = d.contact[i].frame.reshape(3, 3).T @ force[:3] * (1 if b1 in self.fingertips else -1)
                other = g2 if b1 in self.fingertips else g1
                if other == self.handle:
                    arm = d.contact[i].pos - d.xanchor[self.hinge]
                    feel[0] += d.xaxis[self.hinge] @ np.cross(arm, push) / RADIUS
                elif m.geom_bodyid[other] == self.apple:
                    feel[1] += push[2]
            if self.door_body in (b1, b2):
                self.touched.add(m.body(b2 if b1 == self.door_body else b1).name)
                if self.handle in (g1, g2):
                    self.peak = max(self.peak, float(force[0]))
            if (b1 in self.links) != (b2 in self.links):
                link, other = (b1, b2) if b1 in self.links else (b2, b1)
                if other not in self.fingertips:
                    self.bumps.add(f"{m.body(link).name} on {m.body(other).name}")
        self.now += (feel - self.now) * m.opt.timestep / 0.05
        self.felt = np.maximum(self.felt, self.now)
        if self.frame:
            self.frame(m, d)


def attempt(door: Door = Door(), plan: Plan = Plan(), frame=None, scene: Scene = Scene(),
            ajar: float = 0.0, then: str = "stop", aim=None) -> Result:
    """Reach, grip and pull. `ajar` is how far open the door already is, in degrees. If it opens,
    `then` says what next: "stop", "close" it again, or "fetch" the apple, reaching for `aim` if that is not where the apple is. `frame(model, data)` is
    called after every simulation step if given."""
    m = build(door, plan, scene)
    d = mujoco.MjData(m)
    d.qpos[m.joint("hinge").qposadr[0]] = math.radians(ajar)
    body = Body(m, d, door, frame)
    up, still = np.array([0, 0, door.height]), np.zeros(3)
    off = up + [0, door.handle_error, 0]        # the robot aims at where it believes the handle is
    begin, swing = math.radians(ajar), math.radians(plan.swing)
    outcome = None

    def at_door(angle, back=0.0):
        position, rotation = hand_pose(angle, plan.turn, back)
        return position + off, rotation, still

    def losing_handle(word):
        def watch():
            return word if body.gap < HANDLE_R else "stuck" if body.lag > 0.05 else None
        return watch if plan.close_gripper else None

    if ajar >= OPEN_ENOUGH:                     # nothing to pull, so just stand back from the handle
        body.place(*at_door(begin, 0.18))
        body.best = ajar
    else:
        body.place(*at_door(begin, 0.18))
        body.go(1.5, lambda s: at_door(begin, 0.18 * (1 - s)))
        body.go(0.7, closed=plan.close_gripper)
        outcome = losing_handle("missed")() if plan.close_gripper else None
        if outcome:
            body.coast(0.8)
        else:
            outcome = body.go(plan.pull_time, lambda s: at_door(begin + (swing - begin) * s),
                              closed=plan.close_gripper, watch=losing_handle("slipped"))
        if not outcome:
            body.go(0.8, closed=plan.close_gripper)
    angle = body.best if then == "close" else math.degrees(d.qpos[body.hinge_q])
    outcome = outcome or ("opened" if angle >= OPEN_ENOUGH else "stuck")

    apple = "left"
    if outcome == "opened" and then == "close":
        lost = body.go(plan.pull_time, lambda s: at_door(swing * (1 - s)), closed=True, watch=losing_handle("slipped"))
        if not lost:
            body.go(0.4)
            body.go(1.1, lambda s: at_door(0, 0.18 * s))
    elif outcome == "opened" and then == "fetch" and scene.apple:
        if ajar < OPEN_ENOUGH:
            body.go(0.4)
            body.go(1.0, lambda s: at_door(swing, 0.18 * s))
        apple = fetch(body, np.array(scene.apple if aim is None else aim) + up, plan.slant)

    rest = tuple(float(v) for v in d.body("apple").xpos - up) if scene.apple else None
    return Result(angle, math.degrees(d.qpos[body.hinge_q]), outcome, SAY[outcome], body.peak, body.touched,
                  float(body.felt[0]), float(body.felt[1]),
                  apple, rest, body.bumps)


def fetch(body: Body, target: np.ndarray, slant: float) -> str:
    """From beside the open door: go round it, reach in, grip the apple and carry it out."""
    tip = math.radians(60)                      # this arm cannot hold its hand level so low, so tip it down
    facing = np.array([[math.cos(tip), 0, math.sin(tip)], [0, 1, 0], [-math.sin(tip), 0, math.cos(tip)]]) @ hand_pose(0, 0)[1]
    a = math.radians(slant)
    slanted = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    facing = slanted @ facing
    hold = slanted @ [0.60, 0, 0.25]            # hand relative to base: mostly the base does the travelling
    stand = np.array(body.m.body("link0").pos)
    grip_at = target + [0, 0, 0.006]     # a little high, to keep the fingertips off the shelf
    outside = grip_at - slanted @ [0.65, 0, 0]
    start, turned, base = body.here

    def level(position):                        # hand here, base behind it
        return position, facing, position - hold - stand

    quats = [np.zeros(4), np.zeros(4)]
    for q, r in zip(quats, (turned, facing)):
        mujoco.mju_mat2Quat(q, r.flatten())

    def round_the_door(s):
        q, r = quats[0] * (1 - s) + quats[1] * s * np.sign(quats[0] @ quats[1]), np.zeros(9)
        mujoco.mju_normalize4(q)
        mujoco.mju_quat2Mat(r, q)
        _, _, goal = level(outside)
        return start + (outside - start) * s, r.reshape(3, 3), base + (goal - base) * s

    def empty(word):
        return lambda: word if body.gap < APPLE_R else None

    along = lambda a, b: lambda s: level(a + (b - a) * s)
    raised, high = np.array([0, 0, 0.04]), np.array([0, 0, 0.20])
    body.go(2.0, round_the_door)
    body.go(2.0, along(outside, grip_at))
    body.m.actuator_forcerange[7] = [-2 * GENTLE, 2 * GENTLE]
    body.go(0.6, closed=True)
    if empty("missed")():
        return "missed"
    return (body.go(0.6, along(grip_at, grip_at + raised), closed=True, watch=empty("dropped"))
            or body.go(2.0, along(grip_at + raised, outside + raised), closed=True, watch=empty("dropped"))
            or body.go(1.2, along(outside + raised, outside + high), closed=True, watch=empty("dropped"))
            or "fetched")


def tip_of(m, d):
    hand = m.body("hand").id
    return d.xpos[hand] + REACH * d.xmat[hand].reshape(3, 3)[:, 2]


PICKED = {
    "fetched": "Got it, here's your apple.",
    "dropped": "I had the apple, but it slipped out of my fingers.",
    "missed": "I reached for the apple, but my fingers came up empty.",
}

LIMITS = {
    "mass": ("door weight, kg", [3, 10, 20, 40, 80, 160]),
    "catch": ("magnetic catch, newtons", [10, 20, 30, 40, 60, 80]),
    "hinge_friction": ("stiff hinge, newton metres", [0.3, 2, 5, 10, 15, 20]),
    "grip": ("grip on the handle (friction)", [0.6, 0.4, 0.3, 0.2, 0.1, 0.05]),
    "handle_error": ("handle not where expected, metres", [0, 0.01, 0.02, 0.03, 0.04, 0.08]),
    "apple_mass": ("apple weight, kg", [0.15, 0.3, 0.6, 0.9, 1.2, 2.4]),
    "apple_grip": ("grip on the apple (friction)", [0.5, 0.3, 0.2, 0.1, 0.05, 0.02]),
}


def find_limits():
    """Change one thing at a time, keeping the rest of the door ordinary."""
    doors = [replace(Door(), **{name: v}) for name, (_, values) in LIMITS.items() for v in values]
    with ProcessPoolExecutor(6) as pool:
        results = iter(list(pool.map(partial(attempt, then="fetch"), doors)))
    for name, (label, values) in LIMITS.items():
        print(f"\n{label}")
        for v in values:
            r = next(results)
            print(f"  {v:>6}  {r.outcome:<8} {r.angle:5.1f} degrees   apple {r.apple:<8} pull {r.pull:4.1f} N, load {r.load:4.1f} N")


def film(door: Door, path: Path, fps=12) -> Result:
    from PIL import Image, ImageDraw, ImageFont
    camera = mujoco.MjvCamera()
    camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = [-0.3, -0.1, 0.5], 1.75, 60, -22
    font, frames, renderer = ImageFont.load_default(18), [], None

    def shoot(m, d):
        nonlocal renderer
        if d.time * fps < len(frames):
            return
        renderer = renderer or mujoco.Renderer(m, 480, 640)
        renderer.update_scene(d, camera)
        picture = Image.fromarray(renderer.render())
        angle = max(0, math.degrees(d.qpos[m.joint("hinge").qposadr[0]]))
        ImageDraw.Draw(picture).text((16, 14), f"Door open: {angle:.0f} degrees", fill="#16303c", font=font)
        frames.append(picture)

    result = attempt(door, frame=shoot, then="fetch")
    said = PICKED.get(result.apple, result.say)
    for picture in frames[-fps:]:
        ImageDraw.Draw(picture).text((16, 440), said, fill="#16303c", font=font)
    frames[0].save(path, save_all=True, append_images=frames[1:] + [frames[-1]] * fps, duration=1000 // fps, loop=0)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Open a cabinet and take out the apple with a simulated robot arm.")
    parser.add_argument("--limits", action="store_true", help="make the errand harder until the arm fails")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("door.gif"))
    for name, (label, _) in LIMITS.items():
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(Door(), name), help=label)
    args = parser.parse_args()
    if args.limits:
        find_limits()
    else:
        result = film(Door(**{name: getattr(args, name) for name in LIMITS}), args.out)
        print(f"{result.outcome}: the door opened {result.angle:.0f} degrees. Saved {args.out}")
        print(f'Robot: "{PICKED.get(result.apple, result.say)}"')
