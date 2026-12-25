"""The robot's eyes: one colour-and-distance camera on a mast that moves with its base.

Everything here is worked out from the picture. The simulator's own record of where things are is
never read; the only givens are the sizes in sizes.py and which cabinet the robot is parked at.
All positions are measured from that cabinet's hinge, at the height of the middle of its door.
"""
import math
import sys

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from sizes import APPLE_R, HANDLE_OUT, HANDLE_R, HEIGHT, THICK, WIDTH


def warn(message):
    """Macs always get a warning about slightly coarser distances. That is allowed for, so pass on only the others."""
    text = message.decode() if isinstance(message, bytes) else str(message)
    if "ARB_clip_control" not in text:
        print("MuJoCo:", text, file=sys.stderr)


mujoco.set_mju_user_warning(warn)

W, H, FOV = 640, 480, 50.0
MOUNT = np.array([-0.12, -0.42, 0.70])        # from the base of the arm
FORWARD = np.array([0.92, 0.12, -0.23]) / np.linalg.norm([0.92, 0.12, -0.23])
RIGHT = np.cross(FORWARD, [0, 0, 1]) / np.linalg.norm(np.cross(FORWARD, [0, 0, 1]))
UP = np.cross(RIGHT, FORWARD)


def mast() -> str:
    """The camera and what holds it up, as MuJoCo XML to go inside the robot's base."""
    x, y, z = MOUNT
    look = lambda role: f'type="capsule" rgba=".95 .95 .95 1" mass="0" contype="0" conaffinity="0" {role}'
    return (f'<camera name="eye" pos="{x} {y} {z}" fovy="{FOV}" xyaxes="{" ".join(map(str, [*RIGHT, *UP]))}"/>'
            f'<geom name="mast_foot" {look("")} size=".015" fromto="0 0 0 {x} {y} 0"/>'
            f'<geom name="mast" {look("")} size=".015" fromto="{x} {y} 0 {x} {y} {z - .05}"/>'
            f'<geom name="eye" type="box" size=".03 .045 .025" mass="0" contype="0" conaffinity="0" pos="{x - .04} {y} {z}" rgba="1 .7 .15 1"/>')


class Eyes:
    def __init__(self, model, mount_at, seed=0):
        """`mount_at` is where the base stands when its rails read zero, relative to the hinge."""
        self.rng = np.random.default_rng(seed)
        self.renderer = mujoco.Renderer(model, H, W)
        self.home = np.asarray(mount_at) + MOUNT
        # Nobody bolts a camera on perfectly, and distance sensors read slightly long or short.
        self.tilt = np.radians(self.rng.normal(0, 0.15, 3))
        self.stretch = 1 + self.rng.normal(0, 0.003)
        self.picture = None                   # last picture, with what was found drawn on it

    def close(self):
        self.renderer.close()

    def look(self, data, rails):
        """Take a picture. `rails` is how far the base has moved, which the robot knows."""
        r = self.renderer
        r.update_scene(data, camera="eye")
        sharp = Image.fromarray(r.render())
        r.enable_depth_rendering()
        r.update_scene(data, camera="eye")
        depth = r.render().astype(float)
        r.disable_depth_rendering()
        soft = np.asarray(sharp.filter(ImageFilter.GaussianBlur(0.8)), float)
        # Like any camera, it brightens a dim picture, which brightens the speckle too.
        bright = np.percentile(soft, 95)
        self.dark = bright < 40
        gain = min(max(1.0, 200 / max(bright, 1)), 6.0)
        self.rgb = np.clip(gain * (soft + self.rng.normal(0, 3, soft.shape)), 0, 255)
        depth = depth * self.stretch * (1 + self.rng.normal(0, 0.003, depth.shape))
        focal = H / 2 / math.tan(math.radians(FOV) / 2)
        across = (np.arange(W) - W / 2 + 0.5) / focal
        down = (np.arange(H) - H / 2 + 0.5) / focal
        ray = FORWARD + across[None, :, None] * RIGHT - down[:, None, None] * UP
        self.at = self.home + np.asarray(rails)
        ray = ray + np.cross(self.tilt, ray)
        self.points = self.at + depth[..., None] * ray
        self.depth, self.focal = depth, focal
        self.picture = Image.fromarray(self.rgb.astype(np.uint8))

    def mark(self, mask, colour="#ffb627"):
        rows, cols = np.nonzero(mask)
        ImageDraw.Draw(self.picture).rectangle(
            [cols.min() - 6, rows.min() - 6, cols.max() + 6, rows.max() + 6], outline=colour, width=4)

    def along_door(self, angle):
        """Every point as (distance from the hinge along the door, distance out from its front)."""
        c, s = math.cos(angle), math.sin(angle)
        x, y = self.points[..., 0], self.points[..., 1]
        return -s * x - c * y, -c * x + s * y

    def door_angle(self) -> float | None:
        """How far open the door is, in radians: the angle at which most blue paint lines up with a door."""
        if self.dark:
            return None
        red, blue = self.rgb[..., 0], self.rgb[..., 2]
        paint = (blue > 1.5 * red) & (blue - red > 18) & (abs(self.points[..., 2]) < HEIGHT / 2 - 0.02)
        paint &= np.linalg.norm(self.points[..., :2], axis=2) < WIDTH + 0.05
        x, y = self.points[paint][:, 0], self.points[paint][:, 1]
        if len(x) < 400:
            return None

        def fit(angle, slack):
            c, s = math.cos(angle), math.sin(angle)
            along, out = -s * x - c * y, -c * x + s * y
            # Which face shows depends on which side of the door the camera is.
            face = 0.0 if -c * self.at[0] + s * self.at[1] > 0 else -THICK
            return (along > 0.03) & (along < WIDTH - 0.01) & (abs(out - face) < slack)

        coarse = max(np.radians(np.arange(0, 105, 1.0)), key=lambda a: fit(a, 0.010).sum())
        best = max(coarse + np.radians(np.arange(-1.5, 1.6, 0.25)), key=lambda a: fit(a, 0.005).sum())
        return max(0.0, float(best)) if fit(best, 0.010).sum() > 300 else None

    def handle(self, angle) -> tuple[float, float] | None:
        """Where the handle is: how far from the hinge, and how far round the door has carried it, in radians.
        It is a pale upright bar standing out from the door, whose rough `angle` says where to search."""
        along, out = self.along_door(angle)
        low, high = self.rgb.min(2), self.rgb.max(2)
        bar = (low > 90) & (high - low < 50) & (abs(out - HANDLE_OUT) < 0.02)
        bar &= (along > 0.04) & (along < WIDTH + 0.01) & (abs(self.points[..., 2]) < 0.10)
        if bar.sum() < 40:
            return None
        middle = np.median(along[bar])
        bar &= abs(along - middle) < 0.015
        if bar.sum() < 40 or np.ptp(self.points[..., 2][bar]) < 0.10:
            return None
        self.mark(bar)
        # Aim at the bar itself, not at where the door's angle suggests, or small errors add up.
        towards = self.points[bar].mean(0) - self.at
        x, y = (np.median(self.points[bar], axis=0) + HANDLE_R * towards / np.linalg.norm(towards))[:2]
        radius = math.sqrt(max(x * x + y * y - HANDLE_OUT ** 2, 0))
        return radius, math.atan2(-x, -y) - math.atan2(HANDLE_OUT, radius)

    def apple(self) -> np.ndarray | None:
        """The middle of the apple: something red, round, and the size of an apple."""
        if self.dark:
            return None
        red, green, blue = np.moveaxis(self.rgb, 2, 0)
        mask = (red > 60) & (red > 1.8 * green) & (red > 1.8 * blue)
        if mask.sum() < 60:
            return None
        rows, cols = np.nonzero(mask)
        distance = np.median(self.depth[mask])
        reach = 1.6 * APPLE_R / distance * self.focal     # in pixels; ignore red specks further away
        near = np.hypot(rows - np.median(rows), cols - np.median(cols)) < reach
        rows, cols = rows[near], cols[near]
        tall, wide = np.ptp(rows) + 1, np.ptp(cols) + 1
        size = max(tall, wide) * distance / self.focal
        filled = len(rows) / (tall * wide)                # a disc fills 79% of the square around it, a box 100%
        if not (abs(size - 2 * APPLE_R) < 0.012 and 0.85 < tall / wide < 1.18 and 0.70 < filled < 0.87):
            return None
        front = self.points[rows, cols]
        towards = front.mean(0) - self.at
        towards /= np.linalg.norm(towards)
        # The surface seen averages two thirds of a radius in front of the middle.
        found = np.zeros_like(mask)
        found[rows, cols] = True
        self.mark(found)
        return front.mean(0) + towards * APPLE_R * 2 / 3
