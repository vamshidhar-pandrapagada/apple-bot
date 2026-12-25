"""The robot's eyes: one colour-and-distance camera on a mast that moves with its base, and can turn its head.

Everything here is worked out from the picture. The simulator's own record of where things are is
never read; the only givens are the sizes in sizes.py and which cabinet the robot is parked at.
All positions are measured from that cabinet's hinge, at the height of the middle of its door.
"""
import math
import sys
from dataclasses import dataclass

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from sizes import APPLE_R, HANDLE_OUT, HANDLE_R, HEIGHT, THICK, WIDTH


def warn(message):
    """Macs always get a warning about slightly coarser distances. That is allowed for, so pass on only the others."""
    text = message.decode() if isinstance(message, bytes) else str(message)
    if "ARB_clip_control" not in text:
        print("MuJoCo:", text, file=sys.stderr)


mujoco.set_mju_user_warning(warn)

W, H, FOV = 640, 480, 50.0
SHELF = -HEIGHT / 2 + 0.018                   # height of the shelf, from the middle of the door
MOUNT = np.array([-0.12, -0.42, 0.70])        # from the base of the arm


def facing(towards):
    """Which way is forward, right and up for a camera looking in this direction, held level."""
    forward = np.asarray(towards) / np.linalg.norm(towards)
    right = np.cross(forward, [0, 0, 1]) / np.linalg.norm(np.cross(forward, [0, 0, 1]))
    return forward, right, np.cross(right, forward)


AHEAD = np.array([0.92, 0.12, -0.23])         # where it looks unless it turns its head


def mast() -> str:
    """The camera and what holds it up, as MuJoCo XML to go inside the robot's base."""
    x, y, z = MOUNT
    _, right, up = facing(AHEAD)
    look = lambda role: f'type="capsule" rgba=".95 .95 .95 1" mass="0" contype="0" conaffinity="0" {role}'
    return (f'<camera name="eye" pos="{x} {y} {z}" fovy="{FOV}" xyaxes="{" ".join(map(str, [*right, *up]))}"/>'
            f'<geom name="mast_foot" {look("")} size=".015" fromto="0 0 0 {x} {y} 0"/>'
            f'<geom name="mast" {look("")} size=".015" fromto="{x} {y} 0 {x} {y} {z - .05}"/>'
            f'<geom name="eye" type="box" size=".03 .045 .025" mass="0" contype="0" conaffinity="0" pos="{x - .04} {y} {z}" rgba="1 .7 .15 1"/>')


@dataclass
class Thing:
    """Something on the shelf, as measured in the picture."""
    middle: np.ndarray
    wide: float                               # metres
    tall: float                               # height in the picture, as a share of its width
    filled: float                             # share of its box it fills: a disc fills 0.79, a square 1
    colour: np.ndarray
    box: tuple                                # left, top, right, bottom, as shares of the picture


class Eyes:
    def __init__(self, model, mount_at, seed=0):
        """`mount_at` is where the base stands when its rails read zero, relative to the hinge."""
        self.rng = np.random.default_rng(seed)
        self.model, self.renderer = model, mujoco.Renderer(model, H, W)
        self.home = np.asarray(mount_at) + MOUNT
        # Nobody bolts a camera on perfectly, and distance sensors read slightly long or short.
        self.tilt = np.radians(self.rng.normal(0, 0.15, 3))
        self.stretch = 1 + self.rng.normal(0, 0.003)
        self.head = facing(AHEAD)
        self.picture = None                   # last picture, with what was found drawn on it

    def close(self):
        self.renderer.close()

    def turn(self, point=None, rails=(0, 0, 0)):
        """Turn the head to face a point, from where the base stands. With no point, look ahead again."""
        self.head = facing(AHEAD if point is None else point - (self.home + rails))
        forward, right, up = self.head
        mujoco.mju_mat2Quat(self.model.cam_quat[self.model.camera("eye").id], np.column_stack([right, up, -forward]).flatten())

    def look(self, data, rails):
        """Take a picture. `rails` is how far the base has moved, which the robot knows."""
        r, self.data = self.renderer, data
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
        self.gain = min(max(1.0, 200 / max(bright, 1)), 6.0)
        self.rgb = np.clip(self.gain * (soft + self.rng.normal(0, 3, soft.shape)), 0, 255)
        depth = depth * self.stretch * (1 + self.rng.normal(0, 0.003, depth.shape))
        focal = H / 2 / math.tan(math.radians(FOV) / 2)
        across = (np.arange(W) - W / 2 + 0.5) / focal
        down = (np.arange(H) - H / 2 + 0.5) / focal
        forward, right, up = self.head
        ray = forward + across[None, :, None] * right - down[:, None, None] * up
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

    def things(self) -> list["Thing"]:
        """Everything on the shelf that would fit in the hand, whatever its colour, left to right.
        Found by distance alone: what stands clear of the shelf and the walls."""
        if self.dark:
            return []
        x, y, z = np.moveaxis(self.points, 2, 0)
        loose = (x > 0.0) & (x < 0.345) & (y > -0.366) & (y < -0.034) & (z > SHELF + 0.012) & (z < HEIGHT / 2 - 0.05)
        found, todo = [], set(zip(*map(np.ndarray.tolist, np.nonzero(loose))))
        while todo:                               # gather pixels that touch and are at much the same distance
            patch = [todo.pop()]
            for row, col in patch:
                for near in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                    if near in todo and abs(self.depth[near] - self.depth[row, col]) < 0.02:
                        todo.remove(near)
                        patch.append(near)
            if len(patch) < 60:
                continue
            rows, cols = np.array(patch).T
            front = self.points[rows, cols]
            wide = (np.ptp(cols) + 1) * np.median(self.depth[rows, cols]) / self.focal
            if not 0.02 < wide < 0.095 or front[:, 2].min() > SHELF + 0.03:    # wrong size, or not on the shelf
                continue
            # Take it to be a ball this wide, and slide the ball until its surface fits the points seen.
            towards = front.mean(0) - self.at
            middle = front.mean(0) + towards / np.linalg.norm(towards) * wide / 3
            for _ in range(20):
                out = front - middle
                far = np.linalg.norm(out, axis=1, keepdims=True)
                middle = middle + 1.5 * ((far - wide / 2) * out / far).mean(0)
            found.append(Thing(middle, wide, (np.ptp(rows) + 1) / (np.ptp(cols) + 1),
                               len(rows) / ((np.ptp(rows) + 1) * (np.ptp(cols) + 1)), self.rgb[rows, cols].mean(0),
                               (cols.min() / W, rows.min() / H, (cols.max() + 1) / W, (rows.max() + 1) / H)))
        return sorted(found, key=lambda t: t.box[0])

    def vantage(self, things, looked_from, can_go, in_view) -> np.ndarray | None:
        """Where to move the base, as rail positions, to see these things from a direction as far as possible
        from every direction so far, with nothing in the way. `can_go(move)` says whether the robot fits there,
        and `in_view(move, eye, point)` whether its own arm leaves it a clear view. None if nowhere gives much of a new view."""
        best, spot = 15.0, None                   # degrees; less than this is hardly a new view
        # Far to the left is no use, because the open door blocks the view.
        for move in np.array(np.meshgrid((0, .1, .2, .3, .4), (.1, 0, -.1, -.2, -.3, -.4, -.5, -.6), (0, .2, .4, .6))).reshape(3, -1).T:
            if not can_go(move):
                continue
            eye, score = self.home + move, 0.0
            for t in things:
                sight = t.middle - eye
                away = np.linalg.norm(sight)
                # Where the lines to its right edge and its top pass the front of the cabinet.
                share = (THICK - eye[0]) / sight[0]
                right = eye + share * (t.middle - [0, t.wide / 2, 0] - eye)
                top = eye + share * (t.middle + [0, 0, t.wide / 2] - eye)
                hidden = right[1] < -WIDTH + 0.02 or top[2] > HEIGHT / 2 - 0.02
                for o in things:
                    if o is not t and np.linalg.norm(o.middle - eye) < away:
                        hidden |= np.linalg.norm(np.cross(sight / away, o.middle - eye)) < 0.4 * (t.wide + o.wide)
                if not hidden and in_view(move, eye, t.middle):
                    score += min(math.degrees(math.acos(min(1.0, sight @ (t.middle - p) / away / np.linalg.norm(t.middle - p))))
                                 for p in looked_from) / len(things)
            if score > best:
                best, spot = score, move
        return spot

    def match(self, things) -> dict[int, "Thing"]:
        """The same things again in the latest picture, by where they are: {number: thing}."""
        seen, same = self.things(), {}
        for n, old in enumerate(things):
            near = min(seen, key=lambda t: np.linalg.norm(t.middle - old.middle), default=None)
            if near and np.linalg.norm(near.middle - old.middle) < 0.03:
                same[n] = near
        return same

    def close_up(self, things, numbers=None) -> Image.Image:
        """A sharper photo of the shelf from the same spot, with each thing boxed and numbered."""
        self.numbers = list(range(len(things)) if numbers is None else numbers)
        sharp = mujoco.Renderer(self.model, 2 * H, 2 * W)
        sharp.update_scene(self.data, camera="eye")
        soft = np.asarray(Image.fromarray(sharp.render()).filter(ImageFilter.GaussianBlur(0.8)), float)
        sharp.close()
        photo = Image.fromarray(np.clip(self.gain * (soft + self.rng.normal(0, 3, soft.shape)), 0, 255).astype(np.uint8))
        size, boxes = np.array([2 * W, 2 * H] * 2), np.array([t.box for t in things])
        left, top = (boxes[:, :2].min(0) * size[:2]) - 90
        right, bottom = (boxes[:, 2:].max(0) * size[:2]) + 90
        left, top, right, bottom = (int(v) for v in (max(left, 0), max(top, 0), min(right, 2 * W), min(bottom, 2 * H)))
        photo = photo.crop((left, top, right, bottom)).resize((3 * (right - left), 3 * (bottom - top)), Image.LANCZOS)
        # Leave room round each thing: stalks and leaves tell more than the skin does.
        self.places = [[3 * (v - o) + m for v, o, m in zip(box, (left, top) * 2, (-22, -45, 22, 22))] for box in boxes * size]
        self.picture = photo.copy()
        pen, font = ImageDraw.Draw(photo), ImageFont.load_default(44)
        for n, place in zip(self.numbers, self.places):
            pen.rectangle(place, outline="#ffb627", width=4)
            pen.text((place[0], place[1] - 54), str(n + 1), fill="#ffb627", font=font, stroke_width=3, stroke_fill="#16303c")
        return photo

    def label(self, chosen, names):
        """Write on the close-up what each thing was taken to be, for the person watching."""
        pen, font = ImageDraw.Draw(self.picture), ImageFont.load_default(52)
        for i, place in zip(self.numbers, self.places):
            colour = "#ffb627" if i == chosen else "#16303c"
            pen.rectangle(place, outline=colour, width=8)
            if names:
                pen.text((place[0], place[1] - 62), names[i], fill=colour, font=font, stroke_width=4,
                         stroke_fill="#16303c" if i == chosen else "#ffffff")


def by_rule(things, photos):
    """Choose without any understanding: the one thing that is red, round and apple-sized. A tomato fools it."""
    def fits(t):
        red, green, blue = t.colour
        return (red > 1.5 * green and red > 1.5 * blue and abs(t.wide - 2 * APPLE_R) < 0.014
                and 0.65 < t.tall < 1.4 and 0.62 < t.filled < 0.88)
    likely = [i for i, t in enumerate(things) if fits(t)]
    return (likely[0] if len(likely) == 1 else None), [], False
