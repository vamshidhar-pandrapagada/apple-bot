"""What the apple and tomato look like, as MuJoCo XML. Underneath, each is a simple solid shape for the physics."""
import io
import math

import numpy as np
from PIL import Image, ImageFilter

from sizes import APPLE_R

LOOKS = 'mass="0" contype="0" conaffinity="0"'    # for show: weighs nothing and touches nothing


def skin() -> bytes:
    """Apple skin: red with yellow streaks running from stalk to base, yellower in the dimple."""
    rng = np.random.default_rng(7)
    streaks = np.asarray(Image.fromarray((rng.random((1, 256)) * 255).astype(np.uint8)).filter(
        ImageFilter.GaussianBlur(1.6)), float)[0]
    streaks = (streaks - streaks.min()) / np.ptp(streaks)
    down = np.linspace(0, 1, 256)[:, None]
    yellow = np.clip(streaks[None, :] ** 2 * 0.55 + np.exp(-down / 0.10) * 0.9 + rng.normal(0, 0.03, (256, 256)), 0, 1)[..., None]
    out = io.BytesIO()
    Image.fromarray((np.array([176, 32, 34]) * (1 - yellow) + np.array([214, 176, 84]) * yellow).astype(np.uint8)).save(out, "PNG")
    return out.getvalue()


def apple_shape(rings=28, sides=40) -> str:
    """A ball with a dimple at the stalk, a smaller one at the base, and slightly narrower below."""
    points, uv, faces = [], [], []
    for i in range(rings + 1):
        a = math.pi * i / rings                   # 0 at the stalk, pi at the base
        r = APPLE_R * (1 - 0.34 * math.exp(-(a / 0.36) ** 2) - 0.14 * math.exp(-((math.pi - a) / 0.3) ** 2))
        across, up = r * math.sin(a) * (1 - 0.05 * (1 - math.cos(a)) / 2), r * math.cos(a)
        for j in range(sides + 1):
            b = 2 * math.pi * j / sides
            points += [across * math.cos(b), across * math.sin(b), up]
            uv += [j / sides, 1 - i / rings]
    row = sides + 1
    for i in range(rings):
        for j in range(sides):
            p, q = i * row + j, (i + 1) * row + j
            faces += ([p, q, q + 1] if i < rings - 1 else []) + ([p, q + 1, p + 1] if i else [])
    text = lambda values: " ".join(f"{v:.5g}" for v in values)
    return f'<mesh name="apple" inertia="shell" vertex="{text(points)}" texcoord="{text(uv)}" face="{text(faces)}"/>'


ASSETS = {"apple_skin.png": skin()}
XML = ('<texture name="apple_skin" type="2d" file="apple_skin.png"/>'
       '<material name="apple_skin" texture="apple_skin" specular=".35" shininess=".4"/>' + apple_shape())
APPLE = (f'<geom name="apple_look" type="mesh" mesh="apple" material="apple_skin" {LOOKS}/>'
         f'<geom type="capsule" size=".0014" fromto="0 0 .020 .003 .004 .042" rgba=".32 .21 .12 1" {LOOKS}/>')
TOMATO = (f'<geom type="capsule" size=".0025" fromto="0 0 .028 .001 0 .038" rgba=".3 .5 .16 1" {LOOKS}/>'
          + "".join(f'<geom type="ellipsoid" size=".012 .0035 .0015" pos="{.011 * math.cos(a)} {.011 * math.sin(a)} .0305" '
                    f'euler="0 .14 {a}" rgba=".24 .48 .14 1" {LOOKS}/>'
                    for a in (0.3 + 2 * math.pi * i / 5 for i in range(5))))
