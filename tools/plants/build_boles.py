# build_boles.py - the lower trunks of the woods' oaks as bark that is really there: furrows and ridges, roots that
# spread into the ground, burrs and the scars of lost limbs, in some 120,000 triangles each, in patches at every level
# of detail (game/core/patches.h), so that near by all of it is drawn and further off only what shows.
#
# Run (Python 3 with numpy and Pillow and the Blender module `bpy`, which build_oak.py wants, and a C++ compiler as
# `c++`; about a minute):
#
#     python3 tools/plants/build_boles.py
#
# Output: game/assets/models/<tree>bole_N.patches and .glb, _mid.glb, _far.glb (for what doesn't take patches).
#
# A bole is a sleeve round the trunk of the tree of the same number (build_oak.py), which stays as it is inside it: it
# starts under the ground and its bark sinks into the trunk's above the lowest limbs, so the crown, the far twins and the
# impostors need nothing of it (scenery.cpp putTree stands one round each tree near the way).
#
# Its bark is the trees' own scan (Poly Haven, CC0; bark_strips.py), whose height map moves the surface here where
# elsewhere the pixel shader only makes it look so (d3d12/bark.hlsli). So that the shader can tell the two apart, a
# bole's v lies one whole atlas higher (-1..0, which reads the same texels): a strip of its own in core/bark.h, with no
# relief. The normals are the trunk's shape without the furrows: those are in the scan's normal map already.
import math
import os
import struct
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_deadwood as dw  # noqa: E402
import build_oak as bo  # noqa: E402
import build_utah as bu  # noqa: E402

LEVELS = (2600, 900, 300)
TOP = 6.4       # metres up the trunk at most (past the lowest limbs, which come out through it)
UNDER = 0.55    # and down into the ground, which may slope
COLS, ROWS = 240, 262
WRAPS = 2       # times the scan goes round (life size would be 3.5: an old oak's furrows are broad)
RELIEF = 0.055  # metres from the furrows' bottoms to the ridges' tops
TREES = {"oak": ("oak", "jolcham_oak_bark_01", bo.OAKS)}  # bole's tree: its atlas, its bark's scan, its shapes


def height_map(asset):
    """The scan's heights, 0 to 1 between its 2nd and 98th hundredths, smoothed to what the mesh can hold."""
    maps, _, _ = bu._scan_maps(asset)
    h = np.asarray(maps["Displacement"], np.float32)
    h = h if h.ndim == 2 else h[..., 0]
    w = COLS // WRAPS * 2
    im = Image.fromarray(h, "F").resize((w, w * h.shape[0] // h.shape[1]), Image.BOX)
    h = np.asarray(im)
    lo, hi = np.percentile(h, (2, 98))
    return np.clip((h - lo) / (hi - lo), 0, 1), maps["Diffuse"].shape[0] / maps["Diffuse"].shape[1]


def sample(h, u, v):
    """Bilinear, wrapping both ways."""
    y, x = v * h.shape[0] - 0.5, u * h.shape[1] - 0.5
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    a, b = y - i, x - j
    p = lambda di, dj: h[(i + di) % h.shape[0], (j + dj) % h.shape[1]]
    return (p(0, 0) * (1 - b) + p(0, 1) * b) * (1 - a) + (p(1, 0) * (1 - b) + p(1, 1) * b) * a


def rough(q, seed):
    """Smooth noise at points, 0 to 1."""
    return np.asarray(dw.noise(q.reshape(-1, 3), seed)).reshape(q.shape[:-1])


def turnings(rng, n):
    """n directions round the trunk, unevenly spaced."""
    a = (np.arange(n) + rng.uniform(-0.28, 0.28, n)) / n
    return 2 * np.pi * (a + rng.random())


def apart(a, b):
    return (a - b + np.pi) % (2 * np.pi) - np.pi


class Bole:
    def __init__(self, P):
        rng = np.random.default_rng(P["seed"] + 77)
        sk = bo.grow(P)
        trunk = sk[0]["secs"]
        self.at, self.r = np.array([s[0] for s in trunk]), np.array([s[2] for s in trunk])
        self.flare = P["flare"]
        # The roots: where they leave the trunk, how far they stand out, how broad they are, how high they run up it.
        n = int(rng.integers(6, 8))
        self.roots = list(zip(turnings(rng, n), rng.uniform(0.2, 0.46, n), rng.uniform(0.14, 0.24, n), rng.uniform(0.16, 0.42, n), rng.uniform(-0.5, 0.5, n)))
        # The flutes that carry on up from them.
        self.flutes = list(zip(turnings(rng, 5), rng.uniform(0.02, 0.05, 5), rng.uniform(0.3, 0.5, 5), rng.uniform(-0.12, 0.12, 5)))
        # Burrs: (direction, height, how far out, how wide), and a lost limb's scar, healed round its rim.
        self.burrs = [(rng.uniform(0, 2 * np.pi), rng.uniform(0.9, 3.4), rng.uniform(0.07, 0.17), rng.uniform(0.13, 0.27)) for _ in range(int(rng.integers(2, 5)))]
        self.scars = [(rng.uniform(0, 2 * np.pi), rng.uniform(1.5, 3.0), rng.uniform(0.13, 0.2)) for _ in range(int(rng.integers(1, 3)))]
        self.limbs = [(b["secs"][0][0], b["secs"][1][0] - b["secs"][0][0], b["secs"][0][2]) for b in sk
                      if b["level"] == 1 and b["parent"] == 0 and b["secs"][0][0][1] < TOP + 1]
        self.seed = P["seed"]
        self.top = min(TOP, float(self.at[-1, 1]) - 0.05)

    def trunk(self, y):
        c = np.stack([np.interp(y, self.at[:, 1], self.at[:, k]) for k in (0, 2)], -1)
        low = np.maximum(y, 0)
        r = np.interp(y, self.at[:, 1], self.r) * (1 + self.flare * np.exp(-low / 0.4) + 0.06 * np.exp(-low / 1.5))
        return c, r

    def shape(self, a, y):
        """The surface without its bark, at direction a and height y: points."""
        c, r = self.trunk(y)
        low = np.maximum(y, 0)
        out = np.full(a.shape, 0.012)
        for at, far, wide, high, bend in self.roots:
            d = apart(a, at + bend * np.exp(-low / 0.35)) / (wide * (1.35 - 0.35 * np.exp(-low / 0.4)))
            out = out + far * np.exp(-d * d) * np.exp(-low / high) * (1 + 0.8 * np.maximum(-y, 0))
        for at, far, wide, turn in self.flutes:
            d = apart(a, at + turn * y) / wide
            out = out + far * np.exp(-d * d) * np.exp(-low / 2.2)
        x = np.stack([np.cos(a), np.sin(a)], -1)
        for at, up, far, wide in self.burrs:
            d2 = (apart(a, at) * r) ** 2 + (y - up) ** 2 * 0.8
            q = np.stack([x[..., 0] * r, y, x[..., 1] * r], -1)
            knob = 0.6 + 0.8 * rough(q * 14, self.seed)
            out = out + far * np.exp(-((d2 / wide ** 2) ** 1.4)) * knob
        for at, up, wide in self.scars:
            d = np.sqrt((apart(a, at) * r) ** 2 + ((y - up) * 0.8) ** 2) / wide
            out = out + 0.075 * np.exp(-((d - 0.85) / 0.33) ** 2) - 0.004 * np.exp(-d ** 4)
        q = np.stack([x[..., 0] * r, y * 0.6, x[..., 1] * r], -1)
        out = out + 0.05 * (rough(q * 3.1, self.seed + 1) - 0.5) + 0.03 * (rough(q * 7.3, self.seed + 2) - 0.5)
        p = np.stack([c[..., 0] + x[..., 0] * r, y, c[..., 1] + x[..., 1] * r], -1)
        for o, d, lr in self.limbs:  # the collar a limb grows out of
            d = d / np.linalg.norm(d)
            w = p - o
            along = np.maximum((w * d).sum(-1), 0)
            off = np.linalg.norm(w - along[..., None] * d, axis=-1)
            out = out + 0.5 * lr * np.exp(-((off / (1.25 * lr)) ** 2)) * (along > 0)
        thin = np.clip((self.top - 0.5 - y) / 1.7, 0, 1)
        out = np.maximum(out, 0.008) * thin * thin * (3 - 2 * thin)
        return np.stack([c[..., 0] + x[..., 0] * (r + out), y, c[..., 1] + x[..., 1] * (r + out)], -1)

    def dive(self, a, y):
        """How far its bark has sunk into the trunk's own towards the top: the furrows first and the ridges last, so
        that it ends in ragged tongues, not in a ring."""
        q = np.stack([np.cos(a) * 4.5, y * 0.8, np.sin(a) * 4.5], -1)
        t = np.clip((y - (self.top - 1.5) + 0.9 * (rough(q, self.seed + 3) - 0.5)) / 1.15, 0, 1)
        t = np.where(y > self.top - 0.1, 1, t)
        return (RELIEF + 0.045) * t

    def mesh(self, heights, aspect):
        """Vertices, normals, where on the bark (0..1 across it and up it), triangles."""
        # (Rows closer together near the ground, where the roots are.)
        t = np.linspace(0, 1, ROWS + 1)
        ys = -UNDER + (self.top + UNDER) * (0.6 * t + 0.4 * t ** 2)
        r = float(np.mean(self.trunk(np.linspace(0.8, 3.5, 20))[1]))
        tall = 2 * math.pi * r / WRAPS * aspect  # metres of trunk the scan's height is
        # (Along the roots' slope, not straight up.)
        round_ = np.linspace(0, 2 * np.pi, 73)[:-1]
        far = np.array([np.linalg.norm(self.shape(round_, np.full(72, y))[:, [0, 2]], axis=1).mean() for y in ys])
        v = np.concatenate([[0], np.cumsum(np.hypot(np.diff(ys), np.diff(far)))]) / tall + 0.1
        for k in range(1, int(v[-1]) + 1):  # (a row just where the scan starts again)
            i = int(np.argmin(np.abs(v - k)))
            v[i] = k
        per = COLS // WRAPS
        out = [[], [], [], []]
        base = 0
        cuts = [0] + [int(np.argmin(np.abs(v - k))) for k in range(1, int(v[-1]) + 1)] + [ROWS]
        for lo, hi in zip(cuts, cuts[1:]):
            if hi <= lo:
                continue
            for w in range(WRAPS):
                j, i = np.meshgrid(np.arange(per + 1), np.arange(lo, hi + 1))
                a, y = 2 * np.pi * ((w * per + j) % COLS) / COLS, ys[i]  # (round again to the very same points)
                p = self.shape(a, y)
                e = 0.004
                da = self.shape(a + e, y) - self.shape(a - e, y)
                dy = self.shape(a, y + e) - self.shape(a, y - e)
                n = np.cross(dy, da)
                n /= np.linalg.norm(n, axis=-1, keepdims=True)
                u, up = j / per, v[i]
                h = sample(heights, u % 1, -up % 1)
                p = p + n * (RELIEF * h * np.clip((y + UNDER) / 0.3, 0, 1) - self.dive(a, y))[..., None]
                m = up - math.floor(0.5 * (v[lo] + v[hi]))
                uv = np.stack([u, 1 - m], -1)
                q = (i - lo) * (per + 1) + j
                q = q[:-1, :-1].ravel() + base
                k = per + 1
                f = np.concatenate([np.stack([q, q + k + 1, q + 1], -1), np.stack([q, q + k, q + k + 1], -1)])
                for o, x in zip(out, (p.reshape(-1, 3), n.reshape(-1, 3), uv.reshape(-1, 2), f)):
                    o.append(x)
                base += p.shape[0] * p.shape[1]
        p, n, t, f = (np.concatenate(o) for o in out)
        g = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        if (g * n[f[:, 0]]).sum() < 0:
            f = f[:, ::-1]
        return p.astype(np.float32), n.astype(np.float32), t.astype(np.float32), f


def main():
    exe = dw.patches.tool()
    os.makedirs(dw.CACHE, exist_ok=True)
    for tree, (atlas, asset, shapes) in TREES.items():
        heights, aspect = height_map(asset)
        wide = bo.BARK[2] / bo.SIZE
        for k, P in enumerate(shapes.values()):
            name = f"{tree}bole_{k}"
            v, n, t, f = Bole(P).mesh(heights, aspect)
            assert len(v) <= 0xffff
            t = t * np.array([wide, 1], np.float32)
            j, _ = bu.load_glb(os.path.join(dw.MODELS, f"{tree}_{k}.glb"))
            tint = j["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3]
            raw, cut, made = f"{dw.CACHE}/{name}.bin", f"{dw.CACHE}/{name}.levels", os.path.join(dw.MODELS, name + ".patches")
            with open(raw, "wb") as o:
                o.write(struct.pack("<ii", len(v), len(f)) + v.astype("<f4").tobytes() + n.astype("<f4").tobytes() + t.astype("<f4").tobytes() + f.astype("<u4").tobytes())
            subprocess.run([exe, raw, made, repr(float(v[:, 1].max())), cut, *map(str, LEVELS)], check=True)
            with open(made, "r+b") as o:  # (the header's last word: its v lies an atlas higher, game/core/patches.cpp)
                o.seek(12)
                o.write(struct.pack("<I", 1))
            levels = np.fromfile(cut, "<u4")
            for suffix in ("", "_mid", "_far"):
                m, levels = int(levels[0]), levels[1:]
                dw.glb(name + suffix, atlas, tint, v, n, t - np.array([0, 1], np.float32), levels[:m].reshape(-1, 3))
                levels = levels[m:]
                print("  %s%s: %d triangles" % (name, suffix, m // 3))


if __name__ == "__main__":
    main()
