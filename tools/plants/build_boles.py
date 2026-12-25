# build_boles.py - the lower trunks of the woods' oaks, beeches, hornbeams and maples, and of the other stages' trees, as bark that is
# really there: furrows and ridges, roots that
# spread into the ground, burrs and the scars of lost limbs, in some 120,000 triangles each, in patches at every level
# of detail (game/core/patches.h), so that near by all of it is drawn and further off only what shows.
#
# Run (Python 3 with numpy and Pillow and the Blender module `bpy`, which build_oak.py wants, and a C++ compiler as
# `c++`; some two minutes; name kinds of tree to build only those):
#
#     python3 tools/plants/build_boles.py [oak|beech|sequoia|...: TREES below]
#
# Output: game/assets/models/<tree>bole_N.patches and .glb, _mid.glb, _far.glb (for what doesn't take patches; and those
# of the autumn trees, <tree>aubole_N, which differ in their atlas alone).
#
# A bole is a sleeve round the trunk of the tree of the same number (build_oak.py, build_woodtrees.py, build_<place>_trees.py), which stays as it is inside it: it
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
import build_alpine_trees as bat  # noqa: E402
import build_canyon_trees as bct  # noqa: E402
import build_deadwood as dw  # noqa: E402
import build_dunes_trees as bdt  # noqa: E402
import build_fjord_trees as bft  # noqa: E402
import build_med_trees as bmt  # noqa: E402
import build_oak as bo  # noqa: E402
import build_rftrees as brf  # noqa: E402
import build_rotorua_trees as brt  # noqa: E402
import build_sakura_trees as bst  # noqa: E402
import build_savanna_trees as bvt  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodtrees as bw  # noqa: E402

LEVELS = (2600, 900, 300)
TOP = 6.4       # metres up the trunk at most (past the lowest limbs, which come out through it)
UNDER = 1.25    # and down into the ground, which may be a steep bank: 40 degrees at a beech's roots' ends
CREST = 0.55    # (its close rows start here, a few long ones below)
COLS, ROWS, DEEP = 240, 262, 6
WRAPS = 2       # times the scan goes round (life size would be 3.5: an old oak's furrows are broad), if its kind doesn't say (bark_strips.py BOLES says it again)
# Each kind of tree: its bark's scan; its shapes (build_oak.py's and build_woodtrees.py's); relief, metres from the
# furrows' bottoms to the ridges' tops; the roots (how many, how far out, how broad in radians, how high up the trunk);
# the flutes (how far out, how broad); the burrs (how many, how far out, how wide); the lost limbs' scars (how many, how
# wide, how proud their rims); and the lumps of the whole surface, broad and small.
TREES = {
    "oak": dict(scan="jolcham_oak_bark_01", shapes=bo.OAKS, relief=0.055, roots=((6, 8), (0.2, 0.46), (0.14, 0.24), (0.16, 0.42)),
                flutes=((0.02, 0.05), (0.3, 0.5)), burrs=((2, 5), (0.07, 0.17), (0.13, 0.27)), scars=((1, 3), (0.13, 0.2), 0.075), lumps=(0.05, 0.03)),
    # Smooth, its shape all in the wood: stout roots that run far up into flutes, no burrs, old limbs' eyes.
    "beech": dict(scan="chinese_hackberry_bark", shapes={k: P for k, P in bw.HABITS.items() if k.startswith("beech_")}, relief=0.006,
                  roots=((6, 9), (0.28, 0.6), (0.17, 0.3), (0.2, 0.6)), flutes=((0.03, 0.075), (0.25, 0.45)), burrs=((0, 2), (0.04, 0.09), (0.12, 0.2)),
                  scars=((3, 6), (0.07, 0.15), 0.03), lumps=(0.06, 0.012)),
    # Smooth and sinewy: its own trunk is fluted ("flute"), so the bole stands clear of the ribs, with deeper ones.
    "hornbeam": dict(scan="japanese_hackberry_bark", shapes={k: P for k, P in bw.HABITS.items() if k.startswith("hornbeam_")}, relief=0.01,
                     roots=((6, 9), (0.14, 0.36), (0.16, 0.3), (0.2, 0.6)), flutes=((0.05, 0.1), (0.2, 0.42)), burrs=((0, 3), (0.04, 0.09), (0.1, 0.18)),
                     scars=((1, 4), (0.07, 0.13), 0.03), lumps=(0.05, 0.015)),
    # A small tree, corky and knobbly.
    "maple": dict(scan="tree_bark_03", shapes={k: P for k, P in bw.HABITS.items() if k.startswith("maple_")}, relief=0.03,
                  roots=((5, 7), (0.1, 0.28), (0.16, 0.28), (0.12, 0.3)), flutes=((0.015, 0.04), (0.3, 0.5)), burrs=((3, 6), (0.04, 0.1), (0.08, 0.17)),
                  scars=((1, 3), (0.07, 0.12), 0.04), lumps=(0.04, 0.025)),
    # The conifers of the other stages. Their trunks are taken from the finished trees' skeletons ("of"), which their
    # builders bend and swell; "strip": where in the atlas their bark is, if not where the oak's is ("atlas", if it isn't their own).
    # Coast redwood: thick stringy bark in long deep furrows, a broad foot fluted far up, burls low down.
    "sequoia": dict(scan="metasequoia_bark", of=brt, relief=0.075, wraps=4, top=8.4, roots=((7, 11), (0.25, 0.6), (0.13, 0.25), (0.35, 1.1)),
                    flutes=((0.04, 0.11), (0.14, 0.28)), burrs=((1, 4), (0.12, 0.3), (0.2, 0.42)), scars=((0, 2), (0.15, 0.25), 0.06), lumps=(0.08, 0.03)),
    # Radiata pine: deep rough plates, and the knots where a plantation's trees were pruned.
    "radiata": dict(scan="pine_bark", of=brt, relief=0.045, roots=((5, 8), (0.12, 0.34), (0.15, 0.27), (0.14, 0.4)),
                    flutes=((0.01, 0.03), (0.3, 0.5)), burrs=((0, 2), (0.05, 0.1), (0.1, 0.2)), scars=((3, 7), (0.06, 0.11), 0.035), lumps=(0.04, 0.02)),
    # Spruce: thin scales, a straight pole on roots that run out over the ground.
    "spruce": dict(scan="pine_bark", of=bat, relief=0.02, roots=((6, 10), (0.2, 0.52), (0.13, 0.23), (0.12, 0.38)),
                   flutes=((0.01, 0.035), (0.25, 0.45)), burrs=((0, 2), (0.04, 0.08), (0.1, 0.18)), scars=((2, 5), (0.05, 0.09), 0.025), lumps=(0.03, 0.015)),
    "larch": dict(scan="metasequoia_bark", of=bat, relief=0.05, roots=((5, 8), (0.18, 0.46), (0.15, 0.26), (0.15, 0.45)),
                  flutes=((0.015, 0.045), (0.25, 0.45)), burrs=((1, 4), (0.05, 0.12), (0.1, 0.22)), scars=((1, 4), (0.06, 0.12), 0.04), lumps=(0.045, 0.025)),
    # Japanese cedar: fibrous bark in long narrow strips, the foot swelling into the roots. ("ends": its
    # scan has a ring of loose flaps across it, which stood out as a belt.)
    "sugi": dict(scan="japanese_cedar_bark", of=bst, relief=0.035, ends=(12, 90), top=7.4, roots=((6, 9), (0.12, 0.34), (0.15, 0.27), (0.2, 0.7)),
                 flutes=((0.02, 0.05), (0.2, 0.36)), burrs=((0, 2), (0.04, 0.09), (0.1, 0.2)), scars=((1, 3), (0.05, 0.1), 0.02), lumps=(0.03, 0.015)),
    # The Scots and black pines: thick plates on the lower trunk.
    "nordpine": dict(scan="pine_bark", of=bft, strip=bft.PINE_PLATE, relief=0.04, roots=((5, 8), (0.14, 0.38), (0.15, 0.27), (0.13, 0.36)),
                     flutes=((0.01, 0.035), (0.3, 0.5)), burrs=((1, 3), (0.04, 0.1), (0.1, 0.2)), scars=((2, 5), (0.06, 0.11), 0.035), lumps=(0.04, 0.02)),
    "dunescots": dict(scan="pine_bark", of=bdt, strip=bft.PINE_PLATE, atlas="nordpine", relief=0.04, roots=((5, 8), (0.14, 0.38), (0.15, 0.27), (0.13, 0.36)),
                      flutes=((0.02, 0.05), (0.3, 0.5)), burrs=((1, 4), (0.04, 0.11), (0.1, 0.2)), scars=((2, 5), (0.06, 0.11), 0.035), lumps=(0.05, 0.025)),
    "corsican": dict(scan="pine_bark", of=bdt, strip=bft.PINE_PLATE, wraps=1, relief=0.04, roots=((5, 8), (0.1, 0.28), (0.16, 0.28), (0.12, 0.32)),
                     flutes=((0.01, 0.03), (0.3, 0.5)), burrs=((0, 2), (0.03, 0.07), (0.08, 0.16)), scars=((2, 5), (0.05, 0.09), 0.03), lumps=(0.03, 0.02)),
    # The short trunks of the warm and dry stages, whose limbs part low.
    # Olive: an old one's trunk is a bundle of twisting cords with hollows between, on a broad knuckled foot. ("twist": how
    # far its bark and flutes turn, radians a metre; "fit": roots, flutes and
    # knobs as big as the stem is stout, for these come in all sizes.)
    "olivetree": dict(scan="bark_willow_02", of=bmt, fit=True, relief=0.036, twist=-1.3, roots=((6, 10), (0.12, 0.34), (0.16, 0.3), (0.12, 0.4)),
                      flutes=((0.05, 0.13), (0.16, 0.32)), burrs=((3, 6), (0.04, 0.1), (0.1, 0.2)), scars=((2, 4), (0.07, 0.13), 0.045), lumps=(0.12, 0.05)),
    # Cypress: thin stringy bark on a fluted pole.
    "ccypress": dict(scan="japanese_cedar_bark", of=bmt, fit=True, relief=0.025, ends=(12, 90), roots=((6, 9), (0.1, 0.26), (0.15, 0.27), (0.15, 0.5)),
                     flutes=((0.02, 0.06), (0.18, 0.34)), burrs=((0, 2), (0.03, 0.07), (0.08, 0.16)), scars=((1, 3), (0.05, 0.09), 0.02), lumps=(0.04, 0.015)),
    # Stone pine: big flat plates between deep cracks.
    "umbrella": dict(scan="pine_bark", of=bmt, fit=True, wraps=1, relief=0.05, roots=((5, 8), (0.1, 0.3), (0.16, 0.28), (0.12, 0.34)),
                     flutes=((0.01, 0.035), (0.3, 0.5)), burrs=((0, 2), (0.04, 0.09), (0.1, 0.2)), scars=((3, 6), (0.07, 0.12), 0.04), lumps=(0.04, 0.02)),
    # Yoshino cherry: smooth banded bark over a stout swollen trunk, with burrs where it was pruned.
    "yoshino": dict(scan="sakura_bark", of=bst, fit=True, relief=0.016, roots=((6, 9), (0.18, 0.48), (0.15, 0.28), (0.12, 0.4)),
                    flutes=((0.03, 0.08), (0.22, 0.42)), burrs=((3, 7), (0.05, 0.13), (0.1, 0.22)), scars=((2, 5), (0.08, 0.15), 0.05), lumps=(0.07, 0.035)),
    # Umbrella thorn: a hard fissured trunk, ribbed below its limbs.
    "tortilis": dict(scan="bark_willow_02", of=bvt, fit=True, relief=0.045, twist=0.25, roots=((5, 8), (0.1, 0.3), (0.16, 0.28), (0.1, 0.34)),
                     flutes=((0.03, 0.08), (0.2, 0.36)), burrs=((1, 4), (0.04, 0.1), (0.1, 0.18)), scars=((1, 4), (0.06, 0.11), 0.04), lumps=(0.07, 0.035)),
    # Utah juniper: shredding strips on a twisted trunk, half of it dead wood's hollows.
    "osteo": dict(scan="chinese_cedar_bark", of=bct, fit=True, relief=0.06, twist=-1.5, roots=((5, 9), (0.1, 0.32), (0.15, 0.28), (0.12, 0.4)),
                  flutes=((0.04, 0.11), (0.16, 0.3)), burrs=((1, 4), (0.04, 0.09), (0.09, 0.18)), scars=((1, 4), (0.06, 0.11), 0.035), lumps=(0.06, 0.02)),
    # Pinyon: small rough scales on a crooked stem.
    "edulis": dict(scan="pine_bark", of=bct, fit=True, relief=0.035, roots=((5, 8), (0.1, 0.28), (0.16, 0.28), (0.1, 0.32)),
                   flutes=((0.02, 0.05), (0.25, 0.45)), burrs=((0, 3), (0.03, 0.07), (0.08, 0.16)), scars=((2, 5), (0.05, 0.1), 0.035), lumps=(0.06, 0.03)),
    # The rainforest's, on buttresses (class Buttressed): the plates build_rftrees.py grows out of its trunks, here in some
    # hundreds of points round. "ribs": how far the plates' ridges stand out on up the trunk.
    "gavilan": dict(scan="tree_bark_03", of=brf, relief=0.028, ribs=0.07, lumps=(0.09, 0.04)),
    "virola": dict(scan="japanese_hackberry_bark", of=brf, relief=0.014, ribs=0.07, lumps=(0.08, 0.03)),
    "ceiba": dict(scan="chinese_hackberry_bark", of=brf, wraps=4, relief=0.012, ribs=0.12, lumps=(0.14, 0.05)),
    "almendro": dict(scan=brf.SCANS["almendro"], of=brf, wraps=4, relief=0.024, ribs=0.13, lumps=(0.14, 0.05)),
}
for _tree, _kind in TREES.items():
    if "of" in _kind:
        _kind["shapes"] = {k: P for k, P in _kind["of"].HABITS.items() if k.startswith(_tree + "_")}
SEASONS = bo.SEASONS  # (an autumn tree's bole has its spring one's shape, and .patches: game/core/patches.cpp)


def height_map(asset, wraps, ends=(2, 98)):
    """The scan's heights, 0 to 1 between its 2nd and 98th hundredths (`ends`), smoothed to what the mesh can hold."""
    maps, _, _ = bu._scan_maps(asset)
    h = np.asarray(maps["Displacement"], np.float32)
    h = h if h.ndim == 2 else h[..., 0]
    w = COLS // wraps * 2
    im = Image.fromarray(h, "F").resize((w, w * h.shape[0] // h.shape[1]), Image.BOX)
    h = np.asarray(im)
    lo, hi = np.percentile(h, ends)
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
    def __init__(self, P, kind, cols, rows, sk=None, stem=0):
        """One stem: P with "out", how far out it stands (stems() below); or stem `stem` of a finished tree's skeleton."""
        rng = np.random.default_rng(P["seed"] + 77 + stem)
        self.wraps, tall = kind.get("wraps", WRAPS), kind.get("top", TOP)
        sk = sk or bo.grow(P)
        trunk = sk[stem]["secs"]
        self.knuckle = 1  # (how tall a short trunk's closed end is)
        if kind.get("fit"):
            self.knuckle = min(1, max(0.35, float(trunk[-1][2]) / 0.3))
            k = min(1, max(0.35, float(trunk[0][2]) / 0.4))
            size = lambda q: tuple(k * x for x in q)
            many, far, wide, high = kind["roots"]
            kind = dict(kind, roots=(many, size(far), wide, high), flutes=(size(kind["flutes"][0]), kind["flutes"][1]), burrs=(kind["burrs"][0], *map(size, kind["burrs"][1:])),
                        scars=(kind["scars"][0], size(kind["scars"][1]), k * kind["scars"][2]), lumps=size(kind["lumps"]))
        self.cols, self.rows, self.relief, self.lumps, self.rim = cols, rows, kind["relief"], kind["lumps"], kind["scars"][2]
        self.at, self.r = np.array([s[0] for s in trunk]) + np.array(P.get("out", (0, 0, 0))), np.array([s[2] for s in trunk])
        self.flare, self.ribs = P["flare"], P.get("flute", 0)
        self.relief *= min(1, float(self.r[0]) / 0.33)  # (a thin stem's bark is thinner)
        # The roots: where they leave the trunk, how far they stand out, how broad they are, how high they run up it.
        many, far, wide, high = kind["roots"]
        n = int(rng.integers(*many))
        self.roots = list(zip(turnings(rng, n), rng.uniform(*far, n), rng.uniform(*wide, n), rng.uniform(*high, n), rng.uniform(-0.5, 0.5, n)))
        # The flutes that carry on up from them.
        far, wide = kind["flutes"]
        self.flutes = list(zip(turnings(rng, 5), rng.uniform(*far, 5), rng.uniform(*wide, 5), kind.get("twist", 0) + rng.uniform(-0.12, 0.12, 5)))
        # Burrs: (direction, height, how far out, how wide), and a lost limb's scar, healed round its rim.
        many, far, wide = kind["burrs"]
        span = lambda lo, hi: (min(lo, 0.25 * self.at[-1, 1]), min(hi, 0.95 * self.at[-1, 1])) if "of" in kind else (lo, hi)  # (on what trunk there is)
        self.burrs = [(rng.uniform(0, 2 * np.pi), rng.uniform(*span(0.9, 3.4)), rng.uniform(*far), rng.uniform(*wide)) for _ in range(int(rng.integers(*many)))]
        many, wide, _ = kind["scars"]
        self.scars = [(rng.uniform(0, 2 * np.pi), rng.uniform(*span(1.5, 3.0)), rng.uniform(*wide)) for _ in range(int(rng.integers(*many)))]
        self.limbs = [(b["secs"][0][0] + np.array(P.get("out", (0, 0, 0))), b["secs"][1][0] - b["secs"][0][0], b["secs"][0][2]) for b in sk
                      if b["level"] == 1 and b["parent"] == stem and b["secs"][0][0][1] < tall + 1]
        self.seed, self.twist = P["seed"] + stem, kind.get("twist", 0)
        # A trunk that ends low, where its great limbs part: the bole closes over its end, as a knuckle they come out of.
        self.end = float(self.at[-1, 1])
        self.head = self.end < 5.2
        self.top = self.end + 0.4 * self.knuckle if self.head else min(tall, self.end - 0.05)
        if "strip" in kind and P.get("plate"):  # a pine's plates end where its trunk turns orange (build_fjord_trees.py bark), in tongues
            y0, ys = P["plate"] * float(max(b["secs"][-1][0][1] for b in sk if b["level"] == 0)), self.at[:, 1]
            self.head, self.top = False, min(self.top, 0.5 + max([float(b) for a, b in zip(ys, ys[1:]) if 0.5 * (a + b) < y0] or [1.2]))

    def trunk(self, y):
        c = np.stack([np.interp(y, self.at[:, 1], self.at[:, k]) for k in (0, 2)], -1)
        low = np.maximum(y, 0)
        r = np.interp(y, self.at[:, 1], self.r) * (1 + self.flare * np.exp(-low / 0.4) + 0.06 * np.exp(-low / 1.5))
        return c, r

    def shape(self, a, y):
        """The surface without its bark, at direction a and height y: points."""
        c, r = self.trunk(y)
        low = np.maximum(y, 0)
        out = np.full(a.shape, 0.012) + 0.7 * self.ribs * (0.4 + 0.6 * np.exp(-low / 2.5)) * r
        for at, far, wide, high, bend in self.roots:
            d = apart(a, at + bend * np.exp(-low / 0.35)) / (wide * (1.35 - 0.35 * np.exp(-low / 0.4)))
            out = out + far * np.exp(-d * d) * np.exp(-low / high) * (1 + 0.8 * np.clip(-y, 0, CREST))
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
            out = out + self.rim * np.exp(-((d - 0.85) / 0.33) ** 2) - 0.004 * np.exp(-d ** 4)
        q = np.stack([x[..., 0] * r, y * 0.6, x[..., 1] * r], -1)
        out = out + self.lumps[0] * (rough(q * 3.1, self.seed + 1) - 0.5) + self.lumps[1] * (rough(q * 7.3, self.seed + 2) - 0.5)
        p = np.stack([c[..., 0] + x[..., 0] * r, y, c[..., 1] + x[..., 1] * r], -1)
        for o, d, lr in [] if self.head else self.limbs:  # the collar a limb grows out of
            d = d / np.linalg.norm(d)
            w = p - o
            along = np.maximum((w * d).sum(-1), 0)
            off = np.linalg.norm(w - along[..., None] * d, axis=-1)
            out = out + 0.5 * lr * np.exp(-((off / (1.25 * lr)) ** 2)) * (along > 0)
        if self.head:
            k = self.knuckle
            out = np.maximum(out, 0.008) + (0.02 + 0.24 * rough(q * 4.1, self.seed + 5)) * r * np.exp(-(((y - self.end + 0.1 * k) / (0.55 * k)) ** 2))
            cap = np.sqrt(np.clip(1 - (np.maximum(y - self.end + 0.2 * k, 0) / (0.6 * k)) ** 2, 0, 1))
            out = (r + out) * cap - r
        else:
            thin = np.clip((self.top - 0.5 - y) / 1.7, 0, 1)
            out = np.maximum(out, 0.008) * thin * thin * (3 - 2 * thin)
        return np.stack([c[..., 0] + x[..., 0] * (r + out), y, c[..., 1] + x[..., 1] * (r + out)], -1)

    def dive(self, a, y):
        """How far its bark has sunk into the trunk's own towards the top: the furrows first and the ridges last, so
        that it ends in ragged tongues, not in a ring."""
        if self.head:
            return np.zeros(np.broadcast(a, y).shape)
        q = np.stack([np.cos(a) * 4.5, y * 0.8, np.sin(a) * 4.5], -1)
        t = np.clip((y - (self.top - 1.5) + 0.9 * (rough(q, self.seed + 3) - 0.5)) / 1.15, 0, 1)
        t = np.where(y > self.top - 0.1, 1, t)
        return (self.relief + 0.045) * t

    def mesh(self, heights, aspect):
        """Vertices, normals, where on the bark (0..1 across it and up it), triangles."""
        # (Rows closer together near the ground, where the roots are.)
        t = np.linspace(0, 1, self.rows + 1)
        ys = -CREST + (self.top + CREST) * (0.6 * t + 0.4 * t ** 2)
        ys[:DEEP] = np.linspace(-UNDER, ys[DEEP], DEEP + 1)[:-1]
        r = float(np.mean(self.trunk(np.linspace(0.8, 3.5, 20))[1]))
        tall = 2 * math.pi * r / self.wraps * aspect  # metres of trunk the scan's height is
        # (Along the roots' slope, not straight up.)
        round_ = np.linspace(0, 2 * np.pi, 73)[:-1]
        far = np.array([np.linalg.norm(self.shape(round_, np.full(72, y))[:, [0, 2]], axis=1).mean() for y in ys])
        v = np.concatenate([[0], np.cumsum(np.hypot(np.diff(ys), np.diff(far)))]) / tall + 0.1
        for k in range(1, int(v[-1]) + 1):  # (a row just where the scan starts again)
            i = int(np.argmin(np.abs(v - k)))
            v[i] = k
        per = self.cols // self.wraps
        out = [[], [], [], []]
        base = 0
        cuts = [0] + [int(np.argmin(np.abs(v - k))) for k in range(1, int(v[-1]) + 1)] + [self.rows]
        for lo, hi in zip(cuts, cuts[1:]):
            if hi <= lo:
                continue
            for w in range(self.wraps):
                j, i = np.meshgrid(np.arange(per + 1), np.arange(lo, hi + 1))
                y = ys[i]
                a = 2 * np.pi * ((w * per + j) % self.cols) / self.cols + self.twist * y  # (round again to the very same points)
                p = self.shape(a, y)
                e = 0.004
                da = self.shape(a + e, y) - self.shape(a - e, y)
                dy = self.shape(a, y + e) - self.shape(a, y - e)
                n = np.cross(dy, da)
                far = np.linalg.norm(n, axis=-1, keepdims=True)
                n = np.where(far > 1e-9, n / np.maximum(far, 1e-9), [0, 1, 0])  # (a head's very top is a point)
                u, up = j / per, v[i]
                h = sample(heights, u % 1, -up % 1)
                p = p + n * (self.relief * h * np.clip((y + CREST) / 0.3, 0, 1) * (np.clip((self.top - y) / 0.12, 0, 1) if self.head else 1) - self.dive(a, y))[..., None]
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


def there_and_back(t):
    """0 up to 1 and back down again: the scan laid there and back, so that it has no edge."""
    t = np.mod(t, 2.0)
    return np.where(t > 1, 2 - t, t)


class Buttressed:
    """A rainforest tree's foot: build_rftrees.bole's rings, close together and each with as many points, spread from the
    tips of the buttresses to the hollows between them; the plates a little thicker than the tree's own, which stay inside
    them, with lesser ones between, uneven crests, roots that run on from their feet, ridges that run on up the trunk, and the bark on it all."""
    AROUND, UP = 504, 128

    def __init__(self, P, kind, sk):
        self.P, self.kind, self.seed, self.wraps = P, kind, P["seed"], kind.get("wraps", WRAPS)
        self.fins = [dict(f, t=f["t"] + 0.045, R0=f["R"], R=f["R"] + 0.08, H=f["H"] * 1.03, F=f["F"] + 0.12) for f in brf.fins_of(P, P["seed"] * 3 + 1)]
        rng, big = np.random.default_rng(self.seed + 90), self.fins
        own, B = self.fins, P["butt"]
        top = max(f["H"] for f in own) * 1.02
        self.pts, self.rad = [q[0] for q in sk[0]["secs"]], [q[2] for q in sk[0]["secs"]]
        # (The tree's own foot, ring by ring as brf.bole lays it.)
        self.own_at = np.array([0.0, 0.1, 0.28, 0.55, 0.95, 1.5, 2.25, 3.25, 4.6, 6.2, 7.5] if top > 4 else [0.0, 0.25, 0.8, 1.7, 3.0, 4.9, 7.5]) * top / 7.5
        self.own = np.array([brf.bole_ring(*self.axis(h, 0), h, own, B.get("fin_d", [0.0, 0.15, 0.5, 1.0]), B.get("arc", 2), B.get("prof", 2.0), B.get("toe", 0.0))[0]
                             for h in self.own_at])[:, :, [0, 2]]
        for f, g in zip(big, big[1:] + [dict(big[0], az=big[0]["az"] + 2 * math.pi)]):
            k = rng.uniform(0.28, 0.5)
            self.fins = self.fins + [dict(f, az=f["az"] + (g["az"] - f["az"]) * rng.uniform(0.38, 0.62), R=f["R"] * k, R0=f["R"] * k, H=f["H"] * rng.uniform(0.3, 0.62), t=f["t"] * 0.8,
                                          F=0.6 * f["F"], A=0.5 * f["A"] * k, ph=rng.uniform(0, 6))]
        self.fins = sorted(self.fins, key=lambda f: f["az"])  # (the first stays the first)
        self.top = max(f["H"] for f in self.fins) * 1.15 + 1.6
        self.cols = self.AROUND // (2 * len(self.fins)) * 2 * len(self.fins)

    def axis(self, h, more=0.02):
        """The trunk's middle and radius at height h."""
        c, _, r = brf._along(self.pts, self.rad, h)
        return c, max(r, 0.01) * (1 + self.P.get("flare", 0.2) * math.exp(-h / 0.7)) + more

    def ring(self, y, share):
        """The outline at height y: points in the plane, and how far round (in turns, a plate's sides laid out flat), from a
        fin's tip to the hollow and on to the next tip, `share` of a ring's points each."""
        B, h = self.P["butt"], max(y, 0.0)
        c, r = self.axis(h)
        some = lambda k, often: float(rough(np.array([[h * often, k * 7.7, 0.3]]), self.seed + 6)[0])
        # (Crests that rise and dip, and a root running on along the ground from each foot.)
        fins = [dict(f, R=f["R"] * (1 + (0.16 * some(k, 1.3) + 0.1 * some(k + 40, 4.1)) * min(1, h / 0.5)) + 0.3 * f["R"] ** 0.5 * math.exp(-h / 0.16),
                     t=f["t"] * (0.92 + 0.45 * some(k + 80, 1.1) + 0.5 * math.exp(-h / 0.3))) for k, f in enumerate(self.fins)]
        for f, g in zip(fins, self.fins):  # (longer, but winding along just the same)
            f.update(A=g["A"] * f["R"] / g["R0"], w=g["w"] * f["R"] / g["R0"])
        P, _, _, turn = brf.bole_ring(c, r, h, fins, list(np.linspace(0, 1, 15)), 9, B.get("prof", 2.0), B.get("toe", 0.0))
        Q, turn = np.array(P)[:, [0, 2]], np.array(turn)
        Q, turn = np.concatenate([Q, Q[:1]]), np.append(turn, 1.0)
        a0 = self.fins[0]["az"]
        tips = [((f["az"] - a0) / (2 * np.pi)) % 1.0 for f in self.fins] + [1.0]
        tips[0] = 0.0
        far = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
        # Where along the outline the tips are, and the middles of the hollows.
        marks = []
        per = len(Q) // len(self.fins)
        for k, (a, b) in enumerate(zip(tips, tips[1:])):
            i, j = k * per, (k + 1) * per
            marks += [far[i], np.interp(0.5 * (a + b), turn[i:j + 1], far[i:j + 1])]
        marks.append(far[-1])
        at = np.concatenate([lo + (hi - lo) * share for lo, hi in zip(marks, marks[1:])])
        X = np.stack([np.interp(at, far, Q[:, k]) for k in (0, 1)], -1)
        # Round the sharp corners off (a plate's edge is as round as the plate is thick), then as far out again.
        for _ in range(6):
            X = 0.25 * np.roll(X, 1, 0) + 0.5 * X + 0.25 * np.roll(X, -1, 0)
        # None of the tree's own foot shows: out to it wherever this is inside it.
        k = min(int(np.searchsorted(self.own_at, h, "right")), len(self.own) - 1)
        w = min(1.0, (h - self.own_at[k - 1]) / (self.own_at[k] - self.own_at[k - 1]))
        own = self.own[k - 1] * (1 - w) + self.own[k] * w
        E = np.roll(own, -1, 0) - own
        D = X[:, None] - own
        with np.errstate(divide="ignore", invalid="ignore"):
            crossed = ((own[:, 1] > X[:, None, 1]) != (np.roll(own, -1, 0)[:, 1] > X[:, None, 1])) & (D[..., 0] < E[:, 0] * D[..., 1] / E[:, 1])
        near = own + E * np.clip((D * E).sum(-1) / np.maximum((E * E).sum(-1), 1e-12), 0, 1)[..., None]
        k = np.argmin(np.linalg.norm(X[:, None] - near, axis=-1), 1)
        X = np.where((crossed.sum(1) % 2 == 1)[:, None], near[np.arange(len(X)), k], X)
        out = np.linalg.norm(X - np.array([c[0], c[2]]), axis=1) - r
        return X, np.interp(at, far, turn), np.maximum(out, 0), r, c

    def mesh(self, heights, aspect):
        n, cols = len(self.fins), self.cols
        per = cols // (2 * n)
        share = np.arange(per) / per
        t = np.linspace(0, 1, self.UP + 1)
        ys = -CREST + (self.top + CREST) * (0.55 * t + 0.45 * t ** 2)
        ys[:DEEP] = np.linspace(-UNDER, ys[DEEP], DEEP + 1)[:-1]
        rings = [self.ring(y, share) for y in ys]
        X, turn, out, r, c = (np.array([q[k] for q in rings]) for k in range(5))
        p = np.stack([X[..., 0], np.repeat(ys[:, None], cols, 1), X[..., 1]], -1)

        def normals(p):
            across = np.roll(p, -1, 1) - np.roll(p, 1, 1)
            up = np.gradient(p, axis=0)
            m = np.cross(up, across)
            far = np.linalg.norm(m, axis=-1, keepdims=True)
            return np.where(far > 1e-9, m / np.maximum(far, 1e-9), 0)
        m = normals(p)
        if (m[-1] * (p[-1] - c[-1] * [1, 0, 1] - [0, ys[-1], 0])).sum() < 0:
            m = -m
        flip = float((normals(p) * m).sum()) < 0
        low = np.maximum(ys, 0)[:, None]
        # The plates' ridges on up the trunk, and the unevenness of it all.
        a = np.arctan2(p[..., 2] - c[:, None, 2], p[..., 0] - c[:, None, 0])
        more = np.full(a.shape, 0.02)
        for f in self.fins:
            more += self.kind["ribs"] * np.exp(-(apart(a, f["az"]) / 0.24) ** 2) * np.exp(-np.maximum(low - 0.7 * f["H"], 0) / 1.6) * np.clip(1 - out / 0.4, 0, 1)
        q = p * [1, 0.55, 1]
        lumps = self.kind["lumps"]
        more += lumps[0] * (rough(q * 1.9, self.seed + 1) - 0.4) + lumps[1] * (rough(q * 5.3, self.seed + 2) - 0.4)
        more += 0.8 * lumps[0] * (rough(p * [3.6, 0.5, 3.6], self.seed + 4) - 0.4)  # (folds that run up and down)
        thin = np.clip((self.top - 0.5 - ys) / 1.7, 0, 1)[:, None]
        more = np.maximum(more, 0.01) * thin * thin * (3 - 2 * thin)
        p = p + m * more[..., None]
        m = normals(p) * (-1 if flip else 1)
        away = np.stack([np.cos(a), 0 * a, np.sin(a)], -1)  # (where points lie together: straight out)
        m = np.where(np.linalg.norm(m, axis=-1, keepdims=True) < 0.5, away, m)
        # Its bark, as big on the plates as on the trunk: their sides are laid out flat, the scan there and back over them.
        wide = 2 * math.pi * brf._along(self.pts, self.rad, self.top)[2] / self.wraps
        u = turn * self.wraps + out / wide
        slope = np.concatenate([[0], np.cumsum(np.hypot(np.diff(ys), np.diff(out.mean(1))))])
        v = np.repeat(slope[:, None], cols, 1) / (wide * aspect) + 0.1
        u = u + 0.7 * (rough(p * 0.6, self.seed + 7) - 0.5)  # (so that a plate's two sides, and the scan's two ways, don't mirror each other)
        v = v + 0.7 * (rough(p * 0.6, self.seed + 8) - 0.5)
        u, v, p, m = (np.concatenate([x, x[:, :1]], 1) for x in (u, v, p, m))
        u[:, -1] += self.wraps
        u, v = there_and_back(u), there_and_back(v)
        y = p[..., 1]
        wave = np.stack([np.cos(a) * 4.5, ys[:, None] * 0.8 + 0 * a, np.sin(a) * 4.5], -1)
        dive = np.clip((ys[:, None] - (self.top - 1.5) + 0.9 * (rough(wave, self.seed + 3) - 0.5)) / 1.15, 0, 1)
        dive[ys > self.top - 0.1] = 1
        dive = np.concatenate([dive, dive[:, :1]], 1) * (self.kind["relief"] + 0.045)
        p = p + m * (self.kind["relief"] * sample(heights, u, 1 - v) * np.clip((y + CREST) / 0.3, 0, 1) - dive)[..., None]
        j, i = np.meshgrid(np.arange(cols), np.arange(self.UP))
        q, k = (i * (cols + 1) + j).ravel(), cols + 1
        f = np.concatenate([np.stack([q, q + k + 1, q + 1], -1), np.stack([q, q + k, q + k + 1], -1)])
        p, m, uv = p.reshape(-1, 3), m.reshape(-1, 3), np.stack([u, 1 - v], -1).reshape(-1, 2)
        g = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        if (g * m[f[:, 0]]).sum() < 0:
            f = f[:, ::-1]
        return [p.astype(np.float32), m.astype(np.float32), uv.astype(np.float32), f]


def stems(P):
    """The tree's stems, each a tree of its own: as build_woodtrees.WoodTree.skeleton."""
    out = []
    for S in P.get("stems") or [None]:
        Q = {k: v for k, v in P.items() if k != "stems"}
        if S:
            Q.update({k: v for k, v in S.items() if k != "at"})
            Q["lean"] = (S["lean"], math.atan2(S["at"][1], S["at"][0]) + math.pi)
            Q["out"] = (S["at"][0], 0.0, S["at"][1])
        out.append(Q)
    return out


def build(P, kind, heights, aspect, rows=ROWS, name=None):
    """The tree's bole, its stems together: as many rows as a mesh of 65,535 vertices holds."""
    if kind.get("of") is brf:
        return Buttressed(P, kind, brf.tree(name).sk).mesh(heights, aspect)
    if "of" in kind:
        sk = kind["of"].tree(name).sk
        Q = [(P, sk, i) for i, b in enumerate(sk) if b["level"] == 0]
    else:
        Q = [(S, None, 0) for S in stems(P)]
    k, w = 1 / math.sqrt(len(Q)), kind.get("wraps", WRAPS)
    made, base = [], 0
    for S, sk, i in Q:
        v, n, t, f = Bole(S, kind, w * round(COLS * k / w), round(rows * k), sk, i).mesh(heights, aspect)
        made.append((v, n, t, f + base))
        base += len(v)
    return build(P, kind, heights, aspect, rows - 4, name) if base > 0xffff else [np.concatenate(x) for x in zip(*made)]


def main():
    exe = dw.patches.tool()
    os.makedirs(dw.CACHE, exist_ok=True)
    only = sys.argv[1:]
    for tree, kind in TREES.items():
        if only and tree not in only:
            continue
        heights, aspect = height_map(kind["scan"], kind.get("wraps", WRAPS), kind.get("ends", (2, 98)))
        x0, y0, x1, y1 = np.array(kind.get("strip", (0, 0, bo.BARK[2], bo.SIZE))) / bo.SIZE
        for k, (whole, P) in enumerate(kind["shapes"].items()):
            name = f"{tree}bole_{k}"
            v, n, t, f = build(P, kind, heights, aspect, name=whole)
            t = t * np.array([x1 - x0, y1 - y0], np.float32) + np.array([x0, y0], np.float32)
            raw, cut, made = f"{dw.CACHE}/{name}.bin", f"{dw.CACHE}/{name}.levels", os.path.join(dw.MODELS, name + ".patches")
            with open(raw, "wb") as o:
                o.write(struct.pack("<ii", len(v), len(f)) + v.astype("<f4").tobytes() + n.astype("<f4").tobytes() + t.astype("<f4").tobytes() + f.astype("<u4").tobytes())
            subprocess.run([exe, raw, made, repr(float(v[:, 1].max())), cut, *map(str, LEVELS)], check=True)
            with open(made, "r+b") as o:  # (the header's last word: its v lies an atlas higher, game/core/patches.cpp)
                o.seek(12)
                o.write(struct.pack("<I", 1))
            for season in SEASONS if "of" not in kind else ("",):
                j, _ = bu.load_glb(os.path.join(dw.MODELS, f"{tree}{season}_{k}.glb"))
                tint = j["materials"][0]["pbrMetallicRoughness"]["baseColorFactor"][:3]
                levels = np.fromfile(cut, "<u4")
                for suffix in ("", "_mid", "_far"):
                    m, levels = int(levels[0]), levels[1:]
                    g = levels[:m].reshape(-1, 3)
                    q = v[g].astype(np.float32)
                    g = g[np.linalg.norm(np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), axis=1) > 1e-9]  # (a knuckle's top row is one point)
                    dw.glb(f"{tree}{season}bole_{k}{suffix}", kind.get("atlas", tree + season), tint, v, n, t - np.array([0, 1], np.float32), g)
                    levels = levels[m:]
                    print("  %s%s%s: %d triangles" % (name, season, suffix, m // 3))


if __name__ == "__main__":
    main()
