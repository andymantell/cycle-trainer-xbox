# build_deer.py - builds the deer of the Autumn woods, the Winter forest and the Japanese valley, the
# Alpine marmot, and their one texture atlas:
#
#     deer_0   red deer hind grazing: muzzle in the grass, neck down, one foreleg ahead of the other
#     deer_1   red deer hind alert: head high, ears pricked forward, looking to one side
#     deer_2   red deer stag standing, head up: a shaggy neck mane and antlers of twelve points
#     deer_3   red deer hind lying, legs folded under, head up
#     sika_0   sika hind grazing        sika_1   sika hind alert
#     sika_2   sika stag standing: narrower antlers of eight points
#     marmot_0 Alpine marmot sitting bolt upright on its haunches, the sentry
#     marmot_1 Alpine marmot on all fours, grazing
#     <name>_far   the stand-in seen from far off: the same shapes and atlas in <= 120 triangles (a
#                  marmot: <= 40)
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/animals/build_deer.py              # textures + models + previews + check
#     python3 -I tools/animals/build_deer.py textures     # only the atlas
#     python3 -I tools/animals/build_deer.py models       # only the .glb files
#     python3 -I tools/animals/build_deer.py previews     # only the preview renders
#     python3 -I tools/animals/build_deer.py sika_2 ...   # any step, only for these models
#     python3 -I tools/animals/build_deer.py check        # verify the written files
#
# Output (relative to the repo root):
#     game/assets/models/<name>.glb, <name>_far.glb
#     game/assets/plants/textures/deer_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/<name>.png, deer_lineup.png, deer_close.png, deer_far.png,
#     marmot_lineup.png
#
# The animals use the textured plants' pipeline, exactly as the cattle do (tools/animals/build_cattle.py):
# Y up, metres, life size, origin on the ground under the middle of the trunk, the head towards +X; one
# mesh / one primitive per .glb with POSITION, NORMAL (smooth), TEXCOORD_0, material "plant:deer", no
# images embedded; DirectX normal map; baseColorFactor = the mean linear colour of the atlas's opaque
# texels.
#
# How a deer is made: as a cow is. The trunk, neck and head are one skin lofted through rings, each ring
# drawn in the side view by its point on the back line and its point on the belly line, its half width
# and how square it is; the neck and head rings turn about three joints (neck base, mid neck, poll) to
# pose the head; the legs, tail and antlers are tubes through their joints. All the deer are one hind
# drawn once, at rest (1.165 m at the withers, 1.2 m from the breast to the buttocks, the chest 0.49 m
# deep, the cannons long and the hocks high) and then varied: the red stag is 1.12 of her with a neck
# half as thick again whose skin is painted as a mane; the sika are 0.70 (hind, 0.82 m) and 0.77 (stag,
# 0.90 m) of her with a slightly larger head and stouter legs, and their own coat. The coats are painted
# on the hind at rest (every texel knows where on her it lies), so all poses share the atlas.
# The marmot is a skin of thirteen rings drawn twice, upright and on all fours, painted by ring and
# angle, with four short legs, a bushy tail and two small ears.
# Budget: 1800 triangles a deer, 600 a marmot. Everything is procedural with fixed seeds.
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
from build_plants import fbm, smoothstep, save_rgb, encode_normal, rgb  # noqa: E402

TEX, PREV, MODEL_DIR = bp.TEX, bp.PREV, bp.MODEL_DIR
ATLAS = "deer"
S = 1024
BUDGET, FAR_BUDGET = 1800, 120
M_BUDGET, M_FAR_BUDGET = 600, 40
INSET = 1.5  # texels kept clear of a region's edge

# The atlas's regions, in pixels (x0, y0, x1, y1).
REG = {
    "red": (2, 2, 1022, 300),          # red deer trunk, neck and head: u from the tail to the muzzle, v round (belly, back, belly)
    "sika": (2, 308, 1022, 606),       # the sika's, likewise
    "marmot": (2, 614, 470, 860),      # the marmot's skin, likewise
    "mane": (478, 614, 650, 860),      # the stag's neck, from the shoulders (left) to the throat latch
    "antler": (658, 614, 730, 860),    # burr at the top, the polished tip at the bottom
    "red_fleg": (738, 614, 806, 1022),   # a foreleg: u round (the inside of the leg on the left), v down to the hoof
    "red_hleg": (814, 614, 886, 1022),
    "sika_fleg": (894, 614, 954, 1022),
    "sika_hleg": (962, 614, 1022, 1022),
    "red_ear_out": (2, 868, 90, 940),  # the back of an ear, root on the left
    "red_ear_in": (2, 948, 90, 1022),  # its pale inside
    "sika_ear_out": (98, 868, 186, 940),
    "sika_ear_in": (98, 948, 186, 1022),
    "red_tail": (194, 868, 250, 1022),
    "sika_tail": (258, 868, 314, 1022),
    "m_leg": (322, 868, 400, 1022),    # a marmot's leg, the paw at the bottom
    "m_tail": (408, 868, 490, 1022),   # its tail, the black tip at the bottom
    "m_ear": (498, 868, 560, 940),
}

# The two coats. Red deer: between the russet of summer and the grey-brown of winter.
RED = dict(key="red", base=rgb(134, 97, 66), dark=rgb(84, 64, 50), pale=rgb(178, 152, 118), face=rgb(122, 100, 80),
           rump=rgb(214, 190, 148), cream=rgb(200, 186, 160), leg=rgb(110, 84, 62), dorsal=0.34, spots=False)
SIKA = dict(key="sika", base=rgb(152, 96, 54), dark=rgb(58, 42, 32), pale=rgb(198, 174, 140), face=rgb(132, 104, 80),
            rump=rgb(238, 234, 224), cream=rgb(214, 204, 186), leg=rgb(112, 86, 64), dorsal=0.85, spots=True)
NOSE = rgb(34, 30, 30)
HOOF = rgb(34, 30, 28)
DIRT = rgb(88, 74, 56)


def mix(a, b, t):
    a, b, t = np.asarray(a, np.float32), np.asarray(b, np.float32), np.asarray(t, np.float32)
    if (a.shape[-1:] == (3,) or b.shape[-1:] == (3,)) and t.ndim >= 1:
        t = t[..., None]
    return a + (b - a) * t


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


# ----------------------------------------------------------------------------------------------
# the hind standing at rest: rings of the trunk-neck-head skin, joints, legs
# ----------------------------------------------------------------------------------------------
# The head hangs from the poll: its own frame is d along the face (poll to muzzle) and n square to it,
# towards the forehead.
POLL = np.array([0.99, 1.47])
FACE = math.radians(-50)
HA = np.array([math.cos(FACE), math.sin(FACE)])
HN = np.array([-HA[1], HA[0]])
HS = 0.70  # the head's size on the rings' and features' own measures (which make a head 0.52 long)


def head_xy(d, n, hs=1.0):
    return POLL + (HA * d + HN * n) * HS * hs


def head_pt(d, n, z, hs=1.0):
    p = head_xy(d, n, hs)
    return np.array([p[0], p[1], z * HS * hs])


def _rings():
    # Tx, Ty, Bx, By (back line and belly line), half width, where the widest part is (0 top .. 1
    # bottom), squareness above and below it (2 = an ellipse), weights of the three neck joints
    R = [
        (-0.612, 1.020, -0.612, 1.020, 0.0, 0.5, 2.0, 2.0, 0, 0, 0),      # 0  the rear, drawn to a point
        (-0.604, 1.115, -0.598, 0.905, 0.082, 0.36, 2.1, 1.9, 0, 0, 0),   # 1  buttocks
        (-0.560, 1.172, -0.540, 0.805, 0.138, 0.36, 2.0, 1.8, 0, 0, 0),   # 2  tailhead, thighs
        (-0.440, 1.192, -0.420, 0.755, 0.165, 0.34, 1.9, 1.9, 0, 0, 0),   # 3  croup
        (-0.300, 1.182, -0.300, 0.722, 0.172, 0.38, 1.8, 2.0, 0, 0, 0),   # 4  hips
        (-0.150, 1.160, -0.150, 0.690, 0.182, 0.50, 1.8, 2.1, 0, 0, 0),   # 5  loin, flank
        (0.000, 1.146, 0.000, 0.668, 0.192, 0.55, 1.8, 2.1, 0, 0, 0),     # 6  belly
        (0.150, 1.142, 0.150, 0.655, 0.192, 0.55, 1.8, 2.1, 0, 0, 0),     # 7
        (0.290, 1.152, 0.290, 0.652, 0.178, 0.52, 1.7, 2.0, 0, 0, 0),     # 8  ribs
        (0.410, 1.167, 0.415, 0.658, 0.156, 0.50, 1.6, 1.9, 0, 0, 0),     # 9  withers, heart girth
        (0.500, 1.168, 0.530, 0.680, 0.134, 0.48, 1.7, 1.7, 0.12, 0, 0),  # 10 shoulders, brisket
        (0.580, 1.176, 0.645, 0.765, 0.118, 0.45, 1.8, 1.6, 0.42, 0.1, 0),  # 11 the breast
        (0.660, 1.228, 0.745, 0.905, 0.098, 0.42, 1.9, 1.7, 0.75, 0.3, 0),  # 12 neck
        (0.750, 1.300, 0.832, 1.050, 0.080, 0.42, 2.0, 1.8, 0.95, 0.6, 0),  # 13
        (0.840, 1.375, 0.892, 1.182, 0.068, 0.42, 2.0, 1.9, 1, 0.9, 0),   # 14
        (0.922, 1.436, 0.910, 1.276, 0.062, 0.40, 2.1, 1.9, 1, 1, 0.3),   # 15 throat latch
    ]
    # the head: dT, top, dB, bottom, half width, widest, squareness
    H = [
        (0.000, 0.000, 0.090, -0.235, 0.092, 0.30, 2.2, 1.9, 0.8),   # 16 poll, the angle of the jaw
        (0.070, 0.018, 0.140, -0.240, 0.112, 0.28, 2.3, 1.8, 1),     # 17 forehead
        (0.150, 0.014, 0.200, -0.220, 0.116, 0.27, 2.3, 1.8, 1),     # 18 eyes
        (0.240, -0.006, 0.270, -0.186, 0.088, 0.36, 2.2, 1.9, 1),    # 19 face
        (0.330, -0.026, 0.340, -0.158, 0.068, 0.42, 2.2, 2.0, 1),    # 20
        (0.410, -0.042, 0.410, -0.142, 0.058, 0.48, 2.3, 2.3, 1),    # 21 muzzle
        (0.470, -0.054, 0.465, -0.138, 0.054, 0.50, 2.5, 2.6, 1),    # 22
        (0.505, -0.068, 0.500, -0.132, 0.046, 0.50, 2.5, 2.8, 1),    # 23
        (0.518, -0.100, 0.518, -0.100, 0.0, 0.5, 2.0, 2.0, 1),       # 24 the nose, drawn to a point
    ]
    for (dt, t, db, b, w, h, eu, el, w3) in H:
        T, B = head_xy(dt, t), head_xy(db, b)
        R.append((T[0], T[1], B[0], B[1], w * HS, h, eu, el, 1, 1, w3))
    return np.array(R, float)


RINGS = _rings()
NR = len(RINGS)
HEAD0 = 16  # the first ring of the head
MANE0 = 10  # the stag's mane is the skin from this ring to the head
# The joints of the neck: pivots in the side view.
JOINTS = [np.array([0.50, 0.93]), np.array([0.70, 1.10]), np.array([0.935, 1.385])]


def _ring_u():
    """Where each ring lies across the body region: by the skin's length, the head given more room."""
    c = (RINGS[:, 0:2] + RINGS[:, 2:4]) / 2
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    seg[-2:] = 0.05   # the front of the muzzle, for the nostrils
    seg[HEAD0 - 1:] *= 2.3
    seg[0] *= 0.5
    u = np.concatenate([[0], np.cumsum(seg)])
    return u / u[-1]


RING_U = _ring_u()


def ring_points(par, theta):
    """The points of rings (..., 8+) at the angles theta (C,): 0 on the back, +-pi under the belly."""
    T, B = par[..., None, 0:2], par[..., None, 2:4]
    w, h, eu, el = (par[..., None, i] for i in (4, 5, 6, 7))
    c, s = np.cos(theta), np.sin(theta)
    up = c >= 0
    e = np.where(up, eu, el)
    cc = np.abs(c) ** (2 / e)
    ss = np.sign(s) * np.abs(s) ** (2 / e)
    t = np.where(up, h * (1 - cc), h + (1 - h) * cc)
    xy = T + (B - T) * t[..., None]
    return np.concatenate([xy, (w * ss)[..., None]], -1)


# Bones and muscle under the skin: (x, y, |z|), radius, push (x, y, outwards).
BUMPS = [((-0.30, 1.13, 0.15), 0.06, (0.0, 0.008, 0.014)),    # hips
         ((-0.13, 0.98, 0.17), 0.10, (0.0, 0.0, -0.016)),     # the hollow of the flank
         ((0.56, 0.90, 0.11), 0.09, (0.012, 0.0, 0.016)),     # point of the shoulder
         ((0.25, 1.15, 0.0), 0.10, (0.0, -0.008, 0.0)),       # the dip behind the withers
         ((0.42, 1.165, 0.0), 0.08, (0.0, 0.010, 0.0))]       # withers


def sculpt(P):
    P = np.array(P, float)
    out = P.copy()
    sg = np.where(P[..., 2] >= 0, 1.0, -1.0)
    for c, r, d in BUMPS:
        q = P - np.array([c[0], c[1], 0.0])
        q[..., 2] = np.abs(P[..., 2]) - c[2]
        g = np.exp(-(q ** 2).sum(-1) / (r * r))
        out[..., 0] += g * d[0]
        out[..., 1] += g * d[1]
        out[..., 2] += g * d[2] * sg
    return out


# Legs: x, y, radius fore and aft, radius across, z of the centre line. The first two stations are
# inside the trunk (the shoulder and the thigh lie on its side).
FLEG = np.array([
    (0.438, 0.990, 0.090, 0.040, 0.078),   # 0 shoulder blade
    (0.438, 0.850, 0.098, 0.050, 0.104),   # 1 upper arm
    (0.415, 0.715, 0.082, 0.048, 0.118),   # 2 elbow
    (0.408, 0.610, 0.058, 0.040, 0.118),   # 3 forearm
    (0.412, 0.490, 0.039, 0.030, 0.114),   # 4
    (0.417, 0.420, 0.039, 0.033, 0.112),   # 5 knee
    (0.414, 0.270, 0.0245, 0.021, 0.110),  # 6 cannon
    (0.414, 0.115, 0.030, 0.026, 0.109),   # 7 fetlock
    (0.426, 0.070, 0.025, 0.023, 0.109),   # 8 pastern
    (0.436, 0.040, 0.030, 0.028, 0.109),   # 9 coronet
    (0.449, 0.000, 0.035, 0.030, 0.109),   # 10 sole
])
HLEG = np.array([
    (-0.420, 1.010, 0.150, 0.040, 0.090),  # 0 hip
    (-0.420, 0.870, 0.172, 0.058, 0.118),  # 1 thigh
    (-0.400, 0.750, 0.146, 0.056, 0.132),  # 2 stifle
    (-0.452, 0.650, 0.092, 0.044, 0.130),  # 3 gaskin
    (-0.532, 0.555, 0.055, 0.033, 0.124),  # 4
    (-0.574, 0.490, 0.049, 0.033, 0.120),  # 5 hock: high
    (-0.556, 0.300, 0.0275, 0.022, 0.117),  # 6 cannon: long
    (-0.536, 0.120, 0.031, 0.026, 0.115),  # 7 fetlock
    (-0.522, 0.070, 0.025, 0.023, 0.115),  # 8 pastern
    (-0.510, 0.040, 0.030, 0.028, 0.115),  # 9 coronet
    (-0.498, 0.000, 0.035, 0.030, 0.115),  # 10 sole
])


def _leg_v(L):
    d = np.linalg.norm(np.diff(L[:, :2], axis=0), axis=1)
    d[-3:] *= 1.6  # room for the hoof
    v = np.concatenate([[0], np.cumsum(d)])
    return v / v[-1]


FLEG_V, HLEG_V = _leg_v(FLEG), _leg_v(HLEG)
TAIL = np.array([  # x, y, radius: short, lying on the rump patch
    (-0.585, 1.165, 0.030), (-0.632, 1.115, 0.030), (-0.650, 1.045, 0.024), (-0.654, 0.990, 0.0)])
TAIL_V = np.array([0.0, 0.35, 0.75, 1.0])
EYE = (0.172, -0.046)  # in the head's frame

# Antlers: points (forward, up, outward) from the pedicle, on the head at rest, in the hind's measure.
# The beam, its radii, and the tines (a point on the beam, a bend, the tip; the radius at the root).
RED_ANTLER = dict(
    beam=[(0.0, 0.0, 0.0), (-0.045, 0.085, 0.045), (-0.105, 0.225, 0.120), (-0.150, 0.380, 0.185), (-0.150, 0.520, 0.215),
          (-0.105, 0.640, 0.190)],
    r=[0.021, 0.019, 0.017, 0.015, 0.012, 0.0],
    tines=[((-0.012, 0.030, 0.012), (0.085, 0.045, 0.040), (0.150, 0.120, 0.050), 0.013),       # brow
           ((-0.050, 0.100, 0.052), (0.030, 0.140, 0.095), (0.085, 0.220, 0.115), 0.012),       # bez
           ((-0.125, 0.300, 0.150), (-0.050, 0.345, 0.195), (-0.010, 0.430, 0.215), 0.012),     # trez
           ((-0.150, 0.500, 0.212), (-0.215, 0.575, 0.215), (-0.245, 0.655, 0.200), 0.011),     # the crown
           ((-0.150, 0.525, 0.215), (-0.140, 0.600, 0.265), (-0.125, 0.665, 0.290), 0.010)])
SIKA_ANTLER = dict(
    beam=[(0.0, 0.0, 0.0), (-0.050, 0.090, 0.030), (-0.120, 0.230, 0.075), (-0.165, 0.380, 0.105), (-0.160, 0.500, 0.100),
          (-0.125, 0.590, 0.080)],
    r=[0.020, 0.018, 0.016, 0.014, 0.011, 0.0],
    tines=[((-0.014, 0.032, 0.008), (0.070, 0.060, 0.028), (0.115, 0.135, 0.036), 0.012),       # brow
           ((-0.130, 0.260, 0.080), (-0.065, 0.310, 0.105), (-0.035, 0.390, 0.112), 0.011),     # trez
           ((-0.165, 0.440, 0.104), (-0.215, 0.500, 0.085), (-0.235, 0.565, 0.062), 0.010)])    # the top fork

# The variants of the hind: size, the head's size on hers, the neck's and the legs' thickness, the
# trunk's girth.
def _shape(a, back, tall, wide, thick):
    f = lambda p: (p[0] - back * p[1], tall * p[1], wide * p[2])
    return dict(beam=[f(p) for p in a["beam"]], r=[x * thick for x in a["r"]],
                tines=[(f(p), f(q), f(t), r * thick) for p, q, t, r in a["tines"]])


RED_ANTLER = _shape(RED_ANTLER, 0.05, 0.86, 1.25, 1.2)
SIKA_ANTLER = _shape(SIKA_ANTLER, 0.03, 0.90, 1.1, 1.1)

KINDS = {
    "red_hind": dict(st=RED, scale=1.0, hs=1.0, neck=1.0, leg=1.0, girth=1.0),
    "red_stag": dict(st=RED, scale=1.12, hs=1.0, neck=1.34, leg=1.10, girth=1.12, antler=RED_ANTLER, mane=True),
    "sika_hind": dict(st=SIKA, scale=0.70, hs=1.05, neck=1.08, leg=1.12, girth=1.06),
    "sika_stag": dict(st=SIKA, scale=0.77, hs=1.05, neck=1.26, leg=1.14, girth=1.10, antler=SIKA_ANTLER),
}


def kind_rings(kind):
    R = RINGS.copy()
    k = kind["neck"] - 1.0
    for i, wt in ((10, 0.25), (11, 0.6), (12, 1.0), (13, 1.0), (14, 0.95), (15, 0.7), (16, 0.25)):
        R[i, 4] *= 1 + k * wt
        R[i, 2:4] = R[i, 0:2] + (R[i, 2:4] - R[i, 0:2]) * (1 + 0.6 * k * wt)   # it hangs below the neck
        R[i, 0:2] += 0.10 * k * wt * unit(R[i, 0:2] - R[i, 2:4])              # and stands a little off the crest
    g = kind["girth"]
    R[1:12, 4] *= g
    R[1:12, 2:4] = R[1:12, 0:2] + (R[1:12, 2:4] - R[1:12, 0:2]) * (1 + 0.35 * (g - 1))   # and a deeper chest
    hs = kind["hs"]
    R[HEAD0:, 0:2] = POLL + (R[HEAD0:, 0:2] - POLL) * hs
    R[HEAD0:, 2:4] = POLL + (R[HEAD0:, 2:4] - POLL) * hs
    R[HEAD0:, 4] *= hs
    return R


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
class Paint:
    def __init__(self):
        self.col = np.zeros((S, S, 3), np.float32) + RED["base"]
        self.hgt = np.zeros((S, S), np.float32)  # in texels
        self.rough = np.full((S, S), 0.84, np.float32)
        self.ao = np.ones((S, S), np.float32)
        self.nrm = np.zeros((S, S, 3), np.float32)
        self.nrm[..., 2] = 1

    def region(self, key):
        x0, y0, x1, y1 = REG[key]
        w, h = x1 - x0, y1 - y0
        U = np.broadcast_to(((np.arange(w) + 0.5) / w)[None, :], (h, w)).astype(np.float32)
        Vv = np.broadcast_to(((np.arange(h) + 0.5) / h)[:, None], (h, w)).astype(np.float32)
        return (slice(y0, y1), slice(x0, x1)), U, Vv

    def put(self, key, col, hgt=None, rough=None, ao=None):
        sl = self.region(key)[0]
        self.col[sl] = np.clip(col, 0, 1)
        if hgt is not None:
            self.hgt[sl] = hgt
            gy, gx = np.gradient(hgt.astype(np.float32))
            n = np.stack([-gx, -gy, np.ones_like(gx)], -1)  # DirectX: green = down the image
            self.nrm[sl] = n / np.linalg.norm(n, axis=-1, keepdims=True)
        if rough is not None:
            self.rough[sl] = rough
        if ao is not None:
            self.ao[sl] = ao


def hair(rng, h, w, along_u, fine=1.0):
    """Short hair lying one way: streaks (zero mean, unit std) and a broader mottling."""
    sx, sy = (0.10, 1.0) if along_u else (1.0, 0.10)
    a = fbm(rng, h, w, 1.0, 6.0 * fine, sx, sy)
    b = fbm(rng, h, w, 2.2, 1.0)
    return a, b


def coat(st, x, y):
    """The coat's ground colour on the standing hind: a little darker and greyer on the neck."""
    c = mix(st["base"], st["dark"], 0.22 * smoothstep(0.50, 0.95, x))
    return mix(c, st["base"] * 1.06, 0.5 * smoothstep(-0.2, -0.5, x) * smoothstep(0.85, 1.05, y))


def rump_patch(st, x, y, z, top):
    """The pale patch round the tail: a heart, wide over the tail and drawn to a point between the thighs."""
    if st["spots"]:   # the sika's: white, smaller
        thr = -0.515 + 0.035 * smoothstep(0.6, 0.95, top)
        m = smoothstep(thr + 0.02, thr - 0.02, x) * smoothstep(0.865, 0.925, y) * smoothstep(0.0, -0.025, np.abs(z) - (0.015 + (y - 0.87) * 0.62))
    else:             # the red deer's: buff, reaching up over the croup
        thr = -0.50 + 0.085 * smoothstep(0.55, 0.95, top)
        m = smoothstep(thr + 0.035, thr - 0.035, x) * smoothstep(0.84, 0.93, y) * smoothstep(0.0, -0.04, np.abs(z) - (0.02 + (y - 0.85) * 0.70))
    return m, thr


def sika_spots(rng, n_rows=7):
    """Centres (x, drop below the back line as a fraction of the flank, radius) of one flank's spots."""
    out = []
    for r in range(n_rows):
        f = 0.07 + 0.105 * r
        step = 0.062 + 0.006 * r
        x = -0.50 + rng.uniform(0, step)
        while x < 0.52:
            keep = 1.0 - 0.10 * r - 0.5 * smoothstep(0.3, 0.52, x) * (r > 3)
            if rng.random() < keep:
                out.append((x + rng.uniform(-0.008, 0.008), f + (0.0 if r == 0 else rng.uniform(-0.016, 0.016)),
                            rng.uniform(0.0105, 0.0150) * (1.0 - 0.04 * r)))
            x += step * rng.uniform(0.85, 1.15)
    return out


def paint_body(pt, rng, key, st, span=None):
    """The skin's region: the whole of it, or (span = the first and last ring) the stag's maned neck."""
    sl, U, Vv = pt.region(key)
    h, w = U.shape
    fr = np.interp(U[0], RING_U, np.arange(NR)) if span is None else span[0] + U[0] * (span[1] - span[0])
    i0 = np.clip(np.floor(fr).astype(int), 0, NR - 2)
    f = (fr - i0)[:, None]
    par = RINGS[i0] * (1 - f) + RINGS[i0 + 1] * f
    theta = -math.pi + 2 * math.pi * Vv[:, 0]
    P = sculpt(ring_points(par, theta)).transpose(1, 0, 2).astype(np.float32)  # (h, w, 3)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    FR = np.broadcast_to(fr[None, :], (h, w))
    TH = np.broadcast_to(theta[:, None], (h, w))
    side = np.abs(np.sin(TH))
    top = np.cos(TH)
    hs, mott = hair(rng, h, w, True)
    back_y = np.interp(X, RINGS[:HEAD0, 0], RINGS[:HEAD0, 1])    # the back line and the belly line over each point
    belly_y = np.interp(X, RINGS[:HEAD0, 2], RINGS[:HEAD0, 3])
    drop = (back_y - Y) / np.maximum(back_y - belly_y, 1e-3)

    col = coat(st, X, Y)
    trunk = smoothstep(0.72, 0.52, X)
    neckm = smoothstep(0.55, 0.70, X) * smoothstep(HEAD0 + 0.5, HEAD0 - 1.5, FR)
    col = mix(col, st["pale"], 0.72 * smoothstep(-0.40, -0.90, top) * trunk * smoothstep(-0.62, -0.50, X))   # belly
    col = mix(col, st["pale"], 0.32 * smoothstep(0.55, 0.92, drop) * smoothstep(-0.2, -0.7, top) * trunk)    # low on the flanks
    col = mix(col, st["pale"], 0.34 * smoothstep(-0.55, -0.95, top) * neckm)                                 # the throat
    col = mix(col, st["dark"], st["dorsal"] * smoothstep(0.90 if st["spots"] else 0.80, 0.995, top) * smoothstep(-0.52, -0.42, X)
              * smoothstep(HEAD0 + 0.5, HEAD0 - 1.0, FR))                                                    # the stripe along the spine
    hgt = np.zeros((h, w), np.float32)
    rough = np.full((h, w), 0.84, np.float32)
    ao = np.ones((h, w), np.float32)
    if st["spots"]:
        srng = np.random.default_rng(77)
        sp = np.zeros((h, w), np.float32)
        for sgn in (1, -1):
            on = (Z * sgn > 0)
            for sx, sf, sr in sika_spots(srng):
                box = (np.abs(X[0:1, :] - sx) < 0.2).ravel()   # (columns near the spot)
                if not box.any():
                    continue
                d2 = (X[:, box] - sx) ** 2 + ((drop[:, box] - sf) * 0.47) ** 2
                sp[:, box] = np.maximum(sp[:, box], smoothstep(1.25, 0.65, np.sqrt(d2) / sr) * on[:, box])
        sp *= smoothstep(HEAD0 - 4.5, HEAD0 - 6, FR) * smoothstep(0.75, 0.68, drop)
        col = mix(col, rgb(240, 232, 214), 0.92 * sp)
    # the rump patch, and what edges it
    rp, thr = rump_patch(st, X, Y, Z, top)
    rp = rp * smoothstep(3.6, 2.9, FR)
    col = mix(col, st["rump"], 0.95 * rp)
    if st["spots"]:
        edge = np.exp(-((X - thr - 0.028) / 0.020) ** 2) * smoothstep(0.90, 0.96, Y) * smoothstep(3.6, 2.9, FR) * smoothstep(0.1, 0.5, top)
        edge = np.maximum(edge, 0.8 * (smoothstep(0.0, 0.04, rp) - smoothstep(0.25, 0.6, rp)) * smoothstep(0.95, 1.03, Y))
        col = mix(col, rgb(26, 20, 18), 0.92 * np.clip(edge, 0, 1) * (1 - smoothstep(0.5, 0.9, rp)))
    else:
        edge = (smoothstep(0.0, 0.10, rp) - smoothstep(0.2, 0.7, rp))
        col = mix(col, st["dark"], 0.40 * np.clip(edge, 0, 1))
    # the folds where the thigh and the shoulder lie on the trunk
    fold = np.exp(-((X + 0.245) / 0.035) ** 2) * smoothstep(0.76, 0.86, Y) * smoothstep(1.12, 0.98, Y) \
        + 0.7 * np.exp(-((X - 0.335) / 0.035) ** 2) * smoothstep(0.72, 0.84, Y) * smoothstep(1.08, 0.94, Y)
    col *= (1 - 0.10 * fold * side)[..., None]
    ao *= 1 - 0.15 * fold * side
    under = smoothstep(-0.35, -0.95, top)
    ao *= 1 - 0.40 * under * trunk
    col *= (1 - 0.10 * under * trunk)[..., None]
    if span is not None:   # the stag's mane: long, dark, coarse hair, longest under the throat
        mm = smoothstep(span[0], span[0] + 2.6, FR) * smoothstep(span[1], span[1] - 1.3, FR)
        mm = mm * (0.72 + 0.28 * smoothstep(0.2, -0.8, top))
        shag = fbm(rng, h, w, 1.1, 5.0, 0.10, 1.0)
        lock = fbm(rng, h, w, 2.0, 1.5, 0.25, 1.0)
        col = mix(col, mix(st["dark"], st["base"], 0.25) * (1.0 + 0.10 * lock[..., None]), 0.72 * mm)
        col *= (1 + 0.06 * shag * mm)[..., None]
        hgt += (0.22 * shag + 0.10 * lock) * mm
        rough = mix(rough, 0.9, mm)
        ao *= 1 - 0.10 * mm * smoothstep(0.3, -0.6, lock)

    # the head
    d = ((X - POLL[0]) * HA[0] + (Y - POLL[1]) * HA[1]) / HS
    n = ((X - POLL[0]) * HN[0] + (Y - POLL[1]) * HN[1]) / HS
    Zh = Z / HS
    hm = smoothstep(HEAD0 - 1.0, HEAD0 + 0.5, FR)
    col = mix(col, st["face"], 0.62 * hm)
    brow = hm * smoothstep(0.55, 0.95, top) * smoothstep(0.34, 0.20, d) * smoothstep(0.0, 0.07, d)
    col = mix(col, st["dark"], (0.62 if st["spots"] else 0.36) * brow)                    # the dark brow
    col = mix(col, st["dark"], 0.30 * hm * smoothstep(0.75, 0.98, top) * smoothstep(0.26, 0.42, d))  # down the bridge of the nose
    col = mix(col, st["pale"], 0.40 * hm * smoothstep(-0.3, -0.9, top) * smoothstep(0.42, 0.2, d))   # under the jaw
    mouth_n = -0.120
    band = hm * smoothstep(0.375, 0.435, d)
    col = mix(col, st["cream"], 0.50 * band)                                                # the pale band behind the nose
    chin = hm * smoothstep(0.34, 0.41, d) * smoothstep(mouth_n + 0.004, mouth_n - 0.012, n)
    col = mix(col, rgb(226, 220, 206), 0.85 * chin)                                         # the white chin
    nose = hm * smoothstep(0.462, 0.482, d + 0.030 * (1 - side) * (top > 0)) * smoothstep(mouth_n - 0.002, mouth_n + 0.010, n)
    nose = np.maximum(nose, hm * smoothstep(0.500, 0.508, d))
    wet = fbm(rng, h, w, 1.5, 12.0)
    col = mix(col, NOSE * (1 + 0.10 * wet[..., None]), nose)
    rough = mix(rough, 0.36, nose)
    hgt += nose * wet * 0.5
    mouth = hm * np.exp(-((n - mouth_n) / 0.0045) ** 2) * smoothstep(0.385, 0.42, d) * smoothstep(0.2, 0.6, side + (d > 0.495))
    col = mix(col, NOSE * 0.6, 0.85 * mouth)
    hgt -= 1.5 * mouth
    lipspot = hm * np.exp(-(((d - 0.432) / 0.022) ** 2 + ((n - mouth_n + 0.012) / 0.010) ** 2)) * (side > 0.4)
    col = mix(col, NOSE, 0.75 * lipspot)                                                    # the dark spot on the lower lip
    nostril = hm * np.clip(1.25 - np.sqrt(((np.abs(Zh) - 0.024) / 0.012) ** 2 + ((n + 0.086) / 0.010) ** 2 + ((d - 0.498) / 0.022) ** 2), 0, 1)
    nostril = smoothstep(0.0, 0.35, nostril)
    col = mix(col, rgb(8, 6, 6), nostril)
    hgt -= 2.5 * nostril
    # the eyes: large, dark and wet, dark lids, a paler ring, the tear gland in front
    ed, en = d - EYE[0], n - EYE[1]
    e = np.sqrt((ed / 0.031) ** 2 + ((en - 0.22 * ed) / 0.021) ** 2) + 10 * (side < 0.35)
    col = mix(col, st["pale"], 0.42 * hm * smoothstep(2.1, 1.35, e))
    gland = hm * np.exp(-((en + 0.012 + 0.30 * (ed - 0.03)) / 0.0075) ** 2) * smoothstep(0.026, 0.040, ed) * smoothstep(0.085, 0.060, ed) * (side > 0.35)
    col = mix(col, rgb(30, 24, 22), 0.8 * gland)
    hgt -= 1.2 * gland
    lid = hm * smoothstep(1.42, 1.12, e)
    col = mix(col, rgb(30, 24, 22), lid)
    ball = hm * smoothstep(1.0, 0.84, e)
    col = mix(col, rgb(14, 10, 9), ball)
    glint = hm * np.exp(-(((ed + 0.008) / 0.005) ** 2 + ((en - 0.007) / 0.004) ** 2))
    col = mix(col, rgb(205, 210, 220), 0.8 * glint)
    rough = mix(rough, 0.12, ball)
    hgt += 3.0 * smoothstep(1.5, 0.3, e) * hm

    # hair
    hairy = 1 - np.maximum(nose, ball)
    col *= (1 + (0.022 * hs + 0.045 * mott) * hairy)[..., None]
    hgt += 0.14 * hs * hairy
    pt.put(key, col, hgt, rough, ao)


def paint_leg(pt, rng, st, hind):
    key = st["key"] + ("_hleg" if hind else "_fleg")
    L, LV = (HLEG, HLEG_V) if hind else (FLEG, FLEG_V)
    sl, U, Vv = pt.region(key)
    h, w = U.shape
    v = Vv[:, 0]
    y = np.interp(v, LV, L[:, 1])[:, None] + 0 * U
    x = np.interp(v, LV, L[:, 0])[:, None] + 0 * U
    ang = (U - 0.5) * 2 * math.pi
    front = np.cos(ang)        # 1 at the front of the leg, -1 behind
    inner = smoothstep(0.05, -0.75, np.sin(ang))  # 1 on the inside
    hs, mott = hair(rng, h, w, False)
    col = coat(st, x, y)   # as the trunk, where the leg leaves it
    col = mix(col, st["leg"], 0.75 * smoothstep(0.72, 0.42, y) * (0.75 + 0.25 * front))
    col = mix(col, st["pale"], 0.55 * inner * smoothstep(0.10, 0.4, y) * smoothstep(1.0, 0.8, y))
    col = mix(col, st["pale"], 0.30 * smoothstep(-0.3, -0.9, front) * smoothstep(0.60, 0.40, y) * smoothstep(0.08, 0.14, y))  # paler down the back
    if hind:   # the rump patch comes round onto the back of the thigh
        rp = smoothstep(-0.55, -0.92, front) * smoothstep(0.84, 0.93, y) * (1 - 0.6 * inner)
        col = mix(col, st["rump"], 0.9 * rp)
        col = mix(col, rgb(26, 20, 18) if st["spots"] else st["dark"], (0.8 if st["spots"] else 0.35) * smoothstep(-0.35, -0.55, front) * smoothstep(-0.72, -0.55, front)
                  * smoothstep(0.86, 0.95, y) * (1 - 0.6 * inner))
        if st["spots"]:   # the pale gland below the hock, on the outside
            g = np.exp(-(((y - 0.40) / 0.035) ** 2 + ((np.sin(ang) - 0.8) / 0.5) ** 2))
            col = mix(col, rgb(214, 200, 176), 0.75 * g)
    if st["spots"]:   # spots on the haunch and the shoulder
        srng = np.random.default_rng(5 + hind)
        for _ in range(9 if hind else 5):
            cu, cy = srng.uniform(0.55, 0.95), srng.uniform(0.80, 1.0)
            if hind and cu < 0.75 and cy > 0.9:   # (not on the rump patch's edge)
                cy -= 0.1
            g = smoothstep(1.2, 0.6, np.sqrt(((U - cu) * 0.5) ** 2 + (y - cy) ** 2) / 0.016)
            col = mix(col, rgb(240, 232, 214), 0.9 * g)
    hgt = 0.12 * hs
    rough = np.full((h, w), 0.84, np.float32)
    ao = 1 - 0.35 * inner * smoothstep(0.5, 0.9, y)
    col *= (1 + 0.022 * hs + 0.04 * mott)[..., None]
    dn = fbm(rng, h, w, 2.0, 3.0)
    dirt = np.clip(smoothstep(0.16, 0.03, y) * (0.35 + 0.25 * dn), 0, 0.6)
    col = mix(col, DIRT * (1 + 0.1 * dn[..., None]), dirt)
    # dew claws behind the fetlock, the hoof: small, black, cloven
    dew = np.exp(-(((y - 0.095) / 0.012) ** 2 + ((np.abs(U - 0.5) - 0.42) / 0.05) ** 2)) * (front < 0)
    col = mix(col, HOOF, 0.8 * dew)
    hoof = smoothstep(0.046, 0.038, y + 0.003 * np.sin(U * 2 * math.pi * 7))
    grain = fbm(rng, h, w, 1.0, 6.0, 1.0, 0.12)
    hc = HOOF * (1 + 0.16 * grain[..., None]) + 0.05 * smoothstep(0.03, 0.0, y)[..., None] * DIRT
    col = mix(col, hc, hoof)
    cleft = np.exp(-((U - 0.5) / 0.03) ** 2) * hoof   # cloven: the gap between the two claws, in front
    cleft = np.maximum(cleft, 0.7 * np.exp(-((np.minimum(U, 1 - U)) / 0.03) ** 2) * hoof)  # and behind
    col = mix(col, rgb(10, 8, 8), 0.9 * cleft)
    hgt = hgt * (1 - hoof) + hoof * (0.6 * grain - 3.0 * cleft)
    rough = mix(rough, 0.5, hoof)
    pt.put(key, col, hgt, rough, ao)


def paint_small(pt, rng):
    for st in (RED, SIKA):
        # tail: v down to the tip; the outside (away from the rump) is the middle of u
        sl, U, Vv = pt.region(st["key"] + "_tail")
        h, w = U.shape
        hs, mott = hair(rng, h, w, False)
        outer = smoothstep(0.30, 0.12, np.abs(U - 0.5))
        if st["spots"]:
            col = mix(st["rump"], rgb(26, 20, 18), 0.92 * smoothstep(0.26, 0.10, np.abs(U - 0.5)) * smoothstep(0.92, 0.7, Vv))
        else:
            col = mix(st["rump"] * 0.97, st["base"] * 0.9, 0.75 * outer * smoothstep(1.0, 0.45, Vv))
        col = col * (1 + 0.07 * hs + 0.04 * mott)[..., None]
        pt.put(st["key"] + "_tail", col, 1.0 * hs, np.full((h, w), 0.86, np.float32), 1 - 0.15 * (1 - Vv))
        # ears: the back in the coat's colour with a dark edge; the inside pale and long-haired
        for part in ("_ear_out", "_ear_in"):
            sl, U, Vv = pt.region(st["key"] + part)
            h, w = U.shape
            hs, mott = hair(rng, h, w, True, 0.6)
            rim = np.clip(smoothstep(0.30, 0.48, np.abs(Vv - 0.5)) + smoothstep(0.8, 1.0, U), 0, 1)
            if part == "_ear_out":
                col = mix(mix(st["face"], st["base"], 0.5) * 0.95, st["dark"] * 0.8, 0.55 * rim)
                k = 0.07
            else:
                col = mix(rgb(222, 212, 194), rgb(150, 118, 100), 0.55 * smoothstep(0.30, 0.05, np.abs(Vv - 0.5)) * smoothstep(0.7, 0.1, U))
                col = mix(col, st["dark"] * 0.7, 0.85 * smoothstep(0.36, 0.48, np.abs(Vv - 0.5)))
                k = 0.06
            col = col * (1 + k * hs + 0.04 * mott)[..., None]
            pt.put(st["key"] + part, col, (0.5 if part == "_ear_out" else 0.8) * hs, np.full((h, w), 0.86, np.float32),
                   None if part == "_ear_out" else 1 - 0.35 * smoothstep(0.6, 0.0, U))
    # antler: brown, grooved and pearled bone, darker at the burr, the tips worn pale
    sl, U, Vv = pt.region("antler")
    h, w = U.shape
    g = fbm(rng, h, w, 1.2, 4.0, 1.0, 0.08)
    pearl = fbm(rng, h, w, 0.8, 14.0)
    col = mix(rgb(104, 74, 48), rgb(70, 48, 32), 0.5 + 0.35 * g)
    col = mix(col, rgb(52, 36, 26), 0.6 * smoothstep(0.10, 0.0, Vv))
    col = mix(col, rgb(214, 200, 172), smoothstep(0.80, 0.97, Vv + 0.04 * g))
    col = col * (1 + 0.06 * pearl)[..., None]
    pt.put("antler", col, (1.2 * g + 0.6 * pearl) * smoothstep(0.95, 0.7, Vv), mix(0.6, 0.38, smoothstep(0.8, 0.97, Vv)) + 0 * U)


def build_textures():
    rng = np.random.default_rng(20262)
    pt = Paint()
    # what no region covers is plain coat, so the mean colour (the far tint) is a deer's
    hs, mott = hair(rng, S, S, True)
    pt.col = (RED["base"] * (1 + 0.05 * hs + 0.04 * mott)[..., None]).astype(np.float32)
    for st in (RED, SIKA):
        paint_body(pt, rng, st["key"], st)
        paint_leg(pt, rng, st, False)
        paint_leg(pt, rng, st, True)
    paint_body(pt, rng, "mane", RED, span=(MANE0, HEAD0))
    paint_small(pt, rng)
    paint_marmot(pt, rng)
    save_rgb(os.path.join(TEX, ATLAS + "_albedo.jpg"), pt.col, 92)
    save_rgb(os.path.join(TEX, ATLAS + "_normal.png"), encode_normal(pt.nrm))
    save_rgb(os.path.join(TEX, ATLAS + "_rough.jpg"), np.clip(pt.rough, 0, 1), 90)
    save_rgb(os.path.join(TEX, ATLAS + "_mask.png"), np.ones((S, S), np.float32))
    save_rgb(os.path.join(TEX, ATLAS + "_ao.png"), np.clip(pt.ao, 0, 1))
    print("wrote the %s atlas to %s" % (ATLAS, TEX))


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def reg_uv(key, u, v):
    x0, y0, x1, y1 = REG[key]
    return ((x0 + INSET + np.clip(u, 0, 1) * (x1 - x0 - 2 * INSET)) / S, (y0 + INSET + np.clip(v, 0, 1) * (y1 - y0 - 2 * INSET)) / S)


class Mesh(bp.MeshBuilder):
    def grid(self, P, key, u, v, wrap=True, facing=None, swap=False, blend=None, rowreg=None):
        """A grid of points P (rows, cols, 3) as smooth quads; round the columns if wrap. u (cols + wrap,)
        and v (rows,) are its place in the atlas region `key` (swap: the rows run across the region). A row drawn to a point is one vertex.
        The normals face away from the grid's middle, or towards `facing`. blend = (weight of each row,
        points, their normals): the rows' normals lean that much to those of the skin they lie on, so
        that a limb's root shades as one with the trunk. rowreg = {row: (key, v of this row, v of the
        next)}: the quads from that row to the next are painted from another region (the stag's mane).
        Returns the points and their normals."""
        P = np.asarray(P, float)
        R, C = P.shape[:2]
        Cq = C if wrap else C - 1
        idx = np.zeros((R, C), int)
        pole = [bool(np.abs(P[i] - P[i, :1]).max() < 1e-9) for i in range(R)]
        for i in range(R):
            if pole[i]:
                idx[i, :] = self.vert(P[i, 0])
            else:
                idx[i, :] = [self.vert(P[i, j]) for j in range(C)]
        N = np.zeros((R, C, 3))
        ctr = P.reshape(-1, 3).mean(0)
        sgn = 0.0
        for i in range(R - 1):
            for j in range(Cq):
                j1 = (j + 1) % C
                fn = np.cross(P[i + 1, j1] - P[i, j], P[i + 1, j] - P[i, j1])
                for q in ((i, j), (i, j1), (i + 1, j1), (i + 1, j)):
                    N[q] += fn
                c = (P[i, j] + P[i, j1] + P[i + 1, j1] + P[i + 1, j]) / 4
                sgn += float(np.dot(fn, facing)) if facing is not None else float(np.dot(fn, c - ctr))
        for i in range(R):
            if pole[i]:
                N[i] = N[i].sum(0)
        N = unit(N)
        if sgn < 0:
            N = -N
        if blend is not None:
            bw, bP, bN = blend
            for i in range(R):
                if bw[i] > 0:
                    d2 = ((P[i][:, None, :] - bP[None, :, :]) ** 2).sum(-1)
                    near = np.argsort(d2, axis=1)[:, :4]
                    wt = 1.0 / (np.take_along_axis(d2, near, 1) + 1e-4)
                    nb = unit((bN[near] * wt[..., None]).sum(1))
                    N[i] = unit(N[i] * (1 - bw[i]) + nb * bw[i])
        for i in range(R - 1):
            rk, rv = key, {i: v[i], i + 1: v[i + 1]}
            if rowreg and i in rowreg:
                rk, rv = rowreg[i][0], {i: rowreg[i][1], i + 1: rowreg[i][2]}
            for j in range(Cq):
                j1 = (j + 1) % C
                q = [(i, j, j), (i, j1, j + 1), (i + 1, j1, j + 1), (i + 1, j, j)]
                for tri in ((0, 1, 2), (0, 2, 3)):
                    c3 = [q[k] for k in tri]
                    ids = [int(idx[a, b]) for a, b, _ in c3]
                    p3 = [P[a, b] for a, b, _ in c3]
                    g = np.cross(p3[1] - p3[0], p3[2] - p3[0])
                    if len(set(ids)) < 3 or np.linalg.norm(g) < 1e-9:
                        continue
                    n3 = [N[a, b] for a, b, _ in c3]
                    # a corner whose smooth normal looks away from this face (a sharp fold) takes the face's
                    gs = unit(g) * (1 if np.dot(g, n3[0] + n3[1] + n3[2]) >= 0 else -1)
                    n3 = [n if np.dot(n, gs) > 0.05 else unit(n + gs * (0.1 - np.dot(n, gs))) for n in n3]
                    t3 = [reg_uv(rk, rv[a], u[cu]) if swap else reg_uv(rk, u[cu], rv[a]) for a, _, cu in c3]
                    if np.dot(g, gs) < 0:
                        ids, n3, t3 = ids[::-1], n3[::-1], t3[::-1]
                    self.tri(ids, t3, n3)
        return P.reshape(-1, 3), N.reshape(-1, 3)


def tube_points(path, rf, rl, C, ref=(1, 0, 0), out=(0, 0, 1), flat_end=False, notch=()):
    """Rings round a path: radius rf along `ref` (made square to the path), rl across, towards `out` at
    a quarter turn. The angle runs from the back (-pi) by the inside to the front (0) and round the outside."""
    path = np.asarray(path, float)
    K = len(path)
    tan = np.zeros_like(path)
    tan[1:-1] = unit(unit(path[2:] - path[1:-1]) + unit(path[1:-1] - path[:-2]))
    tan[0], tan[-1] = unit(path[1] - path[0]), unit(path[-1] - path[-2])
    if flat_end:
        tan[-1] = tan[-2] = (0, -1, 0)
    phis = -math.pi + 2 * math.pi * np.arange(C) / C
    f = unit(np.asarray(ref, float) - np.dot(ref, tan[0]) * tan[0])
    sg = 1.0 if np.dot(np.cross(tan[0], f), out) >= 0 else -1.0
    P = np.zeros((K, C, 3))
    for i in range(K):
        f = unit(f - np.dot(f, tan[i]) * tan[i])
        l = sg * np.cross(tan[i], f)
        k = 1.0 / max(0.5, abs(np.dot(tan[i], unit(path[min(i + 1, K - 1)] - path[max(i - 1, 0)])))) if 0 < i < K - 1 else 1.0
        cq, sq = np.sign(np.cos(phis)) * np.abs(np.cos(phis)) ** 0.88, np.sign(np.sin(phis)) * np.abs(np.sin(phis)) ** 0.88   # a little square
        P[i] = path[i] + np.outer(cq * rf[i] * min(k, 1.3), f) + np.outer(sq * rl[i], l)
        if i in notch:  # the cleft of the hoof
            P[i, C // 2] = path[i] + 0.55 * (P[i, C // 2] - path[i])
    return P


# ----------------------------------------------------------------------------------------------
# poses
# ----------------------------------------------------------------------------------------------
# neck: (pitch, yaw) in degrees at the neck base, mid neck and poll; graze: the neck base is turned
# down until the muzzle is in the grass. legs: swing of FL, FR, HL, HR in degrees (+ = hoof forward;
# L is the +Z side). roll: of the trunk at the shoulders and at the hips (the lying hind), drop: how far
# it sinks. ears: (back, up, out) of each ear's axis on the head at rest; tail: its lift.
EARS_ALERT = (-0.10, 0.90, 0.42)
EARS_EASY = (-0.42, 0.52, 0.80)
POSES = {
    "deer_0": dict(kind="red_hind", neck=((-80, 0), (-22, 3), (70, 4)), graze=True, reach=0.06, legs=(9, -7, -3, 4), ears=EARS_EASY),
    "deer_1": dict(kind="red_hind", neck=((26, -10), (8, -14), (-14, -22)), legs=(1, -2, 2, -3), ears=EARS_ALERT, tail=0.3),
    "deer_2": dict(kind="red_stag", neck=((20, 5), (6, 5), (-12, 7)), legs=(3, -3, -4, 3), ears=EARS_EASY),
    "deer_3": dict(kind="red_hind", neck=((30, -6), (8, -8), (-22, -9)), lying=True, roll=(5, 16), drop=0.615, sink=0.03, ears=EARS_ALERT),
    "sika_0": dict(kind="sika_hind", neck=((-80, 0), (-22, -3), (70, -5)), graze=True, reach=0.06, legs=(-6, 8, 4, -3), ears=EARS_EASY),
    "sika_1": dict(kind="sika_hind", neck=((26, 9), (8, 13), (-14, 20)), legs=(-2, 1, -3, 2), ears=EARS_ALERT, tail=0.3),
    "sika_2": dict(kind="sika_stag", neck=((22, -4), (6, -5), (-13, -6)), legs=(-3, 3, 3, -4), ears=EARS_EASY),
}


def rot_joint(P, pivot, pitch, yaw, w):
    """Turn the points by pitch (about Z) then yaw (about Y) times their weights w about the pivot."""
    a, b = np.radians(pitch) * w, np.radians(yaw) * w
    x, y, z = P[..., 0] - pivot[0], P[..., 1] - pivot[1], P[..., 2]
    x, y = np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y
    x, z = np.cos(b) * x + np.sin(b) * z, -np.sin(b) * x + np.cos(b) * z
    return np.stack([x + pivot[0], y + pivot[1], z], -1)


class Pose:
    def __init__(self, name):
        self.spec = POSES[name]
        self.kind = KINDS[self.spec["kind"]]
        self.rings = kind_rings(self.kind)
        self.neck = [list(j) for j in self.spec["neck"]]
        self.lying = self.spec.get("lying", False)
        if self.spec.get("graze"):
            lo, hi = -150.0, 0.0   # more negative = lower; find the turn that puts the muzzle in the grass
            head = sculpt(ring_points(self.rings[HEAD0:], np.linspace(-math.pi, math.pi, 13)))
            wts = self.rings[HEAD0:, 8:11]
            for _ in range(40):
                mid = (lo + hi) / 2
                self.neck[0][0] = mid
                if self.skin(head, wts[:, None, :])[..., 1].min() > 0.012:
                    hi = mid
                else:
                    lo = mid

    def trunk(self, P, restx):
        """The trunk's own move (the lying hind): a roll growing from the shoulders to the hips, and down."""
        if not self.lying:
            return P
        rf, rr = self.spec["roll"]
        a = np.radians(rf + (rr - rf) * smoothstep(0.45, -0.45, restx))
        y, z = P[..., 1] - 0.92, P[..., 2] * (1 + 0.10 * smoothstep(0.5, 0.2, restx))   # the belly spreads
        y, z = np.cos(a) * y + np.sin(a) * z, -np.sin(a) * y + np.cos(a) * z   # the back leans to -Z, the belly shows to +Z
        sink = self.spec["drop"] + self.spec.get("sink", 0.0) * smoothstep(-0.15, -0.5, restx)   # the hip down on the ground
        return np.stack([P[..., 0], y + 0.92 - sink, z], -1)

    def skin(self, P, w):
        """Rest points to posed ones; w (..., 3) are the neck joints' weights."""
        P = np.asarray(P, float)
        w = np.broadcast_to(np.asarray(w, float), P.shape[:-1] + (3,))
        restx = np.minimum(P[..., 0], 0.55)
        reach = self.spec.get("reach", 0.0)   # the neck stretched out, to graze
        if reach:
            ax = unit(POLL - JOINTS[0])
            P = P + w[..., 0:1] * reach * np.array([ax[0], ax[1], 0.0])
        for j in (2, 1, 0):
            P = rot_joint(P, JOINTS[j], self.neck[j][0], self.neck[j][1], w[..., j])
        return self.trunk(P, restx)

    def rigid(self, P):
        return self.skin(P, (0, 0, 0))

    def head(self, P):
        return self.skin(P, (1, 1, 1))


def stand_leg(L, side, swing):
    """A standing leg swung from its top by `swing` degrees, the hoof kept flat on the ground."""
    P = np.stack([L[:, 0], L[:, 1], side * L[:, 4]], -1)
    a = math.radians(swing)
    piv = P[0].copy()
    for i in range(1, len(P)):
        k = 0.5 if i == 1 else 1.0
        x, y = P[i, 0] - piv[0], P[i, 1] - piv[1]
        P[i, 0] = piv[0] + math.cos(a * k) * x - math.sin(a * k) * y
        P[i, 1] = piv[1] + math.sin(a * k) * x + math.cos(a * k) * y
    foot = P[7, 1] - L[7, 1]   # the fetlock back to its height: the leg shortens a little
    for i in range(2, len(P)):
        P[i, 1] -= foot * (i - 1) / 6.0 if i < 7 else foot
    for i in (8, 9, 10):
        P[i, 0] = P[7, 0] + (L[i, 0] - L[7, 0])
        P[i, 1] = L[i, 1]
    return P


# The lying hind's legs, where they are on the ground (x, y, z; the hind legs' first stations follow the
# trunk). Each leg is one or two tubes of stations (a leg folded right back on itself is two); the last
# list thins the stations' fore-and-aft radius, for muscle lying slack.
def lying_legs(pose):
    def top(L, side, ids):
        return [pose.rigid(np.array([L[i, 0], L[i, 1], side * L[i, 4]])) for i in ids]
    out = []
    # the forelegs: folded, the forearm out from under the brisket, the knee forward, the cannon tucked back under it
    out.append(("fleg", FLEG, FLEG_V, 1, [2, 3, 4, 5],
                [(0.40, 0.085, 0.085), (0.50, 0.060, 0.125), (0.60, 0.045, 0.150), (0.672, 0.042, 0.158)], (0, 1, 0), "end",
                [0.7, 0.8, 1, 1]))
    out.append(("fleg", FLEG, FLEG_V, 1, [5, 6, 7, 8, 9, 10],
                [(0.672, 0.034, 0.150), (0.53, 0.024, 0.118), (0.385, 0.028, 0.092), (0.345, 0.024, 0.086), (0.32, 0.028, 0.082), (0.285, 0.030, 0.076)],
                (0, 1, 0), "start", None))
    out.append(("fleg", FLEG, FLEG_V, -1, [2, 3, 4, 5],
                [(0.41, 0.085, -0.105), (0.52, 0.060, -0.150), (0.63, 0.045, -0.178), (0.705, 0.042, -0.186)], (0, 1, 0), "end",
                [0.7, 0.8, 1, 1]))
    out.append(("fleg", FLEG, FLEG_V, -1, [5, 6, 7, 8, 9, 10],
                [(0.705, 0.034, -0.178), (0.565, 0.024, -0.150), (0.42, 0.028, -0.128), (0.38, 0.024, -0.122), (0.355, 0.028, -0.118), (0.32, 0.030, -0.112)],
                (0, 1, 0), "start", None))
    # +Z hind leg (the upper one): thigh on the flank, stifle up against the belly, hock back, cannon
    # forward along the ground
    out.append(("hleg", HLEG, HLEG_V, 1, [0, 1, 2, 3, 4, 5],
                top(HLEG, 1, (0, 1)) + [(-0.285, 0.150, 0.215), (-0.385, 0.095, 0.255), (-0.485, 0.058, 0.278), (-0.545, 0.046, 0.286)],
                (1, 0, 0), "end", [0.9, 0.8, 0.6, 0.72, 0.9, 1]))
    out.append(("hleg", HLEG, HLEG_V, 1, [5, 6, 7, 8, 9, 10],
                [(-0.545, 0.036, 0.292), (-0.385, 0.026, 0.296), (-0.215, 0.029, 0.300), (-0.175, 0.024, 0.300), (-0.150, 0.028, 0.300), (-0.115, 0.030, 0.300)],
                (0, 1, 0), "start", None))
    # -Z hind leg (under the body): its thigh fills in under the rump, its shank and hoof show beside the belly
    out.append(("hleg", HLEG, HLEG_V, -1, [0, 1, 2],
                top(HLEG, -1, (0, 1)) + [(-0.36, 0.06, -0.06)], (1, 0, 0), "end", [0.9, 0.9, 0.8]))
    out.append(("hleg", HLEG, HLEG_V, -1, [5, 6, 7, 8, 9, 10],
                [(-0.40, 0.036, 0.13), (-0.26, 0.026, 0.185), (-0.115, 0.029, 0.235), (-0.078, 0.024, 0.246), (-0.055, 0.028, 0.254), (-0.02, 0.030, 0.265)],
                (0, 1, 0), "start", None))
    return out


def build_deer(name, far=False):
    pose = Pose(name)
    spec, kind = pose.spec, pose.kind
    st = kind["st"]
    key = st["key"]
    hs = kind["hs"]
    R = pose.rings
    antler = kind.get("antler")
    m = Mesh()
    C = 5 if far else 16
    # --- trunk, neck, head: one skin
    rows = ([0, 3, 8, 11, 15, 18, 24] if antler else [0, 2, 6, 10, 13, 16, 19, 24]) if far else list(range(NR))
    off = 0.5 if far else 0.0   # (the far twin: a vertex on the spine, the belly flat)
    theta = -math.pi + 2 * math.pi * (np.arange(C) + off) / C
    P = sculpt(ring_points(R[rows], theta))
    P = pose.skin(P, R[rows, None, 8:11])
    if pose.lying:
        P[..., 1] = np.maximum(P[..., 1], 0.0)
    rowreg = None
    if kind.get("mane") and not far:
        rowreg = {i: ("mane", (i - MANE0) / (HEAD0 - MANE0), (i + 1 - MANE0) / (HEAD0 - MANE0)) for i in range(MANE0, HEAD0)}
    skinP, skinN = m.grid(P, key, (np.arange(C + 1) + off) / C, RING_U[rows], swap=True, rowreg=rowreg)
    root = np.array([1.0, 1.0, 0.7, 0.25] + [0.0] * 8)   # how far a leg's stations take the trunk's normals

    # --- legs
    Cl = 3 if far else 8
    ul = np.arange(Cl + 1) / Cl
    lk = kind["leg"]
    if pose.lying:
        for lkey, L, LV, side, ids, pts, ref, cap, thin in lying_legs(pose):
            if far and not ((lkey == "fleg" and cap != "start") or (lkey == "hleg" and side > 0 and cap == "start")):
                continue   # from far off: the forearms and the upper hind leg's shank
            thin = np.ones(len(ids)) if thin is None else np.asarray(thin, float)
            if far:
                keep = [0, len(ids) - 1]
                ids, pts, thin = [ids[i] for i in keep], [pts[i] for i in keep], thin[keep]
            T = tube_points(pts, L[ids, 2] * thin * lk, L[ids, 3] * lk, Cl, ref=ref, out=(0, 0, side),
                            notch=() if far else [i for i, s in enumerate(ids) if s >= 9])
            v = list(LV[ids])
            bw = list(root[ids])
            pts = np.asarray(pts, float)

            def dome(ring, c, d):   # a rounded end: the ring drawn in, then a point
                return [c + 0.6 * d + 0.62 * (ring - c), np.repeat((c + d)[None, :], Cl, 0)]
            if cap == "start" and not far:
                T = np.concatenate([np.array(dome(T[0], pts[0], 0.03 * unit(pts[0] - pts[1]))[::-1]), T])
                v, bw = [v[0]] * 2 + v, [0.0] * 2 + bw
            if cap == "end" and not far:
                T = np.concatenate([T, np.array(dome(T[-1], pts[-1], 0.032 * unit(pts[-1] - pts[-2])))])
                v, bw = v + [v[-1]] * 2, bw + [0.0] * 2
            if cap in ("start", "sole") and not far:
                T = np.concatenate([T, np.repeat(pts[-1][None, None, :], Cl, 1)])
                v, bw = v + [1.0], bw + [0.0]
            T[..., 1] = np.maximum(T[..., 1], 0.0)
            m.grid(T, key + "_" + lkey, ul, v, blend=None if far else (bw, skinP, skinN))
    else:
        for (lkey, L, LV), side, swing in zip((("fleg", FLEG, FLEG_V),) * 2 + (("hleg", HLEG, HLEG_V),) * 2, (1, -1, 1, -1), spec["legs"]):
            pts = stand_leg(L, side, swing)
            pts[:, 2] *= kind["girth"]
            ids = [0, 5, 10] if far else list(range(11))
            T = tube_points(pts[ids], L[ids, 2] * lk * (1.5 if far else 1.0), L[ids, 3] * lk * (1.5 if far else 1.0), Cl, out=(0, 0, side), flat_end=True,
                            notch=() if far else (9, 10))
            v = list(LV[ids])
            if not far:  # the sole
                T = np.concatenate([T, np.repeat(pts[-1][None, None, :], Cl, 1)])
                v = v + [1.0]
            m.grid(T, key + "_" + lkey, ul, v, blend=None if far else (root[:len(T)], skinP, skinN))

    # --- antlers (in the head's frame, then with the head)
    if antler:
        for s in (1, -1):
            ped = head_pt(0.078, 0.006, s * 0.052, hs)

            def at(p):
                return ped + np.array([p[0], p[1], s * p[2]])
            beam = np.array([at(p) for p in antler["beam"]])
            if far:
                ids = [0, 3, 5]
                T = pose.head(tube_points(beam[ids], [0.03, 0.024, 0.0], [0.03, 0.024, 0.0], 3, ref=(1, 0, 0), out=(0, 0, 1)))
                m.grid(T, "antler", np.arange(4) / 3, [0.0, 0.5, 1.0])
                continue
            r = antler["r"]
            T = pose.head(tube_points(beam, r, r, 4, ref=(1, 0, 0), out=(0, 0, 1)))
            m.grid(T, "antler", np.arange(5) / 4, np.linspace(0.0, 1.0, len(beam)))
            for a, b, c, tr in antler["tines"]:
                tp = np.array([at(a), at(b), at(c)])
                T = pose.head(tube_points(tp, [tr, tr * 0.72, 0.0], [tr, tr * 0.72, 0.0], 3, ref=(0, 0, 1), out=(0, 1, 0)))
                m.grid(T, "antler", np.arange(4) / 3, [0.3, 0.7, 1.0])
    if far:
        return finish(m, kind["scale"])

    # --- tail
    lift = spec.get("tail", 0.0)
    tp = [np.array([TAIL[0, 0] + (x - TAIL[0, 0]) * (1 + 0.5 * lift), TAIL[0, 1] + (y - TAIL[0, 1]) * (1 - 0.5 * lift), 0.0]) for x, y, _ in TAIL]
    tp = [pose.rigid(p) for p in tp]
    if pose.lying:
        tp = [np.array([p[0], max(p[1], 0.02), p[2]]) for p in tp]
    T = tube_points(tp, TAIL[:, 2] * 0.62, TAIL[:, 2], 4, ref=(-1, 0, 0), out=(0, 0, 1))
    T[-1] = np.asarray(tp[-1], float)
    T[..., 1] = np.maximum(T[..., 1], 0.0)
    m.grid(T, key + "_tail", (np.arange(5) / 4 + 0.5) % 1.0001, TAIL_V)

    # --- ears (in the head's frame, then with the head)
    fwd, upw = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    for s in (1, -1):
        e = spec["ears"]
        root_e = head_pt(0.034, -0.052, s * 0.080, hs)
        ax = unit(np.array([e[0], e[1], s * e[2]]))
        wd = unit(np.cross(ax, np.cross(0.2 * upw + 1.0 * fwd if e is EARS_ALERT else 0.5 * upw + 0.5 * fwd, ax)))   # the ear's width
        back = unit(np.cross(wd, ax)) * s
        if e is EARS_ALERT:   # the cup opens forward and a little outward
            if np.dot(back, fwd) > 0:
                back = -back
            wd = unit(np.cross(ax, np.array([-1.0, 0, 0]) + 0.35 * np.array([0, 0, -s]) - np.dot(ax, [-1.0, 0, 0]) * ax))
            back = unit(np.cross(wd, ax))
            if np.dot(back, fwd) > 0:
                back = -back
        elif np.dot(back, fwd + np.array([0, 0.5, 0])) > 0:
            back = -back
        tt = np.array([0.0, 0.3, 0.68, 1.0])
        hw = np.array([0.022, 0.041, 0.035, 0.007])
        for sheet, ek, cup in ((0, "_ear_out", 0.022), (1, "_ear_in", 0.012)):
            G = np.array([[root_e + ax * 0.185 * t + wd * k * w + back * (cup * (1 - k * k) * (1 - 0.6 * t) + 0.006 * t * t)
                           for k in (-1, 0, 1)] for t, w in zip(tt, hw)])
            G = pose.head(G)
            m.grid(G, key + ek, [0.0, 0.5, 1.0], tt, wrap=False, swap=True,
                   facing=pose.head(root_e + back) - pose.head(root_e) if sheet == 0 else pose.head(root_e - back) - pose.head(root_e))
    return finish(m, kind["scale"])


def finish(m, scale=1.0):
    lo = min(v[1] for v in m.verts)
    m.verts = [(v[0] * scale, (v[1] - lo) * scale, v[2] * scale) for v in m.verts]
    return m


# ----------------------------------------------------------------------------------------------
# the marmot
# ----------------------------------------------------------------------------------------------
# Thirteen rings (as the deer's: back point, belly point, half width, widest, squareness), drawn twice.
M_FOURS = np.array([
    (-0.250, 0.095, -0.250, 0.095, 0.0, 0.5, 2.0, 2.0),      # 0  the rear, drawn to a point
    (-0.238, 0.150, -0.232, 0.040, 0.062, 0.55, 2.0, 2.2),   # 1
    (-0.195, 0.196, -0.188, 0.022, 0.098, 0.60, 2.0, 2.4),   # 2  haunches
    (-0.115, 0.218, -0.112, 0.016, 0.114, 0.62, 2.0, 2.5),   # 3
    (-0.025, 0.218, -0.025, 0.016, 0.114, 0.62, 2.0, 2.5),   # 4  belly
    (0.060, 0.200, 0.060, 0.020, 0.102, 0.60, 2.0, 2.4),     # 5
    (0.125, 0.172, 0.128, 0.026, 0.084, 0.56, 2.0, 2.2),     # 6  shoulders
    (0.170, 0.150, 0.174, 0.030, 0.068, 0.52, 2.0, 2.1),     # 7  neck
    (0.204, 0.138, 0.206, 0.022, 0.063, 0.50, 2.1, 2.0),     # 8  cheeks
    (0.236, 0.122, 0.236, 0.014, 0.056, 0.48, 2.2, 2.0),     # 9  eyes
    (0.264, 0.098, 0.260, 0.010, 0.044, 0.48, 2.2, 2.1),     # 10 muzzle
    (0.284, 0.070, 0.278, 0.012, 0.031, 0.50, 2.3, 2.3),     # 11
    (0.294, 0.036, 0.294, 0.036, 0.0, 0.5, 2.0, 2.0),        # 12 the nose
])
M_UP = np.array([
    (-0.030, 0.000, -0.030, 0.000, 0.0, 0.5, 2.0, 2.0),      # 0  what it sits on
    (-0.118, 0.022, 0.066, 0.012, 0.092, 0.50, 2.3, 2.3),    # 1
    (-0.142, 0.085, 0.100, 0.062, 0.118, 0.52, 2.1, 2.2),    # 2  haunches
    (-0.138, 0.165, 0.116, 0.140, 0.120, 0.52, 2.0, 2.1),    # 3  belly
    (-0.118, 0.245, 0.108, 0.222, 0.108, 0.50, 2.0, 2.0),    # 4
    (-0.094, 0.318, 0.092, 0.298, 0.092, 0.50, 2.0, 2.0),    # 5
    (-0.072, 0.375, 0.076, 0.352, 0.078, 0.50, 2.0, 2.0),    # 6  shoulders
    (-0.058, 0.408, 0.060, 0.376, 0.068, 0.50, 2.0, 2.0),    # 7  neck
    (-0.054, 0.456, 0.058, 0.384, 0.063, 0.50, 2.1, 2.0),    # 8  cheeks
    (-0.014, 0.494, 0.074, 0.387, 0.056, 0.48, 2.2, 2.0),    # 9  eyes
    (0.040, 0.492, 0.095, 0.395, 0.044, 0.48, 2.2, 2.1),     # 10 muzzle
    (0.084, 0.466, 0.112, 0.403, 0.031, 0.50, 2.3, 2.3),     # 11
    (0.122, 0.430, 0.122, 0.430, 0.0, 0.5, 2.0, 2.0),        # 12 the nose
])
M_NR = len(M_FOURS)


def _m_ring_u():
    c = (M_FOURS[:, 0:2] + M_FOURS[:, 2:4]) / 2
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    seg[7:] *= 1.8
    seg[0] *= 0.5
    u = np.concatenate([[0], np.cumsum(seg)])
    return u / u[-1]


M_RING_U = _m_ring_u()
# Each pose: the rings; legs as (stations (x, y, |z|), radii), fore then hind; the tail's path; the
# ears' ring and angle.
M_POSES = {
    "marmot_0": dict(rings=M_UP,
                     fore=([(0.046, 0.336, 0.070), (0.090, 0.300, 0.058), (0.112, 0.262, 0.040), (0.118, 0.236, 0.030)], [0.025, 0.022, 0.017, 0.0]),
                     hind=([(-0.020, 0.050, 0.098), (0.050, 0.026, 0.104), (0.118, 0.016, 0.100), (0.150, 0.012, 0.098)], [0.040, 0.027, 0.019, 0.0]),
                     tail=[(-0.105, 0.045, 0.0), (-0.180, 0.030, 0.012), (-0.255, 0.028, 0.030), (-0.305, 0.022, 0.040)]),
    "marmot_1": dict(rings=M_FOURS,
                     fore=([(0.118, 0.085, 0.066), (0.136, 0.045, 0.072), (0.158, 0.016, 0.074), (0.188, 0.010, 0.074)], [0.034, 0.025, 0.019, 0.0]),
                     hind=([(-0.150, 0.075, 0.094), (-0.128, 0.035, 0.104), (-0.085, 0.016, 0.108), (-0.040, 0.011, 0.108)], [0.042, 0.028, 0.019, 0.0]),
                     tail=[(-0.238, 0.110, 0.0), (-0.295, 0.085, -0.010), (-0.355, 0.064, -0.026), (-0.400, 0.052, -0.036)]),
}
M_TAIL_R = [0.028, 0.036, 0.034, 0.0]


def paint_marmot(pt, rng):
    sl, U, Vv = pt.region("marmot")
    h, w = U.shape
    FR = np.broadcast_to(np.interp(U[0], M_RING_U, np.arange(M_NR))[None, :], (h, w))
    TH = np.broadcast_to((-math.pi + 2 * math.pi * Vv[:, 0])[:, None], (h, w))
    top, side = np.cos(TH), np.abs(np.sin(TH))
    hs, mott = hair(rng, h, w, True)
    grizzle = fbm(rng, h, w, 0.4, 16.0)
    col = mix(rgb(124, 104, 80), rgb(92, 80, 66), 0.5 + 0.25 * mott) * (1 + 0.07 * grizzle[..., None])    # the grizzled back
    col = mix(col, rgb(150, 112, 70), 0.55 * smoothstep(3.6, 1.2, FR))                                   # the rump, redder
    col = mix(col, rgb(182, 144, 94), 0.90 * smoothstep(0.05, -0.55, top) * smoothstep(8.2, 7.0, FR))    # flanks and belly: buff
    col = mix(col, rgb(196, 164, 116), 0.5 * smoothstep(-0.6, -0.95, top) * smoothstep(8.2, 7.0, FR))
    col = mix(col, rgb(100, 86, 70), 0.5 * smoothstep(5.0, 6.5, FR) * smoothstep(8.5, 7.5, FR) * smoothstep(0.0, 0.5, top))  # shoulders greyer
    hgt = 0.22 * hs + 0.10 * grizzle
    rough = np.full((h, w), 0.88, np.float32)
    ao = 1 - 0.35 * smoothstep(-0.5, -0.98, top) * smoothstep(8.0, 6.0, FR)
    # the head: a dark cap, pale grey cheeks and muzzle, a dark nose, small dark eyes
    hm = smoothstep(7.2, 8.2, FR)
    col = mix(col, rgb(168, 152, 128), 0.85 * hm * smoothstep(0.55, 0.1, top))
    col = mix(col, rgb(58, 50, 44), 0.90 * hm * smoothstep(0.45, 0.85, top) * smoothstep(11.6, 10.6, FR))
    col = mix(col, rgb(206, 194, 172), 0.8 * smoothstep(9.8, 10.6, FR) * smoothstep(0.6, 0.2, top))      # the muzzle, paler still
    nose = smoothstep(11.35, 11.6, FR) * smoothstep(-0.5, -0.1, top)
    col = mix(col, rgb(36, 30, 30), nose)
    rough = mix(rough, 0.4, nose)
    mouth = np.exp(-((top + 0.62) / 0.07) ** 2) * smoothstep(10.2, 10.8, FR)
    col = mix(col, rgb(60, 44, 38), 0.7 * mouth)
    e = np.sqrt(((FR - 9.0) / 0.30) ** 2 + ((np.abs(TH) - 0.92) / 0.17) ** 2)
    col = mix(col, rgb(196, 182, 156), 0.5 * smoothstep(2.0, 1.3, e))
    ball = smoothstep(1.1, 0.85, e)
    col = mix(col, rgb(14, 10, 9), ball)
    col = mix(col, rgb(205, 210, 220), 0.8 * np.exp(-(((FR - 9.08) / 0.07) ** 2 + ((np.abs(TH) - 0.87) / 0.04) ** 2)))
    rough = mix(rough, 0.15, ball)
    hgt += 2.5 * smoothstep(1.5, 0.3, e)
    col *= (1 + 0.035 * hs * (1 - ball))[..., None]
    pt.put("marmot", col, hgt, rough, ao)
    # a leg: grey-brown down to a dark paw
    sl, U, Vv = pt.region("m_leg")
    h, w = U.shape
    hs, mott = hair(rng, h, w, False)
    col = mix(rgb(150, 122, 86), rgb(60, 50, 44), smoothstep(0.35, 0.9, Vv))
    col = mix(col, rgb(30, 26, 24), 0.8 * smoothstep(0.90, 0.97, Vv) * (0.5 + 0.5 * np.sin(U * 2 * math.pi * 4)))   # claws
    col = col * (1 + 0.05 * hs + 0.05 * mott)[..., None]
    pt.put("m_leg", col, 0.4 * hs, np.full((h, w), 0.88, np.float32), 1 - 0.3 * smoothstep(0.4, 0.0, Vv))
    # the tail: bushy, dark brown to a black tip
    sl, U, Vv = pt.region("m_tail")
    h, w = U.shape
    hs, mott = hair(rng, h, w, False, 0.7)
    col = mix(rgb(108, 86, 62), rgb(22, 18, 16), smoothstep(0.25, 0.85, Vv + 0.05 * mott))
    col = col * (1 + 0.12 * hs + 0.05 * mott)[..., None]
    pt.put("m_tail", col, 1.6 * hs, np.full((h, w), 0.9, np.float32))
    sl, U, Vv = pt.region("m_ear")
    h, w = U.shape
    hs, mott = hair(rng, h, w, True, 0.6)
    col = mix(rgb(84, 70, 58), rgb(150, 128, 104), 0.6 * smoothstep(0.9, 0.3, Vv) * smoothstep(0.45, 0.15, np.abs(U - 0.5)))
    pt.put("m_ear", col * (1 + 0.06 * hs)[..., None], 0.5 * hs, np.full((h, w), 0.88, np.float32))


def build_marmot(name, far=False):
    spec = M_POSES[name]
    R = spec["rings"]
    m = Mesh()
    C = 4 if far else 16
    rows = ([1, 3, 5, 7, 9, 12] if R is M_UP else [0, 2, 4, 6, 9, 12]) if far else list(range(M_NR))   # (upright: it stands on a flat base)
    off = 0.0
    theta = -math.pi + 2 * math.pi * (np.arange(C) + off) / C
    P = ring_points(R[rows], theta)
    P[..., 1] = np.maximum(P[..., 1], 0.0)
    skinP, skinN = m.grid(P, "marmot", (np.arange(C + 1) + off) / C, M_RING_U[rows], swap=True)
    tp = np.array(spec["tail"], float)
    if far:
        T = tube_points(tp[[0, 3]], [0.034, 0.0], [0.034, 0.0], 3, ref=(0, 1, 0), out=(0, 0, 1))
        m.grid(T, "m_tail", np.arange(4) / 3, [0.2, 1.0])
        return finish(m)
    # --- legs: the thigh and the upper arm are in the skin; what shows is the forearm and the foot
    for s in (1, -1):
        for part in ("fore", "hind"):
            pts, r = spec[part]
            pts = np.array([(x, y, s * z) for x, y, z in pts])
            T = tube_points(pts, r, [0.85 * a for a in r], 6, ref=(1, 0, 0) if abs(pts[1, 1] - pts[0, 1]) > abs(pts[1, 0] - pts[0, 0]) else (0, 1, 0), out=(0, 0, s))
            T[-1] = pts[-1]
            T[..., 1] = np.maximum(T[..., 1], 0.0)
            m.grid(T, "m_leg", np.arange(7) / 6, [0.0, 0.45, 0.8, 1.0], blend=([0.5, 0.0, 0.0, 0.0], skinP, skinN))
    # --- tail
    T = tube_points(tp, [a * 0.75 for a in M_TAIL_R], M_TAIL_R, 6, ref=(0, 1, 0), out=(0, 0, 1))
    T[-1] = tp[-1]
    T = np.concatenate([np.repeat(tp[0][None, None, :], 6, 1), T])
    T[..., 1] = np.maximum(T[..., 1], 0.0)
    m.grid(T, "m_tail", np.arange(7) / 6, [0.0, 0.0, 0.4, 0.8, 1.0])
    # --- ears: small, round, low on the sides of the head
    par = R[8] * 0.55 + R[9] * 0.45
    ctr = np.array([(par[0] + par[2]) / 2, (par[1] + par[3]) / 2, 0.0])
    ax_h = unit(np.array([R[9, 0] + R[9, 2] - R[8, 0] - R[8, 2], R[9, 1] + R[9, 3] - R[8, 1] - R[8, 3], 0.0]))   # along the head
    for s in (1, -1):
        b = ring_points(par, np.array([s * 0.62]))[0]
        o = unit(b - ctr)
        wd = ax_h
        for sheet in (0, 1):
            G = np.array([[b - o * 0.004 + wd * k * 0.017 for k in (-1, 0, 1)],
                          [b + o * (0.016 if k else 0.021) + wd * k * 0.013 - ax_h * 0.004 for k in (-1, 0, 1)]])
            m.grid(G, "m_ear", [0.0, 0.5, 1.0], [1.0, 0.0], wrap=False, facing=(ax_h if sheet == 0 else -ax_h))
    return finish(m)


def build(name, far=False):
    return build_marmot(name, far) if name in M_POSES else build_deer(name, far)


def budget(name, far):
    if name in M_POSES:
        return M_FAR_BUDGET if far else M_BUDGET
    return FAR_BUDGET if far else BUDGET


MODELS = ["deer_0", "deer_1", "deer_2", "deer_3", "sika_0", "sika_1", "sika_2", "marmot_0", "marmot_1"]
DEER = [n for n in MODELS if n not in M_POSES]


# ----------------------------------------------------------------------------------------------
# check
# ----------------------------------------------------------------------------------------------
def read_glb(name):
    import json
    import struct
    d = open(os.path.join(MODEL_DIR, name + ".glb"), "rb").read()
    n = struct.unpack_from("<I", d, 12)[0]
    j = json.loads(d[20:20 + n])
    b = d[20 + n + 8:]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        ty = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a["componentType"]]
        return np.frombuffer(b, ty, a["count"] * k, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], k)
    return j, acc


def check(names):
    bad = []
    mean = np.array(bp.atlas_mean_linear(ATLAS))
    for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
        p = os.path.join(TEX, ATLAS + suf)
        if not (os.path.exists(p) and Image.open(p).size == (S, S)):
            bad.append("texture " + suf)
            print("   FAIL: texture", suf)
    for base in names:
        size = None
        for name, lim in ((base, budget(base, False)), (base + "_far", budget(base, True))):
            j, acc = read_glb(name)

            def ok(cond, what):
                if not cond:
                    bad.append(name + ": " + what)
                    print("   FAIL:", name, what)
            ok(len(j["meshes"]) == 1 and len(j["meshes"][0]["primitives"]) == 1, "one mesh, one primitive")
            ok(len(j["nodes"]) == 1 and not any(k in j["nodes"][0] for k in ("translation", "rotation", "scale", "matrix")), "node transform")
            for k in ("images", "textures", "skins", "animations"):
                ok(not j.get(k), "no " + k)
            pr = j["meshes"][0]["primitives"][0]
            ok(sorted(pr["attributes"]) == ["NORMAL", "POSITION", "TEXCOORD_0"], "attributes")
            pos, nrm, uv = (acc(pr["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
            idx = acc(pr["indices"]).ravel().reshape(-1, 3)
            ok(len(idx) <= lim, "triangles %d <= %d" % (len(idx), lim))
            ok(j["materials"][0]["name"] == "plant:" + ATLAS, "material name")
            bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
            ok(np.abs(bcf[:3] - mean).max() < 2e-3, "baseColorFactor")
            ok(abs(pos[:, 1].min()) < 1e-4, "base at y = 0 (%g)" % pos[:, 1].min())
            ok(uv.min() >= 0 and uv.max() <= 1, "uv range")
            ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
            t = pos[idx]
            gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ok((np.linalg.norm(gn, axis=1) > 1e-10).all(), "no degenerate triangles")
            ok(((gn * nrm[idx].sum(1)).sum(1) > 0).all(), "normals agree with winding")
            ext = pos.max(0) - pos.min(0)
            if base == "marmot_0":   # upright: the head is the top, and it looks towards +X
                ok(pos[pos[:, 1] > 0.85 * pos[:, 1].max(), 0].mean() > 0, "head towards +X")
            else:
                ok(pos[:, 0].max() > 0.4 * ext[0] and abs(pos[:, 0].max()) > abs(pos[:, 0].min()) - 0.2, "head towards +X")
            ok(abs(pos[:, 2].max() + pos[:, 2].min()) < 0.5 * ext[2] + 0.05, "centred across")
            if size is None:
                size = ext
            else:
                ok(np.abs(ext / size - 1).max() < 0.3, "far twin: size")
            print("%-12s tris %4d  verts %4d  min %s  max %s" % (name, len(idx), len(pos), pos.min(0).round(2).tolist(), pos.max(0).round(2).tolist()))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def _bb():
    sys.path.insert(0, os.path.join(HERE, "..", "buildings"))
    import build_buildings as bb
    return bb


def load_animal(bb, name, x=0.0, y=0.0, yaw=0.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.location.x += x
        ob.location.y += y
        ob.rotation_mode = "XYZ"
        ob.rotation_euler = (ob.rotation_euler[0], ob.rotation_euler[1], math.radians(yaw))
        for mt in ob.data.materials:
            bb.atlas_material(mt, ATLAS)
    bpy.context.view_layer.update()
    return obs


def pasture(bb, res, samples):
    """Daylight over a meadow: the buildings' stage, the ground mottled like grazed grass."""
    import bpy
    sc = bb.stage(res, (0.07, 0.15, 0.03), samples=samples, sun=(50, -32))
    gm = bpy.data.materials["ground"]
    nt = gm.node_tree
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.6
    nz.inputs["Detail"].default_value = 8.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = 0.3, (0.045, 0.10, 0.02, 1)
    ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = 0.75, (0.12, 0.21, 0.045, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return sc


def frame(name):
    """Where the camera looks and from how far, for one animal."""
    if name in M_POSES:
        return (0.0, 0, 0.20), 1.45
    k = KINDS[POSES[name]["kind"]]["scale"]
    return (0.2 * k, 0, 0.78 * k), 5.6 * k


def render(names):
    import bpy
    bb = _bb()
    quick = bool(os.environ.get("QUICK"))
    smp = 16 if quick else 64
    for name in names:
        bp.reset_scene()
        load_animal(bb, name)
        sc = pasture(bb, (640, 480) if quick else (960, 720), smp)
        tgt, dist = frame(name)
        bb.camera(sc, tgt, -62, 9, dist, lens=50)
        sc.render.filepath = os.path.join(PREV, name + ".png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
    if os.environ.get("VIEWS"):  # side, front and from above, for checking the shapes
        for name in names:
            for far in (("", "_far") if os.environ.get("VIEWFAR") else ("",)):
                for tag, az, el, dk, tg in (("side", -90, 3, 0.9, None), ("front", -8, 6, 0.9, None), ("rear", 172, 6, 0.9, None),
                                            ("top", -90, 70, 1.15, None), ("head", -40, 8, 0.42, 1), ("headside", -90, 4, 0.42, 1),
                                            ("headfront", -5, 10, 0.42, 1), ("back34", 125, 15, 0.8, None), ("side2", 90, 8, 0.9, None), ("front34", -40, 12, 0.8, None)):
                    if os.environ.get("VIEWTAGS") and tag not in os.environ["VIEWTAGS"].split(","):
                        continue
                    bp.reset_scene()
                    obs = load_animal(bb, name + far)
                    sc = pasture(bb, (640, 480), 12)
                    tgt, dist = frame(name)
                    if tg:  # the head: the furthest point forward (the upright marmot: the highest)
                        from mathutils import Vector
                        vs = [obs[0].matrix_world @ v.co for v in obs[0].data.vertices]
                        if name == "marmot_0":
                            hz = max(v.z for v in vs)
                            near = [v for v in vs if v.z > hz - 0.1]
                        else:
                            hx = max(v.x for v in vs)
                            near = [v for v in vs if v.x > hx - 0.06 * dist]
                        tgt = tuple(sum((Vector(v) for v in near), Vector()) / len(near))
                    bb.camera(sc, tgt, az, el, dist * dk, lens=50)
                    sc.render.filepath = os.path.join(os.environ["VIEWS"], "%s%s_%s.png" % (name, far, tag))
                    bpy.ops.render.render(write_still=True)
    if len(names) == len(MODELS) or os.environ.get("LINEUP"):
        place = [("deer_0", 0.0, 0.0, 12), ("deer_1", 2.5, 0.5, -14), ("deer_2", 5.2, -0.2, 8), ("deer_3", 7.9, 0.4, -10),
                 ("sika_0", 10.3, 0.0, 10), ("sika_1", 12.3, 0.4, -12), ("sika_2", 14.4, -0.2, 6)]
        bp.reset_scene()
        for n, x, y, yaw in place:
            load_animal(bb, n, x, y, yaw)
        sc = pasture(bb, (1300, 310) if quick else (2600, 620), smp)
        bb.camera(sc, (7.3, 0, 0.92), -90 + 6, 6, 41, lens=85)
        sc.render.filepath = os.path.join(PREV, "deer_lineup.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
        bp.reset_scene()
        load_animal(bb, "deer_2")
        load_animal(bb, "deer_1", -1.5, 2.6, 24)
        sc = pasture(bb, (640, 480) if quick else (1280, 960), smp)
        bb.camera(sc, (0.75, 0, 1.12), -40, 6, 4.6, lens=50)
        sc.render.filepath = os.path.join(PREV, "deer_close.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
        bp.reset_scene()
        for n, x, y, yaw in place:
            load_animal(bb, n + "_far", x, y, yaw)
        sc = pasture(bb, (1300, 310), 24)
        bb.camera(sc, (7.3, 0, 0.92), -90 + 6, 6, 41, lens=85)
        sc.render.filepath = os.path.join(PREV, "deer_far.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
        bp.reset_scene()
        load_animal(bb, "marmot_0", 0.0, 0.0, 14)
        load_animal(bb, "marmot_1", 0.8, 0.1, -12)
        load_animal(bb, "marmot_0_far", 1.7, 0.0, 14)
        load_animal(bb, "marmot_1_far", 2.4, 0.1, -12)
        sc = pasture(bb, (800, 300) if quick else (1600, 600), smp)
        bb.camera(sc, (1.2, 0, 0.21), -90 + 12, 9, 8.2, lens=85)
        sc.render.filepath = os.path.join(PREV, "marmot_lineup.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "previews", "check")] or ["textures", "models", "previews", "check"]
    names = [n for n in MODELS if n in args or n + "_far" in args] or list(MODELS)
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    if "textures" in steps:
        build_textures()
    if "models" in steps:
        for name in names:
            for far in (False, True):
                m = build(name, far)
                n, lim = len(m.tris), budget(name, far)
                assert n <= lim, "%s: %d triangles, over the budget of %d" % (name, n, lim)
                bp.export_model(name + ("_far" if far else ""), ATLAS, m)
    if "previews" in steps:
        render(names)
    if "check" in steps and not check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
