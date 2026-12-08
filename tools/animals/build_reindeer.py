# build_reindeer.py - builds the reindeer of the Winter stage (Finnish Lapland in late winter) and their
# one texture atlas. They are the semi-domesticated Lapland reindeer (Rangifer tarandus tarandus) that
# roam the fells and the forest in herds:
#
#     reindeer_0   grazing: the muzzle down in the snow it has dug away, one foreleg forward, pawing; the
#                  common grey-brown coat with the pale neck and the white mane
#     reindeer_1   standing alert, head up, looking aside: a nearly white one, a young animal with spikes
#     reindeer_2   walking, as a herd does in a file along a track: a browner coat
#     reindeer_3   lying in the snow, legs folded under, head up: a dark one, with the largest antlers
#     <name>_far   the stand-in seen from far off: the same shapes and atlas in <= 120 triangles
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/animals/build_reindeer.py              # textures + models + previews + check
#     python3 -I tools/animals/build_reindeer.py textures     # only the atlas
#     python3 -I tools/animals/build_reindeer.py models       # only the .glb files
#     python3 -I tools/animals/build_reindeer.py previews     # only the preview renders
#     python3 -I tools/animals/build_reindeer.py reindeer_2 ...   # any step, only for these models
#     python3 -I tools/animals/build_reindeer.py check        # verify the written files
#
# Output (relative to the repo root):
#     game/assets/models/<name>.glb, <name>_far.glb
#     game/assets/plants/textures/reindeer_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/<name>.png, reindeer_lineup.png, reindeer_close.png, reindeer_far.png
#
# The animals use the textured plants' pipeline, exactly as the deer do (tools/animals/build_deer.py):
# Y up, metres, life size, origin on the ground under the middle of the trunk, the head towards +X; one
# mesh / one primitive per .glb with POSITION, NORMAL (smooth), TEXCOORD_0, material "plant:reindeer",
# no images embedded; DirectX normal map; baseColorFactor = the mean linear colour of the atlas's opaque
# texels.
#
# How a reindeer is made: as a deer is. The trunk, neck and head are one skin lofted through rings, each
# ring drawn in the side view by its point on the back line and its point on the belly line, its half
# width and how square it is; the neck and head rings turn about three joints (neck base, mid neck,
# poll) to pose the head; the legs, tail and antlers are tubes through their joints. All four are one
# animal drawn once, at rest (1.08 m at the withers, 1.2 m from the breast to the buttocks, the chest
# 0.56 m deep in its winter coat, the legs short and stout, the hooves broad, the neck low with a mane
# hanging under it, the muzzle broad, blunt and haired all over) and then varied in size (0.92 to 1.02 of
# it: 0.99 to 1.10 m at the withers), in antlers (both sexes carry them, and no two beams are alike: each
# side is drawn from the same plan with its own lean, spread and tines) and in coat. The four coats
# (grey, white, brown, dark) are painted on the animal at rest (every texel knows where on it it lies),
# a row of the atlas each, so any pose can wear any coat: see POSES.
# Budget: 1800 triangles. Everything is procedural with fixed seeds.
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
ATLAS = "reindeer"
S = 1024
BUDGET, FAR_BUDGET = 1800, 120
INSET = 1.5  # texels kept clear of a region's edge

# The four coats. Herded reindeer vary a great deal: most are grey-brown with a paler neck and a white
# mane, some much darker, a few nearly white.
GREY = dict(key="grey", base=rgb(126, 110, 96), dark=rgb(66, 54, 48), pale=rgb(190, 180, 164), mane=rgb(228, 222, 210),
            face=rgb(92, 78, 68), muzzle=rgb(176, 166, 152), rump=rgb(234, 228, 216), leg=rgb(70, 58, 50), sock=rgb(206, 198, 184),
            saddle=0.30, flank=0.38, band=0.62, neck=0.72)
WHITE = dict(key="white", base=rgb(216, 208, 194), dark=rgb(150, 134, 116), pale=rgb(234, 228, 216), mane=rgb(242, 238, 228),
             face=rgb(204, 192, 176), muzzle=rgb(214, 196, 184), rump=rgb(244, 240, 232), leg=rgb(196, 182, 162), sock=rgb(236, 230, 218),
             saddle=0.42, flank=0.3, band=0.22, neck=0.6)
BROWN = dict(key="brown", base=rgb(140, 112, 86), dark=rgb(78, 58, 44), pale=rgb(204, 188, 162), mane=rgb(232, 224, 208),
             face=rgb(104, 80, 62), muzzle=rgb(180, 164, 144), rump=rgb(236, 228, 212), leg=rgb(84, 62, 48), sock=rgb(210, 196, 174),
             saddle=0.18, flank=0.50, band=0.50, neck=0.80)
DARK = dict(key="dark", base=rgb(80, 66, 58), dark=rgb(40, 33, 30), pale=rgb(132, 118, 104), mane=rgb(178, 168, 154),
            face=rgb(50, 42, 38), muzzle=rgb(120, 110, 100), rump=rgb(208, 200, 186), leg=rgb(44, 36, 33), sock=rgb(150, 140, 126),
            saddle=0.35, flank=0.22, band=0.55, neck=0.55)
COATS = (GREY, WHITE, BROWN, DARK)
HOOF = rgb(30, 27, 26)
ANTLER = rgb(150, 124, 92)


def _regions():
    """The atlas's regions, in pixels (x0, y0, x1, y1): a row for each coat, the small parts along the bottom."""
    reg = {"antler": (2, 898, 62, 1022)}   # burr at the top, the worn tip at the bottom
    for i, st in enumerate(COATS):
        k, y0 = st["key"], 2 + 224 * i
        reg[k] = (2, y0, 862, y0 + 216)             # trunk, neck and head: u from the tail to the muzzle, v round (belly, back, belly)
        reg[k + "_fleg"] = (870, y0, 942, y0 + 216)   # a foreleg: u round (the inside of the leg on the left), v down to the hoof
        reg[k + "_hleg"] = (950, y0, 1022, y0 + 216)
        reg[k + "_ear_out"] = (70 + 96 * i, 898, 158 + 96 * i, 956)   # the back of an ear, root on the left
        reg[k + "_ear_in"] = (70 + 96 * i, 964, 158 + 96 * i, 1022)   # its pale inside
        reg[k + "_tail"] = (454 + 64 * i, 898, 510 + 64 * i, 1022)
    return reg


REG = _regions()


def mix(a, b, t):
    a, b, t = np.asarray(a, np.float32), np.asarray(b, np.float32), np.asarray(t, np.float32)
    if (a.shape[-1:] == (3,) or b.shape[-1:] == (3,)) and t.ndim >= 1:
        t = t[..., None]
    return a + (b - a) * t


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


# ----------------------------------------------------------------------------------------------
# the reindeer standing at rest: rings of the trunk-neck-head skin, joints, legs
# ----------------------------------------------------------------------------------------------
# The head hangs from the poll: its own frame is d along the face (poll to muzzle) and n square to it,
# towards the forehead.
POLL = np.array([1.000, 1.262])
FACE = math.radians(-50)
HA = np.array([math.cos(FACE), math.sin(FACE)])
HN = np.array([-HA[1], HA[0]])
HS = 0.80  # the head's size on the rings' and features' own measures (which make a head 0.52 long)


def head_xy(d, n, hs=1.0):
    return POLL + (HA * d + HN * n) * HS * hs


def head_pt(d, n, z, hs=1.0):
    p = head_xy(d, n, hs)
    return np.array([p[0], p[1], z * HS * hs])


def _rings():
    # Tx, Ty, Bx, By (back line and belly line), half width, where the widest part is (0 top .. 1
    # bottom), squareness above and below it (2 = an ellipse), weights of the three neck joints
    R = [
        (-0.612, 0.900, -0.612, 0.900, 0.0, 0.5, 2.0, 2.0, 0, 0, 0),      # 0  the rear, drawn to a point
        (-0.604, 0.990, -0.598, 0.775, 0.092, 0.36, 2.1, 1.9, 0, 0, 0),   # 1  buttocks
        (-0.560, 1.042, -0.540, 0.670, 0.152, 0.36, 2.0, 1.8, 0, 0, 0),   # 2  tailhead, thighs
        (-0.440, 1.062, -0.420, 0.610, 0.184, 0.36, 1.9, 1.9, 0, 0, 0),   # 3  croup
        (-0.300, 1.060, -0.300, 0.570, 0.196, 0.40, 1.8, 2.0, 0, 0, 0),   # 4  hips
        (-0.150, 1.048, -0.150, 0.538, 0.208, 0.50, 1.8, 2.1, 0, 0, 0),   # 5  loin, flank
        (0.000, 1.040, 0.000, 0.518, 0.218, 0.55, 1.8, 2.1, 0, 0, 0),     # 6  belly
        (0.150, 1.042, 0.150, 0.508, 0.218, 0.55, 1.8, 2.1, 0, 0, 0),     # 7
        (0.290, 1.058, 0.290, 0.506, 0.204, 0.52, 1.7, 2.0, 0, 0, 0),     # 8  ribs
        (0.410, 1.080, 0.415, 0.512, 0.180, 0.50, 1.6, 1.9, 0, 0, 0),     # 9  withers, heart girth
        (0.500, 1.074, 0.530, 0.536, 0.154, 0.48, 1.7, 1.7, 0.12, 0, 0),  # 10 shoulders, brisket
        (0.580, 1.066, 0.645, 0.610, 0.132, 0.45, 1.8, 1.6, 0.42, 0.1, 0),  # 11 the breast
        (0.668, 1.092, 0.744, 0.692, 0.122, 0.40, 1.9, 1.7, 0.75, 0.3, 0),  # 12 neck: low, short, deep with its mane
        (0.762, 1.134, 0.830, 0.806, 0.106, 0.40, 2.0, 1.8, 0.95, 0.6, 0),  # 13
        (0.852, 1.188, 0.896, 0.930, 0.092, 0.40, 2.0, 1.9, 1, 0.9, 0),   # 14
        (0.932, 1.236, 0.922, 1.040, 0.082, 0.40, 2.1, 1.9, 1, 1, 0.3),   # 15 throat latch
    ]
    # the head: dT, top, dB, bottom, half width, widest, squareness. A long, straight face and a
    # broad, deep, blunt muzzle.
    H = [
        (0.000, 0.000, 0.090, -0.235, 0.094, 0.30, 2.2, 1.9, 0.8),   # 16 poll, the angle of the jaw
        (0.070, 0.018, 0.140, -0.240, 0.114, 0.28, 2.3, 1.8, 1),     # 17 forehead
        (0.150, 0.016, 0.200, -0.224, 0.118, 0.27, 2.3, 1.8, 1),     # 18 eyes
        (0.240, 0.000, 0.270, -0.196, 0.094, 0.36, 2.2, 1.9, 1),     # 19 face
        (0.330, -0.016, 0.340, -0.176, 0.080, 0.42, 2.2, 2.0, 1),    # 20
        (0.410, -0.028, 0.410, -0.166, 0.076, 0.48, 2.4, 2.3, 1),    # 21 muzzle
        (0.470, -0.036, 0.465, -0.162, 0.074, 0.50, 2.6, 2.6, 1),    # 22
        (0.510, -0.056, 0.505, -0.152, 0.062, 0.50, 2.8, 2.8, 1),    # 23
        (0.526, -0.104, 0.526, -0.104, 0.0, 0.5, 2.0, 2.0, 1),       # 24 the nose, drawn to a point
    ]
    for (dt, t, db, b, w, h, eu, el, w3) in H:
        T, B = head_xy(dt, t), head_xy(db, b)
        R.append((T[0], T[1], B[0], B[1], w * HS, h, eu, el, 1, 1, w3))
    return np.array(R, float)


RINGS = _rings()
NR = len(RINGS)
HEAD0 = 16  # the first ring of the head
# The joints of the neck: pivots in the side view.
JOINTS = [np.array([0.50, 0.80]), np.array([0.71, 0.95]), np.array([0.945, 1.185])]
ROLL_Y = 0.795  # the height of the line the lying trunk rolls about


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
BUMPS = [((-0.30, 1.005, 0.16), 0.06, (0.0, 0.008, 0.012)),   # hips
         ((-0.13, 0.855, 0.19), 0.10, (0.0, 0.0, -0.012)),    # the hollow of the flank
         ((0.56, 0.775, 0.12), 0.09, (0.012, 0.0, 0.016)),    # point of the shoulder
         ((0.22, 1.04, 0.0), 0.11, (0.0, -0.008, 0.0)),       # the dip behind the withers
         ((0.42, 1.075, 0.0), 0.09, (0.0, 0.016, 0.0))]       # withers: high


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
# inside the trunk (the shoulder and the thigh lie on its side). Short, stout, and the hooves broad:
# two wide crescents that spread on the snow, the dew claws low behind them.
FLEG = np.array([
    (0.438, 0.865, 0.094, 0.042, 0.086),   # 0 shoulder blade
    (0.438, 0.725, 0.104, 0.054, 0.114),   # 1 upper arm
    (0.415, 0.585, 0.088, 0.052, 0.130),   # 2 elbow
    (0.408, 0.494, 0.070, 0.050, 0.130),   # 3 forearm
    (0.412, 0.397, 0.050, 0.041, 0.126),   # 4
    (0.417, 0.340, 0.050, 0.044, 0.124),   # 5 knee
    (0.414, 0.222, 0.035, 0.031, 0.122),   # 6 cannon
    (0.414, 0.118, 0.040, 0.036, 0.121),   # 7 fetlock
    (0.428, 0.080, 0.034, 0.033, 0.121),   # 8 pastern
    (0.440, 0.050, 0.044, 0.043, 0.121),   # 9 coronet
    (0.456, 0.000, 0.054, 0.049, 0.121),   # 10 sole
])
HLEG = np.array([
    (-0.420, 0.885, 0.154, 0.042, 0.098),  # 0 hip
    (-0.420, 0.745, 0.178, 0.062, 0.130),  # 1 thigh
    (-0.400, 0.610, 0.152, 0.060, 0.145),  # 2 stifle
    (-0.450, 0.526, 0.104, 0.052, 0.143),  # 3 gaskin
    (-0.526, 0.450, 0.067, 0.043, 0.136),  # 4
    (-0.566, 0.397, 0.060, 0.043, 0.132),  # 5 hock
    (-0.550, 0.246, 0.038, 0.032, 0.129),  # 6 cannon
    (-0.532, 0.122, 0.041, 0.036, 0.127),  # 7 fetlock
    (-0.518, 0.080, 0.034, 0.033, 0.127),  # 8 pastern
    (-0.506, 0.050, 0.044, 0.043, 0.127),  # 9 coronet
    (-0.490, 0.000, 0.054, 0.049, 0.127),  # 10 sole
])


def _leg_v(L):
    d = np.linalg.norm(np.diff(L[:, :2], axis=0), axis=1)
    d[-3:] *= 1.6  # room for the hoof
    v = np.concatenate([[0], np.cumsum(d)])
    return v / v[-1]


FLEG_V, HLEG_V = _leg_v(FLEG), _leg_v(HLEG)
TAIL = np.array([  # x, y, radius: short, lying on the rump patch
    (-0.585, 1.038, 0.034), (-0.634, 0.995, 0.036), (-0.654, 0.930, 0.028), (-0.658, 0.880, 0.0)])
TAIL_V = np.array([0.0, 0.35, 0.75, 1.0])
EYE = (0.172, -0.046)  # in the head's frame

# Antlers: points (forward, up, outward) from the pedicle, on the head at rest. The beam sweeps back and
# up in a bow and comes forward again at the top; a brow tine lies forward over the face, a bez tine
# above it, a short back tine at the bend and the points of the top. The plan, its radii, and the tines
# (a point on the beam, a bend, the tip; the radius at the root).
PLAN = dict(
    beam=[(0.0, 0.0, 0.0), (-0.080, 0.060, 0.040), (-0.200, 0.150, 0.110), (-0.310, 0.270, 0.180), (-0.340, 0.410, 0.225),
          (-0.280, 0.530, 0.225), (-0.170, 0.610, 0.200)],
    r=[0.019, 0.017, 0.015, 0.014, 0.013, 0.011, 0.0],
    tines=[((-0.012, 0.012, 0.008), (0.085, 0.030, 0.002), (0.170, 0.075, -0.014), 0.012),      # brow: over the face
           ((-0.080, 0.060, 0.040), (0.015, 0.115, 0.080), (0.095, 0.190, 0.095), 0.011),       # bez
           ((-0.310, 0.270, 0.180), (-0.390, 0.290, 0.190), (-0.440, 0.345, 0.188), 0.010),     # the back tine
           ((-0.340, 0.410, 0.225), (-0.375, 0.500, 0.255), (-0.355, 0.580, 0.265), 0.010),     # the top's points
           ((-0.280, 0.530, 0.225), (-0.250, 0.615, 0.200), (-0.185, 0.675, 0.178), 0.010)])


def _shape(back, tall, wide, thick, keep):
    """A beam from the plan: leant back, made taller, wider and thicker, with only the tines `keep`."""
    def f(p):
        return (p[0] - back * p[1], tall * p[1], wide * p[2])
    return dict(beam=[f(p) for p in PLAN["beam"]], r=[x * thick for x in PLAN["r"]],
                tines=[(f(p), f(q), f(t), r * thick) for i, (p, q, t, r) in enumerate(PLAN["tines"]) if i in keep])


# The four animals: the coat, the size, the head's size, the neck's and the legs' thickness, the
# trunk's girth, and the antlers of the +Z and the -Z side.
KINDS = {
    "cow": dict(st=GREY, scale=0.96, hs=1.0, neck=1.12, leg=1.0, girth=1.0,
                antler=(_shape(0.08, 0.70, 0.85, 0.85, (0, 2, 3, 4)), _shape(-0.04, 0.76, 0.95, 0.85, (1, 3, 4)))),
    "young": dict(st=WHITE, scale=0.92, hs=1.0, neck=1.04, leg=0.96, girth=0.95,
                  antler=(_shape(0.0, 0.52, 0.75, 0.75, (0, 4)), _shape(0.10, 0.56, 0.80, 0.75, (3,)))),
    "cow2": dict(st=BROWN, scale=1.0, hs=1.0, neck=1.12, leg=1.0, girth=1.0,
                 antler=(_shape(0.0, 0.82, 0.95, 0.9, (0, 1, 3, 4)), _shape(0.10, 0.78, 0.90, 0.9, (0, 2, 3, 4)))),
    "bull": dict(st=DARK, scale=1.02, hs=1.02, neck=1.30, leg=1.06, girth=1.05,
                 antler=(_shape(-0.04, 1.06, 1.10, 1.12, (0, 1, 2, 3, 4)), _shape(0.05, 1.10, 1.05, 1.12, (0, 1, 2, 3, 4)))),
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
        self.col = np.zeros((S, S, 3), np.float32) + GREY["base"]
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


def paint_body(pt, rng, st):
    """The skin's region of one coat."""
    key = st["key"]
    sl, U, Vv = pt.region(key)
    h, w = U.shape
    fr = np.interp(U[0], RING_U, np.arange(NR))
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
    cloud = fbm(rng, h, w, 3.0, 1.0)
    back_y = np.interp(X, RINGS[:HEAD0, 0], RINGS[:HEAD0, 1])    # the back line and the belly line over each point
    belly_y = np.interp(X, RINGS[:HEAD0, 2], RINGS[:HEAD0, 3])
    drop = (back_y - Y) / np.maximum(back_y - belly_y, 1e-3) + 0.03 * cloud

    trunk = smoothstep(0.72, 0.52, X)
    body = smoothstep(HEAD0 + 0.5, HEAD0 - 1.0, FR)
    col = st["base"] + 0 * X[..., None]
    col = mix(col, st["dark"], st["saddle"] * smoothstep(0.34, 0.02, drop) * smoothstep(0.50, 0.30, X))        # the back, darker
    col = mix(col, st["pale"], st["flank"] * np.exp(-((drop - 0.46) / 0.15) ** 2) * trunk * smoothstep(-0.50, -0.25, X))   # the pale flank
    col = mix(col, st["dark"], st["band"] * np.exp(-((drop - 0.68) / 0.13) ** 2) * smoothstep(-0.50, -0.34, X)
              * smoothstep(0.52, 0.34, X))                                                                    # the dark band low along it
    col = mix(col, st["pale"], 0.50 * smoothstep(-0.80, -0.98, top) * trunk * smoothstep(-0.62, -0.50, X))     # the belly
    fore = smoothstep(0.20, 0.52, X + 0.16 * (drop - 0.5) + 0.03 * cloud) * body
    col = mix(col, st["pale"], st["neck"] * fore)                                                            # shoulders and neck: pale
    col = mix(col, st["base"], 0.35 * st["neck"] * fore * smoothstep(0.80, 0.98, top))                        # (less so along the crest)
    hgt = np.zeros((h, w), np.float32)
    rough = np.full((h, w), 0.88, np.float32)
    ao = np.ones((h, w), np.float32)
    # the mane: long white hair hanging under the neck, from the breast to the throat
    mm = smoothstep(9.6, 11.4, FR) * smoothstep(HEAD0 + 0.4, HEAD0 - 0.8, FR) * smoothstep(0.30, -0.45, top + 0.10 * cloud)
    shag = fbm(rng, h, w, 1.1, 5.0, 1.0, 0.10)   # locks hanging down: round the neck
    lock = fbm(rng, h, w, 2.0, 1.5, 1.0, 0.25)
    col = mix(col, st["mane"] * (1.0 + 0.05 * lock[..., None]), 0.90 * mm)
    col *= (1 + 0.05 * shag * mm)[..., None]
    hgt += (0.30 * shag + 0.14 * lock) * mm
    ao *= 1 - 0.10 * mm * smoothstep(0.3, -0.6, lock)
    # the rump patch round the tail: white, wide over the tail and drawn to a point between the thighs
    thr = -0.505 + 0.050 * smoothstep(0.55, 0.95, top)
    rp = smoothstep(thr + 0.03, thr - 0.03, X) * smoothstep(0.730, 0.815, Y) * smoothstep(0.0, -0.04, np.abs(Z) - (0.02 + (Y - 0.735) * 0.66))
    rp = rp * smoothstep(3.6, 2.9, FR)
    col = mix(col, st["rump"], 0.95 * rp)
    col = mix(col, st["dark"], 0.30 * np.clip(smoothstep(0.0, 0.10, rp) - smoothstep(0.2, 0.7, rp), 0, 1))
    # the folds where the thigh and the shoulder lie on the trunk
    fold = np.exp(-((X + 0.245) / 0.035) ** 2) * smoothstep(0.63, 0.73, Y) * smoothstep(0.99, 0.85, Y) \
        + 0.7 * np.exp(-((X - 0.335) / 0.035) ** 2) * smoothstep(0.59, 0.71, Y) * smoothstep(0.95, 0.81, Y)
    col *= (1 - 0.08 * fold * side)[..., None]
    ao *= 1 - 0.15 * fold * side
    under = smoothstep(-0.35, -0.95, top)
    ao *= 1 - 0.40 * under * trunk
    col *= (1 - 0.10 * under * trunk)[..., None]

    # the head: a dark face, paler round the eyes and on the cheeks, the broad muzzle haired and pale
    d = ((X - POLL[0]) * HA[0] + (Y - POLL[1]) * HA[1]) / HS
    n = ((X - POLL[0]) * HN[0] + (Y - POLL[1]) * HN[1]) / HS
    Zh = Z / HS
    hm = smoothstep(HEAD0 - 1.0, HEAD0 + 0.5, FR)
    col = mix(col, st["face"], 0.86 * hm)
    col = mix(col, st["dark"], 0.45 * hm * smoothstep(0.50, 0.95, top) * smoothstep(0.02, 0.12, d) * smoothstep(0.46, 0.30, d))   # forehead and bridge
    col = mix(col, st["pale"], 0.50 * hm * smoothstep(0.1, -0.6, top) * smoothstep(0.34, 0.12, d))               # cheeks and jaw
    mouth_n = -0.128
    muz = hm * smoothstep(0.375, 0.455, d + 0.02 * cloud)
    col = mix(col, st["muzzle"], 0.85 * muz)
    chin = hm * smoothstep(0.30, 0.40, d) * smoothstep(mouth_n + 0.004, mouth_n - 0.014, n)
    col = mix(col, mix(st["mane"], rgb(232, 226, 214), 0.5), 0.80 * chin)                                     # the white chin
    mouth = hm * np.exp(-((n - mouth_n) / 0.0045) ** 2) * smoothstep(0.385, 0.42, d) * smoothstep(0.2, 0.6, side + (d > 0.503))
    col = mix(col, rgb(30, 24, 22), 0.80 * mouth)
    hgt -= 1.5 * mouth
    nostril = hm * np.clip(1.25 - np.sqrt(((np.abs(Zh) - 0.034) / 0.013) ** 2 + ((n + 0.090 + 0.4 * (np.abs(Zh) - 0.034)) / 0.008) ** 2
                                          + ((d - 0.505) / 0.024) ** 2), 0, 1)
    nostril = smoothstep(0.0, 0.35, nostril)
    col = mix(col, rgb(16, 12, 12), 0.95 * nostril)
    hgt -= 2.5 * nostril
    # the eyes: large and dark, dark lids, a paler ring
    ed, en = d - EYE[0], n - EYE[1]
    e = np.sqrt((ed / 0.031) ** 2 + ((en - 0.22 * ed) / 0.021) ** 2) + 10 * (side < 0.35)
    col = mix(col, st["pale"], 0.55 * hm * smoothstep(2.4, 1.35, e))
    lid = hm * smoothstep(1.42, 1.12, e)
    col = mix(col, rgb(30, 24, 22), lid)
    ball = hm * smoothstep(1.0, 0.84, e)
    col = mix(col, rgb(14, 10, 9), ball)
    glint = hm * np.exp(-(((ed + 0.008) / 0.005) ** 2 + ((en - 0.007) / 0.004) ** 2))
    col = mix(col, rgb(205, 210, 220), 0.8 * glint)
    rough = mix(rough, 0.12, ball)
    hgt += 3.0 * smoothstep(1.5, 0.3, e) * hm

    # hair: a thick winter coat
    hairy = 1 - ball
    col *= (1 + (0.030 * hs + 0.050 * mott) * hairy)[..., None]
    hgt += 0.20 * hs * hairy
    pt.put(key, col, hgt, rough, ao)


def paint_leg(pt, rng, st, hind):
    key = st["key"] + ("_hleg" if hind else "_fleg")
    L, LV = (HLEG, HLEG_V) if hind else (FLEG, FLEG_V)
    sl, U, Vv = pt.region(key)
    h, w = U.shape
    v = Vv[:, 0]
    y = np.interp(v, LV, L[:, 1])[:, None] + 0 * U
    ang = (U - 0.5) * 2 * math.pi
    front = np.cos(ang)        # 1 at the front of the leg, -1 behind
    inner = smoothstep(0.05, -0.75, np.sin(ang))  # 1 on the inside
    hs, mott = hair(rng, h, w, False)
    # as the trunk, where the leg leaves it: the thigh in the coat's colour, the shoulder paler
    col = st["base"] + 0 * y[..., None]
    if hind:
        col = mix(col, st["pale"], 0.6 * st["flank"] * smoothstep(0.60, 0.72, y) * smoothstep(0.86, 0.74, y))
    else:
        col = mix(col, st["pale"], 0.75 * st["neck"] * smoothstep(0.52, 0.66, y))
    col = mix(col, st["leg"], 0.88 * smoothstep(0.62, 0.42, y) * (0.80 + 0.20 * front))                       # dark from the elbow down
    col = mix(col, st["pale"], 0.40 * inner * smoothstep(0.40, 0.56, y) * smoothstep(0.84, 0.66, y))
    col = mix(col, st["sock"], 0.30 * smoothstep(-0.65, -0.97, front) * smoothstep(0.44, 0.30, y))               # paler down the back
    col = mix(col, st["sock"], 0.88 * smoothstep(0.150, 0.110, y + 0.012 * mott) * (0.75 + 0.25 * smoothstep(0.6, -0.4, front)))   # the white ring above the hoof
    if hind:   # the rump patch comes round onto the back of the thigh
        rp = smoothstep(-0.55, -0.92, front) * smoothstep(0.730, 0.815, y) * (1 - 0.6 * inner)
        col = mix(col, st["rump"], 0.9 * rp)
    hgt = 0.16 * hs
    rough = np.full((h, w), 0.88, np.float32)
    ao = 1 - 0.35 * inner * smoothstep(0.42, 0.78, y)
    col *= (1 + 0.030 * hs + 0.045 * mott)[..., None]
    # the dew claws low behind the fetlock; the hoof: broad, black, cloven, hair hanging over its top
    dew = np.exp(-(((y - 0.092) / 0.014) ** 2 + ((np.abs(U - 0.5) - 0.40) / 0.07) ** 2)) * (front < 0)
    col = mix(col, HOOF, 0.85 * dew)
    hoof = smoothstep(0.058, 0.048, y + 0.005 * np.sin(U * 2 * math.pi * 9) + 0.004 * hs)
    grain = fbm(rng, h, w, 1.0, 6.0, 1.0, 0.12)
    hc = HOOF * (1 + 0.16 * grain[..., None])
    col = mix(col, hc, hoof)
    cleft = np.exp(-((U - 0.5) / 0.035) ** 2) * hoof   # cloven: the gap between the two claws, in front
    cleft = np.maximum(cleft, 0.7 * np.exp(-((np.minimum(U, 1 - U)) / 0.035) ** 2) * hoof)  # and behind
    col = mix(col, rgb(8, 7, 7), 0.9 * cleft)
    hgt = hgt * (1 - hoof) + hoof * (0.6 * grain - 3.0 * cleft)
    rough = mix(rough, 0.5, hoof)
    pt.put(key, col, hgt, rough, ao)


def paint_small(pt, rng):
    for st in COATS:
        # tail: v down to the tip; the outside (away from the rump) is the middle of u. White, the coat's colour down its middle
        sl, U, Vv = pt.region(st["key"] + "_tail")
        h, w = U.shape
        hs, mott = hair(rng, h, w, False)
        outer = smoothstep(0.26, 0.10, np.abs(U - 0.5))
        col = mix(st["rump"] * 0.98, st["base"] * 0.95, 0.70 * outer * smoothstep(0.85, 0.30, Vv))
        col = col * (1 + 0.07 * hs + 0.04 * mott)[..., None]
        pt.put(st["key"] + "_tail", col, 1.0 * hs, np.full((h, w), 0.88, np.float32), 1 - 0.15 * (1 - Vv))
        # ears: short, rounded and furred; the back as the face, the inside pale
        for part in ("_ear_out", "_ear_in"):
            sl, U, Vv = pt.region(st["key"] + part)
            h, w = U.shape
            hs, mott = hair(rng, h, w, True, 0.6)
            rim = np.clip(smoothstep(0.30, 0.48, np.abs(Vv - 0.5)) + smoothstep(0.8, 1.0, U), 0, 1)
            if part == "_ear_out":
                col = mix(mix(st["face"], st["base"], 0.5), st["dark"], 0.40 * rim)
            else:
                col = mix(mix(st["mane"], st["pale"], 0.5), mix(st["face"], rgb(150, 118, 100), 0.4), 0.45 * smoothstep(0.30, 0.05, np.abs(Vv - 0.5)) * smoothstep(0.7, 0.1, U))
                col = mix(col, st["dark"], 0.60 * smoothstep(0.38, 0.49, np.abs(Vv - 0.5)))
            col = col * (1 + 0.07 * hs + 0.04 * mott)[..., None]
            pt.put(st["key"] + part, col, 0.8 * hs, np.full((h, w), 0.88, np.float32),
                   None if part == "_ear_out" else 1 - 0.30 * smoothstep(0.6, 0.0, U))
    # antler: hard, pale brown bone, grooved, darker at the burr, the tips worn paler
    sl, U, Vv = pt.region("antler")
    h, w = U.shape
    g = fbm(rng, h, w, 1.2, 4.0, 1.0, 0.08)
    pearl = fbm(rng, h, w, 0.8, 14.0)
    col = mix(ANTLER, ANTLER * 0.66, 0.5 + 0.35 * g)
    col = mix(col, rgb(84, 62, 46), 0.6 * smoothstep(0.10, 0.0, Vv))
    col = mix(col, rgb(216, 202, 176), smoothstep(0.78, 0.97, Vv + 0.04 * g))
    col = col * (1 + 0.06 * pearl)[..., None]
    pt.put("antler", col, (1.0 * g + 0.5 * pearl) * smoothstep(0.95, 0.7, Vv), mix(0.6, 0.42, smoothstep(0.8, 0.97, Vv)) + 0 * U)


def build_textures():
    rng = np.random.default_rng(20263)
    pt = Paint()
    # what no region covers is plain coat, so the mean colour (the far tint) is a reindeer's
    hs, mott = hair(rng, S, S, True)
    pt.col = (GREY["base"] * (1 + 0.05 * hs + 0.04 * mott)[..., None]).astype(np.float32)
    for st in COATS:
        paint_body(pt, rng, st)
        paint_leg(pt, rng, st, False)
        paint_leg(pt, rng, st, True)
    paint_small(pt, rng)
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
# down until the muzzle is in the snow. legs: swing of FL, FR, HL, HR in degrees (+ = hoof forward;
# L is the +Z side); lift: how far the knee of FL, FR is bent, the hoof off the ground (the walk, the
# pawing foreleg). roll: of the trunk at the shoulders and at the hips (the lying one), drop: how far it
# sinks. ears: (back, up, out) of each ear's axis on the head at rest; tail: its lift.
EARS_ALERT = (-0.10, 0.80, 0.60)
EARS_EASY = (-0.40, 0.42, 0.90)
POSES = {
    "reindeer_0": dict(kind="cow", neck=((-80, 0), (-22, 3), (70, 4)), graze=True, reach=0.04, legs=(30, -8, -3, 5), lift=(16, 0), ears=EARS_EASY),
    "reindeer_1": dict(kind="young", neck=((18, -10), (6, -14), (-10, -24)), legs=(2, -3, 3, -4), ears=EARS_ALERT, tail=0.4),
    "reindeer_2": dict(kind="cow2", neck=((-17, 0), (-7, 2), (16, 3)), legs=(-15, 16, 13, -15), lift=(0, 46), ears=EARS_EASY),
    "reindeer_3": dict(kind="bull", neck=((10, -6), (4, -8), (-8, -10)), lying=True, roll=(5, 16), drop=0.475, sink=0.03, ears=EARS_ALERT),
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
            lo, hi = -150.0, 0.0   # more negative = lower; find the turn that puts the muzzle in the snow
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
        """The trunk's own move (the lying one): a roll growing from the shoulders to the hips, and down."""
        if not self.lying:
            return P
        rf, rr = self.spec["roll"]
        a = np.radians(rf + (rr - rf) * smoothstep(0.45, -0.45, restx))
        y, z = P[..., 1] - ROLL_Y, P[..., 2] * (1 + 0.10 * smoothstep(0.5, 0.2, restx))   # the belly spreads
        y, z = np.cos(a) * y + np.sin(a) * z, -np.sin(a) * y + np.cos(a) * z   # the back leans to -Z, the belly shows to +Z
        sink = self.spec["drop"] + self.spec.get("sink", 0.0) * smoothstep(-0.15, -0.5, restx)   # the hip down on the ground
        return np.stack([P[..., 0], y + ROLL_Y - sink, z], -1)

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


def lift_leg(L, side, swing, bend):
    """A foreleg off the ground: swung from its top by `swing` degrees, the knee bent by `bend`, the
    hoof hanging from the fetlock."""
    P = np.stack([L[:, 0], L[:, 1], side * L[:, 4]], -1)

    def turn(first, piv, deg):
        a = math.radians(deg)
        c = P[piv].copy()
        for i in range(first, len(P)):
            x, y = P[i, 0] - c[0], P[i, 1] - c[1]
            P[i, 0] = c[0] + math.cos(a) * x - math.sin(a) * y
            P[i, 1] = c[1] + math.sin(a) * x + math.cos(a) * y
    turn(2, 0, swing)
    turn(1, 0, swing * 0.5)
    P[1, 0], P[1, 1] = (P[0, 0] + P[2, 0]) / 2 + (L[1, 0] - (L[0, 0] + L[2, 0]) / 2), (P[0, 1] + P[2, 1]) / 2 + (L[1, 1] - (L[0, 1] + L[2, 1]) / 2)
    turn(6, 5, -bend)
    turn(8, 7, -0.55 * bend)
    return P


# The lying one's legs, where they are on the ground (x, y, z; the hind legs' first stations follow the
# trunk). Each leg is one or two tubes of stations (a leg folded right back on itself is two); the last
# list thins the stations' fore-and-aft radius, for muscle lying slack.
def lying_legs(pose):
    def top(L, side, ids):
        return [pose.rigid(np.array([L[i, 0], L[i, 1], side * L[i, 4]])) for i in ids]
    out = []
    # the forelegs: folded, the forearm out from under the brisket, the knee forward, the cannon tucked back under it
    out.append(("fleg", FLEG, FLEG_V, 1, [2, 3, 4, 5],
                [(0.40, 0.090, 0.095), (0.49, 0.066, 0.138), (0.57, 0.052, 0.164), (0.632, 0.048, 0.172)], (0, 1, 0), "end",
                [0.7, 0.8, 1, 1]))
    out.append(("fleg", FLEG, FLEG_V, 1, [5, 6, 7, 8, 9, 10],
                [(0.632, 0.040, 0.164), (0.52, 0.030, 0.136), (0.415, 0.036, 0.112), (0.378, 0.034, 0.105), (0.348, 0.044, 0.100), (0.300, 0.049, 0.092)],
                (0, 1, 0), "start", None))
    out.append(("fleg", FLEG, FLEG_V, -1, [2, 3, 4, 5],
                [(0.41, 0.090, -0.115), (0.51, 0.066, -0.164), (0.60, 0.052, -0.194), (0.665, 0.048, -0.202)], (0, 1, 0), "end",
                [0.7, 0.8, 1, 1]))
    out.append(("fleg", FLEG, FLEG_V, -1, [5, 6, 7, 8, 9, 10],
                [(0.665, 0.040, -0.194), (0.555, 0.030, -0.168), (0.45, 0.036, -0.146), (0.413, 0.034, -0.139), (0.383, 0.044, -0.134), (0.335, 0.049, -0.126)],
                (0, 1, 0), "start", None))
    # +Z hind leg (the upper one): thigh on the flank, stifle up against the belly, hock back, cannon
    # forward along the ground
    out.append(("hleg", HLEG, HLEG_V, 1, [0, 1, 2, 3, 4, 5],
                top(HLEG, 1, (0, 1)) + [(-0.285, 0.150, 0.240), (-0.375, 0.100, 0.280), (-0.465, 0.064, 0.302), (-0.522, 0.052, 0.310)],
                (1, 0, 0), "end", [0.9, 0.8, 0.6, 0.72, 0.9, 1]))
    out.append(("hleg", HLEG, HLEG_V, 1, [5, 6, 7, 8, 9, 10],
                [(-0.522, 0.042, 0.316), (-0.395, 0.032, 0.320), (-0.262, 0.037, 0.324), (-0.222, 0.034, 0.324), (-0.190, 0.044, 0.324), (-0.140, 0.049, 0.324)],
                (0, 1, 0), "start", None))
    # -Z hind leg (under the body): its thigh fills in under the rump, its shank and hoof show beside the belly
    out.append(("hleg", HLEG, HLEG_V, -1, [0, 1, 2],
                top(HLEG, -1, (0, 1)) + [(-0.36, 0.06, -0.06)], (1, 0, 0), "end", [0.9, 0.9, 0.8]))
    out.append(("hleg", HLEG, HLEG_V, -1, [5, 6, 7, 8, 9, 10],
                [(-0.37, 0.042, 0.15), (-0.26, 0.032, 0.205), (-0.145, 0.037, 0.250), (-0.108, 0.034, 0.262), (-0.078, 0.044, 0.272), (-0.03, 0.049, 0.286)],
                (0, 1, 0), "start", None))
    return out


def build_reindeer(name, far=False):
    pose = Pose(name)
    spec, kind = pose.spec, pose.kind
    st = kind["st"]
    key = st["key"]
    hs = kind["hs"]
    R = pose.rings
    m = Mesh()
    C = 5 if far else 16
    # --- trunk, neck, head: one skin
    rows = [0, 3, 8, 11, 15, 18, 24] if far else list(range(NR))
    off = 0.5 if far else 0.0   # (the far twin: a vertex on the spine, the belly flat)
    theta = -math.pi + 2 * math.pi * (np.arange(C) + off) / C
    P = sculpt(ring_points(R[rows], theta))
    P = pose.skin(P, R[rows, None, 8:11])
    if pose.lying:
        P[..., 1] = np.maximum(P[..., 1], 0.0)
    skinP, skinN = m.grid(P, key, (np.arange(C + 1) + off) / C, RING_U[rows], swap=True)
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
        lift = tuple(spec.get("lift", (0, 0))) + (0, 0)
        for (lkey, L, LV), side, swing, bend in zip((("fleg", FLEG, FLEG_V),) * 2 + (("hleg", HLEG, HLEG_V),) * 2, (1, -1, 1, -1), spec["legs"], lift):
            pts = lift_leg(L, side, swing, bend) if bend else stand_leg(L, side, swing)
            pts[:, 2] *= kind["girth"]
            ids = [0, 5, 10] if far else list(range(11))
            T = tube_points(pts[ids], L[ids, 2] * lk * (1.5 if far else 1.0), L[ids, 3] * lk * (1.5 if far else 1.0), Cl, out=(0, 0, side),
                            flat_end=not bend, notch=() if far else (9, 10))
            v = list(LV[ids])
            if not far:  # the sole
                T = np.concatenate([T, np.repeat(pts[-1][None, None, :], Cl, 1)])
                v = v + [1.0]
            m.grid(T, key + "_" + lkey, ul, v, blend=None if far else (root[:len(T)], skinP, skinN))

    # --- antlers (in the head's frame, then with the head): each side its own
    for s, antler in zip((1, -1), kind["antler"]):
        ped = head_pt(0.078, 0.006, s * 0.052, hs)

        def at(p):
            return ped + np.array([p[0], p[1], s * p[2]])
        beam = np.array([at(p) for p in antler["beam"]])
        if far:
            ids = [0, 3, 6]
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

    # --- ears (in the head's frame, then with the head): short and rounded
    fwd, upw = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    for s in (1, -1):
        e = spec["ears"]
        root_e = head_pt(0.034, -0.052, s * 0.084, hs)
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
        hw = np.array([0.024, 0.040, 0.036, 0.012])
        for sheet, ek, cup in ((0, "_ear_out", 0.020), (1, "_ear_in", 0.011)):
            G = np.array([[root_e + ax * 0.135 * t + wd * k * w + back * (cup * (1 - k * k) * (1 - 0.6 * t) + 0.006 * t * t)
                           for k in (-1, 0, 1)] for t, w in zip(tt, hw)])
            G = pose.head(G)
            m.grid(G, key + ek, [0.0, 0.5, 1.0], tt, wrap=False, swap=True,
                   facing=pose.head(root_e + back) - pose.head(root_e) if sheet == 0 else pose.head(root_e - back) - pose.head(root_e))
    return finish(m, kind["scale"])


def finish(m, scale=1.0):
    lo = min(v[1] for v in m.verts)
    m.verts = [(v[0] * scale, (v[1] - lo) * scale, v[2] * scale) for v in m.verts]
    return m


def build(name, far=False):
    return build_reindeer(name, far)


def budget(name, far):
    return FAR_BUDGET if far else BUDGET


MODELS = ["reindeer_0", "reindeer_1", "reindeer_2", "reindeer_3"]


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


def snow(bb, res, samples):
    """Daylight over snow: the buildings' stage, the ground a little uneven in tone."""
    import bpy
    sc = bb.stage(res, (0.62, 0.64, 0.68), samples=samples, sun=(58, -32))
    gm = bpy.data.materials["ground"]
    nt = gm.node_tree
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 1.2
    nz.inputs["Detail"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = 0.3, (0.56, 0.59, 0.64, 1)
    ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = 0.75, (0.72, 0.74, 0.77, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return sc


def frame(name):
    """Where the camera looks and from how far, for one animal."""
    k = KINDS[POSES[name]["kind"]]["scale"]
    return (0.2 * k, 0, 0.72 * k), 5.6 * k


PLACE = [("reindeer_0", 0.0, 0.0, 12), ("reindeer_1", 2.6, 0.5, -14), ("reindeer_2", 5.3, -0.2, 8), ("reindeer_3", 8.0, 0.4, -10)]


def render(names):
    import bpy
    bb = _bb()
    quick = bool(os.environ.get("QUICK"))
    smp = 16 if quick else 64
    for name in names:
        bp.reset_scene()
        load_animal(bb, name)
        sc = snow(bb, (640, 480) if quick else (960, 720), smp)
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
                    sc = snow(bb, (640, 480), 12)
                    tgt, dist = frame(name)
                    if tg:  # the head: the furthest point forward
                        from mathutils import Vector
                        vs = [obs[0].matrix_world @ v.co for v in obs[0].data.vertices]
                        hx = max(v.x for v in vs)
                        near = [v for v in vs if v.x > hx - 0.06 * dist]
                        tgt = tuple(sum((Vector(v) for v in near), Vector()) / len(near))
                    bb.camera(sc, tgt, az, el, dist * dk, lens=50)
                    sc.render.filepath = os.path.join(os.environ["VIEWS"], "%s%s_%s.png" % (name, far, tag))
                    bpy.ops.render.render(write_still=True)
    if len(names) == len(MODELS) or os.environ.get("LINEUP"):
        bp.reset_scene()
        for n, x, y, yaw in PLACE:
            load_animal(bb, n, x, y, yaw)
        sc = snow(bb, (1100, 380) if quick else (2200, 760), smp)
        bb.camera(sc, (4.3, 0, 0.72), -90 + 6, 6, 26, lens=85)
        sc.render.filepath = os.path.join(PREV, "reindeer_lineup.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
        bp.reset_scene()
        load_animal(bb, "reindeer_2")
        load_animal(bb, "reindeer_1", -1.5, 2.6, 24)
        sc = snow(bb, (640, 480) if quick else (1280, 960), smp)
        bb.camera(sc, (0.70, 0, 0.98), -40, 6, 4.4, lens=50)
        sc.render.filepath = os.path.join(PREV, "reindeer_close.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
        bp.reset_scene()
        for n, x, y, yaw in PLACE:
            load_animal(bb, n + "_far", x, y, yaw)
        sc = snow(bb, (1100, 380), 24)
        bb.camera(sc, (4.3, 0, 0.72), -90 + 6, 6, 26, lens=85)
        sc.render.filepath = os.path.join(PREV, "reindeer_far.png")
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
