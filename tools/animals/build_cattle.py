# build_cattle.py - builds the Alpine biome's cattle and their texture atlas: Braunvieh (Brown Swiss)
# cows, the grey-brown dairy breed of the Swiss Alps: smoky on the head, neck, shoulders and thighs, a
# mealy stripe along the back, pale under the belly and inside the legs, a black nose in a cream ring,
# dark-lidded eyes, short pale horns with dark tips, big furry ears pale inside, a dark switch and
# hooves, mud on the legs, a plain leather collar with a small dull brass bell.
#
#     cow_0   grazing: muzzle in the grass, the neck arched down, one foreleg ahead of the other
#     cow_1   standing at rest, head a little low and turned some 20 degrees to one side
#     cow_2   lying on its brisket chewing the cud: forelegs folded under, hind legs out to one side
#     cow_3   walking slowly, head lowish, a hind leg lifted and swinging forward, the others mid stride
#     cow_N_far   the stand-in seen from far off: the same shapes and atlas in <= 160 triangles
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/animals/build_cattle.py              # textures + models + previews + check
#     python3 -I tools/animals/build_cattle.py textures     # only the atlas
#     python3 -I tools/animals/build_cattle.py models       # only the .glb files
#     python3 -I tools/animals/build_cattle.py previews     # only the preview renders
#     python3 -I tools/animals/build_cattle.py cow_2 ...    # any step, only for these models
#     python3 -I tools/animals/build_cattle.py check        # verify the written files
#
# Output (relative to the repo root):
#     game/assets/models/cow_{0..3}.glb, cow_{0..3}_far.glb
#     game/assets/plants/textures/cattle_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/cow_{0..3}.png, cattle_lineup.png, cattle_close.png, cattle_far.png
#
# The cattle use the textured plants' pipeline (tools/plants/build_plants.py has the conventions): Y up,
# metres, origin on the ground under the middle of the trunk, the head towards +X; one mesh / one
# primitive per .glb with POSITION, NORMAL (smooth), TEXCOORD_0, material "plant:cattle", no images
# embedded; DirectX normal map; baseColorFactor = the mean linear colour of the atlas's opaque texels.
#
# How a cow is made: the trunk, neck and head are one skin lofted through rings, each ring drawn in the
# side view by its point on the back line and its point on the belly line, its half width and how square
# it is; bones and hollows (hooks, pins, tailhead, the hollow of the flank, shoulder, withers, brisket,
# orbits, poll) are then pushed out of or into the skin. The neck and head rings turn about three
# joints (neck base, mid neck, poll) to pose the head. A leg is a tube through thirteen stations
# (shoulder or hip, elbow or stifle, knee or hock with its point, cannon, fetlock, sloping pastern, the
# cloven hoof) that bends at four joints; a hoof on the ground stays flat on it. The tail and horns are
# tubes too. The lying cow's trunk rolls onto one hip and spreads on the ground, its legs follow paths
# laid on the ground (a folded leg is one tube doubled back at the knee or hock). The coat is painted
# once, on the cow standing at rest (every texel of the skin and of the legs knows where on that cow it
# lies, and takes the coat's colour of that place), so all poses share the atlas and no seam shows
# where the shoulders and thighs (the tops of the leg tubes, their normals leaning to the trunk's) lie
# on the trunk. Size: 1.46 m at the withers, 1.75 m from the point of the shoulder to the pin bones,
# the barrel 0.88 m deep and 0.84 m across, the head 0.59 m (Braunvieh cows: 140-152 cm, 610-700 kg).
# Looked at while modelling (Wikimedia Commons): Braunvieh_2009, Braunvieh_in_Bavaria_(3) and (5),
# Swiss_mountain_cow_with_cowbell, Braunvieh_Kuh_liegend, Flumserberg ... Liegende_Kuh_2011.
# Budget: 2400 triangles a cow, 160 a far twin. Everything is procedural with fixed seeds.
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
from build_plants import fbm, blur, smoothstep, save_rgb, encode_normal, rgb  # noqa: E402

TEX, PREV, MODEL_DIR = bp.TEX, bp.PREV, bp.MODEL_DIR
ATLAS = "cattle"
S = 1024
BUDGET, FAR_BUDGET = 2400, 160
INSET = 1.5  # texels kept clear of a region's edge

# The atlas's regions, in pixels (x0, y0, x1, y1).
REG = {
    "body": (2, 2, 1022, 558),        # trunk, neck and head: u from the tail to the muzzle, v round (belly, back, belly)
    "fleg": (2, 566, 170, 1022),      # a foreleg: u round (the inside of the leg on the left), v down to the hoof
    "hleg": (178, 566, 368, 1022),    # a hind leg, likewise
    "tail": (376, 566, 436, 1022),    # the tail, the switch at the bottom
    "udder": (444, 566, 660, 760),
    "horn": (668, 566, 740, 760),     # base at the top, the dark tip at the bottom
    "collar": (748, 566, 1022, 606),
    "bell": (748, 614, 900, 760),
    "teat": (444, 768, 520, 890),
    "ear_out": (528, 768, 660, 890),  # the back of an ear, root on the left
    "ear_in": (668, 768, 800, 890),   # its pale inside
}

BASE = rgb(126, 82, 46)     # the coat on the barrel
WARM = rgb(150, 100, 56)    # the lighter, warmer middle of the flank
DARK = rgb(58, 38, 27)      # neck, shoulders, cheeks, thighs
PALE = rgb(198, 172, 132)   # back stripe, belly, inside of the legs
CREAM = rgb(214, 203, 184)  # the mealy ring round the muzzle, the hair in the ears
NOSE = rgb(54, 50, 52)
HOOF = rgb(52, 47, 43)
DIRT = rgb(84, 70, 52)


def mix(a, b, t):
    a, b, t = np.asarray(a, np.float32), np.asarray(b, np.float32), np.asarray(t, np.float32)
    if (a.shape[-1:] == (3,) or b.shape[-1:] == (3,)) and t.ndim >= 1:
        t = t[..., None]
    return a + (b - a) * t


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


# ----------------------------------------------------------------------------------------------
# the cow standing at rest: rings of the trunk-neck-head skin, joints, legs
# ----------------------------------------------------------------------------------------------
# The head hangs from the poll: its own frame is d along the face (poll to muzzle) and n square to it,
# towards the forehead.
POLL = np.array([1.40, 1.45])
FACE = math.radians(-55)
HA = np.array([math.cos(FACE), math.sin(FACE)])
HN = np.array([-HA[1], HA[0]])


HS = 1.14  # the head's size on the rings' and features' own measures (which make a head 0.51 m long)


def head_xy(d, n):
    return POLL + (HA * d + HN * n) * HS


def head_pt(d, n, z):
    p = head_xy(d, n)
    return np.array([p[0], p[1], z * HS])


def _rings():
    # Tx, Ty, Bx, By (back line and belly line), half width, where the widest part is (0 top .. 1
    # bottom), squareness above and below it (2 = an ellipse), weights of the three neck joints
    R = [
        (-0.918, 1.08, -0.918, 1.08, 0.0, 0.5, 2.0, 2.0, 0, 0, 0),       # 0  the rear, drawn to a point
        (-0.905, 1.285, -0.895, 0.93, 0.150, 0.40, 2.0, 1.9, 0, 0, 0),   # 1  pin bones
        (-0.838, 1.392, -0.830, 0.76, 0.235, 0.38, 2.1, 1.8, 0, 0, 0),   # 2  tailhead, thighs
        (-0.660, 1.422, -0.650, 0.655, 0.275, 0.32, 2.0, 1.8, 0, 0, 0),  # 3  rump
        (-0.460, 1.425, -0.470, 0.60, 0.296, 0.23, 1.85, 2.3, 0, 0, 0),   # 4  hooks (hip bones)
        (-0.330, 1.408, -0.340, 0.565, 0.318, 0.48, 1.9, 2.1, 0, 0, 0),  # 5  the hollow of the flank
        (-0.200, 1.394, -0.200, 0.530, 0.372, 0.55, 2.0, 2.15, 0, 0, 0),  # 6  loin, last rib
        (-0.030, 1.385, -0.030, 0.505, 0.418, 0.58, 2.0, 2.2, 0, 0, 0),  # 7  the sag of the belly
        (0.170, 1.385, 0.170, 0.500, 0.420, 0.57, 2.0, 2.2, 0, 0, 0),    # 8
        (0.370, 1.400, 0.370, 0.545, 0.366, 0.54, 1.9, 2.1, 0, 0, 0),    # 9  ribs
        (0.550, 1.438, 0.550, 0.600, 0.288, 0.50, 1.7, 1.9, 0, 0, 0),    # 10 withers, heart girth
        (0.710, 1.432, 0.730, 0.600, 0.255, 0.48, 1.7, 1.6, 0.12, 0, 0),  # 11 shoulders, brisket
        (0.870, 1.405, 0.925, 0.620, 0.218, 0.45, 1.7, 1.35, 0.40, 0, 0),  # 12 front of the chest, dewlap
        (1.010, 1.375, 1.085, 0.770, 0.168, 0.42, 1.9, 1.25, 0.68, 0, 0),  # 13 neck
        (1.135, 1.385, 1.175, 0.925, 0.134, 0.40, 2.0, 1.35, 0.88, 0.3, 0),  # 14
        (1.250, 1.405, 1.245, 1.050, 0.118, 0.40, 2.0, 1.6, 1, 0.75, 0),  # 15
        (1.345, 1.435, 1.295, 1.135, 0.110, 0.35, 2.2, 1.8, 1, 1, 0.3),  # 16 throat latch
    ]
    # the head: dT, top, dB, bottom, half width, widest, squareness
    H = [
        (0.000, 0.004, 0.100, -0.270, 0.132, 0.30, 2.5, 2.0, 0.8),   # 17 poll, the angle of the jaw
        (0.070, 0.018, 0.150, -0.275, 0.152, 0.30, 3.0, 2.0, 1),     # 18 forehead
        (0.150, 0.010, 0.210, -0.250, 0.155, 0.36, 2.7, 2.0, 1),     # 19 eyes
        (0.240, -0.004, 0.280, -0.215, 0.122, 0.38, 2.4, 2.0, 1),    # 20 face
        (0.330, -0.018, 0.350, -0.192, 0.099, 0.42, 2.3, 2.1, 1),    # 21
        (0.410, -0.027, 0.420, -0.185, 0.094, 0.48, 2.5, 2.5, 1),    # 22 muzzle
        (0.470, -0.034, 0.470, -0.186, 0.097, 0.50, 2.8, 2.8, 1),    # 23
        (0.506, -0.050, 0.502, -0.176, 0.088, 0.50, 2.8, 3.0, 1),    # 24
        (0.518, -0.113, 0.518, -0.113, 0.0, 0.5, 2.0, 2.0, 1),       # 25 the nose, drawn to a point
    ]
    for (dt, t, db, b, w, h, eu, el, w3) in H:
        T, B = head_xy(dt, t), head_xy(db, b)
        R.append((T[0], T[1], B[0], B[1], w * HS, h, eu, el, 1, 1, w3))
    return np.array(R, float)


RINGS = _rings()
NR = len(RINGS)
HEAD0 = 17  # the first ring of the head
FAR_ROWS = [0, 1, 4, 8, 11, 14, 17, 20, 23, 25]
# The joints of the neck: pivots in the side view.
JOINTS = [np.array([0.74, 1.10]), np.array([1.10, 1.20]), np.array([1.35, 1.34])]


def _ring_u():
    """Where each ring lies across the body region: by the skin's length, the head given more room."""
    c = (RINGS[:, 0:2] + RINGS[:, 2:4]) / 2
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    seg[-2:] = 0.07   # the front of the muzzle, for the nostrils
    seg[HEAD0 - 1:] *= 2.3
    seg[0] *= 0.5
    u = np.concatenate([[0], np.cumsum(seg)])
    return u / u[-1]


RING_U = _ring_u()
# The skin of the near model has rings between the drawn ones where its line turns: the dome of the
# rear, the tailhead, the withers.
NEAR_ROWS = sorted(list(range(NR)) + [0.5, 1.5, 10.5])


def ring_at(s):
    """The rings at the (fractional) numbers s: a smooth curve through the drawn ones (Catmull-Rom); the
    rear closes as a dome, not a cone."""
    s = np.atleast_1d(np.asarray(s, float))
    i = np.clip(np.floor(s).astype(int), 0, NR - 2)
    f = (s - i)[:, None]
    a, b, c, d = (RINGS[np.clip(i + k, 0, NR - 1)] for k in (-1, 0, 1, 2))
    par = b + (c - b) * f
    sp = 0.5 * ((2 * b) + (c - a) * f + (2 * a - 5 * b + 4 * c - d) * f * f + (3 * b - a - 3 * c + d) * f ** 3)
    sm = ((i >= 1) & (i < NR - 2))[:, None]   # not next to the two points
    par[:, :8] = np.where(sm, sp[:, :8], par[:, :8])
    k = np.sin(np.clip(f, 0, 1) * math.pi / 2) ** 0.9   # the dome of the rear
    dome = np.concatenate([RINGS[0, :5] + (RINGS[1, :5] - RINGS[0, :5]) * k, np.broadcast_to(RINGS[1, 5:], (len(s), RINGS.shape[1] - 5))], 1)
    return np.where((i == 0)[:, None], dome, par)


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


# Bones and hollows under the skin: (x, y, |z|), radius, push (x, y, outwards).
BUMPS = [((-0.46, 1.365, 0.235), 0.095, (0.0, 0.014, 0.030)),   # hooks
         ((-0.89, 1.27, 0.13), 0.085, (-0.010, 0.008, 0.016)),  # pin bones
         ((-0.82, 1.41, 0.0), 0.10, (0.0, 0.012, 0.0)),         # the tailhead
         ((-0.68, 1.36, 0.20), 0.10, (0.0, -0.016, -0.012)),    # the rump falls away between hooks and pins
         ((-0.29, 1.23, 0.30), 0.125, (0.0, 0.0, -0.058)),      # the hollow of the flank
         ((-0.30, 1.39, 0.16), 0.09, (0.0, -0.016, 0.0)),       # the loin's shelf either side of the spine
         ((0.84, 0.98, 0.20), 0.12, (0.025, 0.0, 0.026)),       # point of the shoulder
         ((0.66, 1.20, 0.24), 0.16, (0.0, 0.0, 0.022)),         # shoulder blade
         ((0.42, 1.08, 0.31), 0.10, (0.0, 0.0, -0.020)),        # the dip behind the shoulder
         ((0.24, 1.385, 0.0), 0.14, (0.0, -0.014, 0.0)),        # the dip behind the withers
         ((0.58, 1.44, 0.0), 0.14, (0.0, 0.010, 0.0)),          # withers
         ((0.93, 0.66, 0.0), 0.10, (0.020, -0.020, 0.0))]       # the brisket
_e = POLL + (HA * 0.165 + HN * -0.046) * HS   # (EYE, below)
BUMPS.append(((_e[0], _e[1], 0.140 * HS), 0.05, (0.0, 0.006, 0.026)))   # the orbits stand out from the skull
_e = POLL + (HA * 0.01 + HN * 0.0) * HS
BUMPS.append(((_e[0], _e[1], 0.0), 0.07, (-0.010, 0.030, 0.0)))       # the poll and its tuft
_e = POLL + (HA * 0.30 + HN * -0.10) * HS
BUMPS.append(((_e[0], _e[1], 0.10 * HS), 0.06, (0.0, 0.0, -0.008)))   # the hollow of the face under the eye
_e = POLL + (HA * 0.498 + HN * -0.088) * HS
BUMPS.append(((_e[0], _e[1], 0.047 * HS), 0.026, (-0.016 * HA[0], -0.016 * HA[1], -0.004)))   # the nostrils, pressed in
RUMEN = ((-0.12, 1.02, -0.36), 0.26, 0.030)   # it fills the left flank (the left is -Z)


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
    c, r, d = RUMEN
    out[..., 2] -= d * np.exp(-((P - np.array(c)) ** 2).sum(-1) / (r * r))
    return out


# Legs: x, y, radius fore and aft, radius across, z of the centre line. The first two stations are
# inside the trunk (the shoulder and the thigh lie on its side). A leg bends at four joints: pivot in
# the side view, and how far each station turns with it.
FLEG = np.array([
    (0.640, 1.18, 0.150, 0.060, 0.120),   # 0 shoulder blade
    (0.665, 0.98, 0.155, 0.078, 0.165),   # 1 upper arm
    (0.645, 0.80, 0.135, 0.078, 0.190),   # 2 elbow
    (0.635, 0.68, 0.108, 0.070, 0.188),   # 3 forearm
    (0.632, 0.56, 0.080, 0.058, 0.182),   # 4
    (0.632, 0.47, 0.060, 0.050, 0.178),   # 5
    (0.642, 0.405, 0.068, 0.061, 0.176),  # 6 knee
    (0.634, 0.345, 0.050, 0.045, 0.175),  # 7
    (0.630, 0.24, 0.042, 0.037, 0.174),   # 8 cannon
    (0.630, 0.14, 0.052, 0.047, 0.173),   # 9 fetlock
    (0.650, 0.085, 0.045, 0.045, 0.173),  # 10 pastern
    (0.668, 0.052, 0.058, 0.053, 0.173),  # 11 coronet
    (0.682, 0.00, 0.068, 0.060, 0.173),   # 12 sole
])
HLEG = np.array([
    (-0.600, 1.22, 0.220, 0.070, 0.150),  # 0 hip
    (-0.620, 1.02, 0.265, 0.085, 0.180),  # 1 thigh
    (-0.615, 0.84, 0.235, 0.085, 0.198),  # 2 stifle
    (-0.665, 0.72, 0.150, 0.070, 0.197),  # 3 gaskin
    (-0.735, 0.62, 0.090, 0.052, 0.190),  # 4
    (-0.787, 0.555, 0.073, 0.044, 0.184),  # 5 the point of the hock
    (-0.800, 0.50, 0.068, 0.046, 0.180),  # 6 hock
    (-0.785, 0.435, 0.054, 0.044, 0.178),  # 7
    (-0.765, 0.30, 0.045, 0.038, 0.176),  # 8 cannon
    (-0.745, 0.145, 0.053, 0.047, 0.174),  # 9 fetlock
    (-0.722, 0.088, 0.045, 0.045, 0.174),  # 10 pastern
    (-0.702, 0.052, 0.058, 0.053, 0.174),  # 11 coronet
    (-0.688, 0.00, 0.068, 0.060, 0.174),  # 12 sole
])
NS = len(FLEG)
FJOINT = [((0.640, 1.18), [0, 0.5] + [1] * 11), ((0.600, 0.80), [0, 0, 0.35] + [1] * 10),
          ((0.640, 0.405), [0] * 7 + [1] * 6), ((0.630, 0.14), [0] * 10 + [1] * 3)]
HJOINT = [((-0.600, 1.20), [0, 0.5] + [1] * 11), ((-0.470, 0.83), [0, 0, 0.3] + [1] * 10),
          ((-0.795, 0.505), [0] * 7 + [1] * 6), ((-0.745, 0.145), [0] * 10 + [1] * 3)]


def _leg_v(L):
    d = np.linalg.norm(np.diff(L[:, :2], axis=0), axis=1)
    d[-3:] *= 1.6  # room for the hoof
    v = np.concatenate([[0], np.cumsum(d)])
    return v / v[-1]


FLEG_V, HLEG_V = _leg_v(FLEG), _leg_v(HLEG)
TAIL = np.array([  # x, y, radius
    (-0.800, 1.340, 0.036), (-0.862, 1.392, 0.040), (-0.945, 1.325, 0.031), (-0.978, 1.08, 0.021), (-0.972, 0.82, 0.016),
    (-0.966, 0.66, 0.019), (-0.962, 0.55, 0.042), (-0.960, 0.44, 0.038), (-0.957, 0.35, 0.0)])
TAIL_V = np.linspace(0, 1, len(TAIL)) ** 1.0
UDDER = (np.array([-0.47, 0.635, 0.0]), np.array([0.225, 0.175, 0.15]))
EYE = (0.165, -0.046)  # in the head's frame


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
class Paint:
    def __init__(self):
        self.col = np.zeros((S, S, 3), np.float32) + BASE
        self.hgt = np.zeros((S, S), np.float32)  # in texels
        self.rough = np.full((S, S), 0.82, np.float32)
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


def coat(x, y, z):
    """The coat's ground colour at a place on the standing cow (z: how far from the middle): the
    Braunvieh's grading, darker on the neck, shoulders and thighs, mealy along the back and below."""
    x, y, z = (np.asarray(v, np.float32) for v in (x, y, z))
    sh = smoothstep(0.22, 0.78, x + 0.12 * (y - 1.0))                                  # the shoulders and the neck, smoky
    th = smoothstep(-0.30, -0.60, x - 0.20 * (y - 1.0)) * smoothstep(1.38, 1.14, y)    # the thighs, below the rump
    c = mix(BASE, WARM, 0.75 * np.exp(-(((x + 0.02) / 0.30) ** 2 + ((y - 1.06) / 0.26) ** 2)))   # the flank, warmer and lighter
    c = mix(c, DARK, np.clip(0.86 * sh + 0.84 * th, 0, 0.9))
    c = mix(c, DARK, 0.50 * smoothstep(0.98, 0.70, y) * smoothstep(0.95, 0.45, x) * (0.45 + 0.55 * smoothstep(0.22, 0.5, np.abs(x + 0.02))))   # smoky low on the flanks
    c = mix(c, PALE, 0.16 * smoothstep(1.18, 1.38, y) * smoothstep(0.62, 0.40, x) * (1 - 0.6 * th))   # paler up to the back
    c = mix(c, PALE * 1.06, 0.90 * smoothstep(1.24, 1.34, y) * smoothstep(0.21, 0.08, z) * smoothstep(0.72, 0.46, x) * smoothstep(-0.90, -0.80, x))  # the cream line along the back
    c = mix(c, PALE, 0.80 * smoothstep(0.82, 0.60, y) * smoothstep(0.36, 0.16, z) * smoothstep(1.0, 0.8, x))   # the mealy belly, between the legs
    return c


def under(x, y, z):
    """How far a place is in the shade under the cow."""
    return smoothstep(0.86, 0.56, y) * smoothstep(0.36, 0.15, z) * smoothstep(1.05, 0.85, x)


def paint_body(pt, rng):
    sl, U, Vv = pt.region("body")
    h, w = U.shape
    fr = np.interp(U[0], RING_U, np.arange(NR))  # ring number of each column
    par = ring_at(fr)
    theta = -math.pi + 2 * math.pi * Vv[:, 0]
    P = sculpt(ring_points(par, theta)).transpose(1, 0, 2).astype(np.float32)  # (h, w, 3)
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    ZA = np.abs(Z)
    FR = np.broadcast_to(fr[None, :], (h, w))
    TH = np.broadcast_to(theta[:, None], (h, w))
    side = np.abs(np.sin(TH))
    top = np.cos(TH)
    hs, mott = hair(rng, h, w, True)
    big = fbm(rng, h, w, 2.6, 1.0)

    col = coat(X, Y, ZA)
    trunk = smoothstep(1.0, 0.75, X)
    col = mix(col, DARK, 0.30 * smoothstep(0.98, 0.70, Y) * smoothstep(0.75, 1.0, X) * smoothstep(1.35, 1.2, X))  # dewlap
    polar = smoothstep(0.15, 1.4, FR)   # towards the point of the rear the texels crowd together: nothing fine is painted there
    hs, mott, big = hs * polar, mott * polar, big * polar
    col *= (1 + 0.09 * big * trunk)[..., None]
    hgt = np.zeros((h, w), np.float32)
    rough = np.full((h, w), 0.82, np.float32)
    ao = np.ones((h, w), np.float32)
    # ribs, faintly, slanting back
    ribs = np.sin((X + 0.35 * (Y - 1.0)) * 2 * math.pi / 0.085) * smoothstep(-0.16, 0.02, X) * smoothstep(0.50, 0.34, X) \
        * smoothstep(0.76, 0.95, Y) * smoothstep(1.30, 1.16, Y)
    hgt += 0.6 * ribs
    col *= (1 + 0.016 * ribs)[..., None]
    # the hollow of the flank under the loin's shelf, the hooks and pins catching the light
    fossa = np.exp(-(((X + 0.28) / 0.12) ** 2 + ((Y - 1.22) / 0.11) ** 2)) * side
    col *= (1 - 0.20 * fossa)[..., None]
    ao *= 1 - 0.28 * fossa
    bone = np.exp(-(((X + 0.46) / 0.05) ** 2 + ((Y - 1.40) / 0.04) ** 2)) * side \
        + 0.7 * np.exp(-(((X + 0.90) / 0.045) ** 2 + ((Y - 1.30) / 0.04) ** 2)) * side
    col = mix(col, PALE, 0.22 * np.clip(bone, 0, 1))
    hgt += 1.2 * bone
    # the folds where the thigh and the shoulder lie on the trunk
    fold = np.exp(-((X + 0.365 - 0.05 * (Y - 1.0)) / 0.045) ** 2) * smoothstep(0.66, 0.80, Y) * smoothstep(1.30, 1.10, Y) \
        + 0.7 * np.exp(-((X - 0.485) / 0.05) ** 2) * smoothstep(0.70, 0.84, Y) * smoothstep(1.26, 1.05, Y)
    col *= (1 - 0.16 * fold * side)[..., None]
    ao *= 1 - 0.20 * fold * side
    hgt -= 0.8 * fold * side
    # loose skin: folds down the neck and the dewlap
    nk = smoothstep(0.86, 0.98, X) * smoothstep(HEAD0 - 0.4, HEAD0 - 1.4, FR)
    folds = np.sin((X - 0.30 * (Y - 1.1)) * 2 * math.pi / 0.050 + 1.2 * blur(big, 6)) * nk * (0.3 + 0.7 * smoothstep(1.2, 0.9, Y)) * smoothstep(0.98, 0.6, top)
    hgt += 0.30 * folds
    col *= (1 + 0.012 * folds)[..., None]
    u_ = under(X, Y, ZA)
    ao *= 1 - 0.45 * u_
    col *= (1 - 0.10 * u_)[..., None]
    # dung and mud: splashed under the belly, caked on the thighs
    dn = fbm(rng, h, w, 2.0, 3.0) * polar
    mud = smoothstep(0.2, 1.3, dn) * (0.55 * smoothstep(0.78, 0.56, Y) * trunk + 0.5 * smoothstep(-0.55, -0.85, X) * smoothstep(1.15, 0.85, Y))
    grime = fbm(rng, h, w, 2.4, 1.5) * polar   # dust and rubbed-in dirt, faint, heavier low down and behind
    mud = mud + 0.20 * smoothstep(-0.2, 1.2, grime) * trunk * (0.35 + 0.65 * smoothstep(1.25, 0.75, Y)) * (0.6 + 0.4 * smoothstep(0.0, -0.6, X))
    col = mix(col, DIRT * (1 + 0.1 * dn[..., None]), np.clip(mud, 0, 0.6))
    rough = mix(rough, 0.92, np.clip(mud, 0, 0.6))

    # the head
    d = ((X - POLL[0]) * HA[0] + (Y - POLL[1]) * HA[1]) / HS
    n = ((X - POLL[0]) * HN[0] + (Y - POLL[1]) * HN[1]) / HS
    Z = Z / HS
    hm = smoothstep(HEAD0 - 1.0, HEAD0 + 0.5, FR)
    col = mix(col, mix(BASE, DARK, 0.55), 0.6 * hm)                                                 # the face: grey-brown
    col = mix(col, DARK * 0.86, 0.62 * hm * smoothstep(0.05, 0.2, d) * smoothstep(0.02, -0.08, n))  # smoky cheeks
    col = mix(col, DARK * 0.74, 0.60 * hm * smoothstep(0.26, 0.36, d) * smoothstep(0.43, 0.375, d))  # darkest behind the muzzle's ring
    tuft = hm * smoothstep(0.70, 0.95, top) * smoothstep(0.24, 0.02, d)
    col = mix(col, mix(BASE, PALE, 0.75), 0.85 * tuft)                                              # the pale tuft on the poll
    # the mealy ring round the muzzle and the chin
    ring = hm * smoothstep(0.385, 0.415, d + 0.006 * mott)
    col = mix(col, CREAM, 0.88 * ring)
    # the black nose: the front and top of the muzzle down to the lips
    nose = hm * smoothstep(0.436, 0.458, d + 0.035 * (1 - side) * (top > 0)) * smoothstep(-0.150, -0.134, n)
    nose = np.maximum(nose, hm * smoothstep(0.492, 0.502, d))
    wet = fbm(rng, h, w, 1.5, 12.0)
    wet = blur(wet, 1.2)
    col = mix(col, NOSE * (1 + 0.10 * wet[..., None]), nose)
    rough = mix(rough, 0.34, nose)
    hgt += nose * wet * 0.5
    mouth = hm * np.exp(-((n + 0.146) / 0.0045) ** 2) * smoothstep(0.375, 0.41, d) * smoothstep(0.2, 0.6, side + (d > 0.49))
    col = mix(col, NOSE * 0.6, 0.85 * mouth)
    hgt -= 1.5 * mouth
    # the nostrils: commas, wide apart, opening to the side
    nq = np.sqrt(((np.abs(Z) - 0.047) / 0.029) ** 2 + ((n + 0.088 - 0.45 * (np.abs(Z) - 0.047)) / 0.021) ** 2 + ((d - 0.488) / 0.035) ** 2)
    nostril = smoothstep(0.0, 0.35, hm * np.clip(1.25 - nq, 0, 1))
    col = mix(col, rgb(4, 3, 3), nostril)
    hgt -= 5.0 * nostril
    ao *= 1 - 0.75 * nostril
    rough = mix(rough, 0.6, nostril)
    rim = hm * smoothstep(2.0, 1.3, nq) * (1 - nostril)
    hgt += 2.0 * rim   # their rims
    col = mix(col, NOSE * 1.5, 0.35 * rim * nose)
    # the eyes: a dark, wet almond under a heavy lid, dark skin round it and a faint pale ring
    ed, en = d - EYE[0], n - EYE[1]
    en2 = en - 0.22 * ed + 6.0 * ed * ed   # the almond droops at its corners
    e = np.sqrt((ed / 0.029) ** 2 + (en2 / 0.015) ** 2) + 10 * (side < 0.35)
    eyering = hm * smoothstep(2.4, 1.6, e)
    col = mix(col, PALE, 0.12 * eyering)
    lid = hm * smoothstep(1.55, 1.18, e)
    col = mix(col, rgb(30, 24, 22), 0.92 * lid)
    ball = hm * smoothstep(1.0, 0.86, e)
    iris = mix(rgb(20, 13, 10), rgb(46, 29, 18), smoothstep(0.75, 0.2, e))
    iris = mix(iris, rgb(8, 7, 8), smoothstep(0.55, 0.3, np.sqrt((ed / 0.014) ** 2 + (en2 / 0.008) ** 2)))   # the wide pupil
    col = mix(col, iris, ball)
    col = mix(col, rgb(16, 12, 11), 0.7 * ball * smoothstep(0.002, 0.008, en2))   # the lid's shadow on the eye
    glint = hm * np.exp(-(((ed + 0.008) / 0.0035) ** 2 + ((en2 - 0.004) / 0.0025) ** 2))
    col = mix(col, rgb(190, 198, 210), 0.6 * glint)
    rough = mix(rough, 0.10, ball)
    hgt += 3.0 * smoothstep(1.5, 0.3, e) * hm
    brow = hm * np.exp(-((en - 0.036) / 0.013) ** 2) * smoothstep(0.05, 0.0, np.abs(ed) - 0.04) * (side > 0.35)
    hgt += 1.8 * brow
    col *= (1 - 0.10 * brow)[..., None]
    lash = hm * np.exp(-((en2 - 0.016) / 0.004) ** 2) * smoothstep(0.03, 0.0, np.abs(ed) - 0.02) * (side > 0.35)
    col = mix(col, PALE * 0.9, 0.35 * lash)

    # hair
    hairy = 1 - np.maximum(nose, ball)
    # the lie of the hair: long streaks back along the body, licks and cowlicks swirling them
    lick = fbm(rng, h, w, 1.4, 5.0, 0.22, 0.9) * polar
    streak = hs * (0.6 + 0.4 * smoothstep(-0.8, 0.8, lick)) + 0.5 * lick
    col *= (1 + (0.060 * streak + 0.065 * mott) * hairy)[..., None]
    hgt += (0.13 * hs + 0.09 * lick) * hairy
    pt.put("body", col, hgt, rough, ao)


def leg_field(L, LV, U, Vv):
    """Where each texel of a leg's region lies on the standing cow: x, y, z (from the middle), and the
    height down the leg's own line."""
    v = Vv[:, 0]
    tan = np.zeros((len(L), 2))
    tan[1:-1] = unit(unit(L[2:, :2] - L[1:-1, :2]) + unit(L[1:-1, :2] - L[:-2, :2]))
    tan[0], tan[-1] = unit(L[1, :2] - L[0, :2]), unit(L[-1, :2] - L[-2, :2])
    tan[-1] = tan[-2] = (0, -1)
    f = unit(np.array([1.0, 0.0]) - tan[:, :1] * tan)
    cx, cy, rf, rl, zc, fx, fy = (np.interp(v, LV, a)[:, None] for a in (L[:, 0], L[:, 1], L[:, 2], L[:, 3], L[:, 4], f[:, 0], f[:, 1]))
    phi = (U - 0.5) * 2 * math.pi
    cq = np.sign(np.cos(phi)) * np.abs(np.cos(phi)) ** 0.88
    sq = np.sign(np.sin(phi)) * np.abs(np.sin(phi)) ** 0.88
    return cx + cq * rf * fx, cy + cq * rf * fy, zc + sq * rl, cy + 0 * U


def paint_leg(pt, rng, key, L, LV):
    sl, U, Vv = pt.region(key)
    h, w = U.shape
    x, yy, z, y = leg_field(L, LV, U, Vv)
    hind = key == "hleg"
    front = np.cos((U - 0.5) * 2 * math.pi)        # 1 at the front of the leg, -1 behind
    inner = smoothstep(0.05, -0.75, np.sin((U - 0.5) * 2 * math.pi))  # 1 on the inside
    hs, mott = hair(rng, h, w, False)
    col = coat(x, yy, z)   # as the trunk, where the leg lies on it
    low = smoothstep(0.74, 0.52, y)
    shank = mix(mix(BASE, DARK, 0.86 if hind else 0.92) * 0.92, PALE, 0.40 * inner)   # below the trunk: smoky outside, mealy inside
    shank = mix(shank, DARK * 0.85, 0.55 * smoothstep(-0.1, 0.9, front) * smoothstep(0.66, 0.42, y))
    col = mix(col, shank, low)
    col = mix(col, mix(BASE, PALE, 0.35), 0.45 * smoothstep(0.22, 0.10, y) * (1 - 0.5 * inner))    # paler feathering over the hoof
    hgt = 0.14 * hs
    rough = np.full((h, w), 0.82, np.float32)
    u_ = under(x, yy, z)
    ao = 1 - 0.45 * u_ - 0.25 * inner * low * smoothstep(0.15, 0.6, y)
    col *= (1 - 0.10 * u_)[..., None]
    col *= (1 + 0.055 * hs + 0.06 * mott)[..., None]
    # tendons down the back of the cannon, the joints' knobs
    tend = np.exp(-((np.abs(U - 0.5) - 0.36) / 0.05) ** 2) * smoothstep(0.42, 0.34, y) * smoothstep(0.14, 0.20, y)
    hgt -= 0.8 * tend
    col *= (1 - 0.07 * tend)[..., None]
    jy = 0.50 if hind else 0.405
    knob = np.exp(-((y - jy) / 0.045) ** 2)
    if hind:
        cap = knob * smoothstep(-0.3, -0.9, front)     # the point of the hock: rubbed, darker
    else:
        cap = knob * smoothstep(0.3, 0.9, front)       # the knee's callus
    col = mix(col, DARK * 0.85, 0.40 * cap)
    hgt += 0.8 * cap
    # dirt up from the hooves, splashes to the knees and hocks
    dn = fbm(rng, h, w, 2.0, 3.0)
    dirt = smoothstep(0.30, 0.05, y) * (0.60 + 0.35 * dn) + smoothstep(0.3, 1.4, dn) * 0.55 * smoothstep(0.75, 0.45, y)
    dirt = np.clip(dirt, 0, 0.82)
    col = mix(col, DIRT * (1 + 0.1 * dn[..., None]), dirt)
    rough = mix(rough, 0.92, dirt)
    # dew claws behind the fetlock, the coronet's hair over the hoof
    dew = np.exp(-(((y - 0.115) / 0.016) ** 2 + ((np.abs(U - 0.5) - 0.40) / 0.035) ** 2)) * (front < 0)
    col = mix(col, HOOF, 0.85 * dew)
    hgt += 1.5 * dew
    hoof = smoothstep(0.058, 0.048, y + 0.004 * np.sin(U * 2 * math.pi * 9))
    grain = fbm(rng, h, w, 1.0, 6.0, 1.0, 0.12)
    growth = np.sin(y * 2 * math.pi / 0.011)
    hc = HOOF * (1 + 0.16 * grain[..., None] + 0.03 * growth[..., None]) + 0.06 * smoothstep(0.03, 0.0, y)[..., None] * DIRT
    col = mix(col, hc, hoof)
    cleft = np.exp(-((U - 0.5) / 0.022) ** 2) * hoof   # cloven: the gap between the two claws, in front
    cleft = np.maximum(cleft, 0.7 * np.exp(-((np.minimum(U, 1 - U)) / 0.025) ** 2) * hoof)  # and behind
    col = mix(col, rgb(10, 9, 8), 0.92 * cleft)
    hgt = hgt * (1 - hoof) + hoof * (0.6 * grain + 0.2 * growth - 3.5 * cleft)
    rough = mix(rough, 0.50, hoof)
    pt.put(key, col, hgt, rough, ao)


def paint_small(pt, rng):
    # tail: the coat down to the dark switch
    sl, U, Vv = pt.region("tail")
    h, w = U.shape
    hs, mott = hair(rng, h, w, False)
    sw = smoothstep(0.58, 0.70, Vv)
    col = mix(coat(-0.95 + 0 * U, 1.0 + 0 * U, 0.3 + 0 * U) * 0.95, rgb(34, 27, 23), sw)
    col = mix(col, coat(-0.88 + 0 * U, 1.30 + 0 * U, 0.05 + 0 * U), smoothstep(0.2, 0.0, Vv))
    col *= (1 + (0.07 + 0.10 * sw) * hs + 0.04 * mott)[..., None]
    pt.put("tail", col, (0.6 + 1.6 * sw) * hs, np.full((h, w), 0.82, np.float32), 1 - 0.2 * (1 - Vv))
    # udder: pinkish grey skin with a little down, veins
    sl, U, Vv = pt.region("udder")
    h, w = U.shape
    m = fbm(rng, h, w, 2.0, 2.0)
    vein = np.exp(-(fbm(rng, h, w, 2.4, 2.0) / 0.07) ** 2)
    col = mix(rgb(178, 140, 124), rgb(152, 124, 106), 0.5 + 0.3 * m) * (1 - 0.07 * vein[..., None])
    col = mix(col, PALE, 0.6 * smoothstep(0.40, 0.0, Vv))
    pt.put("udder", col, 0.4 * m + 0.5 * vein, np.full((h, w), 0.62, np.float32), 1 - 0.45 * smoothstep(0.6, 0.0, Vv))
    sl, U, Vv = pt.region("teat")
    h, w = U.shape
    m = fbm(rng, h, w, 2.0, 3.0)
    col = mix(rgb(176, 136, 124), rgb(150, 104, 96), smoothstep(0.2, 1.0, Vv)) * (1 + 0.05 * m[..., None])
    pt.put("teat", col, 0.4 * m, np.full((h, w), 0.55, np.float32))
    # horn: ivory with growth rings, the tip dark
    sl, U, Vv = pt.region("horn")
    h, w = U.shape
    g = fbm(rng, h, w, 1.2, 4.0, 1.0, 0.1)
    rings = np.sin(Vv * 2 * math.pi * 16 + 2 * g) * smoothstep(0.65, 0.0, Vv)
    base = smoothstep(0.30, 0.0, Vv + 0.06 * g)   # the rough, flaking base in the hair
    flake = fbm(rng, h, w, 1.0, 9.0, 0.5, 1.0)
    col = mix(rgb(202, 190, 158), rgb(30, 26, 24), smoothstep(0.52, 0.80, Vv + 0.05 * g))
    col = mix(col, rgb(104, 88, 70), 0.75 * base)
    col *= (1 + 0.06 * g + 0.07 * rings + 0.16 * flake * base)[..., None]
    pt.put("horn", col, 1.2 * rings + 0.4 * g + 1.6 * flake * base, np.full((h, w), 0.45, np.float32) + 0.35 * base,
           1 - 0.35 * smoothstep(0.12, 0.0, Vv))
    # ears: the back in the head's colour with a pale fringe; the inside full of long pale hair
    for key in ("ear_out", "ear_in"):
        sl, U, Vv = pt.region(key)
        h, w = U.shape
        hs, mott = hair(rng, h, w, True, 0.6)
        tufts = fbm(rng, h, w, 1.0, 10.0, 1.0, 0.16)   # long hairs lying across the ear, out to its edge
        across = np.abs(Vv - 0.5)
        if key == "ear_out":
            fringe = np.clip(smoothstep(0.33, 0.48, across + 0.05 * tufts) + smoothstep(0.86, 1.0, U + 0.04 * hs), 0, 1)
            col = mix(mix(BASE, DARK, 0.62), mix(BASE, DARK, 0.25), 0.6 * smoothstep(0.1, 0.8, U))
            col = mix(col, rgb(206, 190, 162), 0.80 * fringe)
            col *= (1 + 0.06 * hs + 0.05 * mott + 0.05 * tufts)[..., None]
            pt.put(key, col, 0.4 * hs + 0.8 * tufts * fringe, np.full((h, w), 0.85, np.float32))
        else:
            deep = smoothstep(0.34, 0.06, across + 0.05 * tufts) * smoothstep(0.86, 0.08, U)   # the bare, shaded skin down in the cup
            col = mix(rgb(200, 180, 148), rgb(132, 92, 74), 0.92 * deep)
            col = mix(col, rgb(62, 42, 34), 0.70 * deep * smoothstep(0.65, 0.0, U))
            col = mix(col, mix(BASE, DARK, 0.6), 0.85 * smoothstep(0.42, 0.47, across + 0.02 * tufts))   # the rim: the back's hair turned over the edge
            col *= (1 + 0.07 * tufts * (1 - deep) + 0.04 * mott)[..., None]
            pt.put(key, col, 0.4 * hs + 1.2 * tufts * (1 - deep) + 2.5 * smoothstep(0.42, 0.49, across), np.full((h, w), 0.85, np.float32),
                   1 - 0.55 * deep - 0.25 * smoothstep(0.5, 0.0, U))
    # collar: dark leather, darker at the edges
    sl, U, Vv = pt.region("collar")
    h, w = U.shape
    m = fbm(rng, h, w, 1.6, 4.0, 0.3, 1.0)
    band = smoothstep(0.10, 0.18, Vv) * smoothstep(0.90, 0.82, Vv)
    col = mix(rgb(38, 26, 18), rgb(80, 53, 33), band) * (1 + 0.10 * m[..., None])
    stitch = (np.sin(U * 2 * math.pi * 60) > 0.2) * np.exp(-((np.abs(Vv - 0.5) - 0.24) / 0.03) ** 2)
    col = mix(col, rgb(150, 130, 96), 0.5 * stitch)
    pt.put("collar", col, 0.15 * m + 1.0 * band, np.full((h, w), 0.6, np.float32))
    # bell: dull, tarnished brass, hammered; dark inside (the bottom of the region)
    sl, U, Vv = pt.region("bell")
    h, w = U.shape
    m = fbm(rng, h, w, 2.0, 2.0)
    dimple = fbm(rng, h, w, 0.6, 10.0)
    col = mix(rgb(96, 78, 42), rgb(62, 52, 36), 0.5 + 0.35 * m) * (1 + 0.05 * dimple[..., None])
    col = mix(col, rgb(120, 98, 54), 0.5 * np.exp(-((Vv - 0.72) / 0.03) ** 2))  # the worn lip
    col = mix(col, rgb(24, 20, 16), smoothstep(0.80, 0.86, Vv))
    pt.put("bell", col, 0.5 * dimple, np.full((h, w), 0.48, np.float32) + 0.1 * m)


def build_textures():
    rng = np.random.default_rng(20261)
    pt = Paint()
    # what no region covers is plain coat, so the mean colour (the far tint) is a cow's
    hs, mott = hair(rng, S, S, True)
    pt.col = (BASE * (1 + 0.05 * hs + 0.04 * mott)[..., None]).astype(np.float32)
    paint_body(pt, rng)
    paint_leg(pt, rng, "fleg", FLEG, FLEG_V)
    paint_leg(pt, rng, "hleg", HLEG, HLEG_V)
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
    def grid(self, P, key, u, v, wrap=True, facing=None, swap=False, blend=None):
        """A grid of points P (rows, cols, 3) as smooth quads; round the columns if wrap. u (cols + wrap,)
        and v (rows,) are its place in the atlas region `key` (swap: the rows run across the region). A row drawn to a point is one vertex.
        The normals face away from the grid's middle, or towards `facing`. blend = (weight of each row,
        points, their normals): the rows' normals lean that much to those of the skin they lie on, so
        that a limb's root shades as one with the trunk. Returns the points and their normals."""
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
                    t3 = [reg_uv(key, v[a], u[cu]) if swap else reg_uv(key, u[cu], v[a]) for a, _, cu in c3]
                    if np.dot(g, gs) < 0:
                        ids, n3, t3 = ids[::-1], n3[::-1], t3[::-1]
                    self.tri(ids, t3, n3)
        return P.reshape(-1, 3), N.reshape(-1, 3)


def tube_points(path, rf, rl, C, ref=(1, 0, 0), out=(0, 0, 1), flat_end=False, notch=(), refs=None):
    """Rings round a path: radius rf along `ref` (made square to the path), rl across, towards `out` at
    a quarter turn. The angle runs from the back (-pi) by the inside to the front (0) and round the outside.
    The frame is carried along the path, so it may double back on itself; refs names `ref` anew at each station."""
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
        if refs is not None:
            g = np.asarray(refs[i], float)
            g = unit(g - np.dot(g, tan[i]) * tan[i])
            f = g if np.dot(g, f) >= 0 else -g
        f = unit(f - np.dot(f, tan[i]) * tan[i])
        l = sg * np.cross(tan[i], f)
        k = 1.0 / max(0.5, abs(np.dot(tan[i], unit(path[min(i + 1, K - 1)] - path[max(i - 1, 0)])))) if 0 < i < K - 1 else 1.0
        cq, sq = np.sign(np.cos(phis)) * np.abs(np.cos(phis)) ** 0.88, np.sign(np.sin(phis)) * np.abs(np.sin(phis)) ** 0.88   # a little square
        P[i] = path[i] + np.outer(cq * rf[i] * min(k, 1.3), f) + np.outer(sq * rl[i], l)
        if i in notch:  # the cleft of the hoof, deep in front, a nick behind
            P[i, C // 2] = path[i] + 0.50 * (P[i, C // 2] - path[i])
            P[i, 0] = path[i] + 0.80 * (P[i, 0] - path[i])
    return P




# ----------------------------------------------------------------------------------------------
# poses
# ----------------------------------------------------------------------------------------------
# neck: (pitch, yaw) in degrees at the neck base, mid neck and poll; graze: the neck base is turned
# down until the muzzle is in the grass. legs: FL, FR, HL, HR (L is the +Z side), each the turn in
# degrees at the leg's four joints: shoulder or hip, elbow or stifle, knee or hock, fetlock (+ = what is
# below swings forward), and whether the hoof is off the ground. roll: of the trunk at the shoulders
# and at the hips (the lying cow), drop: how far it sinks.
POSES = {
    "cow_0": dict(neck=((-60, 0), (0, 3), (50, 4)), graze=True, reach=0.10,
                  legs=((9, 0, 0, 0), (-7, 0, 2, 0), (-4, 0, 0, 0), (4, 0, -2, 0)), tail=0.04),
    "cow_1": dict(neck=((-9, -8), (2, -7), (6, -6)),
                  legs=((2, 0, 0, 0), (-2, 0, 0, 0), (3, 0, 0, 0), (-5, 0, 3, 0)), tail=-0.03),
    "cow_2": dict(neck=((34, -7), (8, -7), (-30, -5)), lying=True, roll=(6, 19), drop=0.55, sink=0.07),
    "cow_3": dict(neck=((-24, 3), (6, 2), (8, 2)),
                  legs=((-15, 0, 0, 0), (13, 0, 0, 0), (10, -20, 40, -34, "lift"), (-13, 0, 5, 0)), tail=0.08),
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
        self.neck = [list(j) for j in self.spec["neck"]]
        self.lying = self.spec.get("lying", False)
        if self.spec.get("graze"):
            lo, hi = -120.0, 0.0   # more negative = lower; find the turn that puts the muzzle in the grass
            head = sculpt(ring_points(RINGS[HEAD0:], np.linspace(-math.pi, math.pi, 13)))
            wts = RINGS[HEAD0:, 8:11]
            for _ in range(40):
                mid = (lo + hi) / 2
                self.neck[0][0] = mid
                self.neck[1][0] = self.spec["neck"][1][0] + 0.4 * mid   # the neck arches down along its length
                if self.skin(head, wts[:, None, :])[..., 1].min() > 0.012:
                    hi = mid
                else:
                    lo = mid

    def trunk(self, P, restx):
        """The trunk's own move (the lying cow): a roll growing from the shoulders to the hips, and down,
        the belly spreading where it meets the ground."""
        if not self.lying:
            return P
        rf, rr = self.spec["roll"]
        a = np.radians(rf + (rr - rf) * smoothstep(0.55, -0.55, restx))
        y, z = P[..., 1] - 0.78, P[..., 2] * (1 + 0.14 * smoothstep(0.75, 0.3, restx))
        y, z = np.cos(a) * y + np.sin(a) * z, -np.sin(a) * y + np.cos(a) * z   # the back leans to -Z, the belly shows to +Z
        sink = self.spec["drop"] + self.spec.get("sink", 0.0) * smoothstep(-0.25, -0.75, restx)   # the hip down on the ground
        y = y + 0.78 - sink
        z = z * (1 + 0.16 * smoothstep(0.30, 0.0, y) * smoothstep(0.80, 0.45, restx))
        return np.stack([P[..., 0], y, z], -1)

    def skin(self, P, w):
        """Rest points to posed ones; w (..., 3) are the neck joints' weights."""
        P = np.asarray(P, float)
        w = np.broadcast_to(np.asarray(w, float), P.shape[:-1] + (3,))
        restx = np.minimum(P[..., 0], 0.75)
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


def stand_leg(L, J, side, turn):
    """A leg bent at its joints. A hoof on the ground is kept flat on it, the leg stretched or eased to
    reach; a lifted one hangs as the joints leave it. Returns the stations and whether it is lifted."""
    lift = len(turn) > 4
    P = L[:, :2].copy()
    for k in (3, 2, 1, 0):   # from the fetlock up: each joint turns what is below it
        piv, wt = np.array(J[k][0]), np.array(J[k][1], float)
        a = math.radians(turn[k]) * wt
        x, y = P[:, 0] - piv[0], P[:, 1] - piv[1]
        P = np.stack([piv[0] + np.cos(a) * x - np.sin(a) * y, piv[1] + np.sin(a) * x + np.cos(a) * y], 1)
    if not lift:
        s = (P[0, 1] - L[9, 1]) / (P[0, 1] - P[9, 1])   # the fetlock back to its height
        P[1:, 1] = P[0, 1] + (P[1:, 1] - P[0, 1]) * s
        for i in (10, 11, 12):
            P[i, 0] = P[9, 0] + (L[i, 0] - L[9, 0])
            P[i, 1] = L[i, 1]
    return np.concatenate([P, side * L[:, 4:5]], 1), lift


# The lying cow's legs, where they are on the ground (x, y, z; the hind legs' first stations follow the
# trunk): the stations they are made of, their path, which way the fore-and-aft radius points (one way
# for all, or station by station), how the ends are closed, and what thins that radius (muscle lying
# slack, a leg pressed on the ground).
def lying_legs(pose):
    def top(L, side, ids):
        return [pose.rigid(np.array([L[i, 0], L[i, 1], side * L[i, 4]])) for i in ids]
    up, fw = (0, 1, 0), (1, 0, 0)
    out = []
    # +Z foreleg: folded under the brisket, the forearm out along the ground to the knee, the cannon doubled
    # back beneath it, the hoof by the elbow
    out.append(("fleg", FLEG, FLEG_V, 1, list(range(2, 13)),
                [(0.56, 0.150, 0.165), (0.68, 0.125, 0.225), (0.80, 0.108, 0.258), (0.90, 0.098, 0.270), (0.975, 0.078, 0.272),
                 (0.945, 0.042, 0.250), (0.86, 0.038, 0.222), (0.775, 0.045, 0.200), (0.725, 0.043, 0.190), (0.695, 0.050, 0.182), (0.645, 0.055, 0.172)],
                up, "sole", [0.62, 0.78, 0.92, 1, 1, 1, 1, 1, 1, 0.9, 0.85], None))
    # -Z foreleg: folded likewise, its knee further forward
    out.append(("fleg", FLEG, FLEG_V, -1, list(range(2, 13)),
                [(0.58, 0.150, -0.190), (0.72, 0.125, -0.250), (0.85, 0.108, -0.285), (0.96, 0.098, -0.300), (1.04, 0.078, -0.305),
                 (1.01, 0.042, -0.285), (0.925, 0.038, -0.260), (0.84, 0.045, -0.238), (0.79, 0.043, -0.226), (0.76, 0.050, -0.218), (0.71, 0.055, -0.205)],
                up, "sole", [0.62, 0.78, 0.92, 1, 1, 1, 1, 1, 1, 0.9, 0.85], None))
    # +Z hind leg (the upper one): the thigh a round mass on the flank, stifle forward against the belly, the
    # shank back along the ground to the hock, the cannon forward again beside it
    out.append(("hleg", HLEG, HLEG_V, 1, list(range(13)),
                top(HLEG, 1, (0,)) + [(-0.570, 0.450, 0.150), (-0.470, 0.300, 0.235), (-0.560, 0.200, 0.300), (-0.660, 0.130, 0.345), (-0.740, 0.090, 0.375),
                                        (-0.800, 0.068, 0.395), (-0.750, 0.050, 0.422), (-0.630, 0.042, 0.442), (-0.500, 0.050, 0.462),
                                        (-0.450, 0.043, 0.467), (-0.420, 0.052, 0.471), (-0.365, 0.058, 0.476)],
                [fw, fw, (0.9, 0.45, 0)] + [up] * 10, "sole", [0.72, 0.74, 0.62, 0.75, 0.95, 1, 1, 1, 1, 1, 1, 0.9, 0.85],
                [0.45, 1.35, 1.5, 1.25, 1.1, 1, 1, 1, 1, 1, 1, 1, 1]))
    # -Z hind leg (under the body): its thigh fills in under the rump, its cannon and hoof show from under the udder
    out.append(("hleg", HLEG, HLEG_V, -1, [0, 1, 2],
                top(HLEG, -1, (0, 1)) + [(-0.56, 0.10, -0.10)], fw, "end", [0.9, 0.9, 0.8], None))
    out.append(("hleg", HLEG, HLEG_V, -1, [6, 7, 8, 9, 10, 11, 12],
                [(-0.56, 0.062, 0.16), (-0.50, 0.048, 0.20), (-0.42, 0.042, 0.25), (-0.33, 0.050, 0.30), (-0.285, 0.043, 0.32), (-0.26, 0.052, 0.335), (-0.215, 0.058, 0.36)],
                up, "start", None, None))
    return out


def build(name, far=False):
    pose = Pose(name)
    spec = pose.spec
    m = Mesh()
    C = 6 if far else 20
    # --- trunk, neck, head: one skin
    rows = FAR_ROWS if far else NEAR_ROWS
    theta = -math.pi + 2 * math.pi * np.arange(C) / C
    rpar = RINGS[rows] if far else ring_at(rows)
    P = sculpt(ring_points(rpar, theta))
    P = pose.skin(P, rpar[:, None, 8:11])
    if pose.lying:
        P[..., 1] = np.maximum(P[..., 1], 0.0)
    skinP, skinN = m.grid(P, "body", np.arange(C + 1) / C, np.interp(rows, np.arange(NR), RING_U), swap=True)
    root = np.array([1.0, 1.0, 0.7, 0.25] + [0.0] * (NS - 3))   # how far a leg's stations take the trunk's normals

    # --- legs
    Cl = 4 if far else 8
    ul = np.arange(Cl + 1) / Cl
    if pose.lying:
        for key, L, LV, side, ids, pts, ref, cap, thin, wide in lying_legs(pose):
            if far and not (cap == "sole" and (key == "fleg" or side > 0)):
                continue   # from far off: the forelegs and the upper hind leg
            thin = np.ones(len(ids)) if thin is None else np.asarray(thin, float)
            wide = np.ones(len(ids)) if wide is None else np.asarray(wide, float)
            refs = None
            if isinstance(ref, list):
                refs, ref = ref, ref[0]
            if far:
                keep = [0, ids.index(6)] if key == "fleg" else [0, ids.index(6), len(ids) - 1]   # a folded foreleg: its forearm
                ids, pts, thin, wide = [ids[i] for i in keep], [pts[i] for i in keep], thin[keep], wide[keep]
                refs = None if refs is None else [refs[i] for i in keep]
            T = tube_points(pts, L[ids, 2] * thin, L[ids, 3] * wide, Cl, ref=ref, out=(0, 0, side), refs=refs,
                            notch=() if far else [i for i, s in enumerate(ids) if s >= 11])
            v = list(LV[ids])
            bw = list(root[ids] * (np.array([1.0, 0.75] + [0.45] * (len(ids) - 2)) if key == "hleg" and side > 0 else 1.0))   # the upper thigh grows out of the flank, then stands clear of it
            pts = np.asarray(pts, float)

            def dome(ring, c, d):   # a rounded end: the ring drawn in, then a point
                return [c + 0.6 * d + 0.62 * (ring - c), np.repeat((c + d)[None, :], Cl, 0)]
            if cap == "start" and not far:
                T = np.concatenate([np.array(dome(T[0], pts[0], 0.055 * unit(pts[0] - pts[1]))[::-1]), T])
                v, bw = [v[0]] * 2 + v, [0.0] * 2 + bw
            if cap == "end" and not far:
                T = np.concatenate([T, np.array(dome(T[-1], pts[-1], 0.06 * unit(pts[-1] - pts[-2])))])
                v, bw = v + [v[-1]] * 2, bw + [0.0] * 2
            if cap in ("start", "sole") and not far:
                T = np.concatenate([T, np.repeat(pts[-1][None, None, :], Cl, 1)])
                v, bw = v + [1.0], bw + [0.0]
            T[..., 1] = np.maximum(T[..., 1], 0.0)
            m.grid(T, key, ul, v, blend=None if far else (bw, skinP, skinN))
    else:
        for (key, L, LV, J), side, turn in zip((("fleg", FLEG, FLEG_V, FJOINT),) * 2 + (("hleg", HLEG, HLEG_V, HJOINT),) * 2, (1, -1, 1, -1), spec["legs"]):
            pts, lift = stand_leg(L, J, side, turn)
            ids = [0, 6, 12] if far else list(range(NS))
            T = tube_points(pts[ids], L[ids, 2], L[ids, 3], Cl, out=(0, 0, side), flat_end=not lift, notch=() if far else (11, 12))
            v = list(LV[ids])
            if not far:  # the sole
                T = np.concatenate([T, np.repeat(pts[-1][None, None, :], Cl, 1)])
                v = v + [1.0]
            m.grid(T, key, ul, v, blend=None if far else (root[:len(T)], skinP, skinN))
    if far:
        return finish(m, pose)

    # --- tail
    if pose.lying:
        t0 = [pose.rigid(np.array([TAIL[i, 0], TAIL[i, 1], 0.0])) for i in (0, 1, 2)]
        tp = t0 + [(-1.00, 0.22, -0.10), (-1.04, 0.05, -0.02), (-1.01, 0.035, 0.12), (-0.94, 0.05, 0.24), (-0.87, 0.045, 0.33), (-0.81, 0.03, 0.40)]
    else:
        sway = spec.get("tail", 0.0)
        tp = [(x, y, sway * smoothstep(1.3, 0.4, y) + 0.3 * sway * math.sin((1.3 - y) * 4)) for x, y, _ in TAIL]
        tp = [(x - 0.25 * abs(z), y, z) for x, y, z in tp]
    T = tube_points(tp, TAIL[:, 2], TAIL[:, 2], 5, ref=(0, 0, 1), out=(1, 0, 0))
    T[-1] = np.asarray(tp[-1], float)
    T[..., 1] = np.maximum(T[..., 1], 0.0)
    m.grid(T, "tail", np.arange(6) / 5, TAIL_V)

    # --- udder and teats
    uc, ur = UDDER
    el = np.radians([38, 10, -20, -50, -76, -90])
    az = 2 * math.pi * np.arange(8) / 8
    U = np.array([[uc + ur * np.array([math.cos(e) * math.cos(a), math.sin(e), math.cos(e) * math.sin(a)]) for a in az] for e in el])
    U[..., 0] += 0.05 * np.clip((U[..., 1] - uc[1]) / ur[1], -1, 1)  # hung from the belly forward, full behind
    U = pose.rigid(U)
    if pose.lying:
        U[..., 2] += 0.06
        U[..., 1] = np.maximum(U[..., 1], 0.0)
    m.grid(U, "udder", np.arange(9) / 8, np.linspace(0, 1, len(el)))
    for tx in (-0.385, -0.555):
        for tz in (-0.062, 0.062):
            ty = uc[1] - ur[1] * math.sqrt(max(0.0, 1 - ((tx - uc[0]) / ur[0]) ** 2 - (tz / ur[2]) ** 2)) + 0.012
            tp = pose.rigid(np.array([(tx, ty, tz), (tx, ty - 0.038, tz * 1.04), (tx, ty - 0.066, tz * 1.06)]))
            if pose.lying:
                tp[:, 2] += 0.06
                d = unit(tp[0] - np.array([uc[0], 0.25, 0.0]))  # they point out sideways, lying
                tp = np.array([tp[0], tp[0] + d * 0.038, tp[0] + d * 0.066])
            T = tube_points(tp, [0.017, 0.015, 0.0], [0.017, 0.015, 0.0], 4, ref=(1, 0, 0), out=(0, 0, 1))
            T[..., 1] = np.maximum(T[..., 1], 0.0)
            m.grid(T, "teat", np.arange(5) / 4, [0.0, 0.6, 1.0])

    # --- ears and horns (in the head's frame, then with the head)
    fwd, upw = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    for s in (1, -1):
        droop = -0.58 if (s > 0) == (name != "cow_3") else -0.42
        root = head_pt(0.052, -0.094, s * 0.108)
        ax = unit(np.array([-0.42, droop, s * 1.0]))   # out, a little down and back
        wd = unit(np.cross(ax, np.cross(0.60 * upw - 0.40 * np.array([HA[0], HA[1], 0.0]), ax)))   # the ear's width: up the head, the cup opening forward and down
        back = unit(np.cross(wd, ax)) * s
        if np.dot(back, fwd) > 0:
            back = -back
        tt = np.array([0.0, 0.22, 0.55, 0.85, 1.0])
        hw = np.array([0.030, 0.060, 0.066, 0.044, 0.012])
        cup = np.array([0.046, 0.056, 0.042, 0.018, 0.004])   # rolled to a tube at the root, opening to a shallow spoon
        kk = np.array([-1.0, -0.6, 0.0, 0.6, 1.0])
        for sheet, key in ((0, "ear_out"), (1, "ear_in")):
            # the back of the ear wraps a thick rolled edge; the inside sits a little within it
            G = np.array([[root + ax * (0.235 * t - 0.012 * abs(k) * (1 - t)) + wd * k * w * (1.15 if sheet == 0 else 1.06)
                           + back * ((c if sheet == 0 else c - 0.012 * (1 - 0.5 * t)) * (1 - abs(k) ** 2.2) + 0.016 * t * t - (0.0 if sheet == 0 else 0.004 * k * k))
                           for k in kk] for t, w, c in zip(tt, hw, cup)])
            G = pose.head(G)
            m.grid(G, key, (kk + 1) / 2, tt, wrap=False, swap=True, facing=pose.head(root + back) - pose.head(root) if sheet == 0 else pose.head(root - back) - pose.head(root))
        # horns: out from the poll, then curving forward and up to a dark point; thick and rough at the base
        hp = np.array([head_pt(d, n, s * z) for d, n, z in ((0.014, -0.044, 0.070), (0.010, -0.036, 0.104), (0.008, -0.022, 0.152),
                                                            (0.012, 0.006, 0.192), (0.018, 0.046, 0.214), (0.020, 0.088, 0.216))])
        hr = [0.031, 0.026, 0.022, 0.017, 0.010, 0.0]
        T = pose.head(tube_points(hp, hr, hr, 5, ref=(1, 0, 0), out=(0, 1, 0)))
        m.grid(T, "horn", np.arange(6) / 5, [0.0, 0.16, 0.40, 0.62, 0.84, 1.0])

    # --- collar and bell
    Cc = 8
    th = -math.pi + 2 * math.pi * np.arange(Cc) / Cc

    def neck_ring(sr, grow):
        i0 = int(math.floor(sr))
        f = sr - i0
        par = RINGS[i0] * (1 - f) + RINGS[i0 + 1] * f
        p = ring_points(par, th)
        c = p.mean(0)
        p = c + (p - c) * (1 + grow / np.maximum(np.linalg.norm(p - c, axis=1, keepdims=True), 1e-6))
        return pose.skin(p, cw)
    s0, s1 = 14.05, 14.36
    cw = RINGS[14, 8:11] * 0.8 + RINGS[15, 8:11] * 0.2   # the collar moves as one piece
    band = np.array([neck_ring(s0, 0.002), neck_ring(s0, 0.016), neck_ring(s1, 0.016), neck_ring(s1, 0.002)])
    if pose.lying:
        band[..., 1] = np.maximum(band[..., 1], 0.0)
    m.grid(band, "collar", np.arange(Cc + 1) / Cc * 1.0, [0.0, 0.16, 0.84, 1.0])
    hang = (band[1, 0] + band[2, 0]) / 2   # under the neck
    prof = [(0.010, 0.0, 0.0), (0.016, -0.022, 0.12), (0.040, -0.040, 0.3), (0.053, -0.112, 0.74),
            (0.044, -0.104, 0.86), (0.0, -0.085, 1.0)]
    lean = np.array([0.0, 0.0, 0.0])
    if pose.lying:
        lean = np.array([0.5, 0.0, 0.35])   # resting against the brisket
    B = np.array([[hang + np.array([r * math.cos(a), y, r * math.sin(a)]) + lean * (-y) for a in 2 * math.pi * np.arange(6) / 6] for r, y, _ in prof])
    B[..., 1] = np.maximum(B[..., 1], 0.0)
    m.grid(B, "bell", np.arange(7) / 6, [p[2] for p in prof])
    return finish(m, pose)


def finish(m, pose):
    lo = min(v[1] for v in m.verts)
    m.verts = [(v[0], v[1] - lo, v[2]) for v in m.verts]
    return m


MODELS = ["cow_0", "cow_1", "cow_2", "cow_3"]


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
        for name, budget in ((base, BUDGET), (base + "_far", FAR_BUDGET)):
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
            ok(len(idx) <= budget, "triangles %d <= %d" % (len(idx), budget))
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
            ok(pos[:, 0].max() > 0.9 and abs(pos[:, 0].max()) > abs(pos[:, 0].min()) - 0.2, "head towards +X")
            if size is None:
                size = pos.max(0) - pos.min(0)
            else:
                ok(np.abs((pos.max(0) - pos.min(0)) / size - 1).max() < 0.3, "far twin: size")
            print("%-10s tris %4d  verts %4d  min %s  max %s" % (name, len(idx), len(pos), pos.min(0).round(2).tolist(), pos.max(0).round(2).tolist()))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def _bb():
    sys.path.insert(0, os.path.join(HERE, "..", "buildings"))
    import build_buildings as bb
    return bb


def load_cow(bb, name, x=0.0, y=0.0, yaw=0.0):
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


def render(names):
    import bpy
    bb = _bb()
    quick = bool(os.environ.get("QUICK"))
    smp = 16 if quick else 64
    for name in names:
        bp.reset_scene()
        load_cow(bb, name)
        sc = pasture(bb, (640, 480) if quick else (960, 720), smp)
        bb.camera(sc, (0.25, 0, 0.72), -62, 9, 6.6, lens=50)
        sc.render.filepath = os.path.join(PREV, name + ".png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
    if os.environ.get("VIEWS"):  # side, front and from above, for checking the shapes
        for name in names:
            for tag, az, el, dist, tg in (("side", -90, 3, 5.0, None), ("front", -8, 6, 5.0, None), ("rear", 172, 6, 5.0, None),
                                          ("top", -90, 70, 6.5, None), ("head", -40, 8, 2.6, 1), ("headside", -90, 4, 2.6, 1),
                                          ("headfront", -5, 10, 2.6, 1), ("back34", 125, 15, 4.5, None), ("side2", 90, 8, 5.0, None), ("rear34", -140, 14, 4.2, None), ("front34", -40, 12, 4.5, None)):
                if os.environ.get("VIEWTAGS") and tag not in os.environ["VIEWTAGS"].split(","):
                    continue
                bp.reset_scene()
                obs = load_cow(bb, name)
                sc = pasture(bb, (640, 480), 12)
                tgt = (0.25, 0, 0.72)
                if tg:  # the head: the furthest point forward
                    from mathutils import Vector
                    vs = [obs[0].matrix_world @ v.co for v in obs[0].data.vertices]
                    hx = max(v.x for v in vs)
                    near = [v for v in vs if v.x > hx - 0.35]
                    tgt = tuple(sum((Vector(v) for v in near), Vector()) / len(near))
                bb.camera(sc, tgt, az, el, dist, lens=50)
                sc.render.filepath = os.path.join(os.environ["VIEWS"], "%s_%s.png" % (name, tag))
                bpy.ops.render.render(write_still=True)
    if len(names) == len(MODELS) or os.environ.get("LINEUP"):
        place = [("cow_0", 0.0, 0.0, 12), ("cow_1", 3.1, 0.5, -14), ("cow_2", 6.3, -0.2, 8), ("cow_3", 9.6, 0.4, -6)]
        bp.reset_scene()
        for n, x, y, yaw in place:
            load_cow(bb, n, x, y, yaw)
        sc = pasture(bb, (1200, 380) if quick else (2400, 760), smp)
        bb.camera(sc, (5.0, 0, 0.75), -90 + 6, 6, 30, lens=85)
        sc.render.filepath = os.path.join(PREV, "cattle_lineup.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
        bp.reset_scene()
        load_cow(bb, "cow_1")
        load_cow(bb, "cow_2", -1.2, 3.4, 20)
        sc = pasture(bb, (640, 480) if quick else (1280, 960), smp)
        bb.camera(sc, (0.85, 0, 1.0), -38, 7, 4.3, lens=50)
        sc.render.filepath = os.path.join(PREV, "cattle_close.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
        bp.reset_scene()
        for n, x, y, yaw in place:
            load_cow(bb, n + "_far", x, y, yaw)
        sc = pasture(bb, (1200, 380), 24)
        bb.camera(sc, (5.0, 0, 0.75), -90 + 6, 6, 30, lens=85)
        sc.render.filepath = os.path.join(PREV, "cattle_far.png")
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
                n, lim = len(m.tris), FAR_BUDGET if far else BUDGET
                assert n <= lim, "%s: %d triangles, over the budget of %d" % (name, n, lim)
                bp.export_model(name + ("_far" if far else ""), ATLAS, m)
    if "previews" in steps:
        render(names)
    if "check" in steps and not check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
