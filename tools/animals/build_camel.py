# build_camel.py - builds the Dunes biome's caravan camels and their texture atlas: dromedaries of the
# Sahara, sandy beige with darker, woollier hair on the hump, the throat, the shoulders and the tops of
# the legs; a long neck hung in a U from low on the chest, a small head with heavy lids, slit nostrils
# and a split, drooping upper lip; very long thin legs under a tucked-up flank, broad two-toed pads,
# grey calluses on the knees, elbows, stifles and hocks and the pedestal under the chest; a thin tail.
# All wear a rope halter; the walking ones carry a striped woven blanket, a wooden pack saddle (two
# crossed bows before and behind the hump, a rail each side), a pair of woven bags and a bedroll.
#
#     camel_0   walking loaded, the pace (both legs of one side forward together), head low and forward
#     camel_1   walking loaded, the other phase of the pace
#     camel_2   standing unloaded, head up
#     camel_3   couched: legs folded under, resting on the chest pad, head up, unloaded
#     camel_N_far   the stand-in seen from far off: the same shapes and atlas in <= 140 triangles
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/animals/build_camel.py              # textures + models + previews + check
#     python3 -I tools/animals/build_camel.py textures     # only the atlas
#     python3 -I tools/animals/build_camel.py models       # only the .glb files
#     python3 -I tools/animals/build_camel.py previews     # only the preview renders
#     python3 -I tools/animals/build_camel.py camel_3 ...  # any step, only for these models
#     python3 -I tools/animals/build_camel.py check        # verify the written files
#
# Output (relative to the repo root):
#     game/assets/models/camel_{0..3}.glb, camel_{0..3}_far.glb
#     game/assets/plants/textures/camel_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/camel_{0..3}.png, camel_lineup.png, camel_close.png, camel_far.png
#
# The camels use the textured plants' pipeline (tools/plants/build_plants.py has the conventions), as
# the cattle do (build_cattle.py): Y up, metres, origin on the ground under the middle of the trunk, the
# head towards +X; one mesh / one primitive per .glb with POSITION, NORMAL (smooth), TEXCOORD_0,
# material "plant:camel", no images embedded; DirectX normal map; baseColorFactor = the mean linear
# colour of the atlas's opaque texels.
#
# How a camel is made: the trunk (with its hump), neck and head are one skin lofted through rings, each
# ring drawn in the side view by its point on the back line and its point on the belly line, its half
# width and how square it is. The neck and head rings turn about three joints (neck base, the bottom of
# the U, the throat) to pose the head; the legs and tail are tubes through their joints; the couched
# camel's trunk sinks onto its pedestal and its legs are laid folded on the ground. The coat is painted
# once, on the camel standing at rest (every texel knows where on that camel it lies), so all poses
# share the atlas. Size: 1.85 m at the withers, 2.12 m at the top of the hump, 1.4 m from the point of
# the shoulder to the buttock, the chest 0.69 m deep, the barrel 0.64 m across, the head 0.53 m. The
# shoulders and thighs are the tops of the leg tubes lying on the trunk: their normals lean to the
# trunk's and their coat is painted as the trunk's, so no seam shows.
# Budget: 2400 triangles a camel, 140 a far twin. Everything is procedural with fixed seeds.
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
ATLAS = "camel"
S = 1024
BUDGET, FAR_BUDGET = 2400, 140
INSET = 1.5  # texels kept clear of a region's edge
XOFF = 0.09  # the camel is drawn with its trunk from -0.80 to 0.62; this puts the middle of it over the origin

# The atlas's regions, in pixels (x0, y0, x1, y1).
REG = {
    "body": (2, 2, 1022, 520),        # trunk, neck and head: u from the tail to the muzzle, v round (belly, back, belly)
    "fleg": (2, 528, 150, 1022),      # a foreleg: u round (the inside of the leg on the left), v down to the pad
    "hleg": (158, 528, 318, 1022),    # a hind leg, likewise
    "tail": (326, 528, 370, 1022),    # the tail, the tuft at the bottom
    "blanket": (378, 528, 700, 770),  # the woven blanket: u along the camel, v from hem to hem
    "bag": (708, 528, 1022, 700),     # a saddlebag: u round it, v down
    "roll": (708, 708, 1022, 860),    # the bedroll: u round, v along
    "wood": (378, 778, 470, 1022),    # the saddle's bows and rails: v along the stick
    "rope": (478, 778, 700, 812),     # halter, lead and girth: u along the rope
    "ear_out": (478, 820, 584, 920),  # the back of an ear, root on the left
    "ear_in": (592, 820, 698, 920),   # its inside
}

BASE = rgb(192, 156, 108)   # the coat: sand
WOOL = rgb(134, 98, 62)     # the longer hair of the hump, throat, shoulders
PALE = rgb(226, 206, 172)   # belly, inside of the legs, shanks
CALLUS = rgb(126, 108, 88)
SKIN = rgb(96, 78, 64)      # lips and nostrils
PAD = rgb(120, 100, 78)
DUST = rgb(206, 170, 120)
INDIGO, RED, OCHRE, CREAM = rgb(44, 54, 92), rgb(142, 52, 40), rgb(188, 136, 58), rgb(206, 192, 160)


def mix(a, b, t):
    a, b, t = np.asarray(a, np.float32), np.asarray(b, np.float32), np.asarray(t, np.float32)
    if (a.shape[-1:] == (3,) or b.shape[-1:] == (3,)) and t.ndim >= 1:
        t = t[..., None]
    return a + (b - a) * t


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


# ----------------------------------------------------------------------------------------------
# the camel standing at rest: rings of the trunk-neck-head skin, joints, legs
# ----------------------------------------------------------------------------------------------
# The head hangs from the poll: its own frame is d along the face (poll to muzzle) and n square to it,
# towards the forehead.
POLL = np.array([1.235, 1.955])
FACE = math.radians(-7)
HA = np.array([math.cos(FACE), math.sin(FACE)])
HN = np.array([-HA[1], HA[0]])


HS = 1.10  # the head's size on the rings' and features' own measures (which make a head 0.53 m long)


def head_xy(d, n):
    return POLL + (HA * d + HN * n) * HS


def head_pt(d, n, z):
    p = head_xy(d, n)
    return np.array([p[0], p[1], z * HS])


def _rings():
    # Tx, Ty, Bx, By (back line and belly line), half width, where the widest part is (0 top .. 1
    # bottom), squareness above and below it (2 = an ellipse), weights of the three neck joints
    R = [
        (-0.800, 1.400, -0.800, 1.400, 0.0, 0.5, 2.0, 2.0, 0, 0, 0),     # 0  the rear, drawn to a point
        (-0.792, 1.505, -0.785, 1.275, 0.105, 0.40, 2.1, 1.9, 0, 0, 0),  # 1  buttocks
        (-0.745, 1.605, -0.730, 1.240, 0.170, 0.38, 2.0, 1.8, 0, 0, 0),  # 2  tailhead
        (-0.620, 1.705, -0.610, 1.285, 0.225, 0.36, 1.8, 1.8, 0, 0, 0),  # 3  croup
        (-0.470, 1.775, -0.470, 1.335, 0.262, 0.40, 1.7, 1.9, 0, 0, 0),  # 4  hips, the tucked-up flank
        (-0.330, 1.835, -0.330, 1.325, 0.300, 0.52, 1.6, 2.0, 0, 0, 0),  # 5  loin; the hump begins
        (-0.200, 1.985, -0.200, 1.285, 0.324, 0.60, 1.42, 2.1, 0, 0, 0),  # 6
        (-0.080, 2.090, -0.080, 1.245, 0.338, 0.64, 1.36, 2.1, 0, 0, 0),  # 7
        (0.020, 2.118, 0.020, 1.215, 0.342, 0.66, 1.34, 2.1, 0, 0, 0),   # 8  the top of the hump
        (0.130, 2.092, 0.130, 1.195, 0.338, 0.64, 1.36, 2.1, 0, 0, 0),   # 9
        (0.250, 1.975, 0.250, 1.175, 0.316, 0.60, 1.45, 2.0, 0, 0, 0),   # 10
        (0.370, 1.868, 0.370, 1.160, 0.280, 0.52, 1.6, 1.9, 0, 0, 0),    # 11 withers
        (0.480, 1.835, 0.485, 1.160, 0.238, 0.50, 1.7, 1.8, 0, 0, 0),    # 12 shoulders, the pedestal under them
        (0.570, 1.775, 0.595, 1.180, 0.202, 0.52, 1.8, 1.7, 0.1, 0, 0),  # 13 the front of the chest
        (0.660, 1.685, 0.705, 1.170, 0.162, 0.55, 1.9, 1.7, 0.4, 0, 0),  # 14 the neck leaves the chest low
        (0.780, 1.575, 0.830, 1.155, 0.132, 0.55, 2.0, 1.8, 0.75, 0, 0),  # 15
        (0.890, 1.512, 0.955, 1.180, 0.114, 0.52, 2.0, 1.9, 1, 0.2, 0),  # 16 the bottom of the U
        (0.985, 1.500, 1.075, 1.245, 0.102, 0.50, 2.0, 1.9, 1, 0.6, 0),  # 17
        (1.060, 1.540, 1.180, 1.345, 0.094, 0.50, 2.0, 1.9, 1, 0.9, 0),  # 18
        (1.115, 1.612, 1.248, 1.455, 0.088, 0.50, 2.0, 1.9, 1, 1, 0.1),  # 19
        (1.155, 1.705, 1.292, 1.560, 0.084, 0.50, 2.0, 1.9, 1, 1, 0.3),  # 20
        (1.185, 1.800, 1.320, 1.655, 0.082, 0.48, 2.0, 1.9, 1, 1, 0.6),  # 21
        (1.208, 1.892, 1.338, 1.722, 0.082, 0.45, 2.1, 1.9, 1, 1, 0.85),  # 22 throat latch
    ]
    # the head: dT, top, dB, bottom, half width, widest, squareness
    H = [
        (0.000, 0.000, 0.120, -0.200, 0.080, 0.36, 2.2, 1.9, 1),    # 23 poll, the angle of the jaw
        (0.065, 0.030, 0.150, -0.214, 0.096, 0.30, 2.3, 1.8, 1),    # 24 the dome of the skull
        (0.140, 0.036, 0.190, -0.206, 0.103, 0.30, 2.4, 1.8, 1),    # 25 eyes, under their brows
        (0.215, 0.010, 0.245, -0.182, 0.082, 0.40, 2.2, 1.9, 1),    # 26 face
        (0.295, -0.012, 0.310, -0.160, 0.066, 0.45, 2.2, 2.0, 1),   # 27
        (0.375, -0.022, 0.380, -0.150, 0.060, 0.46, 2.3, 2.1, 1),   # 28
        (0.450, -0.024, 0.440, -0.156, 0.063, 0.44, 2.4, 2.2, 1),   # 29 nostrils, the lips
        (0.510, -0.044, 0.482, -0.160, 0.056, 0.46, 2.4, 2.3, 1),   # 30 the upper lip overhangs
        (0.540, -0.100, 0.540, -0.100, 0.0, 0.5, 2.0, 2.0, 1),      # 31 the lip, drawn to a point
    ]
    for (dt, t, db, b, w, h, eu, el, w3) in H:
        T, B = head_xy(dt, t), head_xy(db, b)
        R.append((T[0], T[1], B[0], B[1], w * HS, h, eu, el, 1, 1, w3))
    return np.array(R, float)


RINGS = _rings()
NR = len(RINGS)
HEAD0 = 23  # the first ring of the head
# The joints of the neck: pivots in the side view.
JOINTS = [np.array([0.64, 1.42]), np.array([1.00, 1.37]), np.array([1.26, 1.80])]


def _ring_u():
    """Where each ring lies across the body region: by the skin's length, the head given more room."""
    c = (RINGS[:, 0:2] + RINGS[:, 2:4]) / 2
    seg = np.linalg.norm(np.diff(c, axis=0), axis=1)
    seg[-2:] = 0.06   # the front of the muzzle, for the nostrils and lips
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


EYE = (0.150, -0.036)  # in the head's frame
# Bones under the skin: (x, y, |z|), radius, push (x, y, outwards).
BUMPS = [((0.43, 1.17, 0.0), 0.10, (0.0, -0.040, 0.0)),        # the pedestal: the callus under the chest
         ((-0.47, 1.70, 0.20), 0.09, (0.0, 0.010, 0.022)),     # hips
         ((-0.34, 1.56, 0.27), 0.12, (0.0, 0.0, -0.028)),      # the hollow of the flank
         ((0.57, 1.42, 0.17), 0.11, (0.020, 0.0, 0.024)),      # point of the shoulder
         ((1.30, 1.70, 0.0), 0.09, (0.012, -0.022, 0.0))]      # the wool of the throat
_e = POLL + (HA * EYE[0] + HN * EYE[1]) * HS
BUMPS.append(((_e[0], _e[1], 0.100 * HS), 0.045, (0.0, 0.004, 0.012)))   # the eyes stand out under the brow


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
    (0.440, 1.62, 0.150, 0.050, 0.100),   # 0 shoulder blade
    (0.440, 1.40, 0.150, 0.066, 0.138),   # 1 upper arm
    (0.415, 1.21, 0.112, 0.070, 0.160),   # 2 elbow
    (0.405, 1.04, 0.080, 0.060, 0.164),   # 3 forearm
    (0.405, 0.80, 0.060, 0.049, 0.160),   # 4
    (0.412, 0.585, 0.066, 0.055, 0.158),  # 5 knee
    (0.405, 0.36, 0.043, 0.039, 0.156),   # 6 cannon
    (0.405, 0.145, 0.054, 0.049, 0.155),  # 7 fetlock
    (0.428, 0.080, 0.058, 0.062, 0.155),  # 8 pastern
    (0.455, 0.036, 0.088, 0.090, 0.155),  # 9 the pad
    (0.465, 0.00, 0.098, 0.098, 0.155),   # 10 sole
])
HLEG = np.array([
    (-0.520, 1.62, 0.165, 0.050, 0.120),  # 0 hip
    (-0.530, 1.42, 0.200, 0.070, 0.162),  # 1 thigh
    (-0.520, 1.25, 0.168, 0.074, 0.186),  # 2
    (-0.500, 1.10, 0.122, 0.066, 0.190),  # 3 stifle
    (-0.600, 0.88, 0.073, 0.054, 0.180),  # 4 gaskin
    (-0.705, 0.665, 0.066, 0.050, 0.172),  # 5 hock
    (-0.680, 0.40, 0.042, 0.037, 0.168),  # 6 cannon
    (-0.650, 0.145, 0.051, 0.046, 0.165),  # 7 fetlock
    (-0.625, 0.080, 0.054, 0.057, 0.165),  # 8 pastern
    (-0.598, 0.036, 0.080, 0.082, 0.165),  # 9 the pad
    (-0.588, 0.00, 0.090, 0.090, 0.165),  # 10 sole
])


def _leg_v(L):
    d = np.linalg.norm(np.diff(L[:, :2], axis=0), axis=1)
    d[-3:] *= 1.6  # room for the pad
    v = np.concatenate([[0], np.cumsum(d)])
    return v / v[-1]


FLEG_V, HLEG_V = _leg_v(FLEG), _leg_v(HLEG)
TAIL = np.array([  # x, y, radius
    (-0.775, 1.530, 0.030), (-0.835, 1.445, 0.024), (-0.866, 1.27, 0.017), (-0.870, 1.10, 0.014),
    (-0.868, 0.99, 0.021), (-0.866, 0.91, 0.0)])
TAIL_V = np.linspace(0, 1, len(TAIL))


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
class Paint:
    def __init__(self):
        self.col = np.zeros((S, S, 3), np.float32) + BASE
        self.hgt = np.zeros((S, S), np.float32)  # in texels
        self.rough = np.full((S, S), 0.86, np.float32)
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


def curls(rng, h, w):
    """Wool: tufts and curls, no grain."""
    return fbm(rng, h, w, 1.3, 9.0)


def coat(x, y):
    """The coat's ground colour on the standing camel, by where it is in the side view: darker and
    woollier on the shoulder and the tops of the legs, paler down the shanks."""
    c = mix(BASE, WOOL, 0.50 * np.exp(-(((x - 0.45) / 0.19) ** 2 + ((y - 1.40) / 0.25) ** 2)))
    c = mix(c, WOOL, 0.40 * np.exp(-(((x + 0.53) / 0.18) ** 2 + ((y - 1.36) / 0.24) ** 2)))
    c = mix(c, PALE, 0.30 * smoothstep(1.00, 0.45, y))
    return c


def wool_of(x, y):
    return np.clip(1.25 * np.exp(-(((x - 0.45) / 0.19) ** 2 + ((y - 1.40) / 0.25) ** 2))
                   + np.exp(-(((x + 0.53) / 0.18) ** 2 + ((y - 1.36) / 0.24) ** 2)), 0, 1)


def paint_body(pt, rng):
    sl, U, Vv = pt.region("body")
    h, w = U.shape
    fr = np.interp(U[0], RING_U, np.arange(NR))  # ring number of each column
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
    cu = curls(rng, h, w)
    edge = fbm(rng, h, w, 2.0, 3.0)   # ragged edges for the patches of wool

    col = coat(X, Y)
    trunk = smoothstep(0.75, 0.55, X)
    neck = smoothstep(13.0, 15.0, FR) * smoothstep(HEAD0 + 0.3, HEAD0 - 0.8, FR)
    hm = smoothstep(HEAD0 - 0.7, HEAD0 + 0.4, FR)
    col = mix(col, PALE, 0.50 * smoothstep(-0.25, -0.85, top) * trunk * smoothstep(1.5, 1.3, Y))     # belly
    col = mix(col, PALE, 0.22 * smoothstep(0.2, -0.6, top) * neck)                                   # the front of the neck
    # the wool: the hump, the throat, a thin crest down the neck, the poll
    hump = 0.8 * smoothstep(1.78, 2.04, Y + 0.05 * edge) * smoothstep(-0.46, -0.30, X) * smoothstep(0.50, 0.34, X)
    throat = smoothstep(18.6, 20.4, FR + 0.25 * edge) * smoothstep(HEAD0 + 0.6, HEAD0 - 0.4, FR) * smoothstep(-0.30, -0.80, top)
    crest = 0.55 * smoothstep(0.86, 0.98, top) * smoothstep(13.5, 15.5, FR) * smoothstep(HEAD0 + 1.6, HEAD0 + 0.6, FR)
    poll = 0.8 * smoothstep(0.55, 0.95, top) * smoothstep(HEAD0 - 1.2, HEAD0 - 0.2, FR) * smoothstep(HEAD0 + 2.0, HEAD0 + 1.0, FR)
    wool = np.clip(np.maximum.reduce([hump, throat, crest, poll]), 0, 1)
    col = mix(col, WOOL * 0.96, 0.85 * wool)
    woolly = np.clip(wool + 0.7 * wool_of(X, Y) * trunk, 0, 1)
    hgt = np.zeros((h, w), np.float32)
    rough = np.full((h, w), 0.86, np.float32)
    ao = np.ones((h, w), np.float32)
    # ribs and the hollow of the flank, faintly
    ribs = np.sin((X + 0.30 * (Y - 1.5)) * 2 * math.pi / 0.075) * smoothstep(-0.25, -0.10, X) * smoothstep(0.30, 0.16, X) \
        * smoothstep(1.30, 1.42, Y) * smoothstep(1.78, 1.62, Y)
    hgt += 0.45 * ribs
    col *= (1 + 0.012 * ribs)[..., None]
    fossa = np.exp(-(((X + 0.34) / 0.11) ** 2 + ((Y - 1.57) / 0.10) ** 2)) * side
    col *= (1 - 0.10 * fossa)[..., None]
    ao *= 1 - 0.2 * fossa
    # the folds where the thigh and the shoulder lie on the trunk
    fold = np.exp(-((X + 0.335) / 0.04) ** 2) * smoothstep(1.28, 1.40, Y) * smoothstep(1.72, 1.52, Y) \
        + 0.7 * np.exp(-((X - 0.29) / 0.045) ** 2) * smoothstep(1.20, 1.32, Y) * smoothstep(1.70, 1.50, Y)
    col *= (1 - 0.10 * fold * side)[..., None]
    ao *= 1 - 0.16 * fold * side
    under = smoothstep(-0.35, -0.95, top)
    ao *= 1 - 0.40 * under * trunk
    col *= (1 - 0.08 * under * trunk)[..., None]
    # the pedestal: grey, cracked callus under the chest
    crack = fbm(rng, h, w, 1.2, 10.0)
    ped = smoothstep(1.25, 0.75, np.sqrt(((X - 0.43) / 0.125) ** 2 + (Z / 0.085) ** 2)) * smoothstep(-0.55, -0.85, top) * smoothstep(13.5, 12.5, FR)
    col = mix(col, CALLUS * (1 + 0.12 * crack[..., None]), 0.92 * ped)
    rough = mix(rough, 0.92, ped)

    # the head
    d = ((X - POLL[0]) * HA[0] + (Y - POLL[1]) * HA[1]) / HS
    n = ((X - POLL[0]) * HN[0] + (Y - POLL[1]) * HN[1]) / HS
    Z = Z / HS
    col = mix(col, PALE, 0.30 * hm * smoothstep(0.24, 0.40, d))                                   # the muzzle is paler
    col = mix(col, BASE * 0.86, 0.35 * hm * smoothstep(0.05, 0.16, d) * smoothstep(-0.02, -0.10, n) * smoothstep(0.30, 0.20, d))  # cheeks
    # lips and nostrils: bare grey-brown skin round the mouth; the upper lip split down the middle
    lipskin = hm * smoothstep(0.455, 0.500, d) * smoothstep(-0.02, -0.07, n)
    wet = fbm(rng, h, w, 1.5, 12.0)
    col = mix(col, SKIN * (1 + 0.10 * wet[..., None]), 0.62 * lipskin)
    rough = mix(rough, 0.6, 0.6 * lipskin)
    mouth = hm * np.exp(-((n + 0.128 + 0.12 * np.maximum(d - 0.45, 0)) / 0.0045) ** 2) * smoothstep(0.335, 0.37, d) \
        * smoothstep(0.15, 0.55, side + (d > 0.50))
    col = mix(col, rgb(34, 24, 20), 0.9 * mouth)
    hgt -= 1.6 * mouth
    droop = hm * np.exp(-((n + 0.146) / 0.012) ** 2) * smoothstep(0.38, 0.47, d)   # the lower lip hangs, in shadow
    col *= (1 - 0.16 * droop)[..., None]
    split = hm * np.exp(-(Z / 0.0045) ** 2) * smoothstep(0.48, 0.51, d) * smoothstep(-0.138, -0.124, n) * smoothstep(-0.035, -0.06, n) * (top > 0)
    col = mix(col, rgb(30, 22, 18), 0.9 * split)
    hgt -= 2.0 * split
    # the nostrils: slanting slits
    nd, nz = d - 0.468, np.abs(Z) - 0.040
    sl_ = np.sqrt(((nd + 0.9 * nz) / 0.030) ** 2 + ((nz - 0.4 * nd) / 0.0075) ** 2)
    nostril = hm * smoothstep(1.15, 0.7, sl_) * (top > 0.1)
    col = mix(col, rgb(22, 16, 14), nostril)
    hgt -= 2.5 * nostril
    # the eyes: dark and wet under a heavy upper lid with long lashes, a strong brow over them
    ed, en = d - EYE[0], n - EYE[1]
    e = np.sqrt((ed / 0.027) ** 2 + (en / 0.017) ** 2) + 10 * (side < 0.30)
    socket = hm * smoothstep(2.3, 1.2, e)
    col *= (1 - 0.16 * socket)[..., None]
    rim = hm * smoothstep(1.35, 1.05, e)
    col = mix(col, rgb(44, 32, 26), rim)
    ball = hm * smoothstep(1.0, 0.82, e)
    col = mix(col, rgb(18, 12, 10), ball)
    glint = hm * np.exp(-(((ed + 0.005) / 0.004) ** 2 + ((en + 0.004) / 0.003) ** 2))
    col = mix(col, rgb(200, 205, 215), 0.7 * glint)
    rough = mix(rough, 0.14, ball)
    edge_ = en - (0.004 - 0.012 * (ed / 0.027) ** 2)   # the edge of the upper lid, a third of the way down the eye
    lid = hm * smoothstep(1.32, 1.12, e) * smoothstep(-0.002, 0.002, edge_)
    col = mix(col, coat(X, Y) * 0.78, lid)
    rough = mix(rough, 0.85, lid)
    lash = hm * smoothstep(1.3, 1.1, e) * np.exp(-(edge_ / 0.0026) ** 2)
    col = mix(col, rgb(26, 18, 14), 0.9 * lash)
    hgt += 3.0 * smoothstep(1.6, 0.3, e) * hm + 1.2 * lid
    brow = hm * np.exp(-((en - 0.036) / 0.012) ** 2) * smoothstep(0.05, 0.0, np.abs(ed) - 0.04) * (side > 0.30)
    hgt += 1.8 * brow
    col = mix(col, WOOL, 0.45 * brow)

    # hair: short and sleek, or woolly
    hairy = 1 - np.maximum.reduce([0.7 * lipskin, ball, ped])
    col *= (1 + ((0.022 * hs + 0.045 * mott) * (1 - woolly) + (0.10 * cu + 0.05 * mott) * woolly) * hairy)[..., None]
    hgt += (0.12 * hs * (1 - woolly) + 1.1 * cu * woolly) * hairy + 0.5 * crack * ped
    rough = mix(rough, 0.93, woolly * hairy)
    pt.put("body", col, hgt, rough, ao)


def paint_leg(pt, rng, key, L, LV):
    sl, U, Vv = pt.region(key)
    h, w = U.shape
    fore = key == "fleg"
    v = Vv[:, 0]
    y = np.interp(v, LV, L[:, 1])[:, None] + 0 * U
    x = np.interp(v, LV, L[:, 0])[:, None] + 0 * U
    front = np.cos((U - 0.5) * 2 * math.pi)        # 1 at the front of the leg, -1 behind
    inner = smoothstep(0.05, -0.75, np.sin((U - 0.5) * 2 * math.pi))  # 1 on the inside
    hs, mott = hair(rng, h, w, False)
    cu = curls(rng, h, w)
    crack = fbm(rng, h, w, 1.2, 8.0)
    col = coat(x, y)   # as the trunk, where the leg leaves it
    woolly = wool_of(x, y) * 0.7
    col = mix(col, PALE, 0.40 * inner * smoothstep(0.25, 0.6, y) * smoothstep(1.35, 1.1, y))
    rough = np.full((h, w), 0.86, np.float32)
    ao = 1 - 0.35 * inner * smoothstep(1.0, 1.35, y)
    col *= (1 + (0.022 * hs + 0.045 * mott) * (1 - woolly) + (0.10 * cu + 0.05 * mott) * woolly)[..., None]
    hgt = 0.12 * hs * (1 - woolly) + 1.1 * cu * woolly
    # the calluses: on the knee and the elbow, or on the stifle and the hock
    if fore:
        spots = [(0.585, 1.0, 0.062, 0.40), (1.195, -1.0, 0.055, 0.36)]
    else:
        spots = [(1.085, 1.0, 0.058, 0.36), (0.665, -1.0, 0.052, 0.38)]
    cal = np.zeros((h, w), np.float32)
    for cy, sgn, ry, wd in spots:
        cal = np.maximum(cal, smoothstep(1.2, 0.7, np.sqrt(((y - cy) / ry) ** 2 + ((1 - sgn * front) / wd) ** 2)))
    col = mix(col, CALLUS * (1 + 0.12 * crack[..., None]), 0.60 * cal)
    hgt = hgt * (1 - cal) + 0.6 * crack * cal
    rough = mix(rough, 0.93, cal)
    # dust up from the sand
    dn = fbm(rng, h, w, 2.0, 3.0)
    dust = np.clip(smoothstep(0.30, 0.05, y) * (0.40 + 0.25 * dn), 0, 0.6)
    col = mix(col, DUST * (1 + 0.06 * dn[..., None]), dust)
    # the foot: two toes on one broad leathery pad, a nail on each toe
    pad = smoothstep(0.024, 0.014, y + 0.003 * np.sin(U * 2 * math.pi * 7))
    col = mix(col, PAD * (1 + 0.10 * crack[..., None]), 0.9 * pad)
    rough = mix(rough, 0.9, pad)
    du = np.abs(U - 0.5)
    nail = smoothstep(1.15, 0.8, np.sqrt(((du - 0.062) / 0.036) ** 2 + ((y - 0.034) / 0.022) ** 2))
    col = mix(col, rgb(60, 48, 40), 0.9 * nail)
    rough = mix(rough, 0.5, nail)
    hgt += 1.2 * nail
    cleft = np.exp(-(du / 0.013) ** 2) * smoothstep(0.13, 0.07, y)   # the gap between the toes, in front
    cleft = np.maximum(cleft, 0.6 * np.exp(-(np.minimum(U, 1 - U) / 0.02) ** 2) * smoothstep(0.07, 0.03, y))  # and behind
    col = mix(col, rgb(40, 30, 24), 0.7 * cleft)
    hgt -= 2.5 * cleft
    pt.put(key, col, hgt, rough, ao)


def weave(rng, h, w, fine=1.0):
    """Woven wool: the over-and-under of the threads, and some unevenness of the dye."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.sin(xx * math.pi / (1.5 * fine)) * np.sin(yy * math.pi / (1.5 * fine))
    return t, fbm(rng, h, w, 2.0, 2.0)


def stripes(t, bands):
    """Colour along t (0..1) from bands (width, colour), repeated to fill."""
    tot = sum(b[0] for b in bands)
    edges = np.cumsum([0.0] + [b[0] / tot for b in bands])
    col = np.zeros(t.shape + (3,), np.float32)
    for i, (_, c) in enumerate(bands):
        m = (t >= edges[i]) & (t <= edges[i + 1] + 1e-6)
        col[m] = c
    return col


def paint_small(pt, rng):
    # tail: the coat down to a darker tuft
    sl, U, Vv = pt.region("tail")
    h, w = U.shape
    hs, mott = hair(rng, h, w, False)
    sw = smoothstep(0.50, 0.72, Vv)
    col = mix(coat(-0.8 + 0 * U, 1.3 + 0 * U) * 0.97, WOOL * 0.62, sw)
    col *= (1 + (0.06 + 0.10 * sw) * hs + 0.04 * mott)[..., None]
    pt.put("tail", col, (0.5 + 1.5 * sw) * hs, np.full((h, w), 0.88, np.float32), 1 - 0.2 * (1 - Vv))
    # ears: small and round, furred outside and in
    for key in ("ear_out", "ear_in"):
        sl, U, Vv = pt.region(key)
        h, w = U.shape
        hs, mott = hair(rng, h, w, True, 0.6)
        if key == "ear_out":
            col = mix(BASE * 0.95, WOOL, 0.25 + 0 * U)
        else:
            col = mix(PALE * 0.92, rgb(120, 88, 70), 0.7 * smoothstep(0.36, 0.05, np.abs(Vv - 0.5)) * smoothstep(0.8, 0.1, U))
        col *= (1 + 0.07 * hs + 0.04 * mott)[..., None]
        pt.put(key, col, 0.6 * hs, np.full((h, w), 0.88, np.float32), None if key == "ear_out" else 1 - 0.35 * smoothstep(0.6, 0.0, U))
    # the blanket: bands of indigo, red and ochre on cream, small lozenges in the broad bands, a fringe at each hem
    sl, U, Vv = pt.region("blanket")
    h, w = U.shape
    th, dye = weave(rng, h, w)
    bands = [(5, RED), (1, CREAM), (2, INDIGO), (1, OCHRE), (4, INDIGO), (1, OCHRE), (2, INDIGO), (1, CREAM), (5, RED), (1.5, CREAM),
             (3, OCHRE), (1.5, CREAM)]
    col = stripes((U * 2.0) % 1.0, bands)
    loz = (np.abs(((U * 2.0 * 26.5) % 1.0) - 0.5) + np.abs(((Vv * 14) % 1.0) - 0.5)) < 0.27
    broad = np.all(np.abs(col - RED) < 0.01, -1) & (np.abs(((U * 2.0) % 1.0 * 26.5) % 26.5 - 2.5) < 0.6)
    col[broad & loz] = CREAM
    fr_ = np.minimum(Vv, 1 - Vv)
    fringe = smoothstep(0.055, 0.045, fr_)
    tass = 0.5 + 0.5 * np.sin(U * w * math.pi / 2.2)
    col = mix(col, CREAM * (0.62 + 0.38 * tass[..., None]), fringe)
    col = mix(col, rgb(60, 44, 34), 0.5 * np.exp(-((fr_ - 0.06) / 0.008) ** 2))
    col = col * (1 + 0.07 * th + 0.06 * dye)[..., None]
    col = mix(col, DUST, 0.26 + 0.10 * smoothstep(0.3, 0.0, fr_))     # sun and dust have taken the brightness out of it
    pt.put("blanket", col, 0.5 * th + 1.2 * fringe * tass, np.full((h, w), 0.94, np.float32), 1 - 0.25 * smoothstep(0.12, 0.0, fr_))
    # a saddlebag: indigo with ochre and red bands, a flap over the top, a darker bottom
    sl, U, Vv = pt.region("bag")
    h, w = U.shape
    th, dye = weave(rng, h, w)
    bands = [(6, INDIGO), (1, OCHRE), (2.5, RED), (1, OCHRE), (5, INDIGO), (0.8, CREAM), (1.6, RED), (0.8, CREAM), (4, INDIGO)]
    col = stripes(np.clip((Vv - 0.02) / 0.96, 0, 1), bands)
    zig = np.abs(((U * 22) % 1.0) - 0.5) * 0.05
    zz = np.exp(-((Vv - 0.385 - zig) / 0.012) ** 2)
    col = mix(col, CREAM, 0.85 * zz)
    flap = np.exp(-((Vv - 0.22) / 0.006) ** 2)
    col = mix(col, rgb(30, 26, 30), 0.6 * flap)
    col = col * (1 + 0.07 * th + 0.06 * dye)[..., None]
    col = mix(col, DUST, 0.24 + 0.2 * smoothstep(0.75, 1.0, Vv))
    pt.put("bag", col, 0.5 * th - 1.5 * flap, np.full((h, w), 0.94, np.float32), 1 - 0.3 * smoothstep(0.7, 1.0, Vv))
    # the bedroll: a rolled rug, ochre and red, tied with two cords
    sl, U, Vv = pt.region("roll")
    h, w = U.shape
    th, dye = weave(rng, h, w)
    bands = [(3, OCHRE), (1, RED), (1, CREAM), (1, RED), (3, OCHRE), (2, INDIGO)]
    col = stripes((Vv * 2.0 + 0.5) % 1.0, bands)
    cord = np.exp(-((np.abs(Vv - 0.5) - 0.27) / 0.012) ** 2)
    lap = np.exp(-((U - 0.3) / 0.01) ** 2)   # the edge of the rug, where the roll ends
    col = col * (1 + 0.07 * th + 0.06 * dye)[..., None] * (1 - 0.35 * lap[..., None])
    col = mix(col, DUST, 0.26)
    col = mix(col, rgb(170, 150, 112), 0.9 * cord)
    pt.put("roll", col, 0.5 * th + 2.0 * cord - 2.0 * lap, np.full((h, w), 0.94, np.float32))
    # wood: old, grey-brown, grain along the stick, a rawhide lashing
    sl, U, Vv = pt.region("wood")
    h, w = U.shape
    g = fbm(rng, h, w, 1.4, 3.0, 1.0, 0.08)
    col = mix(rgb(116, 90, 62), rgb(84, 64, 46), 0.5 + 0.35 * g)
    lash = np.maximum(np.exp(-((Vv - 0.9) / 0.03) ** 2), np.exp(-((Vv - 0.1) / 0.03) ** 2))
    col = mix(col, rgb(168, 146, 110), 0.8 * lash * (0.7 + 0.3 * np.sin(Vv * h * 1.3)))
    pt.put("wood", col, 0.9 * g + 1.5 * lash, np.full((h, w), 0.8, np.float32))
    # rope: twisted palm fibre
    sl, U, Vv = pt.region("rope")
    h, w = U.shape
    tw = np.sin((U * w * 0.9 + Vv * h * 0.8))
    f = fbm(rng, h, w, 1.5, 6.0)
    col = mix(rgb(150, 124, 84), rgb(112, 88, 58), 0.5 + 0.3 * tw) * (1 + 0.06 * f[..., None])
    pt.put("rope", col, 1.3 * tw + 0.3 * f, np.full((h, w), 0.9, np.float32))


def build_textures():
    rng = np.random.default_rng(20266)
    pt = Paint()
    # what no region covers is plain coat, so the mean colour (the far tint) is a camel's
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


def tube_points(path, rf, rl, C, ref=(1, 0, 0), out=(0, 0, 1), flat_end=False, notch=()):
    """Rings round a path: radius rf along `ref` (made square to the path), rl across, towards `out` at
    a quarter turn. The angle runs from the back (-pi) by the inside to the front (0) and round the outside."""
    path = np.asarray(path, float)
    K = len(path)
    tan = np.zeros_like(path)
    tan[1:-1] = unit(unit(path[2:] - path[1:-1]) + unit(path[1:-1] - path[:-2]))
    tan[0], tan[-1] = unit(path[1] - path[0]), unit(path[-1] - path[-2])
    if flat_end is not False:
        tan[-1] = tan[-2] = (0, -1, 0) if flat_end is True else flat_end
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
        if i in notch:  # the cleft between the toes
            P[i, C // 2] = path[i] + 0.62 * (P[i, C // 2] - path[i])
    return P


# ----------------------------------------------------------------------------------------------
# poses
# ----------------------------------------------------------------------------------------------
# neck: (pitch, yaw) in degrees at the neck base, the bottom of the U and the throat. legs: swing of
# FL, FR, HL, HR in degrees (+ = foot forward; L is the +Z side). drop: how far the couched camel's
# trunk sinks, rear: how much further its hindquarters do. load: blanket, saddle, bags and bedroll.
POSES = {
    "camel_0": dict(neck=((-13, 0), (-17, 2), (27, 2)), legs=(12, -11, 11, -12), tail=0.03, load=True),
    "camel_1": dict(neck=((-11, 0), (-19, -3), (26, -3)), legs=(-11, 12, -12, 11), tail=-0.04, load=True),
    "camel_2": dict(neck=((2, 4), (0, 5), (-3, 8)), legs=(2, -2, -3, 3), tail=0.0),
    "camel_3": dict(neck=((34, -3), (12, -4), (-42, -6)), couched=True, drop=1.105, rear=0.085),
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
        self.couched = self.spec.get("couched", False)

    def trunk(self, P, restx):
        """The trunk's own move (the couched camel): down onto the pedestal, the hindquarters lower still
        and the belly spread a little."""
        if not self.couched:
            return P
        sink = self.spec["drop"] + self.spec["rear"] * smoothstep(0.30, -0.60, restx)
        z = P[..., 2] * (1 + 0.07 * smoothstep(0.5, 0.0, restx) * smoothstep(1.75, 1.35, P[..., 1]))
        return np.stack([P[..., 0], P[..., 1] - sink, z], -1)

    def skin(self, P, w):
        """Rest points to posed ones; w (..., 3) are the neck joints' weights."""
        P = np.asarray(P, float)
        w = np.broadcast_to(np.asarray(w, float), P.shape[:-1] + (3,))
        restx = np.minimum(P[..., 0], 0.62)
        for j in (2, 1, 0):
            P = rot_joint(P, JOINTS[j], self.neck[j][0], self.neck[j][1], w[..., j])
        return self.trunk(P, restx)

    def rigid(self, P):
        return self.skin(P, (0, 0, 0))

    def head(self, P):
        return self.skin(P, (1, 1, 1))


def stand_leg(L, side, swing, toe=0.0):
    """A standing leg swung from its top by `swing` degrees, the foot kept flat on the ground, or, pushing
    off, tipped `toe` degrees onto its toes. Returns the stations and the way the sole faces."""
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
    if not toe:
        return P, (0.0, -1.0, 0.0)
    t = math.radians(toe)
    for i in (8, 9, 10):
        dx, dy = L[i, 0] - L[7, 0], L[i, 1] - L[7, 1]
        P[i, 0] = P[7, 0] + math.cos(t) * dx + math.sin(t) * dy
        P[i, 1] = P[7, 1] - math.sin(t) * dx + math.cos(t) * dy
    lift = -(P[10, 1] - L[10, 2] * math.sin(t))   # the toes stay on the ground: the heel, and the fetlock, rise
    for i in range(2, len(P)):
        P[i, 1] += lift * (i - 1) / 6.0 if i < 7 else lift
    return P, (-math.sin(t), -math.cos(t), 0.0)


# The couched camel's legs, where they are on the ground (x, y, |z|; the hind legs' first stations
# follow the trunk). Each leg is two tubes of stations, folded right back on itself: the forearm lies
# forward on the cannon, the knee ahead of the chest; the thigh comes down to the stifle beside the
# belly, the gaskin lies back along the ground on the cannon, the hock behind. The last list thins the
# stations' fore-and-aft radius, for muscle lying slack.
def couched_legs(pose):
    def top(L, side, ids):
        return [pose.rigid(np.array([L[i, 0], L[i, 1], side * L[i, 4]])) for i in ids]

    def mir(pts, side):
        return [(x, y, side * z) for x, y, z in pts]
    out = []
    for side in (1, -1):
        out.append(("fleg", FLEG, FLEG_V, side, [1, 2, 3, 4, 5],
                    top(FLEG, side, (1,)) + mir([(0.42, 0.200, 0.205), (0.62, 0.135, 0.218), (0.84, 0.105, 0.212), (1.02, 0.088, 0.200)], side),
                    (0, 1, 0), "end", [0.8, 0.72, 0.95, 1, 1]))
        out.append(("fleg", FLEG, FLEG_V, side, [5, 6, 7, 8, 9, 10],
                    mir([(1.02, 0.052, 0.168), (0.82, 0.042, 0.128), (0.62, 0.050, 0.104), (0.565, 0.055, 0.100), (0.525, 0.060, 0.098),
                         (0.48, 0.064, 0.096)], side), (0, 1, 0), "start", None))
        out.append(("hleg", HLEG, HLEG_V, side, [0, 1, 2, 3],
                    top(HLEG, side, (0,)) + mir([(-0.42, 0.355, 0.235), (-0.275, 0.250, 0.298), (-0.13, 0.155, 0.326)], side),
                    (1, 0, 0), "end", [0.9, 0.78, 0.8, 0.95]))
        out.append(("hleg", HLEG, HLEG_V, side, [3, 4, 5],
                    mir([(-0.13, 0.165, 0.330), (-0.42, 0.140, 0.326), (-0.70, 0.105, 0.310)], side), (0, 1, 0), "both", [0.8, 1, 1]))
        out.append(("hleg", HLEG, HLEG_V, side, [5, 6, 7, 8, 9, 10],
                    mir([(-0.70, 0.052, 0.305), (-0.47, 0.042, 0.345), (-0.24, 0.048, 0.368), (-0.185, 0.052, 0.370), (-0.145, 0.058, 0.372),
                         (-0.10, 0.062, 0.374)], side), (0, 1, 0), "start", None))
    return out


def skin_ring(pose, sr, th, grow, w=None):
    """The skin's ring at the (fractional) ring number sr, at the angles th, pushed out by `grow`."""
    i0 = min(int(math.floor(sr)), NR - 2)
    f = sr - i0
    par = RINGS[i0] * (1 - f) + RINGS[i0 + 1] * f
    p = sculpt(ring_points(par, np.asarray(th, float)))
    c = ring_points(par, np.linspace(-math.pi, math.pi, 13)[:-1]).mean(0)
    p = c + (p - c) * (1 + grow / np.maximum(np.linalg.norm(p - c, axis=1, keepdims=True), 1e-6))
    return pose.skin(p, par[8:11] if w is None else w)


def stick(m, pts, r, key="wood", sides=4, v=(0.0, 1.0), ref=(1, 0, 0), out=(0, 0, 1), cap=True):
    """A stick or a rope through pts, its ends closed to points."""
    pts = np.asarray(pts, float)
    r = np.full(len(pts), r) if np.isscalar(r) else np.asarray(r, float)
    T = tube_points(pts, r, r, sides, ref=ref, out=out)
    vv = list(np.linspace(v[0], v[1], len(pts)))
    if cap:
        T = np.concatenate([np.repeat(pts[:1][None], sides, 1), T, np.repeat(pts[-1:][None], sides, 1)])
        vv = [vv[0]] + vv + [vv[-1]]
    m.grid(T, key, np.arange(sides + 1) / sides, vv)


def band(m, pose, s0, s1, C, grow, u1=1.0, th=None, w=None):
    """A rope round the skin between the ring numbers s0 and s1 (all round, or over the angles th)."""
    wrap = th is None
    th = -math.pi + 2 * math.pi * np.arange(C) / C if wrap else np.asarray(th, float)
    B = np.array([skin_ring(pose, s0, th, 0.001, w), skin_ring(pose, (s0 + s1) / 2, th, grow, w), skin_ring(pose, s1, th, 0.001, w)])
    n = len(th)
    m.grid(B, "rope", np.arange(n + 1) / n * u1 if wrap else np.linspace(0, u1, n), [0.0, 0.5, 1.0], wrap=wrap)
    return B


def build(name, far=False):
    pose = Pose(name)
    spec = pose.spec
    load = spec.get("load", False)
    m = Mesh()
    C = 6 if far else 18
    # --- trunk, neck, head: one skin
    rows = ([0, 3, 8, 12, 16, 20, 24, 31] if load else [0, 3, 6, 8, 12, 16, 20, 24, 31]) if far else list(range(NR))
    theta = -math.pi + 2 * math.pi * np.arange(C) / C
    P = sculpt(ring_points(RINGS[rows], theta))
    P = pose.skin(P, RINGS[rows, None, 8:11])
    if pose.couched:
        P[..., 1] = np.maximum(P[..., 1], 0.0)
    skinP, skinN = m.grid(P, "body", np.arange(C + 1) / C, RING_U[rows], swap=True)
    root = np.array([1.0, 1.0, 0.7, 0.25] + [0.0] * 8)   # how far a leg's stations take the trunk's normals

    # --- legs
    Cl = 3 if far else 8
    ul = np.arange(Cl + 1) / Cl
    if pose.couched:
        for key, L, LV, side, ids, pts, ref, cap, thin in couched_legs(pose):
            if far and not ((key == "fleg" and cap == "end") or (key == "hleg" and cap == "both")):
                continue   # from far off: the forearms and the gaskins
            thin = np.ones(len(ids)) if thin is None else np.asarray(thin, float)
            if far:
                keep = [1, 2, len(ids) - 1] if key == "fleg" else [0, 1, 2]
                ids, pts, thin = [ids[i] for i in keep], [pts[i] for i in keep], thin[keep]
            T = tube_points(pts, L[ids, 2] * thin, L[ids, 3], Cl, ref=ref, out=(0, 0, side),
                            notch=() if far else [i for i, s in enumerate(ids) if s >= 9])
            v = list(LV[ids])
            bw = list(root[ids])
            pts = np.asarray(pts, float)

            def dome(ring, c, d):   # a rounded end: the ring drawn in, then a point
                return [c + 0.6 * d + 0.62 * (ring - c), np.repeat((c + d)[None, :], Cl, 0)]
            if cap in ("start", "both") and not far:
                T = np.concatenate([np.array(dome(T[0], pts[0], 0.05 * unit(pts[0] - pts[1]))[::-1]), T])
                v, bw = [v[0]] * 2 + v, [0.0] * 2 + bw
            if cap in ("end", "both") and not far:
                T = np.concatenate([T, np.array(dome(T[-1], pts[-1], 0.055 * unit(pts[-1] - pts[-2])))])
                v, bw = v + [v[-1]] * 2, bw + [0.0] * 2
            if cap == "start" and not far:   # the sole
                T = np.concatenate([T, np.repeat(pts[-1][None, None, :], Cl, 1)])
                v, bw = v + [1.0], bw + [0.0]
            T[..., 1] = np.maximum(T[..., 1], 0.0)
            m.grid(T, key, ul, v, blend=None if far else (bw, skinP, skinN))
    else:
        for (key, L, LV), side, swing in zip((("fleg", FLEG, FLEG_V),) * 2 + (("hleg", HLEG, HLEG_V),) * 2, (1, -1, 1, -1), spec["legs"]):
            pts, sole = stand_leg(L, side, swing, toe=20.0 if swing < -6 else 0.0)
            ids = [1, 5, 10] if far else list(range(11))
            T = tube_points(pts[ids], L[ids, 2] * (1.1 if far else 1.0), L[ids, 3] * (1.1 if far else 1.0), Cl, out=(0, 0, side),
                            flat_end=sole, notch=() if far else (9, 10))
            v = list(LV[ids])
            if not far:  # the sole
                T = np.concatenate([T, np.repeat(pts[-1][None, None, :], Cl, 1)])
                v = v + [1.0]
            m.grid(T, key, ul, v, blend=None if far else (root[:len(T)], skinP, skinN))

    # --- the load: blanket, saddle, bags, bedroll
    if load:
        hang = np.radians(104)
        cols = [-hang, -math.radians(58), 0.0, math.radians(58), hang] if far else \
            [-hang, -math.radians(60), -math.radians(30), 0.0, math.radians(30), math.radians(60), hang]
        srows = [4.45, 8.0, 11.25] if far else [4.45, 5.6, 6.9, 8.0, 9.1, 10.3, 11.25]
        G = []
        for sr in srows:
            p = skin_ring(pose, sr, cols, 0.06 if far else 0.026)
            lo, hi = p[0].copy(), p[-1].copy()
            lo[1] -= 0.13
            hi[1] -= 0.13
            G.append(p if far else np.concatenate([[lo], p, [hi]]))
        G = np.array(G)
        if far:
            G[:, (0, -1), 1] -= 0.13
            G[:, (0, -1), 2] *= 1.25
        nc = G.shape[1]
        vb = [0.0, 0.07, 0.3, 0.4, 0.5, 0.6, 0.7, 0.93, 1.0] if not far else [0.03, 0.3, 0.5, 0.7, 0.97]
        m.grid(G, "blanket", vb, np.linspace(0, 1, len(srows)), wrap=False, swap=True, facing=(0, 1, 0))
    if far:
        return finish(m, pose)
    if load:
        # the saddle: two crossed bows, before and behind the hump, and a rail along each side
        for bx, by in ((0.315, 1.90), (-0.305, 1.865)):
            for s in (1, -1):
                stick(m, pose.rigid(np.array([(bx, 1.50, s * 0.352), (bx, by - 0.07, s * 0.240), (bx, by + 0.21, -s * 0.055)])), 0.021,
                      ref=(1, 0, 0), out=(0, 0, 1), v=(0.3, 1.0))
        for s in (1, -1):
            stick(m, pose.rigid(np.array([(-0.39, 1.665, s * 0.352), (0.0, 1.675, s * 0.385), (0.40, 1.665, s * 0.336)])), 0.019,
                  ref=(0, 1, 0), out=(0, 0, 1), v=(0.0, 0.8))
        # the bags, hung from the rails
        prof = [(-0.275, 0.0), (0.0, -0.012), (0.275, 0.0), (0.275, 0.125), (0.0, 0.155), (-0.275, 0.125)]   # x, out from the flank
        lev = [(1.672, 0.0), (1.668, 0.86), (1.53, 1.0), (1.37, 1.06), (1.295, 0.82), (1.285, 0.0)]           # y, how big
        for s in (1, -1):
            B = np.array([[(0.02 + px * k, y, s * (0.358 + 0.07 * (1 - k) + pz * k * (0.75 + 0.25 * min(1.0, (1.70 - y) / 0.2))))
                           for px, pz in prof] for y, k in lev])
            m.grid(pose.rigid(B), "bag", np.arange(7) / 6 + (0.0 if s > 0 else 0.5), [0.0, 0.06, 0.30, 0.72, 0.95, 1.0])
        # the bedroll, across the back behind the hump
        rz = [-0.34, -0.30, 0.0, 0.30, 0.34]
        rr = [0.0, 0.088, 0.094, 0.088, 0.0]
        T = tube_points([(-0.435, 1.885 + 0.012 * (1 - abs(z) / 0.34), z) for z in rz], rr, rr, 6, ref=(0, 1, 0), out=(1, 0, 0))
        m.grid(pose.rigid(T), "roll", np.arange(7) / 6, [0.0, 0.05, 0.5, 0.95, 1.0])
        # the girth: a rope under the chest
        th = np.radians([106, 135, 162, 180, 198, 225, 254])
        band(m, pose, 10.70, 11.00, 0, 0.016, u1=1.0, th=th)

    # --- tail
    if pose.couched:
        t0 = [pose.rigid(np.array([TAIL[i, 0], TAIL[i, 1], 0.0])) for i in (0, 1)]
        tp = t0 + [(-0.895, 0.11, 0.015), (-0.925, 0.035, 0.07), (-0.90, 0.028, 0.16), (-0.86, 0.02, 0.23)]
    else:
        sway = spec.get("tail", 0.0)
        tp = [(x, y, sway * smoothstep(1.5, 0.9, y) + 0.3 * sway * math.sin((1.5 - y) * 5)) for x, y, _ in TAIL]
        tp = [(x - 0.25 * abs(z), y, z) for x, y, z in tp]
    T = tube_points(tp, TAIL[:, 2], TAIL[:, 2], 4, ref=(0, 0, 1), out=(1, 0, 0))
    T[-1] = np.asarray(tp[-1], float)
    T[..., 1] = np.maximum(T[..., 1], 0.0)
    m.grid(T, "tail", np.arange(5) / 4, TAIL_V)

    # --- ears: small and round, set well back (in the head's frame, then with the head)
    fwd, upw = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    for s in (1, -1):
        root_e = head_pt(0.040, -0.030, s * 0.070)
        ax = unit(np.array([-0.50, 0.62, s * 0.60]))
        wd = unit(np.cross(ax, np.cross(np.array([0.75, 0.55, s * 0.25]), ax)))   # the ear's width: it faces out and a little forward
        back = unit(np.cross(wd, ax))
        if np.dot(back, np.array([-0.4, 0.0, -s])) < 0:
            back = -back
        tt = np.array([0.0, 0.35, 0.72, 1.0])
        hw = np.array([0.024, 0.040, 0.034, 0.010])
        for sheet, key, cup in ((0, "ear_out", 0.018), (1, "ear_in", 0.009)):
            G = np.array([[root_e + ax * 0.10 * t + wd * k * w * 1.1 + back * (cup * (1 - k * k) * (1 - 0.6 * t) + 0.006 * t * t)
                           for k in (-1, 0, 1)] for t, w in zip(tt, hw)])
            G = pose.head(G)
            m.grid(G, key, [0.0, 0.5, 1.0], tt, wrap=False, swap=True,
                   facing=pose.head(root_e + back) - pose.head(root_e) if sheet == 0 else pose.head(root_e - back) - pose.head(root_e))

    # --- the halter: a rope round the nose, one behind the ears, a cheek rope each side, and the lead
    Ch = 9
    hw3 = (1, 1, 1)
    nose = band(m, pose, HEAD0 + 4.50, HEAD0 + 4.86, Ch, 0.013, u1=0.5, w=hw3)
    crown = band(m, pose, HEAD0 + 0.38, HEAD0 + 0.70, Ch, 0.013, u1=0.6, w=hw3)
    for k in (2, 7):   # the sides of the head (the bands' columns run from under the jaw round)
        a, b = nose[1, k], crown[1, k]
        out = unit(np.cross(nose[1, 0] - nose[1, 4], nose[1, 0] - nose[1, 5])) * (1 if k == 7 else -1)
        out = out if np.dot(out, a - nose[1].mean(0)) > 0 else -out
        up = unit(np.cross(b - a, out)) * 0.011
        Q = np.array([[a - up, a + up], [b - up, b + up]])
        m.grid(Q, "rope", [0.0, 0.35], [0.1, 0.9], wrap=False, swap=True, facing=out)
    chin = nose[1, 0]
    if load:      # looped back and made fast to the front bow
        end = pose.rigid(np.array([0.315, 2.02, 0.03]))
        lp = [chin + (end - chin) * t + np.array([0.0, -0.36 * 4 * t * (1 - t), 0.15 * math.sin(math.pi * t) ** 0.7]) for t in np.linspace(0, 1, 7)]
        lp[0] = chin + np.array([0.0, -0.01, 0.0])
    elif pose.couched:   # down to the sand and along it
        lp = [chin + np.array([0.0, -0.01, 0.0])]
        g = np.array([chin[0] + 0.03, 0.014, chin[2] + 0.02])
        lp += [chin + (g - chin) * t + np.array([0.02 * math.sin(math.pi * t), 0, 0]) for t in (0.4, 0.8)]
        lp += [g + np.array([0.02, 0, 0.0]), g + np.array([0.20, 0, 0.10]), g + np.array([0.42, 0, 0.06]), g + np.array([0.60, 0, -0.08])]
    else:         # hanging
        lp = [chin + np.array([0.012 * math.sin(3 * t), -t, 0.006 * math.sin(5 * t)]) for t in (0.01, 0.2, 0.42, 0.64, 0.80)]
    rr = [0.0085] * len(lp)
    if not load and not pose.couched:
        rr[-1] = 0.016   # a knot at the end
    lp = np.array(lp)
    lp[:, 1] = np.maximum(lp[:, 1], 0.012)
    stick(m, lp, rr, key="rope", sides=3, v=(0.0, 1.0), ref=(1, 0, 0) if not pose.couched else (0, 0, 1), out=(0, 0, 1) if not pose.couched else (0, 1, 0))
    return finish(m, pose)


def finish(m, pose):
    lo = min(v[1] for v in m.verts)
    m.verts = [(v[0] + XOFF, v[1] - lo, v[2]) for v in m.verts]
    return m


MODELS = ["camel_0", "camel_1", "camel_2", "camel_3"]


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


def load_camel(bb, name, x=0.0, y=0.0, yaw=0.0):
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


def dunes(bb, res, samples):
    """Daylight over sand: the buildings' stage, the ground mottled like wind-sorted sand."""
    import bpy
    sc = bb.stage(res, (0.60, 0.36, 0.17), samples=samples, sun=(50, -32))
    gm = bpy.data.materials["ground"]
    nt = gm.node_tree
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.9
    nz.inputs["Detail"].default_value = 6.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = 0.3, (0.52, 0.30, 0.13, 1)
    ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = 0.75, (0.66, 0.42, 0.20, 1)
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
        load_camel(bb, name)
        sc = dunes(bb, (640, 480) if quick else (960, 720), smp)
        bb.camera(sc, (0.35, 0, 1.05), -62, 9, 8.6, lens=50)
        sc.render.filepath = os.path.join(PREV, name + ".png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
    if os.environ.get("VIEWS"):  # side, front and from above, for checking the shapes
        for name in names:
            for tag, az, el, dist, tg in (("side", -90, 3, 7.0, None), ("front", -8, 6, 7.0, None), ("rear", 172, 6, 7.0, None),
                                          ("top", -90, 70, 8.0, None), ("head", -40, 8, 2.6, 1), ("headside", -90, 4, 2.6, 1),
                                          ("headfront", -5, 10, 2.6, 1), ("back34", 125, 15, 6.5, None), ("side2", 90, 8, 7.0, None),
                                          ("front34", -40, 12, 6.5, None), ("feet", -60, 14, 2.6, 2)):
                if os.environ.get("VIEWTAGS") and tag not in os.environ["VIEWTAGS"].split(","):
                    continue
                bp.reset_scene()
                obs = load_camel(bb, name)
                sc = dunes(bb, (640, 480), 12)
                tgt = (0.35, 0, 1.05)
                if tg == 1:  # the head: the furthest point forward
                    from mathutils import Vector
                    vs = [obs[0].matrix_world @ v.co for v in obs[0].data.vertices]
                    hx = max(v.x for v in vs)
                    near = [v for v in vs if v.x > hx - 0.35]
                    tgt = tuple(sum((Vector(v) for v in near), Vector()) / len(near))
                if tg == 2:
                    tgt = (0.45, 0, 0.3)
                bb.camera(sc, tgt, az, el, dist, lens=50)
                sc.render.filepath = os.path.join(os.environ["VIEWS"], "%s_%s.png" % (name, tag))
                bpy.ops.render.render(write_still=True)
    if len(names) == len(MODELS) or os.environ.get("LINEUP"):
        place = [("camel_0", 0.0, 0.0, 10), ("camel_1", 3.7, 0.5, -12), ("camel_2", 7.4, -0.2, 8), ("camel_3", 11.0, 0.4, -8)]
        bp.reset_scene()
        for n, x, y, yaw in place:
            load_camel(bb, n, x, y, yaw)
        sc = dunes(bb, (1200, 420) if quick else (2400, 840), smp)
        bb.camera(sc, (5.7, 0, 1.08), -90 + 6, 6, 36, lens=85)
        sc.render.filepath = os.path.join(PREV, "camel_lineup.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
        bp.reset_scene()
        load_camel(bb, "camel_0")
        load_camel(bb, "camel_3", -1.6, 4.0, 22)
        sc = dunes(bb, (640, 480) if quick else (1280, 960), smp)
        bb.camera(sc, (0.80, 0, 1.45), -40, 6, 5.4, lens=50)
        sc.render.filepath = os.path.join(PREV, "camel_close.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
        bp.reset_scene()
        for n, x, y, yaw in place:
            load_camel(bb, n + "_far", x, y, yaw)
        sc = dunes(bb, (1200, 420), 24)
        bb.camera(sc, (5.7, 0, 1.08), -90 + 6, 6, 36, lens=85)
        sc.render.filepath = os.path.join(PREV, "camel_far.png")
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
