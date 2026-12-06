# build_cattle.py - builds the Alpine biome's cattle and their texture atlas: Braunvieh (Brown Swiss)
# cows, the grey-brown dairy breed of the Swiss Alps: darker on the head, neck and legs, paler along
# the back and belly, a black muzzle in a cream ring, pale-rimmed eyes, short pale horns with dark tips,
# furry ears pale inside, a dark switch and hooves, a plain leather collar with a small dull brass bell.
#
#     cow_0   grazing: muzzle in the grass, neck down, one foreleg ahead of the other
#     cow_1   standing at rest, head a little low and turned some 20 degrees to one side
#     cow_2   lying on its brisket chewing the cud: forelegs folded, hind legs out to one side
#     cow_3   walking slowly, head lowish, diagonal legs forward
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
# it is. The neck and head rings turn about three joints (neck base, mid neck, poll) to pose the head;
# the legs, tail and horns are tubes through their joints; the lying cow's trunk rolls onto one hip and
# everything is pressed flat on the ground. The coat is painted once, on the cow standing at rest (every
# texel knows where on that cow it lies), so all poses share the atlas. Size: 1.45 m at the withers,
# 1.75 m from the point of the shoulder to the pin bones, the barrel 0.88 m deep and 0.8 m across, the
# head 0.59 m (Braunvieh cows: 140-152 cm, 610-700 kg). The shoulders and thighs are the tops of the
# leg tubes lying on the trunk: their normals lean to the trunk's and their coat is painted as the
# trunk's, so no seam shows.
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

BASE = rgb(130, 100, 72)    # the coat
DARK = rgb(70, 54, 42)      # head, neck, shoulders, lower legs
PALE = rgb(180, 160, 130)   # back stripe, belly, inside of the legs
CREAM = rgb(188, 176, 154)  # round the muzzle and the eyes, inside the ears
NOSE = rgb(46, 44, 46)
HOOF = rgb(46, 42, 40)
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
# the cow standing at rest: rings of the trunk-neck-head skin, joints, legs
# ----------------------------------------------------------------------------------------------
# The head hangs from the poll: its own frame is d along the face (poll to muzzle) and n square to it,
# towards the forehead.
POLL = np.array([1.33, 1.44])
FACE = math.radians(-55)
HA = np.array([math.cos(FACE), math.sin(FACE)])
HN = np.array([-HA[1], HA[0]])


HS = 1.16  # the head's size on the rings' and features' own measures (which make a head 0.51 m long)


def head_xy(d, n):
    return POLL + (HA * d + HN * n) * HS


def head_pt(d, n, z):
    p = head_xy(d, n)
    return np.array([p[0], p[1], z * HS])


def _rings():
    # Tx, Ty, Bx, By (back line and belly line), half width, where the widest part is (0 top .. 1
    # bottom), squareness above and below it (2 = an ellipse), weights of the three neck joints
    R = [
        (-0.922, 1.10, -0.922, 1.10, 0.0, 0.5, 2.0, 2.0, 0, 0, 0),      # 0  the rear, drawn to a point
        (-0.908, 1.275, -0.905, 0.96, 0.140, 0.30, 2.2, 1.9, 0, 0, 0),   # 1  pin bones
        (-0.860, 1.385, -0.840, 0.78, 0.225, 0.28, 2.0, 1.8, 0, 0, 0),  # 2  tailhead, thighs
        (-0.680, 1.428, -0.660, 0.66, 0.270, 0.22, 1.7, 1.8, 0, 0, 0),  # 3  rump
        (-0.480, 1.440, -0.480, 0.60, 0.290, 0.16, 1.5, 2.3, 0, 0, 0),  # 4  hooks (hip bones)
        (-0.280, 1.425, -0.280, 0.565, 0.335, 0.55, 1.7, 2.1, 0, 0, 0),  # 5  loin, flank
        (-0.050, 1.415, -0.050, 0.535, 0.400, 0.62, 1.7, 2.2, 0, 0, 0),  # 6  belly
        (0.170, 1.420, 0.170, 0.540, 0.400, 0.60, 1.7, 2.2, 0, 0, 0),   # 7
        (0.370, 1.432, 0.370, 0.575, 0.350, 0.55, 1.6, 2.1, 0, 0, 0),   # 8  ribs
        (0.550, 1.455, 0.550, 0.600, 0.285, 0.50, 1.45, 1.9, 0, 0, 0),  # 9  withers, heart girth
        (0.710, 1.440, 0.730, 0.605, 0.250, 0.48, 1.5, 1.6, 0.1, 0, 0),   # 10 shoulders, brisket
        (0.870, 1.415, 0.910, 0.635, 0.200, 0.45, 1.7, 1.3, 0.4, 0, 0),  # 11 front of the chest, dewlap
        (1.000, 1.400, 1.070, 0.80, 0.150, 0.40, 1.9, 1.25, 0.72, 0, 0),  # 12 neck
        (1.110, 1.405, 1.150, 0.93, 0.126, 0.40, 2.0, 1.35, 0.9, 0.3, 0),  # 13
        (1.210, 1.420, 1.200, 1.04, 0.116, 0.40, 2.0, 1.6, 1, 0.75, 0),  # 14
        (1.285, 1.440, 1.235, 1.125, 0.112, 0.35, 2.2, 1.8, 1, 1, 0.3),  # 15 throat latch
    ]
    # the head: dT, top, dB, bottom, half width, widest, squareness
    H = [
        (0.000, 0.000, 0.100, -0.270, 0.114, 0.28, 2.3, 1.9, 0.8),   # 16 poll, the angle of the jaw
        (0.070, 0.014, 0.150, -0.275, 0.132, 0.24, 2.4, 1.8, 1),     # 17 forehead
        (0.150, 0.010, 0.210, -0.250, 0.136, 0.24, 2.4, 1.8, 1),     # 18 eyes
        (0.240, -0.004, 0.280, -0.215, 0.108, 0.32, 2.3, 1.9, 1),    # 19 face
        (0.330, -0.018, 0.350, -0.192, 0.092, 0.40, 2.3, 2.1, 1),    # 20
        (0.410, -0.027, 0.420, -0.185, 0.098, 0.48, 2.5, 2.5, 1),    # 21 muzzle
        (0.470, -0.034, 0.470, -0.186, 0.098, 0.50, 2.7, 2.8, 1),    # 22
        (0.506, -0.050, 0.502, -0.176, 0.088, 0.50, 2.7, 3.0, 1),    # 23
        (0.518, -0.113, 0.518, -0.113, 0.0, 0.5, 2.0, 2.0, 1),       # 24 the nose, drawn to a point
    ]
    for (dt, t, db, b, w, h, eu, el, w3) in H:
        T, B = head_xy(dt, t), head_xy(db, b)
        R.append((T[0], T[1], B[0], B[1], w * HS, h, eu, el, 1, 1, w3))
    return np.array(R, float)


RINGS = _rings()
NR = len(RINGS)
HEAD0 = 16  # the first ring of the head
# The joints of the neck: pivots in the side view.
JOINTS = [np.array([0.80, 1.02]), np.array([1.06, 1.20]), np.array([1.28, 1.33])]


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


# Bones under the skin: (x, y, |z|), radius, push (x, y, outwards).
BUMPS = [((-0.48, 1.37, 0.28), 0.075, (0.0, 0.014, 0.034)),   # hooks
         ((-0.90, 1.29, 0.14), 0.07, (-0.012, 0.012, 0.020)),  # pin bones
         ((-0.84, 1.42, 0.0), 0.08, (0.0, 0.018, 0.0)),        # the tailhead
         ((-0.24, 1.20, 0.32), 0.14, (0.0, 0.0, -0.035)),      # the hollow of the flank
         ((0.82, 1.00, 0.20), 0.13, (0.025, 0.0, 0.035)),      # point of the shoulder
         ((0.66, 1.18, 0.25), 0.17, (0.0, 0.0, 0.020)),        # shoulder blade
         ((0.30, 1.42, 0.0), 0.12, (0.0, -0.012, 0.0)),        # the dip behind the withers
         ((0.58, 1.45, 0.0), 0.10, (0.0, 0.012, 0.0))]         # withers
_e = POLL + (HA * 0.165 + HN * -0.052) * HS   # (EYE, below)
BUMPS.append(((_e[0], _e[1], 0.132 * HS), 0.05, (0.0, 0.0, 0.016)))   # the eyes stand out from the skull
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
# inside the trunk (the shoulder and the thigh lie on its side).
FLEG = np.array([
    (0.660, 1.15, 0.170, 0.070, 0.120),   # 0 shoulder blade
    (0.660, 0.93, 0.170, 0.080, 0.165),   # 1 upper arm
    (0.625, 0.76, 0.135, 0.080, 0.188),   # 2 elbow
    (0.615, 0.62, 0.105, 0.074, 0.186),   # 3 forearm
    (0.625, 0.48, 0.076, 0.062, 0.178),   # 4
    (0.632, 0.41, 0.080, 0.068, 0.175),   # 5 knee
    (0.630, 0.27, 0.053, 0.042, 0.172),   # 6 cannon
    (0.630, 0.135, 0.062, 0.054, 0.170),  # 7 fetlock
    (0.648, 0.085, 0.050, 0.047, 0.170),  # 8 pastern
    (0.662, 0.05, 0.066, 0.060, 0.170),   # 9 coronet
    (0.676, 0.00, 0.075, 0.066, 0.170),   # 10 sole
])
HLEG = np.array([
    (-0.620, 1.20, 0.240, 0.070, 0.140),  # 0 hip
    (-0.620, 0.98, 0.265, 0.085, 0.172),  # 1 thigh
    (-0.600, 0.80, 0.240, 0.085, 0.196),  # 2 stifle
    (-0.670, 0.68, 0.155, 0.070, 0.196),  # 3 gaskin
    (-0.760, 0.58, 0.095, 0.055, 0.186),  # 4
    (-0.800, 0.51, 0.086, 0.058, 0.180),  # 5 hock
    (-0.775, 0.32, 0.056, 0.042, 0.175),  # 6 cannon
    (-0.745, 0.14, 0.062, 0.054, 0.172),  # 7 fetlock
    (-0.725, 0.085, 0.050, 0.047, 0.172),  # 8 pastern
    (-0.705, 0.05, 0.066, 0.060, 0.172),  # 9 coronet
    (-0.690, 0.00, 0.075, 0.066, 0.172),  # 10 sole
])


def _leg_v(L):
    d = np.linalg.norm(np.diff(L[:, :2], axis=0), axis=1)
    d[-3:] *= 1.6  # room for the hoof
    v = np.concatenate([[0], np.cumsum(d)])
    return v / v[-1]


FLEG_V, HLEG_V = _leg_v(FLEG), _leg_v(HLEG)
TAIL = np.array([  # x, y, radius
    (-0.875, 1.395, 0.038), (-0.950, 1.31, 0.030), (-0.980, 1.08, 0.021), (-0.972, 0.82, 0.017),
    (-0.966, 0.66, 0.020), (-0.962, 0.55, 0.044), (-0.960, 0.44, 0.040), (-0.957, 0.35, 0.0)])
TAIL_V = np.linspace(0, 1, len(TAIL)) ** 1.0
UDDER = (np.array([-0.47, 0.635, 0.0]), np.array([0.225, 0.175, 0.15]))
EYE = (0.165, -0.052)  # in the head's frame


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


def coat(x, y):
    """The coat's ground colour on the standing cow: darker fore, a little darker behind."""
    c = mix(BASE, DARK, 0.68 * smoothstep(0.20, 1.05, x) + 0.30 * smoothstep(-0.45, -0.92, x))
    c = mix(c, DARK, 0.22 * smoothstep(1.05, 0.70, y) * smoothstep(0.9, 0.5, x))          # smoky low on the flanks
    c = mix(c, PALE, 0.50 * smoothstep(1.27, 1.43, y) * smoothstep(1.05, 0.75, x))        # paler up to the back
    return c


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

    col = coat(X, Y)
    trunk = smoothstep(1.0, 0.75, X)
    col = mix(col, PALE, 0.55 * smoothstep(0.80, 0.60, Y) * trunk * smoothstep(-0.45, -0.85, top))   # belly
    col = mix(col, PALE, 0.30 * smoothstep(0.90, 0.995, top) * smoothstep(1.25, 0.9, X))            # the stripe along the spine
    col = mix(col, DARK, 0.25 * smoothstep(0.95, 0.7, Y) * smoothstep(0.75, 1.0, X) * smoothstep(1.35, 1.2, X))  # dewlap
    hgt = np.zeros((h, w), np.float32)
    rough = np.full((h, w), 0.82, np.float32)
    ao = np.ones((h, w), np.float32)
    # ribs and the hollow of the flank, faintly
    ribs = np.sin((X + 0.35 * (Y - 1.0)) * 2 * math.pi / 0.085) * smoothstep(-0.12, 0.05, X) * smoothstep(0.52, 0.36, X) \
        * smoothstep(0.78, 0.95, Y) * smoothstep(1.32, 1.18, Y)
    hgt += 0.5 * ribs
    col *= (1 + 0.012 * ribs)[..., None]
    fossa = np.exp(-(((X + 0.22) / 0.13) ** 2 + ((Y - 1.19) / 0.11) ** 2)) * side
    col *= (1 - 0.13 * fossa)[..., None]
    ao *= 1 - 0.2 * fossa
    # the folds where the thigh and the shoulder lie on the trunk
    fold = np.exp(-((X + 0.335) / 0.045) ** 2) * smoothstep(0.66, 0.80, Y) * smoothstep(1.33, 1.12, Y) \
        + 0.7 * np.exp(-((X - 0.455) / 0.05) ** 2) * smoothstep(0.70, 0.84, Y) * smoothstep(1.28, 1.05, Y)
    col *= (1 - 0.13 * fold * side)[..., None]
    ao *= 1 - 0.18 * fold * side
    under = smoothstep(-0.35, -0.95, top)
    ao *= 1 - 0.45 * under * trunk
    col *= (1 - 0.12 * under * trunk)[..., None]

    # the head
    d = ((X - POLL[0]) * HA[0] + (Y - POLL[1]) * HA[1]) / HS
    n = ((X - POLL[0]) * HN[0] + (Y - POLL[1]) * HN[1]) / HS
    Z = Z / HS
    hm = smoothstep(HEAD0 - 1.0, HEAD0 + 0.5, FR)
    col = mix(col, DARK * 0.92, 0.5 * hm * smoothstep(0.05, 0.2, d) * smoothstep(0.02, -0.08, n))  # smoky cheeks
    col = mix(col, BASE * 1.08, 0.55 * hm * smoothstep(0.80, 0.97, top) * smoothstep(0.28, 0.02, d))  # the forelock
    # the cream ring round the muzzle and the chin
    ring = hm * smoothstep(0.345, 0.435, d)
    col = mix(col, CREAM, 0.72 * ring)
    # the black nose: the front and top of the muzzle down to the lips
    nose = hm * smoothstep(0.445, 0.468, d + 0.035 * (1 - side) * (top > 0)) * smoothstep(-0.150, -0.134, n)
    nose = np.maximum(nose, hm * smoothstep(0.492, 0.502, d))
    wet = fbm(rng, h, w, 1.5, 12.0)
    col = mix(col, NOSE * (1 + 0.10 * wet[..., None]), nose)
    rough = mix(rough, 0.38, nose)
    hgt += nose * wet * 0.5
    mouth = hm * np.exp(-((n + 0.146) / 0.0045) ** 2) * smoothstep(0.375, 0.41, d) * smoothstep(0.2, 0.6, side + (d > 0.49))
    col = mix(col, NOSE * 0.6, 0.85 * mouth)
    hgt -= 1.5 * mouth
    nostril = hm * np.clip(1.25 - np.sqrt(((np.abs(Z) - 0.042) / 0.019) ** 2 + ((n + 0.088) / 0.014) ** 2 + ((d - 0.485) / 0.03) ** 2), 0, 1)
    nostril = smoothstep(0.0, 0.35, nostril)
    col = mix(col, rgb(10, 8, 8), nostril)
    hgt -= 2.5 * nostril
    # the eyes: a dark, wet eye, lids, and the pale ring round them
    ed, en = d - EYE[0], n - EYE[1]
    e = np.sqrt((ed / 0.023) ** 2 + ((en - 0.25 * ed) / 0.015) ** 2) + 10 * (side < 0.35)
    eyering = hm * smoothstep(1.9, 1.3, e)
    col = mix(col, PALE, 0.32 * eyering)
    lid = hm * smoothstep(1.45, 1.1, e)
    col = mix(col, rgb(34, 28, 26), lid)
    ball = hm * smoothstep(1.0, 0.82, e)
    col = mix(col, rgb(16, 12, 11), ball)
    glint = hm * np.exp(-(((ed + 0.006) / 0.004) ** 2 + ((en - 0.005) / 0.003) ** 2))
    col = mix(col, rgb(205, 210, 220), 0.8 * glint)
    rough = mix(rough, 0.12, ball)
    hgt += 3.0 * smoothstep(1.5, 0.3, e) * hm
    brow = hm * np.exp(-((en - 0.034) / 0.012) ** 2) * smoothstep(0.05, 0.0, np.abs(ed) - 0.035) * (side > 0.35)
    hgt += 1.5 * brow
    col *= (1 - 0.10 * brow)[..., None]

    # hair
    hairy = 1 - np.maximum(nose, ball)
    col *= (1 + (0.020 * hs + 0.04 * mott) * hairy)[..., None]
    hgt += 0.12 * hs * hairy
    pt.put("body", col, hgt, rough, ao)


def paint_leg(pt, rng, key, L, LV):
    sl, U, Vv = pt.region(key)
    h, w = U.shape
    v = Vv[:, 0]
    y = np.interp(v, LV, L[:, 1])[:, None] + 0 * U
    x = np.interp(v, LV, L[:, 0])[:, None] + 0 * U
    front = np.cos((U - 0.5) * 2 * math.pi)        # 1 at the front of the leg, -1 behind
    inner = smoothstep(0.05, -0.75, np.sin((U - 0.5) * 2 * math.pi))  # 1 on the inside
    hs, mott = hair(rng, h, w, False)
    col = coat(x, y)   # as the trunk, where the leg leaves it
    col = mix(col, DARK * 0.8, 0.88 * smoothstep(0.70, 0.36, y) * (0.8 + 0.2 * front))
    col = mix(col, PALE, 0.45 * inner * smoothstep(0.22, 0.5, y) * smoothstep(0.95, 0.75, y))
    hgt = 0.12 * hs
    rough = np.full((h, w), 0.82, np.float32)
    ao = 1 - 0.35 * inner * smoothstep(0.5, 0.9, y)
    col *= (1 + 0.020 * hs + 0.04 * mott)[..., None]
    # dirt up from the hooves
    dn = fbm(rng, h, w, 2.0, 3.0)
    dirt = np.clip(smoothstep(0.34, 0.06, y) * (0.55 + 0.35 * dn), 0, 0.8)
    col = mix(col, DIRT * (1 + 0.1 * dn[..., None]), dirt)
    rough = mix(rough, 0.92, dirt)
    # dew claws behind the fetlock, the coronet's hair over the hoof
    dew = np.exp(-(((y - 0.115) / 0.018) ** 2 + ((np.abs(U - 0.5) - 0.42) / 0.035) ** 2)) * (front < 0)
    col = mix(col, HOOF, 0.8 * dew)
    hoof = smoothstep(0.056, 0.047, y + 0.004 * np.sin(U * 2 * math.pi * 9))
    grain = fbm(rng, h, w, 1.0, 6.0, 1.0, 0.12)
    hc = HOOF * (1 + 0.16 * grain[..., None]) + 0.05 * smoothstep(0.03, 0.0, y)[..., None] * DIRT
    col = mix(col, hc, hoof)
    cleft = np.exp(-((U - 0.5) / 0.018) ** 2) * hoof   # cloven: the gap between the two claws, in front
    cleft = np.maximum(cleft, 0.7 * np.exp(-((np.minimum(U, 1 - U)) / 0.02) ** 2) * hoof)  # and behind
    col = mix(col, rgb(12, 10, 9), 0.9 * cleft)
    hgt = hgt * (1 - hoof) + hoof * (0.6 * grain - 3.0 * cleft)
    rough = mix(rough, 0.55, hoof)
    pt.put(key, col, hgt, rough, ao)


def paint_small(pt, rng):
    # tail: the coat down to the dark switch
    sl, U, Vv = pt.region("tail")
    h, w = U.shape
    hs, mott = hair(rng, h, w, False)
    sw = smoothstep(0.58, 0.70, Vv)
    col = mix(coat(-0.95 + 0 * U, 1.0 + 0 * U) * 0.95, rgb(34, 27, 23), sw)
    col *= (1 + (0.07 + 0.10 * sw) * hs + 0.04 * mott)[..., None]
    pt.put("tail", col, (0.6 + 1.6 * sw) * hs, np.full((h, w), 0.82, np.float32), 1 - 0.2 * (1 - Vv))
    # udder: pinkish grey skin with a little down, veins
    sl, U, Vv = pt.region("udder")
    h, w = U.shape
    m = fbm(rng, h, w, 2.0, 2.0)
    vein = np.exp(-(fbm(rng, h, w, 2.4, 2.0) / 0.07) ** 2)
    col = mix(rgb(176, 136, 122), rgb(150, 122, 104), 0.5 + 0.3 * m) * (1 - 0.07 * vein[..., None])
    col = mix(col, PALE, 0.5 * smoothstep(0.35, 0.0, Vv))
    pt.put("udder", col, 0.4 * m + 0.5 * vein, np.full((h, w), 0.62, np.float32), 1 - 0.3 * smoothstep(0.5, 0.0, Vv))
    sl, U, Vv = pt.region("teat")
    h, w = U.shape
    m = fbm(rng, h, w, 2.0, 3.0)
    col = mix(rgb(176, 136, 124), rgb(150, 104, 96), smoothstep(0.2, 1.0, Vv)) * (1 + 0.05 * m[..., None])
    pt.put("teat", col, 0.4 * m, np.full((h, w), 0.55, np.float32))
    # horn: ivory with growth rings, the tip dark
    sl, U, Vv = pt.region("horn")
    h, w = U.shape
    g = fbm(rng, h, w, 1.2, 4.0, 1.0, 0.1)
    rings = np.sin(Vv * 2 * math.pi * 14 + 2 * g) * smoothstep(0.6, 0.0, Vv)
    col = mix(rgb(216, 204, 176), rgb(34, 30, 28), smoothstep(0.52, 0.78, Vv + 0.05 * g))
    col = mix(col, rgb(120, 100, 80), 0.35 * smoothstep(0.12, 0.0, Vv))
    col *= (1 + 0.06 * g + 0.05 * rings)[..., None]
    pt.put("horn", col, 0.8 * rings + 0.4 * g, np.full((h, w), 0.45, np.float32))
    # ears: the back in the head's colour with a pale edge; the inside pale and long-haired
    for key in ("ear_out", "ear_in"):
        sl, U, Vv = pt.region(key)
        h, w = U.shape
        hs, mott = hair(rng, h, w, True, 0.6)
        edge = smoothstep(0.30, 0.48, np.abs(Vv - 0.5)) + smoothstep(0.8, 1.0, U)
        if key == "ear_out":
            col = mix(coat(1.45 + 0 * U, 1.3 + 0 * U), CREAM * 0.9, 0.45 * np.clip(edge, 0, 1))
            k = 0.07
        else:
            col = mix(rgb(172, 152, 126), rgb(124, 92, 80), 0.7 * smoothstep(0.34, 0.05, np.abs(Vv - 0.5)) * smoothstep(0.75, 0.1, U))
            col = mix(col, DARK, 0.5 * smoothstep(0.42, 0.5, np.abs(Vv - 0.5)))
            k = 0.05
        col *= (1 + k * hs + 0.04 * mott)[..., None]
        pt.put(key, col, (0.5 if key == "ear_out" else 0.7) * hs, np.full((h, w), 0.85, np.float32),
               None if key == "ear_out" else 1 - 0.35 * smoothstep(0.6, 0.0, U))
    # collar: dark leather, darker at the edges
    sl, U, Vv = pt.region("collar")
    h, w = U.shape
    m = fbm(rng, h, w, 1.6, 4.0, 0.3, 1.0)
    band = smoothstep(0.10, 0.18, Vv) * smoothstep(0.90, 0.82, Vv)
    col = mix(rgb(40, 27, 18), rgb(84, 55, 34), band) * (1 + 0.10 * m[..., None])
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
# L is the +Z side). roll: of the trunk at the shoulders and at the hips (the lying cow), drop: how far
# it sinks.
POSES = {
    "cow_0": dict(neck=((-60, 0), (4, 3), (58, 4)), graze=True, reach=0.12, legs=(5, -5, -3, 3), tail=0.04),
    "cow_1": dict(neck=((-9, -8), (2, -7), (-3, -6)), legs=(1, -1, 2, -3), tail=-0.03),
    "cow_2": dict(neck=((34, -7), (8, -7), (-30, -5)), lying=True, roll=(6, 19), drop=0.52, sink=0.09),
    "cow_3": dict(neck=((-24, 3), (6, 2), (8, 2)), legs=(13, -9, -12, 11), tail=0.08),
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
                if self.skin(head, wts[:, None, :])[..., 1].min() > 0.012:
                    hi = mid
                else:
                    lo = mid

    def trunk(self, P, restx):
        """The trunk's own move (the lying cow): a roll growing from the shoulders to the hips, and down."""
        if not self.lying:
            return P
        rf, rr = self.spec["roll"]
        a = np.radians(rf + (rr - rf) * smoothstep(0.55, -0.55, restx))
        y, z = P[..., 1] - 0.78, P[..., 2] * (1 + 0.16 * smoothstep(0.75, 0.3, restx))   # the belly spreads
        y, z = np.cos(a) * y + np.sin(a) * z, -np.sin(a) * y + np.cos(a) * z   # the back leans to -Z, the belly shows to +Z
        sink = self.spec["drop"] + self.spec.get("sink", 0.0) * smoothstep(-0.25, -0.75, restx)   # the hip down on the ground
        return np.stack([P[..., 0], y + 0.78 - sink, z], -1)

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


# The lying cow's legs, where they are on the ground (x, y, z; the hind legs' first stations follow the
# trunk). Each leg is one or two tubes of stations (a leg folded right back on itself is two); the last
# list thins the stations' fore-and-aft radius, for muscle lying slack.
def lying_legs(pose):
    def top(L, side, ids):
        return [pose.rigid(np.array([L[i, 0], L[i, 1], side * L[i, 4]])) for i in ids]
    out = []
    # +Z foreleg: folded, the forearm out from under the brisket, knee forward, cannon tucked back under it
    out.append(("fleg", FLEG, FLEG_V, 1, [2, 3, 4, 5],
                [(0.56, 0.15, 0.15), (0.74, 0.105, 0.225), (0.90, 0.082, 0.262), (0.985, 0.082, 0.270)], (0, 1, 0), "end",
                [0.62, 0.75, 0.95, 1]))
    out.append(("fleg", FLEG, FLEG_V, 1, [5, 6, 7, 8, 9, 10],
                [(0.985, 0.068, 0.255), (0.87, 0.05, 0.205), (0.75, 0.055, 0.165), (0.70, 0.05, 0.152), (0.67, 0.06, 0.145), (0.62, 0.065, 0.135)],
                (0, 1, 0), "start", None))
    # -Z foreleg: half stretched out in front
    out.append(("fleg", FLEG, FLEG_V, -1, list(range(2, 11)),
                [(0.56, 0.16, -0.20), (0.76, 0.115, -0.275), (0.93, 0.090, -0.300), (1.00, 0.085, -0.305), (1.13, 0.060, -0.31),
                 (1.26, 0.058, -0.315), (1.31, 0.05, -0.315), (1.34, 0.06, -0.315), (1.395, 0.065, -0.315)], (0, 1, 0), "sole",
                [0.62, 0.75, 0.95, 1, 1, 1, 1, 1, 1]))
    # +Z hind leg (the upper one): thigh on the flank, stifle up against the belly, hock back, cannon
    # forward along the ground
    out.append(("hleg", HLEG, HLEG_V, 1, [0, 1, 2, 3, 4, 5],
                top(HLEG, 1, (0, 1)) + [(-0.43, 0.25, 0.300), (-0.57, 0.16, 0.385), (-0.70, 0.105, 0.435), (-0.775, 0.085, 0.455)],
                (1, 0, 0), "end", [0.9, 0.85, 0.62, 0.72, 0.9, 1]))
    out.append(("hleg", HLEG, HLEG_V, 1, [5, 6, 7, 8, 9, 10],
                [(-0.775, 0.07, 0.465), (-0.61, 0.052, 0.505), (-0.47, 0.058, 0.530), (-0.42, 0.05, 0.535), (-0.39, 0.06, 0.540), (-0.335, 0.065, 0.545)],
                (0, 1, 0), "start", None))
    # -Z hind leg (under the body): its thigh fills in under the rump, its shank and hoof show beside the udder
    out.append(("hleg", HLEG, HLEG_V, -1, [0, 1, 2],
                top(HLEG, -1, (0, 1)) + [(-0.56, 0.10, -0.10)], (1, 0, 0), "end", [0.9, 0.9, 0.8]))
    out.append(("hleg", HLEG, HLEG_V, -1, [5, 6, 7, 8, 9, 10],
                [(-0.66, 0.07, 0.17), (-0.52, 0.052, 0.255), (-0.40, 0.058, 0.325), (-0.355, 0.05, 0.345), (-0.33, 0.06, 0.36), (-0.285, 0.065, 0.385)],
                (0, 1, 0), "start", None))
    return out


def build(name, far=False):
    pose = Pose(name)
    spec = pose.spec
    m = Mesh()
    C = 6 if far else 20
    # --- trunk, neck, head: one skin
    rows = [0, 1, 4, 7, 10, 13, 16, 19, 22, 24] if far else list(range(NR))
    theta = -math.pi + 2 * math.pi * np.arange(C) / C
    P = sculpt(ring_points(RINGS[rows], theta))
    P = pose.skin(P, RINGS[rows, None, 8:11])
    if pose.lying:
        P[..., 1] = np.maximum(P[..., 1], 0.0)
    skinP, skinN = m.grid(P, "body", np.arange(C + 1) / C, RING_U[rows], swap=True)
    root = np.array([1.0, 1.0, 0.7, 0.25] + [0.0] * 8)   # how far a leg's stations take the trunk's normals

    # --- legs
    Cl = 4 if far else 10
    ul = np.arange(Cl + 1) / Cl
    if pose.lying:
        for key, L, LV, side, ids, pts, ref, cap, thin in lying_legs(pose):
            if far and not ((key == "fleg" and cap != "start") or (key == "hleg" and side > 0 and cap == "start")):
                continue   # from far off: the forearms and the upper hind leg's shank
            thin = np.ones(len(ids)) if thin is None else np.asarray(thin, float)
            if far:
                keep = [0, 3, 8] if len(ids) == 9 else [0, 2, len(ids) - 1]
                ids, pts, thin = [ids[i] for i in keep], [pts[i] for i in keep], thin[keep]
            T = tube_points(pts, L[ids, 2] * thin, L[ids, 3], Cl, ref=ref, out=(0, 0, side),
                            notch=() if far else [i for i, s in enumerate(ids) if s >= 9])
            v = list(LV[ids])
            bw = list(root[ids])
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
        for (key, L, LV), side, swing in zip((("fleg", FLEG, FLEG_V),) * 2 + (("hleg", HLEG, HLEG_V),) * 2, (1, -1, 1, -1), spec["legs"]):
            pts = stand_leg(L, side, swing)
            ids = [0, 5, 10] if far else list(range(11))
            T = tube_points(pts[ids], L[ids, 2], L[ids, 3], Cl, out=(0, 0, side), flat_end=True, notch=() if far else (9, 10))
            v = list(LV[ids])
            if not far:  # the sole
                T = np.concatenate([T, np.repeat(pts[-1][None, None, :], Cl, 1)])
                v = v + [1.0]
            m.grid(T, key, ul, v, blend=None if far else (root[:len(T)], skinP, skinN))
    if far:
        return finish(m, pose)

    # --- tail
    if pose.lying:
        t0 = [pose.rigid(np.array([TAIL[i, 0], TAIL[i, 1], 0.0])) for i in (0, 1)]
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
        droop = -0.18 if (s > 0) == (name != "cow_3") else -0.05
        root = head_pt(0.045, -0.085, s * 0.092)
        ax = unit(np.array([-0.30, droop, s * 1.0]))
        wd = unit(np.cross(ax, np.cross(0.45 * upw - 0.55 * np.array([HA[0], HA[1], 0.0]), ax)))   # the ear's width: up the head, the cup opening forward
        back = unit(np.cross(wd, ax)) * s
        if np.dot(back, fwd) > 0:
            back = -back
        tt = np.array([0.0, 0.3, 0.68, 1.0])
        hw = np.array([0.034, 0.058, 0.050, 0.010])
        for sheet, key, cup in ((0, "ear_out", 0.030), (1, "ear_in", 0.016)):
            G = np.array([[root + ax * 0.235 * t + wd * k * w * 1.15 + back * (cup * (1 - k * k) * (1 - 0.6 * t) + 0.012 * t * t)
                           for k in (-1, 0, 1)] for t, w in zip(tt, hw)])
            G = pose.head(G)
            m.grid(G, key, [0.0, 0.5, 1.0], tt, wrap=False, swap=True, facing=pose.head(root + back) - pose.head(root) if sheet == 0 else pose.head(root - back) - pose.head(root))
        hp = np.array([head_pt(d, n, s * z) for d, n, z in ((0.012, -0.045, 0.070), (0.004, -0.028, 0.130), (0.0, -0.004, 0.176),
                                                            (-0.008, 0.030, 0.205), (-0.02, 0.062, 0.214))])
        hr = [0.026, 0.024, 0.019, 0.012, 0.0]
        T = pose.head(tube_points(hp, hr, hr, 5, ref=(1, 0, 0), out=(0, 1, 0)))
        m.grid(T, "horn", np.arange(6) / 5, [0.0, 0.25, 0.5, 0.78, 1.0])

    # --- collar and bell
    Cc = 10
    th = -math.pi + 2 * math.pi * np.arange(Cc) / Cc

    def neck_ring(sr, grow):
        i0 = int(math.floor(sr))
        f = sr - i0
        par = RINGS[i0] * (1 - f) + RINGS[i0 + 1] * f
        p = ring_points(par, th)
        c = p.mean(0)
        p = c + (p - c) * (1 + grow / np.maximum(np.linalg.norm(p - c, axis=1, keepdims=True), 1e-6))
        return pose.skin(p, cw)
    s0, s1 = 13.05, 13.33
    cw = RINGS[13, 8:11] * 0.8 + RINGS[14, 8:11] * 0.2   # the collar moves as one piece
    band = np.array([neck_ring(s0, 0.002), neck_ring(s0, 0.016), neck_ring(s1, 0.016), neck_ring(s1, 0.002)])
    if pose.lying:
        band[..., 1] = np.maximum(band[..., 1], 0.0)
    m.grid(band, "collar", np.arange(Cc + 1) / Cc * 1.0, [0.0, 0.16, 0.84, 1.0])
    hang = (band[1, 0] + band[2, 0]) / 2   # under the neck
    prof = [(0.010, 0.0, 0.0), (0.016, -0.022, 0.12), (0.040, -0.040, 0.3), (0.050, -0.100, 0.66), (0.053, -0.112, 0.74),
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
                                          ("headfront", -5, 10, 2.6, 1), ("back34", 125, 15, 4.5, None), ("side2", 90, 8, 5.0, None), ("front34", -40, 12, 4.5, None)):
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
