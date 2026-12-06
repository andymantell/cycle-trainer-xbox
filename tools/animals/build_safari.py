# build_safari.py - builds the Savanna biome's big game and their one texture atlas, life-size East
# African species (scale 1 = the real animal):
#
#     zebra_0/1     plains (Burchell's) zebra, 1.30 m at the withers: black and white stripes upright on
#                   the barrel, ringing the neck, broad and slanting over the rump with faint brown shadow
#                   stripes between them, level round the legs; an upright striped mane, a dark muzzle.
#                   _0 grazing, head down;  _1 standing, head up
#     gazelle_0/1   Thomson's gazelle, 0.65 m at the shoulder: sandy fawn, a bold black flank band over
#                   a white belly, a white rump edged black, a short black tail, black and white face
#                   marks, ringed S-curved horns.  _0 a doe grazing (short thin horns);  _1 a buck, alert
#     giraffe_0/1   Masai giraffe, about 4.8 m to the ossicones (3.0 m at the withers): jagged vine-leaf
#                   patches of dark brown on cream, a sloping back, very long legs.
#                   _0 standing, browsing up into an acacia;  _1 walking (a pace: both legs of a side together)
#     elephant_0/1  African bush elephant cow, 2.6 m at the shoulder: fan ears, a concave back, tusks,
#                   wrinkled grey skin dusted with the savanna's red earth.
#                   _0 standing, the trunk hanging to the ground;  _1 walking
#     <name>_far    each one's stand-in seen from far off: the same shapes and atlas in <= 120 triangles
#                   (the giraffe and the elephant <= 140)
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/animals/build_safari.py              # textures + models + previews + check
#     python3 -I tools/animals/build_safari.py textures     # only the atlas
#     python3 -I tools/animals/build_safari.py models       # only the .glb files
#     python3 -I tools/animals/build_safari.py previews     # only the preview renders
#     python3 -I tools/animals/build_safari.py zebra_1 ...  # any step, only for these models
#     python3 -I tools/animals/build_safari.py check        # verify the written files
#
# Output (relative to the repo root):
#     game/assets/models/<name>.glb, <name>_far.glb
#     game/assets/plants/textures/safari_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/<name>.png, safari_lineup.png, safari_close.png, safari_far.png
#
# The animals use the textured plants' pipeline, exactly as the cattle do (tools/animals/build_cattle.py,
# tools/plants/build_plants.py have the conventions): Y up, metres, origin on the ground under the
# middle of the trunk, the head towards +X; one mesh / one primitive per .glb with POSITION, NORMAL
# (smooth), TEXCOORD_0, material "plant:safari", no images embedded; DirectX normal map;
# baseColorFactor = the mean linear colour of the atlas's opaque texels.
#
# How an animal is made (the cattle's way): the trunk, neck and head are one skin lofted through rings,
# each ring drawn in the side view by its point on the back line and its point on the belly line, its
# half width and how square it is (the elephant's skin runs on down its trunk). The neck and head rings
# turn about three joints to pose the head; the legs, tail, horns and tusks are tubes through their
# joints. Each coat is painted once, on the animal standing at rest: every texel knows where on that
# animal it lies, and the stripes, patches and bands are functions of that place, so they run unbroken
# from the trunk onto the tops of the leg tubes that lie on it (whose normals lean to the trunk's), and
# both poses of a species share its part of the atlas.
# Budget: 1800 triangles a zebra or a gazelle, 2400 a giraffe or an elephant. Everything is procedural
# with fixed seeds.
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
ATLAS = "safari"
S = 1024
INSET = 1.5  # texels kept clear of a region's edge

# The atlas's regions, in pixels (x0, y0, x1, y1). Each species has: body (trunk, neck and head: u from
# the tail to the muzzle, v round: belly, back, belly), fleg and hleg (u round, the inside of the leg on
# the left; v down to the hoof), tail, and its own small parts.
REG = {
    "zebra.body": (2, 2, 606, 322),
    "giraffe.body": (2, 330, 606, 650),
    "elephant.body": (2, 658, 606, 1022),
    "gazelle.body": (614, 2, 1022, 210),
    "zebra.fleg": (614, 218, 700, 418), "zebra.hleg": (706, 218, 800, 418), "zebra.tail": (806, 218, 836, 418),
    "zebra.mane": (842, 218, 1022, 290),     # u from the withers to the forelock, v across (the tips in the middle)
    "zebra.ear_out": (842, 298, 928, 354), "zebra.ear_in": (936, 298, 1022, 354),
    "gazelle.fleg": (614, 426, 672, 566), "gazelle.hleg": (678, 426, 742, 566), "gazelle.tail": (748, 426, 772, 566),
    "gazelle.horn": (778, 426, 820, 566),    # base at the top
    "gazelle.ear_out": (842, 362, 928, 418), "gazelle.ear_in": (936, 362, 1022, 418),
    "giraffe.fleg": (614, 574, 700, 794), "giraffe.hleg": (706, 574, 800, 794), "giraffe.tail": (806, 574, 836, 794),
    "giraffe.horn": (826, 426, 866, 566),    # an ossicone: its black top at the bottom
    "giraffe.mane": (842, 574, 1022, 610),
    "giraffe.ear_out": (842, 618, 928, 674), "giraffe.ear_in": (936, 618, 1022, 674),
    "elephant.fleg": (614, 802, 714, 1022), "elephant.hleg": (720, 802, 820, 1022), "elephant.tail": (826, 802, 852, 1022),
    "elephant.tusk": (858, 802, 886, 1022),  # the lip at the top
    "elephant.ear_out": (892, 682, 1022, 848),   # the back of an ear: the root on the left, the top at the top
    "elephant.ear_in": (892, 856, 1022, 1022),
}


def mix(a, b, t):
    a, b, t = np.asarray(a, np.float32), np.asarray(b, np.float32), np.asarray(t, np.float32)
    if (a.shape[-1:] == (3,) or b.shape[-1:] == (3,)) and t.ndim >= 1:
        t = t[..., None]
    return a + (b - a) * t


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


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


# ----------------------------------------------------------------------------------------------
# the species standing at rest: rings of the trunk-neck-head skin, joints, legs
# ----------------------------------------------------------------------------------------------
# A ring: Tx, Ty, Bx, By (its points on the back line and the belly line), half width, where the widest
# part is (0 top .. 1 bottom), squareness above and below it (2 = an ellipse), weights of the three
# joints. A head ring, in the head's own frame (d along the face from the poll to the muzzle, n square
# to it, towards the forehead; on measures that make the head 0.51 long): dT, top, dB, bottom, half
# width, widest, squareness above and below, weight of the poll joint.
# A leg station: x, y, radius fore and aft, radius across, z of the centre line. The first two stations
# are inside the trunk (the shoulder and the thigh lie on its side); 2 is the elbow or the stifle, 5 the
# knee or the hock, 7 the fetlock, 10 the sole.
class Species:
    def __init__(self, key, body, head, poll, face, hs, joints, fleg, hleg, tail, bumps=(), C=16, Cl=8, far_rows=(),
                 far_legs=((0, 5, 10), 3), budget=1800, far_budget=120, head_w=(1, 1, 1), u_head=1.7, cloven=True, view=1.0, head0=None):
        self.key = key
        self.poll, self.hs = np.array(poll, float), hs
        a = math.radians(face)
        self.ha = np.array([math.cos(a), math.sin(a)])
        self.hn = np.array([-self.ha[1], self.ha[0]])
        R = [tuple(r) for r in body]
        self.head0 = len(R)
        for (dt, t, db, b, w, h, eu, el, w3) in head:
            T, B = self.head_xy(dt, t), self.head_xy(db, b)
            R.append((T[0], T[1], B[0], B[1], w * hs, h, eu, el, 1, 1, w3))
        self.rings = np.array(R, float)
        if head0 is not None:
            self.head0 = head0   # (the elephant's head is drawn with the body's rings)
        self.nr = len(R)
        self.joints = [np.array(j, float) for j in joints]
        self.fleg, self.hleg, self.tail = np.array(fleg, float), np.array(hleg, float), np.array(tail, float)
        self.bumps = bumps
        self.C, self.Cl, self.far_rows, self.far_legs = C, Cl, list(far_rows), far_legs
        self.budget, self.far_budget, self.head_w, self.cloven, self.view = budget, far_budget, head_w, cloven, view
        # where each ring lies across the body region: by the skin's length, the head given more room
        c = (self.rings[:, 0:2] + self.rings[:, 2:4]) / 2
        self.arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
        seg = np.diff(self.arc)
        if head:
            seg[-2:] = 0.08 * hs   # the front of the muzzle, for the nostrils
            seg[self.head0 - 1:] *= u_head
        seg[0] *= 0.5
        u = np.concatenate([[0], np.cumsum(seg)])
        self.ring_u = u / u[-1]
        self.fleg_v, self.hleg_v = self.leg_v(self.fleg), self.leg_v(self.hleg)

    @staticmethod
    def leg_v(L):
        d = np.linalg.norm(np.diff(L[:, :2], axis=0), axis=1)
        d[-3:] *= 1.6  # room for the hoof
        v = np.concatenate([[0], np.cumsum(d)])
        return v / v[-1]

    def head_xy(self, d, n):
        return self.poll + (self.ha * d + self.hn * n) * self.hs

    def head_pt(self, d, n, z):
        p = self.head_xy(d, n)
        return np.array([p[0], p[1], z * self.hs])

    def ring_at(self, fr):
        """The ring at a place between two rings."""
        i0 = int(min(max(math.floor(fr), 0), self.nr - 2))
        f = fr - i0
        return self.rings[i0] * (1 - f) + self.rings[i0 + 1] * f

    def sculpt(self, P):
        """Bones and muscle under the skin: (x, y, |z|), radius, push (x, y, outwards)."""
        P = np.array(P, float)
        out = P.copy()
        sg = np.where(P[..., 2] >= 0, 1.0, -1.0)
        for c, r, d in self.bumps:
            q = P - np.array([c[0], c[1], 0.0])
            q[..., 2] = np.abs(P[..., 2]) - c[2]
            g = np.exp(-(q ** 2).sum(-1) / (r * r))
            out[..., 0] += g * d[0]
            out[..., 1] += g * d[1]
            out[..., 2] += g * d[2] * sg
        return out


_HORSE_HEAD = [
    (0.000, 0.000, 0.085, -0.235, 0.086, 0.30, 2.2, 1.9, 0.8),   # poll, the angle of the jaw
    (0.070, 0.016, 0.140, -0.262, 0.100, 0.26, 2.3, 1.8, 1),     # forehead, the deep cheek
    (0.150, 0.014, 0.200, -0.245, 0.102, 0.26, 2.3, 1.8, 1),     # eyes
    (0.240, 0.004, 0.275, -0.205, 0.084, 0.32, 2.2, 1.9, 1),     # face
    (0.330, -0.010, 0.350, -0.170, 0.068, 0.40, 2.2, 2.0, 1),
    (0.410, -0.022, 0.420, -0.152, 0.062, 0.45, 2.3, 2.2, 1),
    (0.470, -0.030, 0.470, -0.152, 0.064, 0.50, 2.5, 2.5, 1),    # muzzle
    (0.505, -0.048, 0.500, -0.146, 0.056, 0.50, 2.6, 2.8, 1),
    (0.518, -0.100, 0.518, -0.100, 0.0, 0.5, 2.0, 2.0, 1),       # the nose, drawn to a point
]
_GAZELLE_HEAD = [
    (0.000, 0.000, 0.100, -0.225, 0.108, 0.30, 2.2, 1.9, 0.8),
    (0.070, 0.022, 0.150, -0.240, 0.128, 0.26, 2.3, 1.8, 1),
    (0.150, 0.016, 0.210, -0.220, 0.128, 0.26, 2.3, 1.8, 1),     # eyes: a wide brow
    (0.240, -0.006, 0.280, -0.178, 0.092, 0.32, 2.2, 1.9, 1),
    (0.330, -0.026, 0.350, -0.152, 0.070, 0.40, 2.2, 2.0, 1),
    (0.410, -0.040, 0.420, -0.138, 0.060, 0.45, 2.3, 2.2, 1),
    (0.470, -0.050, 0.470, -0.136, 0.056, 0.50, 2.4, 2.4, 1),
    (0.505, -0.066, 0.500, -0.130, 0.046, 0.50, 2.5, 2.6, 1),
    (0.518, -0.100, 0.518, -0.100, 0.0, 0.5, 2.0, 2.0, 1),
]
_GIRAFFE_HEAD = [
    (0.000, 0.000, 0.090, -0.200, 0.086, 0.30, 2.2, 1.9, 0.8),
    (0.070, 0.026, 0.140, -0.218, 0.098, 0.26, 2.3, 1.8, 1),     # the boss of the forehead
    (0.150, 0.022, 0.200, -0.206, 0.098, 0.26, 2.3, 1.8, 1),     # eyes
    (0.240, 0.000, 0.275, -0.172, 0.078, 0.32, 2.2, 1.9, 1),
    (0.330, -0.020, 0.350, -0.146, 0.062, 0.40, 2.2, 2.0, 1),
    (0.410, -0.034, 0.420, -0.132, 0.054, 0.45, 2.3, 2.2, 1),
    (0.470, -0.044, 0.470, -0.132, 0.052, 0.50, 2.4, 2.4, 1),
    (0.505, -0.060, 0.500, -0.126, 0.044, 0.50, 2.5, 2.6, 1),
    (0.518, -0.096, 0.518, -0.096, 0.0, 0.5, 2.0, 2.0, 1),
]

ZEBRA = Species(
    "zebra",
    body=[
        (-0.660, 1.020, -0.660, 1.020, 0.0, 0.5, 2.0, 2.0, 0, 0, 0),      # 0  the rear, drawn to a point
        (-0.645, 1.165, -0.635, 0.860, 0.135, 0.35, 2.2, 1.9, 0, 0, 0),   # 1  buttocks
        (-0.580, 1.250, -0.560, 0.740, 0.228, 0.40, 2.0, 1.9, 0, 0, 0),   # 2  tailhead, thighs
        (-0.400, 1.305, -0.400, 0.690, 0.272, 0.42, 1.9, 2.0, 0, 0, 0),   # 3  croup
        (-0.200, 1.290, -0.200, 0.645, 0.288, 0.50, 1.9, 2.1, 0, 0, 0),   # 4  loin, flank
        (0.000, 1.255, 0.000, 0.625, 0.302, 0.55, 1.9, 2.2, 0, 0, 0),     # 5  belly
        (0.180, 1.258, 0.180, 0.635, 0.292, 0.55, 1.9, 2.1, 0, 0, 0),     # 6  ribs
        (0.330, 1.300, 0.340, 0.660, 0.248, 0.52, 1.7, 1.9, 0.05, 0, 0),  # 7  withers, girth
        (0.440, 1.318, 0.480, 0.700, 0.216, 0.50, 1.8, 1.6, 0.25, 0, 0),  # 8  shoulders
        (0.530, 1.370, 0.600, 0.820, 0.172, 0.48, 1.9, 1.5, 0.50, 0, 0),  # 9  front of the chest
        (0.605, 1.470, 0.700, 0.960, 0.136, 0.45, 2.0, 1.6, 0.78, 0.1, 0),  # 10 neck
        (0.685, 1.560, 0.790, 1.110, 0.113, 0.45, 2.0, 1.8, 0.95, 0.5, 0),  # 11
        (0.765, 1.640, 0.855, 1.250, 0.101, 0.42, 2.0, 1.9, 1, 0.9, 0),   # 12
        (0.832, 1.690, 0.890, 1.375, 0.095, 0.40, 2.1, 1.9, 1, 1, 0.35),  # 13 throat latch
    ],
    head=_HORSE_HEAD, poll=(0.870, 1.690), face=-52, hs=1.08,
    joints=[(0.50, 1.02), (0.70, 1.36), (0.85, 1.60)],
    fleg=[
        (0.360, 1.020, 0.130, 0.050, 0.110),   # 0 shoulder blade
        (0.370, 0.840, 0.125, 0.060, 0.150),   # 1 upper arm
        (0.345, 0.700, 0.095, 0.058, 0.165),   # 2 elbow
        (0.340, 0.600, 0.070, 0.052, 0.162),   # 3 forearm
        (0.345, 0.480, 0.052, 0.043, 0.155),   # 4
        (0.350, 0.405, 0.052, 0.046, 0.152),   # 5 knee
        (0.350, 0.270, 0.033, 0.029, 0.150),   # 6 cannon
        (0.350, 0.135, 0.042, 0.038, 0.150),   # 7 fetlock
        (0.365, 0.085, 0.035, 0.034, 0.150),   # 8 pastern
        (0.378, 0.045, 0.046, 0.044, 0.150),   # 9 coronet
        (0.390, 0.000, 0.054, 0.050, 0.150),   # 10 sole
    ],
    hleg=[
        (-0.360, 1.080, 0.200, 0.060, 0.120),  # 0 hip
        (-0.360, 0.900, 0.215, 0.075, 0.160),  # 1 thigh
        (-0.330, 0.740, 0.185, 0.075, 0.180),  # 2 stifle
        (-0.390, 0.630, 0.120, 0.060, 0.180),  # 3 gaskin
        (-0.470, 0.540, 0.075, 0.048, 0.170),  # 4
        (-0.510, 0.475, 0.066, 0.046, 0.164),  # 5 hock
        (-0.485, 0.310, 0.038, 0.031, 0.158),  # 6 cannon
        (-0.465, 0.140, 0.043, 0.039, 0.156),  # 7 fetlock
        (-0.450, 0.085, 0.035, 0.034, 0.156),  # 8 pastern
        (-0.437, 0.045, 0.046, 0.044, 0.156),  # 9 coronet
        (-0.425, 0.000, 0.054, 0.050, 0.156),  # 10 sole
    ],
    tail=[(-0.600, 1.235, 0.036), (-0.672, 1.170, 0.030), (-0.705, 1.000, 0.024), (-0.705, 0.850, 0.026),
          (-0.702, 0.720, 0.042), (-0.698, 0.580, 0.046), (-0.694, 0.480, 0.030), (-0.690, 0.420, 0.0)],
    bumps=[((0.50, 0.92, 0.17), 0.10, (0.015, 0.0, 0.022)),    # point of the shoulder
           ((-0.36, 1.20, 0.22), 0.14, (0.0, 0.008, 0.016)),   # the round croup
           ((0.20, 1.26, 0.0), 0.12, (0.0, -0.010, 0.0))],     # the dip behind the withers
    C=20, Cl=8, far_rows=(0, 2, 5, 8, 11, 14, 18, 22), cloven=False, view=0.95)

GAZELLE = Species(
    "gazelle",
    body=[
        (-0.345, 0.560, -0.345, 0.560, 0.0, 0.5, 2.0, 2.0, 0, 0, 0),      # 0
        (-0.336, 0.628, -0.330, 0.480, 0.056, 0.35, 2.2, 1.9, 0, 0, 0),   # 1  buttocks
        (-0.300, 0.668, -0.285, 0.436, 0.092, 0.42, 2.0, 1.9, 0, 0, 0),   # 2  tailhead, thighs
        (-0.200, 0.678, -0.200, 0.428, 0.104, 0.45, 1.9, 2.0, 0, 0, 0),   # 3  croup
        (-0.090, 0.664, -0.090, 0.408, 0.110, 0.52, 1.9, 2.1, 0, 0, 0),   # 4  loin: the tucked-up flank
        (0.020, 0.654, 0.020, 0.392, 0.112, 0.55, 1.9, 2.1, 0, 0, 0),     # 5
        (0.110, 0.654, 0.110, 0.386, 0.105, 0.55, 1.9, 2.0, 0, 0, 0),     # 6  ribs
        (0.180, 0.664, 0.190, 0.390, 0.090, 0.50, 1.8, 1.9, 0, 0, 0),     # 7  withers
        (0.235, 0.678, 0.262, 0.418, 0.078, 0.48, 1.8, 1.6, 0.2, 0, 0),   # 8  shoulders
        (0.275, 0.712, 0.316, 0.505, 0.062, 0.45, 1.9, 1.6, 0.5, 0, 0),   # 9  front of the chest
        (0.303, 0.760, 0.352, 0.592, 0.052, 0.45, 2.0, 1.7, 0.8, 0.2, 0),  # 10 neck
        (0.326, 0.805, 0.378, 0.668, 0.046, 0.45, 2.0, 1.8, 1, 0.6, 0),   # 11
        (0.346, 0.845, 0.397, 0.730, 0.043, 0.42, 2.0, 1.9, 1, 0.95, 0),  # 12
        (0.362, 0.875, 0.410, 0.772, 0.042, 0.40, 2.1, 1.9, 1, 1, 0.4),   # 13 throat latch
    ],
    head=_GAZELLE_HEAD, poll=(0.374, 0.893), face=-40, hs=0.40,
    joints=[(0.25, 0.52), (0.318, 0.69), (0.366, 0.835)],
    fleg=[
        (0.185, 0.540, 0.060, 0.025, 0.045),
        (0.190, 0.460, 0.058, 0.028, 0.060),
        (0.176, 0.390, 0.040, 0.026, 0.068),   # 2 elbow
        (0.172, 0.330, 0.028, 0.021, 0.068),
        (0.175, 0.260, 0.019, 0.016, 0.066),
        (0.178, 0.215, 0.020, 0.018, 0.065),   # 5 knee
        (0.178, 0.140, 0.0115, 0.0105, 0.064),
        (0.178, 0.058, 0.0145, 0.0135, 0.064),  # 7 fetlock
        (0.186, 0.035, 0.012, 0.012, 0.064),
        (0.192, 0.018, 0.016, 0.015, 0.064),
        (0.198, 0.000, 0.018, 0.016, 0.064),
    ],
    hleg=[
        (-0.190, 0.570, 0.100, 0.030, 0.050),
        (-0.190, 0.490, 0.105, 0.036, 0.068),
        (-0.165, 0.410, 0.085, 0.034, 0.078),  # 2 stifle
        (-0.200, 0.350, 0.050, 0.026, 0.078),
        (-0.250, 0.290, 0.028, 0.019, 0.074),
        (-0.275, 0.255, 0.025, 0.018, 0.071),  # 5 hock
        (-0.262, 0.160, 0.0125, 0.011, 0.069),
        (-0.250, 0.060, 0.0145, 0.0135, 0.068),
        (-0.243, 0.035, 0.012, 0.012, 0.068),
        (-0.237, 0.018, 0.016, 0.015, 0.068),
        (-0.231, 0.000, 0.018, 0.016, 0.068),
    ],
    tail=[(-0.318, 0.652, 0.014), (-0.345, 0.628, 0.014), (-0.360, 0.585, 0.015), (-0.366, 0.540, 0.014),
          (-0.368, 0.500, 0.010), (-0.369, 0.475, 0.0)],
    bumps=[((0.265, 0.50, 0.062), 0.05, (0.006, 0.0, 0.008))],
    C=20, Cl=8, far_rows=(0, 2, 5, 8, 11, 14, 18, 22), view=0.62)

GIRAFFE = Species(
    "giraffe",
    body=[
        (-0.930, 2.100, -0.930, 2.100, 0.0, 0.5, 2.0, 2.0, 0, 0, 0),      # 0
        (-0.915, 2.300, -0.900, 1.950, 0.150, 0.35, 2.2, 1.9, 0, 0, 0),   # 1  buttocks
        (-0.850, 2.420, -0.800, 1.840, 0.295, 0.40, 2.0, 1.9, 0, 0, 0),   # 2  tailhead
        (-0.620, 2.510, -0.600, 1.800, 0.355, 0.42, 1.9, 2.0, 0, 0, 0),   # 3  croup
        (-0.350, 2.610, -0.350, 1.760, 0.362, 0.50, 1.9, 2.1, 0, 0, 0),   # 4  loin: the back climbs
        (-0.080, 2.730, -0.080, 1.720, 0.385, 0.55, 1.9, 2.1, 0, 0, 0),   # 5
        (0.160, 2.850, 0.180, 1.690, 0.380, 0.55, 1.8, 2.0, 0, 0, 0),     # 6  ribs
        (0.320, 2.950, 0.420, 1.700, 0.340, 0.55, 1.7, 1.9, 0, 0, 0),     # 7  the deep chest
        (0.430, 3.020, 0.660, 1.790, 0.295, 0.50, 1.7, 1.7, 0.1, 0, 0),   # 8  withers
        (0.510, 3.090, 0.860, 2.030, 0.245, 0.48, 1.8, 1.6, 0.35, 0, 0),  # 9  front of the chest
        (0.610, 3.230, 1.020, 2.360, 0.215, 0.46, 1.9, 1.7, 0.7, 0, 0),   # 10 the root of the neck
        (0.800, 3.500, 1.220, 2.860, 0.180, 0.45, 2.0, 1.8, 1, 0.1, 0),   # 11 neck
        (1.010, 3.770, 1.400, 3.330, 0.146, 0.45, 2.0, 1.9, 1, 0.5, 0),   # 12
        (1.230, 4.050, 1.540, 3.720, 0.120, 0.45, 2.0, 1.9, 1, 0.9, 0),   # 13
        (1.440, 4.320, 1.660, 4.050, 0.102, 0.42, 2.0, 1.9, 1, 1, 0),     # 14
        (1.630, 4.560, 1.765, 4.320, 0.090, 0.40, 2.1, 1.9, 1, 1, 0.4),   # 15 throat latch
    ],
    head=_GIRAFFE_HEAD, poll=(1.660, 4.600), face=-28, hs=1.215,
    joints=[(0.72, 2.75), (1.12, 3.60), (1.64, 4.46)],
    fleg=[
        (0.500, 2.450, 0.260, 0.080, 0.140),
        (0.520, 2.100, 0.240, 0.100, 0.200),
        (0.500, 1.800, 0.170, 0.100, 0.235),   # 2 elbow
        (0.490, 1.550, 0.115, 0.085, 0.235),
        (0.490, 1.200, 0.078, 0.066, 0.228),
        (0.495, 0.990, 0.088, 0.076, 0.225),   # 5 knee
        (0.495, 0.600, 0.050, 0.044, 0.222),
        (0.495, 0.200, 0.066, 0.058, 0.220),   # 7 fetlock
        (0.515, 0.120, 0.055, 0.052, 0.220),
        (0.535, 0.065, 0.078, 0.070, 0.220),
        (0.550, 0.000, 0.092, 0.078, 0.220),
    ],
    hleg=[
        (-0.600, 2.250, 0.300, 0.080, 0.140),
        (-0.600, 2.000, 0.310, 0.100, 0.200),
        (-0.550, 1.760, 0.250, 0.100, 0.235),  # 2 stifle
        (-0.620, 1.520, 0.160, 0.085, 0.235),
        (-0.730, 1.250, 0.095, 0.066, 0.225),
        (-0.790, 1.070, 0.092, 0.068, 0.220),  # 5 hock
        (-0.755, 0.650, 0.052, 0.044, 0.215),
        (-0.725, 0.200, 0.064, 0.056, 0.212),
        (-0.705, 0.120, 0.054, 0.050, 0.212),
        (-0.688, 0.065, 0.076, 0.068, 0.212),
        (-0.672, 0.000, 0.090, 0.076, 0.212),
    ],
    tail=[(-0.890, 2.370, 0.046), (-0.972, 2.250, 0.035), (-1.005, 1.950, 0.022), (-1.005, 1.650, 0.018),
          (-1.002, 1.450, 0.032), (-0.998, 1.250, 0.052), (-0.992, 1.080, 0.036), (-0.988, 0.980, 0.0)],
    bumps=[((0.80, 2.10, 0.20), 0.22, (0.03, 0.0, 0.035)),     # point of the shoulder
           ((-0.62, 2.42, 0.26), 0.18, (0.0, 0.015, 0.02)),    # hip bones
           ((0.45, 2.60, 0.26), 0.3, (0.0, 0.0, 0.03))],       # shoulder blade
    C=20, Cl=10, far_rows=(0, 2, 5, 8, 10, 13, 17, 20, 24), budget=2400, far_budget=140, view=2.3)

# The elephant's skin runs from the rump over the head and down the trunk: past the brow the rings'
# "back" point is the front of the trunk and their "belly" point its rear. Its joints: the neck, the root
# of the trunk and the trunk's middle.
ELEPHANT = Species(
    "elephant",
    body=[
        (-1.570, 1.720, -1.570, 1.720, 0.0, 0.5, 2.0, 2.0, 0, 0, 0),      # 0
        (-1.550, 2.020, -1.510, 1.480, 0.280, 0.40, 2.2, 1.9, 0, 0, 0),   # 1  buttocks
        (-1.400, 2.260, -1.340, 1.340, 0.500, 0.42, 2.0, 1.9, 0, 0, 0),   # 2  the steep rump
        (-1.040, 2.470, -1.040, 1.280, 0.610, 0.45, 1.9, 2.0, 0, 0, 0),   # 3  hips
        (-0.640, 2.500, -0.640, 1.210, 0.690, 0.52, 1.9, 2.2, 0, 0, 0),   # 4
        (-0.190, 2.430, -0.190, 1.170, 0.735, 0.56, 1.9, 2.3, 0, 0, 0),   # 5  the hollow of the back, the belly
        (0.240, 2.470, 0.240, 1.190, 0.700, 0.55, 1.8, 2.2, 0, 0, 0),     # 6
        (0.600, 2.600, 0.620, 1.250, 0.600, 0.50, 1.7, 1.9, 0, 0, 0),     # 7  shoulders
        (0.850, 2.590, 0.920, 1.330, 0.520, 0.45, 1.8, 1.7, 0.2, 0, 0),   # 8
        (1.030, 2.520, 1.140, 1.450, 0.450, 0.42, 1.9, 1.7, 0.6, 0, 0),   # 9  neck
        (1.180, 2.630, 1.300, 1.500, 0.420, 0.40, 2.0, 1.7, 1, 0, 0),     # 10 the back of the skull
        (1.360, 2.730, 1.460, 1.470, 0.410, 0.40, 2.0, 1.7, 1, 0, 0),     # 11 crown; the jaw
        (1.580, 2.660, 1.560, 1.450, 0.385, 0.45, 2.0, 1.7, 1, 0, 0),     # 12 forehead; the chin
        (1.780, 2.420, 1.620, 1.490, 0.340, 0.45, 2.0, 1.6, 1, 0, 0),     # 13 brow; the lip
        (1.930, 2.100, 1.660, 1.660, 0.285, 0.45, 2.0, 1.8, 1, 0.5, 0),   # 14 the root of the trunk; the mouth
        (2.020, 1.820, 1.710, 1.620, 0.235, 0.50, 2.0, 2.0, 1, 1, 0),     # 15 trunk
        (2.060, 1.500, 1.770, 1.420, 0.185, 0.50, 2.0, 2.0, 1, 1, 0),     # 16
        (2.060, 1.150, 1.800, 1.120, 0.152, 0.50, 2.0, 2.0, 1, 1, 0.4),   # 17
        (2.035, 0.800, 1.810, 0.800, 0.128, 0.50, 2.0, 2.0, 1, 1, 0.9),   # 18
        (2.000, 0.450, 1.810, 0.470, 0.108, 0.50, 2.0, 2.0, 1, 1, 1),     # 19
        (1.965, 0.180, 1.815, 0.200, 0.090, 0.50, 2.0, 2.0, 1, 1, 1),     # 20
        (1.940, 0.045, 1.825, 0.060, 0.074, 0.50, 2.0, 2.0, 1, 1, 1),     # 21
        (1.885, 0.020, 1.885, 0.020, 0.0, 0.5, 2.0, 2.0, 1, 1, 1),        # 22 the tip
    ],
    head=[], poll=(1.36, 2.73), face=-15, hs=1.0,
    joints=[(1.00, 2.00), (1.86, 1.88), (1.92, 0.98)],
    fleg=[
        (0.620, 2.050, 0.340, 0.120, 0.300),
        (0.630, 1.650, 0.330, 0.160, 0.400),
        (0.620, 1.300, 0.270, 0.190, 0.440),   # 2 elbow
        (0.610, 1.050, 0.225, 0.190, 0.440),
        (0.610, 0.750, 0.195, 0.175, 0.435),
        (0.615, 0.450, 0.185, 0.170, 0.430),   # 5 wrist
        (0.620, 0.280, 0.185, 0.175, 0.430),
        (0.625, 0.150, 0.205, 0.190, 0.430),   # 7
        (0.630, 0.090, 0.225, 0.205, 0.430),
        (0.635, 0.040, 0.235, 0.215, 0.430),
        (0.635, 0.000, 0.225, 0.205, 0.430),
    ],
    hleg=[
        (-1.010, 2.000, 0.360, 0.120, 0.320),
        (-1.010, 1.600, 0.370, 0.160, 0.420),
        (-0.970, 1.280, 0.310, 0.190, 0.460),
        (-0.930, 1.020, 0.240, 0.185, 0.460),  # 3 knee
        (-0.960, 0.780, 0.200, 0.170, 0.455),
        (-1.000, 0.520, 0.175, 0.160, 0.450),
        (-1.020, 0.320, 0.165, 0.155, 0.450),  # 6 ankle
        (-1.010, 0.160, 0.185, 0.175, 0.450),
        (-1.000, 0.090, 0.205, 0.190, 0.450),
        (-0.995, 0.040, 0.215, 0.200, 0.450),
        (-0.995, 0.000, 0.205, 0.190, 0.450),
    ],
    tail=[(-1.520, 2.080, 0.060), (-1.615, 1.950, 0.050), (-1.655, 1.600, 0.035), (-1.655, 1.250, 0.028),
          (-1.652, 1.000, 0.030), (-1.648, 0.850, 0.052), (-1.644, 0.720, 0.034), (-1.640, 0.660, 0.0)],
    bumps=[((-0.98, 2.36, 0.40), 0.26, (0.0, 0.02, 0.035)),    # hip bones
           ((0.62, 2.20, 0.42), 0.34, (0.0, 0.0, 0.04)),       # shoulder blades
           ((-0.20, 2.44, 0.0), 0.30, (0.0, -0.03, 0.0)),      # the saddle of the back
           ((1.50, 2.42, 0.35), 0.16, (0.0, 0.0, -0.045)),     # the hollow temples
           ((1.40, 2.70, 0.20), 0.16, (0.0, 0.03, 0.01)),      # the twin domes of the skull
           ((1.72, 2.10, 0.30), 0.10, (0.01, 0.0, 0.02))],     # the eye's socket
    C=20, Cl=10, far_rows=(0, 2, 5, 8, 11, 13, 15, 18, 22), far_legs=((0, 10), 4), budget=2400, far_budget=140,
    head_w=(1, 0, 0), u_head=1.0, cloven=False, view=1.75, head0=10)

SPECIES = {sp.key: sp for sp in (ZEBRA, GAZELLE, GIRAFFE, ELEPHANT)}
MODELS = ["zebra_0", "zebra_1", "gazelle_0", "gazelle_1", "giraffe_0", "giraffe_1", "elephant_0", "elephant_1"]


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
class Paint:
    def __init__(self):
        self.col = np.zeros((S, S, 3), np.float32)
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


def wave3(x, y, z, seed, freq, n=10):
    """Smooth noise (zero mean, about unit std) of a place on the animal, `freq` waves a metre: the same
    wherever two surfaces meet, whichever region of the atlas they are painted in."""
    rng = np.random.default_rng(seed)
    out = np.zeros(np.broadcast(x, y, z).shape, np.float32)
    for _ in range(n):
        d = rng.normal(size=3)
        d *= 2 * math.pi * freq * rng.uniform(0.6, 1.6) / np.linalg.norm(d)
        out += np.sin(x * d[0] + y * d[1] + z * d[2] + rng.uniform(0, 2 * math.pi))
    return out * math.sqrt(2.0 / n)


class Field:
    pass


def skin_field(pt, sp):
    """Where on the animal at rest each texel of the body region lies."""
    F = Field()
    F.sl, U, Vv = pt.region(sp.key + ".body")
    h, w = U.shape
    fr = np.interp(U[0], sp.ring_u, np.arange(sp.nr))  # ring number of each column
    i0 = np.clip(np.floor(fr).astype(int), 0, sp.nr - 2)
    f = (fr - i0)[:, None]
    par = sp.rings[i0] * (1 - f) + sp.rings[i0 + 1] * f
    theta = -math.pi + 2 * math.pi * Vv[:, 0]
    P = sp.sculpt(ring_points(par, theta)).transpose(1, 0, 2).astype(np.float32)  # (h, w, 3)
    F.X, F.Y, F.Z = P[..., 0], P[..., 1], P[..., 2]
    F.A = np.abs(F.Z)
    F.FR = np.broadcast_to(fr[None, :], (h, w))
    F.ARC = np.broadcast_to(np.interp(fr, np.arange(sp.nr), sp.arc)[None, :].astype(np.float32), (h, w))
    TH = np.broadcast_to(theta[:, None], (h, w))
    F.side, F.top = np.abs(np.sin(TH)), np.cos(TH)
    F.hm = smoothstep(sp.head0 - 1.0, sp.head0 + 0.5, F.FR)
    F.d = ((F.X - sp.poll[0]) * sp.ha[0] + (F.Y - sp.poll[1]) * sp.ha[1]) / sp.hs
    F.n = ((F.X - sp.poll[0]) * sp.hn[0] + (F.Y - sp.poll[1]) * sp.hn[1]) / sp.hs
    F.zh = F.Z / sp.hs
    F.h, F.w, F.sp = h, w, sp
    return F


def leg_field(pt, sp, which):
    """Where each texel of a leg region lies, on a leg of the +Z side."""
    F = Field()
    L, LV = (sp.fleg, sp.fleg_v) if which == "fleg" else (sp.hleg, sp.hleg_v)
    F.sl, U, Vv = pt.region(sp.key + "." + which)
    F.h, F.w = U.shape
    st = [np.interp(Vv[:, 0], LV, L[:, i])[:, None].astype(np.float32) for i in range(5)]
    phi = (U - 0.5) * 2 * math.pi
    F.X = st[0] + st[2] * np.cos(phi)
    F.Y = st[1] + 0 * U
    F.A = st[4] + st[3] * np.sin(phi)
    F.front = np.cos(phi)                                # 1 at the front of the leg, -1 behind
    F.inner = smoothstep(0.05, -0.75, np.sin(phi))       # 1 on the inside
    F.U, F.V = U, Vv
    F.sp = sp
    return F


def paint_eye(F, col, hgt, rough, c, a, b, ring=None, lid=rgb(30, 24, 22)):
    """A dark, wet eye at c (x, y on the animal at rest), a long and b high, with lids."""
    sp = F.sp
    ex, ey = F.X - c[0], F.Y - c[1]
    ed, en = ex * sp.ha[0] + ey * sp.ha[1], ex * sp.hn[0] + ey * sp.hn[1]
    e = np.sqrt((ed / a) ** 2 + ((en - 0.25 * ed) / b) ** 2) + 10 * (F.side < 0.35) + 10 * (F.hm < 0.5)
    if ring is not None:
        col = mix(col, ring[0], ring[1] * smoothstep(2.3, 1.4, e))
    col = mix(col, lid, smoothstep(1.5, 1.1, e))
    ball = smoothstep(1.0, 0.82, e)
    col = mix(col, rgb(16, 12, 11), ball)
    glint = np.exp(-(((ed + 0.26 * a) / (0.18 * a)) ** 2 + ((en - 0.3 * b) / (0.2 * b)) ** 2)) * (e < 1.2)
    col = mix(col, rgb(205, 210, 220), 0.8 * glint)
    rough[...] = mix(rough, 0.12, ball)
    hgt += 3.0 * smoothstep(1.5, 0.3, e)
    return col, ball


def hoof(F, col, hgt, rough, rng, top, colour, cloven):
    """The hoof below `top` (metres): horn with a grain, cloven in front and behind."""
    h, w = F.h, F.w
    hf = smoothstep(top * 1.08, top * 0.92, F.Y + 0.08 * top * np.sin(F.U * 2 * math.pi * 9))
    grain = fbm(rng, h, w, 1.0, 6.0, 1.0, 0.12)
    col = mix(col, colour * (1 + 0.16 * grain[..., None]), hf)
    if cloven:
        cleft = np.exp(-((F.U - 0.5) / 0.02) ** 2) * hf
        cleft = np.maximum(cleft, 0.7 * np.exp(-((np.minimum(F.U, 1 - F.U)) / 0.02) ** 2) * hf)
        col = mix(col, rgb(12, 10, 9), 0.9 * cleft)
        hgt[...] = hgt * (1 - hf) + hf * (0.6 * grain - 3.0 * cleft)
    else:
        hgt[...] = hgt * (1 - hf) + hf * 0.6 * grain
    rough[...] = mix(rough, 0.55, hf)
    return col


def ear_paint(pt, rng, key, back, inside, edge, tip=None):
    """An ear's two faces: the back in the coat's colour with a pale or dark edge, the inside pale and hairy."""
    for face in ("ear_out", "ear_in"):
        sl, U, Vv = pt.region(key + "." + face)
        h, w = U.shape
        hs, mott = hair(rng, h, w, True, 0.6)
        e = np.clip(smoothstep(0.30, 0.48, np.abs(Vv - 0.5)) + smoothstep(0.8, 1.0, U), 0, 1)
        if face == "ear_out":
            col = mix(back, edge, 0.6 * e)
            if tip is not None:
                col = mix(col, tip, smoothstep(0.62, 0.8, U))
        else:
            col = mix(inside, inside * 0.72, 0.7 * smoothstep(0.34, 0.05, np.abs(Vv - 0.5)) * smoothstep(0.75, 0.1, U))
            col = mix(col, edge, 0.8 * smoothstep(0.36, 0.5, np.abs(Vv - 0.5)))
            if tip is not None:
                col = mix(col, tip, 0.7 * smoothstep(0.7, 0.9, U))
        col = col * (1 + 0.06 * hs + 0.04 * mott)[..., None]
        pt.put(key + "." + face, col, 0.6 * hs, np.full((h, w), 0.85, np.float32),
               None if face == "ear_out" else 1 - 0.35 * smoothstep(0.6, 0.0, U))


# ---------------------------------------------------------------- zebra
Z_WHITE, Z_BLACK, Z_SHADOW, Z_MUZZLE = rgb(234, 228, 212), rgb(32, 28, 27), rgb(158, 126, 92), rgb(40, 33, 31)
Z_PIVOT = (-0.13, 0.67)   # the flank, in front of the stifle: the rump's stripes fan out from here


def zebra_phase(x, y, z, s=None):
    """The stripes' count at a place on the zebra at rest (a whole number at the middle of each white one).
    Upright on the barrel (counted along s: x, or the skin's length up the neck); behind the flank they
    fan about a pivot, slanting ever further back until they lie level across the thigh, and close up
    down the hind leg; on the foreleg they turn level below the shoulder."""
    s = x if s is None else s
    xp, yp = Z_PIVOT
    per, k, leg = 0.125, 3.0, 0.062
    g = smoothstep(0.17, 0.25, x) * smoothstep(1.0, 0.9, y)   # the foreleg's zone
    se = 0.35 + (s - 0.35) * (1 - g * smoothstep(0.86, 0.58, y))
    r = np.maximum(0.80 - y, 0)
    pf = se / per + g * (r * r / (r + 0.05)) / leg
    dx, dy = np.maximum(xp - x, 1e-4), y - yp
    beta = np.arctan2(dx, np.maximum(dy, 0))
    t = np.maximum(-dy, 0)
    r0 = k / np.maximum(dx, 0.10)
    ph = xp / per - k * beta - t * (r0 + (1 / leg - r0) * smoothstep(0.0, 0.35, t))
    ph = ph + 5.0 * (0.20 - z) * smoothstep(-0.50, -0.64, x) * smoothstep(0.70, 0.85, y)   # chevrons down to the tail
    return np.where(x < xp, ph, pf) + 0.13 * wave3(x, y, z, 11, 2.2) + 0.05 * wave3(x, y, z, 12, 6.0)


def zebra_coat(x, y, z, s=None):
    p = zebra_phase(x, y, z, s)
    tri = np.abs(2 * (p - np.floor(p)) - 1)          # 0 in the middle of a white stripe, 1 of a black one
    broad = smoothstep(-0.05, -0.35, x) * smoothstep(0.62, 0.80, y)     # the rump: the black a little broader
    blk = smoothstep(0.42 - 0.06 * broad, 0.56 - 0.06 * broad, tri)
    shadow = smoothstep(0.16, 0.04, tri) * broad
    col = mix(Z_WHITE, Z_SHADOW, 0.55 * shadow)
    return mix(col, Z_BLACK, blk), blk


def paint_zebra(pt, rng):
    sp = ZEBRA
    F = skin_field(pt, sp)
    h, w = F.h, F.w
    hs, mott = hair(rng, h, w, True)
    # up the neck the stripes are counted along the skin, and stand closer
    s = mix(F.X, sp.rings[8, [0, 2]].mean() + (F.ARC - sp.arc[8]) * 1.35, smoothstep(8.0, 9.5, F.FR))
    col, blk = zebra_coat(F.X, F.Y, F.A, s)
    trunk = smoothstep(9.0, 8.0, F.FR)
    under = smoothstep(-0.80, -0.96, F.top) * trunk
    col = mix(col, Z_WHITE * 0.96, 0.85 * under)                                    # the belly
    dorsal = smoothstep(0.984, 0.996, F.top) * smoothstep(8.6, 7.6, F.FR)
    col = mix(col, Z_BLACK, dorsal)                                                 # the stripe along the spine
    hgt = np.zeros((h, w), np.float32)
    rough = np.full((h, w), 0.80, np.float32)
    ao = 1 - 0.45 * smoothstep(-0.35, -0.95, F.top) * trunk
    col = col * (1 - 0.10 * smoothstep(-0.35, -0.95, F.top) * trunk)[..., None]
    # the head: fine stripes down the face and along the cheeks, a dark muzzle with a brown wash above it
    d, n, hm = F.d, F.n, F.hm
    hp = np.where(F.top > 0.45, np.abs(F.zh) / 0.021 + 0.25, (n + 0.42 * d) / 0.046) + 0.10 * wave3(F.X, F.Y, F.A, 13, 9.0)
    htri = np.abs(2 * (hp - np.floor(hp)) - 1)
    hcol = mix(Z_WHITE, Z_BLACK, smoothstep(0.42, 0.58, htri))
    col = mix(col, hcol, hm)
    col = mix(col, Z_SHADOW, 0.55 * hm * smoothstep(0.30, 0.38, d))
    muz = hm * smoothstep(0.375, 0.435, d)
    wet = fbm(rng, h, w, 1.5, 12.0)
    col = mix(col, Z_MUZZLE * (1 + 0.10 * wet[..., None]), muz)
    rough = mix(rough, 0.5, muz * smoothstep(0.46, 0.50, d))
    mouth = hm * np.exp(-((n + 0.128) / 0.005) ** 2) * smoothstep(0.375, 0.41, d) * smoothstep(0.2, 0.6, F.side + (d > 0.49))
    col = mix(col, rgb(12, 10, 10), 0.85 * mouth)
    hgt -= 1.5 * mouth
    nostril = hm * np.clip(1.25 - np.sqrt(((np.abs(F.zh) - 0.034) / 0.016) ** 2 + ((n + 0.075) / 0.014) ** 2 + ((d - 0.488) / 0.03) ** 2), 0, 1)
    nostril = smoothstep(0.0, 0.35, nostril)
    col = mix(col, rgb(8, 6, 6), nostril)
    hgt -= 2.5 * nostril
    col, ball = paint_eye(F, col, hgt, rough, sp.head_xy(0.165, -0.052), 0.024 * sp.hs, 0.016 * sp.hs, ring=(Z_BLACK, 0.8))
    hairy = 1 - np.maximum(muz * 0.5, ball)
    col = col * (1 + (0.022 * hs + 0.035 * mott) * hairy)[..., None]
    hgt += 0.12 * hs * hairy
    pt.put("zebra.body", col, hgt, rough, ao)

    for which in ("fleg", "hleg"):
        L = leg_field(pt, sp, which)
        hs, mott = hair(rng, L.h, L.w, False)
        col, blk = zebra_coat(L.X, L.Y, L.A)
        col = mix(col, Z_WHITE, 0.35 * L.inner * smoothstep(0.75, 0.45, L.Y))
        col = mix(col, Z_BLACK, smoothstep(0.075, 0.060, L.Y))        # the black ring above the hoof
        hgt = 0.12 * hs
        rough = np.full((L.h, L.w), 0.80, np.float32)
        ao = 1 - 0.35 * L.inner * smoothstep(0.45, 0.8, L.Y)
        col = col * (1 + 0.022 * hs + 0.035 * mott)[..., None]
        dn = fbm(rng, L.h, L.w, 2.0, 3.0)
        dust = np.clip(smoothstep(0.30, 0.04, L.Y) * (0.30 + 0.25 * dn), 0, 0.6)
        col = mix(col, EARTH * 0.9, dust)
        col = hoof(L, col, hgt, rough, rng, 0.050, rgb(52, 48, 46), False)
        pt.put("zebra." + which, col, hgt, rough, ao)

    # tail: striped at the root, then the long black switch
    sl, U, Vv = pt.region("zebra.tail")
    h, w = U.shape
    hs, mott = hair(rng, h, w, False)
    bars = smoothstep(0.35, 0.65, np.abs(2 * ((Vv * 9.0) % 1.0) - 1))
    sw = smoothstep(0.36, 0.50, Vv)
    col = mix(mix(Z_WHITE, Z_BLACK, bars), Z_BLACK, sw)
    col = mix(col, Z_BLACK, np.exp(-((U - 0.5) / 0.08) ** 2))      # the spine's stripe runs on down the tail
    col = col * (1 + (0.05 + 0.12 * sw) * hs)[..., None]
    pt.put("zebra.tail", col, (0.5 + 1.6 * sw) * hs, np.full((h, w), 0.82, np.float32))
    # mane: the neck's stripes carried up into it, the tips dark
    sl, U, Vv = pt.region("zebra.mane")
    h, w = U.shape
    hs = fbm(rng, h, w, 1.0, 6.0, 1.0, 0.10)
    fr = Z_MANE[0] + U * (Z_MANE[1] - Z_MANE[0])
    par = np.array([sp.ring_at(f) for f in fr[0]])
    arc = np.interp(fr[0], np.arange(sp.nr), sp.arc)
    s = mix(par[:, 0], sp.rings[8, [0, 2]].mean() + (arc - sp.arc[8]) * 1.35, smoothstep(8.0, 9.5, fr[0]))
    col1, _ = zebra_coat(par[:, 0].astype(np.float32), par[:, 1].astype(np.float32), 0 * par[:, 0].astype(np.float32), s.astype(np.float32))
    col = np.broadcast_to(col1[None, :, :], (h, w, 3)).copy()
    col = mix(col, hcol_mane(fr, U), smoothstep(sp.head0 - 1.0, sp.head0 + 0.3, fr))
    tipness = 1 - np.abs(2 * Vv - 1)
    col = mix(col, Z_BLACK, 0.55 * smoothstep(0.72, 0.98, tipness))
    col = col * (1 + 0.10 * hs)[..., None]
    pt.put("zebra.mane", col, 1.4 * hs, np.full((h, w), 0.85, np.float32), 0.75 + 0.25 * tipness)
    ear_paint(pt, rng, "zebra", Z_WHITE * 0.97, rgb(214, 200, 180), Z_BLACK, tip=Z_BLACK)


def hcol_mane(fr, U):
    """The forelock: black and white locks."""
    t = np.abs(2 * ((fr * 2.4) % 1.0) - 1)
    return mix(Z_WHITE, Z_BLACK, smoothstep(0.35, 0.6, t))


Z_MANE = (8.2, 15.4)   # the mane's ends, in rings: behind the withers .. the forelock


# ---------------------------------------------------------------- gazelle
G_FAWN, G_RUFOUS, G_BUFF, G_WHITE, G_BLACK = rgb(198, 146, 88), rgb(170, 108, 60), rgb(224, 190, 138), rgb(240, 234, 222), rgb(30, 26, 24)


def gazelle_coat(x, y, z):
    """The gazelle's side at rest: fawn, redder along the back; behind the elbow the black flank band
    over the white belly, a buff band above it; the white rump edged with a black streak."""
    col = mix(G_FAWN, G_RUFOUS, 0.55 * smoothstep(0.56, 0.67, y) * smoothstep(0.30, 0.20, x))
    yb = 0.468 + 0.050 * smoothstep(0.12, -0.14, x) + 0.004 * wave3(x, y, z, 21, 5.0)   # the band's middle
    span = smoothstep(-0.150, -0.105, x) * smoothstep(0.150, 0.118, x)
    col = mix(col, G_BUFF, 0.75 * span * smoothstep(0.075, 0.03, y - yb) * (y > yb))
    col = mix(col, G_WHITE, span * smoothstep(yb + 0.005, yb - 0.01, y))
    col = mix(col, G_WHITE, smoothstep(0.425, 0.405, y) * smoothstep(-0.22, -0.16, x) * smoothstep(0.22, 0.17, x))
    band = span * smoothstep(0.034, 0.024, np.abs(y - yb) + 0.012 * smoothstep(-0.06, -0.15, x) + 0.012 * smoothstep(0.07, 0.15, x))
    col = mix(col, G_BLACK, band)
    # the rump
    xr = -0.292 + 0.05 * smoothstep(0.60, 0.44, y)
    rump = smoothstep(xr + 0.006, xr - 0.008, x) * smoothstep(0.668, 0.645, y)
    col = mix(col, G_WHITE, rump)
    streak = np.exp(-((x - xr - 0.010) / 0.009) ** 2) * smoothstep(0.42, 0.47, y) * smoothstep(0.655, 0.62, y)
    return mix(col, G_BLACK, 0.9 * streak)


def paint_gazelle(pt, rng):
    sp = GAZELLE
    F = skin_field(pt, sp)
    h, w = F.h, F.w
    hs, mott = hair(rng, h, w, True)
    col = gazelle_coat(F.X, F.Y, F.A)
    trunk = smoothstep(9.5, 8.5, F.FR)
    under = smoothstep(-0.55, -0.85, F.top)
    col = mix(col, G_WHITE, under * smoothstep(0.5, 1.5, F.FR) * smoothstep(10.0, 8.0, F.FR))      # belly, between the legs
    col = mix(col, G_WHITE, 0.9 * smoothstep(-0.35, -0.8, F.top) * smoothstep(11.5, 13.0, F.FR))    # the throat
    col = mix(col, G_FAWN * 0.92, 0.5 * smoothstep(0.9, 1.0, F.top) * trunk)
    hgt = np.zeros((h, w), np.float32)
    rough = np.full((h, w), 0.80, np.float32)
    ao = 1 - 0.40 * smoothstep(-0.35, -0.95, F.top) * trunk
    # the face
    d, n, hm = F.d, F.n, F.hm
    col = mix(col, G_FAWN, hm * smoothstep(-0.35, -0.2, F.top) * smoothstep(0.34, 0.28, d))
    col = mix(col, G_RUFOUS * 0.92, 0.9 * hm * smoothstep(0.55, 0.8, F.top) * smoothstep(0.02, 0.10, d) * smoothstep(0.44, 0.36, d))  # the blaze
    line = n + 0.052 - (d - 0.165) * (-0.25)            # from the eye's corner to the mouth
    along = smoothstep(0.15, 0.20, d) * smoothstep(0.44, 0.38, d)
    white = hm * along * smoothstep(0.050, 0.030, np.abs(line - 0.036)) * (F.side > 0.3)
    col = mix(col, G_WHITE, 0.9 * white)
    stripe = hm * along * smoothstep(0.022, 0.012, np.abs(line + 0.006)) * (F.side > 0.3)
    col = mix(col, G_BLACK, 0.95 * stripe)
    col = mix(col, G_WHITE, hm * smoothstep(0.35, 0.41, d) * smoothstep(-0.07, -0.10, n))            # lips and chin
    col = mix(col, G_WHITE, 0.9 * hm * smoothstep(-0.4, -0.8, F.top))
    nose = hm * smoothstep(0.415, 0.45, d) * smoothstep(-0.105, -0.085, n)
    col = mix(col, rgb(36, 30, 28), nose)
    rough = mix(rough, 0.45, nose * smoothstep(0.47, 0.5, d))
    mouth = hm * np.exp(-((n + 0.118) / 0.006) ** 2) * smoothstep(0.375, 0.41, d) * smoothstep(0.2, 0.6, F.side + (d > 0.49))
    col = mix(col, rgb(20, 16, 15), 0.8 * mouth)
    col, ball = paint_eye(F, col, hgt, rough, sp.head_xy(0.165, -0.048), 0.036 * sp.hs, 0.026 * sp.hs, ring=(G_WHITE, 0.85))
    col = col * (1 + (0.022 * hs + 0.04 * mott) * (1 - ball))[..., None]
    hgt += 0.12 * hs
    pt.put("gazelle.body", col, hgt, rough, ao)

    for which in ("fleg", "hleg"):
        L = leg_field(pt, sp, which)
        hs, mott = hair(rng, L.h, L.w, False)
        col = gazelle_coat(L.X, L.Y, L.A)
        low = smoothstep(0.42, 0.34, L.Y)
        col = mix(col, G_FAWN * 1.03, low * (1 - L.inner))
        col = mix(col, G_WHITE, L.inner * smoothstep(0.50, 0.40, L.Y))
        if which == "hleg":
            col = mix(col, G_WHITE, 0.8 * smoothstep(-0.2, -0.75, L.front) * smoothstep(0.50, 0.42, L.Y) * smoothstep(0.24, 0.30, L.Y))
        hgt = 0.12 * hs
        rough = np.full((L.h, L.w), 0.80, np.float32)
        ao = 1 - 0.3 * L.inner * smoothstep(0.3, 0.45, L.Y)
        col = col * (1 + 0.022 * hs + 0.04 * mott)[..., None]
        col = hoof(L, col, hgt, rough, rng, 0.020, rgb(40, 36, 34), True)
        pt.put("gazelle." + which, col, hgt, rough, ao)

    sl, U, Vv = pt.region("gazelle.tail")
    h, w = U.shape
    hs, mott = hair(rng, h, w, False)
    col = np.broadcast_to(G_BLACK, (h, w, 3)) * (1 + 0.15 * hs)[..., None]
    pt.put("gazelle.tail", col, 1.2 * hs, np.full((h, w), 0.8, np.float32))
    # horn: dark, heavily ringed, the tip smooth
    sl, U, Vv = pt.region("gazelle.horn")
    h, w = U.shape
    g = fbm(rng, h, w, 1.2, 4.0, 1.0, 0.1)
    rings = np.sin(Vv * 2 * math.pi * 17) * smoothstep(0.86, 0.6, Vv)
    col = mix(rgb(58, 50, 44), rgb(26, 22, 20), 0.5 + 0.5 * smoothstep(0.5, 1.0, Vv))
    col = col * (1 + 0.08 * g + 0.28 * rings)[..., None]
    pt.put("gazelle.horn", col, 1.6 * rings + 0.3 * g, np.full((h, w), 0.42, np.float32))
    ear_paint(pt, rng, "gazelle", G_FAWN, rgb(232, 222, 204), rgb(60, 48, 40))


# ---------------------------------------------------------------- giraffe
R_CREAM, R_PATCH, R_CORE, R_FACE = rgb(228, 202, 152), rgb(108, 60, 28), rgb(72, 40, 20), rgb(150, 112, 78)


class Patches:
    """The Masai giraffe's blotches: the cells round points scattered over the skin of the animal at rest
    (closer together up the neck, on the head and down the legs), their edges notched and lobed like a
    vine leaf, the cream ground showing between them. The animal's two sides are alike."""

    def __init__(self, sp):
        rng = np.random.default_rng(77)
        cand, rad = [], []
        th = np.linspace(0, math.pi, 36)
        for fr in np.linspace(0.3, sp.nr - 1.3, 300):
            P = sp.sculpt(ring_points(sp.ring_at(fr), th))
            cand.append(P)
            rad.append(np.full(len(P), np.interp(fr, [0, 9, 11, 15, 16.5, 24], [0.185, 0.185, 0.165, 0.12, 0.08, 0.065])))
        ph = np.linspace(-math.pi, math.pi, 16, endpoint=False)
        for L in (sp.fleg, sp.hleg):
            for v in np.linspace(0, 1, 160):
                st = [np.interp(v, np.linspace(0, 1, len(L)), L[:, i]) for i in range(5)]
                if st[1] < 0.25:
                    continue
                P = np.stack([st[0] + st[2] * np.cos(ph), np.full(len(ph), st[1]), st[4] + st[3] * np.sin(ph)], -1)
                cand.append(P)
                rad.append(np.full(len(P), np.interp(st[1], [0.3, 0.9, 1.15, 1.8, 2.3], [0.055, 0.07, 0.10, 0.15, 0.185])))
        cand, rad = np.concatenate(cand), np.concatenate(rad)
        order = rng.permutation(len(cand))
        pts, rs = np.zeros((0, 3)), np.zeros(0)
        for i in order:
            p, r = cand[i], rad[i]
            if len(pts) and (np.linalg.norm(pts - p, axis=1) < 0.5 * (rs + r)).any():
                continue
            pts, rs = np.vstack([pts, p]), np.append(rs, r)
        self.pts, self.rs = pts.astype(np.float32), rs.astype(np.float32)
        self.tone = rng.uniform(-1, 1, len(pts)).astype(np.float32)

    def at(self, x, y, z):
        """(how much patch, 0 edge .. 1 heart of the patch, the patch's own tone) at places on the animal."""
        shp = x.shape
        p = np.stack([np.broadcast_to(a, shp).ravel() for a in (x, y, z)], -1).astype(np.float32)
        e, r, tone = np.zeros(len(p), np.float32), np.zeros(len(p), np.float32), np.zeros(len(p), np.float32)
        for a in range(0, len(p), 6000):
            q = p[a:a + 6000]
            d = np.sqrt(((q[:, None, :] - self.pts[None, :, :]) ** 2).sum(-1))
            i2 = np.argpartition(d, 1, axis=1)[:, :2]
            d2 = np.take_along_axis(d, i2, 1)
            first = np.argmin(d2, axis=1)
            i1 = i2[np.arange(len(q)), first]
            e[a:a + 6000] = np.abs(d2[:, 0] - d2[:, 1])
            r[a:a + 6000], tone[a:a + 6000] = self.rs[i1], self.tone[i1]
        e, r, tone = e.reshape(shp), r.reshape(shp), tone.reshape(shp)
        jag = 0.24 * wave3(x / r, y / r, z / r, 31, 0.8) + 0.16 * wave3(x / r, y / r, z / r, 32, 2.0)
        t = e / r + jag
        return smoothstep(0.27, 0.35, t), smoothstep(0.35, 1.0, t), tone


def giraffe_coat(pat, x, y, z):
    amt, heart, tone = pat.at(x, y, z)
    low = smoothstep(1.05, 0.45, y)            # below the knees and hocks the patches thin out and fade
    ground = mix(R_CREAM, R_CREAM * rgb(250, 240, 226), low)
    pc = mix(R_PATCH, R_CORE, 0.75 * heart) * (1 + 0.12 * tone[..., None])
    pc = mix(pc, rgb(176, 140, 98), 0.8 * low)
    amt = amt * (1 - 0.75 * smoothstep(0.75, 0.3, y))
    return mix(ground, pc, amt), amt


def paint_giraffe(pt, rng):
    sp = GIRAFFE
    pat = Patches(sp)
    F = skin_field(pt, sp)
    h, w = F.h, F.w
    hs, mott = hair(rng, h, w, True)
    col, amt = giraffe_coat(pat, F.X, F.Y, F.A)
    trunk = smoothstep(10.0, 9.0, F.FR)
    under = smoothstep(-0.6, -0.95, F.top) * trunk
    col = mix(col, R_CREAM * 0.97, 0.7 * under)
    hgt = np.zeros((h, w), np.float32)
    rough = np.full((h, w), 0.80, np.float32)
    ao = 1 - 0.45 * smoothstep(-0.35, -0.95, F.top) * trunk
    col = col * (1 - 0.10 * smoothstep(-0.35, -0.95, F.top) * trunk)[..., None]
    # the face: the patches give way to a plain brown-grey nose and dark lips
    d, n, hm = F.d, F.n, F.hm
    col = mix(col, R_FACE, hm * smoothstep(0.20, 0.34, d))
    col = mix(col, R_CREAM * 0.95, 0.6 * hm * smoothstep(-0.5, -0.85, F.top) * smoothstep(0.36, 0.2, d))
    lips = hm * smoothstep(0.43, 0.48, d)
    col = mix(col, rgb(70, 54, 46), 0.85 * lips)
    mouth = hm * np.exp(-((n + 0.112) / 0.006) ** 2) * smoothstep(0.34, 0.40, d) * smoothstep(0.2, 0.6, F.side + (d > 0.49))
    col = mix(col, rgb(24, 18, 16), 0.85 * mouth)
    hgt -= 1.5 * mouth
    nostril = hm * np.clip(1.25 - np.sqrt(((np.abs(F.zh) - 0.028) / 0.014) ** 2 + ((n + 0.064) / 0.012) ** 2 + ((d - 0.47) / 0.035) ** 2), 0, 1)
    col = mix(col, rgb(12, 9, 8), smoothstep(0.0, 0.35, nostril))
    col, ball = paint_eye(F, col, hgt, rough, sp.head_xy(0.165, -0.040), 0.030 * sp.hs, 0.021 * sp.hs, ring=(rgb(60, 40, 28), 0.7))
    col = col * (1 + (0.022 * hs + 0.04 * mott) * (1 - ball))[..., None]
    hgt += 0.12 * hs
    pt.put("giraffe.body", col, hgt, rough, ao)

    for which in ("fleg", "hleg"):
        L = leg_field(pt, sp, which)
        hs, mott = hair(rng, L.h, L.w, False)
        col, amt = giraffe_coat(pat, L.X, L.Y, L.A)
        col = mix(col, R_CREAM, 0.45 * L.inner * smoothstep(1.9, 1.5, L.Y))
        hgt = 0.12 * hs
        rough = np.full((L.h, L.w), 0.80, np.float32)
        ao = 1 - 0.35 * L.inner * smoothstep(1.3, 1.9, L.Y)
        col = col * (1 + 0.022 * hs + 0.04 * mott)[..., None]
        dn = fbm(rng, L.h, L.w, 2.0, 3.0)
        col = mix(col, EARTH, np.clip(smoothstep(0.45, 0.06, L.Y) * (0.28 + 0.22 * dn), 0, 0.6))
        col = hoof(L, col, hgt, rough, rng, 0.085, rgb(44, 38, 34), True)
        pt.put("giraffe." + which, col, hgt, rough, ao)

    sl, U, Vv = pt.region("giraffe.tail")
    h, w = U.shape
    hs, mott = hair(rng, h, w, False)
    sw = smoothstep(0.52, 0.62, Vv)
    spots = smoothstep(0.2, 0.6, fbm(rng, h, w, 2.0, 3.0)) * (1 - sw)
    col = mix(mix(R_CREAM, R_PATCH, 0.8 * spots), rgb(26, 22, 20), sw)
    col = col * (1 + (0.05 + 0.12 * sw) * hs)[..., None]
    pt.put("giraffe.tail", col, (0.5 + 1.6 * sw) * hs, np.full((h, w), 0.82, np.float32))
    # ossicone: furred like the head, a black tuft on top
    sl, U, Vv = pt.region("giraffe.horn")
    h, w = U.shape
    hs, mott = hair(rng, h, w, False)
    col = mix(rgb(170, 128, 84), rgb(28, 24, 22), smoothstep(0.55, 0.72, Vv + 0.04 * mott))
    col = col * (1 + 0.08 * hs)[..., None]
    pt.put("giraffe.horn", col, 0.8 * hs, np.full((h, w), 0.82, np.float32))
    # mane: short, stiff, rust brown
    sl, U, Vv = pt.region("giraffe.mane")
    h, w = U.shape
    hs = fbm(rng, h, w, 1.0, 6.0, 1.0, 0.10)
    tipness = 1 - np.abs(2 * Vv - 1)
    col = mix(rgb(150, 96, 52), rgb(96, 58, 30), smoothstep(0.3, 0.95, tipness)) * (1 + 0.12 * hs)[..., None]
    pt.put("giraffe.mane", col, 1.4 * hs, np.full((h, w), 0.85, np.float32), 0.75 + 0.25 * tipness)
    ear_paint(pt, rng, "giraffe", rgb(176, 150, 112), rgb(214, 198, 172), rgb(104, 80, 56))


# ---------------------------------------------------------------- elephant
E_GREY, E_DARK, E_PINK = rgb(124, 116, 110), rgb(66, 59, 56), rgb(150, 118, 108)
EARTH = rgb(164, 96, 60)    # the savanna's red soil, dry


def elephant_dust(x, y, z):
    """How much red earth lies on the hide at a place on the elephant at rest."""
    return np.clip(0.42 + 0.20 * wave3(x, y, z, 41, 0.7) + 0.10 * wave3(x, y, z, 42, 2.4) + 0.22 * smoothstep(0.9, 0.1, y), 0.05, 0.85)


def creases(rng, h, w, sx, sy, fmin, sharp=0.16):
    """A net of wrinkles: 1 in a crease."""
    n = fbm(rng, h, w, 1.2, fmin, sx, sy)
    return np.exp(-(n / sharp) ** 2)


def paint_elephant(pt, rng):
    sp = ELEPHANT
    F = skin_field(pt, sp)
    h, w = F.h, F.w
    mott = fbm(rng, h, w, 2.0, 1.5)
    fine = fbm(rng, h, w, 0.8, 14.0)
    dust = elephant_dust(F.X, F.Y, F.A) + 0.15 * smoothstep(0.3, 1.0, F.top)
    col = mix(E_GREY * (1 + 0.06 * mott[..., None]), EARTH * 0.92, np.clip(dust + 0.10 * mott, 0, 0.9) * 0.45)
    trunkpart = smoothstep(13.6, 14.8, F.FR)
    body = smoothstep(10.0, 8.5, F.FR)
    # wrinkles: folds hanging down the flanks and a finer net across them; rings round the trunk
    fold = creases(rng, h, w, 1.0, 0.14, 3.0, 0.11)    # run round the body
    net = creases(rng, h, w, 0.25, 1.0, 5.0, 0.09)     # run along it
    cells = creases(rng, h, w, 1.0, 1.0, 12.0, 0.08)
    ringp = F.ARC / 0.042 + 0.25 * fbm(rng, h, w, 1.5, 3.0)
    rings = (0.5 + 0.5 * np.cos(2 * math.pi * ringp)) ** 3
    wr = (1 - trunkpart) * (0.9 * fold + 0.5 * net * (0.4 + 0.6 * body) + 0.15 * cells) + trunkpart * (1.0 * rings + 0.3 * net)
    wr = np.clip(wr, 0, 1.4)
    hgt = -1.5 * wr + 0.12 * fine
    col = col * (1 - 0.26 * np.clip(wr, 0, 1))[..., None] * (1 + 0.03 * fine)[..., None]
    rough = np.full((h, w), 0.88, np.float32) + 0.05 * fine
    under = smoothstep(-0.35, -0.95, F.top) * smoothstep(9.5, 8.5, F.FR)
    ao = (1 - 0.45 * under) * (1 - 0.25 * np.clip(wr, 0, 1))
    col = col * (1 - 0.14 * under)[..., None]
    # the fold where the ear lies; the mouth; the trunk's two nostrils at its tip
    mouth = smoothstep(13.2, 13.8, F.FR) * smoothstep(14.9, 14.3, F.FR) * smoothstep(-0.55, -0.9, F.top)
    col = mix(col, E_PINK * 0.8, 0.5 * mouth)
    tip = smoothstep(21.3, 21.9, F.FR)
    col = mix(col, E_PINK * 0.75, 0.6 * tip)
    col, ball = paint_eye(F, col, hgt, rough, (1.72, 2.09), 0.050, 0.029, ring=(E_DARK, 0.8), lid=E_DARK * 0.8)
    pt.put("elephant.body", col, hgt, rough, ao)

    for which in ("fleg", "hleg"):
        L = leg_field(pt, sp, which)
        mott = fbm(rng, L.h, L.w, 2.0, 1.5)
        fine = fbm(rng, L.h, L.w, 0.8, 10.0)
        dust = elephant_dust(L.X, L.Y, L.A)
        col = mix(E_GREY * (1 + 0.06 * mott[..., None]), EARTH * 0.92, np.clip(dust + 0.10 * mott, 0, 0.9) * 0.45)
        fold = creases(rng, L.h, L.w, 0.14, 1.0, 3.0, 0.11)  # folds round the leg
        net = creases(rng, L.h, L.w, 1.0, 0.3, 5.0, 0.09)
        low = smoothstep(1.5, 1.1, L.Y)
        wr = np.clip((0.35 + 0.65 * low) * fold + 0.45 * net, 0, 1.3)
        hgt = -1.5 * wr + 0.12 * fine
        col = col * (1 - 0.26 * np.clip(wr, 0, 1))[..., None] * (1 + 0.03 * fine)[..., None]
        rough = np.full((L.h, L.w), 0.88, np.float32) + 0.05 * fine
        ao = (1 - 0.35 * L.inner * smoothstep(0.8, 1.4, L.Y)) * (1 - 0.25 * np.clip(wr, 0, 1))
        # toenails: pale half-moons round the front of the foot
        nails = 5 if which == "fleg" else 4
        k = (L.U - 0.5) * 2.2 * nails / 2.0 + (0.5 if nails % 2 else 0.0)
        cell = np.abs(k - np.round(k))
        nail = smoothstep(0.42, 0.30, np.sqrt((cell / 0.5) ** 2 + ((L.Y - 0.045) / 0.075) ** 2) * 1.0) * (np.abs(L.U - 0.5) < nails / 2.0 / (2.2 * nails / 2.0) * 0.98) * (L.Y < 0.12)
        col = mix(col, rgb(196, 176, 150), 0.85 * nail)
        rough = mix(rough, 0.5, nail)
        hgt = hgt * (1 - nail) + 1.2 * nail
        pt.put("elephant." + which, col, hgt, rough, ao)

    sl, U, Vv = pt.region("elephant.tail")
    h, w = U.shape
    hs, mott = hair(rng, h, w, False)
    sw = smoothstep(0.62, 0.72, Vv)
    fold = creases(rng, h, w, 0.2, 1.0, 5.0)
    col = mix(mix(E_GREY, EARTH * 0.92, 0.3) * (1 - 0.25 * fold[..., None]), rgb(24, 21, 20), sw)
    col = col * (1 + 0.12 * sw * hs)[..., None]
    pt.put("elephant.tail", col, -1.5 * fold * (1 - sw) + 1.6 * sw * hs, np.full((h, w), 0.86, np.float32))
    # tusk: ivory, stained at the lip, finely cracked along its length
    sl, U, Vv = pt.region("elephant.tusk")
    h, w = U.shape
    g = fbm(rng, h, w, 1.2, 4.0, 1.0, 0.08)
    col = mix(rgb(226, 212, 180), rgb(238, 230, 208), smoothstep(0.2, 0.9, Vv))
    col = mix(col, rgb(150, 116, 84), 0.6 * smoothstep(0.22, 0.0, Vv))
    col = col * (1 + 0.05 * g)[..., None]
    pt.put("elephant.tusk", col, 0.4 * g, np.full((h, w), 0.38, np.float32))
    # ears: the back dusty and veined, the front (it lies against the neck when the ear is folded back)
    # greyer; both creased from the root outwards, the rim darker and ragged
    for face in ("ear_out", "ear_in"):
        sl, U, Vv = pt.region("elephant." + face)
        h, w = U.shape
        mott = fbm(rng, h, w, 2.0, 1.5)
        fine = fbm(rng, h, w, 0.8, 10.0)
        fan = creases(rng, h, w, 0.2, 1.0, 4.0, 0.14)
        vein = creases(rng, h, w, 0.5, 0.5, 3.0, 0.07) * smoothstep(0.1, 0.5, U)
        dust = 0.55 + 0.2 * mott if face == "ear_out" else 0.25 + 0.15 * mott
        col = mix(E_GREY * (1 + 0.06 * mott[..., None]), EARTH * 0.92, np.clip(dust, 0, 0.9) * 0.45)
        col = col * (1 - 0.24 * fan)[..., None] * (1 - 0.12 * vein)[..., None] * (1 + 0.035 * fine)[..., None]
        rim = smoothstep(0.86, 1.0, np.maximum(U, np.maximum(1 - Vv * 1.0, Vv) * 0.98))
        col = col * (1 - 0.25 * rim)[..., None]
        pt.put("elephant." + face, col, -1.2 * fan + 0.6 * vein + 0.25 * fine, np.full((h, w), 0.88, np.float32) + 0.05 * fine,
               1 - 0.2 * fan - (0.25 * smoothstep(0.5, 0.0, U) if face == "ear_in" else 0))


def build_textures():
    rng = np.random.default_rng(20262)
    pt = Paint()
    # what no region covers is a plain dun hide, so the mean colour (the far tint) is an animal's
    hs, mott = hair(rng, S, S, True)
    pt.col = (rgb(150, 126, 100) * (1 + 0.05 * hs + 0.04 * mott)[..., None]).astype(np.float32)
    paint_zebra(pt, rng)
    paint_gazelle(pt, rng)
    paint_giraffe(pt, rng)
    paint_elephant(pt, rng)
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
# neck: (pitch, yaw) in degrees at the three joints (the neck's root, its middle and the poll; the
# elephant's: the neck, the trunk's root and its middle); graze: the neck's root is turned down until
# the muzzle is in the grass; reach: the neck stretched out by so much. legs: swing of FL, FR, HL, HR in
# degrees (+ = hoof forward; L is the +Z side). tail: its swing to the side, as a part of its length;
# lift: the tail raised by so many degrees. horn: the horns' size (the doe's are short and thin).
POSES = {
    "zebra_0": dict(sp="zebra", neck=((-60, 0), (20, 3), (62, 4)), graze=True, reach=0.16, legs=(10, -8, -3, 3), tail=0.10),
    "zebra_1": dict(sp="zebra", neck=((0, -10), (0, -9), (0, -8)), legs=(1, -1, 2, -3), tail=-0.06),
    "gazelle_0": dict(sp="gazelle", neck=((-60, 0), (5, 4), (50, 5)), graze=True, reach=0.05, legs=(8, -6, -3, 4), horn=0.38, lift=4, tail=0.25),
    "gazelle_1": dict(sp="gazelle", neck=((6, 12), (2, 10), (-4, 8)), legs=(0, -2, 3, -2), horn=1.0, lift=8, tail=-0.45),
    "giraffe_0": dict(sp="giraffe", neck=((6, 0), (4, 4), (30, 6)), legs=(1, -1, 2, -3), tail=0.04),
    "giraffe_1": dict(sp="giraffe", neck=((-14, 0), (-3, 0), (8, 0)), legs=(13, -11, 9, -12), tail=0.10),
    "elephant_0": dict(sp="elephant", neck=((0, 0), (0, 0), (0, 0)), legs=(1, -1, 1, -2), tail=0.03),
    "elephant_1": dict(sp="elephant", neck=((2, 0), (5, 0), (12, 0)), legs=(13, -10, -11, 10), tail=0.12, ears=1.15),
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
        self.sp = sp = SPECIES[self.spec["sp"]]
        self.neck = [list(j) for j in self.spec["neck"]]
        if self.spec.get("graze"):
            lo, hi = -120.0, 0.0   # more negative = lower; find the turn that puts the muzzle in the grass
            head = sp.sculpt(ring_points(sp.rings[sp.head0:], np.linspace(-math.pi, math.pi, 13)))
            wts = sp.rings[sp.head0:, 8:11]
            for _ in range(40):
                mid = (lo + hi) / 2
                self.neck[0][0] = mid
                if self.skin(head, wts[:, None, :])[..., 1].min() > 0.012 * sp.view:
                    hi = mid
                else:
                    lo = mid

    def skin(self, P, w):
        """Rest points to posed ones; w (..., 3) are the joints' weights."""
        P = np.asarray(P, float)
        w = np.broadcast_to(np.asarray(w, float), P.shape[:-1] + (3,))
        reach = self.spec.get("reach", 0.0)   # the neck stretched out, to graze
        if reach:
            ax = unit(self.sp.poll - self.sp.joints[0])
            P = P + w[..., 0:1] * reach * np.array([ax[0], ax[1], 0.0])
        for j in (2, 1, 0):
            P = rot_joint(P, self.sp.joints[j], self.neck[j][0], self.neck[j][1], w[..., j])
        return P

    def head(self, P):
        return self.skin(P, self.sp.head_w)

    def at_ring(self, P, fr):
        """With the skin at a place between two rings."""
        return self.skin(P, self.sp.ring_at(fr)[8:11])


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


# ----------------------------------------------------------------------------------------------
# the parts that are not skin or leg
# ----------------------------------------------------------------------------------------------
def add_tail(m, pose, sp):
    spec = pose.spec
    T0 = sp.tail
    t = np.linspace(0, 1, len(T0))
    length = np.linalg.norm(np.diff(T0[:, :2], axis=0), axis=1).sum()
    a = -math.radians(spec.get("lift", 0.0))
    tp = []
    for (x, y, _), ti in zip(T0, t):
        dx, dy = x - T0[0, 0], y - T0[0, 1]
        dx, dy = math.cos(a) * dx - math.sin(a) * dy, math.sin(a) * dx + math.cos(a) * dy
        z = spec.get("tail", 0.0) * length * ti ** 1.6
        tp.append((T0[0, 0] + dx - 0.25 * abs(z), T0[0, 1] + dy, z))
    T = tube_points(tp, T0[:, 2], T0[:, 2], 5, ref=(0, 0, 1), out=(1, 0, 0))
    T[-1] = np.asarray(tp[-1], float)
    T[..., 1] = np.maximum(T[..., 1], 0.0)
    m.grid(T, sp.key + ".tail", np.arange(6) / 5, t)


def add_ear(m, pose, sp, s, root, ax, opening, length, hw, cup):
    """An ear: two sheets (its back and its inside), a shallow cup opening towards `opening`."""
    ax = unit(ax)
    op = unit(np.asarray(opening, float) - np.dot(opening, ax) * ax)
    wd = unit(np.cross(ax, op))
    tt = np.array([0.0, 0.3, 0.68, 1.0])
    wk = hw * np.array([0.6, 1.0, 0.86, 0.16])
    for sheet, key, c in ((0, "ear_out", cup), (1, "ear_in", 0.5 * cup)):
        G = np.array([[root + ax * length * t + wd * k * w - op * (c * (1 - k * k) * (1 - 0.6 * t) + 0.06 * length * t * t)
                       for k in (-1, 0, 1)] for t, w in zip(tt, wk)])
        G = pose.head(G)
        f = pose.head(root - op) - pose.head(root)
        m.grid(G, sp.key + "." + key, [0.0, 0.5, 1.0], tt, wrap=False, swap=True, facing=f if sheet == 0 else -f)


def add_mane(m, pose, sp, fr0, fr1, n, height, halfw):
    """A crest of stiff hair along the neck: a ridge, its foot sunk in the skin."""
    rows, tt = [], np.linspace(0, 1, n)
    for t in tt:
        fr = fr0 + (fr1 - fr0) * t
        top = [sp.sculpt(ring_points(sp.ring_at(f), np.array([0.0])))[0] for f in (fr - 0.05, fr, fr + 0.05)]
        tan = unit(top[2] - top[0])
        up = np.array([-tan[1], tan[0], 0.0])
        h = height * (0.12 + 0.88 * smoothstep(0.0, 0.3, t) * smoothstep(1.0, 0.88, t))
        row = np.array([top[1] - up * 0.25 * h + np.array([0, 0, -halfw]), top[1] + up * h, top[1] - up * 0.25 * h + np.array([0, 0, halfw])])
        rows.append(pose.at_ring(row, fr))
    m.grid(np.array(rows), sp.key + ".mane", [0.0, 0.5, 1.0], tt, wrap=False, swap=True)


def extras_zebra(m, pose, sp):
    add_tail(m, pose, sp)
    add_mane(m, pose, sp, Z_MANE[0], Z_MANE[1], 10, 0.115, 0.034)
    for s in (1, -1):
        add_ear(m, pose, sp, s, sp.head_pt(0.035, -0.035, s * 0.068), (-0.28, 1.0, s * 0.30), (0.75, 0.0, s * 0.65), 0.175, 0.045, 0.022)


def extras_gazelle(m, pose, sp):
    add_tail(m, pose, sp)
    k = pose.spec.get("horn", 1.0)
    for s in (1, -1):
        add_ear(m, pose, sp, s, sp.head_pt(0.035, -0.045, s * 0.100), (-0.50, 0.80, s * 0.62), (0.70, 0.10, s * 0.70), 0.120, 0.027, 0.012)
        base = sp.head_pt(0.105, 0.012, s * 0.050)
        path = np.array([(0.0, -0.01, 0.0), (-0.012, 0.070, 0.012), (-0.036, 0.140, 0.030), (-0.056, 0.205, 0.045), (-0.052, 0.262, 0.046), (-0.030, 0.305, 0.036)])
        path = base + path * np.array([1.0, 1.0, s]) * k
        hr = np.array([0.0175, 0.0165, 0.0145, 0.0115, 0.0075, 0.0]) * (0.55 + 0.45 * k)
        T = pose.head(tube_points(path, hr, hr, 5, ref=(1, 0, 0), out=(0, 0, 1)))
        m.grid(T, "gazelle.horn", np.arange(6) / 5, [0.0, 0.2, 0.42, 0.64, 0.84, 1.0])


def extras_giraffe(m, pose, sp):
    add_tail(m, pose, sp)
    add_mane(m, pose, sp, 9.6, 15.9, 9, 0.065, 0.028)
    for s in (1, -1):
        add_ear(m, pose, sp, s, sp.head_pt(0.03, -0.06, s * 0.086), (-0.55, 0.30, s * 1.0), (0.75, 0.30, s * 0.20), 0.21, 0.052, 0.022)
        base = sp.head_pt(0.045, 0.0, s * 0.048)
        d = unit(np.array([-0.32, 1.0, s * 0.14]))
        path = np.array([base - d * 0.02, base + d * 0.10, base + d * 0.16, base + d * 0.185])
        hr = [0.030, 0.026, 0.031, 0.0]
        T = pose.head(tube_points(path, hr, hr, 6, ref=(1, 0, 0), out=(0, 0, 1)))
        m.grid(T, "giraffe.horn", np.arange(7) / 6, [0.0, 0.5, 0.82, 1.0])


E_EAR = np.array([   # an ear at rest, folded back along the neck: rows from the top, columns from the root to the rim
    [(1.22, 2.52, 0.26), (1.02, 2.62, 0.47), (0.78, 2.60, 0.60), (0.58, 2.46, 0.68)],
    [(1.25, 2.32, 0.35), (0.98, 2.38, 0.51), (0.68, 2.34, 0.64), (0.44, 2.20, 0.72)],
    [(1.28, 2.08, 0.38), (1.00, 2.08, 0.52), (0.72, 2.02, 0.64), (0.48, 1.92, 0.72)],
    [(1.31, 1.86, 0.34), (1.10, 1.76, 0.48), (0.90, 1.68, 0.58), (0.72, 1.66, 0.65)],
    [(1.32, 1.78, 0.31), (1.22, 1.60, 0.40), (1.12, 1.50, 0.47), (1.04, 1.50, 0.52)],
])


def elephant_ears(m, pose, sp, far=False):
    flare = pose.spec.get("ears", 1.0)
    for s in (1, -1):
        G = E_EAR.copy()
        G[..., 2] = G[:, :1, 2] + (G[..., 2] - G[:, :1, 2]) * flare
        if far:
            G = G[[0, 2, 4]][:, [0, 3]]
        G[..., 2] *= s
        R, Cn = G.shape[:2]
        u, v = np.linspace(0, 1, Cn), np.linspace(0, 1, R)
        out = np.array([-0.35, 0.0, s * 1.0])
        inner = G - 0.02 * unit(out)
        inner[:, 0] = G[:, 0]
        m.grid(pose.head(G), "elephant.ear_out", u, v, wrap=False, facing=out)
        m.grid(pose.head(inner), "elephant.ear_in", u, v, wrap=False, facing=-out)


def extras_elephant(m, pose, sp):
    add_tail(m, pose, sp)
    elephant_ears(m, pose, sp)
    for s in (1, -1):
        path = np.array([(1.64, 1.72, 0.19), (1.76, 1.56, 0.25), (1.89, 1.43, 0.29), (2.02, 1.36, 0.31), (2.13, 1.36, 0.31)]) * np.array([1, 1, s])
        hr = [0.050, 0.046, 0.038, 0.026, 0.0]
        T = pose.head(tube_points(path, hr, hr, 5, ref=(0, 1, 0), out=(0, 0, 1)))
        m.grid(T, "elephant.tusk", np.arange(6) / 5, [0.0, 0.3, 0.58, 0.82, 1.0])


EXTRAS = {"zebra": extras_zebra, "gazelle": extras_gazelle, "giraffe": extras_giraffe, "elephant": extras_elephant}


def build(name, far=False):
    pose = Pose(name)
    spec, sp = pose.spec, pose.sp
    m = Mesh()
    C = 6 if far else sp.C
    # --- trunk, neck, head: one skin
    rows = sp.far_rows if far else list(range(sp.nr))
    theta = -math.pi + 2 * math.pi * np.arange(C) / C
    P = sp.sculpt(ring_points(sp.rings[rows], theta))
    P = pose.skin(P, sp.rings[rows, None, 8:11])
    P[..., 1] = np.maximum(P[..., 1], 0.0)
    skinP, skinN = m.grid(P, sp.key + ".body", np.arange(C + 1) / C, sp.ring_u[rows], swap=True)
    root = np.array([1.0, 1.0, 0.7, 0.25] + [0.0] * 8)   # how far a leg's stations take the trunk's normals

    # --- legs
    far_ids, far_cl = sp.far_legs
    Cl = far_cl if far else sp.Cl
    ul = np.arange(Cl + 1) / Cl
    for (key, L, LV), side, swing in zip((("fleg", sp.fleg, sp.fleg_v),) * 2 + (("hleg", sp.hleg, sp.hleg_v),) * 2, (1, -1, 1, -1), spec["legs"]):
        pts = stand_leg(L, side, swing)
        ids = list(far_ids) if far else list(range(11))
        T = tube_points(pts[ids], L[ids, 2], L[ids, 3], Cl, out=(0, 0, side), flat_end=True, notch=(9, 10) if sp.cloven and not far else ())
        v = list(LV[ids])
        if not far:  # the sole
            T = np.concatenate([T, np.repeat(pts[-1][None, None, :], Cl, 1)])
            v = v + [1.0]
        m.grid(T, sp.key + "." + key, ul, v, blend=None if far else (root[:len(T)], skinP, skinN))
    if far:
        if sp.key == "elephant":
            elephant_ears(m, pose, sp, far=True)
    else:
        EXTRAS[sp.key](m, pose, sp)
    lo = min(v[1] for v in m.verts)
    m.verts = [(v[0], v[1] - lo, v[2]) for v in m.verts]
    return m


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
        sp = SPECIES[POSES[base]["sp"]]
        for name, budget in ((base, sp.budget), (base + "_far", sp.far_budget)):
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
            ok(pos[:, 0].max() > 0.9 * sp.view * 0.6 and abs(pos[:, 0].max()) > abs(pos[:, 0].min()) - 0.2 * sp.view, "head towards +X")
            if size is None:
                size = pos.max(0) - pos.min(0)
            else:
                ok(np.abs((pos.max(0) - pos.min(0)) / size - 1).max() < 0.3, "far twin: size")
            print("%-14s tris %4d  verts %4d  min %s  max %s" % (name, len(idx), len(pos), pos.min(0).round(2).tolist(), pos.max(0).round(2).tolist()))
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


def savanna(bb, res, samples):
    """Daylight over the savanna: the buildings' stage, the ground red earth mottled with dry grass."""
    import bpy
    sc = bb.stage(res, (0.36, 0.12, 0.05), samples=samples, sun=(50, -32))
    gm = bpy.data.materials["ground"]
    nt = gm.node_tree
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.35
    nz.inputs["Detail"].default_value = 9.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = 0.42, (0.40, 0.115, 0.045, 1)
    ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = 0.74, (0.46, 0.30, 0.12, 1)
    nt.links.new(nz.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return sc


LINEUP = [("giraffe_0", 0.0, 0.6, 8), ("giraffe_1", 4.9, -0.2, -6), ("elephant_0", 10.2, 0.5, 10), ("elephant_1", 15.4, -0.3, -8),
          ("zebra_0", 19.6, 0.3, 12), ("zebra_1", 22.4, -0.3, -12), ("gazelle_0", 24.9, 0.2, 10), ("gazelle_1", 26.4, -0.4, -14)]


def render(names):
    import bpy
    bb = _bb()
    quick = bool(os.environ.get("QUICK"))
    smp = 16 if quick else 64
    for name in names:
        k = SPECIES[POSES[name]["sp"]].view
        bp.reset_scene()
        load_animal(bb, name)
        sc = savanna(bb, (640, 480) if quick else (960, 720), smp)
        bb.camera(sc, (0.25 * k, 0, 0.72 * k + (1.0 if k > 2 else 0.0)), -62, 9, 6.0 * k, lens=50)
        sc.render.filepath = os.path.join(PREV, name + ".png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
    if os.environ.get("VIEWS"):  # side, front and from above, for checking the shapes
        for name in names:
            k = SPECIES[POSES[name]["sp"]].view
            for tag, az, el, dist, tg in (("side", -90, 3, 5.0, None), ("front", -8, 6, 5.0, None), ("rear", 172, 6, 5.0, None),
                                          ("top", -90, 70, 6.5, None), ("head", -40, 8, 2.6, 1), ("headside", -90, 4, 2.6, 1),
                                          ("headfront", -5, 10, 2.6, 1), ("back34", 125, 15, 4.5, None), ("side2", 90, 8, 5.0, None), ("front34", -40, 12, 4.5, None),
                                          ("feet", -70, 4, 2.2, 2), ("farside", -90, 3, 5.0, 3)):
                if os.environ.get("VIEWTAGS") and tag not in os.environ["VIEWTAGS"].split(","):
                    continue
                bp.reset_scene()
                obs = load_animal(bb, name + ("_far" if tg == 3 else ""))
                sc = savanna(bb, (640, 480), 12)
                tgt = (0.25 * k, 0, 0.72 * k)
                if tg == 1:  # the head: the furthest point forward
                    from mathutils import Vector
                    vs = [obs[0].matrix_world @ v.co for v in obs[0].data.vertices]
                    hx = max(v.x for v in vs)
                    near = [v for v in vs if v.x > hx - 0.35 * k]
                    tgt = tuple(sum((Vector(v) for v in near), Vector()) / len(near))
                if tg == 2:
                    tgt = (0.0, 0, 0.22 * k)
                bb.camera(sc, tgt, az, el, dist * k, lens=50)
                sc.render.filepath = os.path.join(os.environ["VIEWS"], "%s_%s.png" % (name, tag))
                bpy.ops.render.render(write_still=True)
    if len(names) == len(MODELS) or os.environ.get("LINEUP"):
        bp.reset_scene()
        for n, x, y, yaw in LINEUP:
            load_animal(bb, n, x, y, yaw)
        sc = savanna(bb, (1200, 420) if quick else (2400, 840), smp)
        bb.camera(sc, (13.2, 0, 2.55), -90 + 5, 4, 70, lens=85)
        sc.render.filepath = os.path.join(PREV, "safari_lineup.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
        bp.reset_scene()
        load_animal(bb, "zebra_1")
        load_animal(bb, "gazelle_1", 1.5, -1.5, -10)
        load_animal(bb, "gazelle_0", -0.9, -2.0, 14)
        load_animal(bb, "zebra_0", -4.4, 1.3, 14)
        load_animal(bb, "elephant_0", -2.3, 9.6, 10)
        load_animal(bb, "giraffe_0", -11.0, 9.6, 6)
        sc = savanna(bb, (640, 480) if quick else (1280, 960), smp)
        bb.camera(sc, (0.3, 0, 1.45), -54, 4, 8.2, lens=35)
        sc.render.filepath = os.path.join(PREV, "safari_close.png")
        bpy.ops.render.render(write_still=True)
        print("rendered", sc.render.filepath)
        bp.reset_scene()
        for n, x, y, yaw in LINEUP:
            load_animal(bb, n + "_far", x, y, yaw)
        sc = savanna(bb, (1200, 420), 24)
        bb.camera(sc, (13.2, 0, 2.55), -90 + 5, 4, 70, lens=85)
        sc.render.filepath = os.path.join(PREV, "safari_far.png")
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
            sp = SPECIES[POSES[name]["sp"]]
            for far in (False, True):
                m = build(name, far)
                n, lim = len(m.tris), sp.far_budget if far else sp.budget
                assert n <= lim, "%s: %d triangles, over the budget of %d" % (name, n, lim)
                bp.export_model(name + ("_far" if far else ""), ATLAS, m)
    if "previews" in steps:
        render(names)
    if "check" in steps and not check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
