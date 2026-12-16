# build_sheep.py - builds the textured sheep that graze the moor, the farmland, the fjords, the coast
# and Provence, and their one texture atlas:
#
#     sheep_0/1/2       white-faced lowland ewe (Texel like): a broad level back, a deep round barrel and a
#                       square rump under a short, dense, close fleece, creamy, yellowed down the flanks
#                       and dirty on the belly and the britch; a clean white face and legs, a dark nose,
#                       a Roman nose, the ears held sideways, the tail docked
#     blackface_0/1/2   Scottish Blackface ewe: a black face with a grey-white muzzle and a broken white
#                       blaze, legs mottled black and white, ewe-sized horns curling back, down and
#                       forward with the ears sticking out through the curl, a longer, coarser fleece
#                       hanging lower in locks, the tail left long
#     pose _0 grazing (head down in the grass), _1 standing alert (head up, turned about 25 degrees),
#     _2 lying (legs folded under, head up).  <name>_far is each one's stand-in of under 100 triangles.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/animals/build_sheep.py              # textures + models + previews + check
#     python3 -I tools/animals/build_sheep.py textures     # only the atlas
#     python3 -I tools/animals/build_sheep.py models       # only the .glb files
#     python3 -I tools/animals/build_sheep.py previews     # only the preview renders
#     python3 -I tools/animals/build_sheep.py sheep_1 ...  # any step, only for these models
#     python3 -I tools/animals/build_sheep.py check        # verify the written files
#     python3 -I tools/animals/build_sheep.py views        # side/front/top turnarounds into /tmp/sheep_views
#
# Output (relative to the repo root):
#     game/assets/models/<name>.glb, <name>_far.glb
#     game/assets/plants/textures/sheep_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/<name>.png, sheep_lineup.png, sheep_close.png
#
# The sheep use the textured plants' and buildings' pipeline (tools/plants/build_plants.py and
# tools/buildings/build_buildings.py have the conventions): Y up, metres, origin at the centre of the
# footprint on the ground (hooves at y = 0, the lying ewe's belly at y = 0), THE HEAD TOWARDS +X; one
# mesh / one primitive per .glb with POSITION, NORMAL, TEXCOORD_0, smooth normals, material
# "plant:sheep", no images embedded; DirectX normal map (green = +Y down); baseColorFactor = the mean
# linear colour of the atlas's opaque texels (all of them: nothing is cut out). All UVs inside [0,1].
#
# The atlas: the white-faced ewe in the top half, the Blackface in the bottom half; in each a fleece
# sheet (rump to throat along U, the back's midline to the belly's along V, used mirrored by both
# flanks; body and neck are ONE closed skin drawn from its side outline, so there is no join at the
# shoulder), the head (poll to muzzle, top to chin, mirrored), a leg (wool to the fleece line just
# above the knee / hock, then hair, fetlock, pastern and a small cloven hoof; round the leg), the
# ear's two faces and the horn. Budget: 1400 triangles a sheep, 100 a far twin. Everything is
# procedural with fixed seeds, so the build is deterministic.
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
sys.path.insert(0, os.path.join(HERE, "..", "buildings"))
import build_plants as bp  # noqa: E402
from build_plants import fbm, smoothstep, save_rgb, encode_normal, rgb  # noqa: E402

TEX, PREV, MODEL_DIR = bp.TEX, bp.PREV, bp.MODEL_DIR
ATLAS = "sheep"
S = 1024
PAD = 5  # texels painted beyond each region's UV rectangle
BUDGET, FAR_BUDGET = 1400, 100

# The regions of one variant's half of the atlas (x0, y0, x1, y1) and what they span in metres.
REG = {"fleece": (0, 0, 648, 388), "leg": (0, 388, 448, 512), "ear": (448, 388, 648, 512),
       "head": (648, 0, 1024, 272), "horn": (648, 272, 1024, 348), "spare": (648, 348, 1024, 512)}
METRES = {"fleece": (1.50, 1.12), "leg": (0.50, 0.17), "ear": (0.24, 0.06), "head": (0.300, 0.20), "horn": (0.30, 0.10),
          "spare": (0.5, 0.2)}
HEAD_BACK, HEAD_LEN = 0.05, 0.300  # the head's region starts this far behind the poll, and its length
HEAD_TIP_D = 0.248                 # from the poll to the tip of the muzzle
EYE_D, EYE_T = 0.082, 0.31         # the eye: from the poll, and down the head's side (t)


def uv(var, reg, s, t):
    """Texture coordinates of (s, t) in [0,1]^2 of a region of variant 0 (white face) or 1 (Blackface)."""
    x0, y0, x1, y1 = REG[reg]
    px = x0 + PAD + min(max(s, 0.0), 1.0) * (x1 - x0 - 2 * PAD)
    py = y0 + PAD + min(max(t, 0.0), 1.0) * (y1 - y0 - 2 * PAD) + 512 * var
    return (px / S, py / S)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def mix(a, b, t):
    a, b, t = np.asarray(a, np.float32), np.asarray(b, np.float32), np.asarray(t, np.float32)
    if (a.ndim == 3 or b.ndim == 3 or a.shape[-1:] == (3,) or b.shape[-1:] == (3,)) and t.ndim == 2:
        t = t[..., None]
    return a + (b - a) * t


def worley(X, Y, cx, cy, rng, jitter=0.95):
    """Cellular noise: distance to the nearest and the second nearest feature point (in cells), and a
    random value of the nearest one's cell."""
    gx, gy = X / cx, Y / cy
    ix, iy = np.floor(gx).astype(int), np.floor(gy).astype(int)
    fx, fy = gx - ix, gy - iy
    ix -= ix.min() - 1
    iy -= iy.min() - 1
    shape = (iy.max() + 2, ix.max() + 2)
    px, py, val = (rng.random(shape) - 0.5) * jitter + 0.5, (rng.random(shape) - 0.5) * jitter + 0.5, rng.random(shape)
    d1 = np.full(X.shape, 9.0, np.float32)
    d2 = np.full(X.shape, 9.0, np.float32)
    v1 = np.zeros(X.shape, np.float32)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            d = np.hypot(dx + px[iy + dy, ix + dx] - fx, dy + py[iy + dy, ix + dx] - fy).astype(np.float32)
            near = d < d1
            d2 = np.where(near, d1, np.minimum(d2, d))
            v1 = np.where(near, val[iy + dy, ix + dx], v1)
            d1 = np.where(near, d, d1)
    return d1, d2, v1


class Sheet:
    """One region being painted: s, t in [0,1] over its UV rectangle (and a little beyond), X, Y in metres."""

    def __init__(self, reg, seed):
        x0, y0, x1, y1 = REG[reg]
        self.w, self.h = x1 - x0, y1 - y0
        self.wm, self.hm = METRES[reg]
        self.rng = np.random.default_rng(seed)
        s = (np.arange(self.w) + 0.5 - PAD) / (self.w - 2 * PAD)
        t = (np.arange(self.h) + 0.5 - PAD) / (self.h - 2 * PAD)
        self.s = np.broadcast_to(s[None, :], (self.h, self.w)).astype(np.float32)
        self.t = np.broadcast_to(t[:, None], (self.h, self.w)).astype(np.float32)
        self.X, self.Y = self.s * self.wm, self.t * self.hm
        self.ppx, self.ppy = (self.w - 2 * PAD) / self.wm, (self.h - 2 * PAD) / self.hm
        self.col = np.zeros((self.h, self.w, 3), np.float32)
        self.hgt = np.zeros((self.h, self.w), np.float32)  # metres
        self.rough = np.full((self.h, self.w), 0.9, np.float32)
        self.ao = np.ones((self.h, self.w), np.float32)

    def noise(self, fx, fy=None, beta=2.0):
        """Fractal noise (zero mean, unit std) whose largest features are fx by fy metres."""
        fy = fx if fy is None else fy
        return fbm(self.rng, self.h, self.w, beta, 1.0, fx / (self.w / self.ppx), fy / (self.h / self.ppy))

    def put(self, m, col=None, hgt=None, rough=None, ao=None):
        m = np.clip(m, 0, 1).astype(np.float32)
        if col is not None:
            self.col = self.col * (1 - m[..., None]) + np.asarray(col, np.float32) * m[..., None]
        if hgt is not None:
            self.hgt = self.hgt * (1 - m) + hgt * m
        if rough is not None:
            self.rough = self.rough * (1 - m) + rough * m
        if ao is not None:
            self.ao = self.ao * (1 - m) + ao * m

    def ell(self, x, y, rx, ry, soft=0.25, ang=0.0):
        """A soft-edged ellipse (metres), 1 inside."""
        dx, dy = self.X - x, self.Y - y
        c, s_ = math.cos(ang), math.sin(ang)
        d = np.hypot((dx * c + dy * s_) / rx, (-dx * s_ + dy * c) / ry)
        return np.clip((1 - d) / soft, 0, 1)


# The colours, variant 0 (white face) and 1 (Blackface).
WOOL_TIP = [rgb(233, 223, 197), rgb(224, 219, 204)]
WOOL_MID = [rgb(219, 206, 175), rgb(205, 198, 180)]
WOOL_DEEP = [rgb(190, 174, 140), rgb(160, 151, 134)]
WOOL_DIRT = [rgb(158, 141, 110), rgb(128, 116, 96)]
WOOL_STAIN = [rgb(206, 185, 138), rgb(192, 178, 144)]
HAIR_WHITE = rgb(232, 226, 212)
HAIR_BLACK = rgb(34, 31, 30)


def wool(L, var, fine=1.0):
    """Fleece. Returns the height in 0..1, a soft shade in 0..1 for the albedo (1 on the staple tips, 0
    down in the partings; smooth, so the colour stays calm and the relief carries the detail) and a
    random tone per lump.
    The white-faced ewe's is short, dense and close: soft lumps of staple tips three centimetres across
    (the 'cauliflower' of a down fleece) on broader swells, a few partings, a fine crimp over it all.
    The Blackface's is long and coarse and hangs in wavy locks down the flank (along t)."""
    rng = L.rng
    wx, wy = L.noise(0.12, beta=4.0) * 0.010, L.noise(0.12, beta=4.0) * 0.010
    X, Y = L.X + wx, L.Y + wy
    swl = np.clip(L.noise(0.11, beta=3.4) * 0.30 + 0.5, 0, 1)           # the broad swells
    if var == 0:
        d1, d2, v = worley(X, Y, 0.034 * fine, 0.031 * fine, rng, jitter=1.0)
        e1, e2, _ = worley(X + 0.013, Y + 0.007, 0.015 * fine, 0.014 * fine, rng, jitter=1.0)
        lump = np.clip(1 - (d1 / 0.78) ** 2, 0, 1) * (0.45 + 0.55 * smoothstep(0.0, 0.45, d2 - d1))
        tips = np.clip(1 - (e1 / 0.80) ** 2, 0, 1) * (0.5 + 0.5 * smoothstep(0.0, 0.40, e2 - e1))
        crimp = np.clip(L.noise(0.007, 0.005, beta=1.4) * 0.5 + 0.5, 0, 1)
        part = smoothstep(0.07, 0.0, np.abs(L.noise(0.20, beta=3.2))) * smoothstep(-0.2, 0.9, L.noise(0.3, beta=3.0))
        h = (0.46 * lump + 0.14 * tips + 0.28 * swl + 0.12 * crimp) * (1 - 0.5 * part)
        shade = np.clip(0.55 * lump + 0.20 * tips + 0.35 * swl, 0, 1) * (1 - 0.6 * part)
    else:
        X = X + L.noise(0.20, beta=4.0) * 0.014 + 0.005 * np.sin(Y * 2 * math.pi / 0.080 + 6 * L.noise(0.3, beta=4.0))
        d1, d2, v = worley(X, Y, 0.026 * fine, 0.120 * fine, rng, jitter=1.0)
        e1, e2, _ = worley(X + 0.011, Y, 0.011 * fine, 0.060 * fine, rng, jitter=1.0)
        lump = np.clip(1 - (d1 / 0.78) ** 2, 0, 1) * (0.45 + 0.55 * smoothstep(0.0, 0.45, d2 - d1))
        tips = np.clip(1 - (e1 / 0.80) ** 2, 0, 1) * (0.5 + 0.5 * smoothstep(0.0, 0.40, e2 - e1))
        strand = np.clip(L.noise(0.005, 0.07, beta=2.0) * 0.5 + 0.5, 0, 1)
        h = 0.40 * lump + 0.20 * tips + 0.22 * swl + 0.18 * strand
        shade = np.clip(0.55 * lump + 0.22 * tips + 0.33 * swl, 0, 1)
    return np.clip(h, 0, 1), shade, v


def paint_fleece(var):
    L = Sheet("fleece", 100 + var)
    h, shade, v = wool(L, var)
    s, t = L.s, L.t
    n1, n2, n3 = L.noise(0.30), L.noise(0.09), L.noise(0.03)
    tone = 0.975 + 0.030 * v + 0.022 * n1
    # Albedo: calm. The lumps only shade it a little; the relief is in the normal map.
    col = mix(WOOL_DEEP[var], WOOL_MID[var], smoothstep(0.02, 0.38, shade))
    col = mix(col, WOOL_TIP[var], smoothstep(0.30, 0.85, shade)) * tone[..., None]
    # Weather: the back bleached and a touch greyed, the flanks yellowed with lanolin towards the hem.
    grey = np.clip(smoothstep(0.34, 0.0, t) * (0.45 + 0.25 * n1), 0, 1)
    lum = col.mean(-1, keepdims=True)
    col = mix(col, lum * np.array([1.0, 1.0, 1.0], np.float32), grey * (0.18 if var == 0 else 0.50))
    stain = np.clip(smoothstep(0.28, 0.80, t) * (0.55 + 0.30 * n1) + 0.08 * n2, 0, 1)
    col = mix(col, WOOL_STAIN[var] * (0.90 + 0.12 * shade)[..., None], stain * (0.58 if var == 0 else 0.50))
    # Dirt: the belly, the britch (the back end, worst below the tail), a ragged soiled hem; matted,
    # so flatter too.
    belly = smoothstep(0.66, 0.94, t + 0.05 * n2 + 0.02 * n3)
    rear = smoothstep(0.17, 0.05, s + 0.025 * n2 + 0.01 * n3) * (0.20 + 0.80 * smoothstep(0.18, 0.62, t))
    hem = smoothstep(0.50, 0.84, t) * np.clip(0.25 + 0.5 * n2 + 0.2 * n3, 0, 1) * 0.5
    dirt = np.clip(np.maximum.reduce([belly * 0.90, rear * 0.80, hem]), 0, 1)
    col = mix(col, WOOL_DIRT[var] * (0.86 + 0.18 * shade)[..., None], dirt * 0.72)
    L.col = col
    L.hgt = h * (0.0062 if var == 0 else 0.0085) * (1 - 0.45 * dirt)
    L.rough = 0.98 - 0.03 * h
    L.ao = np.clip(0.80 + 0.30 * shade, 0, 1) * (1 - 0.28 * belly)
    return L


def hair(L, base, k=0.05):
    """Short hair: a base colour with fine streaks along s."""
    st = L.noise(0.03, 0.0035, beta=1.3)
    L.col = np.asarray(base, np.float32) * (1 + k * st + 0.035 * L.noise(0.08))[..., None]
    L.hgt = 0.0006 * st
    L.rough = np.full_like(L.hgt, 0.80)


def white_hair(L, k=0.93):
    return np.asarray(HAIR_WHITE * k, np.float32) * (1 + 0.05 * L.noise(0.03, 0.004, beta=1.3))[..., None]


def paint_head(var):
    L = Sheet("head", 200 + var)
    d = L.X - HEAD_BACK  # metres from the poll towards the muzzle
    t = L.t
    tip = HEAD_TIP_D
    ex, ey = HEAD_BACK + EYE_D, EYE_T * L.hm  # the eye
    if var == 0:
        hair(L, HAIR_WHITE)
        # Not a mask: the hair is thin over the muzzle and round the eye, where pink-grey skin shows;
        # the cheek and under the jaw are a little soiled; the bridge of the nose is the cleanest.
        L.col = mix(L.col, L.col * rgb(236, 220, 198), smoothstep(0.50, 1.0, t) * 0.7)
        L.col = mix(L.col, L.col * rgb(232, 206, 194), smoothstep(tip - 0.105, tip - 0.02, d) * 0.6)
        L.col = mix(L.col, L.col * rgb(224, 200, 190), L.ell(ex + 0.004, ey + 0.002, 0.040, 0.030, 0.8) * 0.55)
        L.col *= (1 - 0.05 * smoothstep(-0.3, 0.8, L.noise(0.05, beta=3.0)))[..., None]
    else:
        hair(L, HAIR_BLACK, 0.12)
        white = white_hair(L)
        # A black face mottled white: the muzzle grey-white round the nose and up the bridge with a
        # ragged edge, a broken white blaze on the forehead, white round the eye and scattered blotches
        # on the cheek, grizzled where black meets white.
        edge = 0.014 * L.noise(0.040, beta=3.0) + 0.004 * L.noise(0.008, beta=2.0)
        greywhite = white * np.array([0.90, 0.90, 0.92], np.float32)
        md = d + edge - 0.050 * smoothstep(0.40, 0.0, t) + 0.034 * smoothstep(0.55, 1.0, t)
        muzzle = smoothstep(tip - 0.118, tip - 0.086, md)
        L.put(muzzle * 0.96, greywhite)
        L.put(smoothstep(tip - 0.150, tip - 0.100, md) * (1 - muzzle) * 0.22, HAIR_WHITE * 0.62)   # grizzled where it meets the black
        # The blaze: faint and broken, down the forehead's midline towards the bridge of the nose.
        e2 = 0.05 * L.noise(0.040, beta=3.2)
        brk = smoothstep(-0.35, 0.35, L.noise(0.022, beta=2.6))
        blaze = smoothstep(0.13, 0.06, t + e2) * smoothstep(-0.004, 0.012, d + 0.2 * e2) * smoothstep(0.125, 0.085, d + 0.3 * e2)
        L.put(blaze * brk * 0.50, greywhite)
        nb = L.noise(0.040, beta=3.4) + 0.08 * L.noise(0.012, beta=2.2)
        L.put(smoothstep(1.75, 1.90, nb + 0.5 * smoothstep(0.60, 0.95, t)) * 0.80, white)   # a fleck or two on the jaw
        L.put(smoothstep(1.55, 1.70, -nb) * muzzle * 0.85, HAIR_BLACK * 1.4)              # and black ones in the white
        ring = L.ell(ex + 0.004, ey + 0.004, 0.027, 0.019, 0.5) * (1 - L.ell(ex, ey, 0.020, 0.014, 0.3))
        L.put(ring * 0.30, white)
        grizzle = smoothstep(1.9, 2.8, L.noise(0.006, beta=1.4)) * 0.06
        L.put(grizzle, HAIR_WHITE * 0.8)
    # The wool comes onto the poll and the cheek behind the ear.
    back = smoothstep(0.006, -0.020, d + 0.010 * L.noise(0.02))
    hw, _, _ = wool(L, var, fine=0.6)
    L.put(back, mix(WOOL_DEEP[var], WOOL_TIP[var], hw), hgt=hw * 0.006, rough=0.95, ao=0.6 + 0.4 * hw)
    # Nose and lips: dark leather, the nostrils two slanting commas, the upper lip cleft.
    nose_c = rgb(46, 38, 38) if var == 0 else rgb(26, 23, 23)
    lip_c = rgb(150, 122, 114) if var == 0 else rgb(60, 54, 52)
    nose = smoothstep(tip - 0.024, tip - 0.014, d + 0.003 * L.noise(0.01) - 0.008 * smoothstep(0.25, 0.0, t)) * smoothstep(0.36, 0.26, t)
    L.put(nose * (0.85 if var == 0 else 1.0), nose_c * (1 + 0.08 * L.noise(0.004, beta=1.0))[..., None], hgt=0.0, rough=0.45)
    mouth_y = (0.74 - 0.9 * np.clip(d - (tip - 0.075), 0, 1)) * L.hm
    lips = smoothstep(0.012, 0.004, np.abs(L.Y - mouth_y)) * smoothstep(tip - 0.080, tip - 0.060, d)
    L.put(lips * 0.55, lip_c)
    mouth = smoothstep(0.0028, 0.0010, np.abs(L.Y - mouth_y)) * smoothstep(tip - 0.078, tip - 0.064, d)
    L.put(mouth, rgb(34, 24, 23), hgt=-0.002, ao=0.5)
    cleft = smoothstep(0.035, 0.0, t) * smoothstep(tip - 0.022, tip - 0.012, d)  # the philtrum, on the midline
    L.put(cleft * 0.7, rgb(24, 18, 18), hgt=-0.002)
    nostril = L.ell(HEAD_BACK + tip - 0.017, 0.30 * L.hm, 0.0065, 0.017, 0.5, ang=-0.55)
    L.put(nostril, rgb(14, 10, 10), hgt=-0.004, rough=0.6, ao=0.35)
    # The eye: dark lids, an amber iris, the pupil a level slot; the tear duct a dark hollow in front.
    L.col *= (1 - 0.22 * L.ell(ex + 0.024, ey + 0.012, 0.030, 0.014, 1.0, ang=0.35))[..., None]
    L.put(L.ell(ex + 0.001, ey, 0.0200, 0.0150, 0.30), rgb(58, 44, 38) if var == 0 else rgb(14, 12, 11), hgt=0.0015, rough=0.6)
    L.put(L.ell(ex, ey, 0.0150, 0.0105, 0.22), rgb(150, 108, 46), hgt=0.004, rough=0.16)
    L.put(L.ell(ex, ey, 0.0150, 0.0105, 0.9) * L.ell(ex, ey - 0.006, 0.02, 0.008, 0.8) * 0.5, rgb(70, 48, 24))  # the lid's shadow
    L.put(L.ell(ex, ey + 0.0005, 0.0108, 0.0036, 0.35), rgb(10, 8, 8), rough=0.10)
    L.put(L.ell(ex - 0.005, ey - 0.004, 0.0024, 0.0018, 0.6) * 0.85, rgb(238, 238, 232))
    L.ao = np.minimum(L.ao, 1 - 0.25 * smoothstep(0.75, 1.0, t))
    return L


# Along the leg's sheet (s): wool to the fleece line just above the knee / hock, the joint, the cannon,
# the fetlock, the pastern down to the coronet, the hoof.
LEG_WOOL, LEG_KNEE, LEG_FET, LEG_COR = 0.27, 0.36, 0.73, 0.82


def paint_leg(var):
    L = Sheet("leg", 300 + var)
    s, t = L.s, L.t
    if var == 0:
        hair(L, HAIR_WHITE * 0.97)
        soil = np.clip((smoothstep(0.30, 0.36, s) * smoothstep(0.44, 0.38, s) * 0.45 + smoothstep(0.60, 0.80, s) * 0.60)
                       * (0.6 + 0.4 * L.noise(0.03)), 0, 1)
        L.put(soil * 0.5, rgb(170, 152, 120))
    else:
        # Mostly black, with small ragged white flecks and patches about the knee / hock and above
        # the hoof, and a grizzle of single white hairs.
        hair(L, HAIR_BLACK, 0.12)
        n = L.noise(0.030, 0.022, beta=3.0) + 0.25 * L.noise(0.008, 0.006, beta=2.0)
        where = (0.95 * smoothstep(0.28, 0.34, s) * smoothstep(0.50, 0.40, s) + 0.80 * smoothstep(0.60, 0.68, s) * smoothstep(0.83, 0.76, s)
                 + 0.04)
        L.put(smoothstep(1.08, 1.26, n * 0.55 + where) * 0.92, white_hair(L, 0.90))
        L.put(smoothstep(1.9, 2.8, L.noise(0.005, beta=1.4)) * 0.10, HAIR_WHITE * 0.8)
    # Above the fleece line the leg is in wool, dirty and in the body's shadow; the line is clean,
    # staple-ragged by a few millimetres only.
    hw, _, _ = wool(L, var, fine=0.7)
    top = smoothstep(LEG_WOOL + 0.006, LEG_WOOL - 0.006, s + 0.006 * L.noise(0.012, beta=2.0))
    L.put(top, mix(WOOL_DEEP[var], mix(WOOL_DIRT[var], WOOL_TIP[var], 0.80), smoothstep(0.05, 0.6, hw)), hgt=0.004 + hw * 0.004, rough=0.96)
    L.col *= (1 - 0.30 * smoothstep(LEG_WOOL + 0.035, LEG_WOOL, s) * (1 - top))[..., None]  # its shadow on the hair below
    L.ao = 1 - 0.25 * smoothstep(0.26, 0.0, s)
    # The hoof: dark horn with growth rings, cloven down the front (t = 0.5) and the heel (t = 0, 1),
    # the hair hanging raggedly over the coronet.
    horn = rgb(66, 59, 52) if var == 0 else rgb(34, 31, 29)
    hoof = smoothstep(LEG_COR - 0.006, LEG_COR + 0.008, s + 0.006 * L.noise(0.005, beta=1.0))
    rings = np.sin(L.X * 2 * math.pi / 0.006 + 2 * L.noise(0.05))
    L.put(hoof, horn * (1 + 0.10 * rings + 0.12 * L.noise(0.02))[..., None], hgt=0.0015 + 0.0004 * rings, rough=0.40)
    dt = np.minimum(np.abs(t - 0.5), np.minimum(t, 1 - t) * 1.4)
    cleft = smoothstep(0.040, 0.012, dt) * smoothstep(LEG_COR - 0.01, LEG_COR + 0.04, s)
    L.put(cleft, rgb(14, 12, 11), hgt=-0.004, rough=0.7, ao=0.3)
    return L


def paint_ear(var):
    L = Sheet("ear", 400 + var)
    inner = L.s >= 0.5
    if var == 0:
        hair(L, HAIR_WHITE * 0.97)
        skin = rgb(222, 184, 172)
    else:
        hair(L, HAIR_BLACK, 0.12)
        L.put(smoothstep(0.5, 0.9, L.noise(0.03, beta=3.0)) * (1 - inner) * 0.9, white_hair(L, 0.9))
        skin = rgb(120, 92, 88)
    a = np.where(inner, (L.s - 0.5) * 2, L.s * 2)  # along the ear on each face
    mid = smoothstep(0.44, 0.16, np.abs(L.t - 0.5)) * smoothstep(0.02, 0.2, a) * smoothstep(0.98, 0.7, a)
    L.put(mid * inner * 0.75, skin * (1 + 0.05 * L.noise(0.01))[..., None], hgt=-0.002 * mid, rough=0.6)
    L.put(mid * inner * smoothstep(0.45, 0.05, a) * 0.6, skin * 0.45)  # the dark of the ear's opening
    L.ao = 1 - 0.35 * mid * inner
    return L


def paint_horn(var):
    L = Sheet("horn", 500 + var)
    s = L.s
    ridge = np.sin(L.X * 2 * math.pi / 0.010 + 1.5 * L.noise(0.06) + 2.0 * L.noise(0.02))
    base = mix(rgb(128, 108, 82), rgb(196, 180, 148), smoothstep(0.05, 0.95, s))
    L.col = base * (1 + 0.20 * ridge + 0.12 * L.noise(0.03, 0.006))[..., None]
    L.col = mix(L.col, rgb(84, 72, 58), smoothstep(0.12, 0.0, s) * 0.6)
    L.hgt = 0.0020 * ridge * smoothstep(1.0, 0.6, s)
    L.rough = np.full_like(L.hgt, 0.55)
    L.ao = 0.75 + 0.25 * (ridge * 0.5 + 0.5)
    return L


def paint_spare(var, fleece):
    """The unused corner takes the fleece's mean, so the atlas's mean colour is a sheep's."""
    L = Sheet("spare", 600 + var)
    L.col[:] = fleece.col.reshape(-1, 3).mean(0)
    L.rough[:] = 0.95
    return L


def build_textures():
    col = np.zeros((S, S, 3), np.float32)
    nrm = np.zeros((S, S, 3), np.float32)
    rough = np.zeros((S, S), np.float32)
    ao = np.ones((S, S), np.float32)
    for var in (0, 1):
        fleece = paint_fleece(var)
        sheets = {"fleece": fleece, "head": paint_head(var), "leg": paint_leg(var), "ear": paint_ear(var),
                  "horn": paint_horn(var), "spare": paint_spare(var, fleece)}
        for reg, L in sheets.items():
            x0, y0, x1, y1 = REG[reg]
            sl = (slice(y0 + 512 * var, y1 + 512 * var), slice(x0, x1))
            p = np.pad(L.hgt, 1, mode="edge")  # take the single-texel roughness off, so the normals don't glitter
            k = (1, 2, 1)
            hs = sum(k[i] * k[j] * p[i:i + L.h, j:j + L.w] for i in range(3) for j in range(3)) / 16.0
            gy, gx = np.gradient(hs)
            n = np.stack([-gx * L.ppx, -gy * L.ppy, np.ones_like(gx)], -1)  # DirectX: green = down the image
            col[sl], nrm[sl], rough[sl], ao[sl] = np.clip(L.col, 0, 1), n / np.linalg.norm(n, axis=-1, keepdims=True), L.rough, L.ao
    os.makedirs(TEX, exist_ok=True)
    save_rgb(os.path.join(TEX, ATLAS + "_albedo.jpg"), col, 92)
    save_rgb(os.path.join(TEX, ATLAS + "_normal.png"), encode_normal(nrm))
    save_rgb(os.path.join(TEX, ATLAS + "_rough.jpg"), np.clip(rough, 0, 1), 90)
    save_rgb(os.path.join(TEX, ATLAS + "_mask.png"), np.ones((S, S), np.float32))
    save_rgb(os.path.join(TEX, ATLAS + "_ao.png"), np.clip(ao, 0, 1))
    print("wrote the %s atlas to %s" % (ATLAS, TEX))


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
V = lambda *p: np.array(p, float)  # noqa: E731
UP = V(0, 1, 0)


def unit(v):
    v = np.asarray(v, float)
    return v / max(np.linalg.norm(v), 1e-12)


class Mesh:
    """Parts with their own vertices and UVs; each is turned outwards and smooth-shaded on its own."""

    def __init__(self):
        self.parts = []
        self.P, self.UV, self.T = [], [], []

    def vert(self, p, tc):
        self.P.append(np.asarray(p, float))
        self.UV.append(tc)
        return len(self.P) - 1

    def tri(self, a, b, c):
        self.T.append((a, b, c))

    def band(self, r0, r1, wrap):
        n = len(r0)
        for k in range(n if wrap else n - 1):
            a, b, c, d = r0[k], r0[(k + 1) % n], r1[(k + 1) % n], r1[k]
            self.tri(a, b, c)
            self.tri(a, c, d)

    def fan(self, ring, centre, wrap):
        n = len(ring)
        for k in range(n if wrap else n - 1):
            self.tri(ring[k], ring[(k + 1) % n], centre)

    def end(self, clamp=None):
        """Close the part begun since the last end(): turn its triangles outwards."""
        P, T = np.array(self.P), np.array(self.T)
        if clamp is not None:
            P[:, 1] = np.maximum(P[:, 1], clamp)
        c = P.mean(0)
        vol = np.einsum("ij,ij->i", P[T[:, 0]] - c, np.cross(P[T[:, 1]] - c, P[T[:, 2]] - c)).sum()
        if vol < 0:
            T = T[:, ::-1]
        self.parts.append((P, list(self.UV), T))
        self.P, self.UV, self.T = [], [], []

    def flipped(self):
        """The last part was built inside out on purpose (a mirrored one): turn it."""
        P, U, T = self.parts[-1]
        self.parts[-1] = (P, U, T[:, ::-1])

    def builder(self):
        """A build_plants MeshBuilder with smooth normals (welded by position within each part)."""
        mb = bp.MeshBuilder()
        for P, U, T in self.parts:
            gn = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
            keep = np.linalg.norm(gn, axis=1) > 1e-9
            T, gn = T[keep], gn[keep]
            key = {}
            idx = np.array([key.setdefault(tuple(np.round(p, 5)), len(key)) for p in P])
            acc = np.zeros((len(key), 3))
            for j in range(3):
                # weight by area and by the corner's angle
                e1 = P[T[:, (j + 1) % 3]] - P[T[:, j]]
                e2 = P[T[:, (j + 2) % 3]] - P[T[:, j]]
                ang = np.arccos(np.clip(np.einsum("ij,ij->i", e1, e2) / (np.linalg.norm(e1, axis=1) * np.linalg.norm(e2, axis=1) + 1e-12), -1, 1))
                np.add.at(acc, idx[T[:, j]], gn / (np.linalg.norm(gn, axis=1, keepdims=True) + 1e-12) * ang[:, None])
            N = acc / (np.linalg.norm(acc, axis=1, keepdims=True) + 1e-12)
            base = len(mb.verts)
            mb.verts += [tuple(float(x) for x in p) for p in P]
            for (a, b, c), g in zip(T, gn):
                g = g / np.linalg.norm(g)
                nn = [N[idx[i]] if N[idx[i]] @ g > 0.05 else unit(N[idx[i]] + g) for i in (a, b, c)]
                mb.tris.append((base + a, base + b, base + c))
                mb.uvs.append([U[a], U[b], U[c]])
                mb.nrm.append([tuple(n) for n in nn])
        return mb


Z = V(0, 0, 1)


def roty(p, a, pivot=(0, 0, 0)):
    """Turn about the vertical through pivot, +X towards +Z."""
    p, pv = np.asarray(p, float), np.asarray(pivot, float)
    d = p - pv
    c, s = math.cos(a), math.sin(a)
    return pv + V(d[0] * c - d[2] * s, d[1], d[0] * s + d[2] * c)


def swell(p, seed):
    """A smooth field in -1..1 over space: the broad swells of a long fleece (features of 13 to 26 cm)."""
    rng = np.random.default_rng(seed)
    g = 0.0
    for _ in range(4):
        k = unit(rng.normal(size=3)) * rng.uniform(2 * math.pi / 0.26, 2 * math.pi / 0.13)
        g += math.sin(float(k @ np.asarray(p, float)) + rng.uniform(0, 2 * math.pi))
    return g / 2.2


def section(top, bot, side, w, cf=0.5, et=2.4, eb=2.2, pear=0.0, ts=1.0):
    """A cross-section given by its top and bottom points on the midline, the sideways direction and the
    half width: a superellipse (exponent et above the widest line, eb below it), widest at the fraction
    cf of the way up; `pear` > 0 widens it below and narrows it above. `ts` scales its texture's t."""
    top, bot = np.asarray(top, float), np.asarray(bot, float)
    c = bot + (top - bot) * cf
    return dict(c=c, side=np.asarray(side, float), up=unit(top - bot), w=w, hu=np.linalg.norm(top - c), hd=np.linalg.norm(c - bot),
                et=et, eb=eb, pear=pear, ts=ts)


def ring_points(r, n):
    """n points round a section from the top by +side, each with its distance from the top midline in
    0..1 (the same down both flanks, so the texture is mirrored)."""
    pts = []
    for k in range(n):
        th = 2 * math.pi * k / n
        cs, sn = math.cos(th), math.sin(th)
        e = r["et"] if cs >= 0 else r["eb"]
        x = r["w"] * math.copysign(abs(sn) ** (2 / e), sn)
        yn = math.copysign(abs(cs) ** (2 / e), cs)
        x *= 1 - r["pear"] * yn
        y = (r["hu"] if cs >= 0 else r["hd"]) * yn
        pts.append((r["c"] + r["side"] * x + r["up"] * y, k / (n / 2) if k <= n / 2 else (n - k) / (n / 2)))
    return pts


def skin(m, var, reg, rings, n, tail, nose, s0=0.0, s_len=None, s1=1.0, t0=0.0, lump=0.0, seed=0, hem=0.0):
    """One closed skin through the sections, from the point `tail` to the point `nose`; the texture's s
    runs along the centres (from s0, s_len metres to the sheet, or to s1 at the nose), t down both
    flanks. `lump` swells the surface like a long fleece, `hem` makes its lower edge ragged."""
    cs = [r["c"] for r in rings]
    pts = [np.asarray(tail, float)] + cs + [np.asarray(nose, float)]
    rad = [0.0] + [(r["w"] + r["hu"] + r["hd"]) / 3 if s_len else 0.0 for r in rings] + [0.0]  # (the length is the surface's, so the ends aren't smeared)
    ln = np.cumsum([0.0] + [math.hypot(np.linalg.norm(pts[i + 1] - pts[i]), rad[i + 1] - rad[i]) for i in range(len(pts) - 1)])
    sv = s0 + ln / s_len if s_len else s0 + (s1 - s0) * ln / ln[-1]
    idx = []
    for i, r in enumerate(rings):
        row = []
        for k, (p, tv) in enumerate(ring_points(r, n)):
            if lump:
                p = r["c"] + (p - r["c"]) * (1 + lump * swell(p, seed) * (0.5 + 0.7 * tv))
            if hem and 0.60 < tv < 0.95:
                p = p - UP * hem * (0.5 + 0.5 * math.sin(i * 2.4 + k * 1.7 + seed))
            row.append(m.vert(p, uv(var, reg, sv[i + 1], t0 + tv * r["ts"])))
        idx.append(row)
    m.fan(idx[0][::-1], m.vert(pts[0], uv(var, reg, sv[0], t0 + 0.5 * rings[0]["ts"])), True)
    for a, b in zip(idx, idx[1:]):
        m.band(a, b, True)
    m.fan(idx[-1], m.vert(pts[-1], uv(var, reg, sv[-1], t0 + 0.5 * rings[-1]["ts"])), True)


def tube(m, var, reg, stations, n, cap=True, open_top=True, flat=None, foot=False, cloven=0.0):
    """A limb through stations (centre, radius fore and aft, radius sideways, s); the texture goes round
    it with its seam at the back. `foot` sets the last ring flat on the ground; `cloven` notches its
    front, between the two toes."""
    cs = [np.asarray(st[0], float) for st in stations]
    rings = []
    for i, st in enumerate(stations):
        t = unit(cs[min(i + 1, len(cs) - 1)] - cs[max(i - 1, 0)])
        last = i == len(cs) - 1
        if flat is not None or (foot and last):
            t = unit(flat if flat is not None else V(0, -1, 0))
        side = Z - t * t[2]
        side = unit(side) if np.linalg.norm(side) > 1e-6 else V(0, 1, 0)
        fwd = np.cross(side, t)
        ring = []
        for k in range(n + 1):
            a = 2 * math.pi * k / n + math.pi  # from the back, round
            f = math.cos(a)
            if cloven and last and 2 * k == n:
                f *= 1 - cloven
            ring.append(m.vert(cs[i] + fwd * (st[1] * f) + side * (st[2] * math.sin(a)), uv(var, reg, st[3], k / n)))
        rings.append(ring)
    for a, b in zip(rings, rings[1:]):
        m.band(a, b, False)
    if cap:
        m.fan(rings[-1], m.vert(cs[-1], uv(var, reg, stations[-1][3], 0.25)), False)
    if not open_top:
        m.fan(rings[0][::-1], m.vert(cs[0], uv(var, reg, stations[0][3], 0.25)), False)


# A ewe in full fleece, standing: 0.73 m at the withers, 0.92 m from the dock to the brisket, 0.52 m
# across the barrel. Body and neck are ONE skin, drawn as its outline from the side: for each section
# the point on the top line and the point on the bottom line (so the back is as level, the rump as
# square, the barrel as deep and the brisket as full as drawn, and the neck leaves the shoulders
# without a join), and the half width. The head pokes out of the wool at the end of the neck.
# The body, common to all poses: top (x, y), bottom (x, y), half width, top exponent, bottom exponent.
BODY = [((-0.474, 0.634), (-0.466, 0.458), 0.104, 2.0, 2.0),
        ((-0.452, 0.682), (-0.446, 0.392), 0.166, 2.1, 2.0),
        ((-0.408, 0.710), (-0.408, 0.338), 0.212, 2.2, 2.05),
        ((-0.330, 0.732), (-0.335, 0.304), 0.240, 2.3, 2.1),
        ((-0.215, 0.742), (-0.215, 0.280), 0.256, 2.4, 2.1),
        ((-0.090, 0.740), (-0.090, 0.266), 0.262, 2.4, 2.1),
        ((0.035, 0.735), (0.035, 0.264), 0.256, 2.35, 2.1),
        ((0.150, 0.731), (0.155, 0.276), 0.238, 2.3, 2.1)]
BODY_TAIL = (-0.484, 0.548)
# The neck of each pose, from the shoulder to the head, in the same terms (top, bottom, half width).
NECK_UP = [((0.240, 0.740), (0.262, 0.302), 0.206), ((0.308, 0.770), (0.340, 0.362), 0.168), ((0.352, 0.820), (0.398, 0.470), 0.134),
           ((0.382, 0.872), (0.430, 0.595), 0.110), ((0.402, 0.916), (0.452, 0.705), 0.092)]
NECK_DOWN = [((0.240, 0.722), (0.258, 0.296), 0.206), ((0.322, 0.690), (0.330, 0.300), 0.172), ((0.398, 0.622), (0.378, 0.284), 0.138),
             ((0.462, 0.520), (0.410, 0.250), 0.110), ((0.506, 0.412), (0.430, 0.210), 0.092)]
FLEECE_LEN = METRES["fleece"][0]
HEAD_SCALE = 1.08
# Each pose: the neck and its end point (inside the head), the poll (the head's origin), the head's
# pitch and yaw in degrees, how far the body is lowered, the legs and how far each foot has stepped.
POSES = {
    0: dict(neck=NECK_DOWN, end=(0.500, 0.290), poll=(0.492, 0.300), pitch=-63, yaw=0, drop=0.0, legs="stand", step=(0.05, -0.015, -0.02, 0.045)),
    1: dict(neck=NECK_UP, end=(0.462, 0.822), poll=(0.446, 0.852), pitch=-22, yaw=25, drop=0.0, legs="stand", step=(0.0, 0.02, 0.015, -0.01)),
    2: dict(neck=NECK_UP, end=(0.462, 0.822), poll=(0.446, 0.852), pitch=-16, yaw=-14, drop=0.300, legs="lie", step=(0, 0, 0, 0)),
}
# The head from the poll forwards: d, the top line, the bottom line (the jaw), the half width. Broad
# between the eyes, deep at the jaw, the nose's line bowed (a Roman nose), the muzzle broad and blunt.
HEAD = [(-0.036, 0.040, -0.052, 0.048), (0.000, 0.056, -0.070, 0.064), (0.045, 0.062, -0.083, 0.073), (0.090, 0.061, -0.082, 0.068),
        (0.135, 0.056, -0.072, 0.055), (0.176, 0.047, -0.064, 0.048), (0.212, 0.033, -0.059, 0.045), (0.237, 0.013, -0.055, 0.039)]
HEAD_TIP = (HEAD_TIP_D, -0.030)
NECK_YAW = 0.45  # the share of the head's turn that the neck takes
PIVOT = (0.27, 0, 0)


def body_sections(var, pose):
    """The sections of body and neck, and the two end points."""
    P = POSES[pose]
    drop, lie = P["drop"], P["legs"] == "lie"
    yaw = math.radians(P["yaw"])
    wide = (1.08 if lie else 1.0) * (0.95 if var else 1.0)  # the hill ewe is narrower; lying, the barrel spreads
    out = []
    for i, (top, bot, w, et, eb) in enumerate(BODY):
        hang = 0.045 * min(1.0, i / 2.0) if var else 0.0  # the Blackface's fleece hangs lower
        out.append(section(V(top[0], top[1] - drop + (0.006 if var else 0), 0), V(bot[0], bot[1] - drop - hang, 0), Z, w * wide,
                           cf=0.50 if var else 0.54, et=et - (0.15 if var else 0), eb=eb, pear=0.07 if var else 0.03))
    m = len(P["neck"])
    for j, (top, bot, w) in enumerate(P["neck"]):
        a = yaw * NECK_YAW * (j + 1) / m
        full = 1.0 + (0.06 if var else 0.0) * (1 - j / (m - 1.0))  # the Blackface's ruff is longer
        hang = 0.045 * (1 - j / 2.0) if var and j < 2 else 0.0
        tp, bt = V(top[0], top[1] - drop, 0), V(bot[0], max(bot[1] - drop - hang, -0.05), 0)
        out.append(section(roty(tp, a, PIVOT), roty(bt, a, PIVOT), roty(Z, a), w * full * (1.04 if lie and j == 0 else 1.0), cf=0.52,
                           et=2.3 - 0.04 * j, eb=2.1, pear=0.02, ts=1.0 - 0.085 * (j + 1)))
    tail = V(BODY_TAIL[0], BODY_TAIL[1] - drop, 0)
    end = roty(V(P["end"][0], P["end"][1] - drop, 0), yaw * NECK_YAW, PIVOT)
    return out, tail, end


def build_body(m, var, pose, n=16, far=False):
    lie = POSES[pose]["legs"] == "lie"
    seed = 700 + 10 * var + pose
    sec, tail, end = body_sections(var, pose)
    if far:
        sec = [sec[1], sec[4], sec[7], sec[9], sec[12]]
        skin(m, var, "fleece", sec, n, tail, end, s_len=FLEECE_LEN)
    else:
        skin(m, var, "fleece", sec, n, tail, end, s_len=FLEECE_LEN, lump=0.012 if var else 0.0, seed=seed,
             hem=0.0 if lie or not var else 0.022)
    m.end(clamp=0.0 if lie else None)


def head_xf(pose):
    P = POSES[pose]
    yaw, pitch = math.radians(P["yaw"]), math.radians(P["pitch"])
    poll = roty(V(P["poll"][0], P["poll"][1] - P["drop"], 0), yaw * NECK_YAW, PIVOT)
    cp, sp = math.cos(pitch), math.sin(pitch)

    def xf(p, vec=False):
        p = np.asarray(p, float) * (1.0 if vec else HEAD_SCALE)
        q = V(p[0] * cp - p[1] * sp, p[0] * sp + p[1] * cp, p[2])
        q = roty(q, yaw)
        return q if vec else q + poll
    return xf


def build_head(m, var, pose, n=10, far=False):
    xf = head_xf(pose)
    hd = [HEAD[2], HEAD[6]] if far else HEAD
    side = xf(Z, True)
    sec = [section(xf(V(d, top, 0)), xf(V(d, bot, 0)), side, w * HEAD_SCALE, cf=0.56, et=2.5, eb=2.3, pear=-0.10 + 0.9 * max(d - 0.10, 0))
           for (d, top, bot, w) in hd]
    back = xf(V(hd[0][0] - 0.012, -0.004, 0))
    tip = xf(V(HEAD_TIP[0], HEAD_TIP[1], 0))
    s0 = (hd[0][0] - 0.012 + HEAD_BACK) / HEAD_LEN
    skin(m, var, "head", sec, n, back, tip, s0=s0, s1=(HEAD_TIP[0] + HEAD_BACK) / HEAD_LEN)
    m.end()
    if far:
        return
    for sgn in (1, -1):
        # The ear: a leaf held out sideways, just behind and below the poll (the Blackface's level, under
        # the horn), its hollow to the front and down.
        if var == 0:
            root, along, ln, wd = V(-0.004, 0.022, 0.054 * sgn), unit(V(-0.30, 0.16, 1.0 * sgn)), 0.112, 0.058
        else:
            root, along, ln, wd = V(-0.006, -0.004, 0.056 * sgn), unit(V(-0.22, -0.10, 1.0 * sgn)), 0.104, 0.054
        face_to = V(1.0, 0.10, 0.30 * sgn)  # the hollow looks forwards and a little outwards
        nrm = unit(face_to - along * (face_to @ along))
        across = np.cross(nrm, along) * sgn  # upwards-ish
        # A thick, cupped leaf: the rim curls forward, the back is a rounded shell through a ring of its
        # own (so the ear has a body seen from behind or above), the front a hollow.
        outline = [(0.0, 0.5 - 0.24), (0.20, 0.06), (0.50, 0.0), (0.80, 0.20), (1.0, 0.5), (0.80, 0.80), (0.50, 1.0), (0.20, 0.94),
                   (0.0, 0.5 + 0.24)]
        thick = 0.013

        def ear_pt(a, b, k, back):
            # k = 1 on the rim, less towards the middle line of the leaf
            bb_ = 0.5 + (b - 0.5) * k
            curl = 0.016 * (abs(bb_ - 0.5) * 2) ** 1.6 * (0.5 + 0.5 * math.sin(math.pi * min(a + 0.15, 1.0)))
            body = thick * (1 - k * k) * (1.0 - 0.55 * a) if back else -0.004 * (1 - k)
            return xf(root + along * (a * ln) + across * ((bb_ - 0.5) * wd) + nrm * (curl - body))
        rim = [m.vert(ear_pt(a, b, 1.0, True), uv(var, "ear", 0.03 + 0.44 * a, b)) for a, b in outline]
        mid = [m.vert(ear_pt(0.08 + 0.80 * a, b, 0.50, True), uv(var, "ear", 0.03 + 0.44 * (0.08 + 0.80 * a), 0.5 + (b - 0.5) * 0.5))
               for a, b in outline]
        m.band(rim, mid, True)
        m.fan(mid, m.vert(ear_pt(0.45, 0.5, 0.0, True), uv(var, "ear", 0.03 + 0.44 * 0.45, 0.5)), True)
        rim2 = [m.vert(ear_pt(a, b, 1.0, False), uv(var, "ear", 0.53 + 0.44 * a, b)) for a, b in outline]
        m.fan(rim2[::-1], m.vert(ear_pt(0.45, 0.5, 0.0, False), uv(var, "ear", 0.53 + 0.44 * 0.45, 0.5)), True)
        m.end()
        if var == 1:
            # The ewe's horn: out of the top of the skull behind the eye, back, down behind the ear and
            # forward again below it, standing further out as it goes; the ear sticks out through the curl.
            cx, cyy = -0.020, -0.016
            st = []
            for i in range(8):
                f = i / 7.0
                ps = math.radians(8 + 238 * f)
                R = 0.060 + 0.010 * f
                p = V(cx - R * math.sin(ps), cyy + R * math.cos(ps), (0.040 + 0.105 * f ** 0.60) * sgn)
                r = HEAD_SCALE * (0.025 * (1 - f) ** 0.75 + 0.005)
                st.append((xf(p), r, r, 0.04 + 0.92 * f))
            tube(m, var, "horn", st, 5, cap=True)
            m.end()


# A standing leg from inside the fleece to the ground: forward of the hoof's place, height, radius fore
# and aft, radius sideways, s on the leg's sheet. The fleece ends in a step just above the knee and the
# hock; below it the joint, a straight cannon, the fetlock, a pastern sloping forward, a small hoof.
FORE = [(0.000, 0.410, 0.066, 0.052, 0.08), (0.002, 0.332, 0.052, 0.045, 0.20), (0.004, 0.292, 0.041, 0.037, LEG_WOOL),
        (0.006, 0.279, 0.0345, 0.0310, 0.295), (0.013, 0.246, 0.0330, 0.0300, LEG_KNEE), (0.006, 0.208, 0.0215, 0.0195, 0.43),
        (0.003, 0.098, 0.0195, 0.0180, 0.68), (0.005, 0.070, 0.0250, 0.0230, LEG_FET), (0.018, 0.030, 0.0215, 0.0215, LEG_COR),
        (0.028, 0.000, 0.0270, 0.0245, 1.0)]
HIND = [(0.090, 0.430, 0.092, 0.058, 0.08), (0.046, 0.352, 0.070, 0.049, 0.20), (0.008, 0.316, 0.051, 0.041, LEG_WOOL),
        (-0.010, 0.301, 0.0400, 0.0310, 0.295), (-0.031, 0.270, 0.0345, 0.0280, LEG_KNEE), (-0.022, 0.228, 0.0225, 0.0200, 0.43),
        (-0.011, 0.098, 0.0195, 0.0180, 0.68), (-0.009, 0.070, 0.0245, 0.0225, LEG_FET), (0.004, 0.030, 0.0210, 0.0210, LEG_COR),
        (0.014, 0.000, 0.0265, 0.0240, 1.0)]
LEG_STURDY = 1.0
LEGS = (("fore", 0.165, 0.138, 0), ("fore", 0.165, -0.138, 1), ("hind", -0.345, 0.146, 2), ("hind", -0.345, -0.146, 3))


def leg_stations(kind, x0, z, dx, var=0):
    out = []
    for (x, y, rf, rs, s) in (FORE if kind == "fore" else HIND):
        sw = dx * max(0.0, 1 - y / 0.42)  # a step taken: the foot moved, the leg swung from the top
        if var and s <= LEG_WOOL:        # the Blackface's longer breeches
            rf, rs = rf * 1.08, rs * 1.08
        if s > LEG_WOOL:
            rf, rs = rf * LEG_STURDY, rs * LEG_STURDY
        out.append((V(x0 + x + sw, y, z * (0.95 if var else 1.0)), rf, rs, s))
    return out


def build_legs(m, var, pose, far=False):
    P = POSES[pose]
    if far:
        if P["legs"] == "lie":
            return
        for kind, x0, z, j in LEGS:
            st = leg_stations(kind, x0, z, P["step"][j], var)
            top, bot = st[1], st[-1]
            tube(m, var, "leg", [(top[0], 0.042, 0.042, 0.32), (bot[0] - V(0.012, 0, 0), 0.025, 0.025, 0.97)], 3, cap=False, flat=V(0, -1, 0))
            m.end()
        return
    if P["legs"] == "stand":
        for kind, x0, z, j in LEGS:
            # (no cap under the hoof: it stands on the ground)
            tube(m, var, "leg", leg_stations(kind, x0, z, P["step"][j], var), 6, cap=False, foot=True, cloven=0.30)
            m.end()
        return
    for sgn in (1, -1):
        # Lying: the legs are folded right under. Of the foreleg the knee shows in front of the brisket,
        # with the cannon doubled back under the chest and the hoof by the elbow.
        z = 0.128 * sgn
        tube(m, var, "leg", [(V(0.200, 0.100, z), 0.060, 0.060, 0.08), (V(0.300, 0.078, z), 0.050, 0.050, 0.22),
                             (V(0.352, 0.060, z * 1.02), 0.040, 0.040, LEG_WOOL), (V(0.372, 0.054, z * 1.03), 0.035, 0.035, 0.30),
                             (V(0.402, 0.046, z * 1.04), 0.035, 0.035, LEG_KNEE), (V(0.424, 0.040, z * 1.04), 0.018, 0.018, 0.40)], 6, cap=True)
        m.end()
        z2 = 0.124 * sgn
        tube(m, var, "leg", [(V(0.408, 0.031, z * 1.10), 0.023, 0.023, 0.42), (V(0.345, 0.027, z2 * 1.04), 0.021, 0.021, 0.52),
                             (V(0.268, 0.026, z2 * 1.12), 0.020, 0.020, 0.68), (V(0.244, 0.029, z2 * 1.14), 0.025, 0.025, LEG_FET),
                             (V(0.214, 0.028, z2 * 1.18), 0.022, 0.022, LEG_COR), (V(0.176, 0.030, z2 * 1.22), 0.026, 0.026, 1.0)],
             6, cap=True, open_top=False)
        m.end()
        # The hind leg: the hock at the flank, the cannon along the ground beside the belly.
        w = 0.95 if var else 1.0
        tube(m, var, "leg", [(V(-0.385, 0.150, 0.190 * sgn * w), 0.072, 0.072, 0.10), (V(-0.362, 0.082, 0.246 * sgn * w), 0.050, 0.050, LEG_WOOL),
                             (V(-0.336, 0.048, 0.270 * sgn * w), 0.037, 0.037, LEG_KNEE), (V(-0.282, 0.036, 0.272 * sgn * w), 0.023, 0.023, 0.43),
                             (V(-0.170, 0.028, 0.264 * sgn * w), 0.020, 0.020, 0.68), (V(-0.146, 0.031, 0.262 * sgn * w), 0.025, 0.025, LEG_FET),
                             (V(-0.118, 0.029, 0.259 * sgn * w), 0.022, 0.022, LEG_COR), (V(-0.080, 0.031, 0.255 * sgn * w), 0.026, 0.026, 1.0)],
             6, cap=True)
        m.end()


def build_tail(m, var, pose):
    """The white-faced ewe's tail is docked to a short woolly stub; the Blackface keeps hers, to the hocks."""
    drop = POSES[pose]["drop"]
    if var == 0:
        pts, tip = ((-0.462, 0.676, 0.042, 0.026), (-0.490, 0.628, 0.045, 0.028), (-0.496, 0.572, 0.036, 0.024)), (-0.490, 0.535)
    else:
        pts, tip = ((-0.462, 0.676, 0.044, 0.028), (-0.494, 0.600, 0.047, 0.032), (-0.502, 0.470, 0.040, 0.028)), (-0.494, 0.350)
    sec = []
    for i, (x, y, w, h) in enumerate(pts):
        c = V(x, y - drop, 0)
        back = unit(V(-1.0, 0.45 if i == 0 else 0.0, 0))  # the tail's own 'top' is its back
        sec.append(section(c + back * h, c - back * h, Z, w, et=2.0, eb=2.0, ts=0.5))
    # The texture: a strip of the dirty back end of the fleece sheet.
    skin(m, var, "fleece", sec, 6, V(-0.430, 0.700 - drop, 0), V(tip[0], tip[1] - drop, 0), s0=0.11, s1=0.03, t0=0.25)
    m.end(clamp=0.0)


def build(name):
    var = 0 if name.startswith("sheep") else 1
    far = name.endswith("_far")
    pose = int(name.split("_")[1])
    m = Mesh()
    if far:
        build_body(m, var, pose, n=6, far=True)
        build_head(m, var, pose, n=4, far=True)
        build_legs(m, var, pose, far=True)
    else:
        build_body(m, var, pose)
        build_head(m, var, pose)
        build_legs(m, var, pose)
        build_tail(m, var, pose)
    mb = m.builder()
    lo = min(v[1] for v in mb.verts)
    assert abs(lo) < 1e-6, "%s: lowest point %g" % (name, lo)
    return mb


NAMES = ["%s_%d" % (v, p) for v in ("sheep", "blackface") for p in (0, 1, 2)]
ALL = NAMES + [n + "_far" for n in NAMES]


# ----------------------------------------------------------------------------------------------
# check
# ----------------------------------------------------------------------------------------------
def check(names):
    import json
    import struct
    bad = []
    mean = np.array(bp.atlas_mean_linear(ATLAS))
    for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
        p = os.path.join(TEX, ATLAS + suf)
        if not (os.path.exists(p) and Image.open(p).size == (S, S)):
            bad.append("texture " + suf)
            print("   FAIL: texture", suf)
    for name in names:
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
        pos, nrm, tc = (acc(pr["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
        idx = acc(pr["indices"]).ravel()
        tris = len(idx) // 3
        budget = FAR_BUDGET if name.endswith("_far") else BUDGET
        ok(tris <= budget, "triangles %d <= %d" % (tris, budget))
        ok(len(j["materials"]) == 1 and j["materials"][0]["name"] == "plant:" + ATLAS, "material name")
        bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
        ok(np.abs(bcf[:3] - mean).max() < 2e-3, "baseColorFactor")
        ok(abs(pos[:, 1].min()) < 1e-4, "feet at y = 0 (%g)" % pos[:, 1].min())
        ok(abs(pos[:, 2].max() + pos[:, 2].min()) < 0.25 and -0.62 < pos[:, 0].min() < -0.4 and 0.4 < pos[:, 0].max() < 0.8, "centred, head to +X")
        ok(tc.min() >= 0 and tc.max() <= 1, "uv range")
        var = 0 if name.startswith("sheep") else 1
        ok((tc[:, 1] < 0.5).all() if var == 0 else (tc[:, 1] > 0.5).all(), "uvs in the variant's half")
        ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
        t = pos[idx.reshape(-1, 3)]
        gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ok((np.linalg.norm(gn, axis=1) > 1e-10).all(), "no degenerate triangles")
        ok(((gn * nrm[idx.reshape(-1, 3)].sum(1)).sum(1) > 0).all(), "normals agree with winding")
        print("%-16s tris %4d  verts %4d  min %s  max %s" % (name, tris, len(pos), pos.min(0).round(2).tolist(), pos.max(0).round(2).tolist()))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


# ----------------------------------------------------------------------------------------------
# previews (Cycles, CPU)
# ----------------------------------------------------------------------------------------------
QUICK = bool(os.environ.get("QUICK"))


def load(name, x=0.0, z=0.0, yaw=0.0):
    """Import a model at game (x, z) turned by yaw degrees (seen from above, anticlockwise)."""
    import bpy
    import build_buildings as bb
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.rotation_mode = "XYZ"
        ob.rotation_euler = (ob.rotation_euler[0], ob.rotation_euler[1], math.radians(yaw))
        ob.location = (x, -z, 0)
        for mt in ob.data.materials:
            bb.atlas_material(mt, ATLAS)
    return obs


def stage(res, samples, sun=(50, -30)):
    import bpy
    import build_buildings as bb
    sc = bb.stage(res, (0.09, 0.17, 0.035), samples=8 if QUICK else samples, sun=sun)
    # Grass: mottled greens, and a little bump so the hooves stand in something.
    gm = bpy.data.materials["ground"]
    nt = gm.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.0
    noise.inputs["Detail"].default_value = 8.0
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[0].color = 0.3, (0.045, 0.10, 0.018, 1)
    ramp.color_ramp.elements[1].position, ramp.color_ramp.elements[1].color = 0.75, (0.16, 0.24, 0.05, 1)
    nt.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    fine = nt.nodes.new("ShaderNodeTexNoise")
    fine.inputs["Scale"].default_value = 120.0
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.6
    nt.links.new(fine.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    if QUICK:
        sc.render.resolution_x //= 2
        sc.render.resolution_y //= 2
    return sc


def shot(path, models, target, az, el, dist, res=(960, 720), lens=50, samples=64, sun=(50, -30)):
    import bpy
    import build_buildings as bb
    bp.reset_scene()
    for (name, x, z, yaw) in models:
        load(name, x, z, yaw)
    sc = stage(res, samples, sun)
    bb.camera(sc, target, az, el, dist, lens)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("rendered", path)


def previews(names):
    os.makedirs(PREV, exist_ok=True)
    for name in names:
        far = name.endswith("_far")
        if far:
            continue
        h = 0.3 if name.endswith("2") else 0.42
        shot(os.path.join(PREV, name + ".png"), [(name, 0, 0, 0)], (0.05, 0, h), -62, 12, 3.4, res=(800, 600), lens=60)
    if set(NAMES) <= set(names):
        row = [("sheep_0", 0.0, 0.0, 12), ("sheep_1", 1.5, 0.5, -20), ("sheep_2", 3.0, -0.1, 25),
               ("blackface_0", 4.6, 0.4, -8), ("blackface_1", 6.1, -0.2, 18), ("blackface_2", 7.6, 0.3, -28)]
        shot(os.path.join(PREV, "sheep_lineup.png"), row, (3.9, 0, 0.36), -80, 9, 19.0, res=(2200, 520), lens=68)
        shot(os.path.join(PREV, "sheep_close.png"), [("sheep_1", 0, 0, 0), ("blackface_0", -0.5, -1.5, 20), ("blackface_2", -2.2, -0.6, -15)],
             (0.12, 0, 0.5), -48, 10, 2.5, res=(1100, 825), lens=55)
        far = [(n + "_far", x, z, yaw) for (n, x, z, yaw) in row]
        shot(os.path.join(PREV, "sheep_far.png"), far, (3.9, 0, 0.36), -80, 9, 19.0, res=(1400, 330), lens=68, samples=32)


def views(names):
    """Turnarounds for checking the silhouette: side, front, three-quarter back, from above, and the face."""
    out = "/tmp/sheep_views"
    os.makedirs(out, exist_ok=True)
    for name in names:
        pose = int(name.split("_")[1])
        hx, hy = POSES[pose]["poll"][0] + 0.08, POSES[pose]["poll"][1] - POSES[pose]["drop"] - 0.05
        for tag, az, el, dist, tgt in (("side", -90, 2, 4.2, None), ("front", 0, 4, 4.2, None), ("back34", -140, 14, 4.2, None),
                                       ("top", -90, 80, 4.2, None), ("face", -38, 6, 1.7, (hx, 0, hy))):
            shot(os.path.join(out, "%s_%s.png" % (name, tag)), [(name, 0, 0, 0)], tgt or (0.08, 0, 0.42), az, el, dist, res=(640, 480), lens=85, samples=24)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "previews", "check", "views")] or ["textures", "models", "previews", "check"]
    names = [a for a in args if a in ALL]
    names = names + [n + "_far" for n in names if n in NAMES and n + "_far" not in names] if names else list(ALL)
    if "textures" in steps:
        build_textures()
    if "models" in steps:
        os.makedirs(MODEL_DIR, exist_ok=True)
        for name in names:
            mb = build(name)
            budget = FAR_BUDGET if name.endswith("_far") else BUDGET
            assert len(mb.tris) <= budget, (name, len(mb.tris), "over the triangle budget")
            bp.export_model(name, ATLAS, mb)
    if "views" in steps:
        views([n for n in names if not n.endswith("_far")])
    if "previews" in steps:
        previews(names)
    if "check" in steps and not check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
