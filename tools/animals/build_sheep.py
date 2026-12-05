# build_sheep.py - builds the textured sheep that graze the moor, the farmland, the fjords, the coast
# and Provence, and their one texture atlas:
#
#     sheep_0/1/2       white-faced hill/lowland ewe (Cheviot / Texel like): creamy fleece greyed and
#                       yellowed by the weather, dirty and matted on the belly and the back end, a clean
#                       white face and legs, a pink-grey nose, the ears held sideways
#     blackface_0/1/2   Scottish Blackface ewe: black-and-white mottled face and legs, small curled horns,
#                       a longer, shaggier, coarser fleece hanging in locks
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
# flanks), the head (poll to muzzle, top to chin, mirrored), a leg (elbow to hoof, round the leg), the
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
METRES = {"fleece": (1.30, 0.85), "leg": (0.50, 0.17), "ear": (0.24, 0.06), "head": (0.322, 0.20), "horn": (0.30, 0.10),
          "spare": (0.5, 0.2)}
HEAD_BACK, HEAD_LEN = 0.05, 0.322  # the head's region starts this far behind the poll, and its length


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
WOOL_TIP = [rgb(236, 228, 206), rgb(226, 220, 204)]
WOOL_MID = [rgb(220, 208, 180), rgb(204, 197, 180)]
WOOL_DEEP = [rgb(184, 168, 136), rgb(158, 150, 134)]
WOOL_DIRT = [rgb(140, 120, 90), rgb(118, 106, 88)]
WOOL_STAIN = [rgb(204, 184, 136), rgb(184, 170, 136)]
HAIR_WHITE = rgb(230, 224, 208)
HAIR_BLACK = rgb(36, 33, 31)


def wool(L, var, fine=1.0):
    """Fleece: rounded staple tips crowded together like a cauliflower, soft creases between them and
    crimp along them. Returns the height in 0..1 and the staple's own tone. The white-faced ewe's is
    short and cobbled; the Blackface's hangs in long pointed locks down the flank (along t)."""
    rng = L.rng
    wx, wy = L.noise(0.10, beta=4.0) * 0.008, L.noise(0.10, beta=4.0) * 0.008
    X, Y = L.X + wx, L.Y + wy

    def domes(ox, cx, cy, r=0.78):
        d1, d2, v = worley(X + ox, Y + ox * 2, cx * fine, cy * fine, rng)
        dome = np.sqrt(np.clip(1 - (d1 / r) ** 2, 0, 1))
        seam = smoothstep(0.0, 0.22, d2 - d1)  # a soft parting where two staples meet
        return dome * (0.55 + 0.45 * seam), v
    if var == 0:
        lump, v = domes(0.0, 0.050, 0.046)              # the staples' clumps
        lock, _ = domes(0.3, 0.017, 0.016, 0.8)          # the tips within them
        crimp = np.clip(L.noise(0.006, 0.004, beta=1.4) * 0.5 + 0.5, 0, 1)
        h = 0.55 * lump + 0.30 * lock * (0.5 + 0.5 * lump) + 0.15 * crimp
    else:
        X = X + L.noise(0.25, beta=4.0) * 0.014
        lump, v = domes(0.0, 0.034, 0.110, 0.85)
        lock, _ = domes(0.3, 0.013, 0.050, 0.85)
        strand = np.clip(L.noise(0.004, 0.06, beta=1.4) * 0.5 + 0.5, 0, 1)
        h = 0.45 * lump + 0.25 * lock * (0.5 + 0.5 * lump) + 0.30 * strand * (0.4 + 0.6 * lump)
    return np.clip(h, 0, 1), v


def paint_fleece(var):
    L = Sheet("fleece", 100 + var)
    h, v = wool(L, var)
    s, t = L.s, L.t
    tone = 0.95 + 0.08 * v + 0.035 * L.noise(0.3)
    col = mix(WOOL_DEEP[var], WOOL_MID[var], smoothstep(0.05, 0.45, h))
    col = mix(col, WOOL_TIP[var], smoothstep(0.35, 0.85, h)) * tone[..., None]
    n1, n2 = L.noise(0.22), L.noise(0.08)
    # Weather: the back a touch greyed, the flanks yellowed with lanolin and soil towards the hem.
    grey = np.clip(smoothstep(0.35, 0.0, t) * (0.40 + 0.25 * n1), 0, 1)
    lum = col.mean(-1, keepdims=True)
    col = mix(col, lum * np.array([0.98, 0.98, 0.99], np.float32), grey * 0.45)
    stain = np.clip(smoothstep(0.30, 0.85, t) * (0.5 + 0.35 * n1) + 0.15 * n2, 0, 1)
    col = mix(col, WOOL_STAIN[var] * (0.75 + 0.3 * h)[..., None], stain * 0.40)
    # Dirt: the belly, the back end (worst below the tail), the brisket; matted, so flatter too.
    belly = smoothstep(0.72, 0.97, t + 0.05 * n2)
    rear = smoothstep(0.15, 0.02, s + 0.02 * n2) * (0.35 + 0.65 * smoothstep(0.15, 0.7, t))
    brisket = smoothstep(0.62, 0.72, s) * smoothstep(0.86, 0.74, s) * smoothstep(0.80, 0.98, t)
    hem = smoothstep(0.55, 0.88, t) * np.clip(0.3 + 0.5 * n2, 0, 1) * 0.45
    dirt = np.clip(np.maximum.reduce([belly * 0.85, rear * 0.75, brisket * 0.5, hem]), 0, 1)
    col = mix(col, WOOL_DIRT[var] * (0.7 + 0.4 * h)[..., None], dirt * 0.75)
    L.col = col
    L.hgt = h * (0.010 if var == 0 else 0.012) * (1 - 0.45 * dirt)
    L.rough = 0.97 - 0.05 * h
    L.ao = np.clip(0.72 + 0.45 * h, 0, 1) * (1 - 0.3 * belly)
    return L


def hair(L, base, k=0.06):
    """Short hair: a base colour with fine streaks along s."""
    st = L.noise(0.03, 0.0035, beta=1.3)
    L.col = np.asarray(base, np.float32) * (1 + k * st + 0.04 * L.noise(0.08))[..., None]
    L.hgt = 0.0007 * st
    L.rough = np.full_like(L.hgt, 0.78)


def mottle(L, bias, feat=0.07):
    """The Blackface's white patches: 1 where white."""
    n = L.noise(feat, beta=3.8) + 0.06 * L.noise(0.015, beta=2.0)
    return smoothstep(-0.05, 0.05, n * 0.5 + bias)


def paint_head(var):
    L = Sheet("head", 200 + var)
    d = L.X - HEAD_BACK  # metres from the poll towards the muzzle
    t = L.t
    if var == 0:
        hair(L, HAIR_WHITE)
        L.col = mix(L.col, L.col * rgb(238, 222, 200), smoothstep(0.55, 1.0, t) * 0.6)  # under the jaw
    else:
        hair(L, HAIR_BLACK, 0.12)
        white = np.asarray(HAIR_WHITE * 0.97, np.float32) * (1 + 0.05 * L.noise(0.03, 0.004, beta=1.3))[..., None]
        # Mostly black; broad white patches down the face's sides and a blaze above the nose, the muzzle
        # and the nose black.
        side = smoothstep(0.06, 0.12, d) * smoothstep(0.235, 0.20, d) * smoothstep(0.92, 0.55, t)
        blaze = smoothstep(0.12, 0.0, t) * smoothstep(0.10, 0.16, d) * smoothstep(0.24, 0.20, d)
        bias = -0.40 + 0.40 * side + 0.22 * blaze + 0.20 * smoothstep(0.03, 0.0, d)
        L.put(mottle(L, bias, 0.11), white)
    # The wool comes onto the poll and the cheek behind the ear.
    back = smoothstep(0.012, -0.02, d + 0.012 * L.noise(0.02))
    hw, _ = wool(L, var, fine=0.6)
    L.put(back, mix(WOOL_DEEP[var], WOOL_TIP[var], hw), hgt=hw * 0.008, rough=0.95, ao=0.6 + 0.4 * hw)
    # Nose and lips.
    nose_c = rgb(172, 134, 130) if var == 0 else rgb(30, 27, 27)
    lip_c = rgb(150, 120, 116) if var == 0 else rgb(34, 31, 30)
    nose = smoothstep(0.236, 0.256, d + 0.004 * L.noise(0.01)) * smoothstep(0.66, 0.5, t)
    L.put(nose, nose_c * (1 + 0.06 * L.noise(0.004, beta=1.0))[..., None], hgt=0.0, rough=0.5)
    mouth_y = (0.70 - 0.6 * np.clip(d - 0.2, 0, 1)) * L.hm
    lips = smoothstep(0.012, 0.004, np.abs(L.Y - mouth_y)) * smoothstep(0.195, 0.215, d)
    L.put(lips * 0.6, lip_c)
    mouth = smoothstep(0.0022, 0.0008, np.abs(L.Y - mouth_y)) * smoothstep(0.198, 0.21, d)
    L.put(mouth, rgb(48, 34, 32), hgt=-0.002, ao=0.5)
    nostril = L.ell(HEAD_BACK + 0.2585, 0.34 * L.hm, 0.0052, 0.011, 0.5, ang=-0.5)
    L.put(nostril, rgb(40, 26, 26), hgt=-0.003, rough=0.6, ao=0.4)
    # The eye: amber, a level slot of a pupil, dark lids; a shadowed hollow in front of it.
    ex, ey = HEAD_BACK + 0.086, 0.35 * L.hm
    L.col *= (1 - 0.16 * L.ell(ex + 0.022, ey + 0.01, 0.03, 0.016, 1.0))[..., None]
    L.put(L.ell(ex, ey, 0.0165, 0.0115, 0.3), rgb(60, 46, 38) if var == 0 else rgb(16, 14, 13), hgt=0.0015, rough=0.6)
    L.put(L.ell(ex, ey, 0.0122, 0.0080, 0.25), rgb(176, 132, 58), hgt=0.004, rough=0.18)
    L.put(L.ell(ex, ey, 0.0088, 0.0030, 0.4), rgb(14, 11, 10), rough=0.12)
    L.put(L.ell(ex - 0.004, ey - 0.0035, 0.0022, 0.0016, 0.6) * 0.8, rgb(235, 235, 230))
    L.ao = np.minimum(L.ao, 1 - 0.25 * smoothstep(0.75, 1.0, t))
    return L


def paint_leg(var):
    L = Sheet("leg", 300 + var)
    s, t = L.s, L.t
    if var == 0:
        hair(L, HAIR_WHITE * 0.97)
        soil = np.clip((smoothstep(0.42, 0.5, s) * smoothstep(0.6, 0.52, s) * 0.5 + smoothstep(0.62, 0.88, s) * 0.55)
                       * (0.6 + 0.4 * L.noise(0.03)), 0, 1)
        L.put(soil * 0.55, rgb(168, 150, 116))
    else:
        hair(L, HAIR_BLACK, 0.12)
        white = np.asarray(HAIR_WHITE * 0.95, np.float32) * (1 + 0.05 * L.noise(0.03, 0.004, beta=1.3))[..., None]
        L.put(mottle(L, -0.22 - 0.3 * smoothstep(0.7, 0.9, s), 0.13), white)
    # The top of the leg is under the fleece: wool, and in its shadow.
    top = smoothstep(0.26, 0.12, s + 0.03 * L.noise(0.03))
    hw, _ = wool(L, var, fine=0.7)
    L.put(top, mix(WOOL_DEEP[var], WOOL_DIRT[var], hw), hgt=hw * 0.008, rough=0.95)
    L.ao = 1 - 0.45 * smoothstep(0.3, 0.0, s)
    # The hoof: dark horn with growth rings, cloven down the front (t = 0.5), hair over the coronet.
    horn = rgb(66, 60, 54) if var == 0 else rgb(28, 26, 25)
    hoof = smoothstep(0.878, 0.892, s + 0.004 * L.noise(0.004, beta=1.0))
    rings = np.sin(L.X * 2 * math.pi / 0.006 + 2 * L.noise(0.05))
    L.put(hoof, horn * (1 + 0.10 * rings + 0.12 * L.noise(0.02))[..., None], hgt=0.0015 + 0.0004 * rings, rough=0.42)
    cleft = smoothstep(0.035, 0.012, np.abs(t - 0.5)) * smoothstep(0.865, 0.90, s)
    L.put(cleft, rgb(18, 15, 14), hgt=-0.004, rough=0.7, ao=0.35)
    return L


def paint_ear(var):
    L = Sheet("ear", 400 + var)
    inner = L.s >= 0.5
    if var == 0:
        hair(L, HAIR_WHITE * 0.98)
        skin = rgb(206, 160, 150)
    else:
        hair(L, HAIR_BLACK, 0.12)
        L.put(mottle(L, -0.35, 0.08), HAIR_WHITE * 0.95)
        skin = rgb(92, 70, 68)
    a = np.where(inner, (L.s - 0.5) * 2, L.s * 2)  # along the ear on each face
    mid = smoothstep(0.42, 0.18, np.abs(L.t - 0.5)) * smoothstep(0.02, 0.2, a) * smoothstep(0.98, 0.7, a)
    L.put(mid * inner * 0.9, skin * (1 + 0.05 * L.noise(0.01))[..., None], hgt=-0.002 * mid, rough=0.6)
    L.ao = 1 - 0.35 * mid * inner
    return L


def paint_horn(var):
    L = Sheet("horn", 500 + var)
    s = L.s
    ridge = np.sin(L.X * 2 * math.pi / 0.011 + 1.5 * L.noise(0.06) + 2.0 * L.noise(0.02))
    base = mix(rgb(132, 118, 96), rgb(206, 192, 160), smoothstep(0.2, 1.0, s))
    L.col = base * (1 + 0.16 * ridge + 0.10 * L.noise(0.03, 0.006))[..., None]
    L.col = mix(L.col, rgb(84, 72, 58), smoothstep(0.12, 0.0, s) * 0.6)
    L.hgt = 0.0016 * ridge * smoothstep(1.0, 0.6, s)
    L.rough = np.full_like(L.hgt, 0.5)
    L.ao = 0.8 + 0.2 * (ridge * 0.5 + 0.5)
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


def frame(t):
    """Side and up for a ring across the tangent t (X forward, Y up, Z to the side)."""
    s = np.cross(t, UP)
    s = V(0, 0, 1) if np.linalg.norm(s) < 1e-6 else unit(s)
    return s, unit(np.cross(s, t))


def oval(c, t, w, hu, hd, n, e):
    """n points of a superellipse across t at c, from the top round by +side; with each its distance from
    the top midline in 0..1 (the same down both flanks, so the texture is mirrored)."""
    s, u = frame(unit(t))
    pts = []
    for k in range(n):
        th = 2 * math.pi * k / n
        cs, sn = math.cos(th), math.sin(th)
        x = w * math.copysign(abs(sn) ** (2 / e), sn)
        y = (hu if cs >= 0 else hd) * math.copysign(abs(cs) ** (2 / e), cs)
        pts.append((c + s * x + u * y, k / (n / 2) if k <= n / 2 else (n - k) / (n / 2)))
    return pts


def loft(m, var, reg, stations, n, tail, nose, s0=0.0, s1=1.0, lump=0.0, rng=None, t_scale=1.0):
    """A closed tube through stations (centre, half width, half height up, down, exponent), mirrored
    texture; `tail` and `nose` are the end points. Vertices are pushed in and out for the fleece's lumps."""
    cs = [np.asarray(st[0], float) for st in stations]
    pts = [np.asarray(tail, float)] + cs + [np.asarray(nose, float)]  # (a 6th item of a station is its tangent)
    ln = np.cumsum([0.0] + [np.linalg.norm(pts[i + 1] - pts[i]) for i in range(len(pts) - 1)])
    sv = s0 + (s1 - s0) * ln / ln[-1]
    rings = []
    for i, st in enumerate(stations):
        c, w, hu, hd, e = st[:5]
        t = st[5] if len(st) > 5 and st[5] is not None else pts[i + 2] - pts[i]
        ring = []
        for p, tv in oval(cs[i], t, w, hu, hd, n, e):
            if lump:
                g = float(np.clip(rng.normal(), -1.6, 1.6))
                p = cs[i] + (p - cs[i]) * (1 + lump * g * (1.0 + 0.25 * tv))
            ring.append(m.vert(p, uv(var, reg, sv[i + 1], tv * t_scale)))
        rings.append(ring)
    m.fan(rings[0][::-1], m.vert(pts[0], uv(var, reg, sv[0], 0.5 * t_scale)), True)
    for a, b in zip(rings, rings[1:]):
        m.band(a, b, True)
    m.fan(rings[-1], m.vert(pts[-1], uv(var, reg, sv[-1], 0.5 * t_scale)), True)


def tube(m, var, reg, stations, n, cap=True, open_top=True, squash=None, foot=False):
    """A limb through stations (centre, radius, s) or (centre, radius, s, forward stretch); the texture
    goes round it with its seam at the back."""
    cs = [np.asarray(st[0], float) for st in stations]
    rings = []
    for i, st in enumerate(stations):
        t = unit(cs[min(i + 1, len(cs) - 1)] - cs[max(i - 1, 0)])
        if squash is not None or (foot and i == len(cs) - 1):  # the hoof stands flat on the ground
            t = unit(squash if squash is not None else V(0, -1, 0))
        side = V(0, 0, 1) - t * t[2]
        side = unit(side) if np.linalg.norm(side) > 1e-6 else V(0, 1, 0)
        fwd = np.cross(side, t)
        ring = []
        for k in range(n + 1):
            a = 2 * math.pi * k / n + math.pi  # from the back, round
            f = math.cos(a) * (st[3] if len(st) > 3 and math.cos(a) > 0 else 1.0)
            ring.append(m.vert(cs[i] + st[1] * (fwd * f + side * math.sin(a)), uv(var, reg, st[2], k / n)))
        rings.append(ring)
    for a, b in zip(rings, rings[1:]):
        m.band(a, b, False)
    if cap:
        m.fan(rings[-1], m.vert(cs[-1], uv(var, reg, min(stations[-1][2] + 0.0, 1.0), 0.25)), False)
    if not open_top:
        m.fan(rings[0][::-1], m.vert(cs[0], uv(var, reg, stations[0][2], 0.25)), False)


def roty(p, a, pivot=(0, 0, 0)):
    """Turn about the vertical through pivot, +X towards +Z."""
    p, pv = np.asarray(p, float), np.asarray(pivot, float)
    d = p - pv
    c, s = math.cos(a), math.sin(a)
    return pv + V(d[0] * c - d[2] * s, d[1], d[0] * s + d[2] * c)


# The body's stations with the ewe standing: x, half width, top, bottom (centres at CY).
CY = 0.52
BODY = [(-0.492, 0.105, 0.632, 0.420), (-0.462, 0.178, 0.688, 0.352), (-0.395, 0.222, 0.718, 0.310), (-0.290, 0.243, 0.728, 0.290),
        (-0.160, 0.255, 0.724, 0.276), (-0.020, 0.258, 0.720, 0.272), (0.110, 0.246, 0.726, 0.284),
        (0.210, 0.222, 0.736, 0.306), (0.285, 0.192, 0.732, 0.345)]
BODY_E = [2.0, 2.15, 2.35, 2.5, 2.5, 2.5, 2.45, 2.35, 2.25]
# Each pose: the neck's stations (x, y, half width, half height, its slope in degrees) and its end point, the poll (the head's
# origin), the head's pitch and yaw in degrees, how far the body is lowered, the legs.
POSES = {
    0: dict(neck=[(0.365, 0.478, 0.150, 0.152, -30), (0.440, 0.386, 0.114, 0.120, -48), (0.495, 0.305, 0.092, 0.096, -58)], end=(0.525, 0.255),
            poll=(0.508, 0.286), pitch=-69, yaw=0, drop=0.0, legs="stand", step=(0.05, -0.015, -0.02, 0.045)),
    1: dict(neck=[(0.372, 0.640, 0.152, 0.152, 30), (0.425, 0.735, 0.118, 0.124, 52), (0.450, 0.815, 0.094, 0.100, 62)], end=(0.468, 0.868),
            poll=(0.452, 0.848), pitch=-20, yaw=25, drop=0.0, legs="stand", step=(0.0, 0.02, 0.015, -0.01)),
    2: dict(neck=[(0.372, 0.365, 0.156, 0.150, 26), (0.425, 0.448, 0.120, 0.122, 42), (0.462, 0.512, 0.094, 0.098, 50)], end=(0.486, 0.556),
            poll=(0.472, 0.540), pitch=-16, yaw=-14, drop=0.292, legs="lie", step=(0, 0, 0, 0)),
}
# The head from the poll forwards: d, centre's height, half width, half height up, down.
HEAD = [(-0.045, 0.000, 0.046, 0.046, 0.050), (0.000, 0.000, 0.061, 0.055, 0.062), (0.045, 0.001, 0.066, 0.056, 0.072),
        (0.090, -0.001, 0.061, 0.050, 0.073), (0.140, -0.007, 0.049, 0.040, 0.060), (0.190, -0.014, 0.039, 0.032, 0.046),
        (0.235, -0.021, 0.033, 0.027, 0.036), (0.262, -0.026, 0.026, 0.021, 0.027)]
HEAD_TIP = (0.272, -0.028)
NECK_YAW = 0.45  # the share of the head's turn that the neck takes


def build_body(m, var, pose, n=16, far=False):
    P = POSES[pose]
    rng = np.random.default_rng(700 + 10 * var + pose)
    drop, lie = P["drop"], P["legs"] == "lie"
    hang = 0.022 if var else 0.0  # the Blackface's fleece hangs lower
    wide = 1.10 if lie else 1.0
    body = BODY
    if far:
        body = [BODY[1], BODY[5], BODY[8]]
    st = [(V(x, CY - drop, 0), w * wide * (1.03 if var else 1.0), top - CY + (0.008 if var else 0), CY - bot + hang + (0.03 if lie else 0), 2.3 if far else BODY_E[i], V(1, 0, 0))
          for i, (x, w, top, bot) in enumerate(body)]
    yaw = math.radians(P["yaw"])
    pivot = (0.29, 0, 0)
    neck = P["neck"][1:] if far else P["neck"]
    k0 = len(P["neck"]) - len(neck)
    for i, (x, y, w, h, slope) in enumerate(neck):
        f = NECK_YAW * (i + k0 + 1) / len(P["neck"])
        a = math.radians(slope)
        st.append((roty(V(x, y, 0), yaw * f, pivot), w, h, h * (1.0 + (0.12 if var else 0.0)), 2.2, roty(V(math.cos(a), math.sin(a), 0), yaw * f)))
    tail_pt = V(-0.502, CY - drop + 0.02, 0)
    end = roty(V(P["end"][0], P["end"][1], 0), yaw * NECK_YAW, pivot)
    loft(m, var, "fleece", st, n, tail_pt, end, lump=0.0 if far else (0.075 if var else 0.058), rng=rng)
    m.end(clamp=0.0 if lie else None)


def head_xf(pose):
    P = POSES[pose]
    yaw, pitch = math.radians(P["yaw"]), math.radians(P["pitch"])
    poll = roty(V(P["poll"][0], P["poll"][1], 0), yaw * NECK_YAW, (0.29, 0, 0))
    cp, sp = math.cos(pitch), math.sin(pitch)

    def xf(p, vec=False):
        q = V(p[0] * cp - p[1] * sp, p[0] * sp + p[1] * cp, p[2])
        q = roty(q, yaw)
        return q if vec else q + poll
    return xf


def build_head(m, var, pose, n=10, far=False):
    xf = head_xf(pose)
    hd = [HEAD[2], HEAD[6]] if far else HEAD
    st = [(xf(V(d, y, 0)), w, hu, hdn, 2.3) for (d, y, w, hu, hdn) in hd]
    # loft() takes its tangents from the centres, so the rings come out square to the head's axis.
    back = xf(V(hd[0][0] - 0.012, 0, 0))
    tip = xf(V(HEAD_TIP[0], HEAD_TIP[1], 0))
    s0 = (hd[0][0] - 0.012 + HEAD_BACK) / HEAD_LEN
    loft(m, var, "head", st, n, back, tip, s0=s0, s1=1.0)
    m.end()
    if far:
        return
    for sgn in (1, -1):
        # The ear: a leaf held sideways, a little back and down, its hollow to the front.
        root = V(0.022, 0.026, 0.052 * sgn)
        along = unit(V(-0.30, -0.16 if var == 0 else -0.05, 1.0 * sgn))
        nrm = unit(V(0.80, -0.55, 0.0) - along * (V(0.80, -0.55, 0.0) @ along))
        across = np.cross(nrm, along) * sgn  # upwards-ish
        ln, wd = (0.122, 0.058) if var == 0 else (0.105, 0.052)
        outline = [(0.0, 0.5 - 0.22), (0.45, 0.0), (0.82, 0.14), (1.0, 0.5), (0.82, 0.86), (0.45, 1.0), (0.0, 0.5 + 0.22)]
        for face, off, cup in ((0, 0.0, -0.007), (1, 0.5, -0.016)):  # the back (hairy), the front (the hollow)
            ring = []
            for a, b in outline:
                p = root + along * (a * ln) + across * ((b - 0.5) * wd) - nrm * (0.010 * abs(b - 0.5) * 2)
                ring.append(m.vert(xf(p), uv(var, "ear", off + 0.03 + 0.44 * a, b)))
            cp = root + along * (0.5 * ln) + nrm * (cup + (0.012 if face == 0 else 0.0)) * -1.0
            c = m.vert(xf(cp), uv(var, "ear", off + 0.03 + 0.44 * 0.5, 0.5))
            m.fan(ring if face == 0 else ring[::-1], c, True)
        m.end()
        if var == 1:
            # The ewe's horn: out of the poll, back, down round the ear and forward again.
            cx, cyy = -0.022, -0.012
            st = []
            for i in range(9):
                f = i / 8.0
                ps = math.radians(-12 + 262 * f)
                R = 0.072 - 0.020 * f
                p = V(cx - R * math.sin(ps), cyy + R * math.cos(ps), (0.040 + 0.068 * f ** 0.8) * sgn)
                st.append((xf(p), 0.026 * (1 - f) ** 0.75 + 0.005, 0.04 + 0.92 * f))
            tube(m, var, "horn", st, 6, cap=True)
            m.end()


def leg_stations(kind, x0, z, dx):
    """A standing leg from inside the fleece to the ground: (centre, radius, s, forward stretch)."""
    if kind == "fore":   # elbow in the wool, the knee, the cannon, fetlock, pastern, hoof
        pts = [(0.000, 0.500, 0.060, 0.00), (0.000, 0.360, 0.050, 0.22), (0.010, 0.250, 0.031, 0.44), (0.019, 0.216, 0.035, 0.51),
               (0.011, 0.182, 0.0235, 0.57), (0.005, 0.078, 0.0205, 0.79), (0.008, 0.060, 0.0265, 0.83), (0.020, 0.033, 0.0235, 0.885),
               (0.030, 0.000, 0.0275, 1.0)]
    else:                # the thigh in the wool, the gaskin, the hock (its point to the back), the cannon...
        pts = [(0.085, 0.500, 0.074, 0.00), (0.045, 0.385, 0.058, 0.20), (-0.038, 0.296, 0.036, 0.40), (-0.060, 0.262, 0.036, 0.47),
               (-0.048, 0.228, 0.0255, 0.53), (-0.022, 0.080, 0.0215, 0.79), (-0.022, 0.060, 0.0270, 0.83), (-0.006, 0.033, 0.0240, 0.885),
               (0.006, 0.000, 0.0280, 1.0)]
    out = []
    for i, (x, y, r, s) in enumerate(pts):
        sw = dx * max(0.0, 1 - y / 0.45)  # a step taken: the foot moved, the leg swung from the top
        out.append((V(x0 + x + sw, y, z), r, s, 1.35 if i == len(pts) - 1 else 1.0))
    return out


def build_legs(m, var, pose, far=False):
    P = POSES[pose]
    if far:
        if P["legs"] == "lie":
            return
        for kind, x0, z, dx in (("fore", 0.185, 0.115, P["step"][0]), ("fore", 0.185, -0.115, P["step"][1]),
                                ("hind", -0.322, 0.125, P["step"][2]), ("hind", -0.322, -0.125, P["step"][3])):
            st = leg_stations(kind, x0, z, dx)
            top, bot = st[1], st[-1]
            tube(m, var, "leg", [(top[0], 0.036, 0.3), (bot[0] - V(0.012, 0, 0), 0.026, 0.97)], 3, cap=False, squash=V(0, -1, 0))
            m.end()
        return
    if P["legs"] == "stand":
        for kind, x0, z, dx in (("fore", 0.185, 0.115, P["step"][0]), ("fore", 0.185, -0.115, P["step"][1]),
                                ("hind", -0.322, 0.125, P["step"][2]), ("hind", -0.322, -0.125, P["step"][3])):
            tube(m, var, "leg", leg_stations(kind, x0, z, dx), 6, cap=True, foot=True)
            m.end()
        return
    for sgn in (1, -1):
        # Lying: the forearm out in front of the brisket to the knee on the ground, the cannon doubled
        # back under it with the hoof by the chest.
        z = 0.125 * sgn
        tube(m, var, "leg", [(V(0.20, 0.115, z), 0.052, 0.05), (V(0.305, 0.085, z), 0.043, 0.25), (V(0.375, 0.062, z * 1.02), 0.036, 0.42),
                             (V(0.412, 0.046, z * 1.03), 0.033, 0.50), (V(0.432, 0.040, z * 1.03), 0.020, 0.53)], 6, cap=True)
        m.end()
        z2 = 0.150 * sgn
        tube(m, var, "leg", [(V(0.418, 0.030, z * 1.06), 0.026, 0.55), (V(0.36, 0.026, z2), 0.024, 0.66), (V(0.275, 0.025, z2 * 1.12), 0.0235, 0.79),
                             (V(0.250, 0.027, z2 * 1.15), 0.027, 0.83), (V(0.222, 0.027, z2 * 1.19), 0.0245, 0.885),
                             (V(0.186, 0.028, z2 * 1.22), 0.026, 1.0)], 6, cap=True, open_top=False)
        m.end()
        # The hind leg: the hock at the flank, the cannon along the ground beside the belly.
        tube(m, var, "leg", [(V(-0.40, 0.15, 0.19 * sgn), 0.065, 0.1), (V(-0.365, 0.075, 0.262 * sgn), 0.045, 0.36),
                             (V(-0.335, 0.045, 0.292 * sgn), 0.036, 0.47), (V(-0.285, 0.034, 0.300 * sgn), 0.027, 0.55),
                             (V(-0.150, 0.028, 0.306 * sgn), 0.0235, 0.79), (V(-0.128, 0.030, 0.307 * sgn), 0.0275, 0.83),
                             (V(-0.100, 0.029, 0.309 * sgn), 0.0245, 0.885), (V(-0.062, 0.029, 0.312 * sgn), 0.0265, 1.0)], 6, cap=True)
        m.end()


def build_tail(m, var, pose):
    drop = POSES[pose]["drop"]
    st = []
    for (x, y, w, h, s) in ((-0.470, 0.650, 0.040, 0.030, 0.10), (-0.508, 0.600, 0.046, 0.034, 0.07), (-0.520, 0.530, 0.040, 0.030, 0.04)):
        st.append((V(x, y - drop, 0), w, h, h, 2.0))
    # The texture: a strip of the dirty back end of the fleece sheet.
    loft(m, var, "fleece", st, 6, V(-0.44, 0.67 - drop, 0), V(-0.517, 0.478 - drop, 0), s0=0.11, s1=0.03, t_scale=0.55)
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
    """Turnarounds for checking the silhouette: side, front, three-quarter back, from above."""
    out = "/tmp/sheep_views"
    os.makedirs(out, exist_ok=True)
    for name in names:
        for tag, az, el, dist in (("side", -90, 2, 4.2), ("front", 0, 4, 4.2), ("back34", -140, 14, 4.2), ("top", -90, 80, 4.2), ("under", -70, -25, 4.2)):
            if tag == "under":
                continue
            shot(os.path.join(out, "%s_%s.png" % (name, tag)), [(name, 0, 0, 0)], (0.08, 0, 0.42), az, el, dist, res=(640, 480), lens=85, samples=24)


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
