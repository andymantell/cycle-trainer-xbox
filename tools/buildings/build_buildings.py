# build_buildings.py - builds the textured houses of the biomes and their texture atlases:
#
#     chalet    Alpine farmhouse: rendered stone ground floor, sun-burnt larch block-built upper floor,
#               a wide low shingle roof weighed down with stones, a balcony with geraniums, a woodpile
#     adobe     Southwest US adobe: mud-plastered walls with rounded corners and parapet, vigas, a portal
#               (porch) on posts with corbels, deep-set windows, a turquoise door, an horno (oven)
#     cabin     winter log cabin: saddle-notched round logs, a steep roof under snow, a porch under the
#               gable, a fieldstone chimney, a woodpile
#     cottage   autumn-woods English cottage: rubble stone with dressed quoins, a steep slate roof,
#               a brick chimney stack on the gable, white casements, a slated porch hood
#     rondavel  southern African round house: a ring wall of daub plaster in ochre earth, a dark band round
#               its foot, limewash round the plank door and small windows, a cone of grass thatch laid in
#               courses with deep shaggy eaves, a rope-bound cap and a topknot, clay pots by the door
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_buildings.py              # textures + models + previews
#     python3 -I tools/buildings/build_buildings.py textures     # only the atlases
#     python3 -I tools/buildings/build_buildings.py models       # only the .glb files
#     python3 -I tools/buildings/build_buildings.py previews     # only the preview renders
#     python3 -I tools/buildings/build_buildings.py chalet ...   # any step, only for these buildings
#     python3 -I tools/buildings/build_buildings.py check        # verify the written files
#
# Output (relative to the repo root):
#     game/assets/models/<name>.glb, <name>_far.glb (the flat-coloured stand-in seen from far off)
#     game/assets/plants/textures/<name>_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/<name>.png, buildings_lineup.png, buildings_far.png
#
# The houses use the textured plants' pipeline (tools/plants/build_plants.py has the conventions): one
# atlas per building, registered in game/assets/plants/plants.json and core/material.h's kPlantAtlases;
# Y up, metres, origin at the base centre on the ground, the front (the door) towards +Z; one mesh / one
# primitive per .glb with POSITION, NORMAL, TEXCOORD_0, material "plant:<atlas>", no images embedded;
# DirectX normal maps; baseColorFactor = the mean linear colour of the atlas's opaque texels.
#
# Each wall is painted whole, as an elevation (its stone, boards, windows, stains and the dirt at its
# foot in their places), about a centimetre to the texel; the geometry cuts the openings into it and sets
# the panes back. Beams, posts and such take strips of the same atlas. Budget: 2500 triangles a house
# (tests/models_test.cpp). Everything is procedural with fixed seeds, so the build is deterministic.
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
from build_plants import fbm, blur, smoothstep, save_rgb, encode_normal, unit, rgb  # noqa: E402

TEX, PREV, MODEL_DIR = bp.TEX, bp.PREV, bp.MODEL_DIR
S = 1024
GUT = 6  # pixels between the atlas's regions
BUDGET = 2500


def mix(a, b, t):
    t = np.asarray(t, np.float32)
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    if a.shape[-1:] == (3,) or b.shape[-1:] == (3,):  # colours: t is a field over the picture
        if max(a.ndim, b.ndim) == 1 or t.ndim < max(a.ndim, b.ndim):
            t = t[..., None]
    return a + (b - a) * t


# ----------------------------------------------------------------------------------------------
# painting: a Layer is one region of an atlas, in metres (X right, Y up from its bottom edge)
# ----------------------------------------------------------------------------------------------
class Layer:
    def __init__(self, wm, hm, ppm, seed):
        self.wm, self.hm, self.ppm = wm, hm, ppm
        self.w, self.h = int(round(wm * ppm)), int(round(hm * ppm))
        self.rng = np.random.default_rng(seed)
        self.X = np.broadcast_to(((np.arange(self.w) + 0.5) / ppm)[None, :], (self.h, self.w)).astype(np.float32)
        self.Y = np.broadcast_to((hm - (np.arange(self.h) + 0.5) / ppm)[:, None], (self.h, self.w)).astype(np.float32)
        self.col = np.zeros((self.h, self.w, 3), np.float32)
        self.hgt = np.zeros((self.h, self.w), np.float32)  # metres
        self.rough = np.full((self.h, self.w), 0.85, np.float32)
        self.ao = np.ones((self.h, self.w), np.float32)
        self.a = np.ones((self.h, self.w), np.float32)

    def noise(self, fx, fy=None, beta=2.0):
        """Fractal noise (zero mean, unit std) whose largest features are fx by fy metres."""
        fy = fx if fy is None else fy
        return fbm(self.rng, self.h, self.w, beta, 1.0, fx / self.wm, fy / self.hm)

    def rect(self, x0, y0, x1, y1, soft=1.0):
        k = self.ppm / soft
        return (np.clip((self.X - x0) * k + 0.5, 0, 1) * np.clip((x1 - self.X) * k + 0.5, 0, 1) *
                np.clip((self.Y - y0) * k + 0.5, 0, 1) * np.clip((y1 - self.Y) * k + 0.5, 0, 1))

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

    def mat(self, m, mt):
        """Lay a material (col, hgt, rough) where the mask is."""
        self.put(m, mt[0], mt[1], mt[2])

    def shade(self, m, k, ao=None):
        """Darken by k where the mask is (and the occlusion map with it)."""
        m = np.clip(m, 0, 1)
        self.col = self.col * (1 - k * m)[..., None]
        self.ao = self.ao * (1 - (k if ao is None else ao) * m)

    def tint(self, m, c, k):
        self.col = mix(self.col, np.asarray(c, np.float32), np.clip(m, 0, 1) * k)

    def lines(self, segs, width, soft=0.8):
        """A mask of line segments [((x0, y0), (x1, y1)), ...] in metres, width in metres."""
        f = 4
        im = Image.new("L", (self.w * f, self.h * f), 0)
        d = ImageDraw.Draw(im)
        for (a, b) in segs:
            d.line([(a[0] * self.ppm * f, (self.hm - a[1]) * self.ppm * f), (b[0] * self.ppm * f, (self.hm - b[1]) * self.ppm * f)],
                   fill=255, width=max(1, int(round(width * self.ppm * f))))
        m = np.asarray(im.resize((self.w, self.h), Image.BOX), np.float32) / 255.0
        return blur(m, soft) if soft > 0 else m

    def discs(self, pts, soft=1.0):
        """A mask of discs [(x, y, r), ...] in metres."""
        m = np.zeros((self.h, self.w), np.float32)
        for (x, y, r) in pts:
            x0, x1 = max(0, int((x - r) * self.ppm) - 2), min(self.w, int((x + r) * self.ppm) + 3)
            y0, y1 = max(0, int((self.hm - y - r) * self.ppm) - 2), min(self.h, int((self.hm - y + r) * self.ppm) + 3)
            if x1 <= x0 or y1 <= y0:
                continue
            d = np.hypot(self.X[y0:y1, x0:x1] - x, self.Y[y0:y1, x0:x1] - y)
            m[y0:y1, x0:x1] = np.maximum(m[y0:y1, x0:x1], np.clip((r - d) * self.ppm / soft + 0.5, 0, 1))
        return m


def courses(L, rh, sw, jh=0.0, jw=0.3, stagger=True, y0=0.0):
    """Rows of cells, as stones, slates or bricks are laid: per pixel the cell's id and its box (x0, x1, y0, y1)."""
    rng = L.rng
    cid = np.zeros((L.h, L.w), np.int32)
    X0, X1, Y0, Y1 = (np.zeros((L.h, L.w), np.float32) for _ in range(4))
    ypix, xpix = L.Y[:, 0], L.X[0]
    y, r = y0, 0
    while y < L.hm:
        hh = rh * (1 + jh * rng.uniform(-1, 1))
        xs = [-sw * (0.5 * (r % 2) if stagger else 0.0) - sw * (0.02 + jw * rng.uniform(0, 1))]
        while xs[-1] < L.wm:
            xs.append(xs[-1] + sw * (1 + jw * rng.uniform(-1, 1)))
        xs = np.array(xs, np.float32)
        rows = np.nonzero((ypix >= y) & (ypix < y + hh))[0]
        if rows.size:
            i = np.searchsorted(xs, xpix, side="right") - 1
            sl = slice(rows[0], rows[-1] + 1)
            cid[sl] = r * 1024 + i[None, :]
            X0[sl], X1[sl], Y0[sl], Y1[sl] = xs[i][None, :], xs[i + 1][None, :], y, y + hh
        y += hh
        r += 1
    return cid, X0, X1, Y0, Y1


def per_cell(L, cid, n=1):
    tab = L.rng.random((int(cid.max()) + 1, n)).astype(np.float32)
    return tab[cid] if n > 1 else tab[cid][..., 0]


def palette(cols, t):
    """Pick from a list of colours by t in 0..1 (hard steps: each stone its own)."""
    cols = np.asarray(cols, np.float32)
    return cols[np.minimum((t * len(cols)).astype(int), len(cols) - 1)]


def stonework(L, rh, sw, cols, mortar, joint=0.012, r=0.035, bulge=0.014, jh=0.3, jw=0.4, wob=0.008, tone=0.12, y0=0.0, stagger=True):
    """Coursed rubble or dressed stone: (col, hgt, rough), and the mask of the stones (0 in the joints)."""
    cid, X0, X1, Y0, Y1 = courses(L, rh, sw, jh, jw, stagger, y0)
    dx = np.minimum(L.X - X0, X1 - L.X) + wob * L.noise(0.07, beta=1.6)
    dy = np.minimum(L.Y - Y0, Y1 - L.Y) + wob * L.noise(0.07, beta=1.6)
    d = np.where((dx < r) & (dy < r), r - np.hypot(np.maximum(r - dx, 0), np.maximum(r - dy, 0)), np.minimum(dx, dy))
    stone = smoothstep(joint * 0.4, joint * 1.5, d)
    rnd = per_cell(L, cid, 4)
    big, fine = L.noise(0.12, beta=1.8), L.noise(0.02, beta=1.0)
    col = palette(cols, rnd[..., 0]) * (1 + tone * (rnd[..., 1] - 0.5) * 2 + 0.07 * big + 0.05 * fine)[..., None]
    fx, fy = (L.X - X0) / (X1 - X0) - 0.5, (L.Y - Y0) / (Y1 - Y0) - 0.5
    hgt = stone * (bulge * smoothstep(0.0, 0.05, d) + 0.012 * ((rnd[..., 2] - 0.5) * fx + (rnd[..., 3] - 0.5) * fy)
                   + 0.003 * big + 0.0015 * fine) + (1 - stone) * 0.001 * fine
    mcol = np.asarray(mortar, np.float32) * (1 + 0.06 * big + 0.05 * fine)[..., None]
    col = mix(mcol, col, stone) * (0.72 + 0.28 * smoothstep(0, 0.03, d))[..., None]
    return (col, hgt, 0.80 + 0.12 * (1 - stone)), stone


def boards(L, horiz, bw, dark, light, gap=0.006, grey=0.0, cgrey=None, tone=0.2, joint=None, depth=0.006, phase=0.0, cup=0.0015):
    """Sawn boards or squared timbers laid side by side: (col, hgt, rough), and the mask of the gaps."""
    T, A = (L.Y, L.X) if horiz else (L.X, L.Y)
    T = T + phase
    k = np.floor(T / bw).astype(int)
    f = T / bw - k
    k = k - int(k.min())
    n = int(k.max()) + 2
    tn = L.rng.normal(0, 1, n).astype(np.float32)[k]
    la, lt = 0.9, 0.012
    g1 = L.noise(la, lt, 1.5) if horiz else L.noise(lt, la, 1.5)
    g2 = L.noise(la, lt, 1.5) if horiz else L.noise(lt, la, 1.5)
    grain = np.where(k % 2 == 0, g1, g2)
    fine = L.noise(0.3, 0.004, 1.0) if horiz else L.noise(0.004, 0.3, 1.0)
    d = np.minimum(f, 1 - f) * bw
    gapm = 1 - smoothstep(gap * 0.4, gap * 1.6, d)
    if joint:
        off = L.rng.uniform(0, joint, n).astype(np.float32)[k]
        fa = (A + off) % joint
        gapm = np.maximum(gapm, 1 - smoothstep(0.002, 0.007, np.minimum(fa, joint - fa)))
        tn = tn + 0.6 * np.sin(np.floor((A + off) / joint) * 12.9898 + k * 78.233)
    t = np.clip(0.5 + tone * tn + 0.20 * grain + 0.10 * fine, 0, 1)
    col = mix(np.asarray(dark, np.float32), np.asarray(light, np.float32), t)
    if cgrey is not None:
        g = np.clip(grey + 0.18 * grain + 0.1 * tn, 0, 1) if np.ndim(grey) else np.clip(grey + 0.18 * grain + 0.1 * tn, 0, 1) * (grey > 0)
        col = mix(col, np.asarray(cgrey, np.float32)[None, None, :] * (0.7 + 0.6 * t)[..., None], g)
    col = col * (1 - 0.8 * gapm)[..., None]
    hgt = -depth * gapm + 0.0012 * grain + 0.0006 * fine + cup * (1 - (2 * f - 1) ** 2)
    return (col, hgt, 0.80 + 0.08 * grain.clip(-1, 1)), gapm


def tiles(L, rh, tw, cols, thick=0.010, gapw=0.004, jw=0.15, tone=0.1, ragged=0.006, jh=0.0):
    """Slates or shingles in overlapping courses (the eave at the bottom): (col, hgt, rough)."""
    cid, X0, X1, Y0, Y1 = courses(L, rh, tw, jh, jw, True)
    rnd = per_cell(L, cid, 3)
    yy = L.Y + ragged * (rnd[..., 2] - 0.5) * 2
    fy = np.clip((yy - Y0) / (Y1 - Y0), 0, 1)
    dx = np.minimum(L.X - X0, X1 - L.X)
    side = 1 - smoothstep(gapw * 0.4, gapw * 1.6, dx)
    big, fine = L.noise(0.25, beta=1.8), L.noise(0.015, beta=1.0)
    col = palette(cols, rnd[..., 0]) * (1 + tone * (rnd[..., 1] - 0.5) * 2 + 0.06 * big + 0.05 * fine)[..., None]
    shadow = smoothstep(0.80, 1.0, fy)  # under the lip of the course above
    col = col * (1 - 0.55 * shadow)[..., None] * (1 - 0.7 * side)[..., None] * (1 + 0.10 * smoothstep(0.12, 0.0, fy))[..., None]
    hgt = thick * (1 - fy) + 0.002 * (rnd[..., 1] - 0.5) + 0.0008 * fine - thick * 0.7 * side
    return col, hgt, 0.78 + 0.1 * fine.clip(-1, 1)


def plaster(L, c, c2, feat=0.7, bump=0.003, wave=0.008):
    """Hand-laid render or mud plaster: mottled, lumpy: (col, hgt, rough)."""
    n1, n2, n3, nb = L.noise(feat), L.noise(0.10, beta=1.6), L.noise(0.015, beta=0.8), L.noise(0.14, beta=3.0)
    col = mix(np.asarray(c, np.float32), np.asarray(c2, np.float32), np.clip(0.5 + 0.35 * n1 + 0.15 * n2, 0, 1))
    col = col * (1 + 0.035 * n2 + 0.03 * n3)[..., None]
    return col, wave * L.noise(feat, beta=3.2) + bump * (0.35 * nb + 0.02 * n3), 0.9 + 0.04 * n3.clip(-1, 1)


def cracks(L, n, length, width=0.004, down=0.75, region=None):
    """A mask of n wandering cracks, each about `length` metres, mostly running downwards."""
    rng, segs = L.rng, []
    x0, y0, x1, y1 = region or (0, 0, L.wm, L.hm)
    for _ in range(n):
        p = np.array([rng.uniform(x0, x1), rng.uniform(y0, y1)])
        ang = -math.pi / 2 + rng.normal(0, 0.5) if rng.random() < down else rng.uniform(0, 2 * math.pi)
        for _ in range(int(length * rng.uniform(0.5, 1.5) / 0.04)):
            ang += rng.normal(0, 0.45)
            q = p + 0.04 * np.array([math.cos(ang), math.sin(ang)])
            segs.append((tuple(p), tuple(q)))
            p = q
            if rng.random() < 0.02:
                break
    return L.lines(segs, width, 0.5)


def window(L, x0, y0, x1, y1, frame, fw=0.05, nx=2, ny=2, mw=0.022, curtain=None, sky=1.0, warm=0.0):
    """A glazed window in its frame: dark glass with the sky in it, glazing bars, perhaps curtains."""
    m = L.rect(x0, y0, x1, y1, 0.6)
    fy = np.clip((L.Y - y0) / (y1 - y0), 0, 1)
    fx = np.clip((L.X - x0) / (x1 - x0), 0, 1)
    g = mix(rgb(16, 19, 22), rgb(64, 84, 104), sky * smoothstep(0.1, 1.0, fy) ** 1.5 * (0.6 + 0.4 * smoothstep(0.2, 0.9, fx + 0.3 * fy)))
    if warm:
        g = mix(g, rgb(150, 105, 50), warm * (1 - 0.5 * fy))
    g = g * (1 + 0.15 * L.noise(0.3, beta=2.0))[..., None]
    L.put(m, g, -0.01, 0.12, 0.9)
    if curtain is not None:
        cx = np.abs(fx - 0.5) * 2
        cm = smoothstep(0.55, 0.75, cx + 0.25 * (1 - fy) ** 2 + 0.03 * np.sin(L.X * 130)) * m
        L.put(cm * 0.8, np.asarray(curtain, np.float32) * (0.75 + 0.2 * np.sin(L.X * 130))[..., None], -0.008, 0.6)
    fr = m * (1 - L.rect(x0 + fw, y0 + fw, x1 - fw, y1 - fw, 0.6))
    for i in range(1, nx):
        xm = x0 + (x1 - x0) * i / nx
        fr = np.maximum(fr, L.rect(xm - mw / 2 * (1.6 if i * 2 == nx else 1), y0, xm + mw / 2 * (1.6 if i * 2 == nx else 1), y1, 0.6))
    for i in range(1, ny):
        ym = y0 + (y1 - y0) * i / ny
        fr = np.maximum(fr, L.rect(x0, ym - mw / 2, x1, ym + mw / 2, 0.6))
    fr = fr * m
    L.shade(blur(fr, 1.5) * (1 - fr) * m, 0.5, 0.3)  # the bars' shadow on the glass
    L.put(fr, np.asarray(frame, np.float32) * (1 + 0.06 * L.noise(0.05, beta=1.0))[..., None], 0.012, 0.6, 1.0)


def plank_door(L, x0, y0, x1, y1, dark, light, bw=0.15, iron=True, ledges=False, grey=0.0, cgrey=None, seed=0):
    """A boarded door: vertical planks, strap hinges, a latch."""
    m = L.rect(x0, y0, x1, y1, 0.6)
    D = Layer(L.wm, L.hm, L.ppm, 9000 + seed)
    mt, gap = boards(D, False, bw, dark, light, 0.004, grey, cgrey, 0.25, phase=-x0)
    L.put(m, mt[0], mt[1] - 0.004, mt[2], 0.95)
    if ledges:
        for yy in (y0 + 0.25 * (y1 - y0), y0 + 0.78 * (y1 - y0)):
            L.put(L.rect(x0 + 0.02, yy - 0.07, x1 - 0.02, yy + 0.07, 0.6), mt[0] * 0.9, 0.012)
    if iron:
        for yy in (y0 + 0.2 * (y1 - y0), y0 + 0.8 * (y1 - y0)):
            L.put(L.rect(x0, yy - 0.022, x0 + 0.72 * (x1 - x0), yy + 0.022, 0.6), rgb(26, 24, 23), 0.006, 0.5)
        L.put(L.discs([(x1 - 0.1, y0 + 0.5 * (y1 - y0), 0.035)]), rgb(30, 28, 26), 0.012, 0.45)
    L.shade(m * (1 - L.rect(x0 + 0.015, y0 + 0.01, x1 - 0.015, y1 - 0.015, 0.8)), 0.6)


def streaks(L, fx=0.06, fy=1.5):
    return L.noise(fx, fy, 1.6)


def foot(L, c, h=0.45, k=0.5, green=None, y0=0.0):
    """Splashed dirt and damp at the foot of a wall: the colour c rising to about h metres."""
    n = L.noise(0.5, beta=2.0) * 0.5 + L.noise(0.1, beta=2.0) * 0.15
    m = smoothstep(h * (1.0 + 0.6 * n), 0.0, L.Y - y0)
    L.tint(m, c, k)
    L.ao = L.ao * (1 - 0.35 * smoothstep(0.25, 0.0, L.Y - y0))
    if green is not None:
        gm = smoothstep(0.2, 0.9, L.noise(0.8, beta=2.0)) * smoothstep(h * 1.6, 0.05, L.Y - y0)
        L.tint(gm, green, 0.45)


def log_ends(L, r, dark, light, bark, jitter=0.25, split=0.0):
    """A stack of firewood seen end on: round and split billets with their rings."""
    rng = L.rng
    L.put(np.ones_like(L.hgt), rgb(34, 25, 18), -0.03, 0.95, 0.4)
    y, row = r * 0.8, 0
    while y < L.hm + r:
        x = r * (0.3 + 0.9 * (row % 2)) + rng.uniform(-0.3, 0.3) * r
        while x < L.wm + r:
            rr = r * rng.uniform(0.72, 1.12)
            cx, cy = x + rng.uniform(-jitter, jitter) * r * 0.5, y + rng.uniform(-jitter, jitter) * r * 0.5
            x0, x1 = max(0, int((cx - rr) * L.ppm) - 1), min(L.w, int((cx + rr) * L.ppm) + 2)
            y0, y1 = max(0, int((L.hm - cy - rr) * L.ppm) - 1), min(L.h, int((L.hm - cy + rr) * L.ppm) + 2)
            if x1 > x0 and y1 > y0:
                dx, dy = L.X[y0:y1, x0:x1] - cx, L.Y[y0:y1, x0:x1] - cy
                d = np.hypot(dx, dy)
                ang = rng.uniform(0, math.pi)
                cut = dx * math.cos(ang) + dy * math.sin(ang)
                kind = rng.random()
                inside = np.clip((rr - d) * L.ppm + 0.5, 0, 1)
                if kind < split:  # a split billet: half or a quarter of the round
                    inside = inside * np.clip(cut * L.ppm + 0.5, 0, 1)
                    if kind < split * 0.5:
                        inside = inside * np.clip((-dx * math.sin(ang) + dy * math.cos(ang)) * L.ppm + 0.5, 0, 1)
                rings = 0.5 + 0.5 * np.sin(d / rr * rng.uniform(16, 26) + rng.uniform(0, 6))
                tn = rng.uniform(0.0, 1.0)
                c = mix(np.asarray(dark, np.float32), np.asarray(light, np.float32), np.clip(0.25 + 0.5 * tn + 0.22 * rings - 0.3 * (d / rr) ** 3, 0, 1))
                edge = smoothstep(rr * 0.80, rr * 0.97, d)
                c = mix(c, np.asarray(bark, np.float32), edge * (kind >= split * 0.5))
                sub = (slice(y0, y1), slice(x0, x1))
                L.col[sub] = L.col[sub] * (1 - inside[..., None]) + c * inside[..., None]
                L.hgt[sub] = L.hgt[sub] * (1 - inside) + (rng.uniform(-0.012, 0.008) + 0.001 * rings) * inside
                L.ao[sub] = L.ao[sub] * (1 - inside) + inside
                L.rough[sub] = L.rough[sub] * (1 - inside) + 0.8 * inside
            x += 2 * rr * 0.88
        y += r * 1.55
        row += 1


def end_grain(L, dark, light, rings=14):
    """The sawn end of a beam or log: rings round a heart, a check or two."""
    cx, cy = L.wm * 0.5 + 0.05 * L.wm, L.hm * 0.5 - 0.04 * L.hm
    d = np.hypot(L.X - cx, L.Y - cy) / (0.5 * min(L.wm, L.hm)) + 0.04 * L.noise(L.wm * 0.5)
    ring = 0.5 + 0.5 * np.sin(d * rings * 2)
    L.put(np.ones_like(L.hgt), mix(np.asarray(dark, np.float32), np.asarray(light, np.float32), np.clip(0.55 + 0.3 * ring - 0.25 * d + 0.08 * L.noise(0.01, beta=1), 0, 1)),
          0.0015 * ring, 0.85)
    ck = L.lines([((cx, cy), (cx + L.wm * 0.45 * math.cos(a), cy + L.hm * 0.45 * math.sin(a))) for a in (0.6, 3.9)], 0.006, 0.4)
    L.shade(ck, 0.6)


def snow(L, feat=0.8):
    """Settled snow: soft drifts, a blue shadow in the hollows, a little sparkle of grain."""
    n1, n2, n3 = L.noise(feat), L.noise(0.15, beta=1.8), L.noise(0.01, beta=0.6)
    col = mix(rgb(205, 216, 232), rgb(246, 248, 252), np.clip(0.78 + 0.12 * n1 + 0.05 * n2, 0, 1)) * (1 + 0.012 * n3)[..., None]
    return col, 0.02 * L.noise(feat, beta=3.4) + 0.0015 * L.noise(0.15, beta=3.0) + 0.0002 * n3, 0.62 + 0.05 * n3.clip(-1, 1)


# ----------------------------------------------------------------------------------------------
# the atlas: regions packed on shelves; geometry asks a region for the UV of a point in metres
# ----------------------------------------------------------------------------------------------
class Region:
    def __init__(self, key, x, y, L):
        self.key, self.x, self.y, self.w, self.h, self.ppm, self.wm, self.hm = key, x, y, L.w, L.h, L.ppm, L.wm, L.hm

    def uv(self, u, v):
        """Texture coordinates of the point u metres right, v metres up from the region's bottom left."""
        px = min(max(self.x + u * self.ppm, self.x + 0.75), self.x + self.w - 0.75)
        py = min(max(self.y + (self.hm - v) * self.ppm, self.y + 0.75), self.y + self.h - 0.75)
        return (px / S, py / S)


def _soften(h):
    """A height map with its single-texel roughness taken off (3 x 3, edges held), so the normals don't glitter."""
    p = np.pad(h, 1, mode="edge")
    k = (1, 2, 1)
    return sum(k[i] * k[j] * p[i:i + h.shape[0], j:j + h.shape[1]] for i in range(3) for j in range(3)) / 16.0


class Atlas:
    def __init__(self, name):
        self.name = name
        self.layers = []
        self.regs = {}

    def add(self, key, L):
        self.layers.append((key, L))

    def pack(self):
        """Guillotine packing, in the first of a few orders and splits that fits. Deterministic."""
        err = None
        for order in (lambda L: -max(L.w, L.h), lambda L: -L.h, lambda L: -L.w * L.h, lambda L: -L.w):
            for split in (0, 1):
                try:
                    self.regs = self._pack(sorted(self.layers, key=lambda kl: (order(kl[1]), -kl[1].w, kl[0])), split)
                    return self.regs
                except RuntimeError as e:
                    err = err or e
        raise err

    def _pack(self, order, split):
        regs = {}
        free = [(GUT, GUT, S - GUT, S - GUT)]  # x, y, w, h
        for key, L in order:
            w, h = L.w + GUT, L.h + GUT
            best = None
            for i, (fx, fy, fw, fh) in enumerate(free):
                if w <= fw and h <= fh:
                    score = (min(fw - w, fh - h), fy, fx)
                    if best is None or score < best[0]:
                        best = (score, i)
            if best is None:
                raise RuntimeError("%s: atlas is full at %s (%d x %d)" % (self.name, key, L.w, L.h))
            fx, fy, fw, fh = free.pop(best[1])
            regs[key] = Region(key, fx, fy, L)
            if (fw - w < fh - h) == (split == 0):  # the leftover as a wide strip below and a short one beside
                free += [(fx + w, fy, fw - w, h), (fx, fy + h, fw, fh - h)]
            else:
                free += [(fx + w, fy, fw - w, fh), (fx, fy + h, w, fh - h)]
        return regs

    def write(self):
        col = np.zeros((S, S, 3), np.float32)
        nrm = np.zeros((S, S, 3), np.float32)
        nrm[..., 2] = 1
        rough = np.full((S, S), 0.85, np.float32)
        ao = np.ones((S, S), np.float32)
        a = np.ones((S, S), np.float32)
        used = np.zeros((S, S), bool)
        for key, L in self.layers:
            r = self.regs[key]
            sl = (slice(r.y, r.y + r.h), slice(r.x, r.x + r.w))
            gy, gx = np.gradient(_soften(L.hgt))
            n = np.stack([-gx * L.ppm, -gy * L.ppm, np.ones_like(gx)], -1)  # DirectX: green = down the image
            n /= np.linalg.norm(n, axis=-1, keepdims=True)
            col[sl], nrm[sl], rough[sl], ao[sl], a[sl], used[sl] = np.clip(L.col, 0, 1), n, L.rough, L.ao, L.a, True
        # The gutters take their neighbours' texels, so the mips don't bleed black between regions.
        maps = [col, nrm, rough[..., None], ao[..., None], a[..., None]]
        for _ in range(GUT):
            grow = np.zeros_like(used)
            acc = [np.zeros_like(m) for m in maps]
            cnt = np.zeros((S, S, 1), np.float32)
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                u = np.roll(used, (dy, dx), (0, 1))
                grow |= u
                cnt += u[..., None]
                for i, m in enumerate(maps):
                    acc[i] += np.roll(m, (dy, dx), (0, 1)) * u[..., None]
            new = grow & ~used
            for i, m in enumerate(maps):
                m[new] = (acc[i] / np.maximum(cnt, 1))[new]
            used |= new
        opaque = a >= 0.5
        mean = col[used & opaque].mean(axis=0)
        col[~used] = mean
        col = bp.bleed(col * opaque[..., None], opaque.astype(np.float32)) if not opaque.all() else col
        save_rgb(os.path.join(TEX, self.name + "_albedo.jpg"), col, 92)
        save_rgb(os.path.join(TEX, self.name + "_normal.png"), encode_normal(nrm))
        save_rgb(os.path.join(TEX, self.name + "_rough.jpg"), np.clip(rough, 0, 1), 90)
        save_rgb(os.path.join(TEX, self.name + "_mask.png"), np.clip(a, 0, 1))
        save_rgb(os.path.join(TEX, self.name + "_ao.png"), np.clip(ao, 0, 1))
        print("wrote %s atlas: %d regions, %.0f%% used" % (self.name, len(self.layers), 100 * sum(L.w * L.h for _, L in self.layers) / S / S))


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
V = lambda *p: np.array(p, float)  # noqa: E731


class Mesh(bp.MeshBuilder):
    def __init__(self, seed):
        super().__init__()
        self.rng = np.random.default_rng(seed)

    def poly(self, pts, uvs, out=None, nrm=None):
        """A convex polygon; `out` is a direction its face looks towards (fixes the winding)."""
        pts = [np.asarray(p, float) for p in pts]
        n = np.zeros(3)
        for a, b in zip(pts, pts[1:] + pts[:1]):
            n += np.cross(a, b)
        if np.linalg.norm(n) < 1e-9:
            return
        if out is not None and np.dot(n, out) < 0:
            pts, uvs, n = pts[::-1], uvs[::-1], -n
            nrm = nrm[::-1] if nrm is not None else None
        n = unit(n)
        nrm = [n] * len(pts) if nrm is None else nrm
        idx = [self.vert(p) for p in pts]
        for i in range(1, len(pts) - 1):
            if np.linalg.norm(np.cross(pts[i] - pts[0], pts[i + 1] - pts[0])) < 1e-9:
                continue
            self.tri((idx[0], idx[i], idx[i + 1]), (uvs[0], uvs[i], uvs[i + 1]), (nrm[0], nrm[i], nrm[i + 1]))

    def quad(self, reg, p0, p1, p2, p3, out=None, fit=False, rnd=True, u0=None, v0=None, nrm=None):
        """A quad on a strip of the atlas: u runs p0 -> p1, v runs p0 -> p3, at the region's own scale
        (squeezed to fit where it is longer than the region; `fit` stretches it over the whole region)."""
        p0, p1, p2, p3 = (np.asarray(p, float) for p in (p0, p1, p2, p3))
        du, dv = np.linalg.norm(p1 - p0), np.linalg.norm(p3 - p0)
        if fit:
            a, b, su, sv = 0.0, 0.0, reg.wm / max(du, 1e-9), reg.hm / max(dv, 1e-9)
        else:
            su, sv = min(1.0, reg.wm / max(du, 1e-9)), min(1.0, reg.hm / max(dv, 1e-9))
            a = (self.rng.uniform(0, max(0.0, reg.wm - du * su)) if rnd else 0.0) if u0 is None else u0
            b = (self.rng.uniform(0, max(0.0, reg.hm - dv * sv)) if rnd else 0.0) if v0 is None else v0
        uv = [reg.uv(a, b), reg.uv(a + du * su, b), reg.uv(a + du * su, b + dv * sv), reg.uv(a, b + dv * sv)]
        self.poly([p0, p1, p2, p3], uv, out, nrm)

    def box(self, reg, lo, hi, grain="x", end=None, skip="", fit=False, rnd=True):
        """An axis-aligned box; the grain of its strip runs along `grain`, its two ends take `end`.
        grain None: masonry, each side upright with u level, and `end` on its top and bottom."""
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        c = (lo + hi) / 2
        ax = "xyz".index(grain) if grain else -1
        for a in range(3):
            for sgn, tag in ((-1, "-"), (1, "+")):
                if tag + "xyz"[a] in skip:
                    continue
                b, d = [i for i in range(3) if i != a]
                if grain is None:  # masonry: every side upright, u level
                    ua, va = (b, d) if a == 1 else ((d, b) if b == 1 else (b, d))
                elif a != ax:  # a long face: u along the grain
                    ua, va = ax, (d if b == ax else b)
                else:  # an end: upright if it can be
                    ua, va = (d, b) if b == 1 else (b, d)
                p = np.array(lo)
                p[a] = hi[a] if sgn > 0 else lo[a]
                eu, ev = np.zeros(3), np.zeros(3)
                eu[ua], ev[va] = hi[ua] - lo[ua], hi[va] - lo[va]
                out = np.zeros(3)
                out[a] = sgn
                cap = end is not None and a == (ax if grain else 1)
                self.quad(end if cap else reg, p, p + eu, p + eu + ev, p + ev, out, fit=fit or cap, rnd=rnd)

    def beam(self, reg, a, b, w, h, up=(0, 1, 0), end=None, caps=(True, True), fit=False):
        """A w x h bar from a to b, grain along it; `up` is the direction h is measured along."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = unit(b - a)
        u = np.asarray(up, float)
        u = unit(u - t * np.dot(u, t)) if abs(np.dot(unit(u), t)) < 0.99 else unit(np.cross(t, (1, 0, 0)))
        s = np.cross(t, u)
        cs = [(-s * w - u * h) / 2, (s * w - u * h) / 2, (s * w + u * h) / 2, (-s * w + u * h) / 2]
        for i in range(4):
            j = (i + 1) % 4
            self.quad(reg, a + cs[i], b + cs[i], b + cs[j], a + cs[j], (cs[i] + cs[j]), fit=fit)
        e = end or reg
        if caps[0]:
            self.quad(e, a + cs[0], a + cs[1], a + cs[2], a + cs[3], -t, fit=end is not None)
        if caps[1]:
            self.quad(e, b + cs[0], b + cs[1], b + cs[2], b + cs[3], t, fit=end is not None)

    def cyl(self, reg, a, b, ra, rb, n, end=None, caps=(True, True), ref=(0, 1, 0), wrap=1.0):
        """A round pole from a to b, smooth-shaded; its strip's u runs along it and v wraps round it."""
        a, b = np.asarray(a, float), np.asarray(b, float)
        t = unit(b - a)
        r = np.asarray(ref, float)
        e1 = unit(r - t * np.dot(r, t)) if abs(np.dot(unit(r), t)) < 0.99 else unit(np.cross(t, (0, 0, 1)))
        e2 = np.cross(t, e1)
        ln = np.linalg.norm(b - a)
        su = min(1.0, reg.wm / ln)
        u0 = self.rng.uniform(0, max(0.0, reg.wm - ln * su))
        v0 = self.rng.uniform(0, reg.hm * (1 - wrap)) if wrap < 1 else 0.0
        d = [e1 * math.cos(2 * math.pi * j / n) + e2 * math.sin(2 * math.pi * j / n) for j in range(n + 1)]
        for j in range(n):
            va, vb = v0 + reg.hm * wrap * j / n, v0 + reg.hm * wrap * (j + 1) / n
            self.poly([a + d[j] * ra, b + d[j] * rb, b + d[j + 1] * rb, a + d[j + 1] * ra],
                      [reg.uv(u0, va), reg.uv(u0 + ln * su, va), reg.uv(u0 + ln * su, vb), reg.uv(u0, vb)],
                      d[j] + d[j + 1], [d[j], d[j], d[j + 1], d[j + 1]])
        e = end or reg
        for on, p, r_, sg in ((caps[0], a, ra, -1), (caps[1], b, rb, 1)):
            if on and r_ > 1e-6:
                k = 0.5 * min(e.wm, e.hm) * 0.96
                self.poly([p + x * r_ for x in d[:n]], [e.uv(e.wm / 2 + k * math.cos(2 * math.pi * j / n), e.hm / 2 + k * math.sin(2 * math.pi * j / n)) for j in range(n)], t * sg)

    def merge(self, other, fn=None):
        """Take another mesh's triangles (moved by fn(p) -> p, if given)."""
        base = len(self.verts)
        for p in other.verts:
            self.verts.append(tuple(fn(np.array(p))) if fn else p)
        for t, uv, n in zip(other.tris, other.uvs, other.nrm):
            self.tris.append(tuple(i + base for i in t))
            self.uvs.append(uv)
            self.nrm.append(n)


def clip_convex(sub, clip):
    """Sutherland-Hodgman: the part of polygon `sub` inside the convex polygon `clip` (2D, counter-clockwise)."""
    out = list(sub)
    for i in range(len(clip)):
        a, b = clip[i], clip[(i + 1) % len(clip)]
        inp, out = out, []
        if not inp:
            break
        side = lambda p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])  # noqa: E731
        for j in range(len(inp)):
            p, q = inp[j], inp[(j + 1) % len(inp)]
            sp, sq = side(p), side(q)
            if sp >= -1e-9:
                out.append(p)
            if (sp > 1e-9 and sq < -1e-9) or (sp < -1e-9 and sq > 1e-9):
                t = sp / (sp - sq)
                out.append((p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t))
    return out


class Wall:
    """A wall painted as an elevation: the point (u, v) of the elevation, w metres out from the wall, is
    o + u ud + v vd + w nd, and its texel is the region's (u + uoff, v + voff)."""

    def __init__(self, m, reg, o, ud, nd, vd=(0, 1, 0), uoff=0.0, voff=0.0, ridge=None):
        self.m, self.reg, self.o, self.ud, self.vd, self.nd = m, reg, V(*o), unit(ud), unit(vd), unit(nd)
        self.uoff, self.voff, self.ridge = uoff, voff, ridge  # ridge: (pitch, depth, phase): round logs

    def bulge(self, v):
        if not self.ridge:
            return 0.0
        p, d, ph = self.ridge
        t = (v - ph) / p
        return d * (1 - abs(2 * (t - math.floor(t)) - 1))

    def P(self, u, v, w=0.0):
        return self.o + self.ud * u + self.vd * v + self.nd * w

    def T(self, u, v):
        return self.reg.uv(u + self.uoff, v + self.voff)

    def face(self, pts, out=None):
        """A flat polygon of elevation points [(u, v, w)], textured from the elevation."""
        self.m.poly([self.P(*p) for p in pts], [self.T(p[0], p[1]) for p in pts], self.nd if out is None else out)

    def fill(self, poly, opens=()):
        """The wall's own surface: the convex polygon [(u, v)] less the openings [(u0, v0, u1, v1)]."""
        us = sorted({round(min(p[0] for p in poly), 6), round(max(p[0] for p in poly), 6)} |
                    {round(x, 6) for o in opens for x in (o[0], o[2])})
        vlo, vhi = min(p[1] for p in poly), max(p[1] for p in poly)
        area = sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))
        if area < 0:
            poly = poly[::-1]
        for ua, ub in zip(us, us[1:]):
            cuts = sorted((o[1], o[3]) for o in opens if o[0] < ub - 1e-6 and o[2] > ua + 1e-6)
            spans, v = [], vlo
            for a, b in cuts:
                if a > v + 1e-6:
                    spans.append((v, a))
                v = max(v, b)
            if vhi > v + 1e-6:
                spans.append((v, vhi))
            for va, vb in spans:
                if self.ridge:
                    p, d, ph = self.ridge
                    ks = [ph + p / 2 * k for k in range(int(math.floor((va - ph) / (p / 2))) + 1, int(math.ceil((vb - ph) / (p / 2))))]
                    vs = [va] + [k for k in ks if va + 1e-6 < k < vb - 1e-6] + [vb]
                else:
                    vs = [va, vb]
                for v0, v1 in zip(vs, vs[1:]):
                    c = clip_convex([(ua, v0), (ub, v0), (ub, v1), (ua, v1)], poly)
                    if len(c) < 3:
                        continue
                    nrm = None
                    if self.ridge:
                        p, d, ph = self.ridge
                        k = math.floor((sum(q[1] for q in c) / len(c) - ph) / p)
                        nrm = []
                        for q in c:
                            ang = (min(max((q[1] - ph) / p - k, 0.0), 1.0) - 0.5) * 2 * math.radians(58)
                            nrm.append(self.nd * math.cos(ang) + self.vd * math.sin(ang))
                    self.m.poly([self.P(q[0], q[1], self.bulge(q[1])) for q in c], [self.T(*q) for q in c], self.nd, nrm)

    def ebox(self, u0, v0, u1, v1, w1, w0=0.0, sides="lrtb"):
        """Something standing proud of the wall (a shutter, a sill, a casing board): its face is the
        elevation's own picture of it, its sides the picture's edge."""
        e = 1.5 / self.reg.ppm
        self.face([(u0, v0, w1), (u1, v0, w1), (u1, v1, w1), (u0, v1, w1)])
        for tag, (a, b), out, (ta, tb) in (("l", ((u0, v0), (u0, v1)), -self.ud, ((u0 + e, v0), (u0 + e, v1))),
                                           ("r", ((u1, v0), (u1, v1)), self.ud, ((u1 - e, v0), (u1 - e, v1))),
                                           ("b", ((u0, v0), (u1, v0)), -self.vd, ((u0, v0 + e), (u1, v0 + e))),
                                           ("t", ((u0, v1), (u1, v1)), self.vd, ((u0, v1 - e), (u1, v1 - e)))):
            if tag in sides:
                self.m.poly([self.P(*a, w0), self.P(*b, w0), self.P(*b, w1), self.P(*a, w1)],
                            [self.T(*ta), self.T(*tb), self.T(*tb), self.T(*ta)], out)

    def opening(self, u0, v0, u1, v1, depth, rev, casing=None, front=0.0):
        """A window or door: its reveals (a strip of `rev`) and its pane set `depth` back, textured from the
        elevation. casing (width, proud): boards round it standing proud of the wall."""
        if casing:
            cw, ce = casing
            a = [(u0 - cw, v0 - cw), (u1 + cw, v0 - cw), (u1 + cw, v1 + cw), (u0 - cw, v1 + cw)]
            b = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
            for i in range(4):
                j = (i + 1) % 4
                self.face([(*a[i], ce), (*a[j], ce), (*b[j], ce), (*b[i], ce)])
            e = 1.5 / self.reg.ppm
            for (p, q), out, off in (((a[0], a[1]), -self.vd, (0, e)), ((a[1], a[2]), self.ud, (-e, 0)),
                                     ((a[2], a[3]), self.vd, (0, -e)), ((a[3], a[0]), -self.ud, (e, 0))):
                tp, tq = self.T(p[0] + off[0], p[1] + off[1]), self.T(q[0] + off[0], q[1] + off[1])
                self.m.poly([self.P(*p, front), self.P(*q, front), self.P(*q, ce), self.P(*p, ce)], [tp, tq, tq, tp], out)
            front = ce
        c = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        ctr = self.P((u0 + u1) / 2, (v0 + v1) / 2, (front - depth) / 2)
        for i in range(4):
            p, q = c[i], c[(i + 1) % 4]
            self.m.quad(rev, self.P(*p, front), self.P(*q, front), self.P(*q, -depth), self.P(*p, -depth),
                        ctr - (self.P(*p, front) + self.P(*q, front)) / 2)
        self.face([(u0, v0, -depth), (u1, v0, -depth), (u1, v1, -depth), (u0, v1, -depth)])


def gable_roof(m, axis, half, over, y_wall, pitch, l0, l1, thick, top, under, edge, top2=None):
    """A pitched roof whose ridge runs along `axis` ('x' or 'z') from l0 to l1, over walls `half` metres
    either side of it, overhanging them by `over`. Returns y(s): the height of its underside s metres off the ridge."""
    t, c = math.tan(pitch), math.cos(pitch)
    P = (lambda s, y, l: V(s, y, l)) if axis == "z" else (lambda s, y, l: V(l, y, -s))
    tv = thick / c
    yr = y_wall + half * t
    for s in (1, -1):
        se, ye = s * (half + over), y_wall - over * t
        A, B, C, D = P(se, ye + tv, l0), P(se, ye + tv, l1), P(0, yr + tv, l1), P(0, yr + tv, l0)
        A2, B2, C2, D2 = P(se, ye, l0), P(se, ye, l1), P(0, yr, l1), P(0, yr, l0)
        n = P(s * math.sin(pitch), math.cos(pitch), 0)
        tp = top2 if (top2 is not None and s < 0) else top
        if tp is None:
            pass
        elif s > 0:
            m.quad(tp, A, B, C, D, n, rnd=False)
        else:
            m.quad(tp, B, A, D, C, n, rnd=False)
        m.quad(under, A2, B2, C2, D2, -n, fit=True)
        m.quad(edge, A2, B2, B, A, P(s, 0, 0), rnd=True)
        m.quad(edge, A2, D2, D, A, P(0, 0, -1), rnd=True)
        m.quad(edge, B2, C2, C, B, P(0, 0, 1), rnd=True)
    return lambda s: y_wall + (half - abs(s)) * t


# ----------------------------------------------------------------------------------------------
# export, check, previews
# ----------------------------------------------------------------------------------------------
BUILDINGS = {}  # name -> (paint(atlas), build(regions) -> Mesh)


def check():
    import json
    import struct
    bad = []
    for name in BUILDINGS:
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
                print("   FAIL:", what)
        ok(len(j["meshes"]) == 1 and len(j["meshes"][0]["primitives"]) == 1, "one mesh, one primitive")
        ok(len(j["nodes"]) == 1 and not any(k in j["nodes"][0] for k in ("translation", "rotation", "scale", "matrix")), "node transform")
        for k in ("images", "textures", "skins", "animations"):
            ok(not j.get(k), "no " + k)
        pr = j["meshes"][0]["primitives"][0]
        ok(sorted(pr["attributes"]) == ["NORMAL", "POSITION", "TEXCOORD_0"], "attributes")
        pos, nrm, uv = (acc(pr["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
        idx = acc(pr["indices"]).ravel()
        tris = len(idx) // 3
        ok(tris <= BUDGET, "triangles %d <= %d" % (tris, BUDGET))
        ok(j["materials"][0]["name"] == "plant:" + name, "material name")
        bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
        ok(np.abs(bcf[:3] - np.array(bp.atlas_mean_linear(name))).max() < 2e-3, "baseColorFactor")
        ok(abs(pos[:, 1].min()) < 1e-4, "base at y = 0 (%g)" % pos[:, 1].min())
        ok(uv.min() >= 0 and uv.max() <= 1, "uv range")
        ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
        t = pos[idx.reshape(-1, 3)]
        gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ok((np.linalg.norm(gn, axis=1) > 1e-10).all(), "no degenerate triangles")
        ok(((gn * nrm[idx.reshape(-1, 3)].sum(1)).sum(1) > 0).all(), "normals agree with winding")
        for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
            p = os.path.join(TEX, name + suf)
            ok(os.path.exists(p) and Image.open(p).size == (S, S), "texture " + suf)
        print("%-8s tris %4d  verts %4d  min %s  max %s" % (name, tris, len(pos), pos.min(0).round(2).tolist(), pos.max(0).round(2).tolist()))
        # The far twin: a few flat-coloured triangles, the same size.
        d = open(os.path.join(MODEL_DIR, name + "_far.glb"), "rb").read()
        n = struct.unpack_from("<I", d, 12)[0]
        j = json.loads(d[20:20 + n])
        b = d[20 + n + 8:]
        fp = np.concatenate([acc(p["attributes"]["POSITION"]) for p in j["meshes"][0]["primitives"]])
        ok(len(fp) // 3 <= FAR_BUDGET, "far twin: triangles %d <= %d" % (len(fp) // 3, FAR_BUDGET))
        ok(abs(fp[:, 1].min()) < 1e-4, "far twin: base at y = 0")
        ok(np.abs((fp.max(0) - fp.min(0)) / (pos.max(0) - pos.min(0)) - 1).max() < 0.25, "far twin: size")
        print("%-8s  far %4d tris, %d colours" % ("", len(fp) // 3, len(j["materials"])))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


GROUND = {"chalet": (0.10, 0.17, 0.045), "adobe": (0.42, 0.20, 0.12), "cabin": (0.80, 0.84, 0.90), "cottage": (0.16, 0.10, 0.04),
          "rondavel": (0.36, 0.27, 0.12)}


def atlas_material(mat, atlas):
    import bpy
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")

    def tex(suffix, srgb):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(os.path.join(TEX, atlas + suffix), check_existing=True)
        if not srgb:
            n.image.colorspace_settings.name = "Non-Color"
        return n
    alb = tex("_albedo.jpg", True)
    mul = nt.nodes.new("ShaderNodeMixRGB")
    mul.blend_type = "MULTIPLY"
    mul.inputs[0].default_value = 0.6
    nt.links.new(alb.outputs["Color"], mul.inputs[1])
    nt.links.new(tex("_ao.png", False).outputs["Color"], mul.inputs[2])
    nt.links.new(mul.outputs[0], bsdf.inputs["Base Color"])
    nt.links.new(tex("_rough.jpg", False).outputs["Color"], bsdf.inputs["Roughness"])
    sep, comb, inv = nt.nodes.new("ShaderNodeSeparateColor"), nt.nodes.new("ShaderNodeCombineColor"), nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(tex("_normal.png", False).outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs[0], comb.inputs[0])
    nt.links.new(sep.outputs[1], inv.inputs[1])  # DirectX -> OpenGL green
    nt.links.new(inv.outputs[0], comb.inputs[1])
    nt.links.new(sep.outputs[2], comb.inputs[2])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(comb.outputs[0], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.5
    nt.links.new(tex("_mask.png", False).outputs["Color"], gt.inputs[0])
    clear, cut = nt.nodes.new("ShaderNodeBsdfTransparent"), nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(gt.outputs[0], cut.inputs[0])
    nt.links.new(clear.outputs[0], cut.inputs[1])
    nt.links.new(bsdf.outputs["BSDF"], cut.inputs[2])
    nt.links.new(cut.outputs[0], out.inputs["Surface"])


def stage(res, ground, samples=64, sun=(52, -38)):
    import bpy
    sc = bpy.context.scene
    bpy.ops.mesh.primitive_plane_add(size=600)
    gmat = bpy.data.materials.new("ground")
    gmat.use_nodes = True
    gb = gmat.node_tree.nodes["Principled BSDF"]
    gb.inputs["Base Color"].default_value = (*ground, 1)
    gb.inputs["Roughness"].default_value = 0.95
    bpy.context.object.data.materials.append(gmat)
    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.50, 0.68, 0.98, 1)
    bg.inputs[1].default_value = 1.0
    sc.world = world
    s = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    s.data.energy = 3.0
    s.data.angle = math.radians(2)
    s.rotation_euler = (math.radians(sun[0]), 0, math.radians(sun[1]))
    sc.collection.objects.link(s)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.seed = 1
    sc.cycles.transparent_max_bounces = 16
    try:
        sc.cycles.use_denoising = True
    except Exception:
        pass
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.image_settings.file_format = "PNG"
    return sc


def load_model(name, x=0.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.location.x += x
        for mt in ob.data.materials:
            atlas_material(mt, name)
    bpy.context.view_layer.update()
    return obs


def camera(sc, target, az, el, dist, lens=50):
    import bpy
    from mathutils import Vector
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = lens
    cam.data.clip_end = 2000
    a, e = math.radians(az), math.radians(el)
    t = Vector(target)
    cam.location = t + Vector((math.cos(a) * math.cos(e), math.sin(a) * math.cos(e), math.sin(e))) * dist
    cam.rotation_euler = (t - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam


def render_one(name, suffix="", az=None, el=7, dist=None, res=(960, 720), target=None, lens=50):
    az = (-120 if name == "cottage" else -58) if az is None else az
    if os.environ.get("QUICK"):
        res = (640, 480)
    """The house from the road side: Blender's -Y is the model's +Z (its front)."""
    import bpy
    bp.reset_scene()
    obs = load_model(name)
    sc = stage(res, GROUND[name], samples=24 if os.environ.get("QUICK") else 64)
    from mathutils import Vector
    pts = [o.matrix_world @ Vector(c) for o in obs for c in o.bound_box]
    hi = max(p[2] for p in pts)
    camera(sc, target or (0, 0, hi * 0.45), az, el, dist or 17.0, lens)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(names):
    import bpy
    bp.reset_scene()
    x = 0.0
    for i, name in enumerate(names):
        load_model(name, x=x)
        bpy.ops.mesh.primitive_plane_add(size=1, location=(x, 0, 0.004))  # each on its own ground
        pl = bpy.context.object
        pl.scale = (11.0, 60.0, 1)
        gm = bpy.data.materials.new("g" + name)
        gm.use_nodes = True
        gm.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*GROUND[name], 1)
        gm.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = 0.95
        pl.data.materials.append(gm)
        x += 11.0
    sc = stage((2400, 760), (0.2, 0.2, 0.2), samples=64)
    camera(sc, (x / 2 - 5.5, 0, 2.6), -90 + 9, 5, 28 * len(names), lens=85)
    sc.render.filepath = os.path.join(PREV, "buildings_lineup.png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_far(names):
    """The far twins in a row, as plain as the game draws them."""
    import bpy
    bp.reset_scene()
    for i, name in enumerate(names):
        before = set(bpy.context.scene.objects)
        bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + "_far.glb"))
        for ob in set(bpy.context.scene.objects) - before:
            ob.location.x += 11.0 * i
    sc = stage((1600, 500), (0.2, 0.2, 0.2), samples=32)
    camera(sc, (11.0 * (len(names) - 1) / 2, 0, 2.6), -90 + 9, 5, 28 * len(names), lens=85)
    sc.render.filepath = os.path.join(PREV, "buildings_far.png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "previews", "check")] or ["textures", "models", "previews", "check"]
    names = [a for a in args if a in BUILDINGS] or list(BUILDINGS)
    os.makedirs(TEX, exist_ok=True)
    os.makedirs(PREV, exist_ok=True)
    for name in names:
        paint, build = BUILDINGS[name]
        atl = Atlas(name)
        paint(atl)
        regs = atl.pack()
        if "textures" in steps:
            atl.write()
        if "models" in steps:
            m = build(regs)
            lo = min(v[1] for v in m.verts)
            assert abs(lo) < 1e-6, "%s: lowest point %g" % (name, lo)
            bp.export_model(name, name, m)
            write_far(name, m)
    if "previews" in steps:
        for name in names:
            render_one(name)
        if len(names) == len(BUILDINGS) and not os.environ.get("QUICK"):
            render_lineup(names)
            render_far(names)
    if "check" in steps and not check():
        sys.exit(1)


# (the buildings register themselves below; main() runs at the very end of the file)


# ----------------------------------------------------------------------------------------------
# chalet: an Alpine farmhouse (Valais / Bernese Oberland): the cellar and stable in rendered stone, the
# living floor block-built of larch squared timbers burnt dark by the sun, a low shingle roof with deep
# eaves held down by stones, a balcony with geraniums across the gable front, firewood under the eaves
# ----------------------------------------------------------------------------------------------
CH = dict(hx=3.15, hz=2.65, y1=2.25, y2=4.5, pitch=math.radians(24), over=0.9, l0=-3.4, l1=3.85, thick=0.12)
# (kind, u0, v0, u1, v1) on the elevation: u from the wall's left end, v from the ground
CH_FRONT = [("door", 0.85, 0.10, 1.80, 1.95), ("gwin", 3.55, 1.0, 4.25, 1.72), ("gwin", 4.85, 1.0, 5.55, 1.72),
            ("uwin", 0.98, 3.02, 1.68, 3.92), ("uwin", 2.80, 3.02, 3.50, 3.92), ("uwin", 4.62, 3.02, 5.32, 3.92),
            ("attic", 2.87, 4.9, 3.43, 5.38)]
CH_SIDE = [("gwin", 0.65, 1.05, 1.30, 1.70), ("uwin", 0.95, 3.02, 1.65, 3.92), ("uwin", 3.55, 3.02, 4.25, 3.92)]
LARCH_D, LARCH_L, LARCH_G = rgb(38, 25, 17), rgb(112, 68, 38), rgb(126, 116, 104)
SHUT = 0.34  # a shutter's width


def shutter(L, x0, y0, x1, y1, c, seed):
    D = Layer(L.wm, L.hm, L.ppm, 9100 + seed)
    mt, _ = boards(D, False, 0.085, c * 0.8, c * 1.15, 0.003, tone=0.12, phase=-x0)
    peel = smoothstep(0.9, 1.6, D.noise(0.12, beta=1.4) + 0.6 * smoothstep(y0 + 0.3, y0, D.Y))
    col = mix(mt[0], rgb(120, 110, 98) * (0.8 + 0.2 * D.noise(0.02, beta=1))[..., None], peel)
    m = L.rect(x0, y0, x1, y1, 0.6)
    L.put(m, col, mt[1] + 0.02, 0.7, 1.0)
    for yy in (y0 + 0.16, y1 - 0.16):
        L.put(L.rect(x0, yy - 0.04, x1, yy + 0.04, 0.6), col * 0.88, 0.03)
    L.shade(m * (1 - L.rect(x0 + 0.012, y0 + 0.012, x1 - 0.012, y1 - 0.012, 0.8)), 0.45)


def chalet_wall(L, opens, gable):
    c = CH
    one = np.ones_like(L.hgt)
    st, _ = stonework(L, 0.24, 0.42, [rgb(128, 124, 118), rgb(150, 146, 138), rgb(108, 106, 102), rgb(142, 130, 114), rgb(120, 112, 100)],
                      rgb(170, 162, 148), joint=0.016, r=0.045, bulge=0.018, jh=0.35, jw=0.45, wob=0.012)
    L.mat(one, st)
    # Lime render over the stone, fallen away at the foot and the corners.
    pl = plaster(L, rgb(228, 221, 206), rgb(204, 194, 174), 0.8, 0.004, 0.006)
    keep = 0.45 * L.noise(1.3, beta=2.6) + 0.06 * L.noise(0.25, beta=2.4) + (L.Y - 0.3) * 3.0 + 0.9 * smoothstep(0.0, 0.3, np.minimum(L.X, L.wm - L.X)) - 0.75
    rm = smoothstep(-0.02, 0.02, keep)
    L.put(rm, pl[0], st[1] * 0.04 + 0.014 + pl[1], pl[2])
    L.shade(np.clip(blur(rm, 1.5) - rm, 0, 1) * 2.0, 0.35)
    L.tint(smoothstep(0.2, 1.4, L.noise(0.12, 1.8, 2.6)) * (L.Y < c["y1"]), rgb(132, 120, 100), 0.25)
    L.put(cracks(L, 5, 0.9, 0.004, region=(0, 0.6, L.wm, c["y1"])) * rm, rgb(80, 74, 66), None, None, 0.6)
    # The timber floor: squared larch timbers laid on each other; boards upright in the gable.
    wn = L.noise(1.5)
    grey = np.clip(0.55 * smoothstep(3.3, 2.3, L.Y) + 0.25 * wn + 0.25 * smoothstep(0.5, 1.4, streaks(L, 0.1, 1.2)), 0, 0.85)
    tb, _ = boards(L, True, 0.19, LARCH_D, LARCH_L, 0.007, grey, LARCH_G, 0.22, joint=None, depth=0.012, phase=-c["y1"] % 0.19 + 0.19)
    L.mat(smoothstep(-0.004, 0.004, L.Y - c["y1"]), tb)
    if gable:
        gb, _ = boards(L, False, 0.17, LARCH_D * 1.1, LARCH_L * 1.05, 0.006, np.clip(0.2 + 0.3 * wn, 0, 1), LARCH_G, 0.25, depth=0.008)
        L.mat(smoothstep(-0.004, 0.004, L.Y - (c["y2"] + 0.1)), gb)
        L.shade(L.rect(0, c["y2"] + 0.06, L.wm, c["y2"] + 0.12, 1.0), 0.6)
        roofline = c["y2"] + (c["hx"] - np.abs(L.X - c["hx"])) * math.tan(c["pitch"])
        L.shade(smoothstep(0.75, 0.0, roofline - L.Y), 0.42, 0.5)
        L.shade(smoothstep(0.7, 0.0, c["y1"] - L.Y) * (L.Y < c["y1"]), 0.3, 0.4)  # under the balcony
    else:
        L.shade(smoothstep(0.9, 0.0, c["y2"] - L.Y), 0.42, 0.5)  # under the eaves
    L.col = L.col * (1 + 0.07 * streaks(L, 0.05, 1.0) * (L.Y > c["y1"]))[..., None]
    L.shade(L.rect(0, c["y1"] - 0.03, L.wm, c["y1"] + 0.012, 1.0), 0.5)
    k = 0
    for kind, x0, y0, x1, y1 in opens:
        k += 1
        if kind == "door":
            sur = L.rect(x0 - 0.17, 0, x1 + 0.17, y1 + 0.22, 0.8) * (1 - L.rect(x0, 0, x1, y1, 0.8))
            S_ = Layer(L.wm, L.hm, L.ppm, 77)
            ds, _ = stonework(S_, 0.34, 0.6, [rgb(158, 154, 146), rgb(146, 140, 130)], rgb(120, 114, 104), joint=0.008, r=0.012, bulge=0.006, jh=0.1, jw=0.2, wob=0.002, tone=0.05)
            L.put(sur, ds[0], ds[1] + 0.02, 0.8, 1.0)
            L.shade(np.clip(blur(sur, 2.0) - sur, 0, 1) * 2, 0.3)
            plank_door(L, x0, 0.0, x1, y1, rgb(52, 38, 28), rgb(110, 82, 58), 0.16, grey=0.35, cgrey=LARCH_G, seed=k)
        elif kind == "gwin":
            band = L.rect(x0 - 0.11, y0 - 0.11, x1 + 0.11, y1 + 0.11, 0.8)
            L.put(band, rgb(236, 231, 220) * (1 + 0.03 * L.noise(0.2))[..., None], 0.016 + pl[1], 0.9, 1.0)
            L.tint(smoothstep(0.5, 0.0, y0 - 0.11 - L.Y) * L.rect(x0 - 0.05, 0, x1 + 0.05, y0 - 0.1, 3.0) * (0.5 + 0.5 * streaks(L, 0.04, 1.0).clip(-1, 1)), rgb(110, 100, 86), 0.35)
            window(L, x0, y0, x1, y1, rgb(74, 52, 36), 0.05, 2, 2, 0.022, sky=0.7)
        elif kind == "uwin":
            cas = L.rect(x0 - 0.05, y0 - 0.06, x1 + 0.05, y1 + 0.05, 0.6)
            L.put(cas, rgb(150, 112, 74) * (1 + 0.08 * L.noise(0.02, 0.4, 1.2))[..., None], 0.02, 0.75, 1.0)
            window(L, x0, y0, x1, y1, rgb(228, 222, 208), 0.05, 2, 3, 0.02, curtain=rgb(236, 232, 224), sky=0.9)
            shutter(L, x0 - 0.03 - SHUT, y0, x0 - 0.03, y1, rgb(52, 84, 60), k)
            shutter(L, x1 + 0.03, y0, x1 + 0.03 + SHUT, y1, rgb(52, 84, 60), k + 20)
        elif kind == "attic":
            L.put(L.rect(x0 - 0.05, y0 - 0.05, x1 + 0.05, y1 + 0.05, 0.6), rgb(140, 100, 64), 0.02, 0.75, 1.0)
            window(L, x0, y0, x1, y1, rgb(214, 208, 194), 0.045, 2, 2, 0.02, sky=0.5)
    foot(L, rgb(92, 84, 66), 0.5, 0.55, rgb(70, 86, 48))


def chalet_paint(atl):
    c = CH
    L = Layer(2 * c["hx"], 5.95, 86, 101)
    chalet_wall(L, CH_FRONT, True)
    atl.add("front", L)
    L = Layer(2 * c["hz"], c["y2"] + 0.02, 86, 102)
    chalet_wall(L, CH_SIDE, False)
    atl.add("side", L)
    # The roof: hand-split larch shingles gone silver, moss towards the eaves.
    L = Layer(c["l1"] - c["l0"], (c["hx"] + c["over"]) / math.cos(c["pitch"]) + 0.02, 84, 103)
    L.mat(np.ones_like(L.hgt), tiles(L, 0.135, 0.105, [rgb(124, 114, 102), rgb(100, 92, 82), rgb(142, 134, 122), rgb(82, 74, 66), rgb(112, 98, 82), rgb(132, 126, 118)],
                                     0.014, 0.004, 0.45, 0.12, 0.012))
    L.col = L.col * (1 + 0.10 * L.noise(1.5) + 0.06 * streaks(L, 0.08, 1.5))[..., None]
    moss = smoothstep(0.35, 1.1, L.noise(0.6) + 0.5 * L.noise(0.08, beta=1.4) + 0.9 * smoothstep(1.6, 0.0, L.Y) - 0.2)
    L.tint(moss, rgb(84, 96, 46), 0.6)
    L.hgt = L.hgt + 0.006 * moss
    L.tint(smoothstep(1.2, 2.0, L.noise(0.05, beta=1.0)), rgb(196, 190, 150), 0.5)  # lichen
    L.shade(smoothstep(0.25, 0.0, L.hm - L.Y), 0.15)
    atl.add("roof", L)
    L = Layer(3.6, 2.2, 56, 104)  # the roof from below: boards on rafters
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.2, LARCH_D * 1.3, LARCH_L * 0.95, 0.008, tone=0.2)[0])
    L.shade(np.ones_like(L.hgt), 0.25, 0.35)
    atl.add("soffit", L)
    L = Layer(3.0, 0.6, 96, 105)  # beams, posts, fascias
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.2, LARCH_D * 1.15, LARCH_L, 0.003, np.clip(0.25 + 0.3 * L.noise(0.8), 0, 1), LARCH_G, 0.2, depth=0.003)[0])
    cl = L.lines([((x, y), (x + ln, y + 0.004)) for x, y, ln in zip(L.rng.uniform(0, 3, 14), L.rng.uniform(0, 0.6, 14), L.rng.uniform(0.2, 0.7, 14))], 0.004, 0.4)
    L.shade(cl, 0.6)
    atl.add("wood", L)
    L = Layer(2.0, 0.98, 96, 106)  # floor and bench planks, weathered
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.14, rgb(70, 54, 40), rgb(150, 124, 96), 0.006, 0.45, LARCH_G, 0.25, joint=1.7)[0])
    atl.add("planks", L)
    # The balcony's balustrade: upright boards with a fretwork pattern cut between them.
    L = Layer(3.35, 0.92, 100, 107)
    bw = 3.35 / 24
    mt, _ = boards(L, False, bw, LARCH_D * 1.25, LARCH_L * 1.05, 0.004, np.clip(0.3 + 0.3 * L.noise(0.6), 0, 1), LARCH_G, 0.25)
    L.mat(np.ones_like(L.hgt), mt)
    fx = np.abs(((L.X / bw + 0.5) % 1.0) - 0.5) * bw
    hole = np.zeros_like(L.hgt)
    for yc, ry, rx, shape in ((0.46, 0.10, 0.034, 1), (0.25, 0.04, 0.03, 2), (0.67, 0.04, 0.03, 2)):
        dy = np.abs(L.Y - yc)
        d = (fx / rx + dy / ry) if shape == 1 else np.hypot(fx / rx, dy / ry)
        hole = np.maximum(hole, np.clip((1 - d) * rx * L.ppm + 0.5, 0, 1))
    L.a = 1 - hole
    L.shade(np.clip(blur(hole, 1.2) - hole, 0, 1) * 2, 0.4)
    for y0_, y1_ in ((0.0, 0.07), (0.85, 0.92)):
        L.put(L.rect(-1, y0_, 9, y1_, 0.6), mt[0][::-1] * 0.9, 0.01)
    atl.add("rail", L)
    L = Layer(2.8, 1.5, 84, 108)
    log_ends(L, 0.075, rgb(150, 108, 66), rgb(222, 188, 136), rgb(66, 50, 38), split=0.65)
    atl.add("logends", L)
    L = Layer(1.2, 0.5, 80, 109)
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.11, rgb(62, 46, 34), rgb(176, 138, 96), 0.014, tone=0.5, depth=0.014)[0])
    atl.add("logtop", L)
    L = Layer(0.3, 0.3, 120, 110)
    end_grain(L, rgb(70, 46, 30), rgb(150, 108, 70))
    atl.add("endgrain", L)
    # The corner joints (Gwaett): the timbers of each wall run on past the corner, sawn ends showing.
    L = Layer(0.2, c["y2"] - c["y1"], 88, 111)
    k = np.floor(L.Y / 0.19)
    f = L.Y / 0.19 - k
    d = np.hypot((L.X - 0.1) / 0.1, (f - 0.5) * 2)
    L.put(np.ones_like(L.hgt), mix(LARCH_D * 1.2, LARCH_L * 1.1, np.clip(0.5 + 0.3 * np.sin(d * 16 + k) - 0.2 * d + 0.3 * np.sin(k * 5.1), 0, 1)), 0.0, 0.85)
    L.shade(1 - smoothstep(0.0, 0.08, np.minimum(f, 1 - f)), 0.75)
    L.shade(smoothstep(0.9, 0.0, L.hm - L.Y), 0.35)
    atl.add("gw_end", L)
    L = Layer(0.16, c["y2"] - c["y1"], 88, 112)
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.19, LARCH_D, LARCH_L, 0.007, 0.3, LARCH_G, 0.22, depth=0.012)[0])
    L.shade(smoothstep(0.9, 0.0, L.hm - L.Y), 0.35)
    atl.add("gw_side", L)
    L = Layer(1.9, 0.6, 64, 113)  # the chimney's render, u up the stack: soot at the top
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(214, 206, 190), rgb(184, 174, 156), 0.5, 0.004))
    L.tint(smoothstep(1.0, 1.9, L.X + 0.2 * L.noise(0.3)), rgb(40, 36, 34), 0.75)
    L.tint(smoothstep(0.3, 1.2, L.noise(0.9, 0.06, 1.6)), rgb(110, 100, 86), 0.3)
    atl.add("chimney", L)
    L = Layer(0.9, 0.9, 72, 114)  # granite: the roof's stones, the doorstep, the chimney's cap
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(118, 116, 110), rgb(156, 152, 144), 0.25, 0.006, 0.006))
    L.tint(smoothstep(0.8, 1.6, L.noise(0.12, beta=1.2)), rgb(170, 168, 130), 0.5)
    atl.add("stone", L)
    L = Layer(1.0, 0.3, 64, 115)
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(206, 198, 182), rgb(180, 170, 152), 0.4, 0.004))
    L.shade(np.ones_like(L.hgt), 0.12, 0.3)
    atl.add("reveal", L)
    # Geraniums in the balcony's boxes: a cut-out card of leaves and red heads.
    L = Layer(1.2, 0.34, 128, 116)
    rng = L.rng
    L.a[:] = 0
    L.col[:] = rgb(60, 92, 40)
    for i in range(170):
        x, y, r = rng.uniform(0.03, 1.17), 0.02 + 0.2 * rng.random() ** 1.5, rng.uniform(0.018, 0.04)
        dm = L.discs([(x, y, r)], 1.0)
        g = rgb(46, 78, 30) * rng.uniform(0.7, 1.4)
        L.put(dm, g, 0.01 * r, 0.6)
        L.a = np.maximum(L.a, dm)
    for i in range(60):
        x, y, r = rng.uniform(0.04, 1.16), 0.12 + 0.17 * rng.random(), rng.uniform(0.016, 0.03)
        dm = L.discs([(x, y, r)], 1.0)
        L.put(dm, (rgb(206, 30, 34) if rng.random() < 0.8 else rgb(232, 92, 120)) * rng.uniform(0.75, 1.1), 0.02, 0.5)
        L.a = np.maximum(L.a, dm)
    atl.add("flowers", L)


def chalet_build(R):
    c = CH
    m = Mesh(11)
    hx, hz, y1, y2, tn = c["hx"], c["hz"], c["y1"], c["y2"], math.tan(c["pitch"])
    W, D = 2 * hx, 2 * hz
    walls = [(Wall(m, R["front"], (-hx, 0, hz), (1, 0, 0), (0, 0, 1)), CH_FRONT, True),
             (Wall(m, R["front"], (-hx, 0, -hz), (1, 0, 0), (0, 0, -1)), CH_FRONT, True),
             (Wall(m, R["side"], (hx, 0, hz), (0, 0, -1), (1, 0, 0)), CH_SIDE, False),
             (Wall(m, R["side"], (-hx, 0, hz), (0, 0, -1), (-1, 0, 0)), CH_SIDE, False)]
    for w, opens, gable in walls:
        wd = W if gable else D
        poly = [(0, 0), (wd, 0), (wd, y2), (wd / 2, y2 + hx * tn), (0, y2)] if gable else [(0, 0), (wd, 0), (wd, y2), (0, y2)]
        w.fill(poly, [o[1:] for o in opens])
        for kind, u0, v0, u1, v1 in opens:
            stone = kind in ("door", "gwin")
            w.opening(u0, v0, u1, v1, 0.24 if stone else 0.10, R["reveal"] if stone else R["wood"])
            if kind == "uwin":
                w.ebox(u0 - 0.03 - SHUT, v0, u0 - 0.03, v1, 0.045)
                w.ebox(u1 + 0.03, v0, u1 + 0.03 + SHUT, v1, 0.045)
            if kind == "gwin":
                w.ebox(u0 - 0.11, v0 - 0.11, u1 + 0.11, v0, 0.05, sides="lrt")
    # The corner joints.
    e = 0.16
    for sx in (-1, 1):
        for sz in (-1, 1):
            x0, z0 = sx * hx, sz * hz
            # the front and back walls' timbers run on in x, the side walls' in z
            m.quad(R["gw_side"], (x0, y1, z0), (x0 + sx * e, y1, z0), (x0 + sx * e, y2, z0), (x0, y2, z0), (0, 0, sz), rnd=False)
            m.quad(R["gw_side"], (x0, y1, z0 - sz * 0.19), (x0 + sx * e, y1, z0 - sz * 0.19), (x0 + sx * e, y2, z0 - sz * 0.19), (x0, y2, z0 - sz * 0.19), (0, 0, -sz), rnd=False)
            m.quad(R["gw_end"], (x0 + sx * e, y1, z0), (x0 + sx * e, y1, z0 - sz * 0.19), (x0 + sx * e, y2, z0 - sz * 0.19), (x0 + sx * e, y2, z0), (sx, 0, 0), rnd=False)
            m.quad(R["gw_side"], (x0, y1, z0), (x0, y1, z0 + sz * e), (x0, y2, z0 + sz * e), (x0, y2, z0), (sx, 0, 0), rnd=False)
            m.quad(R["gw_side"], (x0 - sx * 0.19, y1, z0), (x0 - sx * 0.19, y1, z0 + sz * e), (x0 - sx * 0.19, y2, z0 + sz * e), (x0 - sx * 0.19, y2, z0), (-sx, 0, 0), rnd=False)
            m.quad(R["gw_end"], (x0, y1, z0 + sz * e), (x0 - sx * 0.19, y1, z0 + sz * e), (x0 - sx * 0.19, y2, z0 + sz * e), (x0, y2, z0 + sz * e), (0, 0, sz), rnd=False)
    # The roof, its purlins under the gable overhangs, its rafter tails under the eaves.
    under = gable_roof(m, "z", hx, c["over"], y2, c["pitch"], c["l0"], c["l1"], c["thick"], R["roof"], R["soffit"], R["wood"])
    yr = under(0) + c["thick"] / math.cos(c["pitch"])
    m.beam(R["wood"], (0, yr + 0.01, c["l0"] - 0.03), (0, yr + 0.01, c["l1"] + 0.03), 0.34, 0.07)
    for s in (0, -1.6, 1.6, -hx + 0.08, hx - 0.08):
        y = under(s) - 0.12
        m.beam(R["wood"], (s, y, hz - 0.02), (s, y, c["l1"] - 0.07), 0.16, 0.22, end=R["endgrain"], caps=(False, True))
        m.beam(R["wood"], (s, y, -hz + 0.02), (s, y, c["l0"] + 0.07), 0.16, 0.22, end=R["endgrain"], caps=(False, True))
    nrm = lambda s: V(s * math.sin(c["pitch"]), math.cos(c["pitch"]), 0)  # noqa: E731
    for s in (-1, 1):
        for z in np.linspace(c["l0"] + 0.45, c["l1"] - 0.5, 7):
            a = V(s * (hx - 0.02), under(hx - 0.02) - 0.07, z)
            b = V(s * (hx + c["over"] - 0.04), under(hx + c["over"] - 0.04) - 0.07, z)
            m.beam(R["wood"], a, b, 0.09, 0.13, up=nrm(s), end=R["endgrain"], caps=(False, True))
    # Stones on poles to hold the shingles down in the Foehn.
    top = lambda s: under(s) + c["thick"] / math.cos(c["pitch"])  # noqa: E731
    for s in (-2.75, -1.25, 1.25, 2.75):
        sg = 1 if s > 0 else -1
        m.beam(R["wood"], (s, top(s) + 0.035, c["l0"] + 0.25), (s, top(s) + 0.035, c["l1"] - 0.25), 0.08, 0.07, up=nrm(sg), caps=(True, True))
        for z in np.linspace(c["l0"] + 0.9, c["l1"] - 1.0, 3) + m.rng.uniform(-0.5, 0.5, 3):
            sz_ = m.rng.uniform(0.22, 0.36)
            ctr = V(s + sg * 0.13, top(s + sg * 0.13) + 0.07, z)
            dr = unit(V(m.rng.uniform(-0.3, 0.3) * sg, -abs(m.rng.uniform(0, 0.1)), 1))
            m.beam(R["stone"], ctr - dr * sz_ / 2, ctr + dr * sz_ / 2, m.rng.uniform(0.18, 0.28), m.rng.uniform(0.12, 0.18), up=nrm(sg))
    # The balcony across the front.
    bz, by = 3.58, y1 + 0.08
    m.box(R["planks"], (-3.42, y1 - 0.02, hz), (3.42, by, bz + 0.04), "x")
    for x in (-3.0, -1.5, 0.0, 1.5, 3.0):
        m.beam(R["wood"], (x, y1 - 0.10, hz), (x, y1 - 0.10, bz + 0.08), 0.12, 0.16, end=R["endgrain"], caps=(False, True))
    rail = R["rail"]
    ny = [(0, 0, 1)] * 4
    m.poly([(-3.35, by, bz), (0, by, bz), (0, by + 0.92, bz), (-3.35, by + 0.92, bz)], [rail.uv(0, 0), rail.uv(3.35, 0), rail.uv(3.35, 0.92), rail.uv(0, 0.92)], (0, 0, 1), ny)
    m.poly([(0, by, bz), (3.35, by, bz), (3.35, by + 0.92, bz), (0, by + 0.92, bz)], [rail.uv(3.35, 0), rail.uv(0, 0), rail.uv(0, 0.92), rail.uv(3.35, 0.92)], (0, 0, 1), ny)
    for sx in (-1, 1):
        ln = bz - hz
        m.poly([(sx * 3.37, by, hz), (sx * 3.37, by, bz), (sx * 3.37, by + 0.92, bz), (sx * 3.37, by + 0.92, hz)],
               [rail.uv(1.0, 0), rail.uv(1.0 + ln, 0), rail.uv(1.0 + ln, 0.92), rail.uv(1.0, 0.92)], (sx, 0, 0))
        m.beam(R["wood"], (sx * 3.37, by + 0.95, hz), (sx * 3.37, by + 0.95, bz + 0.05), 0.09, 0.07, caps=(False, False))
    m.beam(R["wood"], (-3.44, by + 0.95, bz), (3.44, by + 0.95, bz), 0.10, 0.07, up=(0, 1, 0))
    for x in (-3.37, -1.14, 1.14, 3.37):
        m.beam(R["wood"], (x, by, bz), (x, under(x) - 0.01, bz), 0.11, 0.11, up=(0, 0, 1), caps=(False, False))
    fl = R["flowers"]
    for x in (-2.25, 0.0, 2.25):
        m.box(R["planks"], (x - 0.56, by + 0.76, bz + 0.07), (x + 0.56, by + 0.93, bz + 0.25), "x")
        for z, lean in ((bz + 0.10, -0.05), (bz + 0.22, 0.10)):
            n = [unit((0, 0.75, 0.66))] * 4
            m.poly([(x - 0.6, by + 0.90, z), (x + 0.6, by + 0.90, z), (x + 0.6, by + 1.22, z + lean), (x - 0.6, by + 1.22, z + lean)],
                   [fl.uv(0, 0.0), fl.uv(1.2, 0.0), fl.uv(1.2, 0.34), fl.uv(0, 0.34)] if lean < 0 else [fl.uv(1.2, 0.0), fl.uv(0, 0.0), fl.uv(0, 0.34), fl.uv(1.2, 0.34)],
                   (0, 0, 1), n)
    # The chimney: a rendered stack under a stone slab on four piers.
    m.box(R["chimney"], (-1.95, 5.0, -1.3), (-1.37, 6.72, -0.72), "y", skip="-y+y", rnd=False)
    m.box(R["stone"], (-1.86, 6.72, -1.21), (-1.46, 6.86, -0.81), "y", skip="-y+y")
    m.box(R["stone"], (-2.04, 6.86, -1.39), (-1.28, 6.94, -0.63), "x")
    # Firewood stacked against the wall under the eaves.
    le = R["logends"]
    m.quad(le, (3.68, 0, 0.9), (3.68, 0, -1.9), (3.68, 1.3, -1.9), (3.68, 1.3, 0.9), (1, 0, 0), rnd=False, u0=0, v0=0)
    m.quad(R["logtop"], (hx, 1.3, 0.9), (hx, 1.3, -1.9), (3.68, 1.3, -1.9), (3.68, 1.3, 0.9), (0, 1, 0))
    for z, o in ((0.9, 1), (-1.9, -1)):
        m.quad(R["logtop"], (hx, 0, z), (3.68, 0, z), (3.68, 1.3, z), (hx, 1.3, z), (0, 0, o))
    m.quad(le, (3.62, 1.3, -0.5), (3.62, 1.3, -1.9), (3.62, 1.5, -1.9), (3.62, 1.5, -0.5), (1, 0, 0), rnd=False, u0=0.0, v0=1.3)
    m.quad(R["logtop"], (hx, 1.5, -0.5), (hx, 1.5, -1.9), (3.62, 1.5, -1.9), (3.62, 1.5, -0.5), (0, 1, 0))
    for z, o in ((-0.5, 1), (-1.9, -1)):
        m.quad(R["logtop"], (hx, 1.3, z), (3.62, 1.3, z), (3.62, 1.5, z), (hx, 1.5, z), (0, 0, o))
    for z in (0.95, -1.95):
        m.beam(R["wood"], (3.62, 0, z), (3.62, 1.62, z), 0.07, 0.07, up=(0, 0, 1), caps=(False, True))
    # The doorstep, and a bench in the sun by the door.
    m.box(R["stone"], (-2.55, 0, hz), (-1.1, 0.14, hz + 0.45), "x", skip="-y-z")
    m.box(R["planks"], (1.85, 0.42, hz + 0.06), (3.0, 0.47, hz + 0.40), "x")
    for x in (1.97, 2.88):
        m.box(R["wood"], (x - 0.03, 0, hz + 0.08), (x + 0.03, 0.42, hz + 0.38), "y", skip="+y-y")
    return m


BUILDINGS["chalet"] = (chalet_paint, chalet_build)

# ----------------------------------------------------------------------------------------------
# cabin: a log cabin in the snow: round logs saddle-notched at the corners (each wall's logs run on
# past the corner, half a log out of step with the other wall's), chinked with lime; boards and battens
# in the gables; a steep roof under a foot of snow run out over a porch on log posts; a fieldstone
# chimney up the back gable; firewood under the eaves
# ----------------------------------------------------------------------------------------------
CB = dict(hx=3.05, z0=-2.45, z1=1.75, y2=2.4, pitch=math.radians(40), over=0.55, l0=-2.95, l1=3.25, thick=0.10, lp=0.3, ld=0.07, ext=0.28, th=0.2)
CB_FRONT = [("win", 0.85, 0.95, 1.85, 1.85), ("door", 2.6, 0.15, 3.5, 2.05), ("win", 4.25, 0.95, 5.25, 1.85), ("attic", 2.75, 3.0, 3.35, 3.55)]
CB_BACK = [("win", 4.55, 0.95, 5.35, 1.85)]
CB_SIDE = [("win", 0.6, 0.95, 1.7, 1.85)]
PINE_D, PINE_L, PINE_G = rgb(72, 47, 28), rgb(164, 114, 66), rgb(138, 130, 120)
SNOW = rgb(240, 244, 250)


def cabin_wall(L, W, opens, gable, phase, drift, porch=False):
    c = CB
    one = np.ones_like(L.hgt)
    X = L.X - c["ext"]
    T = (L.Y - phase) / c["lp"]
    k = np.floor(T).astype(int)
    f = T - k
    k = k - int(k.min())
    tn = L.rng.normal(0, 1, int(k.max()) + 2).astype(np.float32)[k]
    g1, g2 = L.noise(1.4, 0.014, 1.5), L.noise(1.4, 0.014, 1.5)
    grain, fine = np.where(k % 2 == 0, g1, g2), L.noise(0.4, 0.004, 1.0)
    t = np.clip(0.5 + 0.2 * tn + 0.2 * grain + 0.08 * fine, 0, 1)
    col = mix(PINE_D, PINE_L, t)
    grey = np.clip(0.2 + 0.3 * L.noise(1.5) + 0.4 * smoothstep(0.5, 0.95, f), 0, 0.9)  # each log silvered on top
    col = mix(col, PINE_G[None, None, :] * (0.7 + 0.6 * t)[..., None], grey)
    col = col * (0.70 + 0.36 * np.sin(np.pi * f) ** 0.7)[..., None]
    ck = smoothstep(1.5, 1.9, L.noise(0.7, 0.007, 1.2)) * (f > 0.15) * (f < 0.85)  # drying checks along the logs
    col = col * (1 - 0.7 * ck)[..., None]
    d = np.minimum(f, 1 - f) * c["lp"]
    ch = 1 - smoothstep(0.012, 0.024, d)
    col = mix(col, rgb(172, 164, 150) * (1 + 0.06 * L.noise(0.05, beta=1.2))[..., None], ch * 0.9)
    col = col * (1 - 0.6 * (1 - smoothstep(0.0, 0.006, d)))[..., None]
    L.put(one, col, 0.0015 * grain - 0.005 * ck - 0.004 * ch, 0.85, 0.5 + 0.5 * smoothstep(0.0, 0.09, d))
    rng = L.rng
    for _ in range(int(L.wm * 4)):
        kx, ky, kr = rng.uniform(0, L.wm), rng.uniform(0, c["y2"]), rng.uniform(0.014, 0.03)
        L.put(L.discs([(kx, ky, kr)], 1.5), rgb(50, 32, 20), -0.002, 0.8)
    ends = np.maximum(smoothstep(0.02, -0.06, X + c["ext"] - 0.06), smoothstep(0.02, -0.06, W + c["ext"] - 0.06 - X))
    L.shade(ends, 0.25, 0.0)
    if gable:
        gb, gap = boards(L, False, 0.24, rgb(52, 36, 24), rgb(112, 78, 48), 0.004, np.clip(0.2 + 0.3 * L.noise(1.0), 0, 1), PINE_G, 0.25, phase=c["ext"] - 0.0)
        gm = smoothstep(-0.004, 0.004, L.Y - c["y2"])
        L.mat(gm, gb)
        bat = blur((gap > 0.3).astype(np.float32), 1.8) > 0.12  # a batten over each joint
        L.put(bat * gm, gb[0] * 1.12 + 0.02, 0.016, 0.8)
        L.shade(np.clip(blur(bat.astype(np.float32), 1.5) - bat, 0, 1) * gm * 2, 0.35)
        L.put(L.rect(0, c["y2"] - 0.03, 99, c["y2"] + 0.13, 0.6), mix(PINE_D, PINE_L, np.clip(0.45 + 0.25 * g1, 0, 1)), 0.02, 0.8, 1.0)
        L.shade(L.rect(0, c["y2"] - 0.06, 99, c["y2"] - 0.03, 1.0), 0.5)
        roofline = c["y2"] + (c["hx"] - np.abs(X - c["hx"])) * math.tan(c["pitch"])
        L.shade(smoothstep(0.6 if not porch else 1.6, 0.0, roofline - L.Y), 0.4, 0.5)
        if porch:
            L.shade(one, 0.12, 0.3)
    else:
        L.shade(smoothstep(0.7, 0.0, c["y2"] - L.Y), 0.42, 0.5)
    for i, (kind, x0, y0, x1, y1) in enumerate(opens):
        x0, x1 = x0 + c["ext"], x1 + c["ext"]
        cw = 0.09
        cas = L.rect(x0 - cw, y0 - cw, x1 + cw, y1 + cw, 0.6)
        L.put(cas, mix(rgb(60, 40, 26), rgb(120, 84, 54), np.clip(0.5 + 0.3 * L.noise(0.03, 0.5, 1.4), 0, 1)), 0.0, 0.8, 1.0)
        L.shade(cas * (1 - L.rect(x0 - cw + 0.012, y0 - cw + 0.012, x1 + cw - 0.012, y1 + cw - 0.012, 0.8)), 0.4)
        if kind == "door":
            plank_door(L, x0, y0, x1, y1, rgb(64, 42, 28), rgb(128, 88, 54), 0.15, ledges=True, grey=0.2, cgrey=PINE_G, seed=30 + i)
        else:
            window(L, x0, y0, x1, y1, rgb(128, 40, 34), 0.055, 2, 2 if kind == "win" else 1, 0.024, curtain=rgb(214, 190, 150) if kind == "win" else None, sky=0.8, warm=0.18)
    if drift:
        n = 0.6 * L.noise(0.8, beta=2.2) + 0.15 * L.noise(0.15, beta=2.0)
        sm = smoothstep(drift * (1.15 + 0.5 * n), drift * (0.85 + 0.5 * n), L.Y)
        sn = snow(L, 0.5)
        L.put(sm, sn[0], 0.04 + sn[1], sn[2], 1.0)
        L.tint(smoothstep(drift * 2.2, drift, L.Y) * smoothstep(0.2, 1.0, L.noise(0.3, beta=1.6)) * (1 - sm), SNOW, 0.5)  # snow blown into the grain


def cabin_paint(atl):
    c = CB
    W, D, e = 2 * c["hx"], c["z1"] - c["z0"], c["ext"]
    gh = c["y2"] + c["hx"] * math.tan(c["pitch"]) + 0.03
    L = Layer(W + 2 * e, gh, 74, 201)
    cabin_wall(L, W, CB_FRONT, True, 0.0, 0.24, porch=True)
    atl.add("front", L)
    L = Layer(W + 2 * e, gh, 74, 202)
    cabin_wall(L, W, CB_BACK, True, 0.0, 0.38)
    atl.add("back", L)
    L = Layer(D + 2 * e, c["y2"] + 0.02, 96, 203)
    cabin_wall(L, D, CB_SIDE, False, c["lp"] / 2, 0.36)
    atl.add("side", L)
    L = Layer(3.2, 2.4, 64, 204)
    L.mat(np.ones_like(L.hgt), snow(L, 1.0))
    atl.add("snow", L)
    L = Layer(3.0, 0.45, 96, 205)  # icicles under the eaves: a cut-out
    L.a[:] = 0
    L.col[:] = rgb(214, 228, 240)
    x = 0.02
    while x < 2.98:
        ln, wd = L.rng.uniform(0.08, 0.42) * (0.4 + 0.6 * L.rng.random()), L.rng.uniform(0.012, 0.028)
        hw = wd * np.clip(1 - (L.hm - L.Y) / ln, 0, 1) ** 0.8
        cov = np.clip((hw - np.abs(L.X - x)) * L.ppm + 0.5, 0, 1) * (L.hm - L.Y < ln)
        L.put(cov, rgb(206, 222, 238) * (1 + 0.1 * np.cos((L.X - x) / wd * 1.5))[..., None], 0.01 * np.cos(np.clip((L.X - x) / wd, -1, 1) * 1.5), 0.25)
        L.a = np.maximum(L.a, cov)
        x += L.rng.uniform(0.03, 0.14)
    top = L.rect(-1, L.hm - 0.035, 9, L.hm + 1, 1.0)
    L.put(top, rgb(236, 242, 250), 0.01, 0.5)
    L.a = np.maximum(L.a, top)
    atl.add("icicles", L)
    L = Layer(2.4, 1.6, 56, 206)
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.2, PINE_D * 0.9, PINE_L * 0.8, 0.008, tone=0.2)[0])
    L.shade(np.ones_like(L.hgt), 0.2, 0.35)
    atl.add("soffit", L)
    L = Layer(3.0, 0.64, 88, 207)  # peeled logs: posts, purlins, rails, the fascia
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.32, PINE_D * 1.1, PINE_L, 0.002, np.clip(0.3 + 0.3 * L.noise(0.8), 0, 1), PINE_G, 0.15, depth=0.002, cup=0.0)[0])
    L.shade(smoothstep(1.5, 1.9, L.noise(0.6, 0.006, 1.2)), 0.6)
    for _ in range(18):
        L.put(L.discs([(L.rng.uniform(0, 3), L.rng.uniform(0, 0.64), L.rng.uniform(0.012, 0.026))], 1.5), rgb(52, 34, 22), -0.002, 0.8)
    atl.add("wood", L)
    L = Layer(0.32, 0.32, 120, 208)
    end_grain(L, rgb(74, 52, 34), rgb(146, 110, 74), 12)
    atl.add("endgrain", L)
    L = Layer(2.0, 1.0, 80, 209)  # the porch's deck: trodden boards, snow in the corners
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.16, rgb(64, 48, 36), rgb(140, 112, 84), 0.007, 0.5, PINE_G, 0.25, joint=1.9)[0])
    L.tint(smoothstep(0.6, 1.5, L.noise(0.4, beta=1.8)), SNOW, 0.55)
    atl.add("planks", L)
    L = Layer(2.0, 1.2, 84, 210)
    log_ends(L, 0.075, rgb(150, 108, 66), rgb(226, 192, 140), rgb(72, 54, 42), split=0.5)
    L.tint(smoothstep(0.5, 1.4, L.noise(0.2, beta=1.5)) * smoothstep(0.7, 1.2, L.Y), SNOW, 0.6)
    atl.add("logends", L)
    L = Layer(1.2, 0.5, 72, 211)
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.11, rgb(62, 46, 34), rgb(176, 138, 96), 0.014, tone=0.5, depth=0.014)[0])
    atl.add("logtop", L)
    L = Layer(1.32, 3.1, 78, 212)  # the chimney: rounded fieldstone in lime
    st, sm = stonework(L, 0.2, 0.26, [rgb(124, 118, 110), rgb(150, 140, 126), rgb(98, 96, 96), rgb(138, 120, 100), rgb(112, 104, 92), rgb(160, 154, 146)],
                       rgb(150, 142, 128), joint=0.02, r=0.07, bulge=0.022, jh=0.4, jw=0.45, wob=0.014, tone=0.14)
    L.mat(np.ones_like(L.hgt), st)
    L.ao = 0.55 + 0.45 * sm
    L.tint(smoothstep(2.2, 3.1, L.Y + 0.2 * L.noise(0.3)), rgb(36, 33, 32), 0.6)  # soot
    L.tint(smoothstep(0.5, 1.2, L.noise(0.25, beta=1.6)) * sm * smoothstep(0.3, 0.9, L.noise(0.02, beta=0.8) + 0.5), SNOW, 0.5)  # snow caught on the stones
    n = 0.6 * L.noise(0.8, beta=2.2)
    L.put(smoothstep(0.42 * (1.15 + 0.5 * n), 0.42 * (0.85 + 0.5 * n), L.Y), SNOW, 0.04, 0.6, 1.0)
    atl.add("chimney", L)


def log_cap(m, w, u, v0, v1, th, end, out):
    """The sawn ends of a log wall's courses, where it runs on past the corner."""
    p, d, ph = w.ridge
    k = math.floor((v0 - ph) / p)
    while ph + k * p < v1 - 1e-6:
        a = ph + k * p
        hexa = [(0, a), (d, a + p / 2), (0, a + p), (-th, a + p), (-th - d, a + p / 2), (-th, a)]
        cpd = clip_convex(hexa, [(-9, v0), (9, v0), (9, v1), (-9, v1)])
        if len(cpd) >= 3:
            m.poly([w.P(u, q[1], q[0]) for q in cpd], [end.uv((q[0] + th + d) / (th + 2 * d) * end.wm, (q[1] - a) / p * end.hm) for q in cpd], out)
        k += 1


def snow_slab(m, reg, axis, half, y_eave, pitch, l0, l1, h, b):
    """Snow lying on a pitched roof (half: from the ridge to the eave's edge; y_eave: the roof's top
    there): a slab with its edges rounded off."""
    P = (lambda s, y, l: V(s, y, l)) if axis == "z" else (lambda s, y, l: V(l, y, -s))
    cs, sn = math.cos(pitch), math.sin(pitch)
    T = half / cs
    for s in (1, -1):
        base = lambda t, l: P(s * (half - t * cs), y_eave + t * sn, l)  # noqa: E731
        n = P(s * sn, cs, 0)
        top = lambda t, l: base(t, l) + n * h  # noqa: E731
        Tr = T + h * math.tan(pitch)
        ne, n0, n1 = unit(P(s, 0.25, 0)), unit(P(0, 0.25, -1)), unit(P(0, 0.25, 1))
        m.quad(reg, top(b, l0 + b), top(b, l1 - b), top(Tr, l1 - b), top(Tr, l0 + b), n, nrm=None)
        m.quad(reg, base(0, l0), base(0, l1), top(b, l1 - b), top(b, l0 + b), n + ne, nrm=[ne, ne, n, n])
        m.quad(reg, base(0, l0), top(b, l0 + b), top(Tr, l0 + b), base(T, l0), n0, nrm=[n0, n, n, n0])
        m.quad(reg, base(0, l1), top(b, l1 - b), top(Tr, l1 - b), base(T, l1), n1, nrm=[n1, n, n, n1])


def cabin_build(R):
    c = CB
    m = Mesh(21)
    hx, z0, z1, y2, tn, e, lp, ld, th = c["hx"], c["z0"], c["z1"], c["y2"], math.tan(c["pitch"]), c["ext"], c["lp"], c["ld"], c["th"]
    W, D = 2 * hx, z1 - z0
    for reg, o, ud, nd, wd, opens, gable, ph in ((R["front"], (-hx, 0, z1), (1, 0, 0), (0, 0, 1), W, CB_FRONT, True, 0.0),
                                                 (R["back"], (hx, 0, z0), (-1, 0, 0), (0, 0, -1), W, CB_BACK, True, 0.0),
                                                 (R["side"], (hx, 0, z1), (0, 0, -1), (1, 0, 0), D, CB_SIDE, False, lp / 2),
                                                 (R["side"], (-hx, 0, z1), (0, 0, -1), (-1, 0, 0), D, CB_SIDE, False, lp / 2)):
        logs = Wall(m, reg, o, ud, nd, uoff=e, ridge=(lp, ld, ph))
        flat = Wall(m, reg, o, ud, nd, uoff=e)
        logs.fill([(-e, 0), (wd + e, 0), (wd + e, y2), (-e, y2)], [q[1:] for q in opens if q[0] != "attic"])
        for kind, u0, v0, u1, v1 in opens:
            flat.opening(u0, v0, u1, v1, 0.04, R["wood"], casing=(0.09, 0.09))
        if gable:
            flat.fill([(0, y2), (wd, y2), (wd / 2, y2 + hx * tn)], [q[1:] for q in opens if q[0] == "attic"])
            flat.ebox(0, y2 - 0.03, wd, y2 + 0.13, 0.085, sides="b")
        back = Wall(m, reg, V(*o) - unit(nd) * th, ud, -V(*nd), uoff=e, ridge=(lp, ld, ph))
        for ua, ub in ((-e, 0.0), (wd, wd + e)):
            back.fill([(ua, 0), (ub, 0), (ub, y2), (ua, y2)])
        log_cap(m, logs, -e, 0, y2, th, R["endgrain"], -unit(ud))
        log_cap(m, logs, wd + e, 0, y2, th, R["endgrain"], unit(ud))
    # The roof: boards on log purlins, and the snow on it.
    cs = math.cos(c["pitch"])
    under = gable_roof(m, "z", hx, c["over"], y2, c["pitch"], c["l0"], c["l1"], c["thick"], None, R["soffit"], R["wood"])
    y_e = y2 - c["over"] * tn + c["thick"] / cs
    snow_slab(m, R["snow"], "z", hx + c["over"] + 0.05, y_e - 0.05 * tn, c["pitch"], c["l0"] - 0.05, c["l1"] + 0.05, 0.27, 0.16)
    ic = R["icicles"]
    for s in (-1, 1):
        x = s * (hx + c["over"] + 0.03)
        for (za, zb), (ua, ub) in (((c["l0"] + 0.1, 0.1), (0, 3.0)), ((0.1, c["l1"] - 0.1), (3.0, 0.0))):
            m.poly([(x, y_e - 0.43, za), (x, y_e - 0.43, zb), (x, y_e + 0.02, zb), (x, y_e + 0.02, za)],
                   [ic.uv(ua, 0), ic.uv(ub, 0), ic.uv(ub, 0.45), ic.uv(ua, 0.45)], (s, 0, 0))
    for s in (0, -1.55, 1.55, -hx + 0.02, hx - 0.02):
        y = under(s) - 0.1
        m.cyl(R["wood"], (s, y, z0 - 0.45), (s, y, c["l1"] - 0.06), 0.1, 0.1, 6, end=R["endgrain"], wrap=0.5)
    yp = under(hx - 0.02) - 0.1
    zp = c["l1"] - 0.3
    m.cyl(R["wood"], (-hx - 0.3, yp - 0.19, zp), (hx + 0.3, yp - 0.19, zp), 0.095, 0.095, 6, end=R["endgrain"], wrap=0.5)
    for x in (-hx + 0.1, hx - 0.1):
        m.cyl(R["wood"], (x, 0.15, zp), (x, yp - 0.28, zp), 0.095, 0.085, 6, caps=(False, False), wrap=0.5)
        for y in (0.62, 1.02):
            m.cyl(R["wood"], (x, y, z1), (x, y, zp), 0.045, 0.045, 5, caps=(False, False), wrap=0.3)
    # The porch's deck and its step.
    m.box(R["planks"], (-hx - 0.1, 0, z1), (hx + 0.1, 0.15, c["l1"] - 0.1), "x", skip="-y-z")
    m.box(R["planks"], (-0.8, 0, c["l1"] - 0.1), (0.8, 0.08, c["l1"] + 0.22), "x", skip="-y-z")
    # The chimney: built outside the back gable, through the roof's overhang.
    ch = R["chimney"]
    zb = z0 - ld
    m.box(ch, (-0.66, 0, zb - 0.55), (0.66, 2.7, zb + 0.05), None, skip="-y+z", rnd=False)
    m.box(ch, (-0.42, 2.7, zb - 0.47), (0.42, 5.72, zb + 0.05), None, skip="-y", rnd=False)
    m.box(R["snow"], (-0.47, 5.72, zb - 0.52), (0.47, 5.84, zb + 0.10), "x", skip="-y")
    m.box(R["snow"], (-0.68, 2.7, zb - 0.57), (-0.40, 2.8, zb + 0.0), "z", skip="-y")
    m.box(R["snow"], (0.40, 2.7, zb - 0.57), (0.68, 2.8, zb + 0.0), "z", skip="-y")
    # Firewood under the eaves, snow on it.
    x0, x1 = hx + ld + 0.02, hx + ld + 0.5
    le = R["logends"]
    m.quad(le, (x1, 0, -0.3), (x1, 0, -2.3), (x1, 1.15, -2.3), (x1, 1.15, -0.3), (1, 0, 0), rnd=False, u0=0, v0=0)
    for z, o in ((-0.3, 1), (-2.3, -1)):
        m.quad(R["logtop"], (x0, 0, z), (x1, 0, z), (x1, 1.15, z), (x0, 1.15, z), (0, 0, o))
    m.box(R["snow"], (x0 - 0.02, 1.15, -2.35), (x1 + 0.05, 1.26, -0.25), "z", skip="-y")
    for z in (-0.25, -2.35):
        m.beam(R["wood"], (x1 - 0.04, 0, z), (x1 - 0.04, 1.4, z), 0.07, 0.07, up=(0, 0, 1), caps=(False, True))
    return m


BUILDINGS["cabin"] = (cabin_paint, cabin_build)


# ----------------------------------------------------------------------------------------------
# cottage: an English woodland cottage: coursed rubble sandstone with dressed quoins, lintels and
# sills, a steep slate roof with a stone ridge, a brick chimney stack on the gable, white casements,
# a boarded door under a slated hood, iron gutters, and a creeper turned red up one corner
# ----------------------------------------------------------------------------------------------
CT = dict(hx=2.8, hz=2.2, y2=2.9, pitch=math.radians(48), over=0.24, verge=0.14, thick=0.07)
CT_FRONT = [("win", 0.62, 0.95, 1.62, 2.0), ("door", 2.36, 0.13, 3.24, 2.08), ("win", 3.98, 0.95, 4.98, 2.0)]
CT_BACK = [("win", 0.9, 0.95, 1.9, 2.0), ("win", 3.7, 0.95, 4.7, 2.0)]
CT_GABLE = [("win", 0.6, 0.95, 1.5, 2.0), ("win", 2.55, 3.2, 3.15, 4.05)]
DRESSED = rgb(178, 166, 142)


def cottage_wall(L, W, opens, gable):
    c = CT
    one = np.ones_like(L.hgt)
    st, sm = stonework(L, 0.17, 0.33, [rgb(150, 134, 108), rgb(132, 118, 96), rgb(168, 150, 120), rgb(118, 108, 94), rgb(142, 120, 92), rgb(156, 146, 128)],
                       rgb(174, 164, 144), joint=0.013, r=0.03, bulge=0.016, jh=0.4, jw=0.5, wob=0.01, tone=0.1)
    L.mat(one, st)
    L.ao = 0.6 + 0.4 * sm
    # Dressed quoins up the corners, long and short.
    k = np.floor(L.Y / 0.3)
    f = L.Y / 0.3 - k
    ql = np.where(k % 2 == 0, 0.47, 0.27)
    qm = np.maximum(smoothstep(0.004, -0.004, L.X - ql), smoothstep(0.004, -0.004, W - ql - L.X)) * (L.Y < c["y2"] - 0.02)
    qc = DRESSED * (1 + 0.05 * np.sin(k * 7.3) + 0.04 * L.noise(0.15) + 0.03 * L.noise(0.01, beta=0.8))[..., None]
    L.put(qm, qc, 0.022 + 0.002 * L.noise(0.03, beta=1.2), 0.8, 1.0)
    L.shade(qm * (1 - smoothstep(0.0, 0.012, np.minimum(f, 1 - f) * 0.3)), 0.4)
    L.shade(np.clip(blur(qm, 1.5) - qm, 0, 1) * 2, 0.35)
    # Weather: damp and soot in broad stains, runs below the eaves.
    L.col = L.col * (1 + 0.08 * L.noise(1.6) + 0.05 * streaks(L, 0.07, 1.4))[..., None]
    L.tint(smoothstep(0.4, 1.4, L.noise(1.2, beta=2.2)), rgb(96, 90, 80), 0.3)
    if gable:
        roofline = c["y2"] + (c["hz"] - np.abs(L.X - c["hz"])) * math.tan(c["pitch"])
        L.shade(smoothstep(0.35, 0.0, roofline - L.Y), 0.4, 0.5)
    else:
        L.shade(smoothstep(0.45, 0.0, c["y2"] - L.Y), 0.45, 0.5)
    for i, (kind, x0, y0, x1, y1) in enumerate(opens):
        lin = L.rect(x0 - 0.16, y1, x1 + 0.16, y1 + 0.2, 0.6)
        L.put(lin, DRESSED * (1 + 0.05 * L.noise(0.3) + 0.03 * L.noise(0.01, beta=0.8))[..., None], 0.02, 0.8, 1.0)
        L.shade(np.clip(blur(lin, 1.5) - lin, 0, 1) * 2, 0.3)
        L.tint(L.rect(x0 - 0.1, y1 + 0.2, x1 + 0.1, y1 + 0.6, 6.0) * 0.0, rgb(0, 0, 0), 0.0)
        if kind == "win":
            sill = L.rect(x0 - 0.09, y0 - 0.1, x1 + 0.09, y0, 0.6)
            L.put(sill, DRESSED * 1.04 * (1 + 0.04 * L.noise(0.2))[..., None], 0.03, 0.8, 1.0)
            run = L.rect(x0 - 0.12, y0 - 0.9, x1 + 0.12, y0 - 0.1, 4.0) * smoothstep(-0.2, 0.9, streaks(L, 0.05, 0.9)) * smoothstep(y0 - 0.95, y0 - 0.1, L.Y)
            L.tint(run, rgb(84, 80, 70), 0.4)  # the sill's drip down the wall
            window(L, x0, y0, x1, y1, rgb(232, 228, 216), 0.055, 2, 3, 0.022, curtain=rgb(222, 214, 196), sky=0.9)
        else:
            plank_door(L, x0, y0 - 0.2, x1, y1, rgb(50, 74, 62), rgb(92, 122, 102), 0.15, seed=40 + i)
            L.put(L.rect(x0, y0 - 0.2, x1, y0, 0.6), rgb(120, 112, 98), 0.0, 0.85)
    foot(L, rgb(84, 74, 54), 0.55, 0.5, rgb(74, 88, 46))
    lf = L.discs([(L.rng.uniform(0, W), 0.25 * L.rng.random() ** 2.5, L.rng.uniform(0.012, 0.03)) for _ in range(int(W * 60))], 1.0)
    L.put(lf * (0.5 + 0.5 * (L.noise(0.02, beta=0.6) > 0)), mix(rgb(176, 96, 30), rgb(120, 62, 24), np.clip(0.5 + 0.5 * L.noise(0.05, beta=1.0), 0, 1)), 0.004, 0.8)  # blown leaves


def cottage_paint(atl):
    c = CT
    W, D = 2 * c["hx"], 2 * c["hz"]
    L = Layer(W, c["y2"] + 0.03, 90, 301)
    cottage_wall(L, W, CT_FRONT, False)
    atl.add("front", L)
    L = Layer(W, c["y2"] + 0.03, 90, 302)
    cottage_wall(L, W, CT_BACK, False)
    atl.add("back", L)
    L = Layer(D, c["y2"] + c["hz"] * math.tan(c["pitch"]) + 0.03, 100, 303)
    cottage_wall(L, D, CT_GABLE, True)
    atl.add("gable", L)
    # Welsh slate, a century on: lichen, moss in the laps, the autumn's leaves caught on it.
    L = Layer(W + 2 * c["verge"] + 0.02, (c["hz"] + c["over"]) / math.cos(c["pitch"]) + 0.02, 92, 304)
    L.mat(np.ones_like(L.hgt), tiles(L, 0.16, 0.22, [rgb(86, 90, 98), rgb(78, 82, 90), rgb(94, 96, 104), rgb(84, 84, 94), rgb(74, 78, 84)],
                                     0.009, 0.004, 0.05, 0.07, 0.004))
    L.rough = L.rough * 0.8
    L.col = L.col * (1 + 0.08 * L.noise(1.5) + 0.07 * streaks(L, 0.08, 1.6))[..., None]
    L.tint(smoothstep(0.9, 1.7, L.noise(0.08, beta=1.2)), rgb(170, 168, 140), 0.55)  # lichen
    L.tint(smoothstep(1.3, 2.0, L.noise(0.04, beta=1.0)), rgb(206, 178, 70), 0.6)
    moss = smoothstep(0.5, 1.2, L.noise(0.5) + 0.4 * L.noise(0.06, beta=1.3) + 0.8 * smoothstep(1.2, 0.0, L.Y) - 0.3)
    L.tint(moss, rgb(78, 94, 44), 0.6)
    L.hgt = L.hgt + 0.007 * moss
    lf = L.discs([(L.rng.uniform(0, L.wm), L.hm * L.rng.random() ** 1.6, L.rng.uniform(0.012, 0.024)) for _ in range(90)], 1.0)
    L.put(lf, mix(rgb(190, 104, 30), rgb(126, 64, 26), np.clip(0.5 + 0.5 * L.noise(0.05, beta=1.0), 0, 1)), 0.004, 0.8)
    atl.add("roof", L)
    L = Layer(0.9, 0.72, 92, 305)  # the door hood's own slates
    L.mat(np.ones_like(L.hgt), tiles(L, 0.16, 0.2, [rgb(84, 88, 98), rgb(72, 76, 86), rgb(98, 100, 108)], 0.009, 0.004, 0.05, 0.12, 0.004))
    L.tint(smoothstep(0.3, 1.2, L.noise(0.3)), rgb(78, 94, 44), 0.5)
    atl.add("hood", L)
    L = Layer(0.96, 1.95, 96, 306)  # the chimney: handmade brick, sooted at the top
    bk, bm = stonework(L, 0.075, 0.225, [rgb(152, 80, 58), rgb(130, 64, 48), rgb(170, 98, 68), rgb(112, 62, 52), rgb(146, 92, 70)], rgb(170, 160, 142),
                       joint=0.01, r=0.004, bulge=0.004, jh=0.0, jw=0.03, wob=0.002, tone=0.12)
    L.mat(np.ones_like(L.hgt), bk)
    L.ao = 0.7 + 0.3 * bm
    L.tint(smoothstep(1.1, 1.9, L.Y + 0.15 * L.noise(0.3)), rgb(40, 36, 34), 0.65)
    L.tint(smoothstep(0.6, 1.4, L.noise(0.5, beta=2.0)), rgb(196, 190, 170), 0.25)  # salts
    atl.add("brick", L)
    L = Layer(0.5, 0.42, 80, 307)  # the pots
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(176, 96, 60), rgb(146, 78, 52), 0.3, 0.002, 0.002))
    L.tint(smoothstep(0.2, 0.42, L.Y + 0.05 * L.noise(0.1)), rgb(44, 38, 36), 0.6)
    atl.add("pot", L)
    L = Layer(2.4, 0.5, 64, 308)  # under the eaves: painted boards gone grey
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.17, rgb(120, 114, 104), rgb(196, 190, 176), 0.006, tone=0.15)[0])
    L.shade(np.ones_like(L.hgt), 0.3, 0.4)
    atl.add("soffit", L)
    L = Layer(1.6, 0.3, 80, 309)  # oak: the hood's brackets
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.15, rgb(64, 48, 34), rgb(134, 104, 72), 0.002, 0.4, rgb(140, 132, 120), 0.2, depth=0.002)[0])
    atl.add("wood", L)
    L = Layer(2.0, 0.24, 64, 310)  # cast iron: gutters, the downpipe, the roof's edges
    n = L.noise(0.3, beta=1.6)
    L.put(np.ones_like(L.hgt), mix(rgb(34, 36, 38), rgb(58, 60, 62), np.clip(0.5 + 0.4 * n, 0, 1)), 0.001 * n, 0.55)
    L.tint(smoothstep(1.0, 1.8, L.noise(0.1, beta=1.2)), rgb(120, 66, 40), 0.6)  # rust
    atl.add("iron", L)
    L = Layer(2.7, 0.44, 72, 311)  # the ridge: sandstone ridge pieces, bedded in mortar
    rs, rm = stonework(L, 0.5, 0.45, [DRESSED * 0.9, DRESSED * 0.8, rgb(150, 140, 124)], rgb(180, 172, 156), joint=0.012, r=0.01, bulge=0.004, jh=0.0, jw=0.04, wob=0.002, stagger=False)
    L.mat(np.ones_like(L.hgt), rs)
    L.tint(smoothstep(0.4, 1.3, L.noise(0.15, beta=1.3)), rgb(96, 104, 60), 0.45)
    atl.add("ridge", L)
    L = Layer(1.5, 0.5, 72, 312)  # dressed stone: reveals, the doorstep
    L.mat(np.ones_like(L.hgt), plaster(L, DRESSED * 0.95, DRESSED * 0.78, 0.4, 0.003, 0.004))
    atl.add("stone", L)
    # The lean-to's walls, laid out side by side: its front with the door, then its long side.
    L = Layer(3.72, 2.56, 64, 314)
    st, sm = stonework(L, 0.17, 0.33, [rgb(150, 134, 108), rgb(132, 118, 96), rgb(168, 150, 120), rgb(118, 108, 94), rgb(142, 120, 92), rgb(156, 146, 128)],
                       rgb(174, 164, 144), joint=0.013, r=0.03, bulge=0.016, jh=0.4, jw=0.5, wob=0.01, tone=0.1)
    L.mat(np.ones_like(L.hgt), st)
    L.ao = 0.6 + 0.4 * sm
    L.col = L.col * (1 + 0.08 * L.noise(1.6) + 0.05 * streaks(L, 0.07, 1.4))[..., None]
    L.tint(smoothstep(0.2, 1.2, L.noise(1.0, beta=2.2)), rgb(96, 90, 80), 0.3)
    lin = L.rect(0.12, 1.8, 1.13, 1.97, 0.6)
    L.put(lin, mix(rgb(64, 48, 34), rgb(134, 104, 72), np.clip(0.5 + 0.3 * L.noise(0.6, 0.01, 1.4), 0, 1)), 0.015, 0.85, 1.0)
    plank_door(L, 0.25, 0.0, 1.0, 1.8, rgb(58, 46, 36), rgb(124, 100, 76), 0.15, ledges=True, grey=0.5, cgrey=rgb(140, 134, 124), seed=47)
    foot(L, rgb(84, 74, 54), 0.55, 0.5, rgb(74, 88, 46))
    atl.add("leanto", L)
    # The creeper: Virginia creeper in October, densest at the corner, thinning as it climbs along.
    L = Layer(2.3, 2.9, 72, 313)
    rng = L.rng
    L.a[:] = 0
    L.col[:] = rgb(120, 40, 26)
    segs = []
    for _ in range(9):
        p, ang = np.array([rng.uniform(0.0, 0.25), 0.0]), rng.uniform(1.0, 1.5)
        for _ in range(rng.integers(20, 46)):
            ang += rng.normal(0, 0.28) - 0.012
            q = p + 0.07 * np.array([math.cos(ang), math.sin(ang)])
            segs.append((tuple(p), tuple(q)))
            p = q
    stem = L.lines(segs, 0.014, 0.3)
    L.put(stem, rgb(60, 44, 34), 0.004, 0.8)
    L.a = np.maximum(L.a, np.clip(stem * 1.6, 0, 1))
    cols = [rgb(128, 28, 22), rgb(164, 44, 26), rgb(180, 92, 32), rgb(84, 20, 24), rgb(146, 34, 26), rgb(74, 88, 36), rgb(120, 30, 30), rgb(190, 124, 40)]
    hole = (0.48, 0.8, 1.76, 2.32)  # the window it grows round
    n, tries = 0, 0
    while n < 1500 and tries < 40000:
        tries += 1
        x, y = rng.uniform(0, 2.3), rng.uniform(0, 2.9)
        dens = math.exp(-x / 0.42) * (0.5 + 0.5 * math.exp(-y / 2.0)) + 0.45 * math.exp(-((y - 2.5) / 0.3) ** 2) * math.exp(-x / 0.9)
        if rng.random() > dens or (hole[0] < x < hole[2] and hole[1] < y < hole[3]):
            continue
        n += 1
        r = rng.uniform(0.028, 0.055)
        x0, x1 = max(0, int((x - r) * L.ppm) - 1), min(L.w, int((x + r) * L.ppm) + 2)
        y0, y1 = max(0, int((L.hm - y - r) * L.ppm) - 1), min(L.h, int((L.hm - y + r) * L.ppm) + 2)
        if x1 <= x0 or y1 <= y0:
            continue
        dx, dy = L.X[y0:y1, x0:x1] - x, L.Y[y0:y1, x0:x1] - y
        ang = np.arctan2(dy, dx) + rng.uniform(0, 6.3)
        rr = r * (0.62 + 0.38 * np.abs(np.cos(ang * 2.5)))  # five-fingered, near enough
        dd = np.hypot(dx, dy)
        cov = np.clip((rr - dd) * L.ppm + 0.5, 0, 1)
        cc = cols[rng.integers(len(cols))] * rng.uniform(0.75, 1.15) * (1 - 0.35 * dd / r)[..., None]
        sub = (slice(y0, y1), slice(x0, x1))
        L.col[sub] = L.col[sub] * (1 - cov[..., None]) + cc * cov[..., None]
        L.hgt[sub] = L.hgt[sub] * (1 - cov) + (0.01 + 0.012 * (1 - dd / r)) * cov
        L.rough[sub] = L.rough[sub] * (1 - cov) + 0.55 * cov
        L.a[sub] = np.maximum(L.a[sub], cov)
    atl.add("creeper", L)


def cottage_build(R):
    c = CT
    m = Mesh(31)
    hx, hz, y2, tn = c["hx"], c["hz"], c["y2"], math.tan(c["pitch"])
    W, D = 2 * hx, 2 * hz
    for reg, o, ud, nd, wd, opens, gable in ((R["front"], (-hx, 0, hz), (1, 0, 0), (0, 0, 1), W, CT_FRONT, False),
                                             (R["back"], (hx, 0, -hz), (-1, 0, 0), (0, 0, -1), W, CT_BACK, False),
                                             (R["gable"], (hx, 0, hz), (0, 0, -1), (1, 0, 0), D, CT_GABLE, True),
                                             (R["gable"], (-hx, 0, hz), (0, 0, -1), (-1, 0, 0), D, CT_GABLE, True)):
        w = Wall(m, reg, o, ud, nd)
        poly = [(0, 0), (wd, 0), (wd, y2), (wd / 2, y2 + hz * tn), (0, y2)] if gable else [(0, 0), (wd, 0), (wd, y2), (0, y2)]
        w.fill(poly, [q[1:] for q in opens])
        for kind, u0, v0, u1, v1 in opens:
            w.opening(u0, v0, u1, v1, 0.15, R["stone"])
            if kind == "win":
                w.ebox(u0 - 0.09, v0 - 0.1, u1 + 0.09, v0, 0.06)
    l0, l1 = -hx - c["verge"], hx + c["verge"]
    under = gable_roof(m, "x", hz, c["over"], y2, c["pitch"], l0, l1, c["thick"], R["roof"], R["soffit"], R["iron"])
    yr = under(0) + c["thick"] / math.cos(c["pitch"])
    m.beam(R["ridge"], (l0 - 0.02, yr - 0.01, 0), (l1 + 0.02, yr - 0.01, 0), 0.34, 0.12)
    # Gutters and a downpipe.
    yg = y2 - c["over"] * tn - 0.01
    for sz in (-1, 1):
        m.beam(R["iron"], (l0 - 0.04, yg, sz * (hz + c["over"] + 0.05)), (l1 + 0.04, yg, sz * (hz + c["over"] + 0.05)), 0.12, 0.09)
    xp = hx - 0.3
    m.beam(R["iron"], (xp, yg - 0.03, hz + c["over"] + 0.05), (xp, yg - 0.42, hz + 0.07), 0.07, 0.07, up=(1, 0, 0), caps=(False, False))
    m.beam(R["iron"], (xp, yg - 0.40, hz + 0.07), (xp, 0.0, hz + 0.07), 0.07, 0.07, up=(0, 0, 1), caps=(False, False))
    # The chimney on the gable: a brick stack, an oversailing course, two pots.
    bk = R["brick"]
    m.box(bk, (hx - 0.56, 4.55, -0.46), (hx + 0.02, 6.42, 0.46), None, skip="-y+y", rnd=False)
    m.box(bk, (hx - 0.62, 6.42, -0.52), (hx + 0.08, 6.56, 0.52), None, rnd=False)
    for z in (-0.22, 0.22):
        m.cyl(R["pot"], (hx - 0.27, 6.56, z), (hx - 0.27, 6.94, z), 0.115, 0.09, 6, caps=(False, True), ref=(1, 0, 0))
    # The hood over the door, on oak brackets; the doorstep.
    zh = hz + 0.66
    for s in (-1, 1):
        a, b, cc, d = V(0, 2.70, hz), V(0, 2.70, zh), V(s * 0.74, 2.24, zh), V(s * 0.74, 2.24, hz)
        n = unit(V(s * 0.52, 0.74, 0))
        if s > 0:
            m.quad(R["hood"], d, cc, b, a, n, rnd=False)
        else:
            m.quad(R["hood"], cc, d, a, b, n, rnd=False)
        dn = V(0, -0.05, 0)
        m.quad(R["soffit"], d + dn, cc + dn, b + dn, a + dn, -n)
        m.quad(R["iron"], cc + dn, b + dn, b, cc, (0, 0, 1))
        m.quad(R["iron"], d + dn, cc + dn, cc, d, (s, 0, 0))
        m.beam(R["wood"], (s * 0.62, 1.70, hz), (s * 0.62, 2.24, zh - 0.1), 0.07, 0.08, up=(0, 0, 1), caps=(False, False))
        m.beam(R["wood"], (s * 0.62, 2.27, hz), (s * 0.62, 2.27, zh - 0.02), 0.07, 0.08, caps=(False, True))
    m.box(R["stone"], (-0.78, 0, hz), (0.78, 0.13, hz + 0.46), "x", skip="-y-z")
    # A lean-to at the end: the wash-house, now the log store.
    lt = R["leanto"]
    xa, xb, za, zb, ya, yb = -hx - 1.25, -hx, -2.0, 0.2, 1.88, 2.52
    w = Wall(m, lt, (xa, 0, zb), (1, 0, 0), (0, 0, 1))
    w.fill([(0, 0), (1.25, 0), (1.25, yb), (0, ya)], [(0.25, 0.0, 1.0, 1.8)])
    w.opening(0.25, 0.0, 1.0, 1.8, 0.1, R["stone"])
    Wall(m, lt, (xa, 0, za), (0, 0, 1), (-1, 0, 0), uoff=1.3).fill([(0, 0), (zb - za, 0), (zb - za, ya), (0, ya)])
    Wall(m, lt, (xb, 0, za), (-1, 0, 0), (0, 0, -1), uoff=1.3).fill([(0, 0), (1.25, 0), (1.25, ya), (0, yb)])
    sl = unit(V(xa - xb, ya - yb, 0))
    nl = V(-sl[1], sl[0], 0)
    a, b_ = V(xb, yb + 0.02, za - 0.1), V(xb, yb + 0.02, zb + 0.1)
    cc, d = b_ + sl * 1.55, a + sl * 1.55
    th = nl * 0.06
    m.quad(R["roof"], d + th, cc + th, b_ + th, a + th, nl)
    m.quad(R["soffit"], d, cc, b_, a, -nl)
    m.quad(R["iron"], d, cc, cc + th, d + th, (-1, 0, 0))
    m.quad(R["iron"], cc, b_, b_ + th, cc + th, (0, 0, 1))
    m.quad(R["iron"], d, a, a + th, d + th, (0, 0, -1))
    # The creeper, a hand's breadth off the stone.
    cr = R["creeper"]
    up = [unit((0, 0.3, 1))] * 4
    m.poly([(-hx - 0.03, 0, hz + 0.07), (-hx + 2.27, 0, hz + 0.05), (-hx + 2.27, 2.9, hz + 0.05), (-hx - 0.03, 2.9, hz + 0.07)],
           [cr.uv(0, 0), cr.uv(2.3, 0), cr.uv(2.3, 2.9), cr.uv(0, 2.9)], (0, 0, 1), up)
    up = [unit((-1, 0.3, 0))] * 4
    m.poly([(-hx - 0.07, 0, hz + 0.03), (-hx - 0.05, 0, hz - 1.97), (-hx - 0.05, 2.9, hz - 1.97), (-hx - 0.07, 2.9, hz + 0.03)],
           [cr.uv(0, 0), cr.uv(2.0, 0), cr.uv(2.0, 2.9), cr.uv(0, 2.9)], (-1, 0, 0), up)
    return m


BUILDINGS["cottage"] = (cottage_paint, cottage_build)


# ----------------------------------------------------------------------------------------------
# adobe: a Southwest adobe house: thick mud-plastered walls leaning in a little, every corner and
# the parapet rounded by a century of replastering; vigas (roof beams) through the walls, canales
# (spouts) to drain the flat roof; deep-set windows under timber lintels, a turquoise door; a portal
# (porch) on posts with corbels; an horno (bread oven) at the side, a ladder to the roof
# ----------------------------------------------------------------------------------------------
AD = dict(hx=2.5, hz=2.0, r=0.3, h1=3.2, roof=2.95, top=3.45, batter=0.022, zf=3.25)
AD_FL, AD_SL = 2 * (AD["hx"] - AD["r"]), 2 * (AD["hz"] - AD["r"])  # the straight runs of the front and side walls
AD_ARC = AD["r"] * math.pi / 2
AD_P = 2 * (AD_FL + AD_SL) + 4 * AD_ARC  # the way round the walls; s = 0 in the middle of the front left corner
AD_S = [AD_ARC / 2, AD_ARC / 2 + AD_FL + AD_ARC, AD_ARC / 2 + AD_FL + AD_ARC + AD_SL + AD_ARC, AD_ARC / 2 + 2 * AD_FL + AD_SL + 3 * AD_ARC]
AD_OPENS = [[("win", 0.42, 0.95, 1.22, 1.95), ("door", 1.75, 0.0, 2.65, 2.05), ("win", 3.18, 0.95, 3.98, 1.95)],  # front, right, back, left
            [("win", 1.3, 1.0, 2.1, 1.9)], [("win", 1.8, 1.2, 2.5, 1.9)], [("win", 1.3, 1.0, 2.1, 1.9)]]
AD_VIGAS = [-1.9, -1.14, -0.38, 0.38, 1.14, 1.9]
AD_CANALES = [-0.9, 0.9]
MUD, MUD2 = rgb(192, 144, 106), rgb(168, 120, 86)
TURQ = rgb(58, 146, 142)


def adobe_paint(atl):
    c = AD
    ppm = 1992 / AD_P
    L = Layer(AD_P, 3.72, ppm, 401)
    one = np.ones_like(L.hgt)
    L.mat(one, plaster(L, MUD, MUD2, 0.9, 0.004, 0.012))
    L.tint(smoothstep(1.9, 2.6, L.noise(0.03, 0.006, 0.4)), rgb(222, 194, 140), 0.55)  # straw in the mud
    run = streaks(L, 0.07, 2.5)
    L.col = L.col * (1 + 0.06 * run)[..., None]
    L.hgt = L.hgt - 0.002 * smoothstep(0.3, 1.5, L.noise(0.09, 2.5, 3.0)) * smoothstep(0.8, 3.2, L.Y)  # runnels the rain has cut
    L.tint(smoothstep(2.5, 3.5, L.Y), rgb(218, 176, 138), 0.4)  # the parapet, bleached
    # Where the plaster has gone, at the foot above all, the adobe bricks show.
    B = Layer(L.wm, L.hm, L.ppm, 402)
    br, bm = stonework(B, 0.11, 0.38, [rgb(164, 118, 84), rgb(150, 106, 74), rgb(176, 130, 94)], rgb(134, 98, 72), joint=0.014, r=0.012, bulge=0.005, jh=0.05, jw=0.1, wob=0.005, tone=0.06)
    keep = np.minimum(0.7 * L.noise(1.2, beta=2.6) + 0.08 * L.noise(0.25, beta=2.4) + (L.Y - 0.12) * 2.2 + 0.25,
                      2.1 - L.noise(1.6, beta=2.8) + 0.08 * L.noise(0.25, beta=2.4) + 0.5 * smoothstep(2.4, 3.0, L.Y))
    fall = 1 - smoothstep(-0.02, 0.02, keep)
    L.put(fall, br[0], br[1] - 0.025, 0.95, 0.8)
    L.shade(np.clip(blur(fall, 2.0) - fall, 0, 1) * 2.0 * (1 - fall), -0.12, 0.0)
    L.shade(np.clip(fall - blur(fall, 1.5), 0, 1) * 2.5, 0.4)
    ck = cracks(L, 22, 1.1, 0.003, 0.8)
    L.put(ck * (1 - fall) * 0.7, rgb(120, 84, 60), None, None, 0.7)
    L.hgt = L.hgt - 0.004 * ck
    # Each wall's stains and openings (s runs left to right as you face the wall).
    for side in range(4):
        s0, ln = AD_S[side], (AD_FL if side % 2 == 0 else AD_SL)
        if side in (0, 2):
            for x in AD_VIGAS:
                sv = s0 + ln / 2 + (x if side == 0 else -x)
                st = L.rect(sv - 0.07, 1.2, sv + 0.07, 2.74, 5.0) * smoothstep(1.1, 2.74, L.Y) * (0.5 + 0.5 * smoothstep(-0.5, 0.8, streaks(L, 0.03, 1.0)))
                L.tint(st, rgb(98, 66, 46), 0.5)
                L.shade(L.discs([(sv, 2.83, 0.12)], 4.0), 0.3)
        if side == 3:
            for z in AD_CANALES:
                sv = s0 + ln / 2 - z
                st = L.rect(sv - 0.12, 0.2, sv + 0.12, 2.9, 7.0) * smoothstep(0.0, 2.9, L.Y) * (0.5 + 0.5 * smoothstep(-0.6, 0.7, streaks(L, 0.03, 1.2)))
                L.tint(st, rgb(104, 70, 50), 0.6)
                L.hgt = L.hgt - 0.008 * st
        if side == 0:  # in the portal's shade
            L.shade(L.rect(s0 + ln / 2 - 2.1, 0, s0 + ln / 2 + 2.1, 2.58, 6.0), 0.12, 0.35)
            L.shade(L.rect(s0 + ln / 2 - 2.15, 2.5, s0 + ln / 2 + 2.15, 2.62, 2.0), 0.4)
        for i, (kind, x0, y0, x1, y1) in enumerate(AD_OPENS[side]):
            x0, x1 = x0 + s0, x1 + s0
            lin = L.rect(x0 - 0.2, y1, x1 + 0.2, y1 + 0.17, 0.6)
            W_ = Layer(L.wm, L.hm, L.ppm, 410 + side * 4 + i)
            lw, _ = boards(W_, True, 0.17, rgb(70, 50, 36), rgb(138, 104, 74), 0.002, 0.4, rgb(140, 130, 118), 0.2, phase=-y1)
            L.put(lin, lw[0], 0.012 + lw[1], 0.85, 1.0)
            L.shade(np.clip(blur(lin, 1.5) - lin, 0, 1) * 2, 0.35)
            L.tint(L.rect(x0 - 0.02, y0 - 0.5, x1 + 0.02, y0, 5.0) * smoothstep(y0 - 0.55, y0, L.Y) * (kind == "win"), rgb(120, 84, 60), 0.4)
            if kind == "win":
                window(L, x0, y0, x1, y1, TURQ, 0.06, 2, 2, 0.026, sky=0.6)
                pe = smoothstep(0.6, 1.3, L.noise(0.06, beta=1.3)) * L.rect(x0, y0, x1, y1, 0.6) * (np.abs(L.col - TURQ).sum(-1) < 0.35)
                L.tint(pe, rgb(150, 138, 120), 0.7)  # the paint peeling off the frames
            else:
                dk = TURQ * 0.72
                plank_door(L, x0, y0, x1, y1, dk * 0.85, dk * 1.2, 0.15, seed=50)
                pe = smoothstep(0.7, 1.5, L.noise(0.1, 0.25, 1.4) + 0.8 * smoothstep(0.6, 0.0, L.Y)) * L.rect(x0 + 0.01, y0, x1 - 0.01, y1 - 0.01, 0.6)
                L.tint(pe, rgb(132, 112, 90), 0.7)
    foot(L, rgb(150, 92, 60), 0.5, 0.5)
    half = L.w // 2
    for key, a, b in (("wallA", 0, half), ("wallB", half, L.w)):
        H = Layer((b - a) / ppm, L.hm, ppm, 0)
        H.col, H.hgt, H.rough, H.ao = L.col[:, a:b], L.hgt[:, a:b], L.rough[:, a:b], L.ao[:, a:b]
        atl.add(key, H)
    L = Layer(1.7, 1.1, 64, 420)  # plain mud plaster: reveals, the parapet's inside, the chimney
    L.mat(np.ones_like(L.hgt), plaster(L, MUD, MUD2, 0.6, 0.004, 0.008))
    L.tint(smoothstep(1.9, 2.6, L.noise(0.03, 0.006, 0.4)), rgb(222, 194, 140), 0.55)
    L.put(cracks(L, 5, 0.6, 0.005), rgb(96, 66, 48), None, None, 0.6)
    atl.add("patch", L)
    L = Layer(2.0, 1.6, 40, 421)  # the roof: packed earth
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(160, 120, 90), rgb(134, 98, 72), 0.5, 0.008, 0.01))
    atl.add("roofdirt", L)
    L = Layer(3.0, 0.54, 84, 422)  # ponderosa gone grey: vigas, posts, the portal's beam, the ladder
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.27, rgb(74, 54, 40), rgb(146, 112, 82), 0.002, np.clip(0.45 + 0.3 * L.noise(0.8), 0, 1), rgb(150, 142, 130), 0.15, depth=0.002, cup=0.0)[0])
    L.shade(smoothstep(1.4, 1.8, L.noise(0.7, 0.006, 1.2)), 0.65)
    atl.add("wood", L)
    L = Layer(0.3, 0.3, 120, 423)
    end_grain(L, rgb(84, 62, 46), rgb(170, 134, 98), 11)
    atl.add("endgrain", L)
    # The horno, unrolled: its mouth in the middle, soot above it.
    L = Layer(4.9, 1.66, 48, 424)
    L.mat(np.ones_like(L.hgt), plaster(L, MUD * 0.97, MUD2, 0.7, 0.005, 0.01))
    L.put(cracks(L, 12, 0.6, 0.006), rgb(96, 66, 48), None, None, 0.6)
    xc = 2.45
    arch = np.clip((0.26 - np.where(L.Y > 0.3, np.hypot(L.X - xc, L.Y - 0.3), np.abs(L.X - xc))) * L.ppm + 0.5, 0, 1) * (L.Y > 0.04)
    soot = smoothstep(0.5, 0.0, np.hypot((L.X - xc) * 1.3, np.maximum(L.Y - 0.55, 0) * 0.8) + 0.08 * L.noise(0.2)) * (L.Y > 0.3)
    L.tint(soot, rgb(40, 34, 30), 0.7)
    L.put(arch, rgb(16, 13, 11), -0.1, 0.95, 0.3)
    foot(L, rgb(150, 92, 60), 0.4, 0.5)
    atl.add("horno", L)
    # A ristra: chiles strung up to dry by the door.
    L = Layer(0.44, 0.75, 100, 425)
    L.col[:] = rgb(60, 10, 10)
    rng = L.rng
    for _ in range(90):
        x, y, a = rng.uniform(0, 0.44), rng.uniform(0.02, 0.73), rng.uniform(-2.2, -0.9)
        cc = mix(rgb(120, 16, 16), rgb(198, 44, 30), rng.random())
        seg = L.lines([((x, y), (x + 0.07 * math.cos(a), y + 0.07 * math.sin(a)))], 0.022, 0.4)
        L.put(seg, cc, 0.01, 0.4)
    atl.add("ristra", L)


def adobe_loop():
    """Points round the foot of the walls: (pos (x, z), normal, s, corner centre and diagonal or None, which corner it is at or None)."""
    c = AD
    hx, hz, r = c["hx"], c["hz"], c["r"]
    pts = []
    ctrs = [((hx - r, hz - r), 90), ((hx - r, -hz + r), 0), ((-hx + r, -hz + r), -90), ((-hx + r, hz - r), -180)]  # the corner each wall ends in
    starts = [(-hx + r, hz), (hx, hz - r), (hx - r, -hz), (-hx, -hz + r)]
    dirs = [(1, 0), (0, -1), (-1, 0), (0, 1)]
    nrms = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    N = 4
    # the first half of the front left corner
    cx, cz = ctrs[3][0]
    for j in range(N // 2):
        a = math.radians(135 - 90 * j / N)
        pts.append((V(cx + r * math.cos(a), cz + r * math.sin(a)), V(math.cos(a), math.sin(a)), r * math.radians(90 * j / N), (V(cx, cz), V(-1, 1)), (-1, 1)))
    for side in range(4):
        ln = AD_FL if side % 2 == 0 else AD_SL
        for j in range(3):
            t = ln * j / 2
            q = V(starts[side][0] + dirs[side][0] * t, starts[side][1] + dirs[side][1] * t)
            pts.append((q, V(*nrms[side]), AD_S[side] + t, None, None if j == 1 else (1 if q[0] > 0 else -1, 1 if q[1] > 0 else -1)))
        (cx, cz), a0 = ctrs[side]
        dg = V(1 if cx > 0 else -1, 1 if cz > 0 else -1)
        for j in range(1, N if side < 3 else N // 2 + 1):
            a = math.radians(a0 - 90 * j / N)
            pts.append((V(cx + r * math.cos(a), cz + r * math.sin(a)), V(math.cos(a), math.sin(a)), AD_S[side] + ln + r * math.radians(90 * j / N), (V(cx, cz), dg), (int(dg[0]), int(dg[1]))))
    return pts


def adobe_build(R):
    c = AD
    hx, hz, r, h1 = c["hx"], c["hz"], c["r"], c["h1"]
    b = Mesh(41)  # the walls, which lean in: built upright, then battered
    half = AD_P / 2
    reg_of = lambda s: (R["wallA"], 0.0) if s < half - 1e-6 else (R["wallB"], half)  # noqa: E731
    starts = [(-hx + r, hz), (hx, hz - r), (hx - r, -hz), (-hx, -hz + r)]
    dirs = [(1, 0), (0, -1), (-1, 0), (0, 1)]
    nrms = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    for side in range(4):
        ln = AD_FL if side % 2 == 0 else AD_SL
        reg, s_reg = reg_of(AD_S[side] + ln / 2)
        w = Wall(b, reg, (starts[side][0], 0, starts[side][1]), (dirs[side][0], 0, dirs[side][1]), (nrms[side][0], 0, nrms[side][1]), uoff=AD_S[side] - s_reg)
        w.fill([(0, 0), (ln, 0), (ln, h1), (0, h1)], [q[1:] for q in AD_OPENS[side]])
        for kind, u0, v0, u1, v1 in AD_OPENS[side]:
            w.opening(u0, v0, u1, v1, 0.3 if kind == "win" else 0.26, R["patch"])
    loop = adobe_loop()
    n = len(loop)
    # (out from the wall's face, height, v on the elevation or None for the plain patch, normal: out, up)
    prof = [(0.0, h1, h1, (1, 0)), (-0.035, 3.34, 3.345, (0.9, 0.44)), (-0.12, 3.43, 3.47, (0.45, 0.9)), (-0.30, c["top"], 3.65, (0, 1)),
            (-0.36, 3.40, None, (-0.7, 0.7)), (-0.38, c["roof"], None, (-1, 0))]

    def at(i, k):
        pos, nr, s, ctr, key = loop[i % n]
        out, y, v, (no, nu) = prof[k]
        # (the parapet dips along each wall and rises to its corners, each corner to its own height)
        wob = -0.03 + 0.025 * math.sin(s * 2.3) if key is None else 0.05 + 0.02 * math.sin(3 * math.atan2(key[1], key[0]))
        if y > h1 and k < 5:
            y += wob * (y - h1) / (c["top"] - h1)
        if ctr is None:
            p = pos + nr * out
        else:
            rr = r + out
            p = ctr[0] + nr * rr if rr >= 0 else ctr[0] + ctr[1] * rr
        return V(p[0], y, p[1]), unit(V(nr[0] * no, nu, nr[1] * no))

    for i in range(n):
        s0, s1 = loop[i][2], (loop[(i + 1) % n][2] if i + 1 < n else AD_P)
        reg, s_reg = reg_of((s0 + s1) / 2)
        arc = not (loop[i][3] is None and loop[(i + 1) % n][3] is None)
        (p0, n0), (p1, n1) = at(i, 0), at(i + 1, 0)
        if arc:  # the corner's own face, from the ground up
            g0, g1 = V(p0[0], 0, p0[2]), V(p1[0], 0, p1[2])
            b.poly([g0, g1, p1, p0], [reg.uv(s0 - s_reg, 0), reg.uv(s1 - s_reg, 0), reg.uv(s1 - s_reg, h1), reg.uv(s0 - s_reg, h1)], n0 + n1, [n0, n1, n1, n0])
        for k in range(5):
            (a0, na0), (a1, na1), (b1, nb1), (b0, nb0) = at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)
            if prof[k + 1][2] is not None:
                va, vb = prof[k][2], prof[k + 1][2]
                b.poly([a0, a1, b1, b0], [reg.uv(s0 - s_reg, va), reg.uv(s1 - s_reg, va), reg.uv(s1 - s_reg, vb), reg.uv(s0 - s_reg, vb)], na0 + nb1, [na0, na1, nb1, nb0])
            elif np.linalg.norm(a1 - a0) > 1e-6 or np.linalg.norm(b1 - b0) > 1e-6:
                pr = R["patch"]
                du, dv = min(max(np.linalg.norm(a1 - a0), np.linalg.norm(b1 - b0)), pr.wm), min(np.linalg.norm(b0 - a0), pr.hm)
                u0, v0 = b.rng.uniform(0, pr.wm - du), b.rng.uniform(0, pr.hm - dv)
                b.poly([a0, a1, b1, b0], [pr.uv(u0, v0 + dv), pr.uv(u0 + du, v0 + dv), pr.uv(u0 + du, v0), pr.uv(u0, v0)], na0 + nb1, [na0, na1, nb1, nb0])
    ix, iz = hx - 0.38, hz - 0.38
    b.quad(R["roofdirt"], (-ix, c["roof"], iz), (ix, c["roof"], iz), (ix, c["roof"], -iz), (-ix, c["roof"], -iz), (0, 1, 0), fit=True)
    m = Mesh(42)
    k = c["batter"]
    m.merge(b, lambda p: np.array([p[0] * (1 - k * p[1]), p[1], p[2] * (1 - k * p[1])]))
    lean = lambda y: 1 - k * y  # noqa: E731
    wood, eg = R["wood"], R["endgrain"]
    # Vigas through the front and back walls; canales through the left one.
    for x in AD_VIGAS:
        for sz in (-1, 1):
            m.cyl(wood, (x, 2.83, sz * (hz - 0.3)), (x, 2.83, sz * (hz * lean(2.83) + 0.42)), 0.085, 0.08, 6, end=eg, caps=(False, True), wrap=0.5)
    for z in AD_CANALES:
        x0 = -hx * lean(3.0)
        m.beam(wood, (x0 + 0.3, 3.02, z), (x0 - 0.42, 2.97, z), 0.17, 0.11, end=eg, caps=(False, True))
    # The portal: posts, corbels, a beam, small vigas, a mud roof.
    zf = c["zf"]
    for x in (-1.95, -0.65, 0.65, 1.95):
        m.cyl(wood, (x, 0, zf), (x, 2.12, zf), 0.095, 0.085, 6, caps=(False, False), wrap=0.5)
        m.box(wood, (x - 0.42, 2.12, zf - 0.09), (x + 0.42, 2.20, zf + 0.09), "x", end=eg)
        m.box(wood, (x - 0.26, 2.04, zf - 0.09), (x + 0.26, 2.12, zf + 0.09), "x", end=eg, skip="+y")
    m.box(wood, (-2.3, 2.20, zf - 0.1), (2.3, 2.40, zf + 0.1), "x", end=eg)
    for x in np.linspace(-2.0, 2.0, 9):
        m.cyl(wood, (x, 2.46, hz * lean(2.46) - 0.04), (x, 2.46, zf + 0.3), 0.055, 0.05, 5, end=eg, caps=(False, True), wrap=0.3)
    m.box(R["patch"], (-2.2, 2.52, hz * lean(2.6) - 0.06), (2.2, 2.66, zf + 0.14), None, skip="+y-z")
    m.quad(R["roofdirt"], (-2.2, 2.66, zf + 0.14), (2.2, 2.66, zf + 0.14), (2.2, 2.66, hz * lean(2.6) - 0.06), (-2.2, 2.66, hz * lean(2.6) - 0.06), (0, 1, 0), fit=True)
    # A ladder to the roof.
    for z in (-1.2, -0.72):
        m.beam(wood, (3.3, 0.01, z), (2.58, 3.72, z), 0.06, 0.06, up=(0, 0, 1), caps=(False, True))
    for t in np.linspace(0.12, 0.88, 6):
        p = V(3.3, 0, 0) + (V(2.58, 3.72, 0) - V(3.3, 0, 0)) * t
        m.beam(wood, (p[0], p[1], -1.27), (p[0], p[1], -0.65), 0.045, 0.045, caps=(True, True))
    # The horno.
    hr = R["horno"]
    hc = V(3.55, 0, 1.25)
    ring = [(0.78, 0.0), (0.80, 0.32), (0.72, 0.7), (0.5, 1.02), (0.2, 1.2), (0.0, 1.24)]
    vs = [0.0]
    for (r0, y0), (r1, y1) in zip(ring, ring[1:]):
        vs.append(vs[-1] + math.hypot(r1 - r0, y1 - y0))
    NS = 10
    dirv = [V(-math.sin(2 * math.pi * j / NS), 0, -math.cos(2 * math.pi * j / NS)) for j in range(NS + 1)]
    for j in range(NS):
        for i in range(len(ring) - 1):
            (r0, y0), (r1, y1) = ring[i], ring[i + 1]
            sl = unit(V(y1 - y0, r0 - r1, 0))  # the profile's normal: (out, up)
            q = [hc + dirv[j] * r0 + V(0, y0, 0), hc + dirv[j + 1] * r0 + V(0, y0, 0), hc + dirv[j + 1] * r1 + V(0, y1, 0), hc + dirv[j] * r1 + V(0, y1, 0)]
            nn = [dirv[j] * sl[0] + V(0, sl[1], 0), dirv[j + 1] * sl[0] + V(0, sl[1], 0)]
            m.poly(q, [hr.uv(hr.wm * j / NS, vs[i]), hr.uv(hr.wm * (j + 1) / NS, vs[i]), hr.uv(hr.wm * (j + 1) / NS, vs[i + 1]), hr.uv(hr.wm * j / NS, vs[i + 1])],
                   dirv[j] + dirv[j + 1] + V(0, 0.5, 0), [nn[0], nn[1], nn[1], nn[0]])
    # A chimney, and a ristra by the door.
    m.box(R["patch"], (-2.0, c["roof"], -1.55), (-1.5, 3.95, -1.05), None, skip="-y")
    m.cyl(R["ristra"], (0.78, 1.18, hz * lean(1.5) + 0.07), (0.78, 1.9, hz * lean(1.5) + 0.07), 0.06, 0.035, 5, caps=(True, False), ref=(0, 0, 1))
    return m


BUILDINGS["adobe"] = (adobe_paint, adobe_build)


# ----------------------------------------------------------------------------------------------
# rondavel: the round house of the southern African veld (Lesotho, the Eastern Cape, Zululand): a ring
# wall of mud brick under daub plaster in the earth's own ochre, a dark band painted round its foot and
# limewash round the door and windows; a cone of grass thatch laid in courses on poles, deep shaggy
# eaves, a cap of tighter thatch bound with grass rope and a tied sheaf for a finial; clay pots by the plank door
# ----------------------------------------------------------------------------------------------
RD = dict(rw=2.3, n=16, hw=2.45, re=2.85, ye=2.10, rb=2.76, yb=1.84, plinth=0.40, pout=0.06, nr=32, rc=0.58, yc=4.47)
RD_CH = 2 * RD["rw"] * math.sin(math.pi / RD["n"])  # a facet of the wall; the elevation runs round it, to the right
RD_K0 = -4  # the facet the elevation starts at (0 is the front's, the door's; they count round to the right)
RD_OPENS = {0: [("door", RD_CH / 2 - 0.39, 0.08, RD_CH / 2 + 0.39, 1.90)],
            3: [("win", RD_CH / 2 - 0.27, 1.02, RD_CH / 2 + 0.27, 1.58)], -2: [("win", RD_CH / 2 - 0.27, 1.02, RD_CH / 2 + 0.27, 1.58)]}
OCHRE, OCHRE2 = rgb(198, 134, 84), rgb(170, 104, 64)
LIME = rgb(226, 208, 174)
STRAW, STRAW2, STRAW_GREY = rgb(222, 188, 118), rgb(116, 88, 52), rgb(140, 128, 108)


def thatch(L, cw, fine=0.012, lift=0.03):
    """Grass thatch, the eave at the bottom: straws combed down the slope, laid in courses cw metres deep
    whose butts stand proud of the course below. (col, hgt, rough), and the shadow under each course."""
    st, bun, big = L.noise(fine, 0.5, 1.0), L.noise(0.06, 1.3, 1.6), L.noise(1.4, beta=2.2)
    yy = L.Y + 0.035 * L.noise(0.09, 0.3, 1.5) + 0.045 * L.noise(0.9, beta=2.0)
    k = np.floor(yy / cw)
    fy = yy / cw - k  # 0 at a course's butts, 1 where the next course lies over it
    tn = np.sin(k * 12.9898 + 4.1) * 0.5
    t = np.clip(0.52 + 0.20 * st + 0.13 * bun + 0.10 * big + 0.07 * tn, 0, 1)
    col = mix(STRAW2, STRAW, t)
    col = mix(col, STRAW_GREY * (0.7 + 0.5 * t)[..., None], np.clip(0.4 + 0.3 * L.noise(1.0, beta=2.4) + 0.15 * bun, 0, 1) * 0.45)  # the weather greys it
    sh = smoothstep(0.80, 1.0, fy)
    col = col * (1 - 0.5 * sh * (0.75 + 0.25 * bun.clip(-1, 1)))[..., None] * (1 + 0.12 * smoothstep(0.14, 0.0, fy))[..., None]
    hgt = lift * (1 - fy) ** 0.7 + 0.005 * st + 0.008 * bun + 0.01 * big
    return (col, hgt, 0.9 + 0.04 * st.clip(-1, 1)), sh


def rondavel_paint(atl):
    c = RD
    n, hw = c["n"], c["hw"]
    P = n * RD_CH
    ppm = 1696 / P
    L = Layer(P, hw, ppm, 501)
    one = np.ones_like(L.hgt)
    L.mat(one, plaster(L, OCHRE, OCHRE2, 0.9, 0.003, 0.010))
    L.hgt = L.hgt + 0.003 * L.noise(0.3, 0.12, 2.6)  # the sweep of the hands that smeared it on
    L.tint(smoothstep(1.9, 2.6, L.noise(0.03, 0.006, 0.4)), rgb(226, 198, 140), 0.5)  # chopped grass in the daub
    L.tint(smoothstep(0.5, 1.6, L.noise(1.1, 0.8, 2.4)), rgb(206, 150, 100), 0.45)  # a newer coat, here and there
    L.col = L.col * (1 + 0.05 * streaks(L, 0.07, 2.0))[..., None]
    # A dark band round the foot and a stripe of limewash over it, painted by hand.
    edge = c["plinth"] + 0.075 + 0.012 * L.noise(0.5, beta=2.0)
    band = smoothstep(edge + 0.008, edge - 0.008, L.Y)
    dk = plaster(Layer(P, hw, ppm, 502), rgb(124, 64, 44), rgb(100, 50, 36), 0.6, 0.004, 0.01)
    L.put(band, dk[0])
    L.put(smoothstep(edge - 0.006, edge + 0.006, L.Y) * smoothstep(edge + 0.075, edge + 0.062, L.Y) * 0.9, LIME * (1 + 0.05 * L.noise(0.05, beta=1.2))[..., None])
    # Where the plaster has come away, low down above all, the mud bricks show.
    B = Layer(P, hw, ppm, 503)
    br, _ = stonework(B, 0.12, 0.36, [rgb(150, 100, 68), rgb(136, 88, 60), rgb(162, 112, 78)], rgb(120, 82, 58), joint=0.014, r=0.012, bulge=0.005, jh=0.05, jw=0.1, wob=0.005, tone=0.06)
    keep = 0.75 * L.noise(1.3, beta=2.6) + 0.10 * L.noise(0.25, beta=2.4) + (L.Y - 0.2) * 1.3 + 0.95
    fall = 1 - smoothstep(-0.02, 0.02, keep)
    L.put(fall, br[0], br[1] - 0.022, 0.95, 0.8)
    L.shade(np.clip(fall - blur(fall, 1.5), 0, 1) * 2.5, 0.4)
    ck = cracks(L, 26, 0.9, 0.003, 0.8)
    L.put(ck * (1 - fall) * 0.7, rgb(104, 62, 42), None, None, 0.7)
    L.hgt = L.hgt - 0.004 * ck
    for kk, opens in RD_OPENS.items():
        s0 = ((kk - RD_K0) % n) * RD_CH
        for i, (kind, x0, y0, x1, y1) in enumerate(opens):
            x0, x1 = x0 + s0, x1 + s0
            wob = 0.012 * L.noise(0.3, beta=2.0)
            sur = L.rect(x0 - 0.15 + wob, y0 - (0.14 if kind == "win" else 0.3) + wob, x1 + 0.15 + wob, y1 + 0.30 + wob, 1.5)  # limewash round it
            L.put(sur * (0.82 + 0.1 * L.noise(0.2, beta=1.5).clip(-1, 1)), LIME * (1 + 0.04 * L.noise(0.06, beta=1.2))[..., None])
            W_ = Layer(L.wm, L.hm, L.ppm, 510 + (kk % n) * 2 + i)
            lw, _ = boards(W_, True, 0.14, rgb(64, 46, 34), rgb(132, 100, 70), 0.002, 0.4, rgb(140, 130, 118), 0.2, phase=-y1)
            lin = L.rect(x0 - 0.12, y1, x1 + 0.12, y1 + 0.13, 0.6)  # a pole for a lintel
            L.put(lin, lw[0], 0.014 + lw[1], 0.85, 1.0)
            L.shade(np.clip(blur(lin, 1.5) - lin, 0, 1) * 2, 0.35)
            if kind == "win":
                L.tint(L.rect(x0, y0 - 0.45, x1, y0, 5.0) * smoothstep(y0 - 0.5, y0, L.Y), rgb(150, 100, 70), 0.3)
                window(L, x0, y0, x1, y1, rgb(96, 72, 50), 0.05, 2, 1, 0.03, sky=0.45)
            else:
                plank_door(L, x0, y0, x1, y1, rgb(62, 44, 30), rgb(146, 112, 78), 0.13, ledges=True, grey=0.35, cgrey=rgb(150, 142, 130), seed=60)
                L.tint(smoothstep(0.55, 0.0, L.Y - y0) * L.rect(x0, y0, x1, y1, 0.6) * (0.6 + 0.4 * L.noise(0.1, 0.3, 1.5).clip(-1, 1)), rgb(150, 104, 72), 0.5)  # dust up the door
    foot(L, rgb(170, 116, 76), 0.42, 0.5)
    L.shade(smoothstep(1.7, hw, L.Y), 0.22, 0.5)  # under the eaves
    half = L.w // 2
    for key, a, b in (("wallA", 0, half), ("wallB", half, L.w)):
        H = Layer((b - a) / ppm, L.hm, ppm, 0)
        H.col, H.hgt, H.rough, H.ao = L.col[:, a:b], L.hgt[:, a:b], L.rough[:, a:b], L.ao[:, a:b]
        atl.add(key, H)
    # The roof, half of the way round it (it is laid twice): the eave at the bottom, the apex at the top.
    L = Layer(math.pi * c["re"], 3.45, 100, 520)
    mt, sh = thatch(L, 0.46)
    L.mat(np.ones_like(L.hgt), mt)
    L.ao = L.ao * (1 - 0.45 * sh)
    damp = smoothstep(0.9, 0.0, L.Y + 0.25 * L.noise(0.5, beta=2.0))
    L.tint(damp, rgb(96, 84, 64), 0.4)  # the eaves stay wet longest
    rot = smoothstep(1.0, 2.0, L.noise(0.12, 2.2, 1.8)) * smoothstep(3.2, 1.0, L.Y)
    L.tint(rot, rgb(70, 62, 50), 0.45)  # black runs where the rain has rotted it
    L.tint(smoothstep(1.6, 3.2, L.Y) * (0.6 + 0.4 * L.noise(0.8, beta=2.0).clip(-1, 1)), rgb(226, 204, 150), 0.22)  # bleached towards the top
    atl.add("thatch", L)
    L = Layer(1.3, 0.3, 100, 521)  # the eave's edge: the butts of the grass, end on
    sp, cl = L.noise(0.008, beta=0.3), L.noise(0.06, 0.2, 1.6)
    L.put(np.ones_like(L.hgt), mix(rgb(58, 46, 30), rgb(190, 162, 106), np.clip(0.42 + 0.26 * sp + 0.16 * cl, 0, 1)), 0.004 * sp + 0.01 * cl, 0.92)
    L.shade(smoothstep(0.16, 0.0, L.Y), 0.4)
    L.col = L.col * (1 + 0.12 * smoothstep(0.22, 0.3, L.Y))[..., None]
    atl.add("butts", L)
    L = Layer(1.5, 0.2, 100, 522)  # the ragged ends that hang past the edge: a cut-out
    st = L.noise(0.012, 0.3, 1.0)
    L.put(np.ones_like(L.hgt), mix(STRAW2 * 0.85, STRAW * 0.95, np.clip(0.5 + 0.28 * st + 0.15 * L.noise(0.07, 0.4, 1.5), 0, 1)), 0.004 * st, 0.92)
    ln = np.clip(0.52 + 0.20 * L.noise(0.06, 30.0, 1.4) + 0.24 * L.noise(0.012, 30.0, 0.8), 0.12, 1.0) * L.hm
    L.a = np.clip((ln - (L.hm - L.Y)) * L.ppm * 0.7 + 0.5, 0, 1) * (L.noise(0.01, 30.0, 0.6) > -1.25)
    L.a[:2] = 1
    L.shade(smoothstep(0.1, 0.2, L.hm - L.Y), 0.25)
    atl.add("fringe", L)
    L = Layer(1.2, 1.0, 64, 523)  # under the eaves: the thatch from below, on its poles and laths
    st = L.noise(0.012, 0.4, 1.0)
    L.put(np.ones_like(L.hgt), mix(rgb(60, 48, 32), rgb(134, 110, 74), np.clip(0.5 + 0.3 * st, 0, 1)), 0.003 * st, 0.92)
    lath = L.lines([((0, y), (L.wm, y)) for y in (0.14, 0.42, 0.70, 0.94)], 0.03)
    L.put(lath, rgb(120, 96, 68), 0.02, 0.8)
    pole = L.lines([((x, 0), (x, L.hm)) for x in (0.3, 0.9)], 0.07)
    L.shade(np.clip(blur(pole, 3.0) - pole, 0, 1) * 2, 0.4)
    L.put(pole, rgb(142, 114, 82) * (1 + 0.1 * L.noise(0.02, 0.5, 1.2))[..., None], 0.04, 0.8)
    L.shade(np.ones_like(L.hgt), 0.25, 0.45)
    atl.add("under", L)
    L = Layer(math.pi * c["rc"], 0.78, 72, 524)  # the cap: finer grass, bound round with grass rope
    mt, sh = thatch(L, 0.9, 0.01, 0.01)
    L.mat(np.ones_like(L.hgt), mt)
    L.tint(np.ones_like(L.hgt), rgb(120, 108, 88), 0.3)
    for y in (0.10, 0.36, 0.60):
        rope = L.rect(-1, y - 0.022, L.wm + 1, y + 0.022, 1.0)
        L.shade(np.clip(blur(rope, 2.0) - rope, 0, 1) * 2, 0.35)
        L.put(rope, mix(rgb(84, 64, 42), rgb(164, 134, 90), 0.5 + 0.5 * np.sin((L.X + 1.2 * L.Y) * 2 * math.pi / 0.05)), 0.02, 0.85)
    L.shade(smoothstep(0.05, 0.0, L.Y), 0.4)
    atl.add("cap", L)
    L = Layer(0.6, 0.5, 100, 525)  # the topknot: a sheaf tied at the waist (it runs along X, round Y)
    st = L.noise(0.4, 0.012, 1.0)
    L.put(np.ones_like(L.hgt), mix(STRAW2, STRAW, np.clip(0.5 + 0.3 * st + 0.1 * L.noise(0.5, 0.06, 1.5), 0, 1)), 0.004 * st, 0.9)
    rope = L.rect(0.17, -1, 0.24, 2, 1.0)
    L.put(rope, mix(rgb(84, 64, 42), rgb(164, 134, 90), 0.5 + 0.5 * np.sin((L.Y + 0.8 * L.X) * 2 * math.pi / 0.04)), 0.01, 0.85)
    L.shade(smoothstep(0.08, 0.0, L.X), 0.3)
    atl.add("knot", L)
    L = Layer(1.2, 0.5, 64, 526)  # plain daub: the doorstep
    L.mat(np.ones_like(L.hgt), plaster(L, OCHRE * 0.9, OCHRE2 * 0.9, 0.5, 0.005, 0.008))
    L.put(cracks(L, 4, 0.5, 0.005), rgb(96, 62, 44), None, None, 0.6)
    atl.add("patch", L)
    L = Layer(0.6, 0.42, 64, 527)  # limewashed daub: the reveals
    L.mat(np.ones_like(L.hgt), plaster(L, LIME, LIME * 0.86, 0.4, 0.004, 0.006))
    L.shade(np.ones_like(L.hgt), 0.12, 0.3)
    atl.add("lime", L)
    L = Layer(1.4, 0.72, 64, 528)  # a clay pot, unrolled: fired red, smoke-blackened one side; its mouth's dark along the top
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(172, 98, 60), rgb(140, 76, 48), 0.5, 0.003, 0.004))
    L.tint(smoothstep(0.2, 1.4, L.noise(0.9, beta=2.4)), rgb(52, 40, 34), 0.6)
    for y in (0.40, 0.44):
        L.shade(L.rect(-1, y - 0.006, 3, y + 0.006, 1.0), 0.35)  # scored round the shoulder
    L.shade(smoothstep(0.12, 0.0, L.Y), 0.3)
    L.put(smoothstep(0.655, 0.665, L.Y), rgb(20, 15, 12), None, 0.95, 0.4)
    atl.add("clay", L)


class RoundWall(Wall):
    """A facet of a ring wall: flat, shaded as the round wall it stands for (`turn` radians across `ln` metres)."""

    def __init__(self, *a, ln=1.0, turn=0.0, **kw):
        super().__init__(*a, **kw)
        self.ln, self.turn = ln, turn

    def N(self, u):
        a = (u / self.ln - 0.5) * self.turn
        return self.nd * math.cos(a) + self.ud * math.sin(a)

    def fill(self, poly, opens=()):
        us = sorted({round(min(p[0] for p in poly), 6), round(max(p[0] for p in poly), 6)} | {round(x, 6) for o in opens for x in (o[0], o[2])})
        vlo, vhi = min(p[1] for p in poly), max(p[1] for p in poly)
        for ua, ub in zip(us, us[1:]):
            v = vlo
            for a, b in sorted((o[1], o[3]) for o in opens if o[0] < ub - 1e-6 and o[2] > ua + 1e-6) + [(vhi, vhi)]:
                if a > v + 1e-6:
                    q = [(ua, v), (ub, v), (ub, a), (ua, a)]
                    self.m.poly([self.P(*p) for p in q], [self.T(*p) for p in q], self.nd, [self.N(p[0]) for p in q])
                v = max(v, b)


def lathe(m, reg, prof, n, rep=1, at=(0, 0, 0), fit=False, v0=0.0, sign=1, jit=None, phase=0.0):
    """Turn the profile [(r, y), ...] about the upright through `at` in n sides, smooth round it. The
    region goes round `rep` times, its v along the profile from v0 (`fit`: over the whole of its height).
    sign -1: it is seen from inside or below. jit(j, i) -> (dr, dy) moves ring i's point j."""
    at = V(*at)
    vs = [0.0]
    for (r0, y0), (r1, y1) in zip(prof, prof[1:]):
        vs.append(vs[-1] + math.hypot(r1 - r0, y1 - y0))
    k = reg.hm / vs[-1] if fit else 1.0
    per = n // rep
    d = [V(math.sin(phase + 2 * math.pi * j / n), 0, math.cos(phase + 2 * math.pi * j / n)) for j in range(n + 1)]

    def P(j, i):
        r, y = prof[i]
        dr, dy = jit(j % n, i) if jit else (0.0, 0.0)
        return at + d[j] * (r + dr) + V(0, y + dy, 0)
    for i in range(len(prof) - 1):
        (r0, y0), (r1, y1) = prof[i], prof[i + 1]
        sl = unit(V(y1 - y0, r0 - r1, 0)) * sign  # the profile's normal: (out, up)
        for j in range(n):
            ua, ub = reg.wm * (j % per) / per, reg.wm * (j % per + 1) / per
            nn = [d[j] * sl[0] + V(0, sl[1], 0), d[j + 1] * sl[0] + V(0, sl[1], 0)]
            m.poly([P(j, i), P(j + 1, i), P(j + 1, i + 1), P(j, i + 1)],
                   [reg.uv(ua, v0 + vs[i] * k), reg.uv(ub, v0 + vs[i] * k), reg.uv(ub, v0 + vs[i + 1] * k), reg.uv(ua, v0 + vs[i + 1] * k)],
                   nn[0] + nn[1], [nn[0], nn[1], nn[1], nn[0]])


def rondavel_build(R):
    c = RD
    rw, n, hw, pl, po = c["rw"], c["n"], c["hw"], c["plinth"], c["pout"]
    turn = 2 * math.pi / n
    b = Mesh(51)  # the wall, built true, then pushed out of true as a wall raised by eye is
    for k in range(n):
        kk = k if k <= n // 2 else k - n
        idx = (k - RD_K0) % n
        reg, uoff = (R["wallA"], idx * RD_CH) if idx < n // 2 else (R["wallB"], (idx - n // 2) * RD_CH)
        ph = k * turn
        e0, e1 = V(math.sin(ph - turn / 2), 0, math.cos(ph - turn / 2)), V(math.sin(ph + turn / 2), 0, math.cos(ph + turn / 2))
        w = RoundWall(b, reg, e0 * rw, (math.cos(ph), 0, -math.sin(ph)), (math.sin(ph), 0, math.cos(ph)), uoff=uoff, ln=RD_CH, turn=turn)
        opens = RD_OPENS.get(kk, [])
        door = any(o[0] == "door" for o in opens)
        w.fill([(0, 0 if door else pl + 0.06), (RD_CH, 0 if door else pl + 0.06), (RD_CH, hw), (0, hw)], [o[1:] for o in opens])
        for kind, u0, v0, u1, v1 in opens:
            w.opening(u0, v0, u1, v1, 0.2 if kind == "win" else 0.13, R["lime"])
        up = V(0, 1, 0)
        if not door:  # the foot of the wall stands out a little, its top weathered off
            a0, a1 = e0 * (rw + po), e1 * (rw + po)
            b.poly([a0, a1, a1 + up * pl, a0 + up * pl], [w.T(0, 0), w.T(RD_CH, 0), w.T(RD_CH, pl), w.T(0, pl)], e0 + e1, [e0, e1, e1, e0])
            n0, n1 = unit(e0 + up), unit(e1 + up)
            b.poly([a0 + up * pl, a1 + up * pl, e1 * rw + up * (pl + 0.06), e0 * rw + up * (pl + 0.06)],
                   [w.T(0, pl), w.T(RD_CH, pl), w.T(RD_CH, pl + 0.06), w.T(0, pl + 0.06)], n0 + n1, [n0, n1, n1, n0])
        else:  # and stops either side of the door
            for e, u, sg in ((e0, 0.02, 1), (e1, RD_CH - 0.02, -1)):
                b.poly([e * rw, e * (rw + po), e * (rw + po) + up * pl, e * rw + up * (pl + 0.06)], [w.T(u, 0), w.T(u + 0.04 * sg, 0), w.T(u + 0.04 * sg, pl), w.T(u, pl + 0.06)],
                       w.ud * sg)
    m = Mesh(52)

    def untrue(p):
        th = math.atan2(p[0], p[2])
        k = 1 + 0.010 * math.sin(3 * th + 0.7) + 0.006 * math.sin(5 * th + 2.1) - 0.010 * p[1]
        return np.array([p[0] * k, p[1], p[2] * k])
    m.merge(b, untrue)
    m.box(R["patch"], (-0.56, 0, rw - 0.1), (0.56, 0.085, rw + 0.42), None, skip="-y-z")  # the doorstep
    # The roof. Its edge is cut by hand: no two bundles end alike.
    nr = c["nr"]
    rng = np.random.default_rng(53)
    ed = np.stack([rng.uniform(-0.04, 0.04, nr), rng.uniform(-0.03, 0.03, nr)], 1) + \
        np.stack([0.03 * np.sin(np.arange(nr) * 2 * math.pi / nr * 3 + 1.0), 0.025 * np.sin(np.arange(nr) * 2 * math.pi / nr * 2 + 0.3)], 1)
    sag = np.stack([rng.uniform(-0.02, 0.02, (4, nr)), rng.uniform(-0.025, 0.025, (4, nr))], -1)
    re, ye, rb, yb, rc, yc = c["re"], c["ye"], c["rb"], c["yb"], c["rc"], c["yc"]
    top = [(re, ye), (1.95, ye + 0.90 + 0.06), (1.05, ye + 1.80 + 0.05), (0.50, ye + 2.35)]
    lathe(m, R["thatch"], top, nr, 2, v0=0.02, jit=lambda j, i: tuple(ed[j]) if i == 0 else (tuple(sag[i, j]) if i < 3 else (0, 0)))
    lathe(m, R["butts"], [(rb, yb), (re, ye)], nr, 8, fit=True, jit=lambda j, i: (ed[j][0] * (0.7 if i == 0 else 1), ed[j][1]))
    lathe(m, R["under"], [(rb, yb), (2.08, yb + rb - 2.08)], nr, 16, fit=True, sign=-1, jit=lambda j, i: (ed[j][0] * 0.7, ed[j][1]) if i == 0 else (0, 0))
    # The ragged ends: past the top of the edge, down the slope; and hanging from the foot of it.
    fr = R["fringe"]
    d = [V(math.sin(2 * math.pi * j / nr), 0, math.cos(2 * math.pi * j / nr)) for j in range(nr + 1)]
    for j in range(nr):
        j1 = (j + 1) % nr
        for r0, y0, k, (dr, dy), ln in ((re, ye, 1.0, (0.72, -0.69), 0.15), (rb, yb, 0.7, (0.42, -0.91), 0.16)):
            a0, a1 = d[j] * (r0 + ed[j][0] * k) + V(0, y0 + ed[j][1], 0), d[j + 1] * (r0 + ed[j1][0] * k) + V(0, y0 + ed[j1][1], 0)
            l0, l1 = ln * (1 + 6 * ed[j][1]), ln * (1 + 6 * ed[j1][1])
            q0, q1 = a0 + (d[j] * dr + V(0, dy, 0)) * l0, a1 + (d[j + 1] * dr + V(0, dy, 0)) * l1
            w_ = min(np.linalg.norm(a1 - a0), fr.wm)
            u0 = m.rng.uniform(0, fr.wm - w_)
            nn = [unit(d[j] * -dy + V(0, dr, 0)), unit(d[j + 1] * -dy + V(0, dr, 0))]
            m.poly([q0, q1, a1, a0], [fr.uv(u0, 0), fr.uv(u0 + w_, 0), fr.uv(u0 + w_, fr.hm), fr.uv(u0, fr.hm)], nn[0] + nn[1], [nn[0], nn[1], nn[1], nn[0]])
    # The cap over the apex, and the topknot.
    lathe(m, R["cap"], [(rc - 0.03, yc - 0.09), (rc, yc)], 12, 2, v0=0.0)
    lathe(m, R["cap"], [(rc, yc), (0.34, yc + 0.27), (0.11, yc + 0.50)], 12, 2, v0=0.09)
    kn = R["knot"]
    for (r0, y0, u0), (r1, y1, u1) in (((0.11, yc + 0.44, 0.0), (0.07, yc + 0.62, 0.2)), ((0.07, yc + 0.62, 0.2), (0.125, yc + 0.76, 0.36)), ((0.125, yc + 0.76, 0.36), (0.045, yc + 1.0, 0.6))):
        sl = unit(V(y1 - y0, r0 - r1, 0))
        for j in range(8):
            dj = [V(math.sin(2 * math.pi * (j + i) / 8), 0, math.cos(2 * math.pi * (j + i) / 8)) for i in (0, 1)]
            nn = [dj[0] * sl[0] + V(0, sl[1], 0), dj[1] * sl[0] + V(0, sl[1], 0)]
            m.poly([dj[0] * r0 + V(0, y0, 0), dj[1] * r0 + V(0, y0, 0), dj[1] * r1 + V(0, y1, 0), dj[0] * r1 + V(0, y1, 0)],
                   [kn.uv(u0, kn.hm * j / 8), kn.uv(u0, kn.hm * (j + 1) / 8), kn.uv(u1, kn.hm * (j + 1) / 8), kn.uv(u1, kn.hm * j / 8)], nn[0] + nn[1], [nn[0], nn[1], nn[1], nn[0]])
    bt = R["butts"]
    m.poly([V(0.045 * math.sin(2 * math.pi * j / 8), yc + 1.0, 0.045 * math.cos(2 * math.pi * j / 8)) for j in range(8)],
           [bt.uv(0.65 + 0.045 * math.sin(2 * math.pi * j / 8), 0.15 + 0.045 * math.cos(2 * math.pi * j / 8)) for j in range(8)], (0, 1, 0))
    # Clay pots by the door.
    cl = R["clay"]
    for x, z, s in ((1.12, 2.62, 1.0), (1.62, 2.34, 0.7)):
        pot = [(0.12 * s, 0), (0.26 * s, 0.2 * s), (0.25 * s, 0.4 * s), (0.13 * s, 0.56 * s), (0.155 * s, 0.62 * s)]
        lathe(m, cl, pot, 8, 1, at=(x, 0, z), v0=0.0)
        m.poly([V(x + 0.13 * s * math.sin(2 * math.pi * j / 8), 0.57 * s, z + 0.13 * s * math.cos(2 * math.pi * j / 8)) for j in range(8)],
               [cl.uv(0.7 + 0.2 * math.sin(2 * math.pi * j / 8), 0.695 + 0.02 * math.cos(2 * math.pi * j / 8)) for j in range(8)], (0, 1, 0))
    return m


BUILDINGS["rondavel"] = (rondavel_paint, rondavel_build)


# ----------------------------------------------------------------------------------------------
# far twins: <name>_far.glb, what the game draws of a house from far off (core/meshes.cpp takes it for
# the house's far stand-in). A few dozen flat-coloured triangles, the way the plain models are made (a
# primitive per colour, its material's baseColorFactor): the walls, the roof, the chimney and whatever
# else gives the house its outline. Each piece's colour is the mean of the atlas over the part of the
# full model it stands for, so the far house is the near one's colours.
# ----------------------------------------------------------------------------------------------
FAR_BUDGET = 60


class Far:
    def __init__(self, name, m):
        alb = np.asarray(Image.open(os.path.join(TEX, name + "_albedo.jpg")).convert("RGB"), np.float64) / 255.0
        self.alb = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
        P = np.array(m.verts, float)[np.array(m.tris)]  # (n, 3, 3)
        gn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
        area = np.linalg.norm(gn, axis=1) / 2
        uv = np.array(m.uvs, float)  # (n, 3, 2), in the image's own sense (v down)
        # Points all over every triangle (a wall is a few big ones, painted whole): where, facing, colour, share.
        K = 48
        r = np.random.default_rng(7).random((K, 2))
        r = np.where(r.sum(1, keepdims=True) > 1, 1 - r, r)
        w = np.concatenate([1 - r.sum(1, keepdims=True), r], 1)  # (K, 3) barycentric
        self.pt = np.einsum("kj,njc->nkc", w, P).reshape(-1, 3)
        px = np.clip((np.einsum("kj,njc->nkc", w, uv) * S).astype(int), 0, S - 1).reshape(-1, 2)
        self.pcol = self.alb[px[:, 1], px[:, 0]]
        self.pny = np.repeat(gn[:, 1] / np.maximum(area * 2, 1e-12), K)
        self.pw = np.repeat(area / K, K)
        self.groups = []  # (key, linear colour, [triangles])

    def colour(self, lo=(-99, -99, -99), hi=(99, 99, 99), ny=(-0.3, 0.3)):
        """The mean (linear) colour of the full model's surface within the box lo..hi where its normal's
        y is within `ny`, by area."""
        c = self.pt
        k = np.all(c >= np.array(lo), 1) & np.all(c <= np.array(hi), 1) & (self.pny >= ny[0]) & (self.pny <= ny[1])
        assert k.any(), "far colour: nothing in %s..%s" % (lo, hi)
        return (self.pcol[k] * self.pw[k, None]).sum(0) / self.pw[k].sum()

    def group(self, key, col):
        self.groups.append((key, [float(v) for v in col], []))
        return self.groups[-1][2]

    @staticmethod
    def poly(g, pts, out):
        pts = [np.asarray(p, float) for p in pts]
        n = np.zeros(3)
        for a, b in zip(pts, pts[1:] + pts[:1]):
            n += np.cross(a, b)
        if np.dot(n, out) < 0:
            pts = pts[::-1]
        for i in range(1, len(pts) - 1):
            g.append((pts[0], pts[i], pts[i + 1]))

    @classmethod
    def box(cls, g, lo, hi, skip="-y"):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        for a in range(3):
            for sgn, tag in ((-1, "-"), (1, "+")):
                if tag + "xyz"[a] in skip:
                    continue
                b, d = [i for i in range(3) if i != a]
                q = []
                for (ub, ud) in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = np.array(lo)
                    p[a] = hi[a] if sgn > 0 else lo[a]
                    p[b], p[d] = (hi[b] if ub else lo[b]), (hi[d] if ud else lo[d])
                    q.append(p)
                out = np.zeros(3)
                out[a] = sgn
                cls.poly(g, q, out)

    @classmethod
    def roof(cls, top, under, gable, axis, half, over, y_wall, pitch, l0, l1, thick, w0, w1):
        """A pitched roof as gable_roof() lays it (its top and its underside), and the two gables of the
        walls beneath it, which stand at w0 and w1 along the ridge."""
        t = math.tan(pitch)
        P = (lambda s, y, l: V(s, y, l)) if axis == "z" else (lambda s, y, l: V(l, y, -s))
        yr, ye, tv = y_wall + half * t, y_wall - over * t, thick / math.cos(pitch)
        for s in (1, -1):
            q = [P(s * (half + over), ye + tv, l0), P(s * (half + over), ye + tv, l1), P(0, yr + tv, l1), P(0, yr + tv, l0)]
            n = P(s * math.sin(pitch), math.cos(pitch), 0)
            cls.poly(top, q, n)
            cls.poly(under, [p - V(0, tv, 0) for p in q], -n)
        for l, sg in ((w0, -1), (w1, 1)):
            cls.poly(gable, [P(-half, y_wall, l), P(half, y_wall, l), P(0, yr, l)], P(0, 0, sg) if axis == "z" else V(sg, 0, 0))

    def write(self, name):
        import json
        import struct
        blob, views, accs, mats, prims = b"", [], [], [], []
        for key, col, tris in self.groups:
            pos = np.array(tris, np.float32).reshape(-1, 3)
            views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": pos.nbytes, "target": 34962})
            accs.append({"bufferView": len(views) - 1, "componentType": 5126, "count": len(pos), "type": "VEC3",
                         "min": [float(v) for v in pos.min(0)], "max": [float(v) for v in pos.max(0)]})
            blob += pos.tobytes()
            mats.append({"name": key, "pbrMetallicRoughness": {"baseColorFactor": [round(v, 4) for v in col] + [1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9}})
            prims.append({"attributes": {"POSITION": len(accs) - 1}, "material": len(mats) - 1, "mode": 4})
        j = {"asset": {"version": "2.0", "generator": "build_buildings.py"}, "scene": 0, "scenes": [{"nodes": [0]}],
             "nodes": [{"mesh": 0, "name": name + "_far"}], "meshes": [{"name": name + "_far", "primitives": prims}],
             "materials": mats, "accessors": accs, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
        js = json.dumps(j, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        path = os.path.join(MODEL_DIR, name + "_far.glb")
        with open(path, "wb") as f:
            f.write(struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + 8 + len(blob)))
            f.write(struct.pack("<I4s", len(js), b"JSON") + js)
            f.write(struct.pack("<I4s", len(blob), b"BIN\0") + blob)
        print("wrote", path, "tris", sum(len(t) for _, _, t in self.groups))


def chalet_far(f):
    c = CH
    hx, hz, y1, y2 = c["hx"], c["hz"], c["y1"], c["y2"]
    f.box(f.group("render", f.colour((-hx - 0.1, 0, -hz - 0.1), (hx + 0.1, y1 - 0.1, hz + 0.1))), (-hx, 0, -hz), (hx, y1, hz), "-y+y")
    larch = f.group("larch", f.colour((-hx - 0.1, y1 + 0.1, -hz - 0.1), (hx + 0.1, 9, hz + 0.1)))
    f.box(larch, (-hx, y1, -hz), (hx, y2, hz), "-y+y")
    f.roof(f.group("shingles", f.colour(lo=(-9, y2 - 1, -9), ny=(0.5, 1))), f.group("eaves", f.colour(lo=(-9, y2 - 1, -9), ny=(-1, -0.5))), larch,
           "z", hx, c["over"], y2, c["pitch"], c["l0"], c["l1"], c["thick"], -hz, hz)
    f.box(f.group("balcony", f.colour((-9, y1 - 0.2, hz + 0.1), (9, y1 + 1.2, 9), (-1, 1))), (-3.42, y1 - 0.1, hz), (3.42, y1 + 1.0, 3.62), "-z+y")
    f.box(f.group("chimney", f.colour((-2.0, 5.3, -1.4), (-1.3, 9, -0.6))), (-1.95, 5.0, -1.3), (-1.37, 6.9, -0.72))


def cabin_far(f):
    c = CB
    hx, z0, z1, y2 = c["hx"], c["z0"], c["z1"], c["y2"]
    logs = f.group("logs", f.colour((-hx - 0.4, 0, z0 - 0.1), (hx + 0.4, 9, z1 + 0.4)))
    f.box(logs, (-hx, 0, z0), (hx, y2, z1), "-y+y")
    f.roof(f.group("snow", f.colour(lo=(-9, 2, -9), ny=(0.5, 1))), f.group("eaves", f.colour(lo=(-9, 2, -9), ny=(-1, -0.5))), logs,
           "z", hx, c["over"], y2, c["pitch"], c["l0"], c["l1"], c["thick"] + 0.25, z0, z1)
    f.box(f.group("chimney", f.colour((-0.7, 0, -9), (0.7, 5.7, z0 - 0.1))), (-0.5, 0, z0 - 0.6), (0.5, 5.84, z0 - 0.02))
    f.poly(f.group("deck", f.colour((-9, 0, z1), (9, 0.3, 9), (0.5, 1))), [(-hx - 0.1, 0.15, z1), (hx + 0.1, 0.15, z1), (hx + 0.1, 0.15, c["l1"] - 0.1), (-hx - 0.1, 0.15, c["l1"] - 0.1)], (0, 1, 0))


def cottage_far(f):
    c = CT
    hx, hz, y2 = c["hx"], c["hz"], c["y2"]
    stone = f.group("stone", f.colour((-hx - 0.05, 0, -hz - 0.05), (hx + 0.05, 5.3, hz + 0.05)))
    f.box(stone, (-hx, 0, -hz), (hx, y2, hz), "-y+y")
    slate = f.group("slate", f.colour(lo=(-hx - 0.2, y2 - 0.5, -9), ny=(0.5, 1)))
    f.roof(slate, f.group("eaves", f.colour(lo=(-hx - 0.2, y2 - 0.5, -9), ny=(-1, -0.5))), stone,
           "x", hz, c["over"], y2, c["pitch"], -hx - c["verge"], hx + c["verge"], c["thick"], -hx, hx)
    f.box(f.group("brick", f.colour((hx - 0.7, 5.4, -0.6), (hx + 0.1, 6.5, 0.6))), (hx - 0.56, 4.4, -0.46), (hx + 0.02, 6.6, 0.46))
    xa, xb, za, zb, ya, yb = -hx - 1.25, -hx, -2.0, 0.2, 1.88, 2.52
    f.box(f.group("leanto", f.colour((-9, 0, -9), (-hx - 0.05, 9, 9))), (xa, 0, za), (xb, ya, zb), "-y+y+x")
    f.poly(slate, [(xa - 0.15, ya - 0.08, za - 0.1), (xa - 0.15, ya - 0.08, zb + 0.1), (xb, yb, zb + 0.1), (xb, yb, za - 0.1)], (-0.4, 1, 0))


def adobe_far(f):
    c = AD
    hx, hz, top = c["hx"], c["hz"], c["top"]
    mud = f.group("mud", f.colour((-hx - 0.1, 0, -hz - 0.1), (hx + 0.1, 9, hz + 0.1)))
    f.box(mud, (-hx, 0, -hz), (hx, top, hz), "-y+y")
    f.box(mud, (-2.0, top, -1.55), (-1.5, 3.95, -1.05))
    f.poly(f.group("roof", f.colour((-hx, 2.8, -hz), (hx, 9, hz), (0.5, 1))), [(-hx, top, -hz), (hx, top, -hz), (hx, top, hz), (-hx, top, hz)], (0, 1, 0))
    f.box(f.group("portal", f.colour((-9, 2.0, hz + 0.2), (9, 2.8, 9), (-1, 1))), (-2.3, 2.2, hz), (2.3, 2.66, c["zf"] + 0.14), "-z")
    f.box(f.group("horno", f.colour((2.7, 0, 0.4), (4.4, 1.3, 2.1), (-1, 1))), (3.55 - 0.62, 0, 1.25 - 0.62), (3.55 + 0.62, 1.1, 1.25 + 0.62))


def rondavel_far(f):
    c = RD
    rw, re, ye, hw, N = c["rw"], c["re"] + 0.05, c["ye"] - 0.05, c["hw"] - 0.05, 10
    d = [V(math.sin(2 * math.pi * (j + 0.5) / N), 0, math.cos(2 * math.pi * (j + 0.5) / N)) for j in range(N + 1)]
    up = V(0, 1, 0)
    mud = f.group("mud", f.colour((-9, 0.5, -9), (9, 1.9, 9)))
    thatch_ = f.group("thatch", f.colour(lo=(-9, ye + 0.1, -9), ny=(0.3, 1)))
    eaves = f.group("eaves", f.colour(lo=(-9, 1.6, -9), hi=(9, ye + 0.2, 9), ny=(-1, -0.05)))
    for j in range(N):
        f.poly(mud, [d[j] * rw, d[j + 1] * rw, d[j + 1] * rw + up * hw, d[j] * rw + up * hw], d[j] + d[j + 1])
        f.poly(thatch_, [d[j] * re + up * ye, d[j + 1] * re + up * ye, up * (c["yc"] + 0.75)], d[j] + d[j + 1] + up)
        f.poly(eaves, [d[j] * re + up * ye, d[j + 1] * re + up * ye, d[j + 1] * rw + up * hw, d[j] * rw + up * hw], (d[j] + d[j + 1]) * 0.3 - up)
    z = rw * math.cos(math.pi / N) + 0.03
    f.poly(f.group("door", f.colour((-0.36, 0.15, rw - 0.4), (0.36, 1.85, rw + 0.2), (-1, 1))), [(-0.39, 0.08, z), (0.39, 0.08, z), (0.39, 1.9, z), (-0.39, 1.9, z)], (0, 0, 1))


FAR = {"chalet": chalet_far, "cabin": cabin_far, "cottage": cottage_far, "adobe": adobe_far, "rondavel": rondavel_far}


def write_far(name, m):
    f = Far(name, m)
    FAR[name](f)
    assert sum(len(t) for _, _, t in f.groups) <= FAR_BUDGET
    f.write(name)


if __name__ == "__main__":
    main()
