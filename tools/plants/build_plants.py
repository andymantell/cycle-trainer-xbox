# build_plants.py - builds the textured plant models and their texture atlases: the "Red rock canyon"
# desert plants and the temperate green plants (spruce, meadow flowers, bush, grass tuft, fern) that
# the Alpine biome and others share.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_plants.py              # textures + models + previews
#     python3 -I tools/plants/build_plants.py textures     # only the atlases
#     python3 -I tools/plants/build_plants.py models       # only the .glb files
#     python3 -I tools/plants/build_plants.py previews     # only the preview renders (needs the two above)
#     python3 -I tools/plants/build_plants.py pine fern_0  # any step, only for these atlases / models
#
# Output (relative to the repo root):
#     game/assets/models/<name>.glb                 cactus_0/1, scrub_0/1, drygrass_0/1,
#                                                   pine_0/1/2, flowers_0/1, bush_0/1, tuft_0/1, fern_0/1
#     game/assets/plants/textures/<atlas>_{albedo.jpg,normal.png,rough.jpg,mask.png}
#                                                   atlas = cactus, scrub, drygrass, pine, flowers, bush,
#                                                   grass (the tufts), fern (1024x1024)
#     game/assets/plants/previews/<name>.png        Cycles previews of the exported .glb + textures
#
# Triangle budgets (hard limits, the game bakes hundreds of these into static meshes):
#     cactus <= 500, scrub <= 350, drygrass <= 48. Ribs and spines of the cactus live in the
#     albedo + normal map, the geometry is a plain 12/8-sided tube. Scrub and grass are alpha-tested cards.
#     pine <= 900 (trunk + tiers of bough cards), flowers <= 240, bush <= 240, tuft <= 80, fern <= 120.
# Each material's baseColorFactor is the mean linear colour of the opaque texels of its albedo
# (the game uses it for far stand-ins), so build the textures before the models.
#
# Conventions: Y up, metres, origin at the base centre on the ground. One mesh / one primitive per
# .glb with POSITION, NORMAL, TEXCOORD_0, triangulated, material "plant:<atlas>", no images embedded.
# Normal maps are tangent space, DirectX convention (green = +Y down). All UVs stay inside [0,1].
# Everything is procedural (numpy painting + generated geometry); all random seeds are fixed, so the
# build is deterministic. Then check with:  python3 -I tools/plants/check_plants.py
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "game", "assets", "plants")
MODEL_DIR = os.path.join(ROOT, "game", "assets", "models")  # the .glb files go with the other models
TEX = os.path.join(OUT, "textures")
PREV = os.path.join(OUT, "previews")
SIZE = 1024
SS = 2  # supersampling factor used while painting

# Cactus skin atlas scale, shared by the texture painter and the mesh UVs:
# the atlas holds 4 ribs across (U) and CACTUS_VP metres of rib along V.
CACTUS_RIBW = 0.112
CACTUS_VP = 0.78
CACTUS_AREOLES = 24  # spine clusters per rib per V period


# ----------------------------------------------------------------------------------------------
# painting helpers
# ----------------------------------------------------------------------------------------------
def rgb(r, g, b):
    return np.array([r, g, b], np.float32) / 255.0


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def fbm(rng, h, w, beta=2.0, fmin=1.0, sx=1.0, sy=1.0):
    """Tileable fractal noise (zero mean, unit std) from a random-phase 1/f spectrum."""
    fy = np.fft.fftfreq(h)[:, None] * h * sy
    fx = np.fft.rfftfreq(w)[None, :] * w * sx
    f = np.sqrt(fx * fx + fy * fy)
    amp = np.where(f >= fmin, np.maximum(f, 1e-6) ** (-beta / 2.0), 0.0)
    amp[0, 0] = 0.0
    spec = amp * np.exp(2j * np.pi * rng.random((h, w // 2 + 1)))
    n = np.fft.irfft2(spec, s=(h, w))
    n -= n.mean()
    n /= n.std() + 1e-9
    return n.astype(np.float32)


def blur(a, sigma):
    """Gaussian blur (wrapping) through the FFT."""
    h, w = a.shape[:2]
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.rfftfreq(w)[None, :]
    k = np.exp(-2 * (np.pi * sigma) ** 2 * (fx * fx + fy * fy))
    if a.ndim == 3:
        return np.stack([blur(a[..., i], sigma) for i in range(a.shape[2])], -1)
    return np.fft.irfft2(np.fft.rfft2(a) * k, s=(h, w)).astype(np.float32)


def down(a, f=SS):
    h, w = a.shape[:2]
    return a.reshape(h // f, f, w // f, f, *a.shape[2:]).mean(axis=(1, 3))


def bleed(col, alpha):
    """Push-pull fill of the colour under alpha == 0 so mips do not pick up a dark halo."""
    if col.shape[0] == 1:
        return col
    pm = col * alpha[..., None]
    pm2, a2 = down(pm, 2), down(alpha, 2)
    c2 = bleed(pm2 / np.maximum(a2, 1e-6)[..., None] * (a2 > 1e-6)[..., None], np.minimum(a2 * 4.0, 1.0))
    up = np.repeat(np.repeat(c2, 2, 0), 2, 1)
    return pm + (1 - alpha[..., None]) * up


def normal_map(height, strength, wrap):
    """Tangent-space normal map, DirectX convention: R = -dh/dx, G = -dh/d(row), image row 0 on top."""
    if wrap:
        gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * 0.5
        gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * 0.5
    else:
        gy, gx = np.gradient(height)
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(height)], -1)
    return n


def encode_normal(n):
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    return np.clip(n * 0.5 + 0.5, 0, 1)


def save_rgb(path, a, quality=None):
    im = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    if quality:
        im.save(path, quality=quality, subsampling=0)
    else:
        im.save(path, optimize=True)


class Canvas:
    """RGBA + height + roughness canvas with antialiased 'over' stamps. Units * (sx, sy) = pixels."""

    def __init__(self, w, h, sx=1.0, sy=1.0, wrap=False):
        self.w, self.h, self.sx, self.sy, self.wrap = w, h, sx, sy, wrap
        self.pxs = math.sqrt(sx * sy)
        self.rgb = np.zeros((h, w, 3), np.float32)
        self.a = np.zeros((h, w), np.float32)
        self.hgt = np.zeros((h, w), np.float32)
        self.rough = np.zeros((h, w), np.float32)

    def window(self, x0, y0, x1, y1):
        px0, px1 = int(math.floor(x0 * self.sx)) - 1, int(math.ceil(x1 * self.sx)) + 1
        py0, py1 = int(math.floor(y0 * self.sy)) - 1, int(math.ceil(y1 * self.sy)) + 1
        if not self.wrap:
            px0, px1 = max(px0, 0), min(px1, self.w - 1)
            py0, py1 = max(py0, 0), min(py1, self.h - 1)
            if px1 < px0 or py1 < py0:
                return None
        ix, iy = np.arange(px0, px1 + 1), np.arange(py0, py1 + 1)
        x = ((ix + 0.5) / self.sx)[None, :]
        y = ((iy + 0.5) / self.sy)[:, None]
        return np.ix_(iy % self.h, ix % self.w), x, y

    def put(self, sub, cov, col, hgt, rough):
        c = cov[..., None]
        self.rgb[sub] = self.rgb[sub] * (1 - c) + col * c
        self.hgt[sub] = self.hgt[sub] * (1 - cov) + hgt * cov
        self.rough[sub] = self.rough[sub] * (1 - cov) + rough * cov
        a = self.a[sub]
        self.a[sub] = a + cov * (1 - a)

    def capsule(self, a, b, ra, rb, ca, cb, hamp=1.0, rough=0.7, shade=0.2, hbase=0.0):
        r = max(ra, rb)
        win = self.window(min(a[0], b[0]) - r, min(a[1], b[1]) - r, max(a[0], b[0]) + r, max(a[1], b[1]) + r)
        if win is None:
            return
        sub, x, y = win
        dx, dy = b[0] - a[0], b[1] - a[1]
        l2 = dx * dx + dy * dy
        if l2 < 1e-12:
            t = np.zeros(np.broadcast(x, y).shape, np.float32)
            cross = np.zeros_like(t)
        else:
            t = np.clip(((x - a[0]) * dx + (y - a[1]) * dy) / l2, 0, 1)
            cross = ((x - a[0]) * dy - (y - a[1]) * dx) / math.sqrt(l2)
        d = np.hypot(x - (a[0] + t * dx), y - (a[1] + t * dy))
        rr = ra + (rb - ra) * t
        cov = np.clip(0.5 - (d - rr) * self.pxs, 0, 1)
        if not cov.any():
            return
        q = np.clip(d / np.maximum(rr, 1e-9), 0, 1)
        side = np.clip(cross / np.maximum(rr, 1e-9), -1, 1)
        col = (ca + (cb - ca) * t[..., None]) * (1 + shade * side)[..., None]
        self.put(sub, cov, col, hbase + hamp * np.sqrt(1 - q * q), rough)

    def leaf(self, p, ang, length, width, col, hamp=1.0, rough=0.5, shade=0.18, rib=0.12):
        """Lanceolate leaf from base p along direction ang (0 = up, clockwise positive)."""
        dx, dy = math.sin(ang), -math.cos(ang)
        tip = (p[0] + dx * length, p[1] + dy * length)
        r = width * 0.6
        win = self.window(min(p[0], tip[0]) - r, min(p[1], tip[1]) - r, max(p[0], tip[0]) + r, max(p[1], tip[1]) + r)
        if win is None:
            return
        sub, x, y = win
        al = ((x - p[0]) * dx + (y - p[1]) * dy) / length
        ac = (x - p[0]) * dy - (y - p[1]) * dx
        s = np.clip(al, 0, 1)
        hw = width * 0.5 * np.sin(np.pi * s ** 0.75) ** 0.7 + 0.02 * width
        sd = np.maximum(np.abs(ac) - hw, np.maximum(-al, al - 1) * length)
        cov = np.clip(0.5 - sd * self.pxs, 0, 1)
        if not cov.any():
            return
        q = np.clip(ac / np.maximum(hw, 1e-9), -1, 1)
        lum = 1 + shade * q + rib * (1 - np.abs(q)) ** 6 - 0.10 * (1 - s)
        self.put(sub, cov, col * lum[..., None], hamp * (1 - 0.7 * q * q), rough)


def finish_cards(cv, name, nstrength, mask_gain=1.35):
    """Downsample a card canvas and write the four maps of an alpha-tested atlas."""
    a = down(cv.a)
    col = down(cv.rgb) / np.maximum(a, 1e-6)[..., None]  # canvas colour is premultiplied (over black)
    col = bleed(col * (a > 1e-4)[..., None], (a > 1e-4).astype(np.float32) * np.minimum(a * 4, 1))
    rough = down(cv.rough) / np.maximum(a, 1e-6)
    rough = bleed(np.repeat((rough * (a > 1e-4))[..., None], 3, -1), (a > 1e-4).astype(np.float32))[..., 0]
    hgt = blur(cv.hgt, 1.2)
    n = down(normal_map(hgt, nstrength, False))
    n[..., :2] *= smoothstep(0.1, 0.6, a)[..., None]
    save_rgb(os.path.join(TEX, name + "_albedo.jpg"), col, 90)
    save_rgb(os.path.join(TEX, name + "_normal.png"), encode_normal(n))
    save_rgb(os.path.join(TEX, name + "_rough.jpg"), np.repeat(rough[..., None], 3, -1).mean(-1), 90)
    save_rgb(os.path.join(TEX, name + "_mask.png"), np.clip(a * mask_gain, 0, 1))
    return a


# ----------------------------------------------------------------------------------------------
# cactus skin atlas: 4 ribs across, tileable both ways, ridge at each column centre
# ----------------------------------------------------------------------------------------------
def build_cactus_textures():
    rng = np.random.default_rng(1101)
    n = SIZE * SS
    sx = n / (4 * CACTUS_RIBW)
    sy = n / CACTUS_VP
    cv = Canvas(n, n, sx, sy, wrap=True)

    t = ((np.arange(n) + 0.5) / n * 4) % 1.0
    ridge = (1 - np.abs(2 * t - 1))[None, :] * np.ones((n, 1), np.float32)  # 0 valley .. 1 ridge
    ps = ridge ** 0.75
    big = fbm(rng, n, n, 2.4, 1)
    mid = fbm(rng, n, n, 1.6, 6)
    fine = fbm(rng, n, n, 0.9, 40)
    streak = fbm(rng, n, n, 1.6, 4, sx=1.0, sy=7.0)
    scar_n = fbm(rng, n, n, 2.2, 3, sx=1.0, sy=2.0)

    valley, crest = rgb(78, 92, 70), rgb(132, 142, 112)
    col = valley + (crest - valley) * ps[..., None]
    warm, cool = rgb(140, 138, 102), rgb(116, 132, 120)
    hue = np.clip(big * 0.35 + mid * 0.15, -1, 1)[..., None]
    col = np.where(hue > 0, col + (warm - col) * hue * 0.45, col + (cool - col) * (-hue) * 0.45)
    col *= (1 + 0.07 * mid + 0.05 * fine + 0.06 * streak)[..., None]
    # waxy pale bloom on the crests, darker dirt in the valleys
    col += (rgb(150, 160, 135) - col) * (smoothstep(0.55, 1.0, ridge) * (0.25 + 0.12 * mid))[..., None]
    col *= (0.66 + 0.34 * smoothstep(0.0, 0.6, ridge))[..., None]
    # corky tan scars, mostly on the crests
    scar = smoothstep(1.55, 2.0, scar_n + 0.5 * ridge + 0.3 * fine)
    col += (rgb(142, 122, 92) * (1 + 0.1 * fine)[..., None] - col) * (scar * 0.85)[..., None]
    # small pale speckles
    speck = blur((rng.random((n, n)) > 0.9992).astype(np.float32), 1.6) * 40
    col += (rgb(170, 172, 150) - col) * np.clip(speck, 0, 0.6)[..., None]

    cv.rgb[:] = col
    cv.a[:] = 1
    cv.hgt[:] = 0.10 * fine + 0.10 * streak - 0.35 * scar
    cv.rough[:] = 0.56 + 0.05 * mid + 0.04 * fine + 0.3 * scar + 0.08 * (1 - ps)

    # areoles (felt pads) with radiating spines along every crest
    felt_a, felt_b = rgb(176, 166, 144), rgb(104, 92, 76)
    sp_pale, sp_tip, sp_old, sp_new = rgb(196, 188, 166), rgb(150, 136, 116), rgb(120, 114, 104), rgb(128, 92, 70)
    step = CACTUS_VP / CACTUS_AREOLES
    for c in range(4):
        for k in range(CACTUS_AREOLES):
            cx = (c + 0.5) * CACTUS_RIBW + rng.normal(0, 0.0015)
            cy = (k + 0.5) * step + rng.normal(0, 0.002)
            kind = rng.random()
            base_col = sp_old if kind < 0.25 else (sp_new if kind > 0.93 else sp_pale)
            nsp = int(rng.integers(9, 14))
            for i in range(nsp):
                ang = (i + rng.random()) / nsp * 2 * math.pi
                up = -math.cos(ang)  # image up = plant up
                ln = rng.uniform(0.016, 0.034) * (1.0 - 0.3 * max(up, 0))
                e = (cx + math.sin(ang) * ln, cy - math.cos(ang) * ln)
                jit = 1 + rng.normal(0, 0.06)
                cv.capsule((cx, cy), e, 0.00085, 0.0004, base_col * jit, sp_tip * jit, hamp=1.6, rough=0.8, shade=0.12)
            cv.capsule((cx, cy), (cx, cy), 0.0058, 0.0058, felt_a, felt_a, hamp=1.2, rough=0.92, shade=0)
            cv.capsule((cx, cy + 0.0005), (cx, cy + 0.0005), 0.0024, 0.0024, felt_b, felt_b, hamp=1.8, rough=0.92, shade=0)
            for i in range(2):  # short central spines
                ang = rng.uniform(0.6 * math.pi, 1.4 * math.pi)
                ln = rng.uniform(0.006, 0.012)
                cv.capsule((cx, cy), (cx + math.sin(ang) * ln, cy - math.cos(ang) * ln), 0.001, 0.0006,
                           sp_pale, sp_pale * 0.9, hamp=2.2, rough=0.8, shade=0.1)

    hgt = blur(cv.hgt, 1.0)
    nrm = normal_map(hgt, 1.6, True)
    nrm[..., 1] *= sy / sx  # V is less dense than U on this atlas
    # the pleats themselves (the mesh is a plain tube): rounded crest, creased valley
    nrm[..., 0] += (-0.9 * np.cos(np.pi * t))[None, :]
    save_rgb(os.path.join(TEX, "cactus_albedo.jpg"), down(cv.rgb), 90)
    save_rgb(os.path.join(TEX, "cactus_normal.png"), encode_normal(down(nrm)))
    save_rgb(os.path.join(TEX, "cactus_rough.jpg"), down(cv.rough), 90)
    save_rgb(os.path.join(TEX, "cactus_mask.png"), np.ones((SIZE, SIZE), np.float32))


# ----------------------------------------------------------------------------------------------
# scrub (creosote) atlas: 2 whole boughs (stems + leaves) on top, 3 leafy clusters below.
# Rects in final pixels.
# ----------------------------------------------------------------------------------------------
SCRUB_BOUGHS = [(0, 0, 512, 620), (512, 0, 1024, 620)]
SCRUB_CLUSTERS = [(0, 628, 341, 1024), (341, 628, 682, 1024), (682, 628, 1024, 1024)]


def _dir(a):
    return np.array([math.sin(a), -math.cos(a)])


def _inside(p, rect, m):
    return rect[0] + m <= p[0] <= rect[2] - m and rect[1] + m <= p[1] <= rect[3] - m


def _leaf_col(rng):
    dark, light, dry = rgb(64, 76, 42), rgb(112, 120, 62), rgb(146, 128, 76)
    c = dark + (light - dark) * rng.random() ** 1.3
    if rng.random() < 0.06:
        c = dry
    return c * (1 + rng.normal(0, 0.07))


SCRUB_STYLE = dict(step=10.0, tw=(rgb(112, 98, 82), rgb(134, 118, 94), rgb(70, 60, 52)), lspread=(0.6, 1.3),
                   fan=(-0.26, 0.26), llen=(14, 20), lwid=(6.5, 9.0), tip=(-0.7, -0.25, 0.2, 0.65))


def _grow(cv, rng, p, ang, length, w0, depth, rect, leaves, pull, leaf_from=0.0, branch=(0.34, 0.24), st=SCRUB_STYLE):
    """Twig with leaves at the nodes (paired creosote leaflets by default) and recursive side twigs."""
    step = st["step"]
    n = max(2, int(length / step))
    p = np.array(p, float)
    a = ang
    tw_a, tw_b, node = st["tw"]
    for i in range(n):
        a += rng.normal(0, 0.08) - pull * a
        q = p + step * _dir(a)
        if not (_inside(q, rect, 14) or (i < 3 and _inside(q, rect, 1))):
            break
        if st.get("round") and q[1] < (rect[1] + rect[3]) / 2 and math.hypot(
                (q[0] - (rect[0] + rect[2]) / 2) / (rect[2] - rect[0] - 28), (q[1] - (rect[1] + rect[3]) / 2) / (rect[3] - rect[1] - 28)) > 0.5:
            break  # (a rounded crown instead of one cut square by the atlas cell)
        f = i / n
        w = max(2.2, w0 * (1 - 0.6 * f))
        cv.capsule(p, q, w * 0.5, max(2.2, w0 * (1 - 0.6 * (i + 1) / n)) * 0.5, tw_a, tw_b, hamp=1.2, rough=0.86, shade=0.22)
        if i % 5 == 4:
            cv.capsule(q, q, w * 0.6, w * 0.6, node, node, hamp=1.5, rough=0.9)
        if f >= leaf_from and i >= 1 and (i % 2 == 0 or depth > 0):
            for side in (-1, 1):
                la = a + side * rng.uniform(*st["lspread"])
                for d in st["fan"]:
                    leaves.append((q.copy(), la + d + rng.normal(0, 0.08), rng.uniform(*st["llen"]), rng.uniform(*st["lwid"])))
        if depth < 2 and f >= leaf_from * 0.6 and i >= 2 and rng.random() < branch[min(depth, 1)]:
            side = 1 if rng.random() < 0.5 else -1
            _grow(cv, rng, q, a + side * rng.uniform(0.4, 0.9), length * (1 - f) * rng.uniform(0.5, 0.85) + 40,
                  max(2.6, w * 0.6), depth + 1, rect, leaves, pull * 0.3, 0.0, branch, st)
        p = q
    for d in st["tip"]:  # tip tuft
        leaves.append((p.copy(), a + d + rng.normal(0, 0.1), rng.uniform(*st["llen"]), rng.uniform(*st["lwid"])))


def _draw_leaves(cv, rng, leaves, rect, col=_leaf_col, margin=6, rib=0.12):
    for i in rng.permutation(len(leaves)):
        p, a, ln, wd = leaves[i]
        if _inside(p + _dir(a) * ln, rect, margin) and _inside(p, rect, margin):
            cv.leaf(p, a, ln, wd, col(rng), hamp=1.0, rough=rng.uniform(0.45, 0.6), rib=rib)


def build_scrub_textures():
    rng = np.random.default_rng(2202)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    for rect in SCRUB_BOUGHS:
        leaves = []
        base = ((rect[0] + rect[2]) * 0.5, rect[3] - 4)
        for a in np.linspace(-0.55, 0.55, 5):
            b = (base[0] + a * 22 + rng.normal(0, 3), base[1])
            _grow(cv, rng, b, a + rng.normal(0, 0.07), rng.uniform(440, 580), rng.uniform(7.5, 10), 0, rect, leaves,
                  0.0, leaf_from=rng.uniform(0.25, 0.4), branch=(0.13, 0.07))
        _draw_leaves(cv, rng, leaves, rect)
    for rect in SCRUB_CLUSTERS:
        leaves = []
        base = ((rect[0] + rect[2]) * 0.5, rect[3] - 4)
        for a in np.linspace(-0.95, 0.95, 5):
            _grow(cv, rng, base, a + rng.normal(0, 0.1), rng.uniform(220, 380), 5.0, 1, rect, leaves, 0.0,
                  leaf_from=0.12, branch=(0.2, 0.15))
        _draw_leaves(cv, rng, leaves, rect)
    return finish_cards(cv, "scrub", 1.1)


# ----------------------------------------------------------------------------------------------
# dry grass atlas: 2 x 2 clumps (cells 0,1 blades only; 2,3 with seed stalks)
# ----------------------------------------------------------------------------------------------
GRASS_CELLS = [(0, 0, 512, 512), (512, 0, 1024, 512), (0, 512, 512, 1024), (512, 512, 1024, 1024)]


def _blade(cv, rng, base, ang, length, w0, rect, tint, droop=None, nseg=16, taper=1.6, cols=None):
    droop = rng.uniform(0.0, 0.45) if droop is None else droop
    sgn = 1 if ang >= 0 else -1
    p0 = np.array(base, float)
    p1 = p0 + _dir(ang * 0.35) * length * 0.5
    p2 = p0 + _dir(ang + sgn * droop) * length
    for _ in range(12):  # shrink until the tip fits the cell
        if _inside(p2, rect, 9) and _inside(p1, rect, 9):
            break
        p1 = p0 + (p1 - p0) * 0.92
        p2 = p0 + (p2 - p0) * 0.92
    c_base, c_mid, c_tip = cols or (rgb(122, 103, 72), rgb(180, 161, 113), rgb(194, 179, 134))
    prev, prev_c, prev_r = p0, None, None
    for i in range(nseg + 1):
        t = i / nseg
        q = (1 - t) ** 2 * p0 + 2 * t * (1 - t) * p1 + t * t * p2
        c = c_base + (c_mid - c_base) * smoothstep(0.0, 0.3, t)
        c = (c + (c_tip - c) * smoothstep(0.55, 1.0, t)) * tint
        r = max(0.55, w0 * 0.5 * (1 - t ** taper))
        if i:
            cv.capsule(prev, q, prev_r, r, prev_c, c, hamp=1.0, rough=0.74, shade=0.2)
        prev, prev_c, prev_r = q, c, r
    return p0, p1, p2


def _tint(rng):
    k = rng.random()
    if k < 0.14:
        t = np.array([0.86, 0.90, 0.92])  # weathered grey
    elif k < 0.24:
        t = np.array([0.84, 0.90, 0.74])  # a little green left
    elif k < 0.36:
        t = np.array([1.0, 0.92, 0.80])  # rusty
    else:
        t = np.ones(3)
    return (t * (1 + rng.normal(0, 0.07))).astype(np.float32)


def build_drygrass_textures():
    rng = np.random.default_rng(3303)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    for ci, rect in enumerate(GRASS_CELLS):
        cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
        for _ in range(26):  # low thatch
            bx = cx + rng.normal(0, 46)
            ang = float(np.clip(rng.normal(0, 0.8) + (bx - cx) / 120, -1.35, 1.35))
            _blade(cv, rng, (bx, by), ang, rng.uniform(70, 190), rng.uniform(6, 9), rect, _tint(rng) * 0.86)
        jobs = []
        for _ in range(34 if ci < 2 else 26):
            bx = cx + rng.normal(0, 36)
            ang = float(np.clip(rng.normal(0, 0.30) + (bx - cx) / 190, -0.9, 0.9))
            jobs.append(("b", bx, ang, rng.uniform(270, 480)))
        if ci >= 2:
            for _ in range(5):
                bx = cx + rng.normal(0, 22)
                jobs.append(("s", bx, float(rng.normal(0, 0.16)), rng.uniform(400, 490)))
        for i in rng.permutation(len(jobs)):
            kind, bx, ang, ln = jobs[i]
            if kind == "b":
                _blade(cv, rng, (bx, by), ang, ln, rng.uniform(6.5, 10.5), rect, _tint(rng))
            else:
                tint = _tint(rng) * 1.02
                p0, p1, p2 = _blade(cv, rng, (bx, by), ang, ln, 4.2, rect, tint, droop=rng.uniform(0, 0.12), taper=6.0)
                ns = 16
                for j in range(ns):  # seed head: alternating spikelets along the last stretch
                    t = 0.78 + 0.22 * j / (ns - 1)
                    q = (1 - t) ** 2 * p0 + 2 * t * (1 - t) * p1 + t * t * p2
                    tan = 2 * (1 - t) * (p1 - p0) + 2 * t * (p2 - p1)
                    a = math.atan2(tan[0], -tan[1]) + (1 if j % 2 else -1) * rng.uniform(0.25, 0.6)
                    cv.leaf(q, a, rng.uniform(15, 24), rng.uniform(5.5, 7.5), rgb(192, 177, 138) * tint,
                            hamp=1.0, rough=0.8, shade=0.15, rib=0.0)
    return finish_cards(cv, "drygrass", 0.9)


# ----------------------------------------------------------------------------------------------
# geometry (all in glTF space: Y up, metres; UV origin top-left like the image)
# ----------------------------------------------------------------------------------------------
def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v) + 1e-12)


class MeshBuilder:
    def __init__(self):
        self.verts, self.tris, self.uvs, self.nrm = [], [], [], []

    def vert(self, p):
        self.verts.append(tuple(float(x) for x in p))
        return len(self.verts) - 1

    def tri(self, idx, uv, nrm):
        self.tris.append(tuple(idx))
        self.uvs.append([tuple(u) for u in uv])
        self.nrm.append([tuple(unit(n)) for n in nrm])

    def quad(self, pts, uv, nrm):
        i = [self.vert(p) for p in pts]
        self.tri((i[0], i[1], i[2]), (uv[0], uv[1], uv[2]), (nrm[0], nrm[1], nrm[2]))
        self.tri((i[0], i[2], i[3]), (uv[0], uv[2], uv[3]), (nrm[0], nrm[2], nrm[3]))


def cell_uv(rect, fx, fy, inset=2.0):
    """UV of fractional position (fx right, fy up from the cell bottom) in an atlas cell."""
    x0, y0, x1, y1 = rect[0] + inset, rect[1] + inset, rect[2] - inset, rect[3] - inset
    return ((x0 + (x1 - x0) * fx) / SIZE, (y1 - (y1 - y0) * fy) / SIZE)


def cactus_tube(mb, centre_fn, radius_fn, s_body, sides, e1_hint=(1, 0, 0)):
    """Plain round cactus limb with a rounded tip. Each side shows one rib of the atlas (valleys on the
    mesh edges, atlas column = side % 4); V follows arc length and seam rings are inserted every V
    period so no face leaves the [0,1] UV square."""
    r_end = radius_fn(s_body[-1])
    vp = CACTUS_VP * (2 * math.pi * r_end / sides) / CACTUS_RIBW
    dome = [math.radians(a) for a in (42, 72)]
    s_apex = s_body[-1] + r_end * math.pi / 2
    vp = s_apex / max(1, round(s_apex / vp))  # stretch a little so the base lands on a V seam too
    seams = [s_apex - k * vp for k in range(1, 50) if 0.05 < s_apex - k * vp < s_body[-1] - 0.05]
    ss = sorted([s for s in s_body if all(abs(s - m) > 0.16 for m in seams)] + seams)
    rings = [(s, np.array(centre_fn(s), float), radius_fn(s)) for s in ss]
    cs = [r[1] for r in rings]
    tans = [unit(cs[min(i + 1, len(cs) - 1)] - cs[max(i - 1, 0)]) for i in range(len(cs))]
    t_end, c_end = tans[-1], cs[-1]
    for ph in dome:
        rings.append((ss[-1] + r_end * ph, c_end + t_end * r_end * math.sin(ph) * 0.95, r_end * math.cos(ph)))
        tans.append(t_end)
    e1 = unit(np.asarray(e1_hint, float) - tans[0] * np.dot(e1_hint, tans[0]))
    ids = []
    for (s, c, r), t in zip(rings, tans):
        e1 = unit(e1 - t * np.dot(e1, t))
        e2 = np.cross(t, e1)
        ids.append([mb.vert(c + (e1 * math.cos(a) + e2 * math.sin(a)) * r)
                    for a in (2 * math.pi * j / sides for j in range(sides))])
    apex = mb.vert(c_end + t_end * r_end * 0.95)
    v_of = lambda s: (s - s_apex) / vp
    faces = []
    for k in range(len(rings) - 1):
        va, vb = v_of(rings[k][0]), v_of(rings[k + 1][0])
        base = math.floor(va + 1e-6)
        va, vb = 1 - (va - base), 1 - (vb - base)  # image up = plant up
        for j in range(sides):
            j1 = (j + 1) % sides
            ua, ub = (j % 4) / 4, (j % 4 + 1) / 4
            a, b, c, d = ids[k][j], ids[k][j1], ids[k + 1][j1], ids[k + 1][j]
            faces.append(((a, b, c), ((ua, va), (ub, va), (ub, vb))))
            faces.append(((a, c, d), ((ua, va), (ub, vb), (ua, vb))))
    va = v_of(rings[-1][0])
    va = 1 - (va - math.floor(va + 1e-6))
    for j in range(sides):
        ua, ub = (j % 4) / 4, (j % 4 + 1) / 4
        faces.append(((ids[-1][j], ids[-1][(j + 1) % sides], apex), ((ua, va), (ub, va), ((ua + ub) / 2, 0.0))))
    acc = {}
    for idx, _ in faces:  # smooth normals
        p = [np.array(mb.verts[i]) for i in idx]
        fn = np.cross(p[1] - p[0], p[2] - p[0])
        for i in idx:
            acc[i] = acc.get(i, 0) + fn
    for idx, uv in faces:
        mb.tri(idx, uv, [acc[i] for i in idx])


def polyline_fn(pts):
    pts = [np.array(p, float) for p in pts]
    cum = [0.0]
    for a, b in zip(pts, pts[1:]):
        cum.append(cum[-1] + float(np.linalg.norm(b - a)))

    def f(s):
        s = min(max(s, 0.0), cum[-1])
        for i in range(len(pts) - 1):
            if s <= cum[i + 1] or i == len(pts) - 2:
                t = (s - cum[i]) / max(cum[i + 1] - cum[i], 1e-9)
                return pts[i] + (pts[i + 1] - pts[i]) * t
    return f, cum[-1]


def build_cactus(seed, height, radius, arms):
    """arms: list of (azimuth deg, attach height, reach, tip height, arm radius)."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    ph = rng.uniform(0, 6.28, 4)
    body = height - radius * 0.95
    centre = lambda s: (0.012 * math.sin(s * 1.9 + ph[0]) * min(s, 1.0), s, 0.012 * math.sin(s * 1.6 + ph[1]) * min(s, 1.0))
    rad = lambda s: radius * (0.80 + 0.20 * smoothstep(0.0, 0.9, s)) * (1 - 0.13 * smoothstep(height * 0.45, height, s)) \
        * (1 + 0.02 * math.sin(s * 3.1 + ph[2]))
    cactus_tube(mb, centre, rad, [0.0, body * 0.3, body * 0.62, body], 12)
    mb.verts[:12] = [(x, 0.0, z) for x, _, z in mb.verts[:12]]  # base ring flat on the ground
    for az, h0, reach, tip, ra in arms:
        a = math.radians(az)
        d = np.array([math.cos(a), 0, math.sin(a)])
        rb = min(0.30, reach - radius * 0.5 - 0.02)
        lean = rng.normal(0, 0.03, 2)
        pts = [d * radius * 0.45 + np.array([0, h0, 0]), d * (reach - rb) + np.array([0, h0 - 0.02, 0])]
        for i in range(1, 9):
            th = math.pi / 2 * i / 8
            pts.append(d * (reach - rb + rb * math.sin(th)) + np.array([0, h0 - 0.02 + rb * (1 - math.cos(th)), 0]))
        top = tip - ra * 0.95
        pts.append(d * (reach + lean[0]) + np.array([lean[1], top, 0]))
        fn, total = polyline_fn(pts)
        s_h = float(np.linalg.norm(pts[1] - pts[0]))
        s_arc = rb * math.pi / 2
        s_list = [0.0, s_h] + [s_h + s_arc * i / 4 for i in range(1, 5)] + [total]
        arad = lambda s, ra=ra: ra * (0.74 + 0.26 * smoothstep(0.0, 0.40, s)) * (1 + 0.025 * math.sin(s * 4 + ph[3]))
        cactus_tube(mb, fn, arad, s_list, 8, e1_hint=(0, 1, 0))
    return mb


def build_scrub(seed, ncentral, npetal, ncap, tilt, size, lopside=(0.0, 0.0)):
    """Creosote-like shrub from bough cards: `ncentral` upright cards crossing at the centre, `npetal`
    cards leaning outward like a vase (each bent once), `ncap` tilted leafy clusters in the crown."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    up = np.array([0.0, 1.0, 0.0])
    lop = np.array([lopside[0], 0, lopside[1]])
    c0 = np.array([0.0, 0.15, 0.0]) + lop * 0.3
    cnormal = lambda p: unit(unit(np.asarray(p) - c0) * 0.8 + up * 0.45)

    def strip(rows, rect):
        """rows: list of (centre, side vector (full width), fy)."""
        f = (0, 1) if rng.random() < 0.5 else (1, 0)
        for (ca, sa, fa), (cb, sb, fb) in zip(rows, rows[1:]):
            pts = [ca - sa / 2, ca + sa / 2, cb + sb / 2, cb - sb / 2]
            uv = [cell_uv(rect, f[0], fa), cell_uv(rect, f[1], fa), cell_uv(rect, f[1], fb), cell_uv(rect, f[0], fb)]
            mb.quad(pts, uv, [cnormal(p) for p in pts])

    def bough(az, tl, h, side_az, base):
        rect = SCRUB_BOUGHS[int(rng.integers(2))]
        w = h * (rect[2] - rect[0]) / (rect[3] - rect[1])
        out = np.array([math.cos(az), 0, math.sin(az)])
        side = np.array([math.cos(side_az), 0, math.sin(side_az)]) * w
        rows, c = [], np.asarray(base, float)
        for fy, k in ((0.0, 0.0), (0.5, 0.8), (1.0, 1.2)):
            if fy:
                d = unit(out * math.sin(tl * k) + up * math.cos(tl * k) + lop * fy)
                c = c + d * h * 0.5
            rows.append((c, side, fy))
        strip(rows, rect)

    a0 = rng.uniform(0, math.pi)
    for i in range(ncentral):
        az = a0 + math.pi * (i + rng.uniform(-0.15, 0.15)) / ncentral
        bough(az + math.pi / 2, math.radians(rng.uniform(-6, 6)), size * rng.uniform(0.92, 1.0), az,
              rng.normal(0, 0.012, 3) * np.array([1, 0, 1]))
    for i in range(npetal):
        az = a0 + 2 * math.pi * (i + rng.uniform(-0.25, 0.25)) / npetal
        out = np.array([math.cos(az), 0, math.sin(az)])
        bough(az, math.radians(rng.uniform(*tilt)), size * rng.uniform(0.72, 0.9), az + math.pi / 2 + rng.normal(0, 0.25),
              out * rng.uniform(0.01, 0.04))
    for i in range(ncap):
        rect = SCRUB_CLUSTERS[int(rng.integers(3))]
        az = a0 + 0.6 + 2 * math.pi * (i + rng.uniform(-0.2, 0.2)) / ncap
        out = np.array([math.cos(az), 0, math.sin(az)])
        h = size * rng.uniform(0.42, 0.5)
        w = h * (rect[2] - rect[0]) / (rect[3] - rect[1])
        axis = unit(out * 1.0 + up * rng.uniform(0.45, 0.8))
        side = unit(np.cross(axis, up)) * w
        base = up * size * rng.uniform(0.30, 0.42) + out * 0.02 + lop * 0.4
        strip([(base, side, 0.0), (base + axis * h, side, 1.0)], rect)
    return mb


def build_drygrass(seed, ninner, nouter, height, width, cells, spread, lean):
    """Grass tuft: `ninner` upright clump cards crossing at the centre and `nouter` smaller ones leaning
    outward around it. Each card is bent once (4 triangles)."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    up = np.array([0.0, 1.0, 0.0])
    a0 = rng.uniform(0, math.pi)
    for i in range(ninner + nouter):
        outer = i >= ninner
        if outer:
            psi = a0 + 2 * math.pi * (i - ninner + rng.uniform(-0.2, 0.2)) / nouter
        else:
            psi = a0 + math.pi * (i + rng.uniform(-0.15, 0.15)) / ninner
        side = np.array([math.cos(psi), 0, math.sin(psi)])
        fwd = np.array([-math.sin(psi), 0, math.cos(psi)])
        sgn = 1 if (outer or rng.random() < 0.5) else -1
        b = fwd * sgn * (rng.uniform(0.6, 1.0) * spread if outer else rng.uniform(0, 0.012))
        sc = rng.uniform(0.62, 0.85) if outer else rng.uniform(0.88, 1.0)
        h, w = height * sc, width * sc
        th = math.radians(rng.uniform(*lean) * (1.0 if outer else 0.3))
        rect = cells[int(rng.integers(len(cells)))]
        f = (0, 1) if rng.random() < 0.5 else (1, 0)
        rows = []
        for fy, k in ((0.0, 0.0), (0.45, 0.30), (1.0, 1.0)):
            c = b + up * (h * fy * math.cos(th * k) ) + fwd * sgn * h * fy * math.sin(th * k)
            rows.append((c - side * w / 2, c + side * w / 2, fy))
        for (l0, r0, f0), (l1, r1, f1) in zip(rows, rows[1:]):
            pts = [l0, r0, r1, l1]
            uv = [cell_uv(rect, f[0], f0), cell_uv(rect, f[1], f0), cell_uv(rect, f[1], f1), cell_uv(rect, f[0], f1)]
            nr = [unit(up * 0.85 + unit(np.array([p[0], 0, p[2]]) + fwd * sgn * 1e-3) * 0.45 + fwd * sgn * 0.15) for p in pts]
            mb.quad(pts, uv, nr)
    return mb


# ----------------------------------------------------------------------------------------------
# Temperate green plants (first used by the Alpine biome, shared with others): atlases "pine"
# (spruce boughs + bark), "flowers", "bush", "grass", "fern". Rects in final pixels.
# ----------------------------------------------------------------------------------------------
PINE_BARK = (0, 0, 64, 1024)                                 # opaque bark strip, tiles across U
PINE_BOUGHS = [(64, 0, 544, 560), (544, 0, 1024, 560)]       # a bough seen from above, base at the bottom
PINE_SIDES = [(64, 560, 640, 792), (64, 792, 640, 1024)]     # a bough seen from the side, trunk on the left
PINE_SPIRES = [(640, 560, 832, 1024), (832, 560, 1024, 1024)]  # the top of the tree
BUSH_BOUGHS, BUSH_CLUSTERS = SCRUB_BOUGHS, SCRUB_CLUSTERS
FERN_CELLS = [(0, 0, 341, 1024), (341, 0, 682, 1024), (682, 0, 1024, 1024)]  # one frond each, base at the bottom
GREEN_BLADE = (rgb(50, 76, 34), rgb(84, 122, 46), rgb(126, 152, 70))


def _spruce(rng, parts, p, ang, length, rect, depth, side_len, side_ang=(0.75, 1.0), gap=20.0, sides=(-1, 1), hold=0.0):
    """Collects a spruce twig with its needles and side twigs into parts = (bodies, twigs, needles).
    side_len(f) is the length of a side twig leaving at fraction f. Returns the points of the twig."""
    step = 6.0
    n = max(2, int(length / step))
    p = np.array(p, float)
    a = ang
    w0 = (5.0, 3.0, 2.0)[depth]
    s, nxt = 0.0, gap * rng.uniform(0.3, 0.8)
    flip = 1 if rng.random() < 0.5 else -1
    pts = [p.copy()]
    for i in range(n):
        a += rng.normal(0, 0.035) - hold * (a - ang)
        q = p + step * _dir(a)
        if not (_inside(q, rect, 15) or (i < 4 and _inside(q, rect, 1))):
            break
        f = i / n
        parts[0].append((p.copy(), q.copy(), (4.0 + 3.0 * (1 - f)) if depth < 2 else 3.6))
        parts[1].append((p.copy(), q.copy(), max(1.0, w0 * (1 - 0.7 * f)) * 0.5))
        for sg in (-1, 1):
            for _ in range(2):
                parts[2].append((p + (q - p) * rng.random(), a + sg * rng.uniform(0.4, 1.05), rng.uniform(8, 13), f))
        s += step
        if depth < 2 and s >= nxt and i >= 1:
            s, nxt = 0.0, gap * rng.uniform(0.75, 1.25)
            for sg in (sides if depth == 0 else (flip,)):
                ln = side_len(f) * rng.uniform(0.8, 1.1)
                if ln > 14:
                    _spruce(rng, parts, q, a + sg * rng.uniform(*side_ang), ln, rect, depth + 1,
                            lambda g, ln=ln: 0.5 * ln * (1 - g) + 6, (0.7, 1.0), gap * 0.8)
            flip = -flip
        p = q
        pts.append(p.copy())
    for d in (-0.5, 0.0, 0.5):
        parts[2].append((p.copy(), a + d, 11.0, 1.0))
    return pts


def _draw_spruce(cv, rng, parts, rect):
    body, twig = rgb(20, 33, 24), rgb(82, 62, 46)
    dark, light, fresh = rgb(26, 45, 31), rgb(58, 84, 47), rgb(88, 114, 60)
    for a, b, r in parts[0]:
        c = body * (1 + rng.normal(0, 0.08))
        cv.capsule(a, b, r, r, c, c, hamp=0.35, rough=0.7, shade=0.0)
    for a, b, r in parts[1]:
        cv.capsule(a, b, r, r, twig, twig, hamp=0.9, rough=0.85, shade=0.2)
    for i in rng.permutation(len(parts[2])):
        p, a, ln, f = parts[2][i]
        e = p + _dir(a) * ln
        if not (_inside(e, rect, 3) and _inside(p, rect, 3)):
            continue
        c = dark + (light - dark) * rng.random() ** 1.4
        if f > 0.8 and rng.random() < 0.5:
            c = c + (fresh - c) * rng.uniform(0.3, 0.8)  # paler young growth at the twig ends
        c = c * (1 + rng.normal(0, 0.06))
        cv.capsule(p, e, 1.25, 0.6, c * 0.9, c * 1.08, hamp=1.0, rough=rng.uniform(0.5, 0.62), shade=0.25)


def build_pine_textures():
    rng = np.random.default_rng(4404)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    # bark: grey-brown scaly plates (the trunk maps about 2 m of height on the strip)
    x0, y0, x1, y1 = [v * SS for v in PINE_BARK]
    h, w = y1 - y0, x1 - x0
    plates = fbm(rng, h, w, 1.7, 2, sx=1 / 0.8, sy=1 / 1.3)
    fine = fbm(rng, h, w, 1.0, 10, sx=1 / 0.8, sy=1 / 1.6)
    col = rgb(88, 74, 64) * (1 + 0.16 * plates + 0.07 * fine)[..., None]
    crack = smoothstep(0.5, 1.2, -plates - 0.3 * fine)
    col += (rgb(44, 36, 32) - col) * (crack * 0.8)[..., None]
    col += (rgb(112, 108, 92) - col) * (smoothstep(1.0, 1.8, plates + 0.5 * fine) * 0.4)[..., None]  # lichen grey
    cv.rgb[y0:y1, x0:x1] = col
    cv.a[y0:y1, x0:x1] = 1
    cv.hgt[y0:y1, x0:x1] = 0.7 * plates + 0.2 * fine - 0.8 * crack
    cv.rough[y0:y1, x0:x1] = 0.86 + 0.04 * fine
    # Photo-scanned pine bark over it (Poly Haven, CC0; build_utah.scan_bark): about 2 m of trunk
    # on the strip, a trunk about 0.15 m across.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import build_utah
    build_utah.scan_bark(cv, PINE_BARK, "pine_bark", 2.0, 2 * math.pi * 0.15)
    for rect in PINE_BOUGHS:
        parts = ([], [], [])
        base = ((rect[0] + rect[2]) * 0.5, rect[3] - 3)
        ln = rect[3] - rect[1] - 22
        _spruce(rng, parts, base, rng.normal(0, 0.03), ln, rect, 0,
                lambda f: 300 * min(1.0, 0.3 + 2.6 * f) * (1 - f) ** 0.9 + 14, (0.72, 0.95), 19.0)
        _draw_spruce(cv, rng, parts, rect)
    for rect in PINE_SIDES:
        parts = ([], [], [])
        hh = rect[3] - rect[1]
        pts = _spruce(rng, parts, (rect[0] + 3, rect[1] + 38), math.pi / 2, rect[2] - rect[0] - 22, rect, 0,
                      lambda f: (hh - 84) * min(1.0, 0.5 + 2.0 * f) * (1 - f) ** 0.55 * rng.uniform(0.7, 1.0) + 10,
                      (1.0, 1.4), 15.0, sides=(1,), hold=0.15)
        for k in range(3, len(pts) - 3, 4):  # short shoots standing up from the branch
            _spruce(rng, parts, pts[k], rng.uniform(0.3, 1.0), rng.uniform(16, 30), rect, 2, lambda f: 0)
        _draw_spruce(cv, rng, parts, rect)
    for rect in PINE_SPIRES:
        parts = ([], [], [])
        base = ((rect[0] + rect[2]) * 0.5, rect[3] - 3)
        hw = (rect[2] - rect[0]) * 0.5
        _spruce(rng, parts, base, 0.0, rect[3] - rect[1] - 24, rect, 0,
                lambda f: (hw - 22) * 1.12 * (1 - f) ** 0.85 + 8, (1.0, 1.3), 15.0, hold=0.25)
        _draw_spruce(cv, rng, parts, rect)
    return finish_cards(cv, "pine", 1.0)


def _gtint(rng):
    k = rng.random()
    if k < 0.14:
        t = np.array([1.14, 1.05, 0.78])  # yellowing
    elif k < 0.30:
        t = np.array([0.84, 0.94, 0.96])  # darker, bluer
    else:
        t = np.ones(3)
    return (t * (1 + rng.normal(0, 0.07))).astype(np.float32)


def _green_clump(cv, rng, rect, nthatch, nblade, lmin, lmax, spread=36.0):
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
    for _ in range(nthatch):  # low leaves
        bx = cx + rng.normal(0, spread * 1.3)
        ang = float(np.clip(rng.normal(0, 0.8) + (bx - cx) / 120, -1.35, 1.35))
        _blade(cv, rng, (bx, by), ang, rng.uniform(70, 190), rng.uniform(7, 10), rect, _gtint(rng) * 0.82, cols=GREEN_BLADE)
    for _ in range(nblade):
        bx = cx + rng.normal(0, spread)
        ang = float(np.clip(rng.normal(0, 0.30) + (bx - cx) / 190, -0.9, 0.9))
        _blade(cv, rng, (bx, by), ang, rng.uniform(lmin, lmax), rng.uniform(7, 11), rect, _gtint(rng), cols=GREEN_BLADE)


def _stalk(cv, rng, rect, spread, lmin, lmax, margin, tint):
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
    inner = (rect[0] + margin, rect[1] + margin, rect[2] - margin, rect[3])
    bx = cx + float(np.clip(rng.normal(0, spread), -2.2 * spread, 2.2 * spread))
    ang = float(np.clip(rng.normal(0, 0.26) + (bx - cx) / 220, -0.8, 0.8))
    return _blade(cv, rng, (bx, by), ang, rng.uniform(lmin, lmax), 4.0, inner, tint, droop=rng.uniform(0, 0.15), taper=6.0,
                  cols=GREEN_BLADE)


def _bez(p, t):
    return (1 - t) ** 2 * p[0] + 2 * t * (1 - t) * p[1] + t * t * p[2]


def build_grass_textures():
    rng = np.random.default_rng(7707)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    for ci, rect in enumerate(GRASS_CELLS):
        _green_clump(cv, rng, rect, 26, 38 if ci < 2 else 30, 270, 480)
        if ci >= 2:
            for _ in range(4):
                tint = _gtint(rng)
                p = _stalk(cv, rng, rect, 22, 410, 490, 12, tint)
                for j in range(16):  # seed head
                    t = 0.78 + 0.22 * j / 15
                    q = _bez(p, t)
                    tan = 2 * (1 - t) * (p[1] - p[0]) + 2 * t * (p[2] - p[1])
                    a = math.atan2(tan[0], -tan[1]) + (1 if j % 2 else -1) * rng.uniform(0.25, 0.6)
                    cv.leaf(q, a, rng.uniform(15, 24), rng.uniform(5.5, 7.5), rgb(150, 150, 92) * tint,
                            hamp=1.0, rough=0.8, shade=0.15, rib=0.0)
    return finish_cards(cv, "grass", 0.9)


def _flower(cv, rng, kind, p):
    """A flower head at the end of stalk p (its three Bezier points)."""
    c = p[2]
    if kind == "w":  # ox-eye daisy: white rays round a yellow disc, tipped a little away from the viewer
        r = rng.uniform(19, 25)
        col = rgb(238, 236, 224) * rng.uniform(0.93, 1.0)
        k = rng.uniform(0.6, 0.95)
        a0 = rng.uniform(0, 1)
        for i in range(14):
            a = (i + a0) / 14 * 2 * math.pi
            ln = r * math.hypot(math.sin(a), k * math.cos(a))
            cv.leaf(c, a, ln, r * 0.40, col * (1 + rng.normal(0, 0.02)), hamp=0.7, rough=0.6, shade=0.06, rib=0.0)
        cv.capsule(c, c, r * 0.30, r * 0.30, rgb(228, 178, 34), rgb(228, 178, 34), hamp=1.4, rough=0.8, shade=0.25)
    elif kind == "y":  # buttercup: five round glossy petals
        r = rng.uniform(12, 16)
        col = rgb(240, 204, 28) * rng.uniform(0.92, 1.0)
        a0 = rng.uniform(0, 1)
        for i in range(5):
            a = (i + a0) / 5 * 2 * math.pi
            q = c + _dir(a) * r * 0.5
            cv.capsule(q, q, r * 0.48, r * 0.48, col, col, hamp=0.8, rough=0.35, shade=0.12)
        cv.capsule(c, c, r * 0.22, r * 0.22, rgb(196, 150, 22), rgb(196, 150, 22), hamp=1.2, rough=0.7, shade=0.2)
    else:  # purple spike (a bellflower / sage): florets up the last stretch of the stalk
        col = rgb(128, 86, 184) * rng.uniform(0.9, 1.05)
        n = 13
        for j in range(n):
            t = 0.70 + 0.30 * j / (n - 1)
            q = _bez(p, t)
            tan = 2 * (1 - t) * (p[1] - p[0]) + 2 * t * (p[2] - p[1])
            a = math.atan2(tan[0], -tan[1]) + (1 if j % 2 else -1) * rng.uniform(0.5, 1.0)
            cv.leaf(q, a, rng.uniform(15, 21) * (1 - 0.35 * j / n), rng.uniform(9, 12), col * (1 + rng.normal(0, 0.06)),
                    hamp=1.0, rough=0.6, shade=0.14, rib=0.0)
        cv.capsule(c, c, 4.5, 4.5, col * 1.1, col * 1.1, hamp=1.0, rough=0.6)


def build_flowers_textures():
    rng = np.random.default_rng(5505)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    mixes = ["wwwwwyyp", "yyyyyyww", "pppppyyw", "wwwyyyppp"]
    for ci, rect in enumerate(GRASS_CELLS):
        _green_clump(cv, rng, rect, 24, 30, 170, 340, spread=44.0)
        heads = []
        for kind in mixes[ci]:
            lo, hi = (300, 470) if kind != "y" else (240, 420)
            heads.append((kind, _stalk(cv, rng, rect, 62, lo, hi, 30, _gtint(rng))))
        for kind, p in sorted(heads, key=lambda h: -h[1][2][1]):  # lower heads in front
            _flower(cv, rng, kind, p)
    return finish_cards(cv, "flowers", 0.9)


BUSH_STYLE = dict(step=12.0, tw=(rgb(92, 78, 60), rgb(112, 96, 70), rgb(62, 52, 42)), lspread=(0.7, 1.25), fan=(0.0,),
                  llen=(30, 42), lwid=(16, 22), tip=(-0.8, 0.0, 0.8), round=True)


def _bush_leaf_col(rng):
    dark, light, pale = rgb(38, 66, 28), rgb(92, 130, 50), rgb(150, 152, 62)
    c = dark + (light - dark) * rng.random() ** 1.2
    if rng.random() < 0.04:
        c = pale
    return c * (1 + rng.normal(0, 0.07))


def build_bush_textures():
    rng = np.random.default_rng(8808)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    for rect in BUSH_BOUGHS:
        leaves = []
        base = ((rect[0] + rect[2]) * 0.5, rect[3] - 4)
        for a in np.linspace(-0.6, 0.6, 6):
            b = (base[0] + a * 26 + rng.normal(0, 3), base[1])
            _grow(cv, rng, b, a + rng.normal(0, 0.07), rng.uniform(400, 580), rng.uniform(8, 11), 0, rect, leaves,
                  0.0, leaf_from=rng.uniform(0.14, 0.24), branch=(0.17, 0.10), st=BUSH_STYLE)
        _draw_leaves(cv, rng, leaves, rect, _bush_leaf_col, 13, 0.2)
    for rect in BUSH_CLUSTERS:
        leaves = []
        base = ((rect[0] + rect[2]) * 0.5, rect[3] - 4)
        for a in np.linspace(-1.1, 1.1, 7):
            _grow(cv, rng, base, a + rng.normal(0, 0.1), rng.uniform(230, 380), 5.5, 1, rect, leaves, 0.0,
                  leaf_from=0.08, branch=(0.22, 0.13), st=BUSH_STYLE)
        _draw_leaves(cv, rng, leaves, rect, _bush_leaf_col, 13, 0.2)
    return finish_cards(cv, "bush", 1.1)


def build_fern_textures():
    rng = np.random.default_rng(6606)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    dark, light = rgb(44, 82, 30), rgb(98, 142, 54)
    for ci, rect in enumerate(FERN_CELLS):
        cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
        ln = rect[3] - rect[1] - 16
        amp, ph = rng.uniform(-12, 12), rng.uniform(0, 3)
        tint = np.array([[1.0, 1.0, 1.0], [0.92, 1.0, 0.95], [1.12, 1.04, 0.84]][ci], np.float32)
        centre = lambda f: np.array([cx + amp * math.sin(f * 3.0 + ph) * f, by - ln * f])
        hw = (rect[2] - rect[0]) * 0.5 - 16
        prev = centre(0.0)
        for k in range(1, 41):  # rachis
            q = centre(k / 40)
            r = 3.4 * (1 - 0.8 * k / 40)
            cv.capsule(prev, q, r, r, rgb(104, 112, 58), rgb(118, 130, 62), hamp=1.4, rough=0.7, shade=0.25)
            prev = q
        npair = 44
        for k in range(npair):
            f = 0.07 + 0.92 * k / (npair - 1)
            p = centre(f)
            d = centre(min(f + 0.02, 1.0)) - centre(f - 0.02)
            ta = math.atan2(d[0], -d[1])
            pl = hw * min(1.0, 0.35 + 2.4 * f) * (1 - f) ** 0.8 + 5
            for sg in (-1, 1):
                a = ta + sg * (1.38 - 0.55 * f + rng.normal(0, 0.04))
                l = pl * rng.uniform(0.92, 1.05)
                e = p + _dir(a) * l
                cv.capsule(p, e, 1.3, 0.6, rgb(96, 120, 56), rgb(96, 120, 56), hamp=1.2, rough=0.7)
                c0 = (dark + (light - dark) * rng.random() ** 1.2) * tint
                s = 5.0
                while s < l:
                    g = s / l
                    q = p + _dir(a) * s
                    pn = (12.0 * (1 - g) ** 0.7 + 2.5) * (0.55 + 0.45 * min(1.0, l / 90))
                    for s2 in (-1, 1):
                        if _inside(q + _dir(a + s2 * 1.1) * pn, rect, 4):
                            cv.leaf(q, a + s2 * (1.1 + rng.normal(0, 0.06)), pn, max(4.2, pn * 0.6),
                                    c0 * (1 + rng.normal(0, 0.06)), hamp=1.0, rough=0.55, shade=0.2, rib=0.1)
                    s += 6.0
                if _inside(e, rect, 6):
                    cv.leaf(e - _dir(a) * 3, a, 7, 4.5, c0, hamp=1.0, rough=0.55)
    return finish_cards(cv, "fern", 1.0)


def fit(mb, size):
    """Puts the lowest point on y = 0 and scales the model (about the origin) to size = (x, y, z) extents."""
    v = np.array(mb.verts, float)
    v[:, 1] -= v[:, 1].min()
    v *= np.array(size, float) / (v.max(0) - v.min(0))
    mb.verts = [tuple(float(x) for x in r) for r in v]
    return mb


def card_strip(mb, rng, rows, rect, nfn, mirror=None):
    """Card through rows = [(centre, side vector (full width), fy)], bent at each row."""
    f = (0, 1) if (rng.random() < 0.5 if mirror is None else mirror) else (1, 0)
    for (ca, sa, fa), (cb, sb, fb) in zip(rows, rows[1:]):
        pts = [ca - sa / 2, ca + sa / 2, cb + sb / 2, cb - sb / 2]
        uv = [cell_uv(rect, f[0], fa), cell_uv(rect, f[1], fa), cell_uv(rect, f[1], fb), cell_uv(rect, f[0], fb)]
        mb.quad(pts, uv, [nfn(p) for p in pts])


def build_pine(seed, size, tier, nbase, droop, trunk_r):
    """Spruce: a tapering trunk, tiers of boughs (each a flat bough card that droops and lifts at the
    tip, plus an upright card of the hanging branchlets under it) and crossed cards for the top."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    up = np.array([0.0, 1.0, 0.0])
    height, radius = size[1], (size[0] + size[2]) / 4
    nfn = lambda p: unit(unit([p[0], 0.0, p[2]]) * 0.75 + up * 0.6)
    sides = 5
    ys = [0.0, 0.22 * height, 0.5 * height, 0.86 * height]
    ring = lambda k, j: np.array([math.cos(2 * math.pi * j / sides), 0, -math.sin(2 * math.pi * j / sides)]) \
        * trunk_r * (1 - 0.85 * ys[k] / ys[-1]) * (1.3 if k == 0 else 1.0) + up * ys[k]
    for k in range(len(ys) - 1):
        for j in range(sides):
            pts = [ring(k, j), ring(k, j + 1), ring(k + 1, j + 1), ring(k + 1, j)]
            uv = [cell_uv(PINE_BARK, (j + dj) / sides, (k + dk) % 2) for dj, dk in ((0, 0), (1, 0), (1, 1), (0, 1))]
            mb.quad(pts, uv, [unit([p[0], 0, p[2]]) for p in pts])
    lean = rng.normal(0, 0.012, 2)
    y = 0.12 * height
    while y < 0.86 * height:  # tiers closer together where the boughs are shorter
        t = (y / height - 0.12) / 0.74
        rt = radius * min(1.0, 0.80 + 1.8 * t) * (1 - t) ** 0.8 + 0.05 * height
        y += tier * (0.03 * height + 0.12 * rt)
        rt *= 1 + rng.normal(0, 0.05)
        n = max(5, int(round(nbase * (0.45 + 0.55 * (1 - t)))))
        az0 = rng.uniform(0, 2 * math.pi)
        for j in range(n):
            az = az0 + 2 * math.pi * (j + rng.uniform(-0.25, 0.25)) / n
            out = np.array([math.cos(az), 0, math.sin(az)])
            tang = np.array([-math.sin(az), 0, math.cos(az)])
            rb = rt * rng.uniform(0.84, 1.1)
            yb = y + rng.uniform(-0.5, 0.5) * 0.05 * height
            a1 = math.radians(droop) * (1 - 1.3 * t) + rng.normal(0, 0.07)
            lift = math.radians(rng.uniform(16, 28))
            while True:
                ln = rb / (0.55 * math.cos(a1) + 0.45 * math.cos(a1 - lift))
                if yb - 0.55 * ln * math.sin(a1) >= 0.28 or a1 <= 0:
                    break
                a1 -= 0.03
            d1 = out * math.cos(a1) - up * math.sin(a1)
            d2 = out * math.cos(a1 - lift) - up * math.sin(a1 - lift)
            c0 = np.array([lean[0] * yb, yb, lean[1] * yb]) + out * 0.03
            c1 = c0 + d1 * 0.55 * ln
            c2 = c1 + d2 * 0.45 * ln
            rect = PINE_BOUGHS[int(rng.integers(2))]
            w = ln * (rect[2] - rect[0]) / (rect[3] - rect[1]) * rng.uniform(0.8, 0.95)
            roll = rng.normal(0, 0.2)
            s1 = unit(tang * math.cos(roll) + np.cross(d1, tang) * math.sin(roll)) * w
            s2 = unit(tang * math.cos(roll) + np.cross(d2, tang) * math.sin(roll)) * w
            card_strip(mb, rng, [(c0, s1, 0.0), (c1, s1, 0.55), (c2, s2, 1.0)], rect, nfn)
            rect = PINE_SIDES[int(rng.integers(2))]
            hd = ln * (rect[3] - rect[1]) / (rect[2] - rect[0]) * rng.uniform(0.9, 1.1)
            yaw = rng.normal(0, 0.12)
            sw = tang * math.sin(yaw)
            top = [c0 + up * hd * 0.155, c1 + up * hd * 0.155 + sw * 0.55 * ln, c2 + up * hd * 0.155 + sw * ln]
            bot = [p - up * hd for p in top]
            for p in bot:
                p[1] = max(p[1], 0.02)
            for a, b, fa, fb in ((0, 1, 0.0, 0.55), (1, 2, 0.55, 1.0)):
                pts = [top[a], top[b], bot[b], bot[a]]
                uv = [cell_uv(rect, fa, 1), cell_uv(rect, fb, 1), cell_uv(rect, fb, 0), cell_uv(rect, fa, 0)]
                mb.quad(pts, uv, [nfn(p) for p in pts])
    a0 = rng.uniform(0, math.pi)
    hs = 0.23 * height
    for i in range(3):
        rect = PINE_SPIRES[int(rng.integers(2))]
        az = a0 + math.pi * i / 3
        side = np.array([math.cos(az), 0, math.sin(az)]) * hs * (rect[2] - rect[0]) / (rect[3] - rect[1]) * 1.15
        base = np.array([lean[0], 1.0, lean[1]]) * (height - hs)
        card_strip(mb, rng, [(base, side, 0.0), (base + up * hs, side, 1.0)], rect, nfn)
    return fit(mb, size)


def ground_normal(p, fwd=(0, 0, 0)):
    return unit(np.array([0.0, 0.85, 0.0]) + unit([p[0], 0.0, p[2]]) * 0.45 + np.asarray(fwd, float) * 0.15)


def build_meadow(seed, size, npos, cells, lean):
    """Flower clump: `npos` crossed pairs of bent cards spread over the footprint."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    up = np.array([0.0, 1.0, 0.0])
    w0 = 0.40
    rx, rz = size[0] / 2 - 0.14, size[2] / 2 - 0.14
    a0 = rng.uniform(0, 6.28)
    for k in range(npos):
        r = math.sqrt((k + 0.5) / npos)
        th = a0 + k * 2.39996 + rng.normal(0, 0.15)
        b = np.array([rx * r * math.cos(th), 0, rz * r * math.sin(th)])
        psi = rng.uniform(0, math.pi)
        for c in range(2):
            ps = psi + c * (math.pi / 2 + rng.normal(0, 0.2))
            side = np.array([math.cos(ps), 0, math.sin(ps)])
            fwd = np.array([-math.sin(ps), 0, math.cos(ps)])
            if np.dot(fwd, b) < 0:
                fwd = -fwd
            sc = rng.uniform(0.74, 1.0) * (1 - 0.18 * r)
            h, w = size[1] * sc, w0 * sc
            th2 = math.radians(rng.uniform(*lean)) * (0.3 + 0.7 * r)
            rect = cells[int(rng.integers(len(cells)))]
            rows = [(b + up * h * fy * math.cos(th2 * kk) + fwd * h * fy * math.sin(th2 * kk), side * w, fy)
                    for fy, kk in ((0.0, 0.0), (0.45, 0.3), (1.0, 1.0))]
            card_strip(mb, rng, rows, rect, lambda p, fwd=fwd: ground_normal(p, fwd))
    return fit(mb, size)


def build_bush(seed, size, ncentral, ndome):
    """Leafy shrub: `ncentral` upright bough cards crossing at the centre and `ndome` leafy cluster
    cards (sprays) pointing out and up all over a dome."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    up = np.array([0.0, 1.0, 0.0])
    ext = np.array([size[0] / 2, size[1], size[2] / 2])
    c0 = up * 0.3 * size[1]
    nfn = lambda p: unit(unit((np.asarray(p) - c0) / ext) * 0.8 + up * 0.45)
    a0 = rng.uniform(0, math.pi)
    for i in range(ncentral):
        az = a0 + math.pi * (i + rng.uniform(-0.15, 0.15)) / ncentral
        rect = BUSH_BOUGHS[int(rng.integers(2))]
        h = size[1] * rng.uniform(0.86, 0.96)
        side = np.array([math.cos(az), 0, math.sin(az)])
        out = np.array([-math.sin(az), 0, math.cos(az)]) * (1 if rng.random() < 0.5 else -1)
        w = min(h * (rect[2] - rect[0]) / (rect[3] - rect[1]) * 1.25, 1.5 * abs(float(np.dot(np.abs(side), ext * [1, 0, 1]))))
        tl = math.radians(rng.uniform(4, 16))
        rows, c = [], out * rng.uniform(0, 0.03)
        for fy, k in ((0.0, 0.0), (0.5, 0.6), (1.0, 1.4)):
            if fy:
                c = c + unit(out * math.sin(tl * k) + up * math.cos(tl * k)) * h * 0.5
            rows.append((c, side * w, fy))
        card_strip(mb, rng, rows, rect, nfn)
    for k in range(ndome):
        z = 1 - (k + 0.5) / ndome * 0.94
        el = math.asin(z)
        az = a0 + k * 2.39996 + rng.normal(0, 0.1)
        d = np.array([math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)])
        horiz = unit([-math.sin(az), 0, math.cos(az)])
        rect = BUSH_CLUSTERS[int(rng.integers(3))]
        h = size[1] * rng.uniform(0.44, 0.56)
        w = h * (rect[2] - rect[0]) / (rect[3] - rect[1]) * 1.1
        # a leafy spray pointing out and up from inside the dome, turned a little about its own axis
        axis = unit(unit(d * ext) + up * rng.uniform(0.6, 1.1) + rng.normal(0, 0.22, 3))
        base = d * ext * rng.uniform(0.34, 0.6)
        s0 = unit(horiz - axis * np.dot(horiz, axis))
        roll = rng.normal(0, 0.6)
        side = (s0 * math.cos(roll) + np.cross(axis, s0) * math.sin(roll)) * w
        base[1] = max(base[1], 0.02 + 0.5 * abs(side[1]))
        card_strip(mb, rng, [(base, side, 0.0), (base + axis * h, side, 1.0)], rect, nfn)
    return fit(mb, size)


def build_fern(seed, size, ninner, nouter):
    """Fern: fronds arching out from the centre, each a strip of three quads along the frond."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    up = np.array([0.0, 1.0, 0.0])
    a0 = rng.uniform(0, 6.28)
    nseg = 3
    for i in range(ninner + nouter):
        inner = i < ninner
        az = a0 + 2 * math.pi * ((i + rng.uniform(-0.22, 0.22)) / ninner if inner else (i + 0.5 + rng.uniform(-0.22, 0.22)) / nouter)
        out = np.array([math.cos(az), 0, math.sin(az)])
        tang = np.array([-math.sin(az), 0, math.cos(az)])
        ln = rng.uniform(0.8, 1.0) * (0.72 if inner else 1.0)
        e0 = math.radians(rng.uniform(64, 80) if inner else rng.uniform(40, 60))
        e1 = math.radians(rng.uniform(0, 22) if inner else rng.uniform(-34, -12))
        rect = FERN_CELLS[int(rng.integers(3))]
        w = ln * (rect[2] - rect[0]) / (rect[3] - rect[1]) * 1.4
        roll = rng.normal(0, 0.18)
        p = out * 0.03
        rows = [(p, tang * w, 0.0)]
        for s in range(nseg):
            e = e0 + (e1 - e0) * (s + 0.5) / nseg
            p = p + (out * math.cos(e) + up * math.sin(e)) * ln / nseg
            p[1] = max(p[1], 0.04)
            side = unit(tang * math.cos(roll) + np.cross(out, tang) * math.sin(roll) * (s + 1) / nseg) * w
            rows.append((p.copy(), side, (s + 1) / nseg))
        card_strip(mb, rng, rows, rect, ground_normal)
    return fit(mb, size)


def build_tuft(seed, size, ninner, nouter, lean):
    return fit(build_drygrass(seed, ninner, nouter, size[1], 0.62 * (size[0] + size[2]) / 2, GRASS_CELLS, 0.05, lean), size)


MODELS = {
    # name: (atlas, builder, triangle limit)
    "cactus_0": ("cactus", lambda: build_cactus(11, 3.15, 0.25, [(0, 1.30, 0.66, 2.62, 0.142), (97, 1.78, 0.47, 2.92, 0.128)]), 500),
    "cactus_1": ("cactus", lambda: build_cactus(12, 2.48, 0.245, [(8, 0.98, 0.60, 1.95, 0.138), (265, 1.36, 0.46, 1.86, 0.118)]), 500),
    "scrub_0": ("scrub", lambda: build_scrub(21, 3, 6, 3, (30, 48), 0.66), 350),
    "scrub_1": ("scrub", lambda: build_scrub(22, 2, 6, 2, (22, 40), 0.72, (0.10, -0.06)), 350),
    "drygrass_0": ("drygrass", lambda: build_drygrass(31, 4, 4, 0.40, 0.29, GRASS_CELLS, 0.05, (12, 34)), 48),
    "drygrass_1": ("drygrass", lambda: build_drygrass(32, 3, 4, 0.29, 0.25, GRASS_CELLS[:2], 0.055, (20, 46)), 48),
    # Temperate green plants; sizes (x, y, z extents) stay within 15% of the plain models they replace.
    "pine_0": ("pine", lambda: build_pine(41, (4.10, 6.40, 4.10), 1.0, 9, 30, 0.15), 900),
    "pine_1": ("pine", lambda: build_pine(42, (3.90, 7.20, 3.90), 1.0, 9, 34, 0.16), 900),
    "pine_2": ("pine", lambda: build_pine(43, (3.40, 8.40, 3.45), 1.0, 8, 38, 0.17), 900),
    "flowers_0": ("flowers", lambda: build_meadow(51, (1.21, 0.42, 1.28), 26, GRASS_CELLS, (8, 34)), 240),
    "flowers_1": ("flowers", lambda: build_meadow(52, (1.22, 0.42, 1.36), 25, GRASS_CELLS, (8, 34)), 240),
    "bush_0": ("bush", lambda: build_bush(61, (1.56, 0.90, 1.41), 4, 100), 240),
    "bush_1": ("bush", lambda: build_bush(62, (1.20, 0.86, 1.30), 3, 96), 240),
    "tuft_0": ("grass", lambda: build_tuft(71, (0.32, 0.49, 0.39), 6, 10, (12, 34)), 80),
    "tuft_1": ("grass", lambda: build_tuft(72, (0.24, 0.46, 0.25), 5, 8, (10, 28)), 80),
    "fern_0": ("fern", lambda: build_fern(81, (1.05, 0.43, 0.90), 7, 13), 120),
    "fern_1": ("fern", lambda: build_fern(82, (0.82, 0.46, 0.82), 6, 11), 120),
}
ATLASES = {"cactus": build_cactus_textures, "scrub": build_scrub_textures, "drygrass": build_drygrass_textures,
           "pine": build_pine_textures, "flowers": build_flowers_textures, "bush": build_bush_textures,
           "grass": build_grass_textures, "fern": build_fern_textures}


def atlas_mean_linear(atlas):
    """Mean linear-space colour of the opaque (mask >= 0.5) texels of an atlas albedo."""
    alb = np.asarray(Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB"), np.float64) / 255.0
    mask = np.asarray(Image.open(os.path.join(TEX, atlas + "_mask.png")).convert("L")) >= 128
    lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
    return [float(v) for v in lin[mask].mean(axis=0)]


# ----------------------------------------------------------------------------------------------
# Blender: mesh creation, glTF export, previews
# ----------------------------------------------------------------------------------------------
def reset_scene():
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)


def export_model(name, atlas, mb):
    import bpy
    reset_scene()
    me = bpy.data.meshes.new(name)
    to_bl = lambda p: (p[0], -p[2], p[1])  # glTF Y-up -> Blender Z-up
    me.from_pydata([to_bl(v) for v in mb.verts], [], mb.tris)
    uvl = me.uv_layers.new(name="UVMap")
    flat_uv = [c for t in mb.uvs for (u, v) in t for c in (u, 1.0 - v)]
    uvl.data.foreach_set("uv", flat_uv)
    me.polygons.foreach_set("use_smooth", [True] * len(mb.tris))
    me.update()
    me.normals_split_custom_set([to_bl(n) for t in mb.nrm for n in t])
    mat = bpy.data.materials.new("plant:" + atlas)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*atlas_mean_linear(atlas), 1.0)  # -> baseColorFactor
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.7
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    path = os.path.join(MODEL_DIR, name + ".glb")
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_image_format="NONE", export_yup=True,
                              export_texcoords=True, export_normals=True, export_tangents=False,
                              export_materials="EXPORT", export_animations=False, export_skins=False,
                              export_morph=False, export_cameras=False, export_lights=False, export_extras=False)
    print("wrote", path, "tris", len(mb.tris))


def render_preview(name, atlas):
    import bpy
    from mathutils import Vector
    reset_scene()
    sc = bpy.context.scene
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    ob = [o for o in sc.objects if o.type == "MESH"][0]
    mat = ob.data.materials[0]
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    cards = atlas != "cactus"

    def tex(suffix, srgb):
        n = nt.nodes.new("ShaderNodeTexImage")
        n.image = bpy.data.images.load(os.path.join(TEX, atlas + suffix))
        if not srgb:
            n.image.colorspace_settings.name = "Non-Color"
        return n
    alb = tex("_albedo.jpg", True)
    nt.links.new(alb.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex("_rough.jpg", False).outputs["Color"], bsdf.inputs["Roughness"])
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    comb = nt.nodes.new("ShaderNodeCombineColor")
    inv = nt.nodes.new("ShaderNodeMath")
    inv.operation = "SUBTRACT"
    inv.inputs[0].default_value = 1.0
    nt.links.new(tex("_normal.png", False).outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs[0], comb.inputs[0])
    nt.links.new(sep.outputs[1], inv.inputs[1])  # DirectX -> OpenGL green for Blender
    nt.links.new(inv.outputs[0], comb.inputs[1])
    nt.links.new(sep.outputs[2], comb.inputs[2])
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nt.links.new(comb.outputs[0], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    gt = nt.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.inputs[1].default_value = 0.5
    nt.links.new(tex("_mask.png", False).outputs["Color"], gt.inputs[0])
    # Cycles leaves a one-sided BSDF black when the light is behind the card; the game lights cards
    # by N.L on both sides. Half translucency on the card materials approximates that in the preview.
    surf = bsdf.outputs["BSDF"]
    if cards:
        tr = nt.nodes.new("ShaderNodeBsdfTranslucent")
        nt.links.new(alb.outputs["Color"], tr.inputs["Color"])
        mix = nt.nodes.new("ShaderNodeMixShader")
        mix.inputs[0].default_value = 0.5
        nt.links.new(bsdf.outputs["BSDF"], mix.inputs[1])
        nt.links.new(tr.outputs[0], mix.inputs[2])
        surf = mix.outputs[0]
    clear = nt.nodes.new("ShaderNodeBsdfTransparent")
    cut = nt.nodes.new("ShaderNodeMixShader")
    nt.links.new(gt.outputs[0], cut.inputs[0])
    nt.links.new(clear.outputs[0], cut.inputs[1])
    nt.links.new(surf, cut.inputs[2])
    nt.links.new(cut.outputs[0], out.inputs["Surface"])

    bpy.ops.mesh.primitive_plane_add(size=200)
    gmat = bpy.data.materials.new("ground")
    gmat.use_nodes = True
    gb = gmat.node_tree.nodes["Principled BSDF"]
    gb.inputs["Base Color"].default_value = (0.36, 0.30, 0.25, 1)
    gb.inputs["Roughness"].default_value = 0.95
    bpy.context.object.data.materials.append(gmat)

    world = bpy.data.worlds.new("w")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value = (0.55, 0.70, 0.95, 1)
    bg.inputs[1].default_value = 0.7
    sc.world = world
    sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
    sun.data.energy = 2.6
    sun.data.angle = math.radians(2)
    sun.rotation_euler = (math.radians(52), 0, math.radians(-35))
    sc.collection.objects.link(sun)

    pts = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    ctr, rad = (lo + hi) / 2, (hi - lo).length / 2
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 50
    az, el = math.radians(-58), math.radians(16)
    dist = rad / math.sin(math.radians(39.6 / 2)) * 0.88
    cam.location = ctr + Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))) * dist
    cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam

    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 48
    sc.cycles.seed = 1
    sc.cycles.transparent_max_bounces = 64  # many cut-out cards behind each other (the default 8 goes black)
    try:
        sc.cycles.use_denoising = True
    except Exception:
        pass
    sc.view_settings.view_transform = "Standard"
    sc.render.resolution_x = sc.render.resolution_y = 512
    sc.render.filepath = os.path.join(PREV, name + ".png")
    sc.render.image_settings.file_format = "PNG"
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def main():
    what = set(sys.argv[1:]) or {"textures", "models", "previews"}
    only = {w for w in what if w in MODELS}
    atlases = {w for w in what if w in ATLASES}
    only |= {n for n in MODELS if MODELS[n][0] in atlases}
    for d in (OUT, TEX, PREV):
        os.makedirs(d, exist_ok=True)
    if "textures" in what:
        for atlas, build in ATLASES.items():
            if not (only or atlases) or atlas in atlases or any(MODELS[n][0] == atlas for n in only):
                build()
        print("wrote textures to", TEX)
    names = [n for n in MODELS if not only or n in only]
    if "models" in what:
        for name in names:
            mb = MODELS[name][1]()
            assert len(mb.tris) <= MODELS[name][2], (name, len(mb.tris), "over the triangle budget")
            export_model(name, MODELS[name][0], mb)
    if "previews" in what:
        for name in names:
            render_preview(name, MODELS[name][0])


if __name__ == "__main__":
    main()
