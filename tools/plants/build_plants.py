# build_plants.py - builds the "Red rock canyon" desert plant models and their texture atlases.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_plants.py              # textures + models + previews
#     python3 -I tools/plants/build_plants.py textures     # only the atlases
#     python3 -I tools/plants/build_plants.py models       # only the .glb files
#     python3 -I tools/plants/build_plants.py previews     # only the preview renders (needs the two above)
#
# Output (relative to the repo root):
#     game/assets/models/<name>.glb                 cactus_0/1, scrub_0/1, drygrass_0/1
#     game/assets/plants/textures/<atlas>_{albedo.jpg,normal.png,rough.jpg,mask.png}
#                                                   atlas = cactus, scrub, drygrass (1024x1024)
#     game/assets/plants/previews/<name>.png        Cycles previews of the exported .glb + textures
#
# Triangle budgets (hard limits, the game bakes hundreds of these into static meshes):
#     cactus <= 500, scrub <= 350, drygrass <= 48. Ribs and spines of the cactus live in the
#     albedo + normal map, the geometry is a plain 12/8-sided tube. Scrub and grass are alpha-tested cards.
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


def _grow(cv, rng, p, ang, length, w0, depth, rect, leaves, pull, leaf_from=0.0, branch=(0.34, 0.24)):
    """Twig with paired creosote leaflets at the nodes and recursive side twigs."""
    step = 10.0
    n = max(2, int(length / step))
    p = np.array(p, float)
    a = ang
    tw_a, tw_b, node = rgb(112, 98, 82), rgb(134, 118, 94), rgb(70, 60, 52)
    for i in range(n):
        a += rng.normal(0, 0.08) - pull * a
        q = p + step * _dir(a)
        if not (_inside(q, rect, 14) or (i < 3 and _inside(q, rect, 1))):
            break
        f = i / n
        w = max(2.2, w0 * (1 - 0.6 * f))
        cv.capsule(p, q, w * 0.5, max(2.2, w0 * (1 - 0.6 * (i + 1) / n)) * 0.5, tw_a, tw_b, hamp=1.2, rough=0.86, shade=0.22)
        if i % 5 == 4:
            cv.capsule(q, q, w * 0.6, w * 0.6, node, node, hamp=1.5, rough=0.9)
        if f >= leaf_from and i >= 1 and (i % 2 == 0 or depth > 0):
            for side in (-1, 1):
                la = a + side * rng.uniform(0.6, 1.3)
                for d in (-0.26, 0.26):
                    leaves.append((q.copy(), la + d + rng.normal(0, 0.08), rng.uniform(14, 20), rng.uniform(6.5, 9.0)))
        if depth < 2 and f >= leaf_from * 0.6 and i >= 2 and rng.random() < branch[min(depth, 1)]:
            side = 1 if rng.random() < 0.5 else -1
            _grow(cv, rng, q, a + side * rng.uniform(0.4, 0.9), length * (1 - f) * rng.uniform(0.5, 0.85) + 40,
                  max(2.6, w * 0.6), depth + 1, rect, leaves, pull * 0.3, 0.0, branch)
        p = q
    for d in (-0.7, -0.25, 0.2, 0.65):  # tip tuft
        leaves.append((p.copy(), a + d + rng.normal(0, 0.1), rng.uniform(14, 20), rng.uniform(6.5, 9)))


def _draw_leaves(cv, rng, leaves, rect):
    for i in rng.permutation(len(leaves)):
        p, a, ln, wd = leaves[i]
        if _inside(p + _dir(a) * ln, rect, 6) and _inside(p, rect, 6):
            cv.leaf(p, a, ln, wd, _leaf_col(rng), hamp=1.0, rough=rng.uniform(0.45, 0.6))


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


def _blade(cv, rng, base, ang, length, w0, rect, tint, droop=None, nseg=16, taper=1.6):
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
    c_base, c_mid, c_tip = rgb(122, 103, 72), rgb(180, 161, 113), rgb(194, 179, 134)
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


MODELS = {
    # name: (atlas, builder, triangle limit)
    "cactus_0": ("cactus", lambda: build_cactus(11, 3.15, 0.25, [(0, 1.30, 0.66, 2.62, 0.142), (97, 1.78, 0.47, 2.92, 0.128)]), 500),
    "cactus_1": ("cactus", lambda: build_cactus(12, 2.48, 0.245, [(8, 0.98, 0.60, 1.95, 0.138), (265, 1.36, 0.46, 1.86, 0.118)]), 500),
    "scrub_0": ("scrub", lambda: build_scrub(21, 3, 6, 3, (30, 48), 0.66), 350),
    "scrub_1": ("scrub", lambda: build_scrub(22, 2, 6, 2, (22, 40), 0.72, (0.10, -0.06)), 350),
    "drygrass_0": ("drygrass", lambda: build_drygrass(31, 4, 4, 0.40, 0.29, GRASS_CELLS, 0.05, (12, 34)), 48),
    "drygrass_1": ("drygrass", lambda: build_drygrass(32, 3, 4, 0.29, 0.25, GRASS_CELLS[:2], 0.055, (20, 46)), 48),
}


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
    for d in (OUT, TEX, PREV):
        os.makedirs(d, exist_ok=True)
    if "textures" in what:
        build_cactus_textures()
        build_scrub_textures()
        build_drygrass_textures()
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
