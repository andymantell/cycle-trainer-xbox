"""The detail atlases for the rider and the bike, painted with numpy.

The game multiplies an atlas texel by (vertex colour / the atlas's mean), so
these are neutral: grey, mean about 0.54 in sRGB, carrying only detail
(weave, seams, stitching, creases, pores, tread, wear, a little shading and,
where it helps, a faint tint: dust is warmer than what it lies on). The
colour of everything comes from the models' baseColorFactors.

Each atlas is one 1024 x 1024 layer of the game's plant texture array and
holds named regions; a region that tiles is padded with its own wrapped
edge so it can repeat on a surface. There are four: "rider" and "bike"
(what both bikes and riders share, and the road set's own), and "rider2"
and "bike2" (the mountain biker's kit and bike, at a higher texel density).
Each writes albedo, normal, roughness, a cut-out mask, ambient occlusion and what it is made of (LOOK).
"""
import math
import os

import numpy as np
from PIL import Image

from meshkit import Region

SIZE = 1024
GUTTER = 8
MEAN = 0.25          # the linear value a multiplier of 1 is stored as (0.537 in sRGB)
DUST = np.array([1.12, 1.0, 0.84])      # dry trail dust, as a tint on what it lies on


def fnoise(h, w, beta, seed, aniso=(1.0, 1.0)):
    """Tiling noise with a 1/f^beta spectrum, zero mean, unit deviation.
    aniso stretches it: (1, 4) makes streaks along x."""
    rng = np.random.default_rng(seed)
    fy = np.fft.fftfreq(h)[:, None] * h * aniso[0]
    fx = np.fft.fftfreq(w)[None, :] * w * aniso[1]
    f = np.sqrt(fx * fx + fy * fy)
    f[0, 0] = 1.0
    spec = (rng.normal(size=(h, w)) + 1j * rng.normal(size=(h, w))) / f ** (beta / 2.0)
    spec[0, 0] = 0
    n = np.fft.ifft2(spec).real
    return (n - n.mean()) / (n.std() + 1e-9)


def blur(a, sigma):
    """A Gaussian blur that wraps."""
    h, w = a.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2 * (math.pi * sigma) ** 2 * (fx * fx + fy * fy))).real


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def grid(h, w):
    y, x = np.mgrid[0:h, 0:w]
    return (x + 0.5) / w, (y + 0.5) / h, x, y


def line(d, width):
    """1 on a line (d: distance from it in pixels), falling off over width."""
    return np.exp(-(d / width) ** 2)


def stitch(d, t, pitch=5.0, duty=0.62, width=0.9):
    """A row of stitches: dashes along t (pixels) on the line d = 0."""
    return line(d, width) * ((t / pitch) % 1.0 < duty)


def seg(x, y, x0, y0, x1, y1):
    """Distance in pixels from (x, y) to the segment (x0, y0)-(x1, y1), and how far along it (0..1)."""
    dx, dy = x1 - x0, y1 - y0
    t = np.clip(((x - x0) * dx + (y - y0) * dy) / (dx * dx + dy * dy + 1e-9), 0, 1)
    return np.hypot(x - x0 - t * dx, y - y0 - t * dy), t


def cells(h, w, cell, seed, jitter=0.8):
    """Worley noise that tiles: the distance to the nearest of a jittered grid of points (in cells: 0 at one, about
    0.7 midway), and a random number for that point."""
    rng = np.random.default_rng(seed)
    gh, gw = max(1, int(round(h / cell))), max(1, int(round(w / cell)))
    px = (rng.random((gh, gw)) - 0.5) * jitter + 0.5
    py = (rng.random((gh, gw)) - 0.5) * jitter + 0.5
    rnd = rng.random((gh, gw))
    y, x = np.mgrid[0:h, 0:w]
    fx, fy = x * gw / w, y * gh / h
    ix, iy = np.floor(fx).astype(int), np.floor(fy).astype(int)
    best = np.full((h, w), 9.0)
    val = np.zeros((h, w))
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            cx, cy = (ix + dx) % gw, (iy + dy) % gh
            d = np.hypot(ix + dx + px[cy, cx] - fx, iy + dy + py[cy, cx] - fy)
            val = np.where(d < best, rnd[cy, cx], val)
            best = np.minimum(best, d)
    return best, val


def specks(h, w, seed, density, size=1.0):
    """Scattered soft dots (dust, splashes, pores): 0..1."""
    n = blur(np.random.default_rng(seed).random((h, w)) < density, size).clip(0, None)
    return np.clip(n / (n.max() + 1e-9) * 2.5, 0, 1)


def scratches(h, w, seed, n, length=(20, 90), width=0.6):
    """A few fine straight scratches, 0..1; they wrap."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    out = np.zeros((h, w))
    for _ in range(n):
        x0, y0, a, ln = rng.random() * w, rng.random() * h, rng.random() * math.pi, rng.uniform(*length)
        for ox in (-w, 0, w):
            for oy in (-h, 0, h):
                d, t = seg(x, y, x0 + ox, y0 + oy, x0 + ox + ln * math.cos(a), y0 + oy + ln * math.sin(a))
                out = np.maximum(out, line(d, width) * np.sin(t * math.pi) ** 0.5 * rng.uniform(0.4, 1.0))
    return out


def dusty(r, h, w, seed, amount):
    """Trail dust over a painted result r: a pale warm film in drifts, dried splashes, and a rougher surface."""
    film = smooth(-0.2, 1.6, fnoise(h, w, 2.6, seed)) * amount
    spl = np.clip(blur(np.random.default_rng(seed + 1).random((h, w)) < 0.01 * amount, 0.6) * 2.2, 0, 1) * 0.45
    d = np.clip(film * 0.30 + spl, 0, 1)
    r["mult"] = r["mult"] * (1 + 0.75 * d)
    r["tint"] = 1 + (DUST - 1)[None, None, :] * np.clip(d * 2.2, 0, 1)[..., None]
    r["rough"] = r["rough"] + (0.9 - r["rough"]) * np.clip(d * 1.6, 0, 1)
    r["height"] = r["height"] + 0.15 * spl
    r["keep"] = True
    return r


# ---------------------------------------------------------------- rider
def p_lycra(h, w):
    u, v, x, y = grid(h, w)
    weave = np.sin(2 * math.pi * x / 4) * np.sin(2 * math.pi * y / 4)
    wr = fnoise(h, w, 4.2, 11)
    return dict(mult=1 + 0.025 * weave + 0.02 * fnoise(h, w, 2.0, 12) + 0.015 * wr, height=0.1 * weave + 0.9 * wr,
                rough=0.6 + 0.04 * fnoise(h, w, 1.5, 13), tile=True)


def p_helmet(h, w):
    """A helmet from above and behind: u across it, v from the brow (top of
    the image) to the tail. Long vents in three rows, a line round the rim."""
    u, v, x, y = grid(h, w)
    vent = np.zeros((h, w))
    rows = [(0.10, 0.36, 0.030, (0.0, 0.15, 0.30)), (0.42, 0.68, 0.034, (0.0, 0.155, 0.31)), (0.74, 0.93, 0.030, (0.075, 0.23))]
    for v0, v1, half, cols in rows:
        for c in cols:
            for s in ((-1, 1) if c else (1,)):
                cu = 0.5 + s * c * (1.0 - 0.25 * (v - 0.5) ** 2 * 4)
                wv = half * np.sin(np.clip((v - v0) / (v1 - v0), 0, 1) * math.pi) ** 0.5
                vent = np.maximum(vent, smooth(0.008, -0.006, np.abs(u - cu) - wv) * (v > v0) * (v < v1))
    ribs = fnoise(h, w, 2.5, 41)
    seam = line((np.hypot(u - 0.5, (v - 0.5) * 1.02) - 0.47) * w, 2.0)
    mult = (1 + 0.015 * ribs) * (1 - 0.82 * vent) * (1 - 0.25 * seam)
    edge = line((vent - 0.5) * 8, 1.0)
    mult = mult * (1 + 0.10 * edge * (1 - vent))
    return dict(mult=mult, height=-7.0 * vent - 1.0 * seam, rough=0.3 + 0.6 * vent, tile=False, keep=True)


def p_shoe(h, w):
    """A shoe from the side: u heel to toe, v from the collar to the sole."""
    u, v, x, y = grid(h, w)
    m = 1 + 0.02 * fnoise(h, w, 1.5, 51)
    hh = np.zeros((h, w))
    # a mesh of little holes over the middle and front
    dots = (np.sin(2 * math.pi * x / 4) * np.sin(2 * math.pi * y / 4)) > 0.5
    area = smooth(0.38, 0.5, u) * smooth(0.95, 0.85, u) * smooth(0.2, 0.3, v) * smooth(0.8, 0.7, v)
    m = m * (1 - 0.22 * dots * area)
    hh = hh - 0.6 * dots * area
    # heel cup, toe cap and the line of the sole
    for d in ((u - 0.2 - 0.25 * (v - 0.5) ** 2) * w, (u - 0.9 + 0.2 * (v - 0.4) ** 2) * w, (v - 0.86) * h):
        m = m * (1 - 0.3 * line(d, 1.5))
        hh = hh - 1.5 * line(d, 1.5)
    # a strap, and a dial with its wires
    strap = smooth(0.035, 0.028, np.abs(u - 0.47 - 0.1 * (v - 0.4))) * smooth(0.8, 0.7, v)
    m = m * (1 - 0.12 * line((np.abs(u - 0.47 - 0.1 * (v - 0.4)) - 0.032) * w, 1.2) * (v < 0.78))
    hh = hh + 1.5 * strap
    r = np.hypot((u - 0.6) * w, (v - 0.3) * h)
    m = m * (1 - 0.55 * line(r - 7.0, 1.5)) * (1 + 0.25 * (r < 5.5))
    hh = hh + 3.0 * (r < 8.0)
    for k in (0.42, 0.56, 0.7):
        m = m * (1 - 0.25 * line((v - k) * h - 0.25 * (u - 0.6) * w * (k - 0.3), 1.0) * (u > 0.62) * (u < 0.86))
    m = m * (1 - 0.1 * smooth(0.8, 1.0, v))
    return dict(mult=m, height=hh, rough=0.5 + 0.25 * area * dots + 0.0 * u, tile=False)


def p_glove(h, w):
    """A hand: u round it, v from the wrist to the fingertips. The fingers
    part on both faces of the flat of the hand."""
    u, v, x, y = grid(h, w)
    m = 1 + 0.03 * fnoise(h, w, 1.5, 61)
    hh = 0.15 * fnoise(h, w, 1.0, 62)
    for g in (0.0, 1 / 12, 11 / 12, 1.0, 5 / 12, 0.5, 7 / 12):
        gr = line((u - g) * w, 1.6) * smooth(0.42, 0.55, v)
        m = m * (1 - 0.5 * gr)
        hh = hh - 2.5 * gr
    for k in (0.6, 0.8):                                   # the knuckles' creases
        m = m * (1 - 0.15 * line((v - k) * h, 1.2))
    m = m * (1 - 0.3 * line((v - 0.12) * h, 1.5))            # the cuff
    return dict(mult=m, height=hh, rough=0.7 + 0 * u, tile=False)


def p_hair(h, w):
    st = fnoise(h, w, 1.2, 71, aniso=(0.12, 2.5))
    return dict(mult=1 + 0.22 * st, height=0.6 * st, rough=0.6 + 0.05 * st, tile=True)


def p_pad(h, w):
    u, v, x, y = grid(h, w)
    weave = np.sign(np.sin(2 * math.pi * x / 8)) * np.sign(np.sin(2 * math.pi * y / 8))
    weave = weave * np.abs(np.sin(2 * math.pi * x / 8) * np.sin(2 * math.pi * y / 8)) ** 0.4
    return dict(mult=1 + 0.08 * weave + 0.03 * fnoise(h, w, 1.5, 81), height=1.2 * weave, rough=0.88 + 0 * u, tile=True)


def p_sole(h, w):
    u, v, x, y = grid(h, w)
    lug = (np.abs(np.sin(2 * math.pi * x / 16)) > 0.35) & (np.abs(np.sin(2 * math.pi * y / 16)) > 0.35)
    return dict(mult=1 + 0.12 * (lug - 0.42), height=3.0 * lug, rough=0.9 + 0 * u, tile=True)


def p_torso(h, w):
    """A road jersey unrolled: u round the body with the back in the middle
    (the zip at both edges), v from the collar down to the hem."""
    u, v, x, y = grid(h, w)
    weave = np.sin(2 * math.pi * x / 4) * np.sin(2 * math.pi * y / 4)
    wr = fnoise(h, w, 4.2, 91, aniso=(1.6, 0.7))           # creases across the back
    m = 1 + 0.03 * weave + 0.03 * fnoise(h, w, 2.0, 92) + 0.035 * wr
    hh = 0.12 * weave + 4.0 * wr * (0.4 + 0.6 * smooth(0.2, 0.7, v))

    def seam(d, wd=1.3, dark=0.28, deep=1.6):
        nonlocal m, hh
        s = line(d, wd)
        m = m * (1 - dark * s)
        hh = hh - deep * s
    # three back pockets: a top edge (elastic), two dividers, a bulge below
    pock = smooth(0.305, 0.315, u) * smooth(0.695, 0.685, u)
    top = 0.66 + 0.012 * np.cos((u - 0.5) * 2 * math.pi / 0.38)
    seam((v - top) * h, 1.6, 0.38 * pock, 2.5 * pock)
    m = m * (1 + 0.05 * line((v - top) * h + 3.5, 2.0) * pock)
    inside = pock * smooth(top, top + 0.02, v) * smooth(0.955, 0.94, v)
    for d in (0.436, 0.564):
        seam((u - d) * w, 1.2, 0.3 * inside, 2.0 * inside)
    for d in (0.31, 0.69):
        seam((u - d) * w, 1.2, 0.22 * smooth(top, top + 0.02, v), 1.5 * smooth(top, top + 0.02, v))
    bulge = inside * (np.sin(np.clip((u - 0.31) / 0.127 % 1.0, 0, 1) * math.pi) ** 0.6) * np.sin(np.clip((v - top) / (0.95 - top), 0, 1) * math.pi) ** 0.7
    hh = hh + 5.0 * bulge
    m = m * (1 - 0.06 * inside * smooth(0.86, 0.95, v))    # shade under the load
    # side panels, the raglan sleeves, hem and collar, the zip
    for d in (0.25, 0.75):
        seam((u - d) * w)
    for s, c in ((1, 0.36), (-1, 0.64)):
        seam(((u - c) * s + 0.45 * (0.3 - v)) * w * 0.9 * (v < 0.32) + 99 * (v >= 0.32))
    seam((v - 0.955) * h, 1.4, 0.3, 2.0)
    seam((v - 0.05) * h, 1.4, 0.3, 2.0)
    m = m * (1 - 0.08 * smooth(0.955, 1.0, v))
    zip_ = np.minimum(u, 1 - u) * w
    seam(zip_ - 1.0, 2.0, 0.4, 2.5)
    m = m * (1 - 0.15 * (zip_ < 5) * (np.sin(2 * math.pi * y / 4) > 0))
    return dict(mult=m, height=hh, rough=0.6 + 0.04 * fnoise(h, w, 1.5, 93), tile=False)




def p_skin(h, w):
    """Bare skin on an arm or a leg: pores, the fine net of lines between them, faint hairs lying along the limb
    (v), and a little mottling."""
    u, v, x, y = grid(h, w)
    d, _ = cells(h, w, 5, 31)
    net = smooth(0.34, 0.6, d)                               # the furrows between the pores' cells
    pores = specks(h, w, 32, 0.02, 0.6)
    rng = np.random.default_rng(33)
    hair = np.zeros((h, w))
    for _ in range(int(h * w / 420)):
        x0, y0, ln, a = rng.random() * w, rng.random() * h, rng.uniform(5, 11), rng.normal(0, 0.22)
        for ox in (-w, 0, w):
            for oy in (-h, 0, h):
                if -12 < x0 + ox < w + 12 and -12 < y0 + oy < h + 12:
                    dd, t = seg(x, y, x0 + ox, y0 + oy, x0 + ox + ln * math.sin(a), y0 + oy + ln * math.cos(a))
                    hair = np.maximum(hair, line(dd, 0.55) * (1 - t) ** 0.5)
    blotch = fnoise(h, w, 3.0, 34)
    mult = (1 + 0.03 * blotch + 0.012 * fnoise(h, w, 1.2, 35)) * (1 - 0.012 * net) * (1 - 0.06 * pores) * (1 - 0.12 * hair)
    tint = 1 + np.array([0.035, -0.012, -0.03])[None, None, :] * np.clip(blotch, -1.5, 1.5)[..., None]
    return dict(mult=mult, tint=tint, height=-0.03 * net - 0.08 * pores + 0.08 * hair + 0.12 * fnoise(h, w, 4.0, 36),
                rough=0.58 + 0.02 * net + 0.04 * fnoise(h, w, 1.5, 37), tile=True)


# The clipped hair's colour over the skin's (build_rider.HAIR over SKIN, linear): what a texel of the face is
# multiplied by where the hair is thick.
HAIR_ON_SKIN = np.array([0.105, 0.095, 0.088])


def head_points(u, v):
    """Where on the head (anatomy.head_grid, the head's own frame) each texel (u, v) of the face's picture lies."""
    import anatomy
    P, guv, _, _ = anatomy.head_grid(n=112)
    n = P.shape[1]
    gu = guv[0, :n, 0]
    vv = v[:, 0]
    Q = np.stack([np.stack([np.interp(vv, guv[:, j, 1], P[:, j, k]) for j in range(n)], axis=1) for k in range(3)], axis=-1)
    uu = u[0]
    ext = np.hstack([gu, gu[0] + 1.0])
    i = np.clip(np.searchsorted(ext, uu) - 1, 0, n - 1)
    t = ((uu - ext[i]) / (ext[i + 1] - ext[i]))[None, :, None]
    return Q[:, i] * (1 - t) + Q[:, (i + 1) % n] * t


def hairline(u, v, h, w):
    """How thick the clipped hair is on each texel of the face's picture (0..1), and what it adds to roughness."""
    X = head_points(u, v)
    y = X[..., 1]
    a = np.degrees(np.abs(u - 0.5) * 2 * math.pi)            # round from the front, either side
    # the hairline's height round the head: the temple under the helmet's brow, the sideburn down in front of the ear,
    # over the ear, close down behind it to the bone there, and across the nape
    A = [0, 58, 66, 72, 75, 79, 85, 88.5, 91, 96, 101, 105, 109, 113, 118, 125, 133, 142, 155, 170, 180]
    Y = [0.075, 0.062, 0.050, 0.036, 0.006, -0.010, -0.013, -0.006, 0.040, 0.040, 0.030, 0.010, -0.012, -0.026, -0.036, -0.046, -0.056, -0.064, -0.072, -0.078, -0.080]
    yh = np.interp(a, A, Y)
    # ragged: a slow wander, a fine one, and a few tufts down the nape
    wander = 0.0024 * fnoise(h, w, 3.2, 139) + 0.0010 * fnoise(h, w, 1.6, 140)
    rng = np.random.default_rng(141)
    tuft = np.zeros_like(y)
    for a0 in rng.uniform(128, 180, 9) * rng.choice([-1, 1], 9):
        tuft += np.exp(-((np.degrees((u - 0.5) * 2 * math.pi) - a0) / rng.uniform(2.0, 4.0)) ** 2) * rng.uniform(0.002, 0.005)
    nape = smooth(118, 138, a)
    yh = yh + wander - tuft * nape
    # how far the fade runs: short at the sideburn's and the temple's edges, longest across the nape
    fade = 0.0030 + 0.0050 * nape + 0.0015 * smooth(100, 112, a) * (1 - nape)
    t = (y - yh) / fade
    hair = smooth(-0.5, 1.0, t)
    # in the fade the hair thins out, not just pales: a few strands still there below the line
    scatter = specks(h, w, 142, 0.20, 0.45)
    hair = np.clip(hair * (0.70 + 0.30 * smooth(0.2, 1.2, t)) + 0.35 * scatter * smooth(-1.6, 0.2, t) * (1 - smooth(0.2, 1.0, t)), 0, 1)
    hair = hair * smooth(40, 56, a)                          # (the forehead is under the helmet; no hair painted there)
    return hair, 0.18 * hair


def p_face(h, w):
    """The head unrolled: u round it (0.5 the front), v from crown to chin. What shows is below the glasses and
    outside the helmet: cheeks, jaw, a day's stubble, the hair cut short at the temples and the nape."""
    u, v, x, y = grid(h, w)
    d, _ = cells(h, w, 4, 131)
    net = smooth(0.34, 0.6, d)
    pores = specks(h, w, 132, 0.03, 0.6)
    blotch = fnoise(h, w, 3.0, 133)
    m = (1 + 0.025 * blotch + 0.01 * fnoise(h, w, 1.2, 134)) * (1 - 0.012 * net) * (1 - 0.06 * pores)
    hh = -0.03 * net - 0.08 * pores + 0.12 * fnoise(h, w, 4.0, 135)
    du = np.abs(u - 0.5)
    tint = np.ones((h, w, 3))

    def warm(mask, k=1.0):
        nonlocal tint
        tint = tint * (1 + np.array([0.07, -0.03, -0.045])[None, None, :] * k * mask[..., None])
    # the flush of effort on the cheeks, the nose and the ears
    warm(np.exp(-(((du - 0.105) / 0.055) ** 2 + ((v - 0.565) / 0.05) ** 2)), 1.7)
    warm(np.exp(-((du / 0.036) ** 2 + ((v - 0.555) / 0.045) ** 2)), 1.4)
    warm(np.exp(-(((du - 0.25) / 0.03) ** 2 + ((v - 0.5) / 0.07) ** 2)), 1.2)
    warm(np.exp(-((du / 0.05) ** 2 + ((v - 0.80) / 0.03) ** 2)), 0.5)                 # and a little on the chin
    # weather: the skin a shade browner where the sun gets at it, below the glasses, and paler under the helmet
    sun = smooth(0.50, 0.56, v) * smooth(0.93, 0.84, v) * smooth(0.30, 0.20, du)
    m = m * (1 - 0.05 * sun) * (1 + 0.03 * smooth(0.44, 0.36, v))
    # the eyes, shut to slits behind the glasses: the lashes' line, the lid's crease over it, the shade under them
    for s in (-1, 1):
        eu = s * (u - 0.5)
        lash = line((v - 0.468 + 1.6 * (eu - 0.064) ** 2) * h, 1.3) * smooth(0.034, 0.042, eu) * smooth(0.094, 0.086, eu)
        crease = line((v - 0.452 + 2.4 * (eu - 0.064) ** 2) * h, 1.2) * smooth(0.036, 0.046, eu) * smooth(0.094, 0.084, eu)
        m = m * (1 - 0.55 * lash) * (1 - 0.16 * crease)
        hh = hh - 0.8 * lash - 0.5 * crease
        bag = np.exp(-(((eu - 0.064) / 0.034) ** 2 + ((v - 0.492) / 0.014) ** 2))
        m = m * (1 - 0.07 * bag)
        tint = tint * (1 + np.array([-0.03, -0.01, 0.03])[None, None, :] * bag[..., None])
    # the folds from the nose's wings to the corners of the mouth, the dip under the lower lip
    for s in (-1, 1):
        dd, t = seg(x, y, (0.5 + s * 0.0475) * w, 0.593 * h, (0.5 + s * 0.102) * w, 0.660 * h)
        fold = line(dd, 2.6) * np.sin(t * math.pi) ** 0.6
        m = m * (1 - 0.03 * fold)
        hh = hh - 0.35 * fold
        m = m * (1 - 0.55 * np.exp(-(((u - 0.5 - s * 0.017) * w / 3.4) ** 2 + ((v - 0.600) * h / 2.4) ** 2)))     # nostrils
        m = m * (1 - 0.10 * np.exp(-(((u - 0.5 - s * 0.040) * w / 2.5) ** 2 + ((v - 0.585) * h / 5.0) ** 2)))     # the crease behind each wing
        brow = line((v - 0.435) * h - 0.02 * np.abs((u - 0.5) * w), 3.0) * smooth(0.02, 0.035, s * (u - 0.5)) * smooth(0.115, 0.09, s * (u - 0.5))
        m = m * (1 - 0.5 * brow)
    # the lips, between the rings of the head's grid that run along their edges (anatomy.head_grid): a man's, a
    # shade redder and darker than his skin and no more, their edges soft, the colour going out of them towards the
    # corners; the upper a little darker (it faces down), the lower catching a little light; the faint pale line
    # along the upper's edge; the line where they meet, darkest in the middle; and the shade under the lower lip
    import anatomy
    _, guv, gzm, _ = anatomy.head_grid(n=112)
    r0, r1, r2, r3 = anatomy.LIP_ROWS
    cols = np.abs(gzm) < 0.06
    at = lambda r: np.interp(u[0], guv[r, :-1, 0][cols], guv[r, :-1, 1][cols])[None, :]
    v_up, v_line, v_low = at(r0), (at(r1) + at(r2)) / 2, at(r3)
    across = np.interp(u[0], guv[0, :-1, 0][cols], np.abs(gzm[cols]))[None, :]
    ends = smooth(anatomy.MOUTH_HALF + 0.001, anatomy.MOUTH_HALF - 0.007, across)
    soft = 1.8 / h
    upper = smooth(v_up - soft, v_up + soft, v) * smooth(v_line + soft, v_line - soft, v) * ends
    lower = smooth(v_line - soft, v_line + soft, v) * smooth(v_low + 1.6 * soft, v_low - 1.6 * soft, v) * ends
    lips = np.clip(upper + lower, 0, 1)
    tint = tint * (1 + (np.array([0.86, 0.67, 0.70]) - 1)[None, None, :] * lips[..., None])
    m = m * (1 - 0.10 * upper) * (1 + 0.04 * lower * np.exp(-(((v - (0.6 * v_line + 0.4 * v_low)) * h / 3.0) ** 2)))
    m = m * (1 - 0.04 * lips * (0.5 + 0.5 * np.sin(2 * math.pi * x / 3.3 + 2.0 * fnoise(h, w, 2.0, 138))))
    roll = line((v - v_up + 1.6 / h) * h, 1.2) * ends
    m = m * (1 + 0.035 * roll)
    parting = line((v - v_line) * h, 1.4) * smooth(anatomy.MOUTH_HALF + 0.002, anatomy.MOUTH_HALF - 0.004, across)
    parting = parting * (0.65 + 0.35 * smooth(anatomy.MOUTH_HALF * 0.8, 0.0, across))
    m = m * (1 - 0.40 * parting)
    hh = hh - 1.2 * parting
    under = np.exp(-((du / 0.035) ** 2 + ((v - v_low - 4.0 / h) * h / 3.5) ** 2))
    m = m * (1 - 0.11 * under)
    hh = hh - 0.6 * under
    lips_rough = -0.12 * lower - 0.06 * upper
    # stubble: the jaw, the chin, the upper lip and a way down under the jaw, thinning out up the cheeks
    lip = np.exp(-((du / 0.07) ** 2 + ((v - 0.655) / 0.022) ** 2))
    beard = np.maximum(smooth(0.60, 0.70, v + 0.25 * du) * smooth(0.27, 0.19, du),
                       smooth(0.085, 0.06, du) * smooth(0.595, 0.61, v) * smooth(0.645, 0.63, v))
    beard = beard * (1 - 0.8 * lip) * (1 - lips) * smooth(1.0, 0.9, v)
    dots = specks(h, w, 136, 0.16, 0.55)
    m = m * (1 - 0.10 * beard) * (1 - 0.30 * beard * dots)
    tint = tint * (1 + np.array([-0.05, -0.01, 0.03])[None, None, :] * beard[..., None])
    hh = hh + 0.08 * beard * dots
    # the hair, clipped short: a hairline drawn on the head itself (head_points gives each texel's place on it), down
    # in front of each ear as a sideburn, close round the back of the ear, and across the nape a finger's width below
    # the helmet's cradle, where a clipper's fade thins it out over a centimetre or so. Its edge is ragged, a few
    # stray tufts point down the neck, and the scalp shows through it everywhere: it is clipped, not a cap.
    hair, hrough = hairline(u, v, h, w)
    strands = specks(h, w, 137, 0.35, 0.5)
    cover = hair * (0.86 + 0.14 * strands) * 0.96
    tint = tint * (1 - cover[..., None] * (1 - HAIR_ON_SKIN)[None, None, :])
    hh = hh + 0.25 * hair * (strands - 0.5) - 0.3 * hair
    # the shade under the jaw and the helmet's brow, and the collar's on the back of the neck
    collar = smooth(0.30, 0.36, du) * smooth(0.90, 0.985, v)
    m = m * (1 - 0.12 * smooth(0.78, 0.9, v)) * (1 - 0.10 * smooth(0.46, 0.38, v)) * (1 - 0.16 * collar)
    ao = 1 - 0.25 * smooth(0.76, 0.92, v) - 0.2 * smooth(0.48, 0.38, v) - 0.15 * collar
    return dict(mult=m, tint=tint, height=hh, rough=0.5 + 0.02 * net + 0.08 * beard + hrough + lips_rough, ao=ao, look=-0.3 * hair, tile=False, keep=True)


def knit(x, y, p=3.0):
    """A jersey knit: columns of little V stitches."""
    col = np.floor(x / p)
    return np.sin(2 * math.pi * x / p) * 0.6 + np.sin(2 * math.pi * (y / p + 0.5 * (col % 2))) * 0.4


def flatlock(d, t, hh, m, width=2.2, depth=1.4, dark=0.16):
    """A flat-locked seam on the line d = 0 (pixels), t along it: a low ridge with a ladder of stitches across it
    and a groove each side. Returns the new height and multiplier."""
    ridge = line(d, width)
    groove = line(np.abs(d) - width * 1.25, 0.8)
    ladder = (np.sin(2 * math.pi * t / 3.0) > 0.1) * ridge
    hh = hh + depth * 0.8 * ridge - depth * groove + 0.5 * ladder
    m = m * (1 - dark * groove) * (1 + 0.07 * ladder) * (1 - 0.05 * ridge)
    return hh, m


def hem(d, t, hh, m, rows=(0.0, 4.0), fold=7.0):
    """A turned hem: d the distance in from the garment's edge (pixels, > 0 inside), t along it. The fold's step
    at `fold` in from the edge, and rows of cover-stitching."""
    step = smooth(fold + 1.5, fold - 1.5, d)
    hh = hh + 1.6 * step
    m = m * (1 - 0.10 * line(d - fold - 1.0, 1.2))
    for r in rows:
        st = stitch(d - (fold - 2.0 - r), t, 4.0, 0.6, 0.8)
        m = m * (1 - 0.22 * st)
        hh = hh - 0.9 * st
    return hh, m


def p_mjersey(h, w):
    """A loose trail jersey unrolled: u round the body from the middle of the chest (0), round the rider's left
    side, the spine (0.5) and back; v from the collar down to the hem. A fine melange knit, mesh panels down the
    sides, flat-locked seams, a ribbed collar, a cover-stitched hem, and the fine creases of a loose top on a
    rider leaning to the bars (its folds are modelled: tools/rider/hero.py)."""
    u, v, x, y = grid(h, w)
    fu = np.minimum(u, 1 - u)                                  # from the middle of the chest
    side = np.abs(fu - 0.25)                                   # from the side seam's middle
    panel = side < 0.05
    kn = knit(x, y, 3.0)
    holes = (np.sin(2 * math.pi * x / 4) * np.sin(2 * math.pi * (y + 2 * (np.floor(x / 4) % 2)) / 4)) > 0.55
    m = 1 + np.where(panel, -0.20 * holes, 0.035 * kn) + 0.02 * fnoise(h, w, 2.0, 201)
    hh = np.where(panel, -0.7 * holes, 0.22 * kn)
    # creases
    belly = smooth(0.26, 0.12, fu) * smooth(0.40, 0.62, v) * smooth(1.0, 0.9, v)
    across = fnoise(h, w, 3.4, 202, aniso=(1.0, 3.2))          # folds running round the body
    down = fnoise(h, w, 3.6, 203, aniso=(3.5, 1.0))            # folds hanging down it
    diag = fnoise(h, w, 3.6, 204)
    back = smooth(0.3, 0.42, fu)
    hang = (0.35 + 0.65 * smooth(0.55, 0.9, v)) * (0.5 + 0.5 * back)
    arm = np.exp(-((side / 0.09) ** 2 + ((v - 0.30) / 0.12) ** 2))
    fold = 1.0 * belly * across + 0.7 * hang * down + 0.9 * arm * diag + 0.3 * diag * (1 - 0.6 * back * smooth(0.6, 0.3, v))
    sharp = fold - 0.45 * np.abs(fold) ** 1.5                  # valleys a little sharper than crests
    # (the folds themselves are modelled, tools/rider/hero.py: these are only the fine creases between them)
    hh = hh + 2.2 * sharp
    m = m * (1 + 0.03 * np.clip(sharp, -2, 2)) * (1 + 0.045 * fnoise(h, w, 0.4, 206))        # a melange yarn
    ao = 1 - 0.07 * np.clip(-sharp, 0, 2)
    # and the sharp line along each modelled fold, which the mesh is too coarse to carry (the same curves, unrolled
    # as hero.trunk lays this region out: v 0.012 is the collar's top, 0.985 the hem; a texel is about 1.1 mm)
    import hero
    ft = hero.JERSEY[-1][0] - (v - 0.012) / 0.973 * (hero.JERSEY[-1][0] - hero.JERSEY[0][0])
    crease = hero.folds(ft, math.pi + 2 * math.pi * u, [(pts, 0.4 * amp, 0.42 * wd) for pts, amp, wd in hero.JERSEY_FOLDS], 0.16,
                         samples=220) / 0.0011
    crease = crease * smooth(0.56, 0.48, ft)
    hh = hh + crease
    m = m * (1 + 0.012 * np.clip(crease, -3, 3))
    ao = ao - 0.035 * np.clip(-crease, 0, 3)
    # seams: each side panel's two edges
    for edge in (0.2, 0.3, 0.7, 0.8):
        hh, m = flatlock((u - edge) * w, y, hh, m)
    # the collar: a ribbed band, a seam under it
    col = v < 0.034
    rib = np.sin(2 * math.pi * x / 3.0)
    m = np.where(col, 1 + 0.07 * rib, m)
    hh = np.where(col, 0.9 * rib + 1.5, hh)
    hh, m = flatlock((v - 0.036) * h, x, hh, m, 1.6, 1.2)
    # the hem
    hh, m = hem((0.992 - v) * h, x, hh, m, rows=(0.0, 3.5), fold=0.042 * h)
    return dict(mult=m, height=hh, rough=np.where(panel, 0.92, 0.88) + 0.03 * fnoise(h, w, 1.5, 205), ao=ao, tile=False)


def ripstop(x, y, h, w, seed, p=6.0):
    wv = np.sin(2 * math.pi * x / 2.0) * 0.5 + np.sin(2 * math.pi * y / 2.0) * 0.5
    g = np.maximum(line(((x + 0.5) % p) - p / 2, 0.7), line(((y + 0.5) % p) - p / 2, 0.7))
    return 0.02 * wv + 0.05 * g, 0.12 * wv + 0.32 * g


def p_ripstop(h, w):
    """Shorts fabric that tiles (the seat, under the jersey): a ripstop grid, soft folds."""
    u, v, x, y = grid(h, w)
    dm, dh = ripstop(x, y, h, w, 211)
    folds = fnoise(h, w, 3.6, 212, aniso=(0.8, 1.8))
    return dict(mult=1 + dm + 0.03 * folds + 0.02 * fnoise(h, w, 1.5, 213), height=dh + 0.5 * folds,
                rough=0.86 + 0.03 * fnoise(h, w, 1.5, 214), ao=1 - 0.06 * np.clip(-folds, 0, 2), tile=True)


def p_mshorts(h, w):
    """One leg of a pair of baggy shorts unrolled: u round the thigh from its front (0), v from the hip down to
    the hem above the knee. Both legs wear the same one, so it is the same either side: a seam down each side with
    its two rows of top-stitching, a panel seam slanting down the front, the hem, and the creases: bunched where
    the leg bends at the hip, pulled round the thigh, slack above the hem."""
    u, v, x, y = grid(h, w)
    fu = np.minimum(u, 1 - u)
    dm, dh = ripstop(x, y, h, w, 221)
    m = 1 + dm + 0.02 * fnoise(h, w, 1.6, 222)
    hh = dh
    across = fnoise(h, w, 3.4, 223, aniso=(1.0, 2.6))
    diag = fnoise(h, w, 3.6, 224)
    fold = (0.9 * smooth(0.5, 0.05, v) + 0.35) * across + (0.3 + 0.6 * smooth(0.6, 0.95, v)) * diag
    sharp = fold - 0.45 * np.abs(fold) ** 1.5
    hh = hh + 1.0 * sharp
    m = m * (1 + 0.02 * np.clip(sharp, -2, 2))
    ao = 1 - 0.05 * np.clip(-sharp, 0, 2)

    def seam(d, t, rows=(-3.5, 3.5)):
        nonlocal m, hh
        s = line(d, 1.0)
        m = m * (1 - 0.22 * s)
        hh = hh - 1.6 * s + 0.7 * line(d, 5.0)
        for r in rows:
            st = stitch(d - r, t, 4.0, 0.6, 0.75)
            m = m * (1 - 0.2 * st)
            hh = hh - 0.8 * st
    for c in (0.25, 0.75):
        seam((u - c) * w, y)
    for s in (1, -1):                                          # the front panel's seam, slanting out as it goes down
        c = (0.5 - s * 0.5) + s * (0.07 + 0.07 * v)
        seam((u - c) * w, y, rows=(s * 3.5,))
    seam((np.abs(u - 0.5) - (0.10 + 0.05 * (1 - v))) * w, y, rows=(3.5,))         # and the seat panel's, behind
    hh, m = hem((0.985 - v) * h, x, hh, m, rows=(0.0, 3.5), fold=0.04 * h)
    return dict(mult=m, height=hh, rough=0.86 + 0.03 * fnoise(h, w, 1.5, 225), ao=ao, tile=False)


def p_sleeve(h, w):
    """A loose sleeve unrolled: u round the arm from its top (0), the seam underneath (0.5); v from the shoulder
    to the cuff, whose band is the last sixth."""
    u, v, x, y = grid(h, w)
    kn = knit(x, y, 3.0)
    m = 1 + 0.035 * kn + 0.02 * fnoise(h, w, 2.0, 231)
    hh = 0.22 * kn
    fold = (0.5 + 0.6 * smooth(0.3, 0.8, v)) * fnoise(h, w, 3.4, 232, aniso=(1.0, 2.4)) + 0.4 * fnoise(h, w, 3.6, 233)
    sharp = fold - 0.45 * np.abs(fold) ** 1.5
    hh = hh + 0.8 * sharp
    m = m * (1 + 0.02 * np.clip(sharp, -2, 2)) * (1 + 0.045 * fnoise(h, w, 0.4, 235))
    hh, m = flatlock((u - 0.5) * w, y, hh, m)
    hh, m = hem((0.99 - v) * h, x, hh, m, rows=(0.0, 3.5), fold=0.07 * h)
    return dict(mult=m, height=hh, rough=0.88 + 0.03 * fnoise(h, w, 1.5, 234), ao=1 - 0.07 * np.clip(-sharp, 0, 2), tile=False)


def p_mglove(h, w):
    """A trail glove's hand, unrolled: u round it with the back of the hand in the middle (0.5) and the palm at
    the two edges, v from the cuff (0) to the knuckles (1). A stretch-knit back with a printed grip pattern
    over the knuckles and a pull tab at the cuff; a perforated suede palm, its seams round the heel of the hand."""
    u, v, x, y = grid(h, w)
    back = smooth(0.24, 0.28, u) * smooth(0.76, 0.72, u)
    kn = knit(x, y, 3.0)
    grain = fnoise(h, w, 1.0, 241)
    perf = (np.hypot(((x + 4) % 8) - 4, ((y + 4 * (np.floor(x / 8) % 2)) % 8) - 4) < 1.3)
    m = np.where(back > 0.5, 1 + 0.05 * kn, 1.06 + 0.035 * grain - 0.3 * perf) + 0.02 * fnoise(h, w, 2.0, 242)
    hh = np.where(back > 0.5, 0.3 * kn, 0.25 * grain - 1.2 * perf)
    rough = np.where(back > 0.5, 0.8, 0.9) + 0 * u
    # the seam where the back meets the palm, each side
    for c in (0.26, 0.74):
        s = line((u - c) * w, 1.1)
        m = m * (1 - 0.28 * s)
        hh = hh - 1.6 * s
        st = stitch((u - c) * w - 3.0 * np.sign(0.5 - c), y, 4.0, 0.6, 0.75)
        m = m * (1 - 0.2 * st)
    # the knuckles' print: rows of raised rubber bars across the back
    bars = (np.abs(((y - 0.62 * h) / (0.045 * h)) % 1.0 - 0.5) < 0.3) * smooth(0.60, 0.64, v) * smooth(0.97, 0.93, v) * smooth(0.33, 0.36, u) * smooth(0.67, 0.64, u)
    gaps = (np.abs(((u - 0.5) * 8) % 1.0 - 0.5) < 0.42)
    pr = bars * gaps
    m = m * (1 + 0.22 * pr)
    hh = hh + 1.5 * pr
    rough = np.where(pr > 0.5, 0.55, rough)
    # folds across the back of the hand where it bends at the wrist
    fold = fnoise(h, w, 3.2, 243, aniso=(1.0, 2.5)) * smooth(0.55, 0.2, v) * back
    hh = hh + 3.0 * fold
    m = m * (1 + 0.05 * fold)
    # the cuff: a ribbed band, its hem, a pull tab under the wrist
    cuff = v < 0.16
    rib = np.sin(2 * math.pi * x / 3.0)
    m = np.where(cuff, 1 + 0.06 * rib, m) * (1 - 0.25 * line((v - 0.165) * h, 1.2))
    hh = np.where(cuff, 0.8 * rib + 1.2, hh)
    tab = (np.minimum(u, 1 - u) < 0.045) & (v < 0.22)
    m = np.where(tab, 1.25 + 0.05 * np.sin(2 * math.pi * y / 2.0), m)
    hh = np.where(tab, 3.0, hh)
    return dict(mult=m, height=hh, rough=rough, tile=False)


def p_finger(h, w):
    """A glove's finger unrolled: u round it with its back in the middle, v from the knuckle to the tip. The
    side seams (fourchettes), the creases at its two joints, grip dots under the tip."""
    u, v, x, y = grid(h, w)
    back = smooth(0.2, 0.26, u) * smooth(0.8, 0.74, u)
    kn = knit(x, y, 3.0)
    grain = fnoise(h, w, 1.0, 251)
    m = np.where(back > 0.5, 1 + 0.05 * kn, 1.06 + 0.035 * grain) + 0.02 * fnoise(h, w, 2.0, 252)
    hh = np.where(back > 0.5, 0.3 * kn, 0.25 * grain)
    for c in (0.23, 0.77):
        s = line((u - c) * w, 1.0)
        m = m * (1 - 0.28 * s)
        hh = hh - 1.5 * s
    for k in (0.36, 0.68):
        cr = (line((v - k) * h, 1.2) + 0.6 * line((v - k) * h - 3.5, 1.0) + 0.6 * line((v - k) * h + 3.5, 1.0)) * (0.4 + 0.6 * back)
        m = m * (1 - 0.14 * cr)
        hh = hh - 1.2 * cr
    dots = (np.hypot(((x + 3) % 6) - 3, ((y + 3) % 6) - 3) < 1.5) * (1 - back) * smooth(0.6, 0.68, v)
    m = m * (1 + 0.2 * dots)
    hh = hh + 1.2 * dots
    m = m * (1 - 0.1 * smooth(0.93, 1.0, v))
    return dict(mult=m, height=hh, rough=np.where(back > 0.5, 0.8, 0.88) - 0.3 * dots, tile=False)


def p_mshoe(h, w):
    """A flat-pedal shoe's upper, unrolled: u from the heel (0) to the toe (1); v round it from the sole's edge on
    one side (0), over the top (0.5: the tongue and the laces) to the other edge (1). The same either side."""
    u, v, x, y = grid(h, w)
    wd = np.abs(v - 0.5) * 2                                   # 0 along the top, 1 at the sole's edge
    grain = fnoise(h, w, 0.8, 261)
    m = 1 + 0.03 * grain + 0.02 * fnoise(h, w, 2.2, 262)
    hh = 0.3 * grain
    rough = 0.62 + 0.04 * grain

    def seam(d, t, off=3.0, dark=0.42, deep=2.2):
        nonlocal m, hh
        s = line(d, 1.2)
        m = m * (1 - dark * s) * (1 + 0.07 * smooth(0.5, 3.0, d) - 0.04)
        hh = hh - deep * s + 1.6 * smooth(0.5, 5.0, d)       # the overlay stands proud on one side
        if off:
            st = stitch(d - off, t, 4.0, 0.6, 0.75)
            m = m * (1 - 0.24 * st)
            hh = hh - 0.8 * st
    # the collar round the ankle: a padded roll, the lining inside it
    cu, cv = 0.335, 0.5
    r = np.hypot((u - cu) / 0.125, (v - cv) / 0.30)
    inside = r < 0.86
    roll = np.exp(-((r - 1.0) / 0.13) ** 2)
    hh = hh + 3.5 * roll
    m = m * (1 + 0.05 * roll)
    mesh = (np.sin(2 * math.pi * x / 3) * np.sin(2 * math.pi * y / 3)) > 0.3
    m = np.where(inside, 0.8 - 0.1 * mesh, m)
    hh = np.where(inside, -2.0, hh)
    seam((r - 1.2) * 0.125 * w, np.arctan2(v - cv, u - cu) * 40, off=0)
    # the tongue and the eyestays either side of it, from the collar forward
    lace_u0, lace_u1 = 0.47, 0.735
    front = smooth(lace_u0 - 0.03, lace_u0, u) * smooth(lace_u1 + 0.02, lace_u1, u)
    stay = 0.21 - 0.05 * (u - lace_u0) / (lace_u1 - lace_u0)   # the eyestay's edge: the throat narrows forward
    tongue = (wd < stay - 0.055) * front
    m = np.where(tongue > 0.5, 0.92 - 0.1 * mesh, m)
    hh = np.where(tongue > 0.5, hh - 1.5, hh)
    rough = np.where(tongue > 0.5, 0.85, rough)
    on = (u > lace_u0 - 0.02) & (u < lace_u1 + 0.03)
    d_in = (wd - (stay - 0.055)) * h / 2
    d_out = (wd - (stay + 0.05)) * h / 2
    for d, off in ((d_in, 2.5), (d_out, -3.0)):
        s = line(d, 1.0) * on
        m = m * (1 - 0.26 * s)
        hh = hh - 1.5 * s
        st = stitch(d - off, x, 4.0, 0.6, 0.75) * on
        m = m * (1 - 0.24 * st)
    hh = hh + 1.2 * ((wd > stay - 0.055) & (wd < stay + 0.05) & on)
    # six pairs of eyelets, the laces crossing between them, and their bow at the top
    n = 6
    eu = np.linspace(lace_u0 + 0.012, lace_u1 - 0.008, n)
    ev = [0.5 * (stay[0, int(np.clip(e * w, 0, w - 1))] - 0.005) for e in eu]
    lace = np.zeros((h, w))
    for k in range(n):
        for s in (-1, 1):
            ex, ey = eu[k] * w, (0.5 + s * ev[k]) * h
            rr = np.hypot(x - ex, y - ey)
            m = m * (1 - 0.5 * line(rr - 2.6, 0.9)) * (1 - 0.6 * (rr < 1.8))
            hh = hh + 1.2 * line(rr - 2.6, 1.0)
            if k + 1 < n:
                dd, _ = seg(x, y, ex, ey, eu[k + 1] * w, (0.5 - s * ev[k + 1]) * h)
                lace = np.maximum(lace, smooth(2.6, 1.4, dd) * (1.0 if s > 0 else 0.92))
        dd, _ = seg(x, y, eu[k] * w, (0.5 - ev[k]) * h, eu[k] * w, (0.5 + ev[k]) * h)
        if k in (0, n - 1):
            lace = np.maximum(lace, smooth(2.6, 1.4, dd))
    for s in (-1, 1):                                          # the bow's loops and ends
        for (a, b, c, d2) in ((0.0, 0.0, -0.03, 0.10), (0.0, 0.0, 0.03, 0.13), (-0.03, 0.10, 0.012, 0.03)):
            dd, _ = seg(x, y, (eu[0] + a) * w, (0.5 + s * b) * h, (eu[0] + c) * w, (0.5 + s * d2) * h)
            lace = np.maximum(lace, smooth(2.4, 1.3, dd) * 0.95)
    braid = 0.85 + 0.15 * np.sin(2 * math.pi * (x + y) / 2.5)
    m = np.where(lace > 0.05, m * (1 - lace) + lace * 1.45 * braid, m)
    hh = hh + 3.0 * lace
    rough = np.where(lace > 0.5, 0.85, rough)
    # the toe cap, its perforations; the quarter's overlay sweeping back from the laces; the heel counter
    cap = u - (0.80 + 0.06 * wd ** 2)
    seam(-cap * w, y)
    perf = (np.hypot(((x + 4) % 8) - 4, ((y + 4 * (np.floor(x / 8) % 2)) % 8) - 4) < 1.2) * smooth(0.0, 0.02, cap) * smooth(0.16, 0.13, cap) * (wd < 0.55)
    m = m * (1 - 0.4 * perf)
    hh = hh - 1.2 * perf
    seam((wd - (0.26 + 2.2 * np.clip(lace_u0 + 0.16 - u, 0, 1) ** 1.0 + 0.9 * np.clip(u - 0.62, 0, 1))) * h / 2 * ((u > 0.36) & (u < 0.80)) + 99 * ((u <= 0.36) | (u >= 0.80)), x)
    seam((u - (0.16 + 0.08 * (1 - wd))) * w * (wd > 0.18) + 99 * (wd <= 0.18), y)
    pull = (wd < 0.06) & (u < 0.2) & (u > 0.03)                # the heel's pull loop
    m = np.where(pull, 1.2 + 0.06 * np.sin(2 * math.pi * x / 2.0), m)
    hh = np.where(pull, hh + 2.5, hh)
    # the rand: a rubber band round the bottom of the upper, a line along its top; dust on it and up the sides
    rand = smooth(0.86, 0.88, wd)
    m = m * (1 - 0.28 * line((wd - 0.87) * h / 2, 1.1)) * (1 + 0.10 * rand)
    hh = hh + 1.5 * rand
    rough = np.where(rand > 0.5, 0.8, rough)
    res = dict(mult=m, height=hh, rough=rough, tile=False)
    film = smooth(0.35, 1.0, wd) * (0.5 + 0.5 * smooth(-0.5, 1.0, fnoise(h, w, 2.4, 263)))
    spl = np.clip(blur(np.random.default_rng(264).random((h, w)) < 0.012, 0.6) * 2.2, 0, 1) * 0.4 * smooth(0.2, 0.8, wd)
    d = np.clip(0.38 * film + spl, 0, 1)
    res["mult"] = m * (1 + 1.0 * d)
    res["tint"] = 1 + (DUST - 1)[None, None, :] * np.clip(d * 2.2, 0, 1)[..., None]
    res["rough"] = rough + (0.9 - rough) * np.clip(d * 1.5, 0, 1)
    return res


def p_msole(h, w):
    """A flat-pedal shoe's sole from below: u from the heel to the toe, v across it. Rows of round lugs, bigger
    under the ball of the foot where the pedal's pins bite, grooves across where it flexes, a rim round the edge."""
    u, v, x, y = grid(h, w)
    p = 9.0
    row = np.floor(y / p)
    cx, cy = ((x + 0.5 * p * (row % 2)) % p) - p / 2, (y % p) - p / 2
    r = np.maximum(np.abs(cx), np.abs(cy) * 0.87 + np.abs(cx) * 0.5)          # hexagons
    lug = smooth(3.9, 3.0, r)
    flex = line(((u - 0.55) * w) % (0.09 * w) - 0.045 * w, 1.6) * smooth(0.45, 0.5, u) * smooth(0.8, 0.75, u)
    lug = lug * (1 - flex)
    rim = smooth(0.06, 0.03, np.minimum(v, 1 - v)) + smooth(0.03, 0.015, np.minimum(u, 1 - u))
    lug = np.maximum(lug, np.clip(rim, 0, 1))
    wear = fnoise(h, w, 2.0, 271)
    m = (0.72 + 0.4 * lug) * (1 + 0.04 * wear)
    res = dict(mult=m, height=3.5 * lug, rough=0.92 - 0.1 * lug, ao=0.55 + 0.45 * lug, tile=False)
    d = (1 - lug) * 0.6 + 0.2 * specks(h, w, 272, 0.02, 0.8)                  # dirt packed between the lugs
    res["mult"] = m * (1 + 0.9 * d)
    res["tint"] = 1 + (DUST - 1)[None, None, :] * np.clip(d * 1.6, 0, 1)[..., None]
    return res


def p_kneepad(h, w):
    """A knee sleeve unrolled: u round the leg from its front (0 and 1), v from its top band above the knee to
    its bottom band on the shin. A ribbed knit sleeve; over the front a tough cover on the pad, embossed in
    hexagons and stitched round its edge; mesh behind the knee."""
    u, v, x, y = grid(h, w)
    fu = np.minimum(u, 1 - u)
    rib = np.sin(2 * math.pi * x / 3.0)
    m = 1 + 0.05 * rib + 0.02 * fnoise(h, w, 2.0, 281)
    hh = 0.6 * rib
    rough = 0.85 + 0 * u
    # the pad's cover: a rounded panel down the front
    rr = (np.maximum(fu / 0.21, 0) ** 4 + (np.abs(v - 0.5) / 0.36) ** 4) ** 0.25
    pad = smooth(1.0, 0.96, rr)
    p = 10.0
    row = np.floor(y / (p * 0.87))
    cx, cy = ((x + 0.5 * p * (row % 2)) % p) - p / 2, (y % (p * 0.87)) - p * 0.435
    hx = np.maximum(np.abs(cx), np.abs(cy) * 0.87 + np.abs(cx) * 0.5)
    hexes = smooth(4.4, 3.4, hx)
    m = np.where(pad > 0.5, 0.95 + 0.10 * hexes + 0.03 * fnoise(h, w, 1.0, 282), m)
    hh = np.where(pad > 0.5, 4.0 * smooth(1.0, 0.8, rr) + 1.6 * hexes, hh)
    rough = np.where(pad > 0.5, 0.7, rough)
    edge = (rr - 1.0) * 0.21 * w
    m = m * (1 - 0.3 * line(edge, 1.2))
    st = stitch(edge + 4.0, x + y, 4.0, 0.6, 0.8)
    m = m * (1 - 0.25 * st)
    # mesh behind the knee
    back = smooth(0.36, 0.40, fu) * smooth(0.2, 0.26, v) * smooth(0.8, 0.74, v)
    holes = (np.sin(2 * math.pi * x / 4) * np.sin(2 * math.pi * y / 4)) > 0.45
    m = m * (1 - 0.28 * back * holes)
    hh = hh - 0.8 * back * holes
    # where it bends: creases across the back and sides at the knee
    cr = fnoise(h, w, 3.2, 283, aniso=(1.0, 3.0)) * np.exp(-((v - 0.5) / 0.14) ** 2) * (1 - pad)
    hh = hh + 3.5 * cr
    m = m * (1 + 0.05 * cr)
    # the elastic bands top and bottom, a gripper line inside each
    for a, b in ((0.0, 0.085), (0.925, 1.0)):
        band = (v >= a) & (v < b)
        ribs = np.sin(2 * math.pi * y / 2.5)
        m = np.where(band, 1.04 + 0.06 * ribs, m)
        hh = np.where(band, 1.5 + 0.6 * ribs, hh)
    m = m * (1 - 0.25 * line((v - 0.088) * h, 1.2)) * (1 - 0.25 * line((v - 0.922) * h, 1.2))
    # the knit is cloth; the pad's moulded cover has a dull sheen of its own
    return dict(mult=m, height=hh, rough=np.where(pad > 0.5, 0.55, rough), look=np.where(pad > 0.5, 0.12, LOOK["kneepad"]), tile=False)


def p_sock(h, w):
    u, v, x, y = grid(h, w)
    rib = np.sin(2 * math.pi * x / 8)
    kn = knit(x, y, 2.0)
    return dict(mult=1 + 0.07 * rib + 0.03 * kn + 0.02 * fnoise(h, w, 1.5, 291), height=1.4 * rib + 0.25 * kn, rough=0.86 + 0 * u,
                tile=True)


def p_lens(h, w):
    """A shield lens: darker at the top, a pale band of sky across it."""
    u, v, x, y = grid(h, w)
    sky = np.exp(-((v - 0.32 - 0.1 * (u - 0.5) ** 2) / 0.12) ** 2)
    return dict(mult=(1 + 0.3 * (0.5 - v)) * (1 + 0.9 * sky), tint=1 + np.array([-0.1, 0.0, 0.14])[None, None, :] * sky[..., None],
                height=0 * u, rough=0.12 + 0 * u, tile=False)


def p_mlens(h, w):
    """The mountain biker's glasses. The top four fifths is the lens, u from his right temple to his left, v from
    the brow down to the cheek (build_rider.mtb_glasses): a brown smoke tint, darker at the top, through which the
    shade of the eye sockets and the lit skin of the cheeks and the nose just show, and a pale band of sky across
    it. Under that a strip of plain black plastic for the frame."""
    u, v, x, y = grid(h, w)
    vl = v / 0.80
    du = np.abs(u - 0.5)
    m = 0.86 + 0.34 * smooth(0.05, 0.95, vl)
    socket = np.exp(-(((du - 0.185) / 0.115) ** 2 + ((vl - 0.36) / 0.20) ** 2))
    eye = np.exp(-(((du - 0.185) / 0.060) ** 2 + ((vl - 0.37) / 0.055) ** 2))
    brow = np.exp(-(((du - 0.19) / 0.13) ** 2 + ((vl - 0.06 - 0.5 * (du - 0.19) ** 2) / 0.05) ** 2))
    cheek = np.exp(-(((du - 0.20) / 0.16) ** 2 + ((vl - 0.92) / 0.26) ** 2)) + 0.7 * np.exp(-((du / 0.05) ** 2 + ((vl - 0.42) / 0.3) ** 2))
    m = m * (1 - 0.30 * socket) * (1 - 0.30 * eye) * (1 - 0.22 * brow) * (1 + 0.38 * cheek)
    sky = np.exp(-((vl - 0.24 - 0.5 * (u - 0.5) ** 2) / 0.10) ** 2)
    m = m * (1 + 0.30 * sky)
    tint = 1 + np.array([0.20, 0.03, -0.10])[None, None, :] * cheek[..., None] + np.array([-0.10, 0.0, 0.16])[None, None, :] * sky[..., None]
    lens = v < 0.83
    m = np.where(lens, m, 0.62)
    tint = np.where(lens[..., None], tint, np.array([0.95, 0.97, 1.08])[None, None, :])
    return dict(mult=m, tint=tint, height=0 * u, rough=np.where(lens, 0.12, 0.38), look=np.where(lens, 0.5, 0.3), tile=False, keep=True)


def p_mshell(h, w):
    """The trail helmet's shell, in the grid it is made on (u across it from the rider's left, v from brow to
    tail): a matt moulded skin with the faint lines of its mould, a few scuffs, and the shade that gathers
    round the mouth of each vent (build_rider.mtb_helmet cuts them: the same columns and stations)."""
    u, v, x, y = grid(h, w)
    g = fnoise(h, w, 1.0, 301)
    sc = scratches(h, w, 302, 10, (10, 40), 0.6)
    m = 1 + 0.012 * g + 0.015 * fnoise(h, w, 2.6, 303) - 0.05 * sc
    hh = 0.02 * g - 0.3 * sc
    for c in (0.5,):
        s = line((u - c) * w, 0.9)
        m = m * (1 - 0.05 * s)
        hh = hh - 0.5 * s
    # the vents: 44 columns across the shell (22 each side of the middle), 28 stations from brow to tail
    vent = np.zeros((h, w))
    du = np.abs(u - 0.5) * 44
    for c0, c1, spans in ((3, 5, ((3, 6), (9, 15), (18, 20))), (13, 15, ((9, 14),)), (0, 5, ((21, 23),))):
        for v0, v1 in spans:
            dx = np.maximum(np.maximum(c0 - du, du - c1), 0) / 44 * w
            dy = np.maximum(np.maximum(v0 / 28 - v, v - v1 / 28), 0) * h
            vent = np.maximum(vent, np.exp(-(np.hypot(dx, dy) / 9.0) ** 1.4))
    m = m * (1 - 0.22 * vent)
    return dict(mult=m, height=hh, rough=0.80 + 0.03 * g - 0.12 * sc, ao=1 - 0.35 * vent, tile=False)


def p_eps(h, w):
    """Expanded polystyrene, seen in a helmet's vents: fused beads."""
    d, val = cells(h, w, 7, 311)
    bead = np.sqrt(np.clip(1 - (d / 0.62) ** 2, 0, 1))
    return dict(mult=(0.8 + 0.3 * bead) * (1 + 0.08 * (val - 0.5)), height=3.0 * bead, rough=0.9 + 0 * d, ao=0.5 + 0.5 * bead, tile=True)


def p_strap(h, w):
    """Helmet-strap webbing: a herringbone twill running along v."""
    u, v, x, y = grid(h, w)
    zig = np.abs(((x / 4.0) % 2.0) - 1.0) * 4.0
    wv = np.sin(2 * math.pi * (y + zig) / 3.0)
    edge = smooth(0.12, 0.04, np.minimum(u, 1 - u))
    return dict(mult=(1 + 0.12 * wv) * (1 - 0.2 * edge), height=0.8 * wv + 1.0 * edge, rough=0.75 + 0 * u, tile=True)


# ---------------------------------------------------------------- bike
def p_paint(h, w, dust=0.0, seed=101):
    """A frame's paint: a satin clear coat with a little orange peel, the sparkle of a metallic base, the odd
    stone chip and hairline scratch, smears that change how it shines."""
    peel = fnoise(h, w, 2.6, seed)
    flake = specks(h, w, seed + 1, 0.03, 0.45)
    chips = smooth(0.55, 0.8, specks(h, w, seed + 2, 0.00005, 1.4))
    sc = scratches(h, w, seed + 3, 7, (15, 70), 0.5)
    smear = smooth(-0.5, 1.5, fnoise(h, w, 3.0, seed + 4))
    m = (1 + 0.012 * fnoise(h, w, 2.5, seed + 5) + 0.05 * flake) * (1 - 0.45 * chips) * (1 + 0.10 * sc)
    r = dict(mult=m, height=0.035 * peel - 0.8 * chips - 0.25 * sc, rough=0.36 + 0.02 * peel + 0.10 * smear + 0.4 * chips + 0.25 * sc, tile=True)
    return dusty(r, h, w, seed + 6, dust) if dust else r


def p_paint_dust(h, w):
    return p_paint(h, w, 1.0, 401)


def p_black(h, w, dust=0.0, seed=411):
    """Satin black: anodised alloy, a fork's lowers, moulded plastic. A fine grain, a few rub marks."""
    g = fnoise(h, w, 0.6, seed)
    sc = scratches(h, w, seed + 1, 9, (10, 60), 0.5)
    r = dict(mult=1 + 0.03 * g + 0.02 * fnoise(h, w, 2.4, seed + 2) + 0.5 * sc, height=0.12 * g - 0.4 * sc,
             rough=0.46 + 0.03 * g + 0.08 * smooth(-0.5, 1.5, fnoise(h, w, 3.0, seed + 3)), tile=True)
    return dusty(r, h, w, seed + 4, dust) if dust else r


def p_black_dust(h, w):
    return p_black(h, w, 1.0, 421)


def p_carbon(h, w):
    """Carbon under a matt lacquer: a 2 x 2 twill, faint."""
    u, v, x, y = grid(h, w)
    tow = 6
    cell = ((x // tow) + (y // tow)) % 4 < 2
    fx, fy = (x % tow) / tow - 0.5, (y % tow) / tow - 0.5
    fibre = np.where(cell, np.cos(fy * math.pi), np.cos(fx * math.pi))
    strand = np.where(cell, np.sin(2 * math.pi * y / 1.5), np.sin(2 * math.pi * x / 1.5))
    m = 1 + 0.05 * (cell - 0.5) + 0.04 * (fibre - 0.64) + 0.012 * strand + 0.015 * fnoise(h, w, 2.5, 431)
    return dict(mult=m, height=0.2 * fibre, rough=0.42 + 0.06 * (cell - 0.5) + 0.04 * smooth(-0.5, 1.5, fnoise(h, w, 3.0, 432)), tile=True)


def p_metal(h, w):
    """Brushed alloy or steel: fine streaks along u."""
    st = fnoise(h, w, 1.0, 111, aniso=(8.0, 0.15))
    fine = fnoise(h, w, 0.3, 113, aniso=(6.0, 0.3))
    return dict(mult=1 + 0.07 * st + 0.03 * fine + 0.02 * fnoise(h, w, 2.0, 112), height=0.12 * st + 0.08 * fine, rough=0.38 + 0.05 * st, tile=True)


def p_stanchion(h, w):
    """A fork's stanchion or a shock's shaft: hard anodising polished by its seals, the faintest streaks along it (v)."""
    st = fnoise(h, w, 1.2, 441, aniso=(0.15, 8.0))
    return dict(mult=1 + 0.035 * st + 0.015 * fnoise(h, w, 2.5, 442), height=0.04 * st, rough=0.3 + 0.03 * st, tile=True)


def p_rubber(h, w):
    g = fnoise(h, w, 0.4, 121)
    return dict(mult=1 + 0.04 * g + 0.03 * fnoise(h, w, 2.0, 122), height=0.2 * g, rough=0.86 + 0.03 * g, tile=True)


def p_saddle(h, w):
    """A saddle's cover: a fine leather grain, rows of pin-prick perforations."""
    u, v, x, y = grid(h, w)
    d, _ = cells(h, w, 4, 451)
    grain = smooth(0.3, 0.62, d)
    perf = np.hypot(((x + 7) % 14) - 7, ((y + 7 * (np.floor(x / 14) % 2)) % 14) - 7) < 1.2
    return dict(mult=(1 - 0.06 * grain + 0.03 * fnoise(h, w, 2.0, 452)) * (1 - 0.4 * perf), height=-0.5 * grain - 1.5 * perf,
                rough=0.62 + 0.08 * grain, tile=True)


def p_grip(h, w):
    """A lock-on grip: u round the bar, v along it. Diamonds of knurling, a band of ribs."""
    u, v, x, y = grid(h, w)
    p = 14.0
    a, b = ((x + y) % p) / p - 0.5, ((x - y) % p) / p - 0.5
    k = smooth(0.5, 0.3, np.maximum(np.abs(a), np.abs(b)) * 2 * 0.62 + 0.19)
    ribs = (np.sin(2 * math.pi * y / 7.0) > 0) * 1.0
    zone = (v > 0.75)
    pat = np.where(zone, ribs, k)
    d = specks(h, w, 461, 0.01, 0.8)
    return dict(mult=(0.86 + 0.24 * pat) * (1 + 0.5 * d * (1 - pat)), tint=1 + (DUST - 1)[None, None, :] * (d * (1 - pat))[..., None],
                height=3.2 * pat, rough=0.92 - 0.1 * pat, ao=0.6 + 0.4 * pat, tile=True)


def p_rib(h, w):
    """A chainstay's rubber guard: raised blocks along it (v), to quiet the chain."""
    u, v, x, y = grid(h, w)
    blk = smooth(0.5, 0.3, np.abs(((y / 14.0) % 1.0) - 0.5) * 2 * 0.7) * smooth(0.5, 0.36, np.abs(((x / (w / 2.0)) % 1.0) - 0.5))
    g = fnoise(h, w, 0.5, 471)
    return dict(mult=(0.9 + 0.16 * blk) * (1 + 0.03 * g), height=4.0 * blk + 0.15 * g, rough=0.85 + 0 * u, ao=0.65 + 0.35 * blk, tile=True)


def p_knob(h, w):
    """The top of a tyre's knob: a sipe cut across it, its edges scuffed pale, dust."""
    u, v, x, y = grid(h, w)
    g = fnoise(h, w, 0.5, 481)
    sipe = line((v - 0.5) * h, 1.6) * smooth(0.12, 0.2, u) * smooth(0.88, 0.8, u)
    edge = smooth(0.16, 0.02, np.minimum(np.minimum(u, 1 - u), np.minimum(v, 1 - v)))
    r = dict(mult=(1 + 0.05 * g) * (1 - 0.5 * sipe) * (1 + 0.25 * edge), height=0.3 * g - 2.5 * sipe - 1.5 * edge, rough=0.88 + 0 * u, tile=True)
    return dusty(r, h, w, 482, 0.6)


def p_mtyre(h, w):
    """A trail tyre's casing between the knobs (they are modelled): u along it, v across from bead to bead.
    Under the tread a pebbled mould skin with the dust the knobs throw up; on the sidewalls the casing's fine
    diagonal threads, the mould's raised rings, a band of file pattern at the shoulder, a bead line by the rim."""
    u, v, x, y = grid(h, w)
    c = np.abs(v - 0.5) * 2
    side = smooth(0.50, 0.54, c)
    g = fnoise(h, w, 0.5, 491)
    threads = np.sin(2 * math.pi * (x + y * np.sign(v - 0.5)) / 4.0)
    file_ = (np.sin(2 * math.pi * x / 4.0) > 0) * smooth(0.56, 0.58, c) * smooth(0.66, 0.64, c)
    rings = sum(line((c - k) * h / 2, w_) for k, w_ in ((0.545, 1.2), (0.67, 0.9), (0.70, 0.9), (0.90, 1.4), (0.955, 1.0)))
    vent = np.hypot(((x + 20) % 40) - 20, (c - 0.80) * h / 2) < 1.6          # the mould's vent pips
    m = 1 + side * (0.10 + 0.045 * threads) + 0.05 * g * (1 - side) + 0.12 * file_ + 0.10 * rings + 0.2 * vent
    hh = 0.3 * side * threads + 0.5 * g * (1 - side) + 1.5 * file_ + 1.6 * rings + 2.0 * vent
    r = dict(mult=m, height=hh, rough=0.86 + 0.04 * side, tile=True)
    film = (1 - side) * (0.55 + 0.45 * smooth(-1, 1, fnoise(h, w, 2.0, 492))) + side * 0.22 * smooth(-0.3, 1.5, fnoise(h, w, 2.4, 493))
    spl = np.clip(blur(np.random.default_rng(494).random((h, w)) < 0.012, 0.6) * 2.2, 0, 1) * 0.4 * (0.4 + 0.6 * (1 - side))
    d = np.clip(0.45 * film + spl, 0, 1)
    r["mult"] = m * (1 + 1.3 * d)
    r["tint"] = 1 + (DUST - 1)[None, None, :] * np.clip(d * 2.0, 0, 1)[..., None]
    r["rough"] = r["rough"] + (0.95 - r["rough"]) * d
    return r


def p_chain(h, w):
    """Two pitches of chain from the side, cut out: an outer link (two waisted plates end to end over the
    inner one's), the rollers between, the pins' riveted heads."""
    u, v, x, y = grid(h, w)
    px = lambda uu: (uu) * w
    yy = (v - 0.5) * h

    def plate(u0, u1, r_end, waist):
        """A figure-of-eight plate between pins at u0 and u1."""
        xx = x - px(u0)
        ln = px(u1) - px(u0)
        t = np.clip(xx / ln, 0, 1)
        r0 = np.hypot(xx, yy)
        r1 = np.hypot(xx - ln, yy)
        ends = (r0 < r_end) | (r1 < r_end)
        mid = (xx > 0) & (xx < ln) & (np.abs(yy) < waist + (r_end - waist) * np.abs(2 * t - 1) ** 2.2)
        return ends | mid
    outer = plate(0.25, 0.75, 0.46 * h, 0.27 * h)
    inner = plate(-0.25, 0.25, 0.42 * h, 0.25 * h) | plate(0.75, 1.25, 0.42 * h, 0.25 * h)
    roller = np.zeros((h, w), bool)
    for pin in (0.25, 0.75):
        roller |= np.hypot(x - px(pin), yy) < 0.36 * h
    mask = outer | inner | roller
    m = np.where(outer, 1.12, np.where(inner, 0.86, 0.7)) * (1 + 0.04 * fnoise(h, w, 1.0, 501))
    hh = np.where(outer, 3.0, np.where(inner, 1.5, 0.5))
    for pin in (0.25, 0.75):
        r = np.hypot(x - px(pin), yy)
        m = m * (1 - 0.45 * line(r - 0.2 * h, 1.2)) * (1 + 0.25 * (r < 0.15 * h))
        hh = hh + 1.5 * (r < 0.17 * h)
    edge = blur(mask.astype(float), 1.2)
    m = m * (0.75 + 0.25 * smooth(0.5, 0.95, edge))           # the plates' chamfered edges, the oil in the corners
    grime = specks(h, w, 502, 0.02, 0.8)
    return dict(mult=m * (1 - 0.25 * grime), height=hh, rough=0.42 + 0.3 * (m < 0.8) + 0.3 * grime, mask=mask.astype(float), tile=True, keep=True)


def p_chain_top(h, w):
    """The same two pitches from above: the outer plates' edges, the inner ones inside them, the rollers between."""
    u, v, x, y = grid(h, w)
    c = np.abs(v - 0.5) * 2
    seg_ = ((u + 0.25) % 1.0) < 0.5                              # an outer link, then an inner
    wide = np.where(seg_, 1.0, 0.72)
    plate = (c < wide) & (c > wide - 0.3)
    roller = (np.abs(((u + 0.25) % 0.5) - 0.0) < 0.14) | (np.abs(((u + 0.25) % 0.5) - 0.5) < 0.14)
    roller = roller & (c < 0.5)
    mask = plate | roller
    m = np.where(plate, np.where(seg_, 1.1, 0.9), 0.8) * (1 + 0.04 * fnoise(h, w, 1.0, 511))
    return dict(mult=m, height=2.0 * plate + 1.0 * roller, rough=0.45 + 0 * u, mask=mask.astype(float), tile=True, keep=True)


def p_tape(h, w):
    """Bar tape: u round the bar, v along it; the wraps lap at a slant."""
    u, v, x, y = grid(h, w)
    p = (u + 3 * v) % 1.0
    lap = line(np.minimum(p, 1 - p) * w / 3.0, 1.6)
    dots = (np.sin(2 * math.pi * x / 8) * np.sin(2 * math.pi * y / 8)) > 0.7
    return dict(mult=(1 - 0.4 * lap) * (1 - 0.15 * dots) * (1 + 0.08 * (p - 0.5)), height=4.0 * p - 2.0 * lap - 0.8 * dots,
                rough=0.85 + 0 * u, tile=True)


def p_tyre_road(h, w):
    """u along the tyre, v across it from bead to bead."""
    u, v, x, y = grid(h, w)
    c = np.abs(v - 0.5)
    side = smooth(0.30, 0.34, c)
    shoulder = smooth(0.12, 0.16, c) * (1 - side)
    file_ = np.sin(2 * math.pi * (x + 2.0 * y * np.sign(v - 0.5)) / 8)
    threads = np.sin(2 * math.pi * (x + y) / 4)
    m = 1 + 0.10 * shoulder * (file_ > 0.2) * -1 + side * (0.22 + 0.04 * threads) + 0.03 * fnoise(h, w, 1.0, 131)
    m = m * (1 - 0.3 * line((c - 0.32) * h, 1.0)) * (1 - 0.25 * line((c - 0.47) * h, 1.5))
    hh = 1.6 * shoulder * (file_ > 0.2) + 0.3 * side * threads + 0.12 * fnoise(h, w, 0.5, 132) * (1 - side)
    return dict(mult=m, height=hh, rough=0.82 + 0.06 * side, tile=True)


def polar(h, w):
    u, v, x, y = grid(h, w)
    dx, dy = (u - 0.5) * 2, (v - 0.5) * 2
    return np.hypot(dx, dy), np.arctan2(dy, dx)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def p_rotor(h, w):
    """A brake disc, cut out: the braking track drilled and slotted in a pattern that repeats twelve times round
    it, its edge scalloped; six swept arms; the carrier with its six bolts. Stainless, ground in circles, the
    track polished by the pads."""
    r, a = polar(h, w)
    n = 12
    sa = (a * n / (2 * math.pi)) % 1.0                         # across one repeat
    track = (r > 0.775) & (r < 0.985 - 0.016 * (np.cos(2 * math.pi * sa) > 0.55))
    holes = np.zeros_like(track)
    for rk, tk, rad in ((0.815, 0.18, 0.017), (0.855, 0.36, 0.019), (0.895, 0.54, 0.019), (0.935, 0.72, 0.017)):
        holes |= np.hypot(r - rk, r * (sa - tk) * 2 * math.pi / n) < rad
    holes |= (np.abs((r - 0.875) + 2.2 * r * (sa - 0.90) * 2 * math.pi / n) < 0.011) & (np.abs(r - 0.875) < 0.06)     # a slanted slot
    arms = np.zeros_like(track)
    for k in range(6):
        phi = k * math.pi / 3 + 1.25 * (r - 0.3)
        arms |= (np.abs(wrap(a - phi)) * r < 0.05 - 0.02 * smooth(0.3, 0.8, r)) & (r > 0.27) & (r < 0.80)
    carrier = (r < 0.34) & (r > 0.14)
    bolts = np.zeros_like(track)
    for k in range(6):
        bolts |= np.hypot(r * np.cos(a) - 0.245 * math.cos(k * math.pi / 3 + 0.5), r * np.sin(a) - 0.245 * math.sin(k * math.pi / 3 + 0.5)) < 0.034
    mask = ((track & ~holes) | arms | carrier) & (r <= 1.0)
    turn = np.sin(r * w * 0.9) * 0.5 + fnoise(h, w, 0.8, 151) * 0.3
    worn = (r > 0.80) & (r < 0.972)
    m = (1 + 0.05 * turn) * np.where(worn, 1.12, 0.84) * (1 - 0.45 * bolts)
    edge = blur(mask.astype(float), 1.5)
    m = m * (0.8 + 0.2 * smooth(0.5, 0.98, edge))
    return dict(mult=m, height=0.5 * turn * worn + 2.0 * smooth(0.5, 0.95, edge) + 1.5 * bolts, rough=np.where(worn, 0.34, 0.5) + 0.0 * r,
                mask=mask.astype(float), tile=False, keep=True)


def spider(h, w, arms, sweep, seed):
    """The middle of a chainring, cut out (its teeth are modelled round the card): the band the teeth stand on,
    arms in to the boss on the crank's axle, with its lock ring."""
    r, a = polar(h, w)
    band = (r > 0.80) & (r <= 1.0)
    arm = np.zeros_like(band)
    for k in range(arms):
        phi = k * 2 * math.pi / arms + sweep * (r - 0.4)
        arm |= np.abs(wrap(a - phi)) * r < 0.085 + 0.08 * smooth(0.62, 0.86, r) + 0.06 * smooth(0.5, 0.36, r)
    boss = r < 0.40
    mask = (band | arm | boss) & (r <= 1.0)
    edge = blur(mask.astype(float), 1.5)
    g = fnoise(h, w, 0.8, seed)
    m = (1 + 0.03 * g) * (0.8 + 0.2 * smooth(0.5, 0.98, edge))
    m = m * (1 - 0.3 * line((r - 0.30) * w / 2, 1.5)) * (1 - 0.3 * line((r - 0.22) * w / 2, 1.2)) * (1 + 0.12 * (r > 0.9))
    notch = (np.cos(a * 16) > 0.5) & (r > 0.24) & (r < 0.29)
    m = m * (1 - 0.3 * notch)
    return dict(mult=m, height=2.0 * smooth(0.5, 0.95, edge) + 1.0 * (r < 0.30) - 1.0 * notch, rough=0.45 + 0.04 * g, mask=mask.astype(float),
                tile=False, keep=True)


def p_spider(h, w):
    return spider(h, w, 4, 0.0, 161)


def p_mspider(h, w):
    return spider(h, w, 8, 0.5, 162)


def p_cogface(h, w):
    """The face of a cassette's big alloy cog inside its teeth (they are modelled): a web of slim swept spokes."""
    r, a = polar(h, w)
    band = (r > 0.84) & (r <= 1.0)
    inner = r < 0.40
    sp = np.zeros_like(band)
    n = 16
    for k in range(n):
        phi = k * 2 * math.pi / n + 0.9 * (r - 0.4)
        sp |= np.abs(wrap(a - phi)) * r < 0.036
    ringlet = np.abs(r - 0.62) < 0.02
    mask = (band | inner | sp | ringlet) & (r <= 1.0)
    edge = blur(mask.astype(float), 1.3)
    turn = np.sin(r * w * 0.8)
    m = (1 + 0.04 * turn + 0.03 * fnoise(h, w, 1.0, 171)) * (0.8 + 0.2 * smooth(0.5, 0.98, edge))
    return dict(mult=m, height=0.3 * turn + 2.0 * smooth(0.5, 0.95, edge), rough=0.4 + 0 * r, mask=mask.astype(float), tile=False, keep=True)


# name: (x, y, w, h in pixels, painter, metres a tile spans or None)
LAYOUT = {
    "rider": {
        "torso": (0, 0, 512, 384, p_torso, None),
        "helmet": (512, 0, 256, 256, p_helmet, None),
        "shoe": (512, 256, 256, 128, p_shoe, None),
        "glove": (768, 256, 128, 128, p_glove, None),
        "lens": (896, 256, 128, 128, p_lens, None),
        "lycra": (0, 384, 256, 256, p_lycra, 0.20),
        "ripstop": (256, 384, 256, 256, p_ripstop, 0.20),
        "skin": (512, 384, 256, 256, p_skin, 0.16),
        "hair": (768, 384, 128, 128, p_hair, 0.10),
        "sock": (896, 384, 128, 128, p_sock, 0.05),
        "pad": (768, 512, 128, 128, p_pad, 0.06),
        "sole": (896, 512, 128, 128, p_sole, 0.08),
        "face": (0, 640, 512, 384, p_face, None),
        "mshell": (512, 640, 384, 384, p_mshell, None),
        "eps": (896, 640, 128, 128, p_eps, 0.05),
        "strap": (896, 768, 128, 64, p_strap, 0.02),
        "mlens": (896, 832, 128, 128, p_mlens, None),
    },
    "rider2": {
        "mjersey": (0, 0, 1024, 512, p_mjersey, None),
        "mshorts": (0, 512, 384, 384, p_mshorts, None),
        "mshoe": (384, 512, 512, 256, p_mshoe, None),
        "mglove": (384, 768, 256, 256, p_mglove, None),
        "msole": (640, 768, 256, 128, p_msole, None),
        "sleeve": (640, 896, 256, 128, p_sleeve, None),
        "kneepad": (0, 896, 256, 128, p_kneepad, None),
        "finger": (896, 512, 128, 128, p_finger, None),
    },
    "bike": {
        "paint": (0, 0, 256, 256, p_paint, 0.25),
        "carbon": (256, 0, 256, 256, p_carbon, 0.06),
        "metal": (512, 0, 128, 128, p_metal, 0.06),
        "rubber": (640, 0, 128, 128, p_rubber, 0.05),
        "tape": (768, 0, 128, 128, p_tape, 0.06),
        "knob": (896, 0, 128, 128, p_knob, 0.024),
        "tyre_road": (512, 128, 256, 128, p_tyre_road, 0.06),
        "saddle": (768, 128, 128, 128, p_saddle, 0.05),
        "stanchion": (896, 128, 128, 128, p_stanchion, 0.06),
        "chain": (0, 256, 256, 64, p_chain, 0.0254),
        "chain_top": (0, 320, 256, 32, p_chain_top, 0.0254),
        "rotor": (256, 256, 256, 256, p_rotor, None),
        "spider": (512, 256, 256, 256, p_spider, None),
        "black": (768, 256, 256, 256, p_black, 0.12),
        "black_dust": (0, 512, 256, 256, p_black_dust, 0.12),
        "grip": (256, 512, 256, 256, p_grip, 0.06),
        "rib": (512, 512, 128, 128, p_rib, 0.05),
    },
    "bike2": {
        "mrotor": (0, 0, 512, 512, p_rotor, None),
        "mtyre": (512, 0, 512, 256, p_mtyre, 0.09),
        "mspider": (512, 256, 256, 256, p_mspider, None),
        "cogface": (768, 256, 256, 256, p_cogface, None),
        "mpaint": (0, 512, 512, 512, p_paint, 0.25),
        "mpaint_dust": (512, 512, 256, 256, p_paint_dust, 0.125),
    },
}
ATLASES = tuple(LAYOUT)

# What each region is made of, for the game's shader (world_ps, riderLayers): written as <atlas>_look.png, which
# tools/materials.py puts in the green of the atlas's surface map, where a plant keeps its leaves' translucency.
# Below nought, cloth: how much of a nap it has to catch the light at a glancing angle (-1 a knitted jersey).
# Above, gloss: 0.5 is lacquer over paint, or a lens; and from there up it is bare metal (1 polished).
# A painter may give its own "look" instead, a number or a picture of them.
LOOK = {
    # the riders
    "torso": -0.8, "lycra": -0.7, "mjersey": -1.0, "sleeve": -1.0, "ripstop": -0.5, "mshorts": -0.55, "sock": -0.8, "glove": -0.6,
    "mglove": -0.7, "finger": -0.7, "kneepad": -0.7, "pad": -0.5, "strap": -0.5, "hair": -0.35, "mshoe": -0.25,
    "helmet": 0.35, "shoe": 0.15, "lens": 0.5, "mlens": 0.5, "mshell": 0.06,
    # the bikes
    "paint": 0.45, "mpaint": 0.42, "mpaint_dust": 0.12, "carbon": 0.25, "black": 0.3, "black_dust": 0.1, "saddle": 0.1,
    "metal": 0.9, "stanchion": 1.0, "chain": 0.85, "chain_top": 0.85, "rotor": 0.95, "mrotor": 0.95, "cogface": 0.9,
    "spider": 0.7, "mspider": 0.7, "tape": -0.3,
}


def regions(*atlases):
    """The UV rectangle of each region (inside its gutter) of these atlases, by name."""
    out = {}
    for atlas in atlases:
        for name, (x, y, w, h, _, tile) in LAYOUT[atlas].items():
            g = GUTTER
            out[name] = Region((x + g) / SIZE, (y + g) / SIZE, (x + w - g) / SIZE, (y + h - g) / SIZE, tile, atlas)
    return out


def to_srgb(l):
    l = np.clip(l, 0, 1)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - 0.055)


def build(atlas, out_dir):
    col = np.ones((SIZE, SIZE, 3))
    height = np.zeros((SIZE, SIZE))
    rough = np.full((SIZE, SIZE), 0.6)
    mask = np.ones((SIZE, SIZE))
    ao = np.ones((SIZE, SIZE))
    look = np.zeros((SIZE, SIZE))
    used = np.zeros((SIZE, SIZE), bool)
    nx = np.zeros((SIZE, SIZE))
    ny = np.zeros((SIZE, SIZE))
    g = GUTTER
    for name, (x, y, w, h, painter, tile) in LAYOUT[atlas].items():
        r = painter(h - 2 * g, w - 2 * g)
        m = r["mult"].astype(float)
        if "mask" in r:
            m = np.where(r["mask"] > 0.5, m, 1.0)
        elif not r.get("keep"):
            m = m / m.mean()
        m = m[..., None] * (r["tint"] if "tint" in r else 1.0) * np.ones(3)
        mode = "wrap" if r["tile"] else "edge"
        pad = lambda a: np.pad(a, g, mode=mode)
        for c in range(3):
            col[y:y + h, x:x + w, c] = pad(m[..., c])
        rough[y:y + h, x:x + w] = pad(r["rough"] + 0 * m[..., 0])
        ao[y:y + h, x:x + w] = pad(r.get("ao", 1.0) + 0 * m[..., 0])
        look[y:y + h, x:x + w] = pad(r.get("look", LOOK.get(name, 0.0)) + 0 * m[..., 0])
        hp = np.pad(r["height"] + 0 * m[..., 0], g + 1, mode=mode)
        gx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / 2
        gy = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / 2
        nx[y:y + h, x:x + w] = -gx
        ny[y:y + h, x:x + w] = -gy
        if "mask" in r:
            mask[y:y + h, x:x + w] = np.pad(r["mask"], g, mode="constant")
        used[y:y + h, x:x + w] = True
    # The game takes a texel against the atlas's mean (of what isn't cut away), so a multiplier of 1 must be that
    # mean: the unused part of the atlas is filled with whatever makes it so, channel by channel.
    seen = mask > 0.5
    free = ~used
    col = np.clip(col, 0.0, 1.0 / MEAN)
    for c in range(3):
        need = (seen.sum() - col[..., c][seen & used].sum()) / max(free.sum(), 1)
        if free.sum() and 0.05 < need < 1.0 / MEAN:
            col[..., c][free] = need
        else:
            print("atlas %s: no room to balance channel %d (it would take %.2f)" % (atlas, c, need))
            col[..., c] /= col[..., c][seen].mean()
    alb = to_srgb(col * MEAN)
    ln = np.sqrt(nx * nx + ny * ny + 1)
    # DirectX convention: green points down the image, as +v does
    normal = np.stack([nx / ln * 0.5 + 0.5, ny / ln * 0.5 + 0.5, 1 / ln * 0.5 + 0.5], axis=-1)
    os.makedirs(out_dir, exist_ok=True)
    b = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(b(alb)).save(os.path.join(out_dir, atlas + "_albedo.jpg"), quality=93, subsampling=0)
    Image.fromarray(b(normal)).save(os.path.join(out_dir, atlas + "_normal.png"), optimize=True)
    Image.fromarray(b(rough), "L").save(os.path.join(out_dir, atlas + "_rough.jpg"), quality=92)
    Image.fromarray(b(mask), "L").save(os.path.join(out_dir, atlas + "_mask.png"), optimize=True)
    Image.fromarray(b(ao), "L").save(os.path.join(out_dir, atlas + "_ao.png"), optimize=True)
    Image.fromarray(b(look * 0.5 + 0.5), "L").save(os.path.join(out_dir, atlas + "_look.png"), optimize=True)
    lin_mean = (col * MEAN)[seen].mean(0)
    print("atlas %s: mean albedo %.3f %.3f %.3f linear, multiplier range %.2f..%.2f, %d%% used" % (
        atlas, *lin_mean, col.min(), col.max(), int(100 * used.mean())))
    return lin_mean
