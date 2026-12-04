"""The two detail atlases for the rider and the bike, painted with numpy.

The game multiplies an atlas texel by (vertex colour / the atlas's mean), so
these are neutral: grey, mean about 0.54 in sRGB, carrying only detail
(weave, seams, wrinkles, pores, vents, tread, a little shading). The colour
of everything comes from the models' baseColorFactors.

Each atlas is 1024 x 1024 and holds named regions. A region that tiles is
padded with its own wrapped edge so it can repeat on a surface.
"""
import math
import os

import numpy as np
from PIL import Image

from meshkit import Region

SIZE = 1024
GUTTER = 8
MEAN = 0.25          # the linear value a multiplier of 1 is stored as (0.537 in sRGB)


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


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def grid(h, w):
    y, x = np.mgrid[0:h, 0:w]
    return (x + 0.5) / w, (y + 0.5) / h, x, y


def line(d, width):
    """1 on a line (d: distance from it in pixels), falling off over width."""
    return np.exp(-(d / width) ** 2)


# ---------------------------------------------------------------- rider
def p_lycra(h, w):
    u, v, x, y = grid(h, w)
    weave = np.sin(2 * math.pi * x / 4) * np.sin(2 * math.pi * y / 4)
    wr = fnoise(h, w, 4.2, 11)
    return dict(mult=1 + 0.025 * weave + 0.02 * fnoise(h, w, 2.0, 12) + 0.015 * wr, height=0.1 * weave + 0.9 * wr,
                rough=0.6 + 0.04 * fnoise(h, w, 1.5, 13), tile=True)


def p_baggy(h, w):
    u, v, x, y = grid(h, w)
    weave = np.sin(2 * math.pi * x / 4) + np.sin(2 * math.pi * y / 4)
    folds = fnoise(h, w, 4.0, 21, aniso=(0.6, 1.6))
    return dict(mult=1 + 0.02 * weave + 0.07 * folds + 0.03 * fnoise(h, w, 1.5, 22), height=0.1 * weave + 5.0 * folds,
                rough=0.78 + 0.04 * fnoise(h, w, 1.5, 23), tile=True)


def p_skin(h, w):
    pores = fnoise(h, w, 0.6, 31)
    return dict(mult=1 + 0.035 * fnoise(h, w, 2.2, 32) + 0.02 * pores, height=0.04 * pores + 0.5 * fnoise(h, w, 4.2, 33),
                rough=0.52 + 0.05 * fnoise(h, w, 1.5, 34), tile=True)


def p_face(h, w):
    """The head unrolled: u round it (0.5 the front), v from crown to chin."""
    u, v, x, y = grid(h, w)
    base = p_skin(h, w)
    m, hh = base["mult"], base["height"]
    du = (u - 0.5) * w
    # mouth: a dark line, lips a touch darker round it
    mouth = line((v - 0.648) * h + 0.0006 * du * du, 1.6) * smooth(0.085, 0.06, np.abs(u - 0.5))
    lips = line((v - 0.648) * h, 5.0) * smooth(0.08, 0.055, np.abs(u - 0.5))
    m = m * (1 - 0.5 * mouth) * (1 - 0.12 * lips)
    hh = hh - 2.0 * mouth + 1.0 * lips
    # nostrils, brows, the shadow under the jaw and of a shaved beard
    for s in (-1, 1):
        m = m * (1 - 0.45 * np.exp(-(((u - 0.5 - s * 0.022) * w / 3.0) ** 2 + ((v - 0.585) * h / 2.2) ** 2)))
        brow = line((v - 0.435) * h - 0.02 * np.abs(du), 3.0) * smooth(0.02, 0.035, s * (u - 0.5)) * smooth(0.115, 0.09, s * (u - 0.5))
        m = m * (1 - 0.5 * brow)
    beard = smooth(0.6, 0.7, v) * smooth(0.2, 0.12, np.abs(u - 0.5))
    m = m * (1 - 0.07 * beard)
    m = m * (1 - 0.12 * smooth(0.78, 0.9, v))
    return dict(mult=m, height=hh, rough=base["rough"] + 0.0 * u, tile=False, keep=True)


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


def p_shell(h, w):
    """A helmet's plain moulded shell (the mountain biker's, whose vents are cut in the model)."""
    return dict(mult=1 + 0.012 * fnoise(h, w, 2.5, 47), height=0.05 * fnoise(h, w, 1.6, 48), rough=0.3 + 0.02 * fnoise(h, w, 1.6, 49), tile=True)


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


def p_sock(h, w):
    u, v, x, y = grid(h, w)
    rib = np.sin(2 * math.pi * x / 8)
    knit = np.sin(2 * math.pi * y / 4)
    return dict(mult=1 + 0.07 * rib + 0.02 * knit, height=1.2 * rib + 0.2 * knit, rough=0.85 + 0 * u, tile=True)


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


def p_lens(h, w):
    u, v, x, y = grid(h, w)
    return dict(mult=1 + 0.25 * (0.5 - v), height=0 * u, rough=0.12 + 0 * u, tile=False)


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


# ---------------------------------------------------------------- bike
def p_paint(h, w):
    peel = fnoise(h, w, 1.6, 101)
    return dict(mult=1 + 0.012 * fnoise(h, w, 2.5, 102), height=0.08 * peel, rough=0.24 + 0.02 * peel, tile=True)


def p_carbon(h, w):
    u, v, x, y = grid(h, w)
    tow = 6
    cell = ((x // tow) + (y // tow)) % 4 < 2             # 2 x 2 twill
    fx, fy = (x % tow) / tow - 0.5, (y % tow) / tow - 0.5
    fibre = np.where(cell, np.cos(fy * math.pi), np.cos(fx * math.pi))
    strand = np.where(cell, np.sin(2 * math.pi * y / 1.5), np.sin(2 * math.pi * x / 1.5))
    m = 1 + 0.035 * (cell - 0.5) + 0.03 * (fibre - 0.64) + 0.01 * strand
    return dict(mult=m, height=0.25 * fibre, rough=0.42 + 0.05 * (cell - 0.5), tile=True)


def p_metal(h, w):
    st = fnoise(h, w, 1.0, 111, aniso=(8.0, 0.15))
    return dict(mult=1 + 0.07 * st + 0.02 * fnoise(h, w, 2.0, 112), height=0.12 * st, rough=0.38 + 0.04 * st, tile=True)


def p_rubber(h, w):
    g = fnoise(h, w, 0.4, 121)
    return dict(mult=1 + 0.04 * g + 0.03 * fnoise(h, w, 2.0, 122), height=0.2 * g, rough=0.86 + 0.03 * g, tile=True)


def p_tape(h, w):
    """Bar tape: u round the bar, v along it; the wraps lap at a slant."""
    u, v, x, y = grid(h, w)
    p = (u + 3 * v) % 1.0
    lap = line(np.minimum(p, 1 - p) * w / 3.0, 1.6)
    dots = (np.sin(2 * math.pi * x / 8) * np.sin(2 * math.pi * y / 8)) > 0.7
    return dict(mult=(1 - 0.4 * lap) * (1 - 0.15 * dots) * (1 + 0.08 * (p - 0.5)), height=4.0 * p - 2.0 * lap - 0.8 * dots,
                rough=0.85 + 0 * u, tile=True)


def p_grip(h, w):
    u, v, x, y = grid(h, w)
    k = np.abs(np.sin(2 * math.pi * (x + y) / 16)) * np.abs(np.sin(2 * math.pi * (x - y) / 16))
    return dict(mult=1 + 0.18 * (k - 0.4), height=3.0 * k, rough=0.9 + 0 * u, tile=True)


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


def p_tyre_mtb(h, w):
    """The casing between the knobs (they are modelled): u along, v across."""
    u, v, x, y = grid(h, w)
    c = np.abs(v - 0.5)
    side = smooth(0.30, 0.34, c)
    threads = np.sin(2 * math.pi * (x + y) / 4)
    sipes = np.sin(2 * math.pi * x / 12) * np.sin(2 * math.pi * y / 14)
    m = 1 + side * (0.12 + 0.05 * threads) + 0.05 * (1 - side) * sipes + 0.04 * fnoise(h, w, 1.0, 141)
    m = m * (1 - 0.3 * line((c - 0.32) * h, 1.2)) * (1 - 0.25 * line((c - 0.47) * h, 1.5))
    return dict(mult=m, height=0.3 * side * threads + 1.5 * (1 - side) * sipes, rough=0.88 + 0 * u, tile=True)


def p_chain(h, w):
    """Two pitches of chain from the side: an outer link, then an inner."""
    u, v, x, y = grid(h, w)
    m = np.full((h, w), 0.3)
    hh = np.zeros((h, w))
    for k, pin in enumerate((0.0, 0.5, 1.0)):
        r = np.hypot((u - pin) * w, (v - 0.5) * h)
        lobe = r < 0.46 * h
        m = np.where(lobe, 1.0, m)
        hh = np.where(lobe, 2.0, hh)
    waist = (np.abs(v - 0.5) < 0.27 + 0.12 * np.cos(u * 4 * math.pi))
    m = np.where(waist, 1.0, m)
    hh = np.where(waist, 2.0, hh)
    outer = (u < 0.5)
    m = m * np.where(outer, 1.12, 0.85)
    hh = hh + np.where(outer, 1.5, 0.0) * (m > 0.5)
    for pin in (0.0, 0.5, 1.0):
        r = np.hypot((u - pin) * w, (v - 0.5) * h)
        m = m * (1 - 0.5 * line(r - 0.2 * h, 1.2)) * (1 + 0.3 * (r < 0.15 * h))
    m = m * (1 - 0.35 * line((np.abs(u - 0.5) % 0.5) * w, 1.5) * (np.abs(v - 0.5) > 0.2))
    return dict(mult=m, height=hh, rough=0.45 + 0.3 * (m < 0.5), tile=True, keep=True)


def polar(h, w):
    u, v, x, y = grid(h, w)
    dx, dy = (u - 0.5) * 2, (v - 0.5) * 2
    return np.hypot(dx, dy), np.arctan2(dy, dx)


def p_rotor(h, w):
    """A brake disc, cut out: the braking ring with its slots, six swept
    arms, the carrier with its bolts."""
    r, a = polar(h, w)
    ring = (r > 0.76) & (r < 0.985)
    slots = (np.sin(18 * a + 14 * r) > 0.82) & (r > 0.80) & (r < 0.95)
    wave = r < 0.985 - 0.02 * (np.sin(12 * a) > 0.6)
    arms = (np.abs(np.sin(3 * (a + 1.1 * (r - 0.3)))) < 0.22) & (r > 0.25) & (r < 0.8)
    hub = (r < 0.32) & (r > 0.13)
    bolts = np.zeros_like(ring)
    for k in range(6):
        bolts |= np.hypot(r * np.cos(a) - 0.23 * math.cos(k * math.pi / 3), r * np.sin(a) - 0.23 * math.sin(k * math.pi / 3)) < 0.035
    mask = ((ring & ~slots & wave) | arms | hub)
    circ = fnoise(h, w, 1.0, 151)
    m = 1 + 0.06 * np.sin(r * 260) * ring + 0.03 * circ
    m = m * np.where(ring, 1.08, 0.85) * (1 - 0.5 * bolts)
    return dict(mult=m, height=0.4 * np.sin(r * 260) * ring, rough=0.36 + 0.2 * (~ring), mask=mask.astype(float), tile=False, keep=True)


def teeth(r, a, n, depth, root):
    """Whether (r, a) is inside a toothed disc with n teeth, tips at 1."""
    t = (a * n / (2 * math.pi)) % 1.0
    prof = root + depth * np.clip(1.6 * (1 - np.abs(2 * t - 1)) , 0, 1) ** 0.8
    return r < prof


def p_chainring(h, w):
    r, a = polar(h, w)
    body = teeth(r, a, 46, 0.045, 0.945) & (r > 0.80)
    arms = (np.abs(np.sin(2 * (a + 0.5 * (r - 0.2)))) < 0.30 - 0.12 * r) & (r < 0.84)
    hub = r < 0.30
    mask = body | arms | hub
    m = 1 + 0.03 * fnoise(h, w, 1.5, 161) + 0.1 * (r > 0.9) - 0.25 * line((r - 0.86) * w / 2, 1.5)
    m = m * (1 - 0.4 * line((r - 0.2) * w / 2, 1.5))
    return dict(mult=m, height=1.5 * (r < 0.9) + 0.0 * r, rough=0.45 + 0 * r, mask=mask.astype(float), tile=False, keep=True)


def p_cog(h, w):
    r, a = polar(h, w)
    body = teeth(r, a, 24, 0.09, 0.90)
    holes = (np.abs(np.sin(4 * a)) > 0.45) & (r > 0.42) & (r < 0.74)
    mask = body & ~holes & (r > 0.16)
    m = 1 + 0.05 * np.sin(r * 200) + 0.03 * fnoise(h, w, 1.5, 171) + 0.12 * (r > 0.86)
    return dict(mult=m, height=0.3 * np.sin(r * 200), rough=0.38 + 0 * r, mask=mask.astype(float), tile=False, keep=True)


# name: (x, y, w, h in pixels, painter, metres a tile spans or None)
LAYOUT = {
    "rider": {
        "torso": (0, 0, 512, 384, p_torso, None),
        "helmet": (512, 0, 256, 256, p_helmet, None),
        "face": (768, 0, 256, 256, p_face, None),
        "shoe": (512, 256, 256, 128, p_shoe, None),
        "glove": (768, 256, 128, 128, p_glove, None),
        "lens": (896, 256, 128, 128, p_lens, None),
        "lycra": (0, 384, 256, 256, p_lycra, 0.20),
        "baggy": (256, 384, 256, 256, p_baggy, 0.32),
        "skin": (512, 384, 256, 256, p_skin, 0.22),
        "hair": (768, 384, 128, 128, p_hair, 0.10),
        "sock": (896, 384, 128, 128, p_sock, 0.05),
        "pad": (768, 512, 128, 128, p_pad, 0.06),
        "sole": (896, 512, 128, 128, p_sole, 0.08),
        "shell": (0, 640, 128, 128, p_shell, 0.25),
    },
    "bike": {
        "paint": (0, 0, 256, 256, p_paint, 0.25),
        "carbon": (256, 0, 256, 256, p_carbon, 0.06),
        "metal": (512, 0, 128, 128, p_metal, 0.06),
        "rubber": (640, 0, 128, 128, p_rubber, 0.05),
        "tape": (768, 0, 128, 128, p_tape, 0.06),
        "grip": (896, 0, 128, 128, p_grip, 0.03),
        "tyre_road": (512, 128, 256, 128, p_tyre_road, 0.06),
        "tyre_mtb": (768, 128, 256, 128, p_tyre_mtb, 0.09),
        "chain": (0, 256, 256, 64, p_chain, 0.0254),
        "rotor": (256, 256, 256, 256, p_rotor, None),
        "chainring": (512, 256, 256, 256, p_chainring, None),
        "cog": (768, 256, 256, 256, p_cog, None),
    },
}


def regions(atlas):
    """The UV rectangle of each region (inside its gutter)."""
    out = {}
    for name, (x, y, w, h, _, tile) in LAYOUT[atlas].items():
        g = GUTTER
        out[name] = Region((x + g) / SIZE, (y + g) / SIZE, (x + w - g) / SIZE, (y + h - g) / SIZE, tile)
    return out


def to_srgb(l):
    l = np.clip(l, 0, 1)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - 0.055)


def build(atlas, out_dir):
    mult = np.ones((SIZE, SIZE))
    height = np.zeros((SIZE, SIZE))
    rough = np.full((SIZE, SIZE), 0.6)
    mask = np.ones((SIZE, SIZE))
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
        mode = "wrap" if r["tile"] else "edge"
        pad = lambda a: np.pad(a, g, mode=mode)
        mult[y:y + h, x:x + w] = pad(m)
        rough[y:y + h, x:x + w] = pad(r["rough"] + 0 * m)
        hp = np.pad(r["height"] + 0 * m, g + 1, mode=mode)
        gx = (hp[1:-1, 2:] - hp[1:-1, :-2]) / 2
        gy = (hp[2:, 1:-1] - hp[:-2, 1:-1]) / 2
        nx[y:y + h, x:x + w] = -gx
        ny[y:y + h, x:x + w] = -gy
        if "mask" in r:
            mask[y:y + h, x:x + w] = np.pad(r["mask"], g, mode="constant")
    mult = mult / mult.mean()                               # the atlas's mean is the game's "1"
    alb = to_srgb(mult * MEAN)
    ln = np.sqrt(nx * nx + ny * ny + 1)
    # DirectX convention: green points down the image, as +v does
    normal = np.stack([nx / ln * 0.5 + 0.5, ny / ln * 0.5 + 0.5, 1 / ln * 0.5 + 0.5], axis=-1)
    os.makedirs(out_dir, exist_ok=True)
    b = lambda a: (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)
    Image.fromarray(np.repeat(b(alb)[:, :, None], 3, axis=2)).save(os.path.join(out_dir, atlas + "_albedo.jpg"), quality=93, subsampling=0)
    Image.fromarray(b(normal)).save(os.path.join(out_dir, atlas + "_normal.png"))
    Image.fromarray(b(rough), "L").save(os.path.join(out_dir, atlas + "_rough.jpg"), quality=92)
    Image.fromarray(b(mask), "L").save(os.path.join(out_dir, atlas + "_mask.png"))
    lin_mean = float((mult * MEAN).mean())
    print("atlas %s: mean albedo %.3f linear (%.3f sRGB), multiplier range %.2f..%.2f" % (
        atlas, lin_mean, float(to_srgb(np.array(lin_mean))), mult.min(), mult.max()))
    return lin_mean
