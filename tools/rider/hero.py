"""The mountain biker's body and kit as cloth over a body, not as tubes.

build_rider.py's road rider is lofted tubes: a trunk of one section, sleeves
and shorts that are the limb made a little fatter. This module builds the
mountain biker's trunk, seat, sleeves and shorts' legs from a body's own
measurements (a broad back narrowing to the waist, the slope of the
shoulders up to the neck, a seat that sits on the saddle) and then hangs
the kit on it: the jersey's ease, where it lies on the back and where it
hangs clear of the belly, a dropped tail, and the folds a loose top and
baggy shorts really make, modelled as geometry so they catch the light
from any side (the atlases add only the weave, the seams and fine creases).

Everything is still rigid parts with the pivots rider.cpp expects; what
moves against what is hidden inside something loose (the shoulder in the
sleeve's cap inside the jersey, the hip in the seat, the knee in its pad).

Proportions and how the cloth sits were taken by eye from photographs of
real riders (see game/assets/rider/CREDITS.md); nothing is traced or
sampled from them.
"""
import math

import numpy as np

from meshkit import Part, catmull, norm

Z = np.array([0.0, 0.0, 1.0])


def grid_normals(P):
    """Outward unit normals of a grid of points whose columns wrap."""
    a, b, c, d = P[:-1], np.roll(P[:-1], -1, 1), np.roll(P[1:], -1, 1), P[1:]
    fn = np.cross(c - a, d - b)
    both = fn + np.roll(fn, 1, 1)
    N = np.zeros_like(P)
    N[:-1] += both
    N[1:] += both
    for i in range(len(P)):                                  # a row drawn in to a point shares one normal
        if np.abs(P[i] - P[i, :1]).max() < 1e-7:
            N[i] = N[i].sum(0)
    N = norm(N)
    if float(np.sum(N * (P - P.mean(1, keepdims=True)))) < 0:
        N = -N
    return N


def folds(t, th, lines, r0, samples=28):
    """Cloth folds as a height (metres) over a surface unrolled to t (metres
    along it, a column) and th (radians round it, a row). Each line is
    ((t, th) points, height, half width): a ridge along the curve through
    the points, dying away to nothing at its ends, with the shallow trough
    a fold has beside it. r0: the radius that turns th into metres.
    samples: points along each curve (more for a narrow ridge)."""
    out = np.zeros(np.broadcast(t, th).shape)
    for pts, amp, wd in lines:
        pts = np.asarray(pts, float)
        q, _ = catmull(pts, samples)
        mid = q[:, 1].mean()
        dth = (th - mid + math.pi) % (2 * math.pi) - math.pi + mid
        d2 = np.full(out.shape, 1e9)
        along = np.zeros(out.shape)
        for k in range(len(q)):
            dd = (t - q[k, 0]) ** 2 + (r0 * (dth - q[k, 1])) ** 2
            near = dd < d2
            d2 = np.where(near, dd, d2)
            along = np.where(near, k / (len(q) - 1.0), along)
        env = np.sin(math.pi * along) ** 0.6
        out += amp * env * (np.exp(-d2 / wd ** 2) - 0.4 * np.exp(-d2 / (2.4 * wd) ** 2))
    return out


def ripple(t, th, seed, amp):
    """The small unevenness of cloth that is not a fold: a few slow waves."""
    rng = np.random.default_rng(seed)
    out = 0.0
    for _ in range(5):
        k = rng.integers(2, 6)
        out = out + np.sin(k * th + rng.uniform(0, 6.3) + rng.uniform(18, 46) * t) * rng.uniform(0.5, 1.0)
    return amp * out / 3.0


def body_rings(origin, along, back, stations, rings, n, e=2.4):
    """Rings square to a straight axis from origin along `along`: stations
    are (t along the axis, how far the surface is behind the axis, how far
    in front, half its width), splined to `rings` rings of n points, th = 0
    at the middle of the back, pi/2 on the rider's right. e: how square
    the section is, a number or f(t)."""
    q, _ = catmull(np.asarray(stations, float), rings)
    t, rb, rf, w = q.T
    th = 2 * math.pi * np.arange(n) / n
    c, s = np.cos(th)[None, :], np.sin(th)[None, :]
    ex = (2.0 / (e(t) if callable(e) else e + 0 * t))[:, None]          # 2 is an ellipse, more is squarer
    cx = np.sign(c) * np.abs(c) ** ex
    sx = np.sign(s) * np.abs(s) ** ex
    depth = np.where(c > 0, rb[:, None], rf[:, None]) * cx
    side = w[:, None] * sx
    o, a, b = (np.array([v[0], v[1], 0.0]) for v in (origin, along, back))
    P = o + a * t[:, None, None] + b * depth[..., None] + Z * side[..., None]
    return P, t, th, a


def hem_inside(p, ring, inward, colour, region, shrink=0.9, up=0.8):
    """What shows of a garment's inside round an open hem: a band turned up
    inside it, drawn on both faces."""
    mid = ring.mean(0)
    inner = mid + (ring - mid) * shrink + inward * up
    for fl in (False, True):
        p.grid(np.array([ring, inner]), colour, region, wrap=True, flip=fl)


# ---------------------------------------------------------------- the trunk
HIP = np.array([-0.270, 1.042])          # rider.cpp's kMtb.hip
SHOULDER = np.array([0.030, 1.448])      # and kMtb.shoulder, |z| = 0.166
NECK = np.array([0.098, 1.517])          # the middle of the neck where it leaves the collar
NECK_DIR = norm(np.array([0.028, 0.023]))

# The jersey: (t from the hip joint up the line to the shoulder joint, behind that line, in front of it, half width).
# A loose top on a man leaning about 36 degrees to the bars: it lies on the back, whose widest point is across the
# shoulder blades, draws in a little to the waist, and hangs clear of the belly; over the shoulders it follows the
# slope of the trapezius up to a close collar.
JERSEY = [(0.012, 0.152, 0.150, 0.186), (0.060, 0.147, 0.150, 0.180), (0.120, 0.130, 0.146, 0.168), (0.185, 0.108, 0.139, 0.158),
          (0.260, 0.102, 0.133, 0.158), (0.340, 0.113, 0.127, 0.172), (0.420, 0.127, 0.115, 0.187), (0.480, 0.128, 0.102, 0.195),
          (0.515, 0.121, 0.092, 0.193), (0.542, 0.106, 0.084, 0.171), (0.566, 0.088, 0.080, 0.134), (0.588, 0.070, 0.080, 0.097),
          (0.606, 0.056, 0.081, 0.070)]
# The seat, in the shorts: the pelvis from where it sits on the saddle up to the waistband inside the jersey.
SEAT = [(-0.104, 0.030, 0.022, 0.060), (-0.088, 0.080, 0.052, 0.118), (-0.050, 0.118, 0.076, 0.164), (0.000, 0.129, 0.090, 0.180),
        (0.050, 0.121, 0.098, 0.172), (0.100, 0.107, 0.102, 0.160), (0.150, 0.093, 0.100, 0.148)]

PI = math.pi
JERSEY_FOLDS = [
    # the back: the cloth gathers in smiles above the seat, where the lean shortens it; not evenly: he sits a little
    # to one side and the wind is on his left, so they run deeper and higher on his right
    ([(0.090, -1.00), (0.072, -0.45), (0.064, 0.05), (0.078, 0.55), (0.102, 1.04)], 0.0090, 0.013),
    ([(0.146, -0.92), (0.126, -0.36), (0.116, 0.16), (0.128, 0.64), (0.154, 0.98)], 0.0082, 0.014),
    ([(0.198, -0.36), (0.178, 0.12), (0.176, 0.56), (0.198, 0.94)], 0.0060, 0.013),
    # dragged from his left shoulder blade down towards his right hip
    ([(0.400, -0.78), (0.332, -0.38), (0.268, 0.08), (0.216, 0.50)], 0.0048, 0.016),
    # drawn from each armpit towards the small of the back
    ([(0.415, 1.16), (0.335, 0.80), (0.262, 0.42)], 0.0055, 0.013),
    ([(0.400, -1.20), (0.322, -0.86), (0.248, -0.40)], 0.0050, 0.013),
    ([(0.350, 1.25), (0.270, 0.98), (0.215, 0.70)], 0.0035, 0.011),
    ([(0.345, -1.28), (0.285, -1.05), (0.225, -0.82)], 0.0038, 0.011),
    # taut across the shoulder blades
    ([(0.462, -0.62), (0.470, 0.0), (0.464, 0.62)], 0.0026, 0.020),
    # hanging under each arm
    ([(0.330, 1.52), (0.190, 1.58), (0.050, 1.50)], 0.0060, 0.013),
    ([(0.320, -1.50), (0.180, -1.60), (0.040, -1.54)], 0.0055, 0.013),
    ([(0.200, 1.22), (0.110, 1.30), (0.030, 1.26)], 0.0040, 0.011),
    ([(0.180, -1.25), (0.100, -1.18), (0.025, -1.24)], 0.0042, 0.011),
    # the front: slack hanging in swags between the chest and the hem
    ([(0.310, PI - 0.92), (0.228, PI - 0.30), (0.214, PI + 0.22), (0.288, PI + 0.86)], 0.0095, 0.016),
    ([(0.205, PI - 0.82), (0.136, PI - 0.22), (0.130, PI + 0.30), (0.192, PI + 0.80)], 0.0085, 0.015),
    ([(0.110, PI - 0.60), (0.066, PI + 0.05), (0.100, PI + 0.62)], 0.0060, 0.013),
    ([(0.400, PI - 1.10), (0.330, PI - 0.72), (0.290, PI - 0.40)], 0.0045, 0.012),
    ([(0.395, PI + 1.12), (0.335, PI + 0.80), (0.285, PI + 0.42)], 0.0045, 0.012),
]


def trunk(B, p, bike):
    """The seat and the jersey, on part p. B: build_rider (its colours and
    regions). Returns where the neck leaves the collar and its direction."""
    RR = B.RR
    along = norm(SHOULDER - HIP)
    back = np.array([-along[1], along[0]])
    # ---- the seat: the shorts over the pelvis, the two cheeks and the parting between them
    P, t, th, a3 = body_rings(HIP, along, back, SEAT, 26, 56, e=2.3)
    tt, hh = t[:, None], th[None, :]
    wrap = (hh + PI) % (2 * PI) - PI
    cheeks = sum(0.006 * np.exp(-((wrap - s * 0.58) / 0.42) ** 2 - ((tt + 0.02) / 0.06) ** 2) for s in (-1, 1))
    cleft = -0.005 * np.exp(-(wrap / 0.16) ** 2 - ((tt + 0.03) / 0.06) ** 2)
    seat_folds = [([(0.070, -1.2), (0.052, -0.5), (0.050, 0.3), (0.066, 1.1)], 0.004, 0.011),
                  ([(0.020, 1.35), (-0.030, 1.65), (-0.070, 1.95)], 0.005, 0.012),
                  ([(0.030, -1.30), (-0.025, -1.62), (-0.068, -1.90)], 0.005, 0.012)]
    P = P + grid_normals(P) * (cheeks + cleft + folds(tt, hh, seat_folds, 0.15) + ripple(tt, hh, 5, 0.0012))[..., None]
    P[0] = P[0].mean(0)                                       # closed underneath
    p.grid(P, B.BAGGY, RR["ripstop"], wrap=True, urep=5.0, vrep=1.4)
    # ---- the jersey
    n, rings = 132, 100
    # a broad flat back with rounded sides; over the shoulders the section thins towards its ends
    P, t, th, a3 = body_rings(HIP, along, back, JERSEY, rings, n, e=lambda t: 2.5 - 0.55 * np.clip((t - 0.44) / 0.10, 0, 1))
    tt, hh = t[:, None], th[None, :]
    wrap = (hh + PI) % (2 * PI) - PI
    # taut across the shoulder blades, the spine's furrow between them; loose below
    blades = sum(0.0075 * np.exp(-((wrap - s * 0.66) / 0.34) ** 2 - ((tt - 0.425) / 0.075) ** 2) for s in (-1, 1))
    furrow = -0.0045 * np.exp(-(wrap / 0.13) ** 2) * np.exp(-((tt - 0.34) / 0.11) ** 2)
    # the wind fills it out on his left flank and lays it against his right
    wind = 0.011 * np.exp(-((wrap + 1.15) / 0.50) ** 2 - ((tt - 0.20) / 0.11) ** 2) - 0.004 * np.exp(-((wrap - 1.20) / 0.50) ** 2 - ((tt - 0.23) / 0.10) ** 2)
    low = np.clip((0.20 - tt) / 0.19, 0, 1)                   # towards the hem the cloth hangs free
    hem = low ** 2 * (0.0065 * np.sin(5 * hh + 1.0) + 0.0045 * np.sin(9 * hh + 2.2) + 0.0025 * np.sin(14 * hh + 0.4) + 0.006 * np.sin(hh + 2.4))
    yoke = np.clip((tt - 0.50) / 0.05, 0, 1)                  # over the shoulders it lies flat and close
    under = pack_mask(tt, wrap) if PACK else 0.0              # and under a pack it is pressed flat
    d = (1.5 * folds(tt, hh, JERSEY_FOLDS, 0.16) + ripple(tt, hh, 7, 0.0022)) * (1 - 0.85 * yoke) * (1 - 0.92 * under) + blades + furrow + hem + wind
    if PACK:                                                  # the cloth it gathers, bunched below it
        d = d + 0.005 * np.exp(-((tt - PACK_T[0] + 0.022) / 0.014) ** 2 - (wrap / 0.55) ** 4)
    P = P + grid_normals(P) * d[..., None]
    # a dropped tail: longer behind than in front, and hanging a little lower on his right
    P = P + a3 * (low ** 1.5 * (-0.050 * np.cos(hh) - 0.010 - 0.007 * np.sin(hh)))[..., None]
    top_t, hem_t = t[-1], t[0]
    v = 0.012 + (top_t - t) / (top_t - hem_t) * 0.973
    uv = np.stack(np.broadcast_arrays((np.arange(n + 1) / n)[None, :], v[:, None]), axis=-1)
    half = n // 2                                             # the atlas starts at the middle of the chest

    def jersey(i, j, cen):
        tc, a = (t[i] + t[i + 1]) / 2, abs((j + 0.5) / n * 2 * PI - PI)       # a: round from the spine
        if tc > 0.5955 or (abs(a - PI / 2) < 0.1 * PI and tc < 0.44):
            return B.KIT_D                                     # the collar's binding; mesh panels down the sides
        return B.KIT
    p.grid(P[:, (np.arange(n) + half) % n], jersey, RR["mjersey"], wrap=True, uv=uv)
    trunk.jersey = (P, grid_normals(P))                       # for the sleeves, which are shaded into it
    hem_inside(p, P[0], P[2] - P[0], B.KIT_D, RR["ripstop"])
    if PACK:
        pack(B, p, P, grid_normals(P), t)
    # the collar's inside, the one place the kit's trim shows on the body: its facing, turned down round the neck
    ring = P[-1]
    mid = ring.mean(0)
    for fl in (False, True):
        p.grid(np.array([ring, mid + (ring - mid) * 0.90 - a3 * 0.012]), lambda i, j, c: B.TRIM if j < n // 2 else B.TRIM_D, RR["lycra"],
               wrap=True, flip=fl)
    return NECK, NECK_DIR


# ---------------------------------------------------------------- the pack
PACK = True
PACK_T = (0.158, 0.494)                 # from the small of the back up to between the shoulder blades (t as JERSEY's)
PACK_TH = 0.56                          # and this far round from the spine at its widest


def pack_outline(t):
    """How far round from the spine the pack reaches at t: widest low down, drawn in a little to its top."""
    s = np.clip((t - PACK_T[0]) / (PACK_T[1] - PACK_T[0]), 0, 1)
    return PACK_TH * (1 - 0.24 * s ** 1.6) * (1 - 0.10 * np.clip(1 - s / 0.25, 0, 1) ** 2) * (1 - 0.16 * np.clip((s - 0.86) / 0.14, 0, 1) ** 2)


def pack_mask(t, wrap):
    """1 where the pack lies on the jersey, easing to 0 a little way outside it."""
    s = (t - PACK_T[0]) / (PACK_T[1] - PACK_T[0])
    edge = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
    return edge((1.12 - np.abs(wrap) / pack_outline(t)) / 0.2) * edge((s + 0.04) / 0.08) * edge((1.04 - s) / 0.08)


def on_cloth(P, N, t, tq, thq, lift=0.0):
    """Points `lift` off a wrapped grid P (its normals N, its rings at t) at (tq, thq): metres up it, radians round."""
    n = P.shape[1]
    fi = np.interp(tq, t, np.arange(len(t)))
    fj = (np.asarray(thq, float) / (2 * PI) * n) % n
    i0 = np.clip(np.floor(fi).astype(int), 0, len(t) - 2)
    j0 = np.floor(fj).astype(int) % n
    a, b = (fi - i0)[..., None], (fj - np.floor(fj))[..., None]
    j1 = (j0 + 1) % n
    mix = lambda G: (G[i0, j0] * (1 - b) + G[i0, j1] * b) * (1 - a) + (G[i0 + 1, j0] * (1 - b) + G[i0 + 1, j1] * b) * a
    nn = norm(mix(N))
    return mix(P) + nn * np.asarray(lift, float)[..., None], nn


def ribbon(p, C, Nn, half, thick, colour, region, sink=0.003):
    """Webbing lying on a surface: along the points C, whose surface normals are Nn; half its width, its thickness."""
    C, Nn = np.asarray(C, float), np.asarray(Nn, float)
    tan = norm(np.gradient(C, axis=0))
    side = norm(np.cross(tan, Nn))
    half = np.broadcast_to(np.asarray(half, float), (len(C),))[:, None]
    G = np.stack([C - side * half - Nn * sink, C - side * half * 0.86 + Nn * thick, C + side * half * 0.86 + Nn * thick,
                  C + side * half - Nn * sink], axis=1)
    a, b, c, d = G[:-1, :-1], G[:-1, 1:], G[1:, 1:], G[1:, :-1]
    fn = np.cross(c - a, d - b)
    out = float(np.sum(fn[:, 1] * Nn[:-1]))
    p.grid(G, colour, region, flip=out < 0, vrep=max(1.0, len(C) / 3.0))


def pack(B, p, P, N, t):
    """A slim hydration pack on the jersey's back (its grid P, normals N, rings at t): what a trail rider carries, and
    from behind the thing that makes him one. A soft slab, fullest low down where the bladder and the tools sit, a
    pocket standing proud on it, a band across, a grab loop, a reflective tab; two straps over the shoulders and
    round under the arms, a strap across the chest. Part of the body: nothing new for the game to move."""
    RR = B.RR
    t0, t1 = PACK_T
    rows, cols = 30, 25
    s = np.linspace(0, 1, rows)[:, None]
    q = np.linspace(-1, 1, cols)[None, :]
    tq = t0 + (t1 - t0) * s + 0 * q
    thq = q * pack_outline(tq)
    dome = (1 - np.abs(q) ** 3.6) ** (1 / 2.6) * (1 - np.abs(2 * s - 1) ** 4.2) ** (1 / 2.6) * (1 - 0.35 * np.clip((s - 0.72) / 0.28, 0, 1) ** 2)
    full = 0.030 + 0.024 * np.exp(-((s - 0.32) / 0.30) ** 2)
    box = lambda x, lo, hi, w: np.clip((x - lo) / w, 0, 1) * np.clip((hi - x) / w, 0, 1)
    pocket = 0.0075 * np.minimum(box(s, 0.10, 0.56, 0.035), box(q, -0.74, 0.74, 0.10))
    h = full * dome + pocket * dome ** 0.5 + ripple(tq, thq, 23, 0.0012) * dome
    G, _ = on_cloth(P, N, t, tq, thq, h - 0.004)
    sm, qm = (s[:-1] + s[1:]) / 2, (q[:, :-1] + q[:, 1:]) / 2

    def colour(i, j, c):
        ss, qq = sm[i, 0], qm[0, j]
        if 0.145 < ss < 0.20 and abs(qq) < 0.30:
            return B.PACK_TAB                                  # the reflective tab, low on the pocket
        if 0.10 < ss < 0.56 and abs(qq) < 0.74:
            return B.PACK_D                                    # the pocket
        return B.PACK
    for want, region in ((B.PACK_TAB, RR["pad"]), (B.PACK_D, RR["ripstop"]), (B.PACK, RR["ripstop"])):
        p.grid(G, lambda i, j, c: want if colour(i, j, c) == want else None, region, flip=False, urep=2.0, vrep=3.0)
    web = RR["strap"]
    # the band across it that draws it in, and the loop it is picked up by
    k = int(round(0.70 * (rows - 1)))
    _, Nn = on_cloth(P, N, t, tq[k], thq[k])
    out = np.cross(norm(np.gradient(G, axis=1)[k]), norm(np.gradient(G, axis=0)[k]))
    out = norm(out * np.sign(np.sum(out * Nn, axis=1, keepdims=True)))
    ribbon(p, G[k], out, 0.009, 0.0022, B.PACK_WEB, web, sink=0.001)
    top, ntop = on_cloth(P, N, t, np.array([t1 - 0.012, t1 + 0.012, t1 - 0.012]), np.array([-0.07, 0.0, 0.07]), np.array([0.016, 0.030, 0.016]))
    p.tube(top, [(0.0022, 0.006)] * 3, B.PACK_WEB, web, n=4, rings=9, up=tuple(ntop[1]))
    # the shoulder straps: from its top corners over the shoulders, down the front and back under the arms to its sides
    for sd in (-1, 1):
        ctl = np.array([(t1 - 0.040, 0.30), (t1 + 0.012, 0.46), (0.545, 0.84), (0.566, 1.57), (0.540, 2.42), (0.480, 2.58), (0.415, 2.40),
                        (0.355, 1.98), (0.300, 1.45), (0.245, 0.95), (0.205, 0.58), (0.190, 0.40)])
        cq, _ = catmull(ctl, 56)
        C, Nn = on_cloth(P, N, t, cq[:, 0], sd * cq[:, 1], 0.0012)
        u = np.linspace(0, 1, len(cq))
        # padded and wide over the shoulder, plain webbing below the chest
        wide = 0.011 + 0.008 * np.clip((0.50 - u) / 0.10, 0, 1) * np.clip(u / 0.05, 0.4, 1)
        ribbon(p, C, Nn, wide, np.where(u < 0.5, 0.0065, 0.0028)[:, None], lambda i, j, c: B.PACK if u[i] < 0.5 else B.PACK_WEB, RR["ripstop"])
    # the strap across the chest
    th = np.linspace(-2.47, -2 * PI + 2.47, 14)
    C, Nn = on_cloth(P, N, t, 0.470 + 0 * th, th, 0.006)
    ribbon(p, C, Nn, 0.008, 0.002, B.PACK_WEB, web, sink=0.0)


# ---------------------------------------------------------------- sleeves and shorts' legs
def draped(B, p, path, radii, colour, region, lines, n, rings, up, r0, seed, hem_wave=0.004, hem_from=0.75, caps=("round", None),
           shade=None):
    """A loose tube of cloth along path (a sleeve, a shorts' leg), open at
    its far end: lofted as Part.tube does, then pushed out and in along its
    normals by folds given in (metres from its start, radians round it) and
    by a wavering hem. shade(points, normals) -> the normals to shade it
    by, where it runs into another garment. Returns the grid of points."""
    probe = Part("probe", p.atlas)
    P = probe.tube(path, radii, (0, 0, 0), region, n=n, rings=rings, up=up, caps=caps)
    cen = P.mean(1)
    t = np.hstack([0.0, np.cumsum(np.linalg.norm(np.diff(cen, axis=0), axis=1))])
    tt, hh = t[:, None], (2 * PI * np.arange(n) / n)[None, :]
    f = np.clip((tt / t[-1] - hem_from) / (1 - hem_from), 0, 1)
    wave = f ** 2 * hem_wave * (np.sin(4 * hh + seed) + 0.6 * np.sin(7 * hh + 2.0 * seed) + 0.4 * np.sin(11 * hh + 0.7 * seed))
    grow = np.clip(tt / 0.05, 0, 1)                            # nothing on the round cap it starts with
    d = (folds(tt, hh, lines, r0) + ripple(tt, hh, seed, 0.0012)) * grow + wave
    P = P + grid_normals(P) * d[..., None]
    v = t / t[-1]
    uv = np.stack(np.broadcast_arrays((np.arange(n + 1) / n)[None, :], v[:, None]), axis=-1)
    fcol = colour
    if callable(colour):
        def fcol(i, j, c):
            return colour((v[i] + v[i + 1]) / 2, (j + 0.5) / n, c)
    p.grid(P, fcol, region, wrap=True, uv=uv, normals=shade(P, grid_normals(P)) if shade else None)
    return P


def shaded_into(Q, NQ, near=0.012, far=0.065):
    """For draped(shade=): where a garment's points come within `near` of the
    surface Q (its points and their normals NQ) they are shaded by that
    surface's normals, easing back to their own by `far`: so a sleeve
    leaves the body of a jersey without a crease in the light, as cloth
    sewn to it does."""
    Qf, Nf = Q.reshape(-1, 3), NQ.reshape(-1, 3)

    def shade(P, N):
        flat = P.reshape(-1, 3)
        out = N.reshape(-1, 3).copy()
        for k in range(0, len(flat), 256):
            d2 = ((flat[k:k + 256, None, :] - Qf[None, :, :]) ** 2).sum(-1)
            i = d2.argmin(1)
            d = np.sqrt(d2[np.arange(len(i)), i])
            w = 1 - np.clip((d - near) / (far - near), 0, 1)
            w = (w * w * (3 - 2 * w))[:, None]
            out[k:k + 256] = norm(out[k:k + 256] * (1 - w) + Nf[i] * w)
        return out.reshape(P.shape)
    return shade


SLEEVE_FOLDS = [
    # from the armpit round over the top of the arm, and the slack below the shoulder
    ([(0.060, 2.6), (0.105, 1.5), (0.150, 0.4)], 0.0050, 0.010),
    ([(0.090, 3.6), (0.140, 4.6), (0.200, 5.6)], 0.0045, 0.010),
    ([(0.120, 2.9), (0.175, 2.2), (0.235, 1.6)], 0.0040, 0.010),
    ([(0.170, 0.2), (0.215, -0.5), (0.250, -1.2)], 0.0035, 0.009),
    ([(0.045, 0.6), (0.070, -0.4), (0.085, -1.4)], 0.0035, 0.010),
]
SHORTS_FOLDS = [
    # creased across the front where the leg bends at the hip, dragged round the thigh, slack above the hem
    ([(0.075, -1.1), (0.060, -0.3), (0.062, 0.5), (0.080, 1.2)], 0.0075, 0.012),
    ([(0.125, -1.0), (0.108, -0.2), (0.112, 0.6), (0.130, 1.15)], 0.0060, 0.012),
    ([(0.170, -0.7), (0.158, 0.0), (0.166, 0.8)], 0.0040, 0.012),
    ([(0.110, 1.5), (0.200, 2.1), (0.300, 2.5)], 0.0055, 0.013),
    ([(0.120, -1.6), (0.215, -2.2), (0.310, -2.7)], 0.0055, 0.013),
    ([(0.230, 0.6), (0.300, 0.2), (0.360, -0.1)], 0.0045, 0.012),
    ([(0.240, 3.3), (0.310, 3.0), (0.370, 3.2)], 0.0050, 0.012),
]
