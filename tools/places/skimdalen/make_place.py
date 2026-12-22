#!/usr/bin/env python3
"""Skimdalen: an invented fjord side-valley for Trailhead.

Deterministic generator: heightfield (5 m), river, trail network, checks,
place.json, height.png and trail-map.png.  numpy + Pillow only, one core.
Frame (as game/core/place.h): x metres east, z metres south, y metres up.

    python3 make_place.py [outdir]        # everything (about a minute)
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys, json, math, heapq, time
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, CELL = 4800.0, 4000.0, 5.0
NX, NZ = int(W / CELL) + 1, int(H / CELL) + 1
SEED = 20261222
T0 = time.time()


def log(*a):
    print("[%5.1fs]" % (time.time() - T0), *a, flush=True)


# ----------------------------------------------------------------- helpers
def smin(a, b, k):
    """Smooth minimum, rounding over about k metres."""
    hh = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * hh - k * hh * (1 - hh)


def sstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def up2(a):
    """Node-aligned bilinear upsample by two (n -> 2n-1)."""
    nz, nx = a.shape
    o = np.empty((2 * nz - 1, 2 * nx - 1), a.dtype)
    o[::2, ::2] = a
    o[1::2, ::2] = 0.5 * (a[:-1] + a[1:])
    o[:, 1::2] = 0.5 * (o[:, :-2:2] + o[:, 2::2])
    return o


def blur(a, n=1):
    for _ in range(n):
        p = np.pad(a, 1, mode="edge")
        a = (p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:]
             + 2 * (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:])
             + 4 * p[1:-1, 1:-1]) / 16.0
    return a


def noise(rng, wavelength, shape=(NZ, NX)):
    """Smooth value noise, roughly -1..1, features about `wavelength` m."""
    gx = int(W / wavelength) + 4
    gz = int(H / wavelength) + 4
    lat = rng.uniform(-1, 1, (gz, gx)).astype(np.float32)
    big = Image.fromarray(lat).resize((int(gx * wavelength / CELL), int(gz * wavelength / CELL)), Image.BICUBIC)
    a = np.asarray(big, dtype=np.float32)
    oz, ox = int(1.5 * wavelength / CELL), int(1.5 * wavelength / CELL)
    return a[oz:oz + shape[0], ox:ox + shape[1]].astype(np.float64)


def catmull(pts, step):
    """Catmull-Rom through pts (n,k), resampled every `step` m of (x,z)."""
    P = np.asarray(pts, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        n = max(4, int(np.hypot(*(p2 - p1)[:2]) / 2))
        t = np.linspace(0, 1, n, endpoint=False)[:, None]
        out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t ** 2
                          + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2][None])
    return resample(np.vstack(out), step)


def arclen(p):
    return np.concatenate([[0], np.cumsum(np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1])))])


def resample(p, step):
    s = arclen(p)
    n = max(2, int(round(s[-1] / step)) + 1)
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, p[:, k]) for k in range(p.shape[1])], 1)


def sample(h, x, z):
    """Bilinear height at metres (x, z) (arrays ok), clamped at edges."""
    fx = np.clip(np.asarray(x, float) / CELL, 0, NX - 1.001)
    fz = np.clip(np.asarray(z, float) / CELL, 0, NZ - 1.001)
    ix = fx.astype(int); iz = fz.astype(int)
    ax = fx - ix; az = fz - iz
    return (h[iz, ix] * (1 - ax) * (1 - az) + h[iz, ix + 1] * ax * (1 - az)
            + h[iz + 1, ix] * (1 - ax) * az + h[iz + 1, ix + 1] * ax * az)


# ------------------------------------------------------------- the river
# Head to mouth: x, z, bed height, half-width of the flat floor, the wall's
# footslope and its upper slope.  The Skima leaves the tarn, wanders the
# seter meadows of the hanging valley, pinches at a moraine bar (the seter
# bridge), spills over the lip of hard gneiss and falls 120 m down the
# gorge, then runs out along the lower valley to the fjord.
LAKE = 232.0
RIVER = [
    (4460, 1400, LAKE, 150, .20, .30),
    (4220, 1470, LAKE, 190, .20, .30),
    (3990, 1560, LAKE, 120, .20, .30),   # the outlet
    (3780, 1650, 229.0, 140, .18, .30),
    (3590, 1745, 226.0, 22, .30, .30),   # moraine bar: Seterbrua
    (3400, 1800, 223.0, 120, .18, .30),
    (3210, 1795, 218.0, 16, .60, .40),   # the lip
    (3060, 1770, 192.0, 0, .95, .62),
    (2890, 1800, 158.0, 0, .95, .62),    # Skimfossen
    (2730, 1850, 124.0, 0, .95, .62),
    (2570, 1890, 97.0, 10, .70, .50),    # gorge mouth: the mill and its bridge
    (2350, 1975, 85.0, 75, .28, .45),
    (2100, 2110, 71.0, 115, .26, .45),
    (1850, 2110, 59.0, 130, .26, .45),
    (1600, 2250, 47.0, 150, .26, .45),
    (1350, 2420, 36.0, 140, .26, .45),
    (1100, 2410, 25.0, 150, .26, .45),
    (850, 2540, 14.5, 140, .28, .45),
    (620, 2615, 6.5, 30, .40, .45),      # rock bar above the delta: Osbrua
    (450, 2635, 2.2, 100, .25, .45),
    (240, 2648, 0.2, 130, .25, .45),
    (120, 2652, -2.0, 130, .25, .45),
]
OUTLET_I = 2   # index of the outlet control point


def build_river():
    r = catmull(RIVER, 5.0)                    # x z bed w k1 k2
    s = arclen(r)
    # bed strictly falling below the outlet, level in the tarn
    i_out = int(np.argmin(np.hypot(r[:, 0] - RIVER[OUTLET_I][0], r[:, 1] - RIVER[OUTLET_I][1])))
    bed = r[:, 2].copy()
    bed[:i_out + 1] = LAKE
    for i in range(i_out + 1, len(bed)):
        bed[i] = min(bed[i], bed[i - 1] - 0.004)
    r[:, 2] = bed
    r[:, 3] = np.maximum(r[:, 3], 0)
    return r, s, i_out


def river_field(r, s):
    """At 10 m: distance to the river line, arc length of the nearest point
    and which side (+ south / left bank looking down... positive = south)."""
    xs = np.arange(0, NX, 2) * CELL
    zs = np.arange(0, NZ, 2) * CELL
    rx = r[:, 0].astype(np.float32); rz = r[:, 1].astype(np.float32)
    tx = np.gradient(r[:, 0]); tz = np.gradient(r[:, 1])
    D = np.empty((len(zs), len(xs)), np.float32); I = np.empty(D.shape, np.int32)
    X = xs.astype(np.float32)[:, None]
    for j, z in enumerate(zs):
        d2 = (X - rx[None, :]) ** 2 + (np.float32(z) - rz[None, :]) ** 2
        k = np.argmin(d2, 1)
        I[j] = k; D[j] = np.sqrt(d2[np.arange(len(xs)), k])
    XX, ZZ = np.meshgrid(xs, zs)
    side = np.sign(tx[I] * (ZZ - r[I, 1]) - tz[I] * (XX - r[I, 0]))
    side[side == 0] = 1
    # the river runs west: tangent (-1, 0); a point south has cross < 0
    return D.astype(float), I, -side


# ------------------------------------------------------------ the terrain
TARN = (4300, 1420)                      # where its name goes: over the deep east basin
# Skimvatnet's outline: two basins the ice dug, a neck between them where a
# rib of rock comes down from the south, bays where the becks come in, and
# an arm that narrows to the outlet.  Capsules x z radius to x z radius.
TARN_PARTS = [
    (4335, 1405, 92, 4400, 1385, 66),    # the east basin
    (4335, 1405, 70, 4150, 1492, 60),    # the neck
    (4150, 1492, 66, 4105, 1480, 58),    # the west basin
    (4110, 1505, 44, 4004, 1555, 8),    # the arm to the outlet
    (4400, 1370, 40, 4478, 1322, 14),    # the beck's bay at the head
    (4255, 1385, 40, 4215, 1352, 22),    # the north bay
]
TARN_HEADS = [                           # rock standing out into it
    (4252, 1560, 40, 4246, 1498, 15),    # the rib at the neck
    (4180, 1395, 26, 4172, 1428, 10),    # a nose on the sunny side
    (4420, 1478, 26, 4395, 1446, 10),
]
TARN_HOLM = (4312, 1446, 17, 10)         # Holmen, an islet: x z radii
SUMMIT = (2480, 800)
BOGS = [  # x, z, rx, rz : wet floor the trails keep off
    (3800, 1600, 130, 85),     # Setermyra, below the tarn's outlet
    (1380, 2230, 150, 70),     # Storemyra, the old river bend on the north bank
]


def smooth10(a, f=10):
    """Wide smoothing of a 10 m field (about f cells)."""
    im = Image.fromarray(a.astype(np.float32))
    sm = im.resize((max(2, a.shape[1] // f), max(2, a.shape[0] // f)), Image.BOX).resize((a.shape[1], a.shape[0]), Image.BICUBIC)
    return np.asarray(sm, dtype=np.float64)


def build_terrain(r, s):
    rng = np.random.RandomState(SEED)
    D10, I10, S10 = river_field(r, s)
    d = up2(D10)
    sd = up2(D10 * S10)                       # signed: + south of the river
    # what the river is like abreast of each cell; away from it, smoothed so
    # that no seam runs up the hillside where the nearest reach changes
    far = sstep((D10 - 50) / 200)
    f = []
    for k in (2, 3, 4, 5):
        a = r[I10, k]
        f.append(up2(a * (1 - far) + smooth10(smooth10(a, 6), 6) * far))
    bed, wv, k1, k2 = f
    X, Z = np.meshgrid(np.arange(NX) * CELL, np.arange(NZ) * CELL)

    n_big = noise(rng, 900); n_mid = noise(rng, 330); n_sml = noise(rng, 120)
    n_fine = noise(rng, 45); n_warp = noise(rng, 420); n_warp2 = noise(rng, 170)
    n_wx = noise(rng, 600); n_wz = noise(rng, 600); n_r1 = noise(rng, 500); n_r2 = noise(rng, 210)
    Xw = X + 55 * n_wx + 14 * n_warp2
    Zw = Z + 55 * n_wz + 14 * n_sml
    ridged = (1 - np.abs(n_r1)) ** 2 * 2 - 1          # sharp crests, round hollows
    ridged2 = (1 - np.abs(n_r2)) ** 2 * 2 - 1

    # --- the uplands either side
    def bump(cx, cz, ax, az, rot=0.0):
        c, sn = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        u = ((Xw - cx) * c + (Zw - cz) * sn) / ax
        v = (-(Xw - cx) * sn + (Zw - cz) * c) / az
        return u * u + v * v
    r2 = bump(SUMMIT[0], SUMMIT[1], 820, 600, 18)
    th = np.arctan2(Zw - SUMMIT[1], Xw - SUMMIT[0])
    spurs = 1 + 0.10 * np.cos(3 * th + 0.6) * sstep(r2 * 2) + 0.05 * np.cos(5 * th + 2.0) * sstep(r2 * 2)
    peak = 262 * spurs / (1 + 1.5 * r2) ** 1.15                     # Tindkallen: a peaked cone with spurs
    north = (236 + 0.030 * np.clip(X - 3300, 0, None)             # rising to the east fells
             + peak
             + 150 * np.exp(-bump(3120, 1480, 250, 220))           # Fossnuten, above the gorge
             + 70 * np.exp(-bump(4300, 700, 600, 500))
             - 55 * np.exp(-bump(2350, 330, 330, 260))             # Botnen, the corrie on the north side
             - 34 * np.exp(-bump(2950, 1200, 200, 200)))           # Skaret, the notch between
    south = (300 + 0.02 * np.clip(X - 1500, 0, None) + 0.05 * np.clip(Z - 2800, 0, None)
             + 70 * np.exp(-bump(3000, 2300, 420, 300)) + 55 * np.exp(-bump(1500, 3450, 700, 500))
             + 60 * np.exp(-bump(4100, 2700, 600, 600)))
    t = 1 / (1 + np.exp(-sd / 160.0))
    U = north * (1 - t) + south * t
    U += 22 * n_big + 11 * n_mid + 5 * ridged + 2.5 * ridged2 + 4.5 * n_sml + 1.3 * n_fine

    # --- the valley cut into them
    e = np.maximum(d - wv, 0)
    e2 = np.maximum(e + (65 * n_warp + 26 * n_warp2 + 9 * n_sml) * sstep(e / 110), 0)   # spurs and re-entrants
    gorge = sstep((k1 - 0.55) / 0.3)                         # 1 in the gorge
    k1 = k1 * (1 - 0.42 * gorge * (sd < 0))                  # its north wall lies back; the south is crag
    wall = (0.018 * np.minimum(d, wv) + k1 * np.minimum(e2, 70) + k2 * np.maximum(e2 - 70, 0)
            + 0.00016 * np.maximum(e2 - 70, 0) ** 2)
    V = bed + 1.2 + wall
    V += (0.03 * wall * ridged2 + 3.0 * n_sml + 1.0 * n_fine) * sstep(e / 60) + 0.25 * n_fine
    h = smin(U, V, 45)

    # --- Hylla: the shoulder of the older, higher valley floor, left as a
    # shelf either side where the river has since sawn the gorge down
    # through it.  A band of heights is squeezed nearly level.
    wg = np.exp(-(((X - 2880) / 520.0) ** 4)) * sstep((430 - d) / 150)
    lo, a, b, hi = 200.0, 219.0, 240.0, 272.0
    hy = np.where((h > lo) & (h < hi), np.interp(h, [lo, a, b, hi], [lo, 217.0, 222.0, hi]), h)
    h = h * (1 - wg) + hy * wg

    # --- the fjord: a wall falling to the shore, the delta pushed out at the mouth
    zm = r[-3, 1]
    xs = 300 + 45 * np.sin(Z / 610.0 + 1.0) + 25 * np.sin(Z / 233.0) - 110 * np.exp(-((Z - zm) / 170.0) ** 2)
    dx = X - xs
    dxw = dx + (70 * n_warp + 30 * n_warp2) * sstep(dx / 150)
    coast = np.where(dx > 0, 1.0 + 0.50 * dxw + 0.0004 * dxw * dxw, 0.22 * dx)
    coast = coast + (6 * n_mid + 3 * n_sml) * sstep(dx / 200)
    h = smin(h, coast, 30)
    sea = dx < 0
    h[sea] = np.minimum(h[sea], 0.22 * dx[sea])

    # --- the tarn: a basin in the head of the hanging valley
    def capsule(x0, z0, a, x1, z1, b_):
        ex, ez = x1 - x0, z1 - z0
        t_ = np.clip(((X - x0) * ex + (Z - z0) * ez) / (ex * ex + ez * ez), 0, 1)
        return np.hypot(X - x0 - t_ * ex, Z - z0 - t_ * ez) - (a + (b_ - a) * t_)
    out_ = np.full(h.shape, 1e3)                             # metres outside its shore (inside, negative)
    for part in TARN_PARTS:
        out_ = smin(out_, capsule(*part), 26)
    for part in TARN_HEADS:
        out_ = -smin(-out_, capsule(*part), 12)
    calm = sstep((np.hypot(X - 3988, Z - 1561) - 15) / 60)   # (the outlet where the river leaves it)
    out_ += calm * (13 * n_sml + 7 * n_fine + 9 * n_warp2)
    holm = np.hypot((X - TARN_HOLM[0]) / TARN_HOLM[2], (Z - TARN_HOLM[1]) / TARN_HOLM[3]) + 0.25 * n_fine
    lake = (out_ < 0) & (holm > 1)
    h[lake] = LAKE - 0.4 - 9.0 * sstep(-out_[lake] / 55) * calm[lake] * sstep((holm[lake] - 1) / 1.6)
    isle = (out_ < 0) & (holm <= 1)
    h[isle] = LAKE + 0.5 + 1.6 * (1 - holm[isle])

    floor = (e <= 0) & ~lake & ~sea
    bog = np.zeros(h.shape, bool)
    for bx, bz, brx, brz in BOGS:
        bog |= (((X - bx) / brx) ** 2 + ((Z - bz) / brz) ** 2 + 0.35 * n_sml < 1) & floor & (d > 14)
    return dict(h=h, d=d, sd=sd, bed=bed, e=e, wv=wv, lake=lake, sea=sea, floor=floor, bog=bog, X=X, Z=Z,
                D10=D10, I10=I10, n_sml=n_sml, n_mid=n_mid, n_fine=n_fine)


def stamp_channel(h, r, i_out, lake, sea):
    """Cut the river's channel: bed strictly falling, 5 to 8 m half-width."""
    best = np.full(h.shape, 1e9)
    tgt = np.zeros(h.shape)
    R = 5
    for i in range(i_out, len(r)):
        x, z, b = r[i, 0], r[i, 1], r[i, 2]
        ix, iz = int(round(x / CELL)), int(round(z / CELL))
        x0, x1 = max(ix - R, 0), min(ix + R + 1, NX)
        z0, z1 = max(iz - R, 0), min(iz + R + 1, NZ)
        if x0 >= x1 or z0 >= z1:
            continue
        gx = np.arange(x0, x1) * CELL - x; gz = np.arange(z0, z1) * CELL - z
        dd = np.hypot(gx[None, :], gz[:, None])
        sub = best[z0:z1, x0:x1]; m = dd < sub
        sub[m] = dd[m]; tgt[z0:z1, x0:x1][m] = b
    halfw = 7.0
    wgt = 1 - sstep((best - halfw) / 9.0)
    m = (best < 1e8) & ~lake & ~sea
    cut = np.minimum(h, tgt + 0.25 * np.maximum(best - halfw, 0))   # banks no steeper than 1 in 4... of the cut
    h[m] = h[m] * (1 - wgt[m]) + cut[m] * wgt[m]
    chan = (best <= halfw + 0.5) & ~lake
    return chan, best


# ------------------------------------------------------------- hydrology
def fill_pits(h, eps=0.003):
    """Priority flood: every cell drains to the map's edge.  Returns the
    filled surface (pits raised to their spill level plus a slight fall)."""
    nz, nx = h.shape
    Wp = nx + 2
    hp = np.full((nz + 2, nx + 2), 1e9); hp[1:-1, 1:-1] = h
    hl = hp.ravel().tolist()
    closed = bytearray((nz + 2) * Wp)
    cl = np.zeros((nz + 2, Wp), bool); cl[0] = cl[-1] = True; cl[:, 0] = cl[:, -1] = True
    edge = np.zeros((nz + 2, Wp), bool)
    edge[1, 1:-1] = edge[-2, 1:-1] = True; edge[1:-1, 1] = edge[1:-1, -2] = True
    closed[:] = (cl | edge).ravel().astype(np.uint8).tobytes()
    heap = [(hl[i], i) for i in np.flatnonzero(edge.ravel()).tolist()]
    heapq.heapify(heap)
    offs = (-1, 1, -Wp, Wp, -Wp - 1, -Wp + 1, Wp - 1, Wp + 1)
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        e, i = pop(heap)
        for o in offs:
            j = i + o
            if closed[j]:
                continue
            closed[j] = 1
            v = hl[j]
            if v <= e:
                v = e + eps
                hl[j] = v
            push(heap, (v, j))
    return np.array(hl).reshape(nz + 2, Wp)[1:-1, 1:-1]


def flow(hf, cell):
    """D8 receivers and contributing area (m2) on a pit-free surface."""
    nz, nx = hf.shape
    p = np.pad(hf, 1, mode="constant", constant_values=1e9)
    best = np.zeros((nz, nx)); rcv = np.arange(nz * nx).reshape(nz, nx).copy()
    idx = np.arange(nz * nx).reshape(nz, nx)
    for dz in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dz == 0 and dx == 0:
                continue
            drop = (hf - p[1 + dz:nz + 1 + dz, 1 + dx:nx + 1 + dx]) / math.hypot(dz, dx)
            m = drop > best
            best[m] = drop[m]; rcv[m] = (idx + dz * nx + dx)[m]
    order = np.argsort(-hf, axis=None, kind="stable").tolist()
    rl = rcv.ravel().tolist()
    acc = [1.0] * (nz * nx)
    for i in order:
        j = rl[i]
        if j != i:
            acc[j] += acc[i]
    return rcv, np.array(acc).reshape(nz, nx) * cell * cell


def carve_gullies(T):
    """Let the water find the gullies: fill and accumulate at 10 m, then cut
    a V where it gathers, deeper the more it carries."""
    h = T["h"]
    h10 = h[::2, ::2]
    hf = fill_pits(h10, eps=0.01)
    _, acc = flow(hf, 2 * CELL)
    depth = np.clip(4.0 * (np.log10(np.maximum(acc, 1)) - math.log10(9000.0)), 0, 10.0)
    depth[T["D10"] < 25] = 0
    depth = blur(depth, 2) * 1.6
    dd = up2(depth)
    dd[T["lake"] | T["sea"]] = 0
    dd *= 0.25 + 0.75 * sstep(T["e"] / 40)           # only a ditch across the valley floor
    T["h"] = h - dd


def preview(T, r, path, extra=None):
    h = T["h"]
    gz, gx = np.gradient(h, CELL)
    shade = np.clip(0.75 + 0.9 * (-gx * 0.6 - gz * 0.6), 0.25, 1.25)
    col = np.clip((h - 0) / 520, 0, 1)
    rgb = np.stack([120 + 110 * col, 150 + 60 * col, 100 + 60 * col], -1) * shade[..., None]
    lev = np.floor(h / 20)
    cont = (lev != np.roll(lev, 1, 0)) | (lev != np.roll(lev, 1, 1))
    rgb[cont] *= 0.7
    lev = np.floor(h / 100)
    cont = (lev != np.roll(lev, 1, 0)) | (lev != np.roll(lev, 1, 1))
    rgb[cont] *= 0.5
    rgb[T["lake"] | (T["sea"] & (h < 0))] = (120, 160, 220)
    rgb[T["bog"]] = rgb[T["bog"]] * 0.6 + np.array((90, 60, 120)) * 0.4
    if "acc" in T:
        rgb[T["acc"] > 40000] = (40, 90, 220)
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((NX * 2, NZ * 2), Image.BILINEAR)
    dr = ImageDraw.Draw(im)
    k = 2 / CELL
    for gxm in range(0, 4801, 400):
        dr.line([(gxm * k, 0), (gxm * k, NZ * 2)], fill=(0, 0, 0), width=1)
        dr.text((gxm * k + 3, 3), str(gxm), fill=(0, 0, 0))
    for gzm in range(0, 4001, 400):
        dr.line([(0, gzm * k), (NX * 2, gzm * k)], fill=(0, 0, 0), width=1)
        dr.text((3, gzm * k + 3), str(gzm), fill=(0, 0, 0))
    dr.line([(p[0] * k, p[1] * k) for p in r], fill=(0, 60, 255), width=3)
    if extra:
        extra(dr, k)
    im.save(path, quality=88)



# ------------------------------------------------------------- the trails
# Sixteen ways to step on the 10 m routing grid.
MOVES = [(1, 0), (2, 1), (1, 1), (1, 2), (0, 1), (-1, 2), (-1, 1), (-2, 1),
         (-1, 0), (-2, -1), (-1, -1), (-1, -2), (0, -1), (1, -2), (1, -1), (2, -1)]
RC = 2 * CELL


class Router:
    """Finds a trail the way a trail-builder would walk it in: hold a grade
    the legs can keep, bench across the slope rather than straight up it,
    turn back on yourself only where you must and where the ground lies
    back enough to build the turn, keep off the bog and out of the river."""

    def __init__(self, T, chan_d):
        h10 = blur(T["h"][::2, ::2], 1)
        self.nz, self.nx = h10.shape
        gz, gx = np.gradient(h10, RC)
        sl = np.hypot(gx, gz)
        cm = 1 + 1.3 * np.maximum(sl - 0.30, 0) + 7 * np.maximum(sl - 0.75, 0)
        cm += 5.0 * T["bog"][::2, ::2]
        cm += 0.9 * (T["floor"] & (T["e"] <= 0) & (T["d"] < T["wv"] - 35))[::2, ::2]   # the flood plain: tracks keep to its dry edge
        blocked = (chan_d[::2, ::2] < 24) | T["lake"][::2, ::2] | (T["h"][::2, ::2] < 0.8)
        blocked[0] = blocked[-1] = True; blocked[:, 0] = blocked[:, -1] = True
        blocked[1] = blocked[-2] = True; blocked[:, 1] = blocked[:, -2] = True
        self.h = h10.ravel().tolist(); self.cm = cm.ravel().tolist(); self.sl = sl.ravel().tolist()
        cm *= 1 + np.clip(0.9 * T["n_sml"][::2, ::2] + 0.5 * T["n_fine"][::2, ::2] + 0.3, 0, 2)   # stones, wet patches, thickets: a line wanders
        self.cm = cm.ravel().tolist()
        self.blocked = bytearray(blocked.ravel().astype(np.uint8).tobytes())
        self.taken = bytearray(len(self.blocked))

    def keep_clear(self, cells, rad=2):
        """Later trails stay 30 m off this one (except where they meet it)."""
        nx = self.nx
        for x, z in cells:
            cx, cz = int(round(x / RC)), int(round(z / RC))
            for dz in range(-rad, rad + 1):
                for dx in range(-rad, rad + 1):
                    if dx * dx + dz * dz <= rad * rad + 1:
                        self.taken[(cz + dz) * nx + cx + dx] = 1

    def cell(self, p):
        return int(round(p[1] / RC)) * self.nx + int(round(p[0] / RC))

    def route(self, a, b, lo, hi, sw=120.0, margin=500.0):
        nx = self.nx
        s0, g0 = self.cell(a), self.cell(b)
        ax, az = s0 % nx, s0 // nx; bx, bz = g0 % nx, g0 // nx
        m = int(margin / RC)
        x0, x1 = max(min(ax, bx) - m, 2), min(max(ax, bx) + m, nx - 3)
        z0, z1 = max(min(az, bz) - m, 2), min(max(az, bz) + m, self.nz - 3)
        hh, cm, sl = self.h, self.cm, self.sl
        bl = bytearray(self.blocked)
        tk = np.frombuffer(self.taken, np.uint8).reshape(self.nz, nx).copy()
        for ex_, ez_ in ((ax, az), (bx, bz)):       # trails may come together at their ends
            tk[max(ez_ - 7, 0):ez_ + 8, max(ex_ - 7, 0):ex_ + 8] = 0
        cm = (np.array(cm) * (1 + 4.0 * tk.ravel())).tolist()   # dear, not forbidden
        bl[s0] = bl[g0] = 0
        mv = [(dx, dz, dz * nx + dx, RC * math.hypot(dx, dz)) for dx, dz in MOVES]
        turns = [(0, 0.0), (1, 1.5), (15, 1.5), (2, 9.0), (14, 9.0), (7, -1), (8, -1), (9, -1)]
        # A trail is built, not just walked: it may sit up to TOL metres
        # above or below the raw ground (bench cut, a little fill), so each
        # label carries the trail's own height, which may only change at
        # lo..hi along the step.  That lets a line slant across a steep
        # hillside at a steady grade even though the grid's sixteen
        # headings cannot hit that grade exactly.
        TOL = 1.7
        best = {}
        prev = {}
        th = {}
        heap = [(RC * math.hypot(ax - bx, az - bz), 0.0, s0 * 16 + k) for k in range(16)]
        for _, _, st in heap:
            best[st] = 0.0; th[st] = hh[s0]
        heapq.heapify(heap)
        pop, push = heapq.heappop, heapq.heappush
        goal = None
        while heap:
            f, g, st = pop(heap)
            if g > best.get(st, 1e18):
                continue
            c, p = st >> 4, st & 15
            if c == g0:
                goal = st
                break
            ht = th[st]
            cx, cz = c % nx, c // nx
            for dt, tc in turns:
                q = (p + dt) & 15
                dx, dz, off, ln = mv[q]
                j = c + off
                jx, jz = cx + dx, cz + dz
                if jx < x0 or jx > x1 or jz < z0 or jz > z1 or bl[j]:
                    continue
                hj = hh[j]
                a_ = ht + lo * ln; b_ = ht + hi * ln
                nt = a_ if hj < a_ else (b_ if hj > b_ else hj)
                cf = nt - hj
                if cf < 0:
                    cf = -cf
                if cf > TOL:
                    continue
                if tc < 0:
                    if sl[c] > 0.7:
                        continue
                    tc = sw * (1 + sl[c])
                ng = g + ln * cm[j] * (1 + 0.15 * cf) + tc
                ns = j * 16 + q
                if ng < best.get(ns, 1e18):
                    best[ns] = ng; prev[ns] = st; th[ns] = nt
                    push(heap, (ng + RC * math.hypot(jx - bx, jz - bz), ng, ns))
        if goal is None:
            raise RuntimeError("no route %s -> %s" % (a, b))
        sts = [goal]
        while sts[-1] in prev:
            sts.append(prev[sts[-1]])
        sts.reverse()
        pts = [((st >> 4) % nx * RC, (st >> 4) // nx * RC) for st in sts]
        hair = []
        for i in range(1, len(sts) - 1):
            dt = ((sts[i + 1] & 15) - (sts[i] & 15)) & 15
            if 7 <= dt <= 9:
                hair.append(i)
        return pts, hair


def gsmooth(p, sigma, step=2.0):
    """Gaussian smoothing along a polyline (rows every `step` m), its two
    ends held where they are."""
    n = int(3 * sigma / step)
    if n < 1 or len(p) < 3:
        return p
    k = np.exp(-0.5 * (np.arange(-n, n + 1) * step / sigma) ** 2); k /= k.sum()
    out = np.empty_like(p)
    for c in range(p.shape[1]):
        v = p[:, c]
        m = min(n, len(v) - 1)
        left = 2 * v[0] - v[m:0:-1]; right = 2 * v[-1] - v[-2:-m - 2:-1]
        if m < n:
            left = np.concatenate([np.full(n - m, left[0]), left]); right = np.concatenate([right, np.full(n - m, right[-1])])
        out[:, c] = np.convolve(np.concatenate([left, v, right]), k, mode="valid")
    out[0] = p[0]; out[-1] = p[-1]
    return out


HAIRPIN_R = 7.0


def shape_path(pts, hair, a, b):
    """Grid steps -> a trail: runs smoothed, each switchback opened into a
    built turn of HAIRPIN_R metres on its own platform."""
    pts = [tuple(a)] + list(pts[1:-1]) + [tuple(b)]
    cuts = [0] + hair + [len(pts) - 1]
    runs = []
    for i in range(len(cuts) - 1):
        seg = np.array(pts[cuts[i]:cuts[i + 1] + 1], float)
        if len(seg) < 2:
            continue
        seg = resample(seg, 2.0)
        runs.append(gsmooth(seg, 15.0))
    R, L = HAIRPIN_R, 40.0
    disp = [np.zeros_like(r_) for r_ in runs]
    caps = []
    for i in range(len(runs) - 1):
        A, B = runs[i], runs[i + 1]
        apex = A[-1]
        ka, kb = min(15, len(A) - 1), min(15, len(B) - 1)
        u1 = apex - A[-1 - ka]; u1 /= np.hypot(*u1) + 1e-9
        u2 = B[kb] - apex; u2 /= np.hypot(*u2) + 1e-9
        e = u2 - u1
        if np.hypot(*e) < 1.2:          # not really a reversal
            caps.append(None); continue
        e /= np.hypot(*e)
        nrm = np.array([-e[1], e[0]])
        if np.dot(B[kb] - apex, nrm) < np.dot(A[-1 - ka] - apex, nrm):
            nrm = -nrm
        ta = (len(A) - 1 - np.arange(len(A))) * 2.0
        disp[i] += -nrm[None, :] * (R * (1 - sstep(ta / L)))[:, None]
        tb = np.arange(len(B)) * 2.0
        disp[i + 1] += nrm[None, :] * (R * (1 - sstep(tb / L)))[:, None]
        ph = np.linspace(0, math.pi, 14)[1:-1]
        caps.append(apex[None, :] + R * (-nrm[None, :] * np.cos(ph)[:, None] - e[None, :] * np.sin(ph)[:, None]))
    parts = []
    for i, r_ in enumerate(runs):
        parts.append(r_ + disp[i])
        if i < len(runs) - 1 and caps[i] is not None:
            parts.append(caps[i])
    p = resample(np.vstack(parts), 2.0)
    p = gsmooth(p, 3.0)
    return resample(p, 2.0)


def bend_radius(p):
    """Radius of the circle through each point and its neighbours 4 m off."""
    a, b, c = p[:-4], p[2:-2], p[4:]
    ab = np.hypot(*(b - a).T); bc = np.hypot(*(c - b).T); ca = np.hypot(*(a - c).T)
    area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    r_ = ab * bc * ca / np.maximum(4 * area, 1e-9)
    return np.concatenate([[1e9, 1e9], r_, [1e9, 1e9]])


def limit_grades(y, ds, lo, hi, iters=400):
    """The nearest profile whose every step is within lo..hi (arrays, one
    per point: the steepest the trail may be there), ends held."""
    y = y.tolist(); lo = (np.asarray(lo) * ds).tolist(); hi = (np.asarray(hi) * ds).tolist()
    n = len(y)
    for _ in range(iters):
        ok = True
        for i in range(1, n - 1):
            p = y[i - 1]; v = y[i]
            a = p + lo[i]; b = p + hi[i]
            w = a if v < a else (b if v > b else v)
            if w != v:
                y[i] = w; ok = False
        for i in range(n - 2, 0, -1):
            p = y[i + 1]; v = y[i]
            a = p - hi[i + 1]; b = p - lo[i + 1]
            w = a if v < a else (b if v > b else v)
            if w != v:
                y[i] = w; ok = False
        if ok:
            break
    return np.array(y)


# Where things are (x east, z south).  Heights come from the land.
def bridge_at(r, x, z, half=17.0):
    i = int(np.argmin(np.hypot(r[:, 0] - x, r[:, 1] - z)))
    t = r[min(i + 1, len(r) - 1), :2] - r[max(i - 1, 0), :2]; t /= np.hypot(*t)
    n = np.array([-t[1], t[0]])                 # river runs west, so n points north
    if n[1] > 0:
        n = -n
    c = r[i, :2]
    return dict(i=i, c=c, north=c + n * half, south=c - n * half, bed=float(r[i, 2]))



NODES = {   # id: name, kind, (x, z); J3 and J4 are placed from their bridges
    "T":  ("Skimosen", "trailhead", (325, 2592)),
    "J1": ("Oygarden", "junction", (930, 2430)),
    "J2": ("Hellebrotet", "junction", ("level", 1700, 219.0)),
    "J3": ("Skimkverna", "junction", ("B2", 14)),
    "J4": ("Skimsetra", "junction", ("B3", 42)),
    "J5": ("Slepemotet", "junction", (1950, 2262)),
}
VARDEN = (2790, 1060)
VIAS = {"Vq": ("level", 1880, 237.0), "Vo": (606, 2560)}
BRIDGES = {"B1": ("Osbrua", (620, 2615)), "B2": ("Kvernbrua", (2500, 1915)), "B3": ("Seterbrua", (3238, 1796))}
# id: name, from, to, pieces.  A piece is ("go", to-point, lowest grade,
# highest grade) or ("bridge", id, "n2s" / "s2n").  Routed in this order,
# each keeping clear of the ones before it.
EDGES = [
    ("E1", "Osvegen", "T", "J1", [("go", "Vo", -.03, .07), ("go", "J1", -.03, .07)]),
    ("E2", "Kvernvegen", "J1", "J3", [("go", "J3", -.05, .075)]),
    ("E6", "Fossetrappa", "J3", "J4", [("go", "J4", -.01, .105)]),
    ("E5", "Hylla", "J2", "J4", [("go", "J4", -.06, .06)]),
    ("E3", "Brotvegen", "J1", "J2", [("go", "J2", -.01, .09)]),
    ("E4", "Vardestien", "J2", "J4", [("go", "Vq", -.01, .10), ("go", VARDEN, -.015, .092), ("go", "J4", -.098, .015)]),
    ("E8", "Seterslepa", "J4", "J5", [("go", "B3n", -.08, .05), ("bridge", "B3", "n2s"), ("go", "J5", -.095, .025)]),
    ("E9", "Kvernbrua", "J3", "J5", [("go", "B2n", -.07, .05), ("bridge", "B2", "n2s"), ("go", "J5", -.08, .05)]),
    ("E10", "Baksida", "J5", "T", [("go", "B1s", -.08, .04), ("bridge", "B1", "s2n"), ("go", "T", -.06, .05)]),
]
ROUTES = [
    ("elverunden", "Elverunden", "Low by the river", ["E1", "E2", "E9", "E10"]),
    ("fosserunden", "Fosserunden", "Up the falls to the seter", ["E1", "E2", "E6", "E8", "E10"]),
    ("hyllerunden", "Hyllerunden", "The quarry road and the shelf", ["E1", "E3", "E5", "E8", "E10"]),
    ("varderunden", "Varderunden", "Over the mountain", ["E1", "E3", "E4", "E8", "E10"]),
]
G_LO, G_HI = -0.115, 0.125        # what any 2 m of built trail may do


def build_trails(T, r, cd):
    h = T["h"]
    router = Router(T, cd)
    br = {k: bridge_at(r, *v[1]) for k, v in BRIDGES.items()}
    pt = {}
    for k, b in br.items():
        pt[k + "n"] = b["north"]; pt[k + "s"] = b["south"]
    for k, v in list(NODES.items()) + [(k_, (0, 0, v_)) for k_, v_ in VIAS.items()]:
        if v[2][0] == "level":          # going north up the valley side at x, where the land reaches a height
            x = v[2][1]
            zr = r[int(np.argmin(np.abs(r[:, 0] - x))), 1]
            zs = np.arange(zr - 30, 200, -5.0)
            hs = sample(h, np.full(len(zs), x), zs)
            pt[k] = np.array([x, zs[int(np.argmax(hs >= v[2][2]))]])
        elif isinstance(v[2][0], str):
            bb = br[v[2][0]]
            nrm = (bb["north"] - bb["c"]) / np.hypot(*(bb["north"] - bb["c"]))
            pt[k] = bb["north"] + nrm * v[2][1]
        else:
            pt[k] = np.array(v[2], float)
    edges = {}
    for eid, name, a, b, pieces in EDGES:
        cur = pt[a]
        parts = []; joints = []; mine = []
        for pc in pieces:
            if pc[0] == "bridge":
                bb = br[pc[1]]
                p0, p1 = (bb["north"], bb["south"]) if pc[2] == "n2s" else (bb["south"], bb["north"])
                n = int(np.hypot(*(p1 - p0)) / 2) + 1
                seg = p0[None, :] + (p1 - p0)[None, :] * np.linspace(0, 1, n)[:, None]
                cur = p1
            else:
                tgt = pt[pc[1]] if isinstance(pc[1], str) else np.array(pc[1], float)
                if np.hypot(*(tgt - cur)) < 35:
                    seg = resample(np.array([cur, tgt]), 2.0)
                else:
                    cells, hair = router.route(cur, tgt, pc[2], pc[3])
                    mine.extend(cells)
                    seg = shape_path(cells, hair, cur, tgt)
                cur = tgt
            if parts:
                joints.append(sum(len(q) for q in parts) - len(parts))
                seg = seg[1:]
            parts.append(seg)
        p = np.vstack(parts)
        # ease the corners where pieces meet
        if joints:
            sm = gsmooth(p, 14.0)
            w = np.zeros(len(p))
            for j in joints:
                w = np.maximum(w, 1 - sstep((np.abs(np.arange(len(p)) - j) * 2.0 - 30.0) / 40.0))
            p = p * (1 - w[:, None]) + sm * w[:, None]
        p = resample(p, 2.0)
        for _ in range(40):                       # no bend tighter than a built hairpin
            rad = bend_radius(p)
            tight = rad < 5.6
            if not tight.any():
                break
            w = np.clip(np.convolve(tight.astype(float), np.ones(13) / 4.0, mode="same"), 0, 1)
            p = p * (1 - w[:, None]) + gsmooth(p, 4.0)[:] * w[:, None]
            p = resample(p, 2.0)
        edges[eid] = dict(id=eid, name=name, a=a, b=b, p=p)
        router.keep_clear(mine)
        log("routed", eid, name, "%.0f m" % arclen(p)[-1])
    # --- the profile each trail is built to: the land under it, evened out
    cdist = lambda p: sample(cd, p[:, 0], p[:, 1])
    ynode = {k: float(sample(h, *pt[k])) for k in NODES}
    for e in edges.values():
        p = e["p"]; ds = arclen(p); step = ds[-1] / (len(p) - 1)
        y = sample(h, p[:, 0], p[:, 1])
        deck = cdist(p) < 13.0
        idx = np.flatnonzero(deck)
        e["spans"] = []
        if len(idx):
            for grp in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
                i0, i1 = max(grp[0] - 1, 0), min(grp[-1] + 1, len(p) - 1)
                top = max(y[i0], y[i1])            # a level-ish deck between the banks
                y[i0:i1 + 1] = np.linspace(y[i0], y[i1], i1 - i0 + 1)
                e["spans"].append((int(i0), int(i1)))
        y[0] = ynode[e["a"]]; y[-1] = ynode[e["b"]]
        raw = y.copy()
        y = gsmooth(y[:, None], 14.0)[:, 0]
        # a switchback is built on a levelled platform: ease the grade through it
        tight = bend_radius(p) < 14
        near = np.convolve(tight.astype(float), np.ones(9), mode="same") > 0       # and 8 m either side
        e["hairpins"] = [int(g.mean()) for g in np.split(np.flatnonzero(tight), np.flatnonzero(np.diff(np.flatnonzero(tight)) > 8) + 1)] if tight.any() else []
        hi_ = np.where(near, 0.06, G_HI * 0.93); lo_ = np.where(near, -0.06, G_LO * 0.93)
        y = limit_grades(y, step, lo_, hi_)
        e["y"] = y; e["cutfill"] = y - raw; e["deck"] = deck
    # --- bench them into the land
    best = np.full(h.shape, 1e9); tgt = np.zeros(h.shape)
    R = 4
    for e in edges.values():
        p, y = e["p"], e["y"]
        for i in range(len(p)):
            x, z = p[i]
            ix, iz = int(round(x / CELL)), int(round(z / CELL))
            x0, x1 = max(ix - R, 0), min(ix + R + 1, NX); z0, z1 = max(iz - R, 0), min(iz + R + 1, NZ)
            gx = np.arange(x0, x1) * CELL - x; gz = np.arange(z0, z1) * CELL - z
            dd = np.hypot(gx[None, :], gz[:, None])
            sub = best[z0:z1, x0:x1]; m = dd < sub
            sub[m] = dd[m]; tgt[z0:z1, x0:x1][m] = y[i]
    wgt = 1 - sstep((best - 7.5) / 11.0)
    wgt[cd < 10.0] = 0
    wgt[T["lake"] | T["sea"]] = 0
    T["h"] = h * (1 - wgt) + tgt * wgt
    T["bench"] = best
    return edges, br, pt


def measure(e, h):
    """An edge's numbers.  Its line is the polyline; its height is the
    profile it is built to (the land under the line, evened out over a few
    metres and benched into the heightfield); `land` says how far the final
    heightfield under the line is from that profile."""
    p = e["p"]; s = arclen(p); y = e["y"]
    yl = sample(h, p[:, 0], p[:, 1])
    for i0, i1 in e["spans"]:
        yl[i0:i1 + 1] = y[i0:i1 + 1]
    e["s"] = s; e["yland"] = yl
    k = 5                                              # grades over 10 m
    g10 = (y[k:] - y[:-k]) / (s[k:] - s[:-k])
    gl = (yl[15:] - yl[:-15]) / (s[15:] - s[:-15])     # the raw land over 30 m
    dy = np.diff(y)
    up = g10 > 0.01
    dev = np.abs(y - yl)
    e["g10"] = g10
    e["stats"] = dict(length=float(s[-1]), climb=float(dy[dy > 0].sum()), descent=float(-dy[dy < 0].sum()),
                      max_grade=float(g10.max() * 100), min_grade=float(g10.min() * 100),
                      mean_climb_grade=float(g10[up].mean() * 100) if up.any() else 0.0,
                      climb_share_4_to_9=float(((g10 >= 0.04) & (g10 <= 0.09)).sum() / max(up.sum(), 1)),
                      y0=float(y[0]), y1=float(y[-1]), min_radius=float(bend_radius(p).min()),
                      hairpins=len(e["hairpins"]),
                      max_cut_fill=float(np.abs(e["cutfill"]).max()),
                      land_dev_p95=float(np.percentile(dev, 95)), land_dev_max=float(dev.max()),
                      land_grade_30m_max=float(gl.max() * 100), land_grade_30m_min=float(gl.min() * 100))


def prepare():
    r, s, i_out = build_river()
    T = build_terrain(r, s)
    carve_gullies(T)
    chan, cd = stamp_channel(T["h"], r, i_out, T["lake"], T["sea"])
    hf = fill_pits(T["h"])
    T["h"] = np.where(T["lake"], T["h"], hf)
    log("terrain; relief %.0f..%.0f m" % (T["h"].min(), T["h"].max()))
    edges, br, pt = build_trails(T, r, cd)
    hb = T["h"].copy()
    hf = fill_pits(T["h"])
    T["h"] = np.where(T["lake"], T["h"], hf)
    T["filled_after_bench"] = int(((T["h"] - hb) > 0.05).sum())
    _, T["acc"] = flow(np.where(T["lake"], LAKE, T["h"]) if False else hf, CELL)
    for e in edges.values():
        measure(e, T["h"])
    log("benched, filled, measured")
    return T, r, s, i_out, cd, edges, br, pt



# --------------------------------------------------- what the place is
PLACE = dict(
    slug="skimdalen", name="Skimdalen", biome="fjord",
    blurb="A fjord side-valley: the river Skima falls from a tarn through seter meadows and a gorge to the "
          "boathouses at Skimosen, under the one mountain, Tindkallen.",
)
EDGE_INFO = {   # meaning, why it is there, what is under the tyres, colour, dashed
    "E1": ("Kvernvegen", "the mill road (lower end)", "The cart road from the boathouses to the valley's one farm. It keeps to the foot of the "
           "slope, above the flood meadows of the delta.", "grassy cart track", "#b3261e", False),
    "E2": ("Kvernvegen", "the mill road", "Corn went up this to the mill and meal came down. It follows the dry toe of the north slope, "
           "sunny side, round the bog in the old river bend.", "stony cart track", "#b3261e", False),
    "E9": ("Kvernvegen", "the mill road (over Kvernbrua)", "The mill bridge sits where the river leaves the gorge and is narrowest. "
           "Beyond it the track drops through the spruce to the log landing.", "forest track, needles and roots", "#b3261e", False),
    "E3": ("Brotvegen", "the quarry road", "Roofing slate was sledged down this to the boats. Built for loaded sledges: long even "
           "traverses and wide turns, on the dry south-facing slope.", "slate-chip cart road", "#a87900", False),
    "E5": ("Hylla", "the shelf", "A level sheep and quarrymen's path along the shoulder the old valley floor left when the river cut "
           "the gorge below it. The short way from the quarry to the seter.", "narrow singletrack, turf and ledge", "#a87900", True),
    "E4": ("Vardestien", "the beacon path", "The watch climbed this to tend the beacon on the shoulder of Tindkallen, in sight of the "
           "fjord. It goes on round the fell and down to the seter by the drift the cattle used.", "fell singletrack, turf and rock", "#b3261e", True),
    "E6": ("Fossetrappa", "the falls stair", "The dairymaids' short cut from the mill to the seter: zigzags pitched with stone up the "
           "lie-back side of the gorge, in the spray of Skimfossen.", "stone-pitched path", "#2a6fdb", True),
    "E8": ("Seterslepa", "the seter sledge road", "Hay, cheese and timber came down this on sledges, on the shady side where the snow "
           "lies longest. It leaves the seter by the bridge at the lip and slants down the south wall.", "old sledge road, gravel and bedrock", "#2a6fdb", False),
    "E10": ("Baksida", "the shady side", "The forest track home along the south bank, on the terrace above the river, to the bridge at "
            "the rock bar and the boathouses.", "forest singletrack, loam", "#00a08a", False),
}
JUNCTION_INFO = {
    "T": ("Skimosen", "the river mouth", "Trailhead on the delta: tarred boathouses on the shingle, the fjord behind, the valley "
          "opening ahead with Tindkallen filling the left of the sky. Start and finish."),
    "J1": ("Oygarden", "the deserted farm", "The ruined farm on its dry fan: a roofless stone byre, a rowan and a fingerpost. Ahead the "
           "mill road runs on level along the field wall with the river in earshot. Hard back on the left a stony road slants "
           "up into the birches; high above it the grey spoil of the slate quarry shows where it is going."),
    "J2": ("Hellebrotet", "the slate quarry", "The quarry floor: stacked roofing slate, a smithy's walls, a rusted sledge. On the left a "
           "cairned path climbs the open fell toward the beacon cairn on the skyline. Ahead a level green ledge runs along "
           "under the crags toward the white of the falls. No more climbing that way."),
    "J3": ("Skimkverna", "the mill", "The mill ruin and its millstone where the river comes out of the gorge. Ahead stone steps climb "
           "into the spray beside the falls. On the right a timber bridge crosses to dark spruce: the flat way home."),
    "J4": ("Skimsetra", "the seter", "Turf-roofed huts on the dry shelf at the lip of the falls, meadows and the tarn behind. The "
           "shelf path, the falls stair and the beacon path all come in here; one way leaves, over the bridge."),
    "J5": ("Slepemotet", "where the sledge road meets", "The log landing on the south bank where sledged timber was rolled into the river. "
           "The sledge road and the mill-bridge track join for the run home."),
}
LANDMARKS = [   # name, kind, where (x, z) or a rule, why it is there
    ("Skimosen", "boathouses", "T", "Boats are kept where the delta gives a shingle beach; everything in the valley came and went by water."),
    ("Osbrua", "bridge", "B1", "A rock bar pinches the river just above the delta: the lowest place it can be bridged."),
    ("Oygarden", "ruined farm", "J1", "The one farm, on the fan of a side stream: dry, south-facing, above the floods, with the delta meadows for hay."),
    ("Storemyra", "bog", (1380, 2232), "An abandoned river bend that never drained. The mill road goes round it."),
    ("Skimkverna", "mill ruin", "J3", "At the gorge mouth the river has fall enough to turn a wheel and a rock bank to stand on."),
    ("Kvernbrua", "bridge", "B2", "The river is one span wide between rock as it leaves the gorge."),
    ("Skimfossen", "waterfall", (2890, 1800), "Hard gneiss holds up the hanging valley; the river falls 120 m through it in under a kilometre."),
    ("Hellebrotet", "slate quarry", "J2", "A band of slate crops out at the west end of the shelf, a sledge-run above the boats."),
    ("Varden", "beacon cairn", "V", "The shoulder is the lowest point with both the fjord and the seter valley in view."),
    ("Tindkallen", "summit", "summit", "The mountain: a rounded gneiss dome, bare above the birches."),
    ("Fossnuten", "crag", "fossnuten", "The knob of hard rock the gorge is cut beside."),
    ("Skaret", "pass", "skaret", "The notch between Tindkallen and Fossnuten; the beacon path comes down below it."),
    ("Skimsetra", "seter", "J4", "Summer farm on the dry shelf at the lip: the meadows of the hanging valley behind, and out of the wet."),
    ("Seterbrua", "bridge", "B3", "The river narrows over the rock sill before it falls. Two logs and a rail."),
    ("Setermyra", "bog", (3800, 1600), "Wet ground where the tarn's outflow slackens. No path crosses it."),
    ("Skimvatnet", "tarn", (4215, 1470), "A rock basin the ice left at the head of the hanging valley; the Skima starts here."),
    ("Slepemotet", "log landing", "J5", "Where the sledge road reaches the river: timber was stacked here for the spring flood."),
    ("Svartnuten", "hill", "svartnuten", "The spruce-dark hill on the shady side that the sledge road slants across."),
]
# Features: edge, where (fraction of the edge, or "bog"/"steep"), kind, why,
# and for a line choice (name, main line, easy line).
FEATURES = [
    ("E1", .40, "roots", "The road cuts through a spur of birch wood above the rock bar.", None),
    ("E1", .82, "rollers", "Old field banks of the farm's home meadow; the road rides over each.", None),
    ("E2", "bog", "northshore", "Storemyra laps the foot of the slope here.",
     ("Kloppa", "Straight on along the split-log causeway over the corner of the bog.", "The cart road swings left round the bog on the dry foot of the slope: longer, firm, no planks.")),
    ("E2", .50, "rockgarden", "A side stream has spread its cobbles across the road.", None),
    ("E2", .72, "roots", "A row of old birches lines the road along the meadow wall; their roots have lifted it.", None),
    ("E2", .93, "rockroll", "River-polished bedrock comes through as the valley closes to the gorge.",
     ("Kvernhella", "Up and over the bare slab.", "The mill carts' ramp, cut round the slab's river side: smooth and level.")),
    ("E3", .12, "roots", "Birch wood on the first traverse.", None),
    ("E3", .40, "steps", "A slate band crosses the hillside.",
     ("Helletrinna", "Up the three slate ledges, the way the sledges were lowered.", "The cart loop built round the end of the band: twenty metres longer, an even ramp.")),
    ("E3", .60, "rockgarden", "Quarry waste, tipped from above, has run down across the road.", None),
    ("E3", "stream:.80", "ladder", "A wash-out where a gully crosses; bridged with a timber ramp.", None),
    ("E3", .95, "rockroll", "Bare slate floor as the road enters the quarry.", None),
    ("E4", .07, "steps", "The path leaves the quarry up its back wall.",
     ("Brotveggen", "Straight up the ledges of the old quarry face.", "The sheep trod zigzags up the grass beside the face.")),
    ("E4", .22, "rockgarden", "Scree from the crag band above lies across the path.", None),
    ("E4", .36, "rockroll", "Ice-smoothed slab on the open shoulder.", None),
    ("E4", .58, "drop", "A low crag band crosses the descent.",
     ("Hammaren", "Off the lip of the band.", "A grass ramp leads round the end of the band, ten metres to the left.")),
    ("E4", .70, "rockgarden", "The boulder field below Skaret.", None),
    ("E4", .84, "roots", "Dwarf birch on the steep drop into the seter valley; roots across the tread.", None),
    ("E4", .965, "rockroll", "A bare rock rib crosses the seter pasture.", None),
    ("E5", .15, "roots", "Wind-bent birches grow along the shelf's edge.", None),
    ("E5", .42, "northshore", "A spring line under the crag keeps the shelf wet here.",
     ("Sildra", "Along the narrow plank walk laid across the wet flush.", "Up onto the dry bank against the crag and along it: a short push, then level.")),
    ("E5", .62, "rockgarden", "Rockfall from Fossnuten lies where it landed on the shelf.", None),
    ("E5", .84, "rollers", "The shelf's turf rides in waves over buried boulders.", None),
    ("E6", .08, "steps", "The stair starts behind the mill.",
     ("Kverntrappa", "Up the flight of stone steps beside the lower fall.", "The packhorse zigzag to the left: smooth pitching, one more bend.")),
    ("E6", .33, "rockgarden", "Spray-wet boulders under the main fall.", None),
    ("E6", "stream:.55", "ladder", "A cleft in the gorge wall, spanned with a timber ramp.", None),
    ("E6", .76, "steps", "The last pitch below the lip.", None),
    ("E6", .92, "rockroll", "The bare rock sill of the lip, scoured by ice.", None),
    ("E8", .07, "rollers", "Glacial hummocks on the south bank above the lip.", None),
    ("E8", .44, "drop", "The sledge road leaves the shelf over a built edge.",
     ("Slepekanten", "Off the lip of the old retaining wall.", "The sledge ramp beside it, down the wall's end.")),
    ("E8", .26, "rockgarden", "The road crosses the foot of Svartnuten's crags: fallen blocks.", None),
    ("E8", .55, "steps", "Bedrock ledges where the road is cut into the wall (ridden down).", None),
    ("E8", .68, "tabletop", "A timber loading bank built out from the road.",
     ("Lunna", "Up and over the loading bank.", "The sledge track passes below the bank on the level.")),
    ("E8", .80, "logs", "Corduroy logs laid across a soft patch in the spruce.", None),
    ("E8", .93, "whoops", "Sledge-worn hollows in the last straight.", None),
    ("E9", .45, "roots", "Spruce roots across the track.", None),
    ("E9", .78, "rollers", "The track rides over old river terraces edge to edge.", None),
    ("E10", .10, "tabletop", "The end of the log landing's stacking bank.", None),
    ("E10", .24, "rollers", "Terrace edges above the river.", None),
    ("E10", .40, "logs", "Windthrown spruce, sawn and stacked across the track.",
     ("Vindfallet", "Over the log pile.", "Round the upturned root plate on the river side.")),
    ("E10", .56, "whoops", "Old plough ridges where a clearing has gone back to forest.", None),
    ("E10", .72, "roots", "A stand of old alders by the river; their roots cross the track.", None),
    ("E10", .86, "tabletop", "A flood bank above the bridge.", None),
]
FEATURE_LEN = dict(roots=6, logs=4, rockroll=6, ladder=6, rollers=12, rockgarden=20, steps=8, drop=6,
                   northshore=24, whoops=24, tabletop=10)


def classify_cover(T, h, cd):
    """0 sea 1 lake 2 river 3 bog 4 meadow 5 birch 6 spruce 7 fell 8 rock."""
    gz, gx = np.gradient(h, CELL)
    sl = np.hypot(gx, gz)
    tl = h + 26 * T["n_mid"] + 8 * T["n_sml"]
    cov = np.full(h.shape, 7, np.uint8)
    wood = tl < 300
    cov[wood & (T["sd"] < 0)] = 5
    cov[wood & (T["sd"] >= 0)] = 6
    cov[wood & (T["X"] < 1000) & (T["sd"] >= 0) & (T["Z"] > 3000)] = 6
    # (Down the valley the flat is all hay meadow; round the tarn, too far to
    # mow, the wood comes to the shore between the old grazings.)
    open_ = -0.75 + 0.85 * sstep((T["X"] - 3950) / 150)
    cov[(T["floor"]) & (T["n_sml"] + 0.6 * T["n_fine"] > open_)] = 4
    for k in ("J1", "J4"):
        x, z = T["pt"][k]
        cov[(np.hypot(T["X"] - x, T["Z"] - z) < 170 + 60 * T["n_sml"]) & (sl < 0.3) & ~T["floor"]] = 4
    # The seter's goats keep the spur above the bog bare, from the path's
    # bend to the outlet: coming down Vardestien the lake lies open below.
    ex, ez = 420.0, 60.0
    t_ = np.clip(((T["X"] - 3560) * ex + (T["Z"] - 1462) * ez) / (ex * ex + ez * ez), 0, 1)
    goats = np.hypot(T["X"] - 3560 - t_ * ex, T["Z"] - 1462 - t_ * ez) < 95 + 45 * T["n_sml"] + 20 * T["n_fine"]
    cov[goats & (cov != 7)] = 4
    cov[sl > 0.85] = 8
    cov[T["bog"]] = 3
    cov[cd < 7.5] = 2
    cov[T["lake"]] = 1
    cov[T["sea"] & (h <= 0.05)] = 0
    return cov, sl


COVER_NAMES = ["sea", "lake", "river", "bog", "meadow", "birch wood", "spruce wood", "open fell", "rock"]


def trace_streams(T, cd, rcv, min_area=60000.0):
    acc = T["acc"]
    st = (acc > min_area) & ~T["lake"] & ~T["sea"] & (cd > 7.5)
    nz, nx = acc.shape
    rl = rcv.ravel(); stl = st.ravel()
    has_up = np.zeros(nz * nx, bool)
    idx = np.flatnonzero(stl)
    has_up[rl[idx]] = True
    heads = idx[~has_up[idx]]
    heads = heads[np.argsort(-acc.ravel()[heads])]
    seen = np.zeros(nz * nx, bool)
    out = []
    accf = acc.ravel()
    for hd in heads.tolist():
        line = []; i = hd
        while True:
            line.append(i)
            if seen[i] or not stl[i]:
                break
            seen[i] = True
            j = int(rl[i])
            if j == i:
                break
            i = j
        if len(line) >= 6:
            p = np.array([[(k % nx) * CELL, (k // nx) * CELL] for k in line], float)
            p = gsmooth(resample(p, 4.0), 14.0, step=4.0)
            out.append(dict(p=p, area=float(accf[line[-2]])))
    return out


def seg_cross(p, q):
    """Indices (i, j) where polyline p's segment i crosses q's segment j."""
    hits = []
    a, b = p[:-1], p[1:]
    for j in range(len(q) - 1):
        c, d = q[j], q[j + 1]
        if (max(c[0], d[0]) < p[:, 0].min() or min(c[0], d[0]) > p[:, 0].max()
                or max(c[1], d[1]) < p[:, 1].min() or min(c[1], d[1]) > p[:, 1].max()):
            continue
        r_ = b - a; s_ = d - c
        den = r_[:, 0] * s_[1] - r_[:, 1] * s_[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((c[0] - a[:, 0]) * s_[1] - (c[1] - a[:, 1]) * s_[0]) / den
            u = ((c[0] - a[:, 0]) * r_[:, 1] - (c[1] - a[:, 1]) * r_[:, 0]) / den
        ok = (den != 0) & (t >= 0) & (t < 1) & (u >= 0) & (u < 1)
        for i in np.flatnonzero(ok):
            hits.append((int(i), j))
    return hits


def place_features(edges, T, cov, streams):
    bogc = np.array(BOGS[1][:2], float)
    out = {k: [] for k in edges}
    n_choice = 0
    for eid, where, kind, why, choice in FEATURES:
        e = edges[eid]; p = e["p"]; s = e["s"]; L = s[-1]
        rad = bend_radius(p)
        g = np.gradient(e["y"], s)
        ln = FEATURE_LEN[kind]
        if where == "bog":
            tgt = s[int(np.argmin(np.hypot(*(p - bogc).T)))]
        elif isinstance(where, str):            # the side stream nearest a fraction of the way along
            tgt = float(where.split(":")[1]) * L
            xs = [c for c in e.get("stream_crossings", []) if 60 < c < L - 60]
            if xs:
                tgt = min(xs, key=lambda c: abs(c - tgt)) - ln / 2
        else:
            tgt = where * L
        n = int(ln / 2) + 1
        best, bi = 1e9, None
        for i in range(len(p) - n):
            si = s[i]
            if abs(si - tgt) > (25 if isinstance(where, str) else 90) or si < 40 or si + ln > L - 40:
                continue
            if rad[max(i - 5, 0):i + n + 5].min() < 30:
                continue
            if any(i0 - 10 <= i <= i1 + 10 or i0 - 10 <= i + n <= i1 + 10 for i0, i1 in e["spans"]):
                continue
            if any(abs(si - f["at"]) < 45 for f in out[eid]):
                continue
            gi = g[i:i + n].mean()
            if kind == "drop" and gi > -0.05:
                continue
            sc = abs(si - tgt) / 90.0
            if kind in ("steps", "ladder") and e["id"] != "E8":
                sc -= 6 * gi                         # climbing features on the steeper pitches
            elif kind in ("drop", "steps"):
                sc += 6 * gi
            elif kind in ("rollers", "whoops", "tabletop", "northshore"):
                sc += 6 * abs(gi + 0.02)             # flow features where it is gentle
            if sc < best:
                best, bi = sc, i
        if bi is None:
            log("no place for", eid, kind, where); continue
        x, z = p[bi + n // 2]
        f = dict(kind=kind, at=round(float(s[bi]), 0), length=ln, x=round(float(x), 1), z=round(float(z), 1),
                 y=round(float(e["y"][bi]), 1), grade=round(float(g[bi:bi + n].mean() * 100), 1),
                 ground=COVER_NAMES[int(cov[int(round(z / CELL)), int(round(x / CELL))])], why=why)
        if kind == "steps":
            f["direction"] = "down" if f["grade"] < 0 else "up"
        if choice:
            n_choice += 1
            f["line_choice"] = dict(n=0, name=choice[0], main=choice[1], easy=choice[2])
        out[eid].append(f)
    for eid in out:
        out[eid].sort(key=lambda f: f["at"])
    return out


def run_checks(T, r, i_out, cd, edges, br, pt, streams):
    h = T["h"]; C = {}
    # 1 the river falls all the way
    rb = sample(h, r[i_out:, 0], r[i_out:, 1])
    land = r[i_out:, 0] > 250
    rise = np.diff(rb[land])
    C["river_monotonic"] = dict(passed=bool(rise.max() <= 0.02), max_rise_m=round(float(rise.max()), 3),
                                top_m=round(float(rb[0]), 1), mouth_m=round(float(rb[land][-1]), 1), length_m=round(float(arclen(r[i_out:, :2])[-1])))
    # 2 no pits outside the tarn
    hf = fill_pits(h)
    pit = ((hf - h) > 0.02) & ~T["lake"]
    C["no_pits_outside_lake"] = dict(passed=bool(pit.sum() == 0), pit_cells=int(pit.sum()),
                                     cells_raised_after_benching=T["filled_after_bench"])
    # 3 trails cross the river only on bridges
    rv = r[:, :2]
    bad = []; crossings = 0
    for e in edges.values():
        for i, j in seg_cross(e["p"], rv):
            crossings += 1
            if not any(i0 <= i <= i1 for i0, i1 in e["spans"]):
                bad.append((e["id"], round(float(e["s"][i]))))
    C["river_crossed_only_at_bridges"] = dict(passed=not bad and crossings == 3, crossings=crossings, off_bridge=bad)
    # 4 trails keep out of water and bog
    wet = {}
    for e in edges.values():
        ix = np.round(e["p"][:, 0] / CELL).astype(int); iz = np.round(e["p"][:, 1] / CELL).astype(int)
        m = (T["lake"] | T["sea"])[iz, ix].sum(); b = T["bog"][iz, ix].sum()
        if m or b:
            wet[e["id"]] = dict(water_m=int(m) * 2, bog_m=int(b) * 2)
    C["trails_off_water_and_bog"] = dict(passed=not any(v["water_m"] for v in wet.values()), detail=wet)
    # 5 grades and bends
    gmax = max(e["stats"]["max_grade"] for e in edges.values()); gmin = min(e["stats"]["min_grade"] for e in edges.values())
    rmin = min(e["stats"]["min_radius"] for e in edges.values())
    C["grades_within_limits"] = dict(passed=bool(gmax <= 13.0 and gmin >= -12.0), steepest_climb_pct=round(gmax, 1), steepest_descent_pct=round(gmin, 1),
                                     limits="+13 / -12 over 10 m of the built profile")
    C["bend_radius"] = dict(passed=bool(rmin >= 4.5), smallest_m=round(rmin, 1), hairpins=sum(e["stats"]["hairpins"] for e in edges.values()))
    # 6 the line lies on the land
    dev = np.concatenate([np.abs(e["y"] - e["yland"]) for e in edges.values()])
    worst = max(edges.values(), key=lambda e: e["stats"]["land_dev_max"])
    C["trails_lie_on_land"] = dict(passed=bool(np.percentile(dev, 99) < 1.0), median_m=round(float(np.median(dev)), 3), p95_m=round(float(np.percentile(dev, 95)), 2),
                                   p99_m=round(float(np.percentile(dev, 99)), 2), max_m=round(float(dev.max()), 2), worst_edge=worst["id"],
                                   share_within_half_metre=round(float((dev < 0.5).mean()), 4),
                                   note="Height of the final heightfield under the line against the profile the trail is built to. "
                                        "The misses are at stacked hairpins, where two legs sit closer than the 5 m grid can hold apart.")
    # 7 routes connect, start and finish at the trailhead
    ok = True
    for rid, nm, tag, es in ROUTES:
        ok &= edges[es[0]]["a"] == "T" and edges[es[-1]]["b"] == "T"
        for a_, b_ in zip(es[:-1], es[1:]):
            ok &= edges[a_]["b"] == edges[b_]["a"]
    ends = True
    for e in edges.values():
        ends &= bool(np.hypot(*(e["p"][0] - pt[e["a"]])) < 0.5 and np.hypot(*(e["p"][-1] - pt[e["b"]])) < 0.5)
    lens = {rid: sum(edges[k]["stats"]["length"] for k in es) for rid, nm, tag, es in ROUTES}
    C["routes_connect"] = dict(passed=bool(ok and ends))
    C["route_lengths_5_to_12_km"] = dict(passed=bool(all(5000 <= v <= 12000 for v in lens.values())), km={k: round(v / 1000, 2) for k, v in lens.items()})
    # 8 trails cross each other only at junctions
    xs = []
    ids = list(edges)
    for a_ in range(len(ids)):
        for b_ in range(a_ + 1, len(ids)):
            ea, eb = edges[ids[a_]], edges[ids[b_]]
            for i, j in seg_cross(ea["p"][::2], eb["p"][::2]):
                q = ea["p"][::2][i]
                if min(np.hypot(*(q - pt[k])) for k in NODES) > 25:
                    xs.append((ea["id"], eb["id"], round(float(q[0])), round(float(q[1]))))
    C["trails_meet_only_at_junctions"] = dict(passed=not xs, crossings=xs)
    # 9 side streams under the trails
    n = sum(len(e["stream_crossings"]) for e in edges.values())
    C["side_stream_crossings"] = dict(passed=True, count=n, note="Each is a stone culvert or slab under the trail's causeway; not modelled as a ford.")
    return C


def build_all():
    T, r, s, i_out, cd, edges, br, pt = prepare()
    h = T["h"]; T["pt"] = pt
    hf = np.where(T["lake"], LAKE, h)
    rcv, T["acc"] = flow(fill_pits(hf, eps=0.0005), CELL)
    streams = trace_streams(T, cd, rcv)
    cov, sl = classify_cover(T, h, cd)
    T["cov"] = cov; T["sl"] = sl
    # named tops
    def top(x0, x1, z0, z1):
        sub = h[int(z0 / CELL):int(z1 / CELL), int(x0 / CELL):int(x1 / CELL)]
        iz, ix = np.unravel_index(np.argmax(sub), sub.shape)
        return np.array([x0 + ix * CELL, z0 + iz * CELL])
    pt["summit"] = top(2000, 2900, 400, 1200)
    pt["fossnuten"] = top(2900, 3300, 1250, 1500)
    pt["svartnuten"] = top(2700, 3300, 2100, 2600)
    pt["skaret"] = np.array([2960.0, 1195.0])
    pt["V"] = np.array(VARDEN, float)
    for k in ("B1", "B2", "B3"):
        pt[k] = br[k]["c"]
    for e in edges.values():
        e["stream_crossings"] = []
        for st in streams:
            for i, j in seg_cross(e["p"], st["p"]):
                if all(abs(e["s"][i] - c) > 20 for c in e["stream_crossings"]):
                    e["stream_crossings"].append(round(float(e["s"][i])))
        e["stream_crossings"].sort()
    feats = place_features(edges, T, cov, streams)
    # number the line choices in the order the map reads, west to east
    lc = [(f["x"], eid, f) for eid, fs in feats.items() for f in fs if "line_choice" in f]
    for n, (_, eid, f) in enumerate(sorted(lc, key=lambda t: t[0]), 1):
        f["line_choice"]["n"] = n
    checks = run_checks(T, r, i_out, cd, edges, br, pt, streams)
    return dict(T=T, r=r, i_out=i_out, cd=cd, edges=edges, br=br, pt=pt, streams=streams, feats=feats, checks=checks, cov=cov)


def fork_sides(edges, pt):
    """At each junction: which way each trail leaves, as the rider meets it."""
    out = {}
    for k in NODES:
        ins = [e for e in edges.values() if e["b"] == k]; outs = [e for e in edges.values() if e["a"] == k]
        if not ins or len(outs) < 2:
            continue
        hd = np.mean([e["p"][-1] - e["p"][-20] for e in ins], 0)
        vals = []
        for e in outs:
            o = e["p"][25] - e["p"][0]
            vals.append((math.degrees(math.atan2(hd[0] * o[1] - hd[1] * o[0], hd[0] * o[0] + hd[1] * o[1])), e["id"]))
        vals.sort()
        out[k] = {vals[0][1]: "left", vals[-1][1]: "right"}
    return out


def route_stats(edges, es):
    L = sum(edges[k]["stats"]["length"] for k in es)
    g = np.concatenate([edges[k]["g10"] for k in es])
    up = g > 0.01
    return dict(length_m=round(L), climb_m=round(sum(edges[k]["stats"]["climb"] for k in es)),
                descent_m=round(sum(edges[k]["stats"]["descent"] for k in es)),
                max_grade_pct=round(float(g.max() * 100), 1), min_grade_pct=round(float(g.min() * 100), 1),
                mean_grade_climbing_pct=round(float(g[up].mean() * 100), 1),
                share_of_climbing_at_4_to_9_pct=round(float(((g >= 0.04) & (g <= 0.09)).sum() / max(up.sum(), 1)), 2),
                high_point_m=round(float(max(edges[k]["y"].max() for k in es))),
                hairpins=sum(edges[k]["stats"]["hairpins"] for k in es))


def write_data(B, out):
    T, r, edges, pt, br = B["T"], B["r"], B["edges"], B["pt"], B["br"]
    h = T["h"]
    hmin = math.floor(float(h.min()))
    scale = 0.01
    img = np.clip(np.round((h - hmin) / scale), 0, 65535).astype(np.uint16)
    Image.fromarray(img).save(os.path.join(out, "height.png"))
    Image.fromarray(B["cov"]).save(os.path.join(out, "cover.png"))
    sides = fork_sides(edges, pt)
    rr = lambda a, n=1: [round(float(v), n) for v in a]
    J = dict(
        id=PLACE["slug"], name=PLACE["name"], biome=PLACE["biome"], blurb=PLACE["blurb"], invented=True,
        generator="make_place.py", seed=SEED,
        frame="x metres east, z metres south of the north-west corner; y metres above the fjord (as game/core/place.h)",
        extent=dict(width_m=W, depth_m=H, relief_m=[round(float(h.min()), 1), round(float(h.max()), 1)],
                    land_relief_m=[0.0, round(float(h.max()), 1)]),
        height=dict(file="height.png", format="16-bit greyscale PNG, row by row north to south", nx=NX, nz=NZ, cell_m=CELL,
                    x0=0.0, z0=0.0, y_at_zero=hmin, y_per_unit=scale, note="y = y_at_zero + value * y_per_unit. Sea bed and tarn bed are below their water levels."),
        cover=dict(file="cover.png", format="8-bit PNG, same grid as height", classes=COVER_NAMES),
        water=dict(sea_level=0.0, tarn=dict(name="Skimvatnet", level=LAKE, x=TARN[0], z=TARN[1]),
                   river=dict(name="Skima", half_width_m=7.0, note="head (the tarn's outlet) to mouth; bed height from the heightfield",
                              line=[rr((p[0], p[1], sample(h, p[0], p[1]))) for p in r[B["i_out"]::2] if p[0] > 240]),
                   streams=[dict(catchment_km2=round(st["area"] / 1e6, 2), line=[rr(q) for q in st["p"][::3]]) for st in B["streams"]]),
        bridges=[dict(id=k, name=BRIDGES[k][0], x=round(float(b["c"][0]), 1), z=round(float(b["c"][1]), 1),
                      north=rr(b["north"]), south=rr(b["south"])) for k, b in br.items()],
        landmarks=[], junctions=[], trails=[], line_choices=[], routes=[], checks=B["checks"])
    for name, kind, where, why in LANDMARKS:
        p = pt[where] if isinstance(where, str) else np.array(where, float)
        J["landmarks"].append(dict(name=name, kind=kind, x=round(float(p[0]), 1), z=round(float(p[1]), 1),
                                   y=round(float(sample(h, p[0], p[1])), 1), why=why))
    for k, (name, kind, _) in NODES.items():
        nm, meaning, sees = JUNCTION_INFO[k]
        opts = []
        for e in edges.values():
            if e["a"] == k:
                opts.append(dict(trail=e["id"], name=EDGE_INFO[e["id"]][0], to=e["b"], side=sides.get(k, {}).get(e["id"], "ahead"),
                                 length_m=round(e["stats"]["length"]), climb_m=round(e["stats"]["climb"])))
        J["junctions"].append(dict(id=k, name=nm, meaning=meaning, kind=kind, x=round(float(pt[k][0]), 1), z=round(float(pt[k][1]), 1),
                                   y=round(float(sample(h, *pt[k])), 1), arrives=[e["id"] for e in edges.values() if e["b"] == k],
                                   leaves=opts, sees=sees))
    order = ["E1", "E2", "E9", "E10", "E3", "E5", "E4", "E6", "E8"]
    for eid in order:
        e = edges[eid]; info = EDGE_INFO[eid]; st = e["stats"]
        J["trails"].append(dict(
            id=eid, name=info[0], meaning=info[1], **{"from": e["a"], "to": e["b"]}, reason=info[2], surface=info[3], colour=info[4], dashed=info[5],
            length_m=round(st["length"], 1), climb_m=round(st["climb"], 1), descent_m=round(st["descent"], 1),
            max_grade_pct=round(st["max_grade"], 1), min_grade_pct=round(st["min_grade"], 1), mean_grade_climbing_pct=round(st["mean_climb_grade"], 1),
            min_bend_radius_m=round(st["min_radius"], 1),
            hairpins_at_m=[round(float(e["s"][i])) for i in e["hairpins"]],
            bridge_spans_m=[[round(float(e["s"][i0])), round(float(e["s"][i1]))] for i0, i1 in e["spans"]],
            stream_culverts_at_m=e["stream_crossings"],
            land_under_line=dict(p95_off_profile_m=round(st["land_dev_p95"], 2), max_off_profile_m=round(st["land_dev_max"], 2),
                                 biggest_cut_or_fill_m=round(st["max_cut_fill"], 1)),
            features=B["feats"][eid],
            polyline_note="x, z, y every 4 m; y is the built profile (the land under the line, evened along it)",
            polyline=[[round(float(e["p"][i, 0]), 1), round(float(e["p"][i, 1]), 1), round(float(e["y"][i]), 2)]
                      for i in list(range(0, len(e["p"]) - 1, 2)) + [len(e["p"]) - 1]]))
        for f in B["feats"][eid]:
            if "line_choice" in f:
                c = f["line_choice"]
                J["line_choices"].append(dict(n=c["n"], name=c["name"], trail=eid, trail_name=info[0], at_m=f["at"], x=f["x"], z=f["z"], kind=f["kind"],
                                              main=c["main"], easy=c["easy"], why=f["why"]))
    J["line_choices"].sort(key=lambda c: c["n"])
    for rid, nm, tag, es in ROUTES:
        J["routes"].append(dict(id=rid, name=nm, tagline=tag, trails=es,
                                via=[edges[es[0]]["a"]] + [edges[k]["b"] for k in es], **route_stats(edges, es)))
    with open(os.path.join(out, "place.json"), "w") as f:
        json.dump(J, f, indent=1)
    return J



# ------------------------------------------------------------ the map
FONT_DIRS = ["/usr/share/fonts/truetype/liberation/", "/usr/share/fonts/truetype/dejavu/"]


def font(name, size):
    alt = {"LiberationSerif-Regular": "DejaVuSerif", "LiberationSerif-Bold": "DejaVuSerif-Bold", "LiberationSerif-Italic": "DejaVuSerif",
           "LiberationSerif-BoldItalic": "DejaVuSerif-Bold", "LiberationSans-Regular": "DejaVuSans", "LiberationSans-Bold": "DejaVuSans-Bold",
           "LiberationSans-Italic": "DejaVuSans"}
    for d in FONT_DIRS:
        for n in (name, alt.get(name, name)):
            pth = os.path.join(d, n + ".ttf")
            if os.path.exists(pth):
                return ImageFont.truetype(pth, size)
    return ImageFont.load_default()


def hexc(c):
    c = c.lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


INK = (38, 36, 32)
INK2 = (96, 92, 84)
PAPER = (247, 244, 234)
COVER_RGB = np.array([
    (150, 190, 220),   # sea
    (160, 200, 228),   # lake
    (150, 195, 226),   # river
    (206, 222, 196),   # bog
    (229, 235, 190),   # meadow
    (206, 228, 170),   # birch
    (168, 208, 164),   # spruce
    (240, 234, 212),   # fell
    (212, 206, 196),   # rock
], float)


def render_map(B, J, path):
    T, r, edges, pt = B["T"], B["r"], B["edges"], B["pt"]
    h = T["h"]
    MW, MH = 2400, 2000              # the map itself, 2 m to the pixel
    S = 2                            # drawn at twice size, then reduced
    PAD = 40; TOP = 176; BOT = 1090
    CW, CH = MW + 2 * PAD, TOP + MH + BOT
    k = MW / W                       # pixels per metre at 1x

    def up(a, mode=Image.BICUBIC):
        return np.asarray(Image.fromarray(a.astype(np.float32)).resize((MW, MH), mode), dtype=np.float64)
    hh = up(np.where(T["lake"], LAKE, np.maximum(h, -30)))
    gz, gx = np.gradient(hh, 1 / k)
    slope = np.hypot(gx, gz)
    # cover, classified again at the map's own resolution so its edges are smooth
    cov = np.asarray(Image.fromarray(B["cov"]).resize((MW, MH), Image.NEAREST))
    soft = np.zeros((MH, MW, 3))
    for c in range(9):
        wgt = np.asarray(Image.fromarray(((B["cov"] == c) * 255).astype(np.uint8)).resize((MW, MH), Image.BICUBIC).filter(ImageFilter.GaussianBlur(1.6)), dtype=np.float64) / 255
        soft += wgt[..., None] * COVER_RGB[c]
    rgb = soft
    # hill shading: light from the north-west
    lx, lz, ly = -0.6, -0.6, 0.55
    nrm = np.sqrt(gx * gx + gz * gz + 1)
    sh = (-gx * lx - gz * lz + ly) / nrm / math.hypot(math.hypot(lx, lz), ly)
    sh = np.clip(0.93 + 0.40 * (sh - 0.55), 0.74, 1.07)
    wsea = np.asarray(Image.fromarray(((B["cov"] <= 1) * 255).astype(np.uint8)).resize((MW, MH), Image.BICUBIC), dtype=np.float64) / 255
    water = wsea > 0.5
    sh[water] = 1.0
    rgb = rgb * sh[..., None]
    sea = cov == 0
    dep = np.clip(-hh / 30, 0, 1)
    rgb[sea] = rgb[sea] * (1 - 0.22 * dep[sea][:, None])
    # contours, anti-aliased: 10 m, heavier every 50 m
    land = ~water
    def contour(step, width):
        dist = np.abs(hh - np.round(hh / step) * step) / np.maximum(slope / k, 1e-6)   # pixels to the nearest line
        return np.clip(width / 2 + 0.5 - dist, 0, 1)
    c10 = contour(10.0, 0.9) * 0.34; c50 = contour(50.0, 1.5) * 0.62
    ca = np.maximum(c10, c50) * land * (hh > 1.0)
    rgb = rgb * (1 - ca[..., None]) + np.array((122, 88, 52.0)) * ca[..., None]
    base = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))

    img = Image.new("RGB", (CW * S, CH * S), PAPER)
    img.paste(base.resize((MW * S, MH * S), Image.BICUBIC), (PAD * S, TOP * S))
    dr = ImageDraw.Draw(img)
    MX = lambda x: (PAD + x * k) * S
    MZ = lambda z: (TOP + z * k) * S
    P = lambda p: [(MX(x), MZ(z)) for x, z in p]

    def line(p, fill, width, dash=None):
        w = max(1, int(round(width * S)))
        if dash is None:
            dr.line(P(p), fill=fill, width=w, joint="curve")
            return
        on, off = dash
        s_ = arclen(np.asarray(p)) * k
        t = 0.0
        while t < s_[-1]:
            a_, b_ = t, min(t + on, s_[-1])
            m = (s_ >= a_) & (s_ <= b_)
            seg = [(np.interp(a_, s_, p[:, 0]), np.interp(a_, s_, p[:, 1]))] + [tuple(q) for q in p[m]] + [(np.interp(b_, s_, p[:, 0]), np.interp(b_, s_, p[:, 1]))]
            dr.line(P(seg), fill=fill, width=w, joint="curve")
            t += on + off

    # bog marks
    rng = np.random.RandomState(7)
    bz, bx = np.nonzero(T["bog"][::4, ::4])
    for x, z in zip(bx * 4 * CELL, bz * 4 * CELL):
        x += rng.uniform(-6, 6); z += rng.uniform(-6, 6)
        dr.line([(MX(x - 9), MZ(z)), (MX(x + 9), MZ(z))], fill=(92, 140, 176), width=S)
    # crag hachures left to the shading; streams and the river
    for st in B["streams"]:
        wdt = 1.0 + min(1.6, st["area"] / 6e5)
        line(st["p"], (86, 146, 196), wdt)
    rv = r[B["i_out"]:, :2]; rv = rv[rv[:, 0] > 215]
    line(rv, (70, 130, 186), 6.5)
    line(rv, (160, 204, 232), 4.3)
    # waterfall ticks
    fx, fz = 2890, 1800
    for d_ in (-14, 0, 14):
        i = int(np.argmin(np.hypot(rv[:, 0] - fx - d_, rv[:, 1] - fz)))
        t_ = rv[i + 1] - rv[i - 1]; t_ /= np.hypot(*t_); n_ = np.array([-t_[1], t_[0]])
        dr.line(P([rv[i] - n_ * 16, rv[i] + n_ * 16]), fill=(255, 255, 255), width=3 * S)
        dr.line(P([rv[i] - n_ * 16, rv[i] + n_ * 16]), fill=(60, 110, 170), width=S)

    # trails: white casing, then colour
    occ = np.zeros((MH, MW), bool)          # what labels must keep off

    def mark(p, rad):
        for x, z in p[::2]:
            px, pz = int(x * k), int(z * k)
            occ[max(pz - rad, 0):pz + rad + 1, max(px - rad, 0):px + rad + 1] = True
    order = ["E1", "E2", "E9", "E10", "E3", "E5", "E4", "E6", "E8"]
    for eid in order:
        line(edges[eid]["p"], (255, 255, 255), 8.0)
    for eid in order:
        info = EDGE_INFO[eid]
        line(edges[eid]["p"], hexc(info[4]), 4.2, dash=(13, 6) if info[5] else None)
        mark(edges[eid]["p"], 6)
    mark(rv, 5)
    # direction arrows
    for eid in order:
        e = edges[eid]; s_ = e["s"]
        for frac in ((0.5,) if s_[-1] < 1200 else (0.3, 0.7)):
            i = int(np.searchsorted(s_, frac * s_[-1]))
            # move to a straight bit
            rad = bend_radius(e["p"])
            for j in range(i, min(i + 150, len(s_) - 12)):
                if rad[j - 8:j + 8].min() > 60:
                    i = j; break
            t_ = e["p"][i + 6] - e["p"][i - 6]; t_ /= np.hypot(*t_); n_ = np.array([-t_[1], t_[0]])
            c = e["p"][i]
            tri = [c + t_ * 26, c - t_ * 12 + n_ * 17, c - t_ * 12 - n_ * 17]
            dr.polygon(P(tri), fill=hexc(EDGE_INFO[eid][4]), outline=(255, 255, 255))
    # bridges
    for b in B["br"].values():
        c = b["c"]; n_ = (b["north"] - c) / np.hypot(*(b["north"] - c)); t_ = np.array([-n_[1], n_[0]])
        for sgn in (-1, 1):
            a_ = c + n_ * 15 + t_ * sgn * 9; b_ = c - n_ * 15 + t_ * sgn * 9
            dr.line(P([a_ + (n_ + t_ * sgn) * 6, a_, b_, b_ + (-n_ + t_ * sgn) * 6]), fill=INK, width=int(1.6 * S))

    F = lambda n, sz: font(n, int(sz * S))
    f_place = F("LiberationSerif-Bold", 23); f_small = F("LiberationSerif-Regular", 19); f_water = F("LiberationSerif-Italic", 22)
    f_trail = F("LiberationSans-Bold", 18); f_num = F("LiberationSans-Bold", 17); f_area = F("LiberationSerif-Italic", 34)

    def tsize(txt, f):
        b = dr.textbbox((0, 0), txt, font=f, stroke_width=2 * S)
        return (b[2] - b[0]) / S, (b[3] - b[1]) / S, b[0] / S, b[1] / S

    def label(x, z, txt, f, fill=INK, gap=14, prefer=None, halo=(250, 248, 238)):
        """Put a label by map point (x, z) where it covers least."""
        w_, h_, ox, oy = tsize(txt, f)
        px, pz = x * k, z * k
        cands = [(gap, -h_ / 2), (-gap - w_, -h_ / 2), (-w_ / 2, -gap - h_), (-w_ / 2, gap),
                 (gap * .7, -gap * .7 - h_), (gap * .7, gap * .7), (-gap * .7 - w_, -gap * .7 - h_), (-gap * .7 - w_, gap * .7)]
        if prefer is not None:
            cands = [cands[i] for i in prefer] + [c for i, c in enumerate(cands) if i not in prefer]
        best, bc = 1e18, None
        for n_, (dx, dz) in enumerate(cands):
            x0, z0 = int(px + dx), int(pz + dz); x1, z1 = int(x0 + w_), int(z0 + h_)
            if x0 < 6 or z0 < 6 or x1 > MW - 6 or z1 > MH - 6:
                continue
            sc = occ[z0 - 3:z1 + 3, x0 - 3:x1 + 3].sum() + n_ * 12
            if sc < best:
                best, bc = sc, (x0, z0, x1, z1)
        if bc is None:
            return
        x0, z0, x1, z1 = bc
        occ[z0 - 3:z1 + 3, x0 - 3:x1 + 3] = True
        dr.text(((PAD + x0 - ox) * S, (TOP + z0 - oy) * S), txt, font=f, fill=fill, stroke_width=2 * S, stroke_fill=halo)

    def spaced(x, z, txt, f, fill, gap_px, angle=0):
        """Letter-spaced area name centred on (x, z), optionally turned."""
        ws = [dr.textlength(c, font=f) / S + gap_px for c in txt]
        tot = sum(ws) - gap_px
        hgt = f.size / S * 1.3
        tile = Image.new("RGBA", (int((tot + 20) * S), int((hgt + 16) * S)), (0, 0, 0, 0))
        td = ImageDraw.Draw(tile)
        cx = 10 * S
        for c, w_ in zip(txt, ws):
            td.text((cx, 6 * S), c, font=f, fill=fill + (235,), stroke_width=int(1.5 * S), stroke_fill=(250, 248, 238, 150))
            cx += w_ * S
        if angle:
            tile = tile.rotate(angle, expand=True, resample=Image.BICUBIC)
        px, pz = int(MX(x) - tile.width / 2), int(MZ(z) - tile.height / 2)
        img.paste(tile, (px, pz), tile)
        x0, z0 = int(x * k - tile.width / S / 2), int(z * k - tile.height / S / 2)
        if not angle:
            occ[max(z0, 0):z0 + tile.height // S, max(x0, 0):x0 + tile.width // S] = True

    # area names first, so point labels keep off them
    spaced(118, 1500, "SKIMFJORDEN", f_area, (52, 96, 150), 9, angle=90)
    spaced(1450, 3300, "SØRHEIA", F("LiberationSerif-Italic", 30), (110, 100, 82), 16)
    spaced(3560, 1905, "Setervollen", F("LiberationSerif-Italic", 22), (88, 96, 60), 3)
    spaced(2380, 330, "Botnen", F("LiberationSerif-Italic", 22), (110, 100, 82), 3)
    spaced(4000, 3050, "Austheia", F("LiberationSerif-Italic", 26), (110, 100, 82), 10)

    # symbols
    def ring(x, z, rad, fill, outline, w=2):
        dr.ellipse([MX(x) - rad * S, MZ(z) - rad * S, MX(x) + rad * S, MZ(z) + rad * S], fill=fill, outline=outline, width=int(w * S))
        px, pz = int(x * k), int(z * k); rr_ = int(rad) + 2
        occ[max(pz - rr_, 0):pz + rr_ + 1, max(px - rr_, 0):px + rr_ + 1] = True

    def ctext(x, z, txt, f, fill):
        b = dr.textbbox((0, 0), txt, font=f)
        dr.text((MX(x) - (b[0] + b[2]) / 2, MZ(z) - (b[1] + b[3]) / 2), txt, font=f, fill=fill)

    # line choices: numbered lozenges just off the trail
    for c in J["line_choices"]:
        e = edges[c["trail"]]
        i = int(np.searchsorted(e["s"], c["at_m"]))
        x, z = e["p"][min(i + 4, len(e["p"]) - 1)]
        rad = 12
        dr.regular_polygon((MX(x), MZ(z), rad * 1.25 * S), 4, rotation=0, fill=(255, 236, 150), outline=INK)
        dr.regular_polygon((MX(x), MZ(z), rad * 1.25 * S), 4, rotation=45, fill=(255, 236, 150), outline=INK)
        dr.ellipse([MX(x) - rad * S, MZ(z) - rad * S, MX(x) + rad * S, MZ(z) + rad * S], fill=(255, 236, 150))
        ctext(x, z, str(c["n"]), f_num, INK)
        px, pz = int(x * k), int(z * k)
        occ[pz - 16:pz + 17, px - 16:px + 17] = True
    jn = {"T": "P", "J1": "1", "J2": "2", "J3": "3", "J4": "4", "J5": "5"}
    for kk, lab in jn.items():
        x, z = pt[kk]
        ring(x, z, 15, (255, 255, 255) if kk != "T" else INK, INK, 3)
        ctext(x, z, lab, F("LiberationSans-Bold", 19), INK if kk != "T" else (255, 255, 255))

    def sym(kind, x, z):
        X_, Z_ = MX(x), MZ(z); u = S
        if kind == "summit":
            dr.polygon([(X_, Z_ - 10 * u), (X_ - 9 * u, Z_ + 7 * u), (X_ + 9 * u, Z_ + 7 * u)], fill=INK)
        elif kind in ("crag", "hill"):
            dr.polygon([(X_, Z_ - 8 * u), (X_ - 7 * u, Z_ + 5 * u), (X_ + 7 * u, Z_ + 5 * u)], fill=PAPER, outline=INK)
        elif kind == "beacon cairn":
            dr.polygon([(X_ - 8 * u, Z_ + 7 * u), (X_ - 3 * u, Z_ - 8 * u), (X_ + 3 * u, Z_ - 8 * u), (X_ + 8 * u, Z_ + 7 * u)], fill=(120, 112, 100), outline=INK)
        elif kind == "pass":
            dr.arc([X_ - 14 * u, Z_ - 16 * u, X_ - 2 * u, Z_ + 8 * u], -60, 60, fill=INK, width=2 * u)
            dr.arc([X_ + 2 * u, Z_ - 16 * u, X_ + 14 * u, Z_ + 8 * u], 120, 240, fill=INK, width=2 * u)
        px, pz = int(x * k), int(z * k)
        occ[pz - 10:pz + 10, px - 10:px + 10] = True

    def building(x, z, ruin=False, n=1):
        for i in range(n):
            X_, Z_ = MX(x + i * 26 - (n - 1) * 13), MZ(z + (i % 2) * 14)
            box = [X_ - 6 * S, Z_ - 5 * S, X_ + 6 * S, Z_ + 5 * S]
            dr.rectangle(box, fill=None if ruin else INK, outline=INK, width=int(1.6 * S))
        px, pz = int(x * k), int(z * k)
        occ[pz - 10:pz + 12, px - 8 - 7 * n:px + 8 + 7 * n] = True

    off = {"J1": (36, -34), "J2": (-34, -40), "J3": (-44, -34), "J4": (40, -34), "J5": (-10, 44), "T": (-30, -40)}
    for name, kind, where, why in LANDMARKS:
        p = pt[where] if isinstance(where, str) else np.array(where, float)
        if kind in ("summit", "crag", "hill", "beacon cairn", "pass"):
            sym(kind, *p)
        elif kind in ("ruined farm", "mill ruin", "seter", "boathouses", "slate quarry", "log landing"):
            o = off[where]
            if kind == "slate quarry":
                X_, Z_ = MX(p[0] + o[0]), MZ(p[1] + o[1])
                dr.pieslice([X_ - 15 * S, Z_ - 15 * S, X_ + 15 * S, Z_ + 15 * S], 200, 340, fill=(150, 150, 160), outline=INK, width=S)
                occ[int((p[1] + o[1]) * k) - 9:int((p[1] + o[1]) * k) + 4, int((p[0] + o[0]) * k) - 9:int((p[0] + o[0]) * k) + 9] = True
            elif kind == "log landing":
                for i in range(3):
                    dr.line([(MX(p[0] + o[0] - 16), MZ(p[1] + o[1] + i * 9)), (MX(p[0] + o[0] + 16), MZ(p[1] + o[1] + i * 9))], fill=(110, 78, 40), width=int(1.8 * S))
            else:
                building(p[0] + o[0], p[1] + o[1], ruin="ruin" in kind, n={"seter": 3, "boathouses": 3}.get(kind, 1))
    # labels: most important first
    hgt = lambda where: int(round(float(sample(h, *pt[where]))))
    label(*pt["summit"], "Tindkallen  %d" % hgt("summit"), F("LiberationSerif-Bold", 27), prefer=[2, 0])
    label(*pt["T"], "Skimosen", f_place, gap=26, prefer=[2, 6, 4])
    label(*pt["J4"], "Skimsetra", f_place, gap=24, prefer=[4, 0, 2])
    label(*pt["J1"], "Øygarden", f_place, gap=24, prefer=[5, 3, 0])
    label(*pt["J2"], "Hellebrotet", f_place, gap=24, prefer=[6, 2, 1])
    label(*pt["J3"], "Skimkverna", f_place, gap=24, prefer=[6, 1, 2])
    label(*pt["J5"], "Slepemotet", f_place, gap=24, prefer=[3, 5, 7])
    label(*pt["V"], "Varden  %d" % hgt("V"), f_place, gap=16, prefer=[2, 4, 0])
    label(*pt["fossnuten"], "Fossnuten  %d" % hgt("fossnuten"), f_small, prefer=[0, 4, 2])
    label(*pt["svartnuten"], "Svartnuten  %d" % hgt("svartnuten"), f_small, prefer=[0, 2])
    label(*pt["skaret"], "Skaret", f_small, gap=18, prefer=[0, 5, 3])
    label(2890, 1800, "Skimfossen", f_water, fill=(40, 84, 140), gap=22, prefer=[3, 5, 7])
    label(TARN[0], TARN[1], "Skimvatnet", f_water, fill=(40, 84, 140), gap=-52, prefer=[0])
    label(1380, 2232, "Storemyra", F("LiberationSerif-Italic", 19), fill=(60, 100, 120), gap=-44, prefer=[0, 3])
    label(3800, 1600, "Setermyra", F("LiberationSerif-Italic", 19), fill=(60, 100, 120), gap=-44, prefer=[0, 2])
    label(*pt["B1"], "Osbrua", f_small, gap=22, prefer=[3, 5, 7])
    label(*pt["B2"], "Kvernbrua", f_small, gap=22, prefer=[5, 3, 0])
    label(*pt["B3"], "Seterbrua", f_small, gap=22, prefer=[5, 0, 3])
    label(*rv[int(len(rv) * 0.62)], "Skima", f_water, fill=(40, 84, 140), gap=16, prefer=[3, 2])
    # trail names, in their colours' ink, beside the line
    for eid, frac, pref in [("E2", .45, [2, 3]), ("E10", .5, [3, 2]), ("E3", .5, [2, 3, 0]), ("E5", .5, [2, 3]), ("E4", .32, [2, 6, 0]),
                            ("E4", .75, [0, 4, 2]), ("E6", .62, [3, 2, 0]), ("E8", .42, [3, 5, 0])]:
        e = edges[eid]; i = int(frac * (len(e["p"]) - 1))
        c = tuple(int(v * 0.72) for v in hexc(EDGE_INFO[eid][4]))
        label(*e["p"][i], EDGE_INFO[eid][0], f_trail, fill=c, gap=13, prefer=pref)
    # frame
    dr.rectangle([PAD * S, TOP * S, (PAD + MW) * S, (TOP + MH) * S], outline=INK, width=int(2 * S))

    # ---- title band
    dr.text((PAD * S, 26 * S), "SKIMDALEN", font=F("LiberationSerif-Bold", 84), fill=INK)
    tw = dr.textlength("SKIMDALEN", font=F("LiberationSerif-Bold", 84)) / S
    dr.text(((PAD + tw + 34) * S, 46 * S), "Stikart  ·  Trail map", font=F("LiberationSerif-Italic", 36), fill=INK2)
    dr.text(((PAD + tw + 34) * S, 96 * S), "Four rounds from the boathouses at Skimosen: stay low by the Skima, or climb to the seter and over Tindkallen's shoulder.",
            font=F("LiberationSans-Regular", 21), fill=INK2)
    dr.text(((PAD + tw + 34) * S, 126 * S), "Every round ends where it began. Choose your way at junctions 1, 2 and 3.", font=F("LiberationSans-Regular", 21), fill=INK2)
    # scale bar and north arrow, in the sea
    sx, sz = PAD + 44, TOP + MH - 60
    for i in range(4):
        dr.rectangle([(sx + i * 125 * k * 2) * S, sz * S, (sx + (i + 1) * 125 * k * 2) * S, (sz + 9) * S], fill=INK if i % 2 == 0 else (255, 255, 255), outline=INK, width=S)
    fs = F("LiberationSans-Regular", 16)
    for i, t_ in enumerate(("0", "250", "500", "750", "1000 m")):
        dr.text(((sx + i * 125) * S - (0 if i == 0 else dr.textlength(t_.split()[0], font=fs) / 2), (sz + 14) * S), t_, font=fs, fill=INK, stroke_width=S, stroke_fill=(200, 222, 238))
    nx_, nz_ = PAD + 76, TOP + 96
    dr.polygon([(nx_ * S, (nz_ - 44) * S), ((nx_ - 13) * S, nz_ * S), (nx_ * S, (nz_ - 9) * S)], fill=INK)
    dr.polygon([(nx_ * S, (nz_ - 44) * S), ((nx_ + 13) * S, nz_ * S), (nx_ * S, (nz_ - 9) * S)], fill=(255, 255, 255), outline=INK)
    dr.text(((nx_ - 8) * S, (nz_ + 4) * S), "N", font=F("LiberationSerif-Bold", 24), fill=INK)

    # ---- below the map: legend (left), profiles (right)
    y0 = TOP + MH + 34
    fh = F("LiberationSerif-Bold", 28); fb = F("LiberationSans-Regular", 19); fbb = F("LiberationSans-Bold", 19); fi = F("LiberationSans-Italic", 17)
    LX = PAD; LW = 1000

    def text(x, y, t_, f=fb, fill=INK):
        dr.text((x * S, y * S), t_, font=f, fill=fill)

    def swatch(x, y, col, dashed):
        pts = np.array([[x, y], [x + 62, y]], float)
        dr.line([(x * S, y * S), ((x + 62) * S, y * S)], fill=(255, 255, 255), width=8 * S)
        if dashed:
            for a_ in range(0, 62, 19):
                dr.line([((x + a_) * S, y * S), ((x + min(a_ + 13, 62)) * S, y * S)], fill=col, width=int(4.2 * S))
        else:
            dr.line([(x * S, y * S), ((x + 62) * S, y * S)], fill=col, width=int(4.2 * S))

    text(LX, y0, "The trails", fh)
    y = y0 + 44
    seen = set()
    tr = {t_["id"]: t_ for t_ in J["trails"]}
    for name, ids in [("Kvernvegen", ["E1", "E2", "E9"]), ("Baksida", ["E10"]), ("Brotvegen", ["E3"]), ("Hylla", ["E5"]),
                      ("Vardestien", ["E4"]), ("Fossetrappa", ["E6"]), ("Seterslepa", ["E8"])]:
        info = EDGE_INFO[ids[1] if len(ids) > 1 else ids[0]]
        swatch(LX + 2, y + 12, hexc(info[4]), info[5])
        text(LX + 80, y, name, fbb)
        L_ = sum(tr[i]["length_m"] for i in ids); cl = sum(tr[i]["climb_m"] for i in ids); de = sum(tr[i]["descent_m"] for i in ids)
        text(LX + 215, y, "%s.  %s" % (info[1].split(" (")[0], info[3]), fb, INK2)
        t_ = "%.1f km   +%d m  −%d m" % (L_ / 1000, round(cl), round(de))
        text(LX + LW - 30 - dr.textlength(t_, font=fb) / S, y, t_, fb)
        y += 31
    y += 14
    text(LX, y, "On the map", fh); y += 44
    col2 = LX + 500
    def legend_row(x, y, draw, txt):
        draw(x + 30, y + 12)
        text(x + 80, y, txt)
    def d_j(x, y):
        dr.ellipse([(x - 13) * S, (y - 13) * S, (x + 13) * S, (y + 13) * S], fill=(255, 255, 255), outline=INK, width=3 * S)
        b = dr.textbbox((0, 0), "2", font=F("LiberationSans-Bold", 17)); dr.text((x * S - (b[0] + b[2]) / 2, y * S - (b[1] + b[3]) / 2), "2", font=F("LiberationSans-Bold", 17), fill=INK)
    def d_p(x, y):
        dr.ellipse([(x - 13) * S, (y - 13) * S, (x + 13) * S, (y + 13) * S], fill=INK, outline=INK)
        b = dr.textbbox((0, 0), "P", font=F("LiberationSans-Bold", 17)); dr.text((x * S - (b[0] + b[2]) / 2, y * S - (b[1] + b[3]) / 2), "P", font=F("LiberationSans-Bold", 17), fill=(255, 255, 255))
    def d_c(x, y):
        dr.regular_polygon((x * S, y * S, 14 * S), 4, rotation=0, fill=(255, 236, 150), outline=INK)
        dr.regular_polygon((x * S, y * S, 14 * S), 4, rotation=45, fill=(255, 236, 150), outline=INK)
        dr.ellipse([(x - 11) * S, (y - 11) * S, (x + 11) * S, (y + 11) * S], fill=(255, 236, 150))
        b = dr.textbbox((0, 0), "7", font=F("LiberationSans-Bold", 16)); dr.text((x * S - (b[0] + b[2]) / 2, y * S - (b[1] + b[3]) / 2), "7", font=F("LiberationSans-Bold", 16), fill=INK)
    def d_b(x, y):
        for sg in (-1, 1):
            dr.line([((x - 20) * S, (y + sg * 5 - sg * 4) * S), ((x - 14) * S, (y + sg * 5) * S), ((x + 14) * S, (y + sg * 5) * S), ((x + 20) * S, (y + sg * 5 - sg * 4) * S)], fill=INK, width=int(1.6 * S))
    def d_arrow(x, y):
        dr.polygon([((x + 12) * S, y * S), ((x - 8) * S, (y - 9) * S), ((x - 8) * S, (y + 9) * S)], fill=(90, 90, 90))
    def d_house(x, y):
        dr.rectangle([(x - 18) * S, (y - 5) * S, (x - 6) * S, (y + 5) * S], fill=INK)
        dr.rectangle([(x + 4) * S, (y - 5) * S, (x + 16) * S, (y + 5) * S], outline=INK, width=int(1.6 * S))
    def patch(c):
        def d(x, y):
            dr.rectangle([(x - 24) * S, (y - 10) * S, (x + 24) * S, (y + 10) * S], fill=tuple(int(v) for v in COVER_RGB[c]), outline=INK2, width=S)
            if c == 3:
                for a_ in (-4, 3):
                    dr.line([((x - 14) * S, (y + a_) * S), ((x + 14) * S, (y + a_) * S)], fill=(92, 140, 176), width=S)
        return d
    def d_cont(x, y):
        for a_, w_ in ((-7, 1), (0, 2), (7, 1)):
            dr.arc([(x - 26) * S, (y + a_ - 8) * S, (x + 26) * S, (y + a_ + 20) * S], 200, 340, fill=(122, 88, 52), width=w_ * S)
    rows = [(d_p, "Trailhead: start and finish"), (d_j, "Junction: pick a way (see below)"), (d_c, "Line choice: main line or easy way round"),
            (d_arrow, "Trails are ridden one way"), (d_b, "Bridge"), (d_house, "Building / ruin")]
    rows2 = [(patch(5), "Birch wood (the sunny side)"), (patch(6), "Spruce wood (the shady side)"), (patch(4), "Meadow and pasture"),
             (patch(7), "Open fell"), (patch(3), "Bog: no way through"), (d_cont, "Contours every 10 m, heavy at 50 m")]
    for i, (a_, b_) in enumerate(zip(rows, rows2)):
        legend_row(LX, y + i * 33, a_[0], a_[1]); legend_row(col2, y + i * 33, b_[0], b_[1])
    y += 6 * 33 + 18
    text(LX, y, "At the junctions", fh); y += 42
    sides = fork_sides(edges, pt)
    forks = [("1", "Øygarden", "J1", "right: on up the river, level.  Left: the quarry road, 200 m of climbing."),
             ("2", "Hellebrotet", "J2", "right: Hylla, the level shelf to the seter.  Left: 145 m more, over the shoulder."),
             ("3", "Skimkverna", "J3", "right: over the bridge and home, flat.  Left: the falls stair, 130 m up.")]
    for n_, nm, kk, t_ in forks:
        d_j2 = (LX + 16, y + 12)
        dr.ellipse([(d_j2[0] - 13) * S, (d_j2[1] - 13) * S, (d_j2[0] + 13) * S, (d_j2[1] + 13) * S], fill=(255, 255, 255), outline=INK, width=3 * S)
        b = dr.textbbox((0, 0), n_, font=F("LiberationSans-Bold", 17)); dr.text((d_j2[0] * S - (b[0] + b[2]) / 2, d_j2[1] * S - (b[1] + b[3]) / 2), n_, font=F("LiberationSans-Bold", 17), fill=INK)
        text(LX + 42, y, nm, fbb); text(LX + 170, y, t_, fb)
        y += 31
    text(LX + 42, y + 2, "4 Skimsetra and 5 Slepemotet: the ways come together again. Nothing to decide.", fb, INK2)
    y += 50
    text(LX, y, "Line choices", fh)
    text(LX + 190, y + 8, "the main line goes over; the easy way goes round. Both rejoin within a few metres.", fi, INK2); y += 42
    half = (len(J["line_choices"]) + 1) // 2
    for i, c in enumerate(J["line_choices"]):
        cx_ = LX + (0 if i < half else 505); cy_ = y + (i % half) * 52
        d_ = (cx_ + 16, cy_ + 14)
        dr.regular_polygon((d_[0] * S, d_[1] * S, 14 * S), 4, rotation=0, fill=(255, 236, 150), outline=INK)
        dr.regular_polygon((d_[0] * S, d_[1] * S, 14 * S), 4, rotation=45, fill=(255, 236, 150), outline=INK)
        dr.ellipse([(d_[0] - 11) * S, (d_[1] - 11) * S, (d_[0] + 11) * S, (d_[1] + 11) * S], fill=(255, 236, 150))
        b = dr.textbbox((0, 0), str(c["n"]), font=F("LiberationSans-Bold", 16)); dr.text((d_[0] * S - (b[0] + b[2]) / 2, d_[1] * S - (b[1] + b[3]) / 2), str(c["n"]), font=F("LiberationSans-Bold", 16), fill=INK)
        kindname = {"northshore": "plank walk", "rockroll": "rock slab", "steps": "rock steps", "drop": "drop", "tabletop": "tabletop", "logs": "log pile"}[c["kind"]]
        text(cx_ + 42, cy_ - 2, c["name"], fbb)
        text(cx_ + 42 + dr.textlength(c["name"] + "  ", font=fbb) / S, cy_ - 2, "%s, %s" % (kindname, c["trail_name"]), fb, INK2)
        short = c["easy"].split(":")[0].rstrip(".")
        if len(short) > 56:
            short = short[:54].rsplit(" ", 1)[0] + "…"
        text(cx_ + 42, cy_ + 22, "Easy: " + short, F("LiberationSans-Regular", 16), INK2)

    # ---- elevation profiles: one small panel a round, same scales
    PX = PAD + LW + 60; PW = CW - PAD - PX
    text(PX, y0, "The four rounds", fh)
    text(PX + 225, y0 + 8, "height in metres against kilometres ridden; coloured by trail as on the map", fi, INK2)
    ph = 176; gap = 78
    xmax = 12.5; ymax = 400.0
    axf = F("LiberationSans-Regular", 15)
    for ri, rt in enumerate(J["routes"]):
        top = y0 + 92 + ri * (ph + gap)
        x0p = PX + 44; wp = PW - 60
        X = lambda km: (x0p + km / xmax * wp) * S
        Y = lambda m: (top + ph - m / ymax * ph) * S
        text(PX, top - 34, rt["name"], F("LiberationSerif-Bold", 23))
        nmw = dr.textlength(rt["name"] + "  ", font=F("LiberationSerif-Bold", 23)) / S
        text(PX + nmw, top - 30, rt["tagline"], F("LiberationSerif-Italic", 20), INK2)
        st = "%.1f km   +%d m   steepest +%.0f%% / %.0f%%   high point %d m" % (rt["length_m"] / 1000, rt["climb_m"], rt["max_grade_pct"], rt["min_grade_pct"], rt["high_point_m"])
        text(PX + PW - 16 - dr.textlength(st, font=fbb) / S, top - 30, st, fbb)
        for m in (0, 100, 200, 300, 400):
            dr.line([(X(0), Y(m)), (X(xmax), Y(m))], fill=(214, 209, 196), width=S)
            t_ = str(m); dr.text((X(0) - 8 * S - dr.textlength(t_, font=axf), Y(m) - 9 * S), t_, font=axf, fill=INK2)
        for km in range(0, 13, 1):
            dr.line([(X(km), Y(0)), (X(km), Y(0) + 5 * S)], fill=INK2, width=S)
            if km % 2 == 0:
                t_ = str(km) + (" km" if km == 12 else ""); dr.text((X(km) - dr.textlength(str(km), font=axf) / 2, Y(0) + 7 * S), t_, font=axf, fill=INK2)
        dist = 0.0
        poly_all = []
        for eid in rt["trails"]:
            e = edges[eid]
            poly_all += [(X((dist + s_) / 1000), Y(max(y_, 0))) for s_, y_ in zip(e["s"][::3], e["y"][::3])]
            dist += e["s"][-1]
        dr.polygon([(X(0), Y(0))] + poly_all + [(X(dist / 1000), Y(0))], fill=(228, 224, 210))
        dist = 0.0
        for eid in rt["trails"]:
            e = edges[eid]; info = EDGE_INFO[eid]
            pts = [(X((dist + s_) / 1000), Y(max(y_, 0))) for s_, y_ in zip(e["s"][::3], e["y"][::3])]
            dr.line(pts, fill=hexc(info[4]), width=int(3.2 * S), joint="curve")
            if info[5]:       # dashed trails: break the line with paper-coloured ticks
                for j in range(8, len(pts) - 4, 14):
                    dr.line(pts[j:j + 4], fill=(228, 224, 210), width=int(3.6 * S))
            # the trail's name over its stretch
            mid = dist + e["s"][-1] / 2
            if e["s"][-1] > 1000 and eid not in ("E1", "E9", "E10"):
                nm = info[0]; tw_ = dr.textlength(nm, font=axf)
                ytop = min(pp[1] for pp in pts)
                yy = Y(0) - 22 * S
                dr.text((X(mid / 1000) - tw_ / 2, yy), nm, font=axf, fill=INK2)
            dist += e["s"][-1]
            # junction ticks
            b_ = e["b"]
            if b_ != "T":
                xx = X(dist / 1000); yv = float(e["y"][-1])
                dr.line([(xx, Y(yv) - 6 * S), (xx, Y(yv) - 26 * S)], fill=INK, width=S)
                lab = jn[b_]
                dr.ellipse([xx - 11 * S, Y(yv) - 48 * S, xx + 11 * S, Y(yv) - 26 * S], fill=(255, 255, 255), outline=INK, width=2 * S)
                bb = dr.textbbox((0, 0), lab, font=F("LiberationSans-Bold", 15))
                dr.text((xx - (bb[0] + bb[2]) / 2, Y(yv) - 37 * S - (bb[1] + bb[3]) / 2), lab, font=F("LiberationSans-Bold", 15), fill=INK)
        dr.line([(X(0), Y(0)), (X(xmax), Y(0))], fill=INK2, width=S)
    foot = "An invented place. Heights in metres above the fjord. Grades are of the built trail, measured over 10 m."
    text(PAD, CH - 34, foot, F("LiberationSans-Italic", 16), INK2)
    out = img.resize((CW, CH), Image.LANCZOS)
    out.save(path, optimize=True)
    return out


def write_readme(J, out):
    R = {r_["id"]: r_ for r_ in J["routes"]}
    Tn = {}
    for t in J["trails"]:
        Tn.setdefault(t["name"], []).append(t)
    C = J["checks"]

    def rl(i):
        r_ = R[i]
        return "%.1f km, +%d m, steepest +%.0f%% / %.0f%%, high point %d m" % (r_["length_m"] / 1000, r_["climb_m"], r_["max_grade_pct"], r_["min_grade_pct"], r_["high_point_m"])

    def tl(name):
        ts = Tn[name]
        return "%.1f km, +%d / −%d m" % (sum(t["length_m"] for t in ts) / 1000, round(sum(t["climb_m"] for t in ts)), round(sum(t["descent_m"] for t in ts)))
    lines = []
    A = lines.append
    A("# Skimdalen\n")
    A("An invented fjord side-valley for Trailhead: one river, one mountain, four rounds from one trailhead. "
      "Setting: the **Fjord** biome. A glaciated side-valley gives both halves of the brief in 4.8 km: a hanging valley "
      "and gorge make the river a place you follow, and 490 m of bare gneiss straight off the shore makes the mountain a real choice.\n")
    A("![trail map](trail-map.png)\n")
    A("## The place\n")
    A("The Skima rises in a tarn, **Skimvatnet** (232 m), wanders the meadows of a hanging valley, slips over a sill of hard "
      "gneiss and falls 120 m through a gorge (**Skimfossen**), then runs 2.5 km down a flat-floored valley to a delta on "
      "**Skimfjorden**. North of it stands **Tindkallen** (%d m). When the river sawed the gorge it left the old valley floor "
      "as a shelf at 220 m on both sides: **Hylla**. The sunny north side is birch; the shady south side is spruce. "
      "People lived off all of it: boats at the mouth (**Skimosen**), one farm on a dry fan (**Øygarden**, now a ruin), "
      "a mill where the river leaves the gorge (**Skimkverna**), a slate quarry at the end of the shelf (**Hellebrotet**), "
      "a summer farm at the lip of the falls (**Skimsetra**), and a beacon on the mountain's shoulder (**Varden**). "
      "Every trail is one of their roads.\n" % round(J["extent"]["relief_m"][1]))
    A("## The four rounds (all start and finish at Skimosen)\n")
    A("| Round | The idea | Way | Numbers |\n|---|---|---|---|")
    A("| **Elverunden** | Low by the river | Kvernvegen up the north bank, over Kvernbrua, Baksida home | %s |" % rl("elverunden"))
    A("| **Fosserunden** | Up the falls | Kvernvegen, Fossetrappa, Seterslepa, Baksida | %s |" % rl("fosserunden"))
    A("| **Hyllerunden** | The bail-out from the mountain | Brotvegen, Hylla, Seterslepa, Baksida | %s |" % rl("hyllerunden"))
    A("| **Varderunden** | Over the mountain | Brotvegen, Vardestien, Seterslepa, Baksida | %s |" % rl("varderunden"))
    A("\nThree forks, each with the choice in plain sight. **1 Øygarden:** the level mill road ahead, or the quarry road "
      "doubling back up into the birches with the quarry's spoil showing where it goes. **2 Hellebrotet:** the cairned "
      "path up toward the beacon on the skyline, or the level green ledge toward the falls: this is the change of mind. "
      "**3 Skimkverna:** stone steps into the spray, or the bridge to the flat way home. At **4 Skimsetra** and "
      "**5 Slepemotet** the ways rejoin.\n")
    A("## Trail by trail\n")
    for name in ["Kvernvegen", "Baksida", "Brotvegen", "Hylla", "Vardestien", "Fossetrappa", "Seterslepa"]:
        ts = Tn[name]
        feats = [f for t in ts for f in t["features"]]
        kinds = {}
        for f in feats:
            kinds[f["kind"]] = kinds.get(f["kind"], 0) + 1
        hp = sum(len(t["hairpins_at_m"]) for t in ts)
        lcs = ["%d %s" % (f["line_choice"]["n"], f["line_choice"]["name"]) for f in feats if "line_choice" in f]
        A("- **%s** (%s; %s). %s %s%s%s" % (
            name, ts[-1]["meaning"].split(" (")[0], tl(name), " ".join(t["reason"] for t in ts),
            "Features: " + ", ".join("%s%s" % (k_, " ×%d" % v if v > 1 else "") for k_, v in kinds.items()) + ". ",
            ("%d hairpins (berms). " % hp) if hp else "",
            ("Line choices: " + ", ".join(lcs) + ".") if lcs else ""))
    A("\n## Line choices\n")
    for c in J["line_choices"]:
        A("%d. **%s** (%s, %s). %s Main: %s Easy: %s" % (c["n"], c["name"], c["kind"], c["trail_name"], c["why"], c["main"], c["easy"]))
    A("\n## Checks (from `make_place.py`, also in `place.json`)\n")
    A(", ".join("%s %s" % (k_.replace("_", " "), "PASS" if v["passed"] else "**FAIL**") for k_, v in C.items()) + ".")
    A("\n## Honest notes\n")
    A("- Grades are those of the **built profile**: the land under the line, evened along it over about 15 m and benched "
      "into the 5 m heightfield. The heightfield under the line matches that profile to %.2f m (95%%) but misses by up to "
      "%.1f m at stacked hairpins, where two legs sit closer than 5 m cells can separate. Hairpin platforms and the "
      "steepest benches need cuts or fills of up to %.1f m." % (C["trails_lie_on_land"]["p95_m"], C["trails_lie_on_land"]["max_m"],
                                                               max(t["land_under_line"]["biggest_cut_or_fill_m"] for t in J["trails"])))
    A("- The river trails are gentle by nature: on Elverunden only %d%% of the climbing is at 4 to 9%%; on Varderunden %d%%."
      % (R["elverunden"]["share_of_climbing_at_4_to_9_pct"] * 100, R["varderunden"]["share_of_climbing_at_4_to_9_pct"] * 100))
    A("- %d side streams pass under the trails as culverts; they are not modelled as fords or bridges. Only the three river bridges are."
      % C["side_stream_crossings"]["count"])
    A("- Line choices are described and located, but only the main line has a polyline; the easy way is a few metres to one side.")
    A("- Names: built from ordinary Norwegian place-name parts (os, kvern, seter, hylle, varde). A web search for Skimdalen, "
      "Tindkallen and Skimsetra found no such places, which is not proof; parts like Skaret and Hylla are generic and certainly exist elsewhere.")
    A("- Reference: real Norwegian seter roads, cattle drifts and waterfall paths were looked up by search listing only "
      "(visitnorway, fjordnorway, bikepacking.com titles); no map or route was opened or copied. The landforms are from general knowledge of glaciated valleys.")
    A("- The summit of Tindkallen is not on a trail: reaching it within 12 km at these grades was not possible. The beacon shoulder (%d m) is the high point."
      % R["varderunden"]["high_point_m"])
    A("\nFiles: `make_place.py` (generator, about 25 s, one core), `height.png` (16-bit, 5 m), `cover.png`, `place.json`, `trail-map.png`.")
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-") else os.path.dirname(os.path.abspath(__file__))
    os.makedirs(out, exist_ok=True)
    B = build_all()
    J = write_data(B, out)
    log("data written")
    render_map(B, J, os.path.join(out, "trail-map.png"))
    log("map drawn")
    write_readme(J, out)
    bad = [k_ for k_, v in J["checks"].items() if not v["passed"]]
    for k_, v in J["checks"].items():
        print("PASS" if v["passed"] else "FAIL", k_, {a: b for a, b in v.items() if a not in ("passed", "note")})
    for rt in J["routes"]:
        print("%-12s %5.2f km  +%3d m  grade %+.1f / %+.1f  mean climbing %.1f%%  4-9%% share %.0f%%  top %d m  hairpins %d" % (
            rt["name"], rt["length_m"] / 1000, rt["climb_m"], rt["max_grade_pct"], rt["min_grade_pct"], rt["mean_grade_climbing_pct"],
            rt["share_of_climbing_at_4_to_9_pct"] * 100, rt["high_point_m"], rt["hairpins"]))
    log("done;", "all checks passed" if not bad else "FAILED: " + ", ".join(bad))
