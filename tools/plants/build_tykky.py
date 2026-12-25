# build_tykky.py - the Winter stage's crown-snow-loaded spruces ("tykky") and its all but buried young ones, built up as
# the real thing is: a spruce on a fell top gathers rime and snow clump by clump, on every bough, till it is a crooked
# pillar of rounded clumps with the needles dark under their edges. After photographs of Riisitunturi (project file
# winter/reference-photos.jpg, tiles 10-13). They take the place of build_lapland.py's tykky_* and buried_*, lathe-turned
# bodies of eight sides that read as snowmen from the trail:
#   tykkygeo_0     3.6 m: a stout young one, its head nodding
#   tykkygeo_1     4.6 m: bent right over by its load, the top hanging
#   tykkygeo_2     6.8 m: a spire, crooked, narrower than a candle spruce
#   tykkygeo_3     5.2 m: two from one foot, the smaller leaning on the other
#   buriedgeo_0/1  0.9 m, 1.4 m: a mound with a round head or two on it, drifted round, the leader and a few shoots out of it
# How: every clump is an ellipsoid; their smooth union is a distance field, meshed by surface nets, decimated to each
# level's triangles (Blender), each vertex put back on the field and given the field's own normal there, so that a clump
# is round to the light at every level. Snow comes from one tile of the atlas "tykky", 2.5 mm a texel, that repeats:
# each triangle takes it from the side it faces, from the tile's own period on (the margin round it repeats it), so there
# is no strip to stretch round a body. Spruce shoots on cards hang from under the clumps.
#
#     python3 -I tools/plants/build_tykky.py [textures] [models] [check] [previews] [<name>]
#
# (Blender 5.x as the Python module `bpy`, plus numpy and Pillow.) Conventions as build_rforestgeo.py.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402
import build_rforestgeo as rf  # noqa: E402
import build_last as bl  # noqa: E402
import build_lapland as la  # noqa: E402
from build_plants import Canvas, MeshBuilder, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir  # noqa: E402
from build_woodgeo import dirh  # noqa: E402

TEX, MODEL_DIR, SIZE, SS = bp.TEX, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "tykky"
LODS = ("", "_mid", "_far")

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
PERIOD, TILE = 512, 640  # the snow, repeating every PERIOD px, in a square of TILE px from the corner
SNOW_M = 1.28  # metres to a period
HANG = [(0, 640, 341, 1024), (341, 640, 682, 1024), (682, 640, 1024, 1024)]  # shoots hanging from under a clump: their feet at the top
SIDE = (640, 0, 1024, 320)  # a bough end standing out: its foot on the left
TIP = (640, 320, 1024, 640)  # a leader and its top whorl: its foot at the bottom


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def periodic(rng, n, beta, f0, f1=1e9):
    """Noise that repeats every n px: power 1/f^beta between f0 and f1 cycles to it; mean 0, deviation 1."""
    fx, fy = np.fft.rfftfreq(n) * n, np.fft.fftfreq(n) * n
    f = np.hypot(fx[None, :], fy[:, None])
    amp = np.where((f >= f0) & (f <= f1), np.maximum(f, 1) ** (-beta / 2 - 0.5), 0)
    a = np.fft.irfft2(np.fft.rfft2(rng.normal(size=(n, n))) * amp, s=(n, n))
    return ((a - a.mean()) / a.std()).astype(np.float32)


def paint_snow(cv, rng):
    """Rimed snow: soft hollows a hand across, the crust's pits and crumbs over them, a sparkle of coarse grains."""
    n = PERIOD * SS
    big, mid = periodic(rng, n, 2.2, 3, 24), periodic(rng, n, 1.6, 14, 90)
    fine = periodic(rng, n, 0.9, 50, 320)
    crumbs = np.clip(mid + 0.45 * fine - 0.9, 0, 2.5)  # (crumbs of rime fallen and frozen on)
    pits = np.clip(-mid - 0.5 * fine - 1.1, 0, 2.5)
    lit = np.clip(0.6 + 0.12 * big + 0.09 * mid + 0.05 * fine + 0.12 * crumbs - 0.3 * pits, 0, 1)[..., None]
    lo, hi = rgb(212, 216, 224), rgb(245, 246, 248)
    col = lo + (hi - lo) * lit
    hgt = 1.5 * big + 0.95 * mid + 0.3 * fine + 0.9 * crumbs - 1.1 * pits
    rough = np.clip(0.84 + 0.03 * fine - 0.05 * crumbs, 0, 1)
    k = np.arange(TILE * SS) % n
    s, at = np.ix_(k, k), np.s_[0:TILE * SS, 0:TILE * SS]
    cv.rgb[at], cv.hgt[at], cv.rough[at], cv.a[at] = col[s], hgt[s], rough[s], 1.0


def shoot(cv, rng, rect, p, a, ln, snowy, bend=0.0, side=2):
    """A spruce shoot of the year before last: its twig, needles all round it (12 mm, forward), its own side shoots;
    rime along it and snow caught on it."""
    p, n = np.array(p, float), max(3, int(ln / 7))
    pts = [p]
    for i in range(n):
        a += bend / n + rng.normal(0, 0.035)
        q = pts[-1] + _dir(a) * ln / n
        if not la._inside(q, rect, 6):
            break
        pts.append(q)
    if len(pts) < 3:
        return
    n = len(pts) - 1
    if side:
        for i in range(2, n - 1, 3):
            for sg in (-1, 1):
                if rng.random() < 0.75:
                    shoot(cv, rng, rect, pts[i], a + sg * rng.uniform(0.6, 0.95), ln * (1 - i / n) * rng.uniform(0.4, 0.62), snowy, -sg * 0.25, side - 1)
    for i in range(n):
        cv.capsule(pts[i], pts[i + 1], 1.7 * (1 - 0.5 * i / n), 1.7 * (1 - 0.5 * (i + 1) / n), rgb(78, 58, 44), rgb(92, 70, 52), hamp=1.0, rough=0.8)
    for i in range(n):
        d = unit(np.append(pts[i + 1] - pts[i], 0))[:2]
        an = math.atan2(d[0], -d[1])
        for k in range(4):
            q = pts[i] + (pts[i + 1] - pts[i]) * (k + rng.random()) / 4
            for sg in (-1, 1):
                e = q + _dir(an + sg * rng.uniform(0.45, 1.0)) * rng.uniform(7, 11)
                c = bl.needle_col(rng, rng.uniform(0.25, 1.0)) * 1.15
                if rng.random() < 0.16:
                    c = la.FROST[1] * rng.uniform(0.8, 1.0)
                cv.capsule(q, e, 1.05, 0.55, c * 0.85, c * 1.1, hamp=0.9, rough=0.55, shade=0.1, hbase=0.5)
        if rng.random() < snowy:
            r = rng.uniform(3.5, 7.5)
            bl.snow(cv, rng, pts[i] + (0, -r * 0.4), pts[i + 1] + (0, -r * 0.4), r, r * rng.uniform(0.7, 1.1), lit=rng.uniform(0.6, 1.0), hb=3.0)


def build_textures():
    rng = np.random.default_rng(9101)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_snow(cv, rng)
    for k, rect in enumerate(HANG):
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        m = 6
        for i in range(m):  # from along its top, down and a little apart, the middle ones the longest
            x = (i + 0.5) / m
            shoot(cv, rng, rect, (rect[0] + w * (0.16 + 0.68 * x), rect[1] + 8), math.pi - (x - 0.5) * 0.9 + rng.normal(0, 0.12),
                  h * rng.uniform(0.62, 0.95) * (1 - 0.8 * abs(x - 0.5)), (0.12, 0.25, 0.4)[k], bend=(x - 0.5) * 0.5)
        for i in range(7):  # snow where they come out of the clump
            x = rect[0] + w * (0.12 + 0.76 * (i + 0.5) / 7)
            bl.snow(cv, rng, (x - 12, rect[1] + 16), (x + 12, rect[1] + 16), 12, 13, lit=0.6, hb=3.0)
    for a, f in ((1.75, 0.92), (1.35, 0.7), (2.1, 0.66), (1.95, 0.8)):
        h = SIDE[3] - SIDE[1]
        shoot(cv, rng, SIDE, (SIDE[0] + 8, SIDE[1] + h * 0.34 + rng.normal(0, 8)), a, (SIDE[2] - SIDE[0]) * f, 0.5, bend=0.35)
    foot = np.array([(TIP[0] + TIP[2]) / 2, TIP[3] - 6.0])
    for a, f in ((-1.0, 0.55), (0.95, 0.6), (-0.6, 0.42), (0.5, 0.46), (0.03, 0.93)):
        shoot(cv, rng, TIP, foot - (0, 70 * abs(a)), a, (TIP[3] - TIP[1]) * f, 0.35, bend=-0.4 * a, side=1 if a == 0.03 else 2)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# the field: clumps of snow
# ----------------------------------------------------------------------------------------------
class Field:
    """The smooth union of ellipsoids (centre, half sizes, turn about up), in metres, and a mound on the ground."""

    def __init__(self):
        self.c, self.r, self.a, self.k = [], [], [], 0.042

    def add(self, c, r, a=0.0):
        self.c.append(np.asarray(c, float)), self.r.append(np.asarray(r, float)), self.a.append(a)

    def __call__(self, P):
        C, R, A = np.array(self.c), np.array(self.r), np.array(self.a)
        out = np.empty(len(P))
        ca, sa = np.cos(A), np.sin(A)
        for s in range(0, len(P), 20000):
            d = P[s:s + 20000, None, :] - C[None]
            x = d[..., 0] * ca + d[..., 2] * sa
            z = -d[..., 0] * sa + d[..., 2] * ca
            q = np.stack([x, d[..., 1], z], -1) / R
            l0 = np.linalg.norm(q, axis=-1)
            l1 = np.linalg.norm(q / R, axis=-1)
            e = l0 * (l0 - 1) / np.maximum(l1, 1e-9)
            m = e.min(1, keepdims=True)
            out[s:s + 20000] = m[:, 0] - self.k * np.log(np.exp(-np.minimum((e - m) / self.k, 40)).sum(1))
        return out

    def grad(self, P, h):
        g = np.stack([self(P + h * e) - self(P - h * e) for e in np.eye(3)], -1)
        return g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)


def surface_nets(f, lo, hi, h):
    """The field's zero surface over the box as quads (vertices, faces): one vertex to a cell it passes through."""
    n = np.ceil((hi - lo) / h).astype(int) + 1
    ax = [lo[i] + h * np.arange(n[i]) for i in range(3)]
    G = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    V = f(G.reshape(-1, 3)).reshape(n)
    inside = V < 0
    acc, cnt = np.zeros((*(n - 1), 3)), np.zeros(n - 1)
    for o in range(3):  # each grid edge the surface crosses, given to the four cells round it
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[o], b[o] = slice(0, -1), slice(1, None)
        va, vb = V[tuple(a)], V[tuple(b)]
        cross = inside[tuple(a)] != inside[tuple(b)]
        idx = np.argwhere(cross)
        t = va[cross] / (va[cross] - vb[cross])
        p = lo + h * (idx + t[:, None] * np.eye(3)[o])
        u, w = (o + 1) % 3, (o + 2) % 3
        for du in (0, 1):
            for dw in (0, 1):
                c = idx.copy()
                c[:, u] -= du
                c[:, w] -= dw
                ok = ((c >= 0) & (c < n - 1)).all(1)
                np.add.at(acc, tuple(c[ok].T), p[ok])
                np.add.at(cnt, tuple(c[ok].T), 1)
    has = cnt > 0
    ids = np.full(n - 1, -1)
    ids[has] = np.arange(has.sum())
    verts = acc[has] / cnt[has][:, None]
    faces = []
    for o in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[o], b[o] = slice(0, -1), slice(1, None)
        idx = np.argwhere(inside[tuple(a)] != inside[tuple(b)])
        u, w = (o + 1) % 3, (o + 2) % 3
        idx = idx[(idx[:, u] > 0) & (idx[:, w] > 0) & (idx[:, u] < n[u] - 1) & (idx[:, w] < n[w] - 1)]
        eu, ew = np.eye(3, dtype=int)[u], np.eye(3, dtype=int)[w]
        q = [ids[tuple((idx - x).T)] for x in (0 * eu, eu, eu + ew, ew)]
        flip = ~inside[tuple(idx.T)]
        Q = np.stack(q, 1)
        Q[flip] = Q[flip][:, ::-1]
        faces.append(Q)
    return verts, np.concatenate(faces)


def decimate(V, F, tris):
    import bpy
    bp.reset_scene()
    me = bpy.data.meshes.new("s")
    me.from_pydata(V.tolist(), [], F.tolist())
    ob = bpy.data.objects.new("s", me)
    bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.objects.active = ob
    m = ob.modifiers.new("t", "TRIANGULATE")
    d = ob.modifiers.new("d", "DECIMATE")
    d.ratio = min(1.0, tris / (2.0 * len(F)))
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    ev.calc_loop_triangles()
    return np.array([v.co[:] for v in ev.vertices]), np.array([t.vertices[:] for t in ev.loop_triangles])


def skin(mb, f, V, F, eps, texel):
    """The decimated mesh in snow: vertices back on the field, its normals, the tile from the side each triangle faces."""
    V = V.copy()
    for _ in range(3):
        g = f.grad(V, eps)
        V -= g * np.clip(f(V), -0.06, 0.06)[:, None]
    V[:, 1] = np.maximum(V[:, 1], 0)
    N = f.grad(V, eps)
    base = len(mb.verts)
    for p in V:
        mb.vert(p)
    scale = PERIOD / SNOW_M * texel  # px a metre
    seen = set()
    for t in F:
        if tuple(sorted(t)) in seen:
            continue
        seen.add(tuple(sorted(t)))
        p = V[t]
        g = np.cross(p[1] - p[0], p[2] - p[0])
        if np.linalg.norm(g) < 1e-9 or p[:, 1].max() < 1e-3:
            continue
        if np.dot(g, N[t].sum(0)) < 0:
            t, p, g = t[::-1], p[::-1], -g
        o = int(np.argmax(np.abs(g)))
        uv = np.stack([p[:, 2], -p[:, 1]] if o == 0 else [p[:, 0], p[:, 2]] if o == 1 else [p[:, 0], -p[:, 1]], -1) * scale
        span = np.ptp(uv, axis=0).max()
        room = TILE - PERIOD - 6
        if span > room:  # (too big for the margin: the tile a little larger on it)
            uv = uv * room / span
        uv = uv - np.floor(uv.min(0) / PERIOD) * PERIOD + 3
        mb.tri([base + int(i) for i in t], (uv / SIZE).tolist(), N[t])


# ----------------------------------------------------------------------------------------------
# the trees
# ----------------------------------------------------------------------------------------------
def trunk(rng, H, lean, bow, hook=0.0, n=40):
    """Where the stem runs, foot to top: crooked; `hook`: bent over by so many degrees by its top."""
    p, pts = np.zeros(3), [np.zeros(3)]
    a, b = rng.uniform(0, 6.28, 2)
    for i in range(n):
        t = (i + 0.5) / n
        th = lean + bow * math.sin(5 * t + a) + math.radians(hook) * smoothstep(0.42, 0.95, t) ** 1.1
        d = np.array([math.sin(th), math.cos(th), bow * 0.9 * math.sin(4 * t + b)])
        p = p + unit(d) * H / n
        pts.append(p)
    return np.array(pts)


def tykky(seed, H, R, lean=0.03, bow=0.09, hook=0.0, head=1.0, at=(0, 0, 0), f=None):
    """Clumps up a stem: rings of them out along the boughs, larger low down, each hanging a little over the one below;
    between, a slimmer pillar of rime; a round head on the top; drifted snow at the foot. Also where shoots hang out."""
    rng = np.random.default_rng(seed)
    f = f or Field()
    pts = trunk(rng, H, lean, bow, hook) + np.asarray(at, float)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
    L /= L[-1]
    on = lambda t: np.array([np.interp(t, L, pts[:, i]) for i in range(3)])
    ph = rng.uniform(0, 6.28, 2)
    env = lambda t: R * (1.0 - 0.66 * t ** 1.15) * (1 + 0.16 * math.sin(9 * t * H / 5 + ph[0]) + 0.1 * math.sin(17 * t * H / 5 + ph[1]))
    for t in np.arange(0.0, 0.97, 0.16 / H):  # the pillar
        r = env(t) * 0.55
        f.add(on(t), (r, max(0.2, r * 0.9), r))
    hang = []
    y, az = 0.1, rng.uniform(0, 6.28)
    while y < H * 0.95:
        t = y / H
        e = env(t)
        m = max(3, int(round(2 * math.pi * e / 0.56)))
        az += rng.uniform(0.3, 1.2)
        for j in range(m):
            if rng.random() < 0.2:  # (one has let go: the needles bare)
                o = dirh(az + 6.283 * j / m)
                hang += [(on(t) + o * e * 0.62 + UP * 0.12, o, 0.55), (on(t) + o * e * 0.55 - UP * 0.1, o, 0.5)]
                continue
            o = dirh(az + 6.283 * j / m + rng.normal(0, 0.2))
            s = rng.uniform(0.6, 1.35) * (0.13 + 0.17 * e)
            c = on(t) + o * (e - s * 0.45) * rng.uniform(0.8, 1.22) + UP * rng.normal(0, 0.07)
            f.add(c, (s * rng.uniform(1.0, 1.4), s * rng.uniform(0.75, 1.0), s * rng.uniform(0.85, 1.1)), rng.uniform(0, 3.14))
            f.add(c - UP * s * 0.75 + o * s * 0.12, (s * 0.72, s * 0.6, s * 0.72))  # (its load slumping)
            hang.append((c - UP * s * 0.75 + o * s * 0.3, o, s * 2.6))
        y += rng.uniform(0.3, 0.44) * (0.8 + 0.5 * e)
    top = on(1.0)
    s = R * 0.36 * head
    f.add(top, (s * 1.1, s, s), 0.4)
    for k in range(4):  # (the head is clumps too)
        o = dirh(ph[0] + 1.7 * k)
        f.add(on(0.985 - 0.02 * k) + o * s * 0.5, (s * 0.62, s * 0.5, s * 0.55), k)
    f.add(on(0.95) + dirh(ph[0]) * s * 0.4, (s * 0.9, s * 0.8, s * 0.9))
    for k in range(7):  # the drift it stands in
        o = dirh(ph[1] + k * 0.9)
        f.add(np.asarray(at) + o * R * rng.uniform(0.5, 0.95) - UP * 0.1, (R * rng.uniform(0.5, 0.75), rng.uniform(0.2, 0.42), R * rng.uniform(0.45, 0.6)), rng.uniform(0, 3.14))
    return f, hang


def buried(seed, H, R, heads):
    """A young spruce all but under: a wind-smoothed mound, a head or two on it, drifts run out round its foot and
    a long one down the wind, so it rises out of the snow and doesn't stand on it."""
    rng = np.random.default_rng(seed)
    f = Field()
    f.k = 0.09
    a = rng.uniform(0, 6.28)
    f.add((0, 0, 0), (R * 1.05, H * 0.44, R * 0.74), a)
    f.add(dirh(-a + 0.9) * R * 0.45, (R * 0.55, H * 0.4, R * 0.5), a)
    f.add(dirh(-a) * -R * 0.25, (R * 0.7, H * 0.26, R * 0.62), a)
    for k in range(7):
        o = dirh(a + 0.9 * k)
        f.add(o * R * rng.uniform(0.75, 1.15) - UP * 0.04, (R * rng.uniform(0.55, 0.8), H * rng.uniform(0.12, 0.24), R * rng.uniform(0.5, 0.7)), rng.uniform(0, 3.14))
    for k in range(3):  # (the lee's tail)
        f.add(dirh(-a) * R * (0.9 + 0.45 * k), (R * 0.7, H * (0.3 - 0.09 * k), R * 0.42), a)
    hang, tips = [], []
    for k in range(heads):
        o = dirh(a + 2.3 * k) * R * (0.22 + 0.3 * (k > 0))
        h = H * (0.8 if k == 0 else rng.uniform(0.5, 0.62))
        r = R * (0.38 if k == 0 else 0.3)
        for q in (0.35, 0.55, 0.75, 0.95):
            c = o + UP * h * q + dirh(a + 1) * R * 0.5 * q ** 3 + dirh(rng.uniform(0, 6.28)) * r * 0.13
            s = r * (1.3 - 0.55 * q) * rng.uniform(0.9, 1.1)
            f.add(c, (s, s * 0.8, s * 0.92), rng.uniform(0, 3.14))
            for j in range(3):
                d = dirh(a + 2.1 * j + 4 * q)
                f.add(c + d * s * 0.72 - UP * s * 0.3, (s * 0.42, s * 0.36, s * 0.42))
                hang.append((c + d * s * 0.95 - UP * s * 0.45, d, s * 1.0))
        tips.append((c + UP * r * 0.35, h))
    # Shoots break out all over the upper half: each out along its own way to where the snow ends.
    for _ in range(90):
        d = dirh(rng.uniform(0, 6.28))
        o = dirh(a + 2.3 * int(rng.integers(heads))) * R * 0.25 + UP * H * rng.uniform(0.3, 0.75)
        hang.append((o, d, R * 0.42))
    out = []
    for p, d, s in hang:
        q = np.linspace(0, 2.2 * R, 60)[:, None]
        way = f(p + q * d)
        k = int(np.argmax(way > -0.03))
        if way[k] > -0.03 and k:
            out.append((p + q[k] * d, d, s))
    f.tips = tips
    return f, out


def two(seed, H, R):
    f, h0 = tykky(seed, H, R, lean=-0.04)
    f, h1 = tykky(seed + 1, H * 0.62, R * 0.8, lean=0.1, at=(R * 1.25, 0, R * 0.35), f=f)
    return f, h0 + h1


KINDS = {
    "tykkygeo_0": (lambda: tykky(9201, 3.5, 0.62, head=1.35, bow=0.14, hook=35), 120),
    "tykkygeo_1": (lambda: tykky(9212, 5.9, 0.66, hook=165, head=1.6, lean=-0.05), 150),
    "tykkygeo_2": (lambda: tykky(9223, 6.6, 0.84, bow=0.11, head=1.0), 190),
    "tykkygeo_3": (lambda: two(9234, 5.1, 0.66), 190),
    "buriedgeo_0": (lambda: buried(9301, 0.95, 0.72, 1), 26),
    "buriedgeo_1": (lambda: buried(9312, 1.45, 1.0, 3), 40),
}


def budget(name, lod):
    tree = name.startswith("tykky")
    return {"": (1400, 3000), "_mid": (250, 900 if tree else 500), "_far": (40, 220 if tree else 80)}[lod]


_FULL, _FIELD = {}, {}


def field(name, lod):
    """The clumps, where shoots hang, and the surface: the further off, the more the clumps run together."""
    if (name, lod) not in _FIELD:
        f, hang = KINDS[name][0]()
        tree = name.startswith("tykky")
        f.k *= {"": 1.0, "_mid": 1.25, "_far": 1.5}[lod]
        C, R = np.array(f.c), np.array(f.r).max(1, keepdims=True)
        lo, hi = (C - R).min(0) - 0.1, (C + R).max(0) + 0.1
        lo[1] = -0.12
        V, F = surface_nets(f, lo, hi, {"": 0.05, "_mid": 0.065, "_far": 0.13}[lod] * (1.0 if tree else 0.6))
        _FIELD[name, lod] = f, hang, V, F
    return _FIELD[name, lod]


def card(mb, foot, out, w, h, rect, along, sink):
    """A card of shoots standing in the plane of `out` and `along`, its foot sunk in the snow."""
    x0, y0, x1, y1 = rect[0] + 2, rect[1] + 2, rect[2] - 2, rect[3] - 2
    a = foot - out * sink
    P = [a - along * w / 2, a + along * w / 2, a + along * w / 2 + out * h, a - along * w / 2 + out * h]
    if rect in HANG:
        uv = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    elif rect == SIDE:
        uv = [(x0, y1), (x0, y0), (x1, y0), (x1, y1)]
    else:
        uv = [(x0, y1), (x1, y1), (x1, y0), (x0, y0)]
    n = unit(np.cross(along, out))
    if n[1] < 0:
        n = -n
    N = [unit(n * 0.4 + UP * 0.55 + unit(np.array([q[0], 0, q[2]]) + 1e-6) * 0.5) for q in P]
    mb.quad(P, [(u / SIZE, v / SIZE) for u, v in uv], N)


def emit(name, lod):
    f, hang, V, F = field(name, lod)
    tree = name.startswith("tykky")
    rng = np.random.default_rng(KINDS[name][1] + 9400)
    ncard = KINDS[name][1]
    step, wk = {"": (1, 1.0), "_mid": (3, 1.55), "_far": (7, 2.0)}[lod]
    sel = [hang[i] for i in rng.permutation(len(hang))[:ncard]]
    tips = getattr(f, "tips", [])
    ncards = len(sel[::step]) + (len(sel[::6]) if lod == "" else 0) + len(tips) * (2 if lod != "_far" else 1)
    want = {"": 2960, "_mid": 860 if tree else 480, "_far": 205 if tree else 76}[lod]
    mb = MeshBuilder()
    v, t = decimate(V, F, want - 2 * ncards)
    skin(mb, f, v, t, {"": 0.03, "_mid": 0.05, "_far": 0.09}[lod], {"": 1.0, "_mid": 0.7, "_far": 0.35}[lod])
    for i, (p, o, s) in enumerate(sel[::step]):
        s = float(np.clip(s, 0.28, 0.62)) * wk ** 0.7
        p = p + o * {"": 0.0, "_mid": 0.05, "_far": 0.08}[lod]
        along = unit(np.cross(o, UP)) * (1 if rng.random() < 0.5 else -1)
        d = unit(-UP + o * rng.uniform(0.1, 0.5)) if tree else unit(UP * rng.uniform(0.1, 0.8) + o)  # (up out of a mound)
        card(mb, p, d, s * 1.0 * wk ** 0.3, s, HANG[int(rng.choice(3, p=(0.35, 0.4, 0.25)))], unit(along + o * rng.normal(0, 0.25)), s * 0.12)
        if lod == "" and i % 6 == 0:
            card(mb, p + UP * 0.05, unit(o - UP * 0.25), s * 0.8, s * 1.0, SIDE, unit(UP + o * 0.2), s * 0.3)
    for p, h in tips:
        s = 0.34 * h
        a = rng.uniform(0, 3.14)
        for k in range(1 if lod == "_far" else 2):
            card(mb, p, UP, s * 1.1, s, TIP, dirh(a + 1.57 * k), s * 0.12)
    used = sorted({i for t in mb.tris for i in t})  # (a triangle left out can leave a corner behind)
    new = {i: k for k, i in enumerate(used)}
    mb.verts, mb.tris = [mb.verts[i] for i in used], [tuple(new[i] for i in t) for t in mb.tris]
    lo = min(q[1] for q in mb.verts)
    if lo < 0:
        mb.verts = [(x, max(y, 0.0), z) for x, y, z in mb.verts]
    return mb


def build(name, lod=""):
    if name not in _FULL:
        _FULL[name] = rf._box(emit(name, ""))
    mb = emit(name, lod)
    if lod:
        lo, hi = rf._box(mb)
        flo, fhi = _FULL[name]
        k = (fhi - flo) / np.maximum(hi - lo, 1e-9)
        assert 0.7 < k.min() and k.max() < 1.4, (name + lod, k)
        mb.verts = [tuple(float(c) for c in (np.array(v) - lo) * k + flo) for v in mb.verts]
    return mb


ATLASES = {ATLAS: build_textures}
PLANTS = {name + lod: (ATLAS, (lambda name=name, lod=lod: build(name, lod)), budget(name, lod)[1]) for name in KINDS for lod in LODS}


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in KINDS:
        box = {}
        for lod in LODS:
            j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + lod + ".glb"))
            pr = j["meshes"][0]["primitives"][0]
            tris, acc = j["accessors"][pr["indices"]]["count"] // 3, j["accessors"][pr["attributes"]["POSITION"]]
            box[lod] = np.array(acc["min"] + acc["max"])
            lo, hi = budget(name, lod)
            if not lo <= tris <= hi or np.abs(box[lod] - box[""]).max() > 2e-3:
                ok = False
                print("   FAIL: %s%s: %d triangles (%d..%d), box %s" % (name, lod, tris, lo, hi, box[lod].round(3).tolist()))
        print("%-16s %.2f x %.2f x %.2f m" % (name, *(box[""][3:] - box[""][:3])))
    return ok


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS or a in KINDS]
    what = {a for a in args if a not in names} or {"textures", "models", "check", "previews"}
    sel = lambda n: not names or n in names or any(n == k + lod for k in names for lod in LODS)
    if "textures" in what:
        build_textures()
    if "models" in what:
        for name, (atlas, fn, _) in PLANTS.items():
            if sel(name):
                mb = fn()
                lod = "_" + name.rsplit("_", 1)[1] if name.endswith(("_mid", "_far")) else ""
                lo, hi = budget(name, lod)
                print(name, len(mb.tris))
                assert lo <= len(mb.tris) <= hi, (name, len(mb.tris), "outside the triangle budget %d..%d" % (lo, hi))
                bp.export_model(name, atlas, mb)
    if "check" in what and not check():
        sys.exit(1)
    if "previews" in what:
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        try:
            for name in PLANTS:
                if sel(name) and (names or not name.endswith(("_mid", "_far"))):
                    wg.render_one(name, az=-58, el=6)
        finally:
            bu.PLANTS = saved


if __name__ == "__main__":
    main()
