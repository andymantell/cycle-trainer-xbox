# build_rforestbig.py - the big-leaved herbs that make a rainforest trail's edge a green wall (Costa Rica), as real
# geometry, for where the rider brushes past them (1 to 10 m). They replace, wherever they stand by the trail, the
# heliconia_* and bigleaf_0 cards of build_rainforest.py: flat blades of two or four triangles whose painted veins
# were 2 to 4 mm a texel. After photographs (iNaturalist: Heliconia latispatha, H. pogonantha, Xanthosoma):
#   heliconiageo_0     Heliconia latispatha: a clump, 2 m, of slim leaning shoots; two to four leaves to each in two
#                      ranks, a stalk and then a paddle of a blade 0.8 - 1.2 m long, arching over, its edges waving,
#                      many slit along their veins by the wind; orange boat-shaped bracts standing up between them.
#   heliconiageo_1     H. pogonantha: taller, 2.7 m, the shoots brown-purple below; a red flower head hanging out of
#                      it, bracts either side of a twisting stem.
#   earleafgeo_0       Xanthosoma: an elephant ear, 1.25 m: long thick stalks from one foot, on each an arrow-headed
#                      blade 0.45 - 0.65 m long that hangs from its stalk's end, its edges waved, its veins sunk.
# Each in three levels of detail with one origin and one bounding box (see build_rforestgeo.py, whose tools these are).
# One atlas, "rforestbig": five leaves large in it (about 1.5 mm a texel at life size), stalks, bracts, a dead leaf.
#
#     python3 -I tools/plants/build_rforestbig.py [textures] [models] [check] [previews] [lineup] [<name>]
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
from build_plants import Canvas, MeshBuilder, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, finish_plant  # noqa: E402
from build_woodgeo import blade, cubic, cuv, dirh, fill, gauss, gtube, mid_of, spindle, strip  # noqa: E402
from build_woodfloor2 import mx  # noqa: E402
from build_alpinegeo import nz  # noqa: E402
from build_moorgeo import stem_skin  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "rforestbig"
LODS = ("", "_mid", "_far")
NEAR = {"heliconiageo": (1500, 3000), "earleafgeo": (1000, 3000)}


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
HE_LEAF = [(0, 0, 256, 768), (256, 0, 512, 768), (512, 0, 768, 768)]  # whole; slit here and there; in ribbons (foot at the bottom)
EA_LEAF = [(768, 0, 1024, 384), (768, 384, 1024, 768)]  # the elephant ear's (its stalk joins it EA_S of the way up)
HE_STEM = [(0, 768, 48, 1024), (48, 768, 96, 1024)]  # a shoot: green; brown-purple below
HE_STALK = (96, 768, 128, 1024)  # a leaf's own stalk, channelled
EA_STALK = (128, 768, 176, 1024)  # the elephant ear's, with its pale bloom
HE_BRACT = [(176, 768, 256, 1024), (256, 768, 336, 1024)]  # a bract opened flat: orange; red, its keel yellow
HE_AXIS = [(336, 768, 368, 1024), (368, 768, 400, 1024)]  # the stem the bracts are on: orange; red
HE_DEAD = (400, 768, 528, 1024)  # an old leaf hanging dry
EA_S = 0.24


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def paddle_outline(W=0.47):
    """A heliconia's blade: parallel-sided for most of its length, rounded at its foot, drawn to a short point."""
    def fn(u, v):
        t = np.clip(v, 0, 1)
        wd = W * np.clip(np.sin(math.pi * np.clip(t, 0, 1) ** 0.86), 0, 1) ** 0.42 * np.clip((1 - t) / 0.12, 0, 1) ** 0.3
        return (np.abs(u - 0.5) < np.maximum(wd, 0.012)).astype(np.float32), wd
    return fn


def paint_paddle(cv, rng, rect, lo, hi, rib, slits, deep, dry):
    """A heliconia's leaf: a stout pale midrib, sunk; from it fine veins side by side, square out and bending forward
    towards the edge, every sixth or so stronger; `slits`: torn along them from the edge in, `deep` of the way at the
    most; its margin dried brown in places (`dry`), more beside a tear."""
    out = paddle_outline()
    n1, n2, n3, n4 = nz(rng, rect, 3.4, 1.5), nz(rng, rect, 2.4, 5.0), nz(rng, rect, 1.0, 24.0), nz(rng, rect, 3.2, 2.5)
    NV = 74
    at = [(rng.uniform(0.1, 0.93) * NV, 1 if rng.random() < 0.5 else -1, 1 - deep * rng.uniform(0.35, 1.0), rng.uniform(0.25, 1.0)) for _ in range(slits)]

    def leaf(u, v):
        x = u - 0.5
        a, wd = out(u, v)
        xr = np.abs(x) / np.maximum(wd, 0.02)
        ph = v * NV - 5.5 * xr ** 2.2 - 1.2 * xr  # (which vein, counted up the leaf)
        fine = np.cos(2 * math.pi * ph)
        sg = np.where(x > 0, 1, -1)
        strong = gauss(((ph + 1.5 * sg) / 6.0) % 1.0 - 0.5, 0.07)
        band = np.sin(2 * math.pi * (ph / 6.0 + 0.2 * sg) + 2.0 * n4)  # (it is gently pleated: bands of light)
        c = mx(lo, hi, 0.46 + 0.13 * n1 + 0.04 * n2 + 0.15 * band + 0.12 * fine + 0.1 * (sg * np.sign(n1.mean() + 0.01)))
        c = mx(c, rib, 0.2 * strong * smoothstep(1.0, 0.5, xr))
        c = c * (1 + 0.012 * n3)[..., None]
        spots = smoothstep(1.9, 2.3, n2 + 0.3 * n3)  # (a few brown specks)
        c = mx(c, rgb(110, 92, 48), 0.6 * spots)
        tear = np.zeros_like(xr)
        brown = smoothstep(0.93, 1.0, xr + 0.05 * n2 + 0.05 * n4) * dry
        for t0, side, dp, w in at:
            d = np.abs(ph - t0 - 0.35 * n4)
            open_ = (0.25 + 1.5 * w) * np.clip((xr - dp) / (1 - dp), 0, 1) ** 0.8
            on = (sg == side) & (xr > dp)
            tear = np.maximum(tear, on * smoothstep(open_ + 0.12, open_ - 0.12, d))
            brown = np.maximum(brown, on * smoothstep(open_ + 1.0, open_ + 0.2, d) * 0.6)
        c = mx(c, rgb(136, 104, 56), brown)
        rw = 0.011 + 0.02 * (1 - v) ** 1.4
        m = smoothstep(rw + 0.006, rw - 0.004, np.abs(x)) * (v < 0.985)
        c = mx(c, rib * (0.94 + 0.12 * np.clip(-x / rw, -1, 1))[..., None], m)
        h = 0.6 * band + 0.42 * fine + 0.8 * (1 - xr * xr) + 0.3 * n1 - 1.6 * gauss(np.abs(x) - rw * 1.3, rw * 0.6) + 1.6 * m
        return c, h, 0.3 + 0.02 * n2 + 0.35 * brown, a * (1 - tear)
    fill(cv, rect, leaf)


def ear_outline(s=EA_S, W=0.485):
    """An arrow-head: broadest a little over the stalk's end, two rounded lobes below it with a notch between, sides
    all but straight to a short point; its edge waved."""
    def fn(u, v):
        t, x = np.clip(v, 0, 1), np.abs(u - 0.5)
        q = np.clip((t - s) / (1 - s), 0, 1)
        up = (1 - q ** 1.5) ** 0.86 * (1 - 0.06 * np.sin(math.pi * q))
        dn = np.clip(1 - ((s - np.minimum(t, s)) / s) ** 2.4, 0, 1) ** 0.5
        wd = W * np.where(t > s, np.minimum(up, 1.0), dn) * (1 + 0.012 * np.sin(38 * t + 4 * u))
        lobe = W * 0.5 * np.clip((s - t) / s, 0, 1) ** 0.62
        return ((x < wd) & (x > lobe * (t < s))).astype(np.float32), wd
    return fn


def paint_earleaf(cv, rng, rect, lo, hi, vein, holes):
    out = ear_outline()
    n1, n2, n3, n4 = nz(rng, rect, 3.2, 1.5), nz(rng, rect, 2.2, 7.0), nz(rng, rect, 1.4, 22.0), nz(rng, rect, 3.0, 5.0)
    asp = (rect[2] - rect[0]) / (rect[3] - rect[1])
    # Its side veins: out of the midrib at these heights, at this angle from it, bending forward; two run down into
    # the lobes, each with two or three of its own.
    vs = [(EA_S + 0.72 * f ** 1.1, 1.12 - 0.32 * f, 1.0 - 0.45 * f) for f in (0.0, 0.14, 0.29, 0.45, 0.61, 0.77)]

    def leaf(u, v):
        x = np.abs(u - 0.5) * asp
        a, wd = out(u, v)
        xr = np.abs(u - 0.5) / np.maximum(wd, 0.02)
        vn, quilt = np.zeros_like(u), np.zeros_like(u)
        for v0, an, w in vs:
            y = v - v0 - (x / math.tan(an) + 0.55 * x * x / asp)  # (above it, up the leaf)
            y = y - 0.003 * n4
            vn = np.maximum(vn, w * gauss(y, 0.0045 * (1.2 - 0.7 * xr)) * (v > v0 - 0.02))
            quilt = quilt + gauss(y - 0.05, 0.035)
        for an, w in ((2.62, 1.0), (2.15, 0.8), (1.62, 0.8)):  # from the stalk's end down and out
            dx, dy = x, v - EA_S
            rho, th = np.hypot(dx, dy), np.arctan2(dx, dy)
            vn = np.maximum(vn, w * gauss((th - an) * rho, 0.0045 * (1.3 - 0.8 * xr)) * (rho > 0.004) * smoothstep(1.02, 0.9, xr))
            quilt = quilt + gauss((th - an - 0.2) * rho, 0.03)
        vn = vn * smoothstep(1.0, 0.94, xr)
        mid = gauss(u - 0.5, 0.009 + 0.012 * (1 - v)) * (v > EA_S - 0.01)
        net = np.abs(n2) * 0.5 + np.abs(n3) * 0.5  # (the small veins between: a net, faint)
        c = mx(lo, hi, 0.4 + 0.12 * n1 + 0.36 * np.clip(quilt, 0, 1.3) - 0.05 * net + 0.03 * n2)
        c = mx(c, vein, 0.1 * smoothstep(0.12, 0.0, np.abs(n3)))
        c = mx(c, vein, 0.72 * vn)
        c = mx(c, vein * 1.03, 0.9 * np.clip(mid, 0, 1))
        c = mx(c, hi * 0.9 + 0.06, 0.4 * smoothstep(0.955, 0.985, xr))  # (a pale rim)
        eaten = n4 + 0.12 * n2
        c = mx(c, rgb(150, 130, 60), 0.7 * smoothstep(holes - 0.3, holes, eaten))
        h = 1.1 * np.clip(quilt, 0, 1.4) + 0.25 * n2 - 1.5 * vn - 1.2 * np.clip(mid, 0, 1) + 0.4 * (1 - xr * xr)
        return c, h, 0.33 + 0.02 * n2, a * (eaten < holes)
    fill(cv, rect, leaf)


def build_textures():
    rng = np.random.default_rng(7301)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    rib = rgb(158, 182, 92)
    paint_paddle(cv, rng, HE_LEAF[0], rgb(50, 100, 42), rgb(98, 152, 56), rib, 3, 0.35, 0.35)
    paint_paddle(cv, rng, HE_LEAF[1], rgb(54, 106, 42), rgb(108, 160, 58), rib, 9, 0.75, 0.6)
    paint_paddle(cv, rng, HE_LEAF[2], rgb(60, 104, 42), rgb(112, 152, 56), rib, 22, 0.96, 0.9)
    paint_earleaf(cv, rng, EA_LEAF[0], rgb(50, 100, 50), rgb(100, 156, 72), rgb(158, 192, 120), 3.2)
    paint_earleaf(cv, rng, EA_LEAF[1], rgb(58, 108, 50), rgb(114, 166, 72), rgb(168, 198, 118), 2.0)
    stem_skin(cv, rng, HE_STEM[0], [(0.0, rgb(116, 98, 62)), (0.18, rgb(96, 122, 58)), (0.7, rgb(92, 140, 60)), (1.0, rgb(112, 158, 72))], k=10, amp=0.1, rough=0.45, ridges=3)
    stem_skin(cv, rng, HE_STEM[1], [(0.0, rgb(96, 70, 54)), (0.35, rgb(110, 78, 62)), (0.7, rgb(106, 100, 62)), (1.0, rgb(108, 146, 70))], k=10, amp=0.16, rough=0.45, ridges=3)
    stem_skin(cv, rng, HE_STALK, [(0.0, rgb(104, 140, 62)), (1.0, rgb(150, 176, 88))], k=10, amp=0.07, rough=0.4, ridges=1)
    stem_skin(cv, rng, EA_STALK, [(0.0, rgb(112, 92, 78)), (0.25, rgb(108, 132, 78)), (1.0, rgb(132, 168, 98))], k=12, amp=0.08, rough=0.55)
    for i, rect in enumerate(HE_BRACT):
        body, tip, keel = ((rgb(226, 116, 28), rgb(238, 158, 52), rgb(214, 86, 22)), (rgb(196, 34, 34), rgb(222, 66, 48), rgb(232, 180, 78)))[i]
        n1, n2 = nz(rng, rect, 2.0, 2.0), nz(rng, rect, 1.2, 10.0)

        def bract(u, v, body=body, tip=tip, keel=keel, n1=n1, n2=n2):
            t, x = np.clip(v, 0, 1), np.abs(u - 0.5)
            wd = 0.48 * np.clip(t / 0.1, 0.35, 1) ** 0.5 * np.clip(1 - t, 0, 1) ** 0.75
            xr = x / np.maximum(wd, 0.02)
            c = mx(body, tip, 0.35 + 0.3 * n1 + 0.5 * (t - 0.4) + 0.12 * n2)
            c = mx(c, keel, 0.75 * smoothstep(0.5, 0.0, xr) * smoothstep(0.75, 0.1, t))
            c = mx(c, tip * 0.8, 0.5 * smoothstep(0.82, 1.0, xr))
            return c, 0.5 * np.cos(xr * 14) * 0.4 + n1 * 0.4, 0.38, (x < np.maximum(wd, 0.01)).astype(np.float32)
        fill(cv, rect, bract)
    stem_skin(cv, rng, HE_AXIS[0], [(0.0, rgb(126, 146, 62)), (0.3, rgb(214, 110, 34)), (1.0, rgb(232, 142, 44))], k=8, amp=0.06, rough=0.4)
    stem_skin(cv, rng, HE_AXIS[1], [(0.0, rgb(126, 134, 62)), (0.3, rgb(190, 60, 44)), (1.0, rgb(204, 44, 40))], k=8, amp=0.08, rough=0.45)
    out = paddle_outline(0.42)
    n1, n2, n4 = nz(rng, HE_DEAD, 2.0, 2.0), nz(rng, HE_DEAD, 1.2, 9.0), nz(rng, HE_DEAD, 1.4, 4.0)

    def dead(u, v):
        a, wd = out(u, v)
        xr = np.abs(u - 0.5) / np.maximum(wd, 0.02)
        ph = v * 34 - 3 * xr ** 2
        c = mx(rgb(124, 92, 58), rgb(178, 142, 92), 0.5 + 0.3 * n1 + 0.25 * np.sin(ph * 2 * math.pi) + 0.1 * n2)
        c = mx(c, rgb(146, 116, 74), gauss(u - 0.5, 0.03))
        return c, 1.2 * np.sin(ph * 2 * math.pi) + n1, 0.8, a * ((np.abs(ph % 5 - 2.5) > 0.7 * xr - 0.25 * n4) | (xr < 0.3))
    fill(cv, HE_DEAD, dead)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def big_blade(mb, lf, lod, cell, rows, cols, mid, far_k):
    """A leaf's blade: its midrib along lf's curve, folded up from it by its foot and flatter, then drooping, on
    towards its end; its edges waving out of step; rolled over to one side more and more along it."""
    n, nc, k = {"": (rows, cols, 1.0), "_mid": (mid[0], mid[1], 1.04), "_far": (lf.get("far", 3), 2, far_k)}[lod]
    ts = np.linspace(0, 1, n)
    pts, tan = cubic(lf["ctl"], ts)
    roll = [lf["roll"] * (0.25 + 0.75 * t) for t in ts]
    w = [lf["w"] * k] * n
    if lod == "_far":
        blade(mb, pts, tan, lf["out"], w, cell, cols=2, roll=roll)
        return
    # (blade()'s fold and droop are one number for the whole leaf: each row's own is put in through its wave.)
    P, UV, hint = [], [], []
    a, b, c, d = lf["wave"]
    for i, t in enumerate(ts):
        s, nr = wg.leaf_frame(tan[i], lf["out"])
        h0 = nr
        cr, sr = math.cos(roll[i]), math.sin(roll[i])
        s, nr = s * cr + nr * sr, nr * cr - s * sr
        fold = lf["fold"] * (1 - 0.75 * t)
        droop = lf["droop"] * (0.25 + 0.9 * t)
        row, uv = [], []
        for j in range(nc):
            q = -1 + 2 * j / (nc - 1)
            ph = a if q < 0 else b
            wav = 0.05 * lf["w"] * (math.sin(ph + c * t) + 0.6 * math.sin(2.3 * ph + d * t)) * q * q if nc > 3 else 0.0
            half = w[i] * 0.5
            x = q * half * (1 - 0.12 * fold * abs(q))
            row.append(pts[i] + s * x + nr * (half * (fold * abs(q) - droop * q * q) + wav))
            uv.append(cuv(cell, (q + 1) / 2, float(t)))
        P.append(row)
        UV.append(uv)
        hint.append([h0] * nc)
    wg.surf(mb, P, UV, hint=hint)


def leaf_of(rng, at, out, el0, el1, L, wk, s=0.0, fold=(0.25, 0.5), droop=(0.1, 0.3), roll=0.3):
    return dict(ctl=rf.hang(rng, at, out, el0, el1, L, s), out=out, w=L * wk, roll=rng.normal(0, roll), fold=rng.uniform(*fold), droop=rng.uniform(*droop),
                wave=(rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(7, 12), rng.uniform(14, 22)))


def heliconia_skel(seed, H, nshoot, L, hang, R=0.2):
    """Shoots from a tight foot, leaning out as they rise; up each its leaves in two ranks, the lower the older: a
    stalk standing off the shoot, then the blade, the upper ones upright, the lower arching right over."""
    rng = np.random.default_rng(seed)
    shoots, a0 = [], rng.uniform(0, 6.28)
    for i in range(nshoot):
        q = (i + 0.5) / nshoot
        az = a0 + i * rf.GA + rng.normal(0, 0.25)
        out = dirh(az)
        hs = H * rng.uniform(0.5, 0.62) * (1 - 0.35 * q * rng.random())
        pts = rf.stalk_pts(out * R * math.sqrt(q) * rng.uniform(0.7, 1.1), out, math.radians(3 + 13 * q + rng.normal(0, 2)), hs, bow=0.07, n=5, side=rng.normal(0, 0.03))
        rank, leaves = az + rng.uniform(0.6, 2.4), []
        n = int(rng.integers(2, 5)) if i < nshoot - 2 else 2
        for j in range(n):
            up = 1 - j / max(n, 1)  # (1 the newest, at the top)
            laz = rank + (j % 2) * math.pi + rng.normal(0, 0.22)
            lo = dirh(laz)
            t = 0.98 - 0.13 * j
            at = np.asarray(cubic([pts[0], pts[1], pts[3], pts[4]], [t])[0][0])
            el = math.radians(12 + 26 * (1 - up) + rng.normal(0, 4))
            Ls = L * rng.uniform(0.28, 0.4)
            sp = rf.stalk_pts(at, lo, el, Ls, bow=0.1, n=4)
            ll = L * rng.uniform(0.82, 1.12) * (0.75 if i >= nshoot - 2 else 1.0)
            e0 = el + math.radians(rng.uniform(4, 14))
            var = int(rng.choice(3, p=(0.62, 0.3, 0.08) if j == 0 else (0.3, 0.44, 0.26)))
            lf = leaf_of(rng, sp[-1], lo, e0, e0 + math.radians(rng.uniform(25, 50) + 42 * (1 - up)), ll, 0.335, roll=0.28)
            leaves.append(dict(lf, pts=sp, var=var, top=j == 0, far=2))
        dead = None
        if i % 3 == 1:  # an old one, broken at its stalk, hanging dry against the shoot
            lo = dirh(rank + 1.4)
            p = pts[2] * 0.4 + pts[3] * 0.6
            dl = 0.62 * hs * 0.62
            dead = dict(ctl=[p, p + lo * 0.1 + UP * 0.03, p + lo * 0.13 - UP * dl * 0.5, p + lo * 0.09 - UP * dl], out=lo, w=0.13, roll=rng.normal(0, 0.4))
        head = None
        if (i % 2 == 0 if not hang else i in (0, 2, 3)):
            top = pts[-1]
            fo = dirh(rank + math.pi / 2 + rng.normal(0, 0.3))
            if hang:
                Lh = rng.uniform(0.6, 0.8)
                ax = [top, top + UP * 0.2 + fo * 0.12, top + fo * 0.42 + UP * 0.1, top + fo * 0.44 - UP * Lh * 0.5, top + fo * 0.42 - UP * Lh]
                nb, r0 = 11, 0.34
            else:
                Lh = rng.uniform(0.42, 0.55)
                ax = [top, top + UP * Lh * 0.3 + fo * 0.02, top + UP * Lh * 0.6 + fo * 0.05, top + UP * Lh * 0.82 + fo * 0.07, top + UP * Lh + fo * 0.1]
                nb, r0 = 8, 0.22
            head = dict(ax=ax, n=nb, from_=r0, side=dirh(rank), hang=hang, a=rng.uniform(0, 6.28))
        shoots.append(dict(pts=pts, out=out, leaves=leaves, head=head, dead=dead))
    return dict(shoots=shoots, hang=hang)


def poly_at(ax, f):
    x = f * (len(ax) - 1)
    i = min(int(x), len(ax) - 2)
    return ax[i] + (ax[i + 1] - ax[i]) * (x - i), unit(ax[i + 1] - ax[i])


def flower(mb, hd, lod, red):
    ax = hd["ax"]
    if lod == "":
        gtube(mb, ax, [0.011, 0.01, 0.009, 0.007, 0.004], 5, HE_AXIS[red], 0.0, 1.0)
    elif lod == "_mid":
        gtube(mb, [ax[0], ax[2], ax[4]] if not hd["hang"] else [ax[0], ax[1], ax[2], ax[4]], [0.013] * (4 if hd["hang"] else 3), 3, mid_of(HE_AXIS[red], 0.6, 0.6), 0.0, 1.0)
    n = hd["n"]
    if lod == "_far":
        a, b = poly_at(ax, hd["from_"])[0], ax[-1]
        spindle(mb, a, b, 0.075, 3, mid_of(HE_BRACT[red], 0.4, 0.4))
        return
    for k in range(0, n, 1 if lod == "" else 2):  # (in the mid level every other one, larger)
        f = hd["from_"] + (1 - hd["from_"]) * k / (n - 0.5)
        p, t = poly_at(ax, f)
        an = hd["a"] + k * math.pi + (0.28 * k if hd["hang"] else 0.05 * k)
        e1 = unit(np.cross(t, hd["side"]))
        e2 = np.cross(t, e1)
        out = e1 * math.cos(an) + e2 * math.sin(an)
        L = (0.2 if hd["hang"] else 0.24) * (1 - 0.5 * f) * (1.25 if k == 0 and not hd["hang"] else 1.0) * (1.0 if lod == "" else 1.25)
        d0, d1 = unit(out + t * 0.35), unit(out * 0.8 + t * (0.9 if hd["hang"] else 1.0) * (-0.4 if hd["hang"] else 1.0))
        ctl = [p, p + d0 * L * 0.35, p + d0 * L * 0.65, p + d0 * L * 0.6 + d1 * L * 0.4]
        m = {"": 4, "_mid": 2}[lod]
        ts = np.linspace(0, 1, m)
        pts, tan = cubic(ctl, ts)
        w = [L * (0.95 if hd["hang"] else 0.55)] * m
        # A boat, its keel away from the tip of the stem, opening towards it.
        P, UV, hint = [], [], []
        for i in range(m):
            s = unit(np.cross(tan[i], t))
            nr = unit(np.cross(s, tan[i]))
            if np.dot(nr, t) < 0:
                nr = -nr
            P.append([pts[i] - s * w[i] * 0.22 + nr * w[i] * 0.42, pts[i], pts[i] + s * w[i] * 0.22 + nr * w[i] * 0.42])
            UV.append([cuv(HE_BRACT[red], x, float(ts[i])) for x in (0.0, 0.5, 1.0)])
            hint.append([-nr - s * 0.6, -nr, -nr + s * 0.6])
        wg.surf(mb, P, UV, hint=hint)


def heliconia(sk, lod):
    mb = MeshBuilder()
    red = int(sk["hang"])
    for sh in sk["shoots"]:
        r = (0.021, 0.012) if not red else (0.025, 0.014)
        if lod == "":
            gtube(mb, sh["pts"], list(np.linspace(r[0], r[1], 5)), 7, HE_STEM[red], 0.0, 1.0)
        elif lod == "_mid":
            gtube(mb, [sh["pts"][0], sh["pts"][2], sh["pts"][4]], [r[0], 0.5 * (r[0] + r[1]), r[1]], 3, HE_STEM[red], 0.0, 1.0)
        else:
            strip(mb, sh["pts"][0], sh["pts"][4], 0.045, np.array([0.6, 0.0, 0.8]), HE_STEM[red])
        for lf in sh["leaves"]:
            if lod != "_far":
                rf.stalk(mb, lf["pts"], (0.0085, 0.0065), lod, HE_STALK, lf["out"], sides=5, tube=False)
            big_blade(mb, lf, lod, HE_LEAF[lf["var"]], 9, 5, (4 if lf["top"] else 3, 3), 1.06)
        if sh["dead"] is not None and lod != "_far":
            n = 6 if lod == "" else 3
            pts, tan = cubic(sh["dead"]["ctl"], np.linspace(0, 1, n))
            blade(mb, pts, tan, sh["dead"]["out"], [sh["dead"]["w"]] * n, HE_DEAD, cols=3, fold=0.9, roll=[sh["dead"]["roll"] * (1 + 0.5 * i) for i in range(n)])
        if sh["head"] is not None:
            flower(mb, sh["head"], lod, red)
    return mb


def earleaf_skel(seed, H, nleaf):
    rng = np.random.default_rng(seed)
    leaves, a0 = [], rng.uniform(0, 6.28)
    for i in range(nleaf):
        q = (i + 0.5) / nleaf
        out = dirh(a0 + i * rf.GA + rng.normal(0, 0.18))
        ln = math.radians(5 + 37 * q + rng.normal(0, 3))
        hs = H * (0.84 - 0.2 * q) * rng.uniform(0.88, 1.06) * (0.72 if i == 0 else 1.0)
        pts = rf.stalk_pts(out * 0.045 * (0.4 + q), out, ln, hs, bow=0.16, n=6, side=rng.normal(0, 0.05))
        ll = rng.uniform(0.56, 0.78) * (0.7 if i == 0 else 1.0) * H / 1.2
        o2 = unit(out + dirh(rng.uniform(0, 6.28)) * 0.22)
        e0 = math.radians(rng.uniform(84, 116) + 14 * q)  # (from upright: it hangs out and down from its stalk's end)
        lf = leaf_of(rng, pts[-1], o2, e0, e0 + math.radians(rng.uniform(18, 46)), ll, 256 / 384, s=EA_S, fold=(0.12, 0.45), droop=(0.15, 0.4), roll=0.28)
        leaves.append(dict(lf, pts=pts, var=int(rng.random() < 0.4)))
    return dict(leaves=leaves)


def earleaf(sk, lod):
    mb = MeshBuilder()
    for lf in sk["leaves"]:
        rf.stalk(mb, lf["pts"], (0.015, 0.0065), lod, EA_STALK, lf["out"], sides=6, wk=1.6)
        big_blade(mb, lf, lod, EA_LEAF[lf["var"]], 8, 7, (4, 3), 1.08)
    return mb


KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "heliconiageo_0": (heliconia_skel, heliconia, 7401, dict(H=1.9, nshoot=7, L=0.95, hang=False)),
    "heliconiageo_1": (heliconia_skel, heliconia, 7412, dict(H=2.5, nshoot=7, L=1.2, hang=True, R=0.24)),
    "earleafgeo_0": (earleaf_skel, earleaf, 7501, dict(H=1.25, nleaf=12)),
}
_FULL, _SKEL = {}, {}


def build(name, lod=""):
    """As build_rforestgeo.build: the lower levels set into the full one's bounding box."""
    skel, emit, seed, par = KINDS[name]
    if name not in _SKEL:
        _SKEL[name] = skel(seed, **par)
    if name not in _FULL:
        _FULL[name] = rf._box(finish_plant(emit(_SKEL[name], "")))
    mb = finish_plant(emit(_SKEL[name], lod))
    if lod == "":
        return mb
    lo, hi = rf._box(mb)
    flo, fhi = _FULL[name]
    k = (fhi - flo) / np.maximum(hi - lo, 1e-9)
    assert 0.6 < k.min() and k.max() < 1.6, (name + lod, "does not fill the full model's box", k)
    mb.verts = [tuple(float(c) for c in (np.array(v) - lo) * k + flo) for v in mb.verts]
    return finish_plant(mb)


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
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    for what, rects in (("heliconia leaf", HE_LEAF), ("elephant ear", EA_LEAF)):
        m = rf.cells_mean(rects, alb, mask)
        print("%-16s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not (m[1] > m[0] * 1.2 and m[1] > m[2] * 1.4 and 250 < m.sum() < 420):
            ok = False
            print("   FAIL: not a leaf's green")
    return ok


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS or a in KINDS]
    what = {a for a in args if a not in names}
    what = what or {"textures", "models", "check", "previews"}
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
        saved = bu.PLANTS, wg.woodland
        bu.PLANTS, wg.woodland = PLANTS, rf.forest_floor
        try:
            for name in PLANTS:
                if sel(name) and (names or not name.endswith(("_mid", "_far"))):
                    wg.render_one(name, az=-58, el=6)
        finally:
            bu.PLANTS, wg.woodland = saved


if __name__ == "__main__":
    main()
