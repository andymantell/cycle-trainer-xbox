# build_coast.py - the plants of the Cornish cliff tops (the South West Coast Path), textured:
#
#   common gorse (Ulex europaeus, gorse_0/1): a dense, rounded to ragged mound of dark green spiny shoots, waist to
#       head high, leggy and brown at its foot; gorse_0 in full flower (the yellow pea flowers crowding the ends of
#       its shoots), gorse_1 smaller, with a scatter of them (there is always some gorse in flower).
#   thrift or sea pink (Armeria maritima, thrift_0/1): a tight cushion of narrow grass-like leaves a hand high, the
#       pink pom-pom heads standing over it on thin bare stalks; some heads gone over, papery and brown. They are
#       scattered in clumps along the cliff's edge.
#
# Both share one atlas, "coast". Each is a shaped volume with cut-out cards on it. Gorse: a lumpy dome wearing the
# bush's own surface (an opaque picture of its crowded shoots, a piece of it to each face), sprays of shoots standing
# up and out of it all over so its outline is ragged, and a skirt of them at its foot. Thrift: a small dome of its
# leaves, the cushion from the side on crossed cards through it (the leaves' tips beyond the dome, the heads on their
# stalks over it). The far twins are the dome in fewer faces (gorse) and with two cards (thrift).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_coast.py              # textures + models + check + previews
#     python3 -I tools/plants/build_coast.py textures     # only the atlas
#     python3 -I tools/plants/build_coast.py models       # only the .glb files, far twins too (needs the atlas)
#     python3 -I tools/plants/build_coast.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_coast.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_coast.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_coast.py models previews gorse_1     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{gorse_0,gorse_1,thrift_0,thrift_1}.glb and their _far.glb twins
#     game/assets/plants/textures/coast_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, coast_lineup.png
#
# Conventions as build_waterside.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION,
# NORMAL, TEXCOORD_0, material "plant:coast", no images embedded, baseColorFactor = mean linear colour of the
# atlas's opaque texels, DirectX normal maps, UVs inside [0,1]. These are new models: their sizes are SIZES below.
# Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_more as bm  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, finish_cards, fit, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, card, finish_plant  # noqa: E402
from build_broadleaf import leaf2  # noqa: E402
from build_more import dot  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "coast"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
GS_CANOPY = [(0, 0, 400, 400), (400, 0, 800, 400)]  # the bush's surface, opaque: in full flower; a scatter of flowers
GS_PPM = 250.0  # its pixels to the metre
GS_SPRAY = [[(0, 400, 256, 700), (256, 400, 512, 700), (800, 0, 1024, 400)],  # a spray of shoots, its foot at the bottom: in flower
            [(512, 400, 768, 700), (768, 400, 1024, 700)]]  # with a flower or two
TH_SIDE = [(0, 700, 300, 1024), (300, 700, 600, 1024)]  # a cushion of thrift from the side: many heads; a few
TH_LEAVES = [(600, 700, 812, 912), (812, 700, 1024, 912)]  # the cushion's surface, opaque
TH_PPM = 700.0

SPINE = (rgb(30, 52, 27), rgb(58, 92, 40), rgb(106, 138, 62))  # gorse: in the bush's shade, its green, the new growth
WOOD = (rgb(58, 44, 32), rgb(104, 84, 60))
DEADG = (rgb(96, 78, 52), rgb(138, 116, 80))  # the dead spines inside and under the bush
PETAL = (rgb(252, 214, 38), rgb(244, 190, 16), rgb(214, 150, 10))  # the standard, the wings, in shade
THRIFT = (rgb(34, 54, 30), rgb(62, 98, 48), rgb(112, 138, 70))  # a leaf: at its foot, along it, at its tip
THRIFT_DEAD = (rgb(92, 74, 50), rgb(140, 118, 80), rgb(168, 148, 104))
PINK = (rgb(190, 74, 124), rgb(226, 118, 162), rgb(246, 176, 204))


# ----------------------------------------------------------------------------------------------
# painting: gorse
# ----------------------------------------------------------------------------------------------
def gorse_flower(cv, rng, c, a, r, shaded, hb):
    """A pea flower a thumbnail long: the broad standard petal standing up, the wings and keel held out under it."""
    c = np.array(c, float)
    k = 0.72 if shaded else 1.0
    wing = _mix(PETAL[1], PETAL[2], rng.random() * 0.6) * k
    for da in (-0.9, 0.9):
        leaf2(cv, c, a + math.pi * 0.5 * np.sign(da) + rng.normal(0, 0.2), r * 0.95, r * 0.62, wing, peak=1.2, pw=0.6, hamp=0.6, rough=0.55, shade=0.1, rib=0.0,
              hbase=hb + 0.2)
    leaf2(cv, c - _dir(a) * r * 0.35, a + rng.normal(0, 0.15), r * 1.45, r * 1.25, _mix(PETAL[0], PETAL[1], rng.random() * 0.5) * k, peak=1.5, pw=0.5, hamp=0.9,
          rough=0.5, shade=0.12, rib=0.0, hbase=hb + 0.5)
    dot(cv, c, r * 0.22, PETAL[2] * 0.9 * k, hamp=0.3, rough=0.6, hbase=hb + 1.2, shade=0.0)


def gorse_shoot(cv, rng, p, a, ln, rect, k=1.0, bloom=0.0, s=1.0, hb=0.0, depth=0, flowers=None, woody=0.0, dead=False):
    """A shoot of gorse: a ridged green stem set all the way along with stiff spines standing out from it, each with
    spinelets of its own; pea flowers in the spines' axils along its upper part (collected in `flowers`, drawn after)."""
    p = np.array(p, float)
    step = 3.1 * s
    n = max(3, int(ln / step))
    for i in range(n):
        f = i / n
        a += rng.normal(0, 0.045)
        q = p + _dir(a) * step
        if not _inside(q, rect, 3):
            return
        bare = f < woody
        if dead:
            c0 = _mix(*DEADG, rng.random()) * k
        else:
            c0 = (_mix(*WOOD, rng.random()) if bare else _mix(SPINE[0], SPINE[1], min(1.0, 0.3 + f))) * k
        w = (1.9 if bare else 1.25) * s * (1 - 0.4 * f)
        cv.capsule(p, q, w, w, c0 * 0.9, c0, hamp=1.0, rough=0.75, shade=0.22, hbase=hb + 0.2)
        if not bare:
            for sg in ((-1, 1) if i % 2 else (1, -1)):
                if rng.random() < 0.1:
                    continue
                sa = a + sg * rng.uniform(0.5, 1.15)
                sl = rng.uniform(6.0, 10.5) * s * (1 - 0.35 * f)
                e = q + _dir(sa) * sl
                t = rng.random()
                if dead:
                    c = _mix(*DEADG, t) * k
                else:
                    c = (_mix(SPINE[0], SPINE[1], t * 2) if t < 0.5 else _mix(SPINE[1], SPINE[2], (t * 2 - 1) * (0.35 + 0.65 * f))) * k
                cv.capsule(q, e, 1.0 * s, 0.4 * s, c * 0.85, c * 1.12, hamp=0.9, rough=0.45, shade=0.18, hbase=hb + 0.35)
                if rng.random() < 0.55:  # a spinelet
                    m = q + (e - q) * rng.uniform(0.3, 0.6)
                    cv.capsule(m, m + _dir(sa + sg * rng.uniform(0.5, 0.9)) * sl * 0.45, 0.7 * s, 0.35 * s, c * 0.9, c * 1.15, hamp=0.6, rough=0.45, hbase=hb + 0.35)
                if flowers is not None and not dead and f > 0.22 and rng.random() < bloom * smoothstep(0.2, 0.5, f):
                    flowers.append((q + _dir(sa) * sl * rng.uniform(0.2, 0.5), a + sg * rng.uniform(0.2, 0.8) + rng.normal(0, 0.3), rng.uniform(3.9, 5.2) * s, k < 0.8,
                                    hb + 1.0))
        if depth == 0 and 0.2 < f < 0.8 and rng.random() < 0.09:
            gorse_shoot(cv, rng, q, a + (1 if rng.random() < 0.5 else -1) * rng.uniform(0.3, 0.7), ln * (1 - f) * rng.uniform(0.6, 0.9), rect, k, bloom, s, hb, 1,
                        flowers, 0.0, dead)
        p = q
    if not dead:
        c = _mix(SPINE[1], SPINE[2], rng.random()) * k
        cv.capsule(p, p + _dir(a) * 7.0 * s, 1.0 * s, 0.4 * s, c, c * 1.1, hamp=0.9, rough=0.45, hbase=hb + 0.35)


def _draw_flowers(cv, rng, flowers):
    for j in rng.permutation(len(flowers)):
        c, a, r, shaded, hb = flowers[j]
        gorse_flower(cv, rng, c, a, r, shaded, hb)


def _opaque(cv, rect, col):
    y0, y1, x0, x1 = rect[1] * SS, rect[3] * SS, rect[0] * SS, rect[2] * SS
    cv.rgb[y0:y1, x0:x1], cv.a[y0:y1, x0:x1], cv.hgt[y0:y1, x0:x1], cv.rough[y0:y1, x0:x1] = col, 1.0, 0.0, 0.85


def paint_gorse_canopy(cv, rng, rect, nshoot, bloom, share):
    """The bush's surface, face on and opaque: the shoots' ends crowding out of the dark of the bush, mostly upwards
    (so on the dome's sides they stand as they grow), a share `share` of them in flower."""
    _opaque(cv, rect, _mix(SPINE[0], SPINE[1], 0.25))
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    for _ in range(140):  # deep shade and last year's dead brown spines
        q = np.array([rect[0] + rng.uniform(0, w), rect[1] + rng.uniform(0, h)])
        dot(cv, q, rng.uniform(9, 16), _mix(SPINE[0] * 0.8, DEADG[0] * 0.75, rng.random() * 0.6), hamp=0.3, rough=0.85, shade=0.0)
    flowers = []
    for j in range(nshoot):
        tip = np.array([rect[0] + rng.uniform(-10, w + 10), rect[1] + rng.uniform(-10, h + 30)])
        a = rng.normal(0, 0.75)
        ln = rng.uniform(26, 58)
        front = j > nshoot * 0.35
        p = tip - _dir(a) * ln
        for _ in range(int(ln / 3)):  # (bring its foot into the cell)
            if _inside(p, rect, 4):
                break
            p = p + _dir(a) * 3.0
            ln -= 3.0
        if ln > 9 and _inside(p, rect, 4):
            gorse_shoot(cv, rng, p, a, ln, rect, (0.85 + 0.2 * rng.random()) if front else 0.62, bloom if front and rng.random() < share else 0.0, 1.2,
                        0.6 if front else 0.0, 1, flowers, dead=rng.random() < (0.03 if front else 0.15))
    _draw_flowers(cv, rng, flowers)
    _seal(cv, rect)


def _seal(cv, rect, m=24):
    """An opaque cell stays opaque to its edge, and what was painted over its edge is taken off its neighbours
    (so it is painted before them)."""
    y0, y1, x0, x1 = rect[1] * SS, rect[3] * SS, rect[0] * SS, rect[2] * SS
    cv.a[y0:y1, x0:x1] = 1.0
    keep = [arr[y0:y1, x0:x1].copy() for arr in (cv.rgb, cv.a, cv.hgt, cv.rough)]
    Y0, Y1, X0, X1 = max(y0 - m * SS, 0), min(y1 + m * SS, cv.h), max(x0 - m * SS, 0), min(x1 + m * SS, cv.w)
    for arr, k in zip((cv.rgb, cv.a, cv.hgt, cv.rough), keep):
        arr[Y0:Y1, X0:X1] = 0
        arr[y0:y1, x0:x1] = k


def paint_gorse_spray(cv, rng, rect, bloom, nmain=7, fan=0.62):
    """A few long shoots standing out of the bush together, from one foot."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3.0
    h = rect[3] - rect[1]
    flowers = []
    heads = [(a, rng.uniform(0.6, 0.95)) for a in np.linspace(-fan, fan, nmain) + rng.normal(0, 0.06, nmain)]
    for i, (a, t) in enumerate(heads):
        ln = (h - 16) * t / max(math.cos(a), 0.62)
        gorse_shoot(cv, rng, (cx + rng.normal(0, 3), by), a, ln, rect, 0.6 if i % 3 == 1 else 1.0, bloom if i % 3 != 1 else 0.0, 1.0, 0.0 if i % 3 == 1 else 0.6, 0,
                    flowers, woody=0.16)
    _draw_flowers(cv, rng, flowers)


# ----------------------------------------------------------------------------------------------
# painting: thrift
# ----------------------------------------------------------------------------------------------
def _tint(rng):
    k = rng.random()
    t = np.array([1.12, 1.04, 0.8]) if k < 0.1 else np.array([0.88, 0.96, 0.98]) if k < 0.3 else np.ones(3)
    return (t * (1 + rng.normal(0, 0.07))).astype(np.float32)


def pompom(cv, rng, c, r, spent=False, hb=2.0, side=None):
    """A head of thrift: a ball of small five-petalled flowers, each paler at its edge; the papery brown bracts under
    it (seen from the side, heading `side`)."""
    c = np.array(c, float)
    if side is not None:
        for da in (-0.8, 0.0, 0.8):
            leaf2(cv, c, side + math.pi + da, r * 0.95, r * 0.6, _mix(rgb(120, 92, 60), rgb(170, 140, 100), rng.random()), hamp=0.6, rough=0.8, rib=0.0, hbase=hb)
    base = _mix(rgb(150, 118, 86), rgb(196, 170, 132), rng.random()) if spent else None
    dot(cv, c, r * 0.8, (base if spent else PINK[0]) * 0.85, hamp=1.2, rough=0.7, hbase=hb + 0.3, shade=0.1)
    for _ in range(26):
        a, d = rng.uniform(0, 6.28), math.sqrt(rng.random()) * r * 0.86
        q = c + np.array([math.cos(a), math.sin(a)]) * d
        t = rng.random()
        if spent:
            col = base * rng.uniform(0.8, 1.2)
        else:
            col = (_mix(PINK[0], PINK[1], t * 2) if t < 0.5 else _mix(PINK[1], PINK[2], t * 2 - 1)) * (1.0 - 0.18 * max(0.0, q[1] - c[1]) / r)
        dot(cv, q, r * rng.uniform(0.2, 0.3), col, hamp=0.8, rough=0.6, hbase=hb + 0.8 + 0.8 * (1 - d / r), shade=0.12)


def paint_thrift_side(cv, rng, rect, nhead, nspent):
    """The cushion from the side: a tight dome of narrow leaves, a few dead ones under it; the heads standing over
    it on bare stalks, leaning out a little, each to its own height."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4.0
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    hw, hh = w * 0.5 - 14, h * 0.36
    dome = lambda a: 1.0 / math.hypot(math.sin(a) / hw, math.cos(a) / hh)  # noqa: E731
    jobs = []
    for i in range(330):
        dead = i < 40
        ang = float(np.clip(rng.normal(0, 1.1 if dead else 0.95), -1.5, 1.5))
        jobs.append((dead, cx + rng.normal(0, w * 0.13), ang, dome(ang) * (rng.uniform(0.4, 0.75) if dead else rng.uniform(0.62, 1.0))))
    order = [j for j in jobs if j[0]] + [jobs[i] for i in rng.permutation(len(jobs)) if not jobs[i][0]]
    stalks = []
    kinds = ["f"] * nhead + ["s"] * nspent
    kinds = [kinds[i] for i in rng.permutation(len(kinds))]
    for i, kind in enumerate(kinds):
        bx = cx + (i + 0.5 - len(kinds) / 2) / len(kinds) * w * 0.5 + rng.normal(0, w * 0.02)
        ang = float(np.clip((bx - cx) / (w * 0.25) * 0.36 + rng.normal(0, 0.07), -0.5, 0.5))
        stalks.append((kind, bx, ang, rng.uniform(0.66, 0.93) * (h - 22) / max(math.cos(ang * 0.8), 0.75), rng.uniform(13.0, 16.0)))

    def leaves(sel):
        for dead, bx, ang, ln in sel:
            bp._blade(cv, rng, (bx, by), ang, ln, rng.uniform(3.6, 5.0), rect, _tint(rng) * (0.85 if dead else 1.0), droop=min(rng.uniform(0.0, 0.35), 1.52 - abs(ang)),
                      nseg=14, taper=2.4, cols=THRIFT_DEAD if dead else THRIFT)
    leaves(order[:220])
    for kind, bx, ang, ln, r in stalks:
        p = bp._blade(cv, rng, (bx, by), ang, ln - r, 2.5, rect, np.ones(3, np.float32), droop=rng.uniform(0.0, 0.12), nseg=22, taper=10.0,
                      cols=(rgb(84, 96, 52), rgb(112, 118, 66), rgb(134, 118, 76)))
        tip = p[2]
        if _inside(tip, rect, r + 2):
            pompom(cv, rng, tip, r, kind == "s", side=ang)
    leaves(order[220:])  # the cushion in front of the stalks' feet


def paint_thrift_leaves(cv, rng, rect, ndead):
    """The cushion's surface, opaque: rosettes of narrow leaves packed tight, a dead brown patch here and there."""
    _opaque(cv, rect, THRIFT[0] * 0.7)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    dead = [np.array([rect[0] + rng.uniform(0, w), rect[1] + rng.uniform(0, h)]) for _ in range(ndead)]
    for _ in range(150):  # rosettes
        q = np.array([rect[0] + rng.uniform(0, w), rect[1] + rng.uniform(0, h)])
        gone = any(np.linalg.norm(q - d) < 22 for d in dead)
        for _ in range(12):
            la = rng.uniform(0, 6.28)
            ln = rng.uniform(13, 22)
            if _inside(q + _dir(la) * ln, rect, 1) and _inside(q, rect, 1):
                col = (_mix(THRIFT_DEAD[0], THRIFT_DEAD[2], rng.random()) if gone or rng.random() < 0.05 else _mix(THRIFT[1], THRIFT[2], rng.random())) * _tint(rng)
                cv.leaf(q, la, ln, rng.uniform(3.0, 4.2), col, hamp=0.8, rough=0.6, rib=0.25)
    _seal(cv, rect)


def build_textures():
    rng = np.random.default_rng(8801)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_gorse_canopy(cv, rng, GS_CANOPY[0], 620, 0.3, 0.6)  # (the opaque cells first: see _seal)
    paint_gorse_canopy(cv, rng, GS_CANOPY[1], 620, 0.26, 0.09)
    paint_thrift_leaves(cv, rng, TH_LEAVES[0], 2)
    paint_thrift_leaves(cv, rng, TH_LEAVES[1], 5)
    paint_gorse_spray(cv, rng, GS_SPRAY[0][0], 0.2, 11, 0.8)
    paint_gorse_spray(cv, rng, GS_SPRAY[0][1], 0.15, 10, 0.7)
    paint_gorse_spray(cv, rng, GS_SPRAY[0][2], 0.18, 9, 0.5)
    paint_gorse_spray(cv, rng, GS_SPRAY[1][0], 0.05, 11, 0.8)
    paint_gorse_spray(cv, rng, GS_SPRAY[1][1], 0.1, 10, 0.7)
    paint_thrift_side(cv, rng, TH_SIDE[0], 8, 2)
    paint_thrift_side(cv, rng, TH_SIDE[1], 4, 2)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def mound_normal(p):
    return unit(np.array([0.0, 0.8, 0.0]) + unit([p[0], 0.0, p[2]]) * 0.6)


def _patch(rng, rect, w, h, ppm):
    """A piece w by h metres of an opaque cell, somewhere in it: its corners' UVs (left, right, bottom, top)."""
    m = 3.0
    pw, ph = min(w * ppm, rect[2] - rect[0] - 2 * m), min(h * ppm, rect[3] - rect[1] - 2 * m)
    x0 = rng.uniform(rect[0] + m, rect[2] - m - pw)
    y1 = rng.uniform(rect[1] + m + ph, rect[3] - m)
    return x0 / SIZE, (x0 + pw) / SIZE, y1 / SIZE, (y1 - ph) / SIZE


def dome(mb, rng, ex, ez, rings, top, nseg, rect, ppm, lump=0.0, lop=(0.0, 0.0), a0=0.0):
    """A lumpy dome wearing an opaque cell, a piece of it to each face (the cell's up is up the dome). `rings`:
    (share of the half-widths, height) from the ground up; `top`: the crown's height; `lop` moves the crown off the
    middle by that share of the half-widths. Returns the surface: (azimuth, 0 at the foot .. 1 at the crown) -> point."""
    pr = [(r, y) for r, y in rings] + [(0.0, top)]
    wob = np.array([[1 + lump * rng.uniform(-1, 1) * (0.5 if j == 0 else 1.0) for _ in range(nseg)] for j in range(len(rings))])
    hw = np.array([[1 + 0.5 * lump * rng.uniform(-1, 1) if j else 1.0 for _ in range(nseg)] for j in range(len(rings))])

    def ring_pt(j, k):
        r, y = pr[j]
        az = a0 + 2 * math.pi * (k % nseg) / nseg
        t = y / top
        return np.array([r * wob[j][k % nseg] * math.cos(az) * ex + lop[0] * ex * t, y * hw[j][k % nseg], r * wob[j][k % nseg] * math.sin(az) * ez + lop[1] * ez * t])
    crown = np.array([lop[0] * ex, top, lop[1] * ez])
    ctr = np.array([lop[0] * ex * 0.4, top * 0.25, lop[1] * ez * 0.4])
    nfn = lambda p: unit(unit((np.asarray(p) - ctr) / np.array([ex, top, ez]) ** 2) + UP * 0.25)  # noqa: E731
    for j in range(len(rings)):
        for k in range(nseg):
            a, b = ring_pt(j, k), ring_pt(j, k + 1)
            if j + 1 < len(rings):
                c, d = ring_pt(j + 1, k + 1), ring_pt(j + 1, k)
                w = 0.5 * (np.linalg.norm(b - a) + np.linalg.norm(c - d))
                h = 0.5 * (np.linalg.norm(d - a) + np.linalg.norm(c - b))
                u0, u1, v0, v1 = _patch(rng, rect, w, h, ppm)
                squeeze = 0.5 * (1 - np.linalg.norm(c - d) / max(np.linalg.norm(b - a), 1e-9)) * (u1 - u0)  # the face narrows upwards: so does its piece
                squeeze = max(squeeze, 0.0)
                pts, uv = [b, a, d, c], [(u0, v0), (u1, v0), (u1 - squeeze, v1), (u0 + squeeze, v1)]
                i = [mb.vert(q) for q in pts]
                mb.tri((i[0], i[1], i[2]), (uv[0], uv[1], uv[2]), [nfn(pts[0]), nfn(pts[1]), nfn(pts[2])])
                mb.tri((i[0], i[2], i[3]), (uv[0], uv[2], uv[3]), [nfn(pts[0]), nfn(pts[2]), nfn(pts[3])])
            else:
                w, h = np.linalg.norm(b - a), np.linalg.norm(crown - (a + b) / 2)
                u0, u1, v0, v1 = _patch(rng, rect, w, h, ppm)
                pts = [b, a, crown]
                i = [mb.vert(q) for q in pts]
                mb.tri(i, [(u0, v0), (u1, v0), ((u0 + u1) / 2, v1)], [nfn(q) for q in pts])

    def surface(az, t):
        x = t * len(rings)
        j = min(int(x), len(rings) - 1)
        f = x - j
        k = (az - a0) / (2 * math.pi) * nseg
        k0 = int(math.floor(k))
        g = k - k0
        lo = ring_pt(j, k0) * (1 - g) + ring_pt(j, k0 + 1) * g
        hi = crown if j + 1 == len(rings) else ring_pt(j + 1, k0) * (1 - g) + ring_pt(j + 1, k0 + 1) * g
        return lo * (1 - f) + hi * f
    return surface, nfn


GORSE_RINGS = [(1.0, 0.0), (1.03, 0.3), (0.86, 0.66), (0.48, 0.9)]  # (of the half-widths, of the height)


def build_gorse(seed, size, kind, nseg, nspray, nskirt, lop=(0.0, 0.0), lump=0.12):
    """A mound of gorse: the lumpy dome of its dense surface, `nspray` sprays of shoots standing up and out of it all
    over, `nskirt` more at its foot leaning out over the grass. `lop` moves its crown off the middle (a share of its
    half-widths), as the wind and the sheep leave it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    H = size[1] * 0.78  # the sprays stand over the dome and out of it
    ex, ez = size[0] * 0.5 * 0.76, size[2] * 0.5 * 0.76
    a0 = rng.uniform(0, 6.28)
    surface, nfn = dome(mb, rng, ex, ez, [(r, y * H) for r, y in GORSE_RINGS], H, nseg, GS_CANOPY[kind], GS_PPM, lump, lop, a0)
    sprays = GS_SPRAY[kind]
    for k in range(nspray + nskirt):
        skirt = k >= nspray
        t = rng.uniform(0.02, 0.1) if skirt else 0.12 + 0.84 * ((k + 0.5) / nspray) ** 0.75
        az = a0 + 0.7 + k * 2.39996 + rng.normal(0, 0.2)
        out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        p = surface(az, t)
        n = nfn(p)
        rect = sprays[int(rng.integers(len(sprays)))]
        h = rng.uniform(0.56, 0.8) * (0.85 if skirt else 1.0) * min(1.0, (size[1] / 1.5) ** 0.7)
        w = h * (rect[2] - rect[0]) / (rect[3] - rect[1])
        axis = unit(n * (1.0 if skirt else 0.6) + UP * (0.45 if skirt else 0.9) + rng.normal(0, 0.12, 3))
        # A fin (its plane through the bush's middle: broadside to whoever sees it on the outline) or across.
        b = rng.normal(0, 0.35) + (math.pi / 2 if k % 2 else 0.0)
        sd = unit(tang * math.cos(b) + out * math.sin(b))
        sd = unit(sd - axis * np.dot(sd, axis))
        base = p - axis * h * 0.4  # its foot inside the bush
        base[1] = max(base[1], 0.0)
        card(mb, rng, base, axis, sd, h, w, rect, nfn)
    return fit(mb, size)


def build_gorse_far(seed, size, kind, nseg=5):
    """The far twin: the dome in two dozen faces."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    H = size[1]
    dome(mb, rng, size[0] * 0.5, size[2] * 0.5, [(0.88, 0.0), (1.0, 0.36 * H), (0.6, 0.84 * H)], H, nseg, GS_CANOPY[kind], GS_PPM, 0.08, (0, 0), rng.uniform(0, 6.28))
    return fit(mb, size)


def _thrift_cards(mb, rng, size, kind, n, a0):
    for i in range(n):
        az = a0 + i * math.pi / n + rng.normal(0, 0.12)
        sd = np.array([math.cos(az), 0, math.sin(az)])
        off = np.array([-math.sin(az), 0, math.cos(az)]) * (rng.uniform(-0.12, 0.12) * size[0] if i >= 2 else 0.0)
        wd = (size[0] + size[2]) * 0.5 * (1.0 if i < 2 else 0.8)
        card_strip(mb, rng, [(off, sd * wd, 0.0), (off + UP * size[1] * (1.0 if i < 2 else 0.86), sd * wd, 1.0)], TH_SIDE[kind], mound_normal)


def build_thrift(seed, size, kind, ncard):
    """A cushion of thrift: the low dome of its leaves; the cushion from the side on `ncard` cards through it, the
    leaves' tips standing out of the dome all round, the heads on their stalks over it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, 6.28)
    hc = size[1] * 0.34  # the leaves' top
    dome(mb, rng, size[0] * 0.36, size[2] * 0.36, [(1.0, 0.0), (0.66, hc * 0.72)], hc, 6, TH_LEAVES[kind], TH_PPM, 0.1, (0, 0), a0)
    _thrift_cards(mb, rng, size, kind, ncard, a0)
    return fit(mb, size)


def build_thrift_far(seed, size, kind):
    """The far twin: the dome as a low pyramid, two crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, 6.28)
    dome(mb, rng, size[0] * 0.36, size[2] * 0.36, [(1.0, 0.0)], size[1] * 0.3, 4, TH_LEAVES[kind], TH_PPM * 0.6, 0.0, (0, 0), a0)
    _thrift_cards(mb, rng, size, kind, 2, a0)
    return fit(mb, size)


# Extents (x, y, z) of the models, metres.
SIZES = {"gorse_0": (2.3, 1.55, 2.1), "gorse_1": (1.6, 1.05, 1.45), "thrift_0": (0.42, 0.24, 0.4), "thrift_1": (0.3, 0.17, 0.28)}
FAR = {"gorse_0": (2.0, 1.36, 1.85), "gorse_1": (1.4, 0.92, 1.28), "thrift_0": (0.4, 0.23, 0.4), "thrift_1": (0.28, 0.16, 0.28)}
S = SIZES
PLANTS = {
    # name: (atlas, builder, triangle limit)
    "gorse_0": (ATLAS, lambda: build_gorse(6101, S["gorse_0"], 0, 8, 30, 10, (0.12, -0.08)), 150),
    "gorse_1": (ATLAS, lambda: build_gorse(6112, S["gorse_1"], 1, 7, 24, 8, (-0.25, 0.14), 0.16), 150),
    "thrift_0": (ATLAS, lambda: build_thrift(6201, S["thrift_0"], 0, 4), 28),
    "thrift_1": (ATLAS, lambda: build_thrift(6212, S["thrift_1"], 1, 4), 28),
    "gorse_0_far": (ATLAS, lambda: build_gorse_far(6121, FAR["gorse_0"], 0), 25),
    "gorse_1_far": (ATLAS, lambda: build_gorse_far(6122, FAR["gorse_1"], 1), 25),
    "thrift_0_far": (ATLAS, lambda: build_thrift_far(6221, FAR["thrift_0"], 0), 8),
    "thrift_1_far": (ATLAS, lambda: build_thrift_far(6222, FAR["thrift_1"], 1), 8),
}
ATLASES = {ATLAS: build_textures}
# model prefix: the cells of its leaves, for colours()
LEAVES = {"gorse_0": [GS_CANOPY[0]] + GS_SPRAY[0], "gorse_1": [GS_CANOPY[1]] + GS_SPRAY[1], "thrift_0": [TH_SIDE[0], TH_LEAVES[0]],
          "thrift_1": [TH_SIDE[1], TH_LEAVES[1]]}


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:  # sizes; a far twin a third of the near model at most, and about its size (tests/models_test.cpp)
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"])
        tris = j["accessors"][pr["indices"]]["count"] // 3
        size = pos.max(0) - pos.min(0)
        far = name.endswith("_far")
        near = name[:-4] if far else name
        want = np.array(FAR[near] if far else SIZES[near])
        bad = []
        if np.abs(size / want - 1).max() > 0.02:
            bad.append("size, not %s" % want.tolist())
        if far:
            nj, _ = bu.load_glb(os.path.join(MODEL_DIR, near + ".glb"))
            nt = nj["accessors"][nj["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            ns = np.array(SIZES[near])
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
            if abs(size[1] - ns[1]) > 0.2 * ns[1] or abs(size[0] - ns[0]) > 0.35 * ns[0]:
                bad.append("not the near model's size %s" % ns.tolist())
        print("%-14s %3d triangles %3d vertices  size %s  reach %.2f m  largest %.2f m%s" % (
            name, tris, len(pos), size.round(2).tolist(), float(np.hypot(pos[:, 0], pos[:, 2]).max()), float(size.max()),
            "".join("   FAIL: " + s for s in bad)))
        ok = ok and not bad
    return ok


def colours():
    """The mean colour (sRGB, averaged in linear light) of each plant's own leaves, for core/meshes.cpp's leafColour."""
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64) / 255
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
    for name, rects in LEAVES.items():
        px = np.concatenate([lin[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects])
        m = px.mean(0)
        s = np.where(m <= 0.0031308, m * 12.92, 1.055 * m ** (1 / 2.4) - 0.055)
        print('{"%s", 0x%02x%02x%02x},   // cut-out cover %.0f%%' % (name, *(int(round(v * 255)) for v in s),
                                                                 100 * np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in rects])))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
bm.GROUND[ATLAS] = (0.12, 0.15, 0.06, 1)  # cliff-top turf
ROWS = [  # (the models, the picture's height, the gap between them, the camera's elevation)
    (["gorse_0", "gorse_1", "gorse_0_far", "gorse_1_far"], 620, 0.5, 6.0),
]


def render_one(name, az=-58, el=None, suffix=""):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = name.startswith("thrift")
    sc = bm.ground(bu.stage((640, 640)), ATLAS)
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, az, (28 if small else 16) if el is None else el, fill=0.8)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_thrift(out):
    """The thrift and its far twins, close: they are a hand high."""
    import bpy
    bp.reset_scene()
    x, obs = 0.0, []
    for name in ("thrift_0", "thrift_1", "thrift_0", "thrift_1", "thrift_0_far", "thrift_1_far"):
        x += 0.28
        obs += bu.load_model(name, x=x, y=0.12 * math.sin(x * 9), rot=x * 2.0)
        x += 0.28
    sc = bm.ground(bu.stage((2000, 520), samples=40), ATLAS)
    bu.aim(sc, [0.0, -0.3, 0.0], [x, 0.3, 0.3], -90, 16, lens=85, fill=0.86)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


def render_lineup(out):
    """The gorse beside a 1.8 m figure, then its far twins; under them the thrift, close."""
    from PIL import Image
    rows = []
    for i, (names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/coast_row_%d.png" % i
        bm.render_row(names, path, (2000, h), gap, el, ATLAS)
        rows.append(Image.open(path).convert("RGB"))
    render_thrift("/tmp/coast_row_thrift.png")
    rows.append(Image.open("/tmp/coast_row_thrift.png").convert("RGB"))
    im = Image.new("RGB", (2000, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS]
    what = {a for a in args if a not in PLANTS and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names or n[:-4] in names  # noqa: E731
    if "textures" in what:
        build_textures()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name):
                mb = finish_plant(fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget of", limit)
                bp.export_model(name, atlas, mb)
    ok = "check" not in what or check()
    if "colours" in what:
        colours()
    if "previews" in what:
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        try:
            for name in PLANTS:
                if sel(name) and not name.endswith("_far") and "lineup" not in args:
                    render_one(name)
            if not names:
                render_lineup(os.path.join(PREV, "coast_lineup.png"))
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
