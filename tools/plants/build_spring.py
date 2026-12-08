# build_spring.py - the Spring woods: an English wood in late April and early May. The Autumn woods' four trees
# in their first leaf (the same shapes, tools/plants/build_autumn.py's TREES: pedunculate oak, spring_0: yellow-green,
# the youngest sprays tinged bronze; beech, spring_1: bright lime; field maple, spring_2: fresh mid green; hornbeam,
# spring_3: soft green), and what grows under and beside them:
#   bluebells (Hyacinthoides non-scripta, bluebell_0/1): a drift of them, arching stems hung with violet-blue bells
#     down one side, over strap-shaped dark leaves;
#   ramsons or wild garlic (Allium ursinum, ramsons_0/1): a clump of broad glossy leaves, umbels of white stars on
#     bare stalks over them;
#   cow parsley (Anthriscus sylvestris, cowparsley_0/1): a stand of thin branching stems, flat lacy white umbels on
#     top, ferny leaves below;
#   hawthorn in full blossom (Crataegus monogyna, "May", mayblossom_0/1): a small round tree at the glade's edge, a
#     dark twisted trunk under a crown that is more creamy white than green.
# One atlas, "spring", holds them all. The trees are build_broadleaf.py's Tree; the hawthorn is a trunk, limbs,
# clumps of spray cards and its whole crown on crossed cards; the rest are crossed and laid-back cards.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_spring.py              # textures + models + far + check + previews
#     python3 -I tools/plants/build_spring.py textures     # only the atlas
#     python3 -I tools/plants/build_spring.py models       # only the .glb files (needs the atlas)
#     python3 -I tools/plants/build_spring.py far          # the _far twins (the trees': tools/plants/textured_far.py's far_twin)
#     python3 -I tools/plants/build_spring.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_spring.py previews     # Cycles previews + the line-up + the woodland floor
#     python3 -I tools/plants/build_spring.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_spring.py models previews bluebell_0   # a name narrows models/far/previews
#
# Output (relative to the repo root):
#     game/assets/models/{spring_0..3,mayblossom_0/1,bluebell_0/1,ramsons_0/1,cowparsley_0/1}.glb and their _far.glb twins
#     game/assets/plants/textures/spring_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, spring_lineup.png, spring_floor.png
#
# Conventions as build_autumn.py (whose trees and helpers this imports): Y up, metres, origin at the base, one
# mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:spring", no images embedded,
# baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside [0,1]. The trees
# have nothing but the trunk below 1.5 m. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_autumn as ba  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, finish_cards, fit, ground_normal, rgb, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, _twig, bezier, clump, finish_plant, gnarl, paint_bark, sphere_dirs, tube  # noqa: E402
from build_broadleaf import Tree, draw_twigs, grow_spray, layered, leaf2, _fits  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "spring"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Top half: five bark strips (half the height of the Autumn woods': the tubes' V repeats twice as often) and a
# leaf spray for each tree (twig at the bottom centre; as big as the Autumn woods', which have two each).
SPECIES = ba.SPECIES
BARK = {s: (48 * i, 0, 48 * (i + 1), 512) for i, s in enumerate(SPECIES + ["may"])}
CELLS = {s: [(240 + 384 * (i % 2), 256 * (i // 2), 624 + 384 * (i % 2), 256 * (i // 2 + 1))] for i, s in enumerate(SPECIES)}
# Bottom half. Cow parsley: two stands from the side; hawthorn: its whole crown and two sprays in blossom.
CP_STAND = [(0, 512, 160, 768), (160, 512, 320, 768)]
MAY_WHOLE = (320, 512, 576, 768)
MAY_SPRAYS = [(576, 512, 800, 768), (800, 512, 1024, 768)]
# Bluebells: two drifts from the side. Ramsons: two clumps from the side, and one looked down on. Cow parsley:
# its ferny leaves, and two umbels looked down on.
BB_DRIFT = [(0, 768, 272, 896), (0, 896, 272, 1024)]
RS_SIDE = [(272, 768, 496, 944), (496, 768, 720, 944)]
RS_TOP = (720, 768, 976, 1024)
CP_LEAVES = (272, 944, 496, 1024)
CP_UMBEL = [(496, 944, 576, 1024), (576, 944, 656, 1024)]


def dot(cv, p, r, c, hamp=0.6, rough=0.6, hbase=0.0):
    cv.capsule(p, p, r, r, c, c, hamp=hamp, rough=rough, shade=0.0, hbase=hbase)


# ----------------------------------------------------------------------------------------------
# painting: the trees in first leaf (the Autumn woods' sprays, other colours)
# ----------------------------------------------------------------------------------------------
def oak_col(rng, shaded):  # yellow-olive, the youngest leaves still bronze
    return ba.palette(rng, shaded, [rgb(124, 148, 40), rgb(154, 176, 48), rgb(180, 194, 60), rgb(198, 206, 80)],
                      [(0.12, rgb(188, 152, 70)), (0.04, rgb(172, 124, 62)), (0.08, rgb(104, 134, 44))])


def beech_col(rng, shaded):  # the brightest: lime, thin enough for the sun to come through
    return ba.palette(rng, shaded, [rgb(122, 168, 40), rgb(150, 192, 50), rgb(172, 206, 62), rgb(190, 216, 84)],
                      [(0.06, rgb(112, 150, 42)), (0.04, rgb(200, 206, 96))])


def maple_col(rng, shaded):  # fresh mid green, a few yellowish or red-flushed yet
    return ba.palette(rng, shaded, [rgb(96, 152, 44), rgb(120, 174, 52), rgb(146, 190, 66)],
                      [(0.1, rgb(160, 184, 70)), (0.04, rgb(164, 150, 64))])


def hornbeam_col(rng, shaded):  # soft, a little grey in its green
    return ba.palette(rng, shaded, [rgb(108, 158, 60), rgb(132, 178, 74), rgb(156, 194, 94)],
                      [(0.08, rgb(160, 186, 96)), (0.05, rgb(86, 126, 52))])


def paint_trees(cv, rng):
    b = BARK
    # (the barks as build_autumn.py's)
    paint_bark(cv, rng, b["oak"], rgb(46, 40, 34), rgb(96, 86, 72), rgb(136, 126, 108), 9.0, 0, 0.6, warm=rgb(104, 108, 78), plates=0.35)
    paint_bark(cv, rng, b["beech"], rgb(100, 102, 98), rgb(138, 140, 134), rgb(168, 170, 162), 4.0, 0, 0.12, warm=rgb(150, 164, 132))
    ba.soften(cv, b["beech"], 0.35)
    paint_bark(cv, rng, b["maple"], rgb(70, 58, 46), rgb(126, 108, 88), rgb(164, 148, 124), 7.0, 0, 0.45, warm=rgb(150, 122, 92), plates=0.2)
    paint_bark(cv, rng, b["hornbeam"], rgb(76, 78, 74), rgb(122, 124, 118), rgb(178, 180, 172), 15.0, 0, 0.14, warm=rgb(140, 150, 122))
    ba.soften(cv, b["hornbeam"], 0.5)
    # hawthorn: dark brown, in narrow twisting ridges
    paint_bark(cv, rng, b["may"], rgb(30, 25, 23), rgb(70, 60, 52), rgb(108, 98, 86), 7.0, 1, 0.55, warm=rgb(98, 100, 74))
    # The oak, the maple and the hawthorn photo-scanned, as build_autumn.py's (V twice as often here).
    bu.scan_bark(cv, b["oak"], "jolcham_oak_bark_01", 0.65, 2 * math.pi * 0.2)
    bu.scan_bark(cv, b["maple"], "bark_willow_02", 0.8, 2 * math.pi * 0.14)
    bu.scan_bark(cv, b["may"], "bark_willow", 0.8, 2 * math.pi * 0.17)
    saved = ba.oak_col, ba.maple_col  # (build_autumn's oak and maple painters look their colours up by these names)
    ba.oak_col, ba.maple_col = oak_col, maple_col
    try:
        for rect in CELLS["oak"]:
            ba.paint_oak(cv, rng, rect)
        for rect in CELLS["maple"]:
            ba.paint_maple(cv, rng, rect)
    finally:
        ba.oak_col, ba.maple_col = saved
    for rect in CELLS["beech"]:  # silky, the veins faint
        ba.paint_ranked(cv, rng, rect, beech_col, 0.62, 0.08, 7, (0.34, 0.46), (rgb(74, 64, 56), rgb(104, 92, 78)))
    for rect in CELLS["hornbeam"]:  # narrower, pleated along its many veins
        ba.paint_ranked(cv, rng, rect, hornbeam_col, 0.52, 0.18, 11, (0.46, 0.58), (rgb(62, 58, 54), rgb(92, 86, 76)), llen=(22, 31))


# ----------------------------------------------------------------------------------------------
# painting: hawthorn in blossom
# ----------------------------------------------------------------------------------------------
def may_green(rng, shaded):
    c = _mix(rgb(62, 108, 36), rgb(120, 162, 56), rng.random() ** 1.1)
    return c * (0.64 if shaded else 1.0) * rng.uniform(0.92, 1.08)


def may_leaf(cv, rng, p, a, ln, shaded, rect):
    """A hawthorn leaf: small, cut into three to five blunt lobes."""
    if not _fits(p, a, ln, rect, 3):
        return
    c, hb = may_green(rng, shaded), 0.0 if shaded else 1.0
    kw = dict(peak=0.9, pw=0.65, hamp=0.8, rough=0.5, shade=0.16, rib=0.18, hbase=hb)
    for sg in (-1, 1):
        leaf2(cv, p, a + sg * rng.uniform(0.95, 1.2), ln * 0.5, ln * 0.3, c * 0.96, **kw)
        leaf2(cv, p + _dir(a) * ln * 0.22, a + sg * rng.uniform(0.55, 0.8), ln * 0.6, ln * 0.32, c, **kw)
    leaf2(cv, p, a, ln, ln * 0.46, c * 1.03, **kw)


def may_flower(cv, rng, c, r, k, hb):
    """One flower: five round creamy petals about a greenish eye, a few pink-brown anthers on it."""
    white = _mix(rgb(232, 230, 214), rgb(250, 248, 238), rng.random()) * k
    a0 = rng.uniform(0, 6.28)
    for i in range(5):
        a = a0 + i * 2 * math.pi / 5
        dot(cv, c + _dir(a) * r * 0.52, r * 0.47, white * rng.uniform(0.96, 1.0), hamp=0.8, rough=0.55, hbase=hb)
    dot(cv, c, r * 0.24, rgb(186, 190, 112) * k, hamp=0.5, rough=0.6, hbase=hb + 0.6)
    for _ in range(3):
        dot(cv, c + rng.normal(0, r * 0.2, 2), r * 0.09, rgb(150, 96, 92) * k, hamp=0.3, rough=0.6, hbase=hb + 0.9)


def may_corymb(cv, rng, c, n, r, rect, k=1.0, hb=1.6, fr=4.4):
    """A flat-topped bunch of flowers."""
    for _ in range(n):
        q = np.array(c) + rng.normal(0, r * 0.5, 2)
        if _inside(q, rect, fr + 2):
            may_flower(cv, rng, q, fr * rng.uniform(0.85, 1.1), k * rng.uniform(0.9, 1.0), hb)


def paint_may_spray(cv, rng, rect):
    """A spray of hawthorn in May: crooked dark twigs, small lobed leaves, and bunch on bunch of blossom over them."""
    segs, nodes = grow_spray(rng, rect, 6, 1.0, 0.84, 8.0, 0.2, (0.5, 0.34), 4.2, margin=8, lump=0.2, turn=(0.5, 1.1), spread=50.0)
    leaves, bunches = [], []
    for q, a, depth, i, f in nodes:
        if i == -1:
            for da in (-1.1, -0.4, 0.4, 1.1):
                leaves.append((q, a + da + rng.normal(0, 0.2), rng.uniform(10, 14)))
            bunches.append(q + rng.normal(0, 2.0, 2))
        elif f > 0.12 or depth:
            for sg in (-1, 1):
                leaves.append((q + rng.normal(0, 1.5, 2), a + sg * rng.uniform(0.5, 1.4), rng.uniform(10, 14.5)))
            if rng.random() < 0.17:
                bunches.append(q + _dir(a + rng.choice((-1, 1)) * 1.3) * rng.uniform(4, 10))
    back, front = layered(rng, leaves, None, 0.42)
    for (q, a, ln), _ in back:
        may_leaf(cv, rng, q, a, ln, True, rect)
    draw_twigs(cv, rng, segs, rgb(46, 38, 34), rgb(86, 72, 62))
    order = rng.permutation(len(bunches))
    for i in order[:len(bunches) // 4]:  # some of the blossom behind the leaves, in their shade
        may_corymb(cv, rng, bunches[i], int(rng.integers(6, 10)), 11, rect, k=0.84, hb=0.6)
    for (q, a, ln), _ in front:
        may_leaf(cv, rng, q, a, ln, False, rect)
    for i in order[len(bunches) // 4:]:
        may_corymb(cv, rng, bunches[i], int(rng.integers(7, 12)), 11, rect)


def may_shape(u, v, ph):
    """Whether (u across, v up; both 0..1) is in the crown seen from the side: a lumpy dome, flatter underneath."""
    dx, dy = (u - 0.5) / 0.48, (v - 0.5) / (0.48 if v > 0.5 else 0.5)
    th = math.atan2(dy, dx)
    rr = 1 - 0.13 * (0.5 + 0.5 * math.sin(3 * th + ph[0])) - 0.09 * (0.5 + 0.5 * math.sin(7 * th + ph[1]))
    if dy < 0:
        rr *= 1 - 0.25 * abs(dy) ** 2 * (0.5 + 0.5 * math.sin(9 * u + ph[2]))  # ragged underneath
    return math.hypot(dx, dy) < rr


def paint_may_whole(cv, rng, rect):
    """The whole crown from the side: limbs through it, small leaves, and the blossom in drifts along every bough."""
    x0, by = rect[0] + 4, rect[3] - 3
    w, h = rect[2] - rect[0] - 8, rect[3] - rect[1] - 6
    ph = rng.uniform(0, 6.28, 3)
    at = lambda u, v: np.array([x0 + u * w, by - v * h])
    foot = at(0.5, 0.0)
    for u, v in ((0.14, 0.5), (0.32, 0.8), (0.5, 0.9), (0.7, 0.78), (0.88, 0.52)):  # the limbs
        mid = _twig(cv, rng, foot, at(0.5 + (u - 0.5) * 0.5, v * 0.55), 6.0, 3.6, rgb(40, 33, 30), rgb(78, 66, 58), wig=0.05)
        _twig(cv, rng, mid, at(u, v), 3.6, 1.4, rgb(46, 38, 34), rgb(84, 70, 60), wig=0.07)
    pts = []
    while len(pts) < int(w * h * 0.03):
        u, v = rng.random(), rng.random()
        if may_shape(u, v, ph):
            pts.append((at(u, v), u, v))
    for p, u, v in pts:  # the dark of the crown's inside
        if _inside(p, rect, 7) and rng.random() < 0.7:
            dot(cv, p + rng.normal(0, 2.0, 2), rng.uniform(3.0, 5.2), _mix(rgb(34, 56, 22), rgb(60, 92, 36), rng.random()), hamp=0.4, rough=0.7)
    for p, u, v in pts:  # leaves
        lit = float(np.clip(0.25 + 0.75 * v + rng.normal(0, 0.15), 0, 1))
        c = may_green(rng, False) * (0.75 + 0.4 * lit)
        a = float(rng.normal(0, 1.2))
        for da in (-0.9, 0.0, 0.9):
            ln = rng.uniform(5.5, 8.0)
            if _fits(p, a + da, ln, rect, 3):
                leaf2(cv, p, a + da, ln, ln * 0.55, c * rng.uniform(0.92, 1.08), peak=0.9, pw=0.6, hamp=0.8, rough=0.5, hbase=0.5 + lit)
    boughs = []  # the blossom: sprays of it lying along the boughs, thick on the crown's outside
    while len(boughs) < 170:
        u, v = rng.random(), rng.random()
        if may_shape(u, v, ph) and may_shape(0.5 + (u - 0.5) * 1.06, 0.5 + (v - 0.5) * 1.06, ph):
            boughs.append((u, v))
    for u, v in boughs:
        p = at(u, v)
        a = float(np.clip((u - 0.5) * 3.2, -1.5, 1.5) + rng.normal(0, 0.5))
        lit = float(np.clip(0.3 + 0.7 * v + rng.normal(0, 0.1), 0, 1))
        for j in range(int(rng.integers(4, 8))):
            c = p + _dir(a) * (j - 3) * 4.6 + rng.normal(0, 1.6, 2)
            if not _inside(c, rect, 6):
                continue
            for _ in range(int(rng.integers(5, 9))):
                q = c + rng.normal(0, 2.2, 2)
                dot(cv, q, rng.uniform(1.6, 2.5), _mix(rgb(226, 226, 208), rgb(250, 248, 238), rng.random()) * (0.7 + 0.3 * lit), hamp=0.7,
                    rough=0.55, hbase=1.6 + lit)


# ----------------------------------------------------------------------------------------------
# painting: bluebells
# ----------------------------------------------------------------------------------------------
def bell_col(rng, k=1.0):
    """Violet-blue: neither pink nor navy."""
    return _mix(rgb(92, 82, 190), rgb(134, 124, 226), rng.random()) * k * rng.uniform(0.94, 1.06)


def strap(cv, rng, base, a, ln, w, col, rect, droop, rough=0.34):
    """A strap-shaped leaf from `base`: keeled, glossy, arching over towards its tip by `droop` radians."""
    n, p = 10, np.array(base, float)
    for i in range(n):
        f0, f1 = i / n, (i + 1) / n
        q = p + _dir(a) * ln / n
        if not _inside(q, rect, 2):
            break
        r0, r1 = (w * 0.5 * (1 - f ** 2.4) * min(1.0, 0.55 + 2 * f) + 0.5 for f in (f0, f1))
        cv.capsule(p, q, r0, r1, col * (0.86 + 0.22 * f0), col * (0.86 + 0.22 * f1), hamp=1.0, rough=rough, shade=0.32, hbase=0.2)
        a += droop / n * (0.4 + 1.4 * f0)
        p = q


def bluebell_stem(cv, rng, base, h, side, rect, k=1.0, s=1.0):
    """A flowering stem `h` pixels tall: upright, then arching over to `side` (+-1) under its bells, which hang
    down that side, open below and in bud at the tip."""
    lean = rng.normal(0, 0.07)
    n = 14
    pts, heads = [np.array(base, float)], [lean]
    for i in range(n):
        f = (i + 1) / n
        a = lean + side * 1.35 * f ** 3.2
        pts.append(pts[-1] + _dir(a) * h / n)
        heads.append(a)
    lo, hi = rgb(74, 118, 56) * k, _mix(rgb(88, 104, 96), rgb(86, 80, 150), 0.6) * k
    for i in range(n):
        if not _inside(pts[i + 1], rect, 2):
            return
        w0, w1 = (1.5 * s * (1 - 0.45 * j / n) for j in (i, i + 1))
        cv.capsule(pts[i], pts[i + 1], w0, w1, _mix(lo, hi, (i / n) ** 1.5), _mix(lo, hi, ((i + 1) / n) ** 1.5), hamp=1.1, rough=0.5, shade=0.25, hbase=0.4)
    nb = int(rng.integers(7, 12))
    for j in range(nb):  # from the lowest bell up
        g = j / (nb - 1)
        t = (0.5 + 0.5 * g ** 0.9) * n
        i = min(int(t), n - 1)
        p = _mix(pts[i], pts[i + 1], t - i)
        bud = max(0.0, (g - 0.8) / 0.2)
        pa = side * rng.uniform(1.3, 1.9)  # the pedicel, out to the side
        q = p + _dir(pa) * rng.uniform(2.0, 3.6) * s
        ba_ = side * (rng.uniform(2.35, 2.9) - 1.3 * bud) + rng.normal(0, 0.1)  # the bell nods; the buds at the tip still point out
        ln = (10.5 - 4.5 * bud) * s * rng.uniform(0.9, 1.1)
        if not _inside(q + _dir(ba_) * (ln + 2), rect, 2):
            continue
        col = _mix(bell_col(rng, k), rgb(92, 104, 150) * k, bud * 0.5)
        cv.capsule(p, q, 0.7 * s, 0.6 * s, hi, col, hamp=0.6, rough=0.5)
        leaf2(cv, q - _dir(ba_) * ln * 0.12, ba_, ln, ln * 0.5, col, peak=1.7, pw=0.5, hamp=1.3, rough=0.42, shade=0.22, rib=0.25, hbase=1.0)
        if bud < 0.4:  # the mouth: the tips of the petals curled back, paler
            tip = q + _dir(ba_) * ln * 0.9
            for sg in (-1, 1):
                dot(cv, tip + _dir(ba_ + sg * 1.5) * ln * 0.22, 1.25 * s, _mix(col, rgb(170, 168, 240) * k, 0.6), hamp=0.5, rough=0.42, hbase=1.6)


def bb_leaf_col(rng, k=1.0):
    return _mix(rgb(34, 86, 34), rgb(72, 134, 52), rng.random() ** 1.2) * k * rng.uniform(0.93, 1.07)


def paint_bluebells(cv, rng, rect, nback, nfront):
    """A drift from the side: strap leaves arching every way from the ground, stems in flower standing through them,
    the further ones dimmer; thinning out towards the cell's sides."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 2
    hw, H = (rect[2] - rect[0]) * 0.5, rect[3] - rect[1] - 6

    def place():
        u = float(np.clip(rng.normal(0, 0.5), -1, 1))
        return u, np.array([cx + u * (hw - 15), by])

    def leaves(n, k):
        for _ in range(n):
            u, b = place()
            a = float(np.clip(rng.normal(0, 0.55), -1.3, 1.3))
            strap(cv, rng, b + np.array([rng.normal(0, 2), 0.0]), a, rng.uniform(0.4, 0.74) * H * (1 - 0.25 * u * u), rng.uniform(5.0, 7.5),
                  bb_leaf_col(rng, k), rect, (1 if a > 0 else -1) * rng.uniform(0.3, 1.5))

    def stems(n, k, s):
        for u, b in sorted((place() for _ in range(n)), key=lambda t: -abs(t[0])):
            bluebell_stem(cv, rng, b, H * rng.uniform(0.66, 0.98) * (1 - 0.3 * u * u) * (0.9 if s < 1 else 1.0), 1 if rng.random() < 0.5 else -1,
                          rect, k, s)
    leaves(34, 0.62)
    stems(nback, 0.74, 0.86)
    leaves(26, 1.0)
    stems(nfront, 1.0, 1.0)


# ----------------------------------------------------------------------------------------------
# painting: ramsons
# ----------------------------------------------------------------------------------------------
def rs_col(rng, k=1.0):
    return _mix(rgb(26, 84, 30), rgb(62, 136, 46), rng.random() ** 1.1) * k * rng.uniform(0.93, 1.07)


def rs_leaf(cv, rng, p, a, ln, w, k, rect, hb=0.0):
    """A broad lance-shaped leaf on its stalk: deep green, glossy (a streak of the sky down one side of the midrib)."""
    if not (_inside(p + _dir(a) * ln, rect, 4) and _inside(p + _dir(a) * ln * 0.5, rect, w * 0.5 + 2)):
        return False
    col = rs_col(rng, k)
    leaf2(cv, p, a, ln, w, col, peak=0.8, pw=0.8, hamp=1.2, rough=0.26, shade=0.3, rib=0.22, hbase=hb)
    sg = 1 if rng.random() < 0.5 else -1
    q = p + _dir(a) * ln * 0.2 + _dir(a + sg * 1.57) * w * 0.16
    leaf2(cv, q, a + sg * 0.04, ln * 0.62, w * 0.16, _mix(col, rgb(150, 196, 132) * k, 0.55), peak=0.9, pw=0.9, hamp=0.3, rough=0.16, shade=0.0,
          rib=0.0, hbase=hb + 1.0)
    return True


def star(cv, rng, c, r, k=1.0, hb=2.0):
    """A ramsons flower: six narrow white petals about a green eye."""
    a0 = rng.uniform(0, 1.05)
    white = _mix(rgb(232, 236, 226), rgb(252, 252, 246), rng.random()) * k
    for i in range(6):
        leaf2(cv, c, a0 + i * math.pi / 3, r, r * 0.46, white, peak=0.8, pw=0.8, hamp=0.6, rough=0.5, shade=0.08, rib=0.0, hbase=hb)
    dot(cv, c, r * 0.22, rgb(150, 184, 96) * k, hamp=0.4, rough=0.5, hbase=hb + 0.6)


def rs_umbel(cv, rng, c, r, rect, half=True, k=1.0):
    """An umbel of stars on thin stalks from `c`: a dome seen from the side (`half`), or a ring looked down on."""
    n = int(rng.integers(9, 14))
    for i in range(n):
        a = rng.uniform(-1.45, 1.45) if half else rng.uniform(0, 6.28)
        q = np.array(c) + _dir(a) * r * (rng.uniform(0.55, 1.0) if half else math.sqrt(rng.uniform(0.02, 1.0)))
        if not _inside(q, rect, 7):
            continue
        cv.capsule(c, q, 0.6, 0.5, rgb(120, 156, 84) * k, rgb(132, 168, 92) * k, hamp=0.5, rough=0.5, hbase=1.5)
        star(cv, rng, q, rng.uniform(5.0, 6.4), k * rng.uniform(0.92, 1.0))


def paint_ramsons_side(cv, rng, rect, numbel):
    """A clump from the side: plants of two or three leaves each along the ground, fanning; flower stalks over them."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 2
    hw, H = (rect[2] - rect[0]) * 0.5, rect[3] - rect[1]
    items = []
    for layer, (n, k) in enumerate(((9, 0.6), (8, 1.0))):
        for j in range(n):
            b = np.array([cx + (j + rng.uniform(0.2, 0.8) - n / 2) / n * 2 * (hw - 30), by])
            for _ in range(int(rng.integers(2, 4))):
                a = float(np.clip(rng.normal(0, 0.8) + 0.6 * (b[0] - cx) / hw, -1.4, 1.4))
                items.append((layer, b, a, rng.uniform(16, 34), rng.uniform(0.5, 0.68) * H * (1 - 0.3 * abs(a)), k))
    for layer, b, a, st, ln, k in sorted(items, key=lambda t: (t[0], -abs(t[2]))):
        q = b + _dir(a) * st
        if _inside(q, rect, 3) and rs_leaf(cv, rng, q, a + rng.normal(0, 0.12), ln, ln * rng.uniform(0.28, 0.36), k, rect, hb=float(layer)):
            cv.capsule(b, q + _dir(a) * 4, 2.0, 1.6, rgb(120, 150, 96) * k, rgb(70, 124, 52) * k, hamp=0.9, rough=0.4, shade=0.25, hbase=float(layer))
    for j in range(numbel):
        b = np.array([cx + (j + rng.uniform(0.25, 0.75) - numbel / 2) / numbel * 2 * (hw - 44), by])
        top = b + np.array([rng.normal(0, 9), -H * rng.uniform(0.74, 0.86)])
        ba.stalk_to(cv, rng, b, top, 1.5, 1.0, bow=0.05)
        rs_umbel(cv, rng, top, rng.uniform(13, 16), rect)


def paint_ramsons_top(cv, rng, rect):
    """Looked down on: rosettes of leaves lapping over one another to a ragged edge, umbels open above them."""
    c0 = np.array([(rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5])
    R = (rect[2] - rect[0]) * 0.5
    for layer, (n, k, reach) in enumerate(((16, 0.55, 0.62), (11, 0.8, 0.56), (8, 1.0, 0.5))):
        for j in range(n):
            th = rng.uniform(0, 6.28)
            c = c0 + _dir(th) * R * reach * math.sqrt(rng.random())
            a0 = rng.uniform(0, 6.28)
            for i in range(3):
                a = a0 + i * 2.1 + rng.normal(0, 0.25)
                ln = rng.uniform(56, 84)
                rs_leaf(cv, rng, c + _dir(a) * 7, a, ln, ln * rng.uniform(0.3, 0.38), k * rng.uniform(0.9, 1.0), rect, hb=float(layer))
    kept = []
    while len(kept) < 6:
        p = c0 + _dir(rng.uniform(0, 6.28)) * R * 0.62 * math.sqrt(rng.random())
        if all(np.linalg.norm(p - q) > 44 for q in kept):
            kept.append(p)
            rs_umbel(cv, rng, p, rng.uniform(14, 17), rect, half=False)


# ----------------------------------------------------------------------------------------------
# painting: cow parsley
# ----------------------------------------------------------------------------------------------
def cp_green(rng, k=1.0):
    return _mix(rgb(60, 112, 44), rgb(108, 160, 66), rng.random()) * k * rng.uniform(0.93, 1.07)


def ferny(cv, rng, p, a, ln, rect, k=1.0, hb=0.0):
    """A cow parsley leaf: a triangle cut two and three times into small toothed segments."""
    col = cp_green(rng, k)
    n, prev = 7, np.array(p, float)
    sweep = rng.normal(0, 0.3)
    for i in range(1, n + 1):
        f = i / n
        aa = a + sweep * f
        q = prev + _dir(aa) * ln / n
        if not _inside(q, rect, 3):
            break
        cv.capsule(prev, q, 1.0, 0.8, col * 0.9, col * 0.9, hamp=0.8, rough=0.6, hbase=hb)
        pl = ln * 0.46 * (1 - f) ** 0.8 + 3
        for sg in (-1, 1):
            a2 = aa + sg * rng.uniform(0.85, 1.2)
            m, pp = max(2, int(pl / 4.5)), q
            for j in range(m):
                qq = pp + _dir(a2) * pl / m
                if not _inside(qq, rect, 3):
                    break
                for s2 in (-1, 1):
                    cv.leaf(pp, a2 + s2 * 0.95, max(3.6, pl * 0.3 * (1 - j / m) + 2.6), 2.8, col * (1 + rng.normal(0, 0.07)), hamp=0.8, rough=0.55,
                            shade=0.2, rib=0.1)
                pp = qq
            cv.leaf(pp, a2, 4.6, 2.8, col, hamp=0.8, rough=0.55)
        prev = q


def cp_white(rng, k=1.0):
    return _mix(rgb(226, 230, 214), rgb(250, 250, 242), rng.random()) * k


def umbel_side(cv, rng, c, r, rect, k=1.0):
    """A compound umbel from the side and a little above: rays fanning from the stem's end to a flat, lacy top."""
    n = int(rng.integers(10, 15))
    for x in sorted(rng.uniform(-1, 1, n), key=abs, reverse=True):
        tip = np.array(c) + np.array([x * r, -r * (0.66 - 0.26 * x * x) + rng.normal(0, 0.8)])
        if not _inside(tip, rect, 5):
            continue
        cv.capsule(c, tip, 0.65, 0.5, rgb(104, 142, 70) * k, rgb(128, 164, 88) * k, hamp=0.5, rough=0.6, hbase=0.5)
        for _ in range(int(rng.integers(6, 10))):
            dot(cv, tip + rng.normal(0, 1.0, 2) * np.array([r * 0.13, r * 0.07]), rng.uniform(1.15, 1.65), cp_white(rng, k * (1 - 0.1 * abs(x))),
                hamp=0.8, rough=0.55, hbase=1.2)


def umbel_top(cv, rng, rect):
    """An umbel looked down on: a dozen and more small umbels on rays from the middle, daylight between them."""
    c = np.array([(rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5])
    R = (rect[2] - rect[0]) * 0.5 - 7
    n = 16
    for i in range(n):
        ring = i >= 5
        a = (i + rng.uniform(-0.3, 0.3)) * (2 * math.pi / (n - 5) if ring else 2 * math.pi / 5)
        tip = c + _dir(a) * R * (rng.uniform(0.74, 1.0) if ring else rng.uniform(0.3, 0.5))
        cv.capsule(c, tip, 0.7, 0.55, rgb(104, 142, 70), rgb(128, 164, 88), hamp=0.5, rough=0.6)
        for _ in range(int(rng.integers(8, 12))):
            q = tip + rng.normal(0, 2.3, 2)
            if _inside(q, rect, 3):
                dot(cv, q, rng.uniform(1.3, 1.8), cp_white(rng), hamp=0.8, rough=0.55, hbase=1.2)


def paint_cp_stand(cv, rng, rect):
    """A stand from the side: ribbed stems forking twice or thrice, an umbel at every end; leaves on the lower half."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 2
    H = rect[3] - rect[1]
    ends, nodes = [], []

    def grow(p, a, ln, w, depth):
        n = max(3, int(ln / 14))
        for i in range(n):
            a += rng.normal(0, 0.05) - 0.06 * a
            q = p + _dir(a) * ln / n
            if not _inside(q, rect, 12):
                break
            w1 = w * (1 - 0.3 / n)
            cv.capsule(p, q, w * 0.5, w1 * 0.5, rgb(84, 122, 56), rgb(116, 150, 74), hamp=1.2, rough=0.6, shade=0.3, hbase=0.3)
            p, w = q, w1
            f = (i + 1) / n
            if depth < 2 and 0.3 < f < 0.85 and rng.random() < (0.55 if depth == 0 else 0.35):
                sg = 1 if rng.random() < 0.5 else -1
                grow(p.copy(), a + sg * rng.uniform(0.4, 0.75), ln * (1 - f) * rng.uniform(0.8, 1.2) + 26, w * 0.75, depth + 1)
            if depth == 0 and f < 0.5:
                nodes.append((p.copy(), a))
        ends.append((p, depth))

    for j in range(4):
        grow(np.array([cx + (j - 1.5) * 20 + rng.normal(0, 4), by]), (j - 1.5) * 0.13 + rng.normal(0, 0.05), H * rng.uniform(0.66, 0.9), 3.2, 0)
    for j in range(5):  # the leaves: from the ground and the lower stem
        b = np.array([cx + rng.normal(0, 16), by])
        a = rng.uniform(0.25, 1.1) * (1 if rng.random() < 0.5 else -1)
        ferny(cv, rng, b, a, rng.uniform(40, 78), rect, 0.78 if j < 2 else 1.0)
    for p, a in nodes:
        if rng.random() < 0.6:
            ferny(cv, rng, p, a + rng.uniform(0.7, 1.3) * (1 if rng.random() < 0.5 else -1), rng.uniform(34, 52), rect, hb=0.5)
    for p, depth in sorted(ends, key=lambda t: t[0][1]):
        umbel_side(cv, rng, p, rng.uniform(13, 17) * (1.0 if depth else 1.1), rect)


def paint_cp_leaves(cv, rng, rect):
    """The leaves by themselves, low and wide."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 2
    hw = (rect[2] - rect[0]) * 0.5
    for j in range(9):
        b = np.array([cx + rng.uniform(-0.4, 0.4) * hw, by])
        a = float(np.clip(rng.normal(0, 0.8) + 1.4 * (b[0] - cx) / hw, -1.35, 1.35))
        ferny(cv, rng, b, a, rng.uniform(34, 74) * (1.0 if abs(a) > 0.6 else 0.85), rect, 0.72 if j < 3 else 1.0)


def build_spring_textures():
    rng = np.random.default_rng(9901)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_trees(cv, rng)
    for rect in MAY_SPRAYS:
        paint_may_spray(cv, rng, rect)
    paint_may_whole(cv, rng, MAY_WHOLE)
    paint_bluebells(cv, rng, BB_DRIFT[0], 15, 17)
    paint_bluebells(cv, rng, BB_DRIFT[1], 13, 15)
    paint_ramsons_side(cv, rng, RS_SIDE[0], 4)
    paint_ramsons_side(cv, rng, RS_SIDE[1], 2)
    paint_ramsons_top(cv, rng, RS_TOP)
    for rect in CP_STAND:
        paint_cp_stand(cv, rng, rect)
    paint_cp_leaves(cv, rng, CP_LEAVES)
    for rect in CP_UMBEL:
        umbel_top(cv, rng, rect)
    finish_cards(cv, ATLAS, 1.1)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
FLOOR = 1.56  # the trees' boughs and leaves keep above this: nothing but trunk below 1.5 m


def _lift(mb, n0, floor):
    """Raise the vertices added since n0 so that none is below `floor`."""
    lo = min(v[1] for v in mb.verts[n0:])
    if lo < floor:
        mb.verts[n0:] = [(x, y + floor - lo, z) for x, y, z in mb.verts[n0:]]


def _crown(mb, floor, height):
    """Squeeze what is above `floor` to end at `height`, so that fit() leaves the floor where it is."""
    hi = max(v[1] for v in mb.verts)
    k = (height - floor) / (hi - floor)
    mb.verts = [(x, floor + (y - floor) * k if y > floor else y, z) for x, y, z in mb.verts]
    return mb


def build_may(seed, size, nclump, far=False):
    """A hawthorn in the shelter of the wood's edge: a short twisted trunk, a few crooked limbs, a round crown: its
    whole side on crossed cards, clumps of blossoming sprays all over it. The far twin is the stem and three cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    W, H, D = size
    head = np.array([rng.normal(0, 0.08), FLOOR + 0.04, rng.normal(0, 0.08)])
    C = np.array([head[0], FLOOR + (H - FLOOR) * 0.52, head[2]])
    ax = np.array([W * 0.5, (H - FLOOR) * 0.5, D * 0.5])
    cn = lambda p: unit(unit((np.asarray(p) - C) / ax + 1e-6) * 0.75 + UP * 0.5)
    pts = gnarl(rng, bezier(np.zeros(3), np.array([0.12, 0.55 * FLOOR, -0.08]), head, 3), 0.05)
    if far:
        tube(mb, [pts[0], pts[-1]], [0.14, 0.09], 3, BARK["may"], 0.8, ground=True)
    else:
        tube(mb, pts, [0.17, 0.13, 0.115, 0.1], 4, BARK["may"], 0.8, twist=0.9, ground=True, v0=rng.uniform(0, 1))
    a0 = rng.uniform(0, math.pi)
    ncross = 3 if far else 2
    for i in range(ncross):
        az = a0 + i * math.pi / ncross
        side = np.array([math.cos(az), 0, math.sin(az)])
        wide = side * (W * abs(side[0]) + D * abs(side[2])) * 0.97
        foot = np.array([head[0], FLOOR, head[2]])
        card_strip(mb, rng, [(foot, wide, 0.0), (foot + UP * (H - FLOOR), wide, 1.0)], MAY_WHOLE, cn)
    if far:
        return fit(mb, size)
    for i in range(3):  # the limbs
        az = a0 + 0.5 + i * 2.1 + rng.normal(0, 0.2)
        out = np.array([math.cos(az), 0, math.sin(az)])
        end = C + out * ax * rng.uniform(0.4, 0.55) + UP * rng.uniform(-0.1, 0.35) * ax[1]
        mid = head + (end - head) * 0.45 + UP * rng.uniform(0.15, 0.4)
        tube(mb, gnarl(rng, bezier(head - UP * 0.08, mid, end, 2), 0.05), [0.075, 0.05, 0.02], 3, BARK["may"], 0.8, twist=0.9)
    for d in sphere_dirs(rng, nclump, -28, 85):
        c = C + d * ax * rng.uniform(0.56, 0.74)
        s = rng.uniform(1.25, 1.5) * (W + D) / 8.6
        n0 = len(mb.verts)
        clump(mb, rng, c, unit(d + UP * 0.3), s, MAY_SPRAYS, cn, cap=True, cross=2)
        _lift(mb, n0, FLOOR)
    return fit(_crown(mb, FLOOR, H), size)


def _aspect(rect):
    return (rect[2] - rect[0]) / (rect[3] - rect[1])


def cover_normal(p, fwd=(0, 0, 0)):
    return ground_normal(p, fwd)


def stand_cards(mb, rng, size, cells, npos, spread, scale=(0.8, 1.0), lean=(4, 22), wide=1.0):
    """`npos` crossed pairs of upright cards over the footprint (golden-angle spiral out to `spread` of it),
    each leaning a little outward."""
    rx, rz = size[0] * 0.5 * spread, size[2] * 0.5 * spread
    a0 = rng.uniform(0, 6.28)
    for k in range(npos):
        r = math.sqrt((k + 0.5) / npos) if npos > 1 else 0.0
        th = a0 + k * 2.39996 + rng.normal(0, 0.15)
        b = np.array([rx * r * math.cos(th), 0, rz * r * math.sin(th)])
        psi = rng.uniform(0, math.pi)
        for c in range(2):
            ps = psi + c * (math.pi / 2 + rng.normal(0, 0.2))
            side = np.array([math.cos(ps), 0, math.sin(ps)])
            fwd = np.array([-math.sin(ps), 0, math.cos(ps)])
            if np.dot(fwd, b) < 0:
                fwd = -fwd
            rect = cells[int(rng.integers(len(cells)))]
            h = size[1] * rng.uniform(*scale) * (1 - 0.12 * r)
            w = h * _aspect(rect) * wide
            t = math.radians(rng.uniform(*lean)) * (0.3 + 0.7 * r)
            card_strip(mb, rng, [(b, side * w, 0.0), (b + UP * h * math.cos(t) + fwd * h * math.sin(t), side * w, 1.0)], rect,
                       lambda p, fwd=fwd: cover_normal(p, fwd))


def laid_cards(mb, rng, size, cells, n, spread, h, y, tilt, face_out=False):
    """`n` cards laid back at `tilt` degrees from the ground, facing every way (or outward): what a rider looking
    down on the patch sees. `h` is a card's length up its slope, `y` the height of its lower edge."""
    rx, rz = size[0] * 0.5 * spread, size[2] * 0.5 * spread
    a0 = rng.uniform(0, 6.28)
    for k in range(n):
        r = math.sqrt((k + 0.5) / n)
        th = a0 + k * 2.39996 + rng.normal(0, 0.2)
        c = np.array([rx * r * math.cos(th), 0.0, rz * r * math.sin(th)])
        az = th + math.pi if face_out else rng.uniform(0, 6.28)  # the way its top leans
        out = np.array([math.cos(az), 0, math.sin(az)])
        side = np.array([-math.sin(az), 0, math.cos(az)])
        el = math.radians(rng.uniform(*tilt))
        up = out * math.cos(el) + UP * math.sin(el)
        rect = cells[int(rng.integers(len(cells)))]
        hh = h * rng.uniform(0.88, 1.08)
        b = c - out * hh * 0.5 * math.cos(el) + UP * rng.uniform(*y)
        card_strip(mb, rng, [(b, side * hh * _aspect(rect), 0.0), (b + up * hh, side * hh * _aspect(rect), 1.0)], rect, cover_normal)


def build_bluebell(seed, size, npos, nlay, far=False):
    """A drift: crossed pairs of upright cards of flowering stems all over the patch, and cards laid well back
    among them, so that it is a sheet of blue from the saddle as well as from the side."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    k = 1.2 if far else 1.0
    stand_cards(mb, rng, (size[0], size[1] * (1.0 if far else 0.97), size[2]), BB_DRIFT, npos, 0.62 if far else 0.72,
                scale=(0.84, 1.0), lean=(4, 20), wide=k)
    laid_cards(mb, rng, size, BB_DRIFT, nlay, 0.6, size[1] * 0.98 * k, (0.0, 0.03), (38, 58))
    return fit(mb, size)


def build_ramsons(seed, size, npos, nlay, far=False):
    """A clump: upright cards of leaves and flower stalks, and its leaves looked down on, laid nearly flat at
    their own height and tilted every way."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    stand_cards(mb, rng, size, RS_SIDE, npos, 0.5 if far else 0.6, scale=(0.82, 1.0), lean=(6, 26), wide=1.25 if far else 1.0)
    laid_cards(mb, rng, size, [RS_TOP], nlay, 0.62, (0.62 if far else 0.5) * (size[0] + size[2]) * 0.5, (size[1] * 0.28, size[1] * 0.5), (6, 24))
    return fit(mb, size)


def build_cowparsley(seed, size, npos, nleaf, ntop, far=False):
    """A stand: crossed cards of its stems and umbels, crossed cards of leaves about its foot, and umbels looked
    down on, tilted every way, at the height of the painted ones."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    stand_cards(mb, rng, size, CP_STAND, npos, 0.34, scale=(0.84, 1.0), lean=(2, 12), wide=1.3 if far else 1.0)
    low = (size[0], size[1] * 0.3, size[2])
    stand_cards(mb, rng, low, [CP_LEAVES], nleaf, 0.3, scale=(0.8, 1.0), lean=(15, 40), wide=0.85)
    rx, rz = size[0] * 0.36, size[2] * 0.36
    a0 = rng.uniform(0, 6.28)
    for k in range(ntop):
        r = math.sqrt((k + 0.5) / ntop)
        th = a0 + k * 2.39996 + rng.normal(0, 0.2)
        c = np.array([rx * r * math.cos(th), size[1] * rng.uniform(0.66, 0.9) * (1 - 0.12 * r), rz * r * math.sin(th)])
        az, el = rng.uniform(0, 6.28), math.radians(rng.uniform(4, 30))
        out, side = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        up = out * math.cos(el) + UP * math.sin(el)
        s = rng.uniform(0.24, 0.32) * (1.5 if far else 1.0)
        card_strip(mb, rng, [(c - up * s * 0.5, side * s, 0.0), (c + up * s * 0.5, side * s, 1.0)], CP_UMBEL[int(rng.integers(2))], cover_normal)
    return fit(mb, size)


def _spring_tree(sp, species):
    """build_autumn.py's tree with this atlas's bark and leaves (the bark strip is half as tall: V twice as often;
    the one spray listed twice, so that the tree draws the same random numbers and is the Autumn woods' tree to a card)."""
    return dict(sp, bark=BARK[species], cells=CELLS[species] * 2, vper=sp.get("vper", 1.6) * 0.5)


TREES = {"spring_%d" % i: (ATLAS, Tree, _spring_tree(ba.TREES["autumn_%d" % i][2], s), 1200) for i, s in enumerate(SPECIES)}
# tools/plants/textured_far.py's far_twin for each: (share of the cards kept, how much each grows, wood islands kept), as the Autumn woods'
TREE_FAR = {"spring_0": (0.13, 1.95, 1), "spring_1": (0.1, 1.95, 1), "spring_2": (0.13, 1.95, 1), "spring_3": (0.12, 1.9, 1)}
S = {"mayblossom_0": (4.5, 5.3, 4.2), "mayblossom_1": (3.7, 4.4, 3.9),
     "bluebell_0": (1.5, 0.37, 1.4), "bluebell_1": (1.25, 0.34, 1.3),
     "ramsons_0": (1.1, 0.38, 1.05), "ramsons_1": (0.85, 0.33, 0.9),
     "cowparsley_0": (0.9, 1.2, 0.85), "cowparsley_1": (0.8, 1.0, 0.75)}
FAR = {"mayblossom_0": (4.3, 5.2, 4.0), "mayblossom_1": (3.5, 4.3, 3.7),
       "bluebell_0": (1.4, 0.36, 1.3), "bluebell_1": (1.15, 0.33, 1.2),
       "ramsons_0": (1.0, 0.36, 0.95), "ramsons_1": (0.8, 0.32, 0.82),
       "cowparsley_0": (0.85, 1.15, 0.8), "cowparsley_1": (0.75, 0.96, 0.7)}
SMALL = {
    # name: (atlas, builder, triangle limit)
    "mayblossom_0": (ATLAS, lambda: build_may(5301, S["mayblossom_0"], 15), 160),
    "mayblossom_1": (ATLAS, lambda: build_may(5312, S["mayblossom_1"], 14), 160),
    "bluebell_0": (ATLAS, lambda: build_bluebell(5401, S["bluebell_0"], 14, 10), 80),
    "bluebell_1": (ATLAS, lambda: build_bluebell(5412, S["bluebell_1"], 12, 9), 80),
    "ramsons_0": (ATLAS, lambda: build_ramsons(5501, S["ramsons_0"], 7, 7), 48),
    "ramsons_1": (ATLAS, lambda: build_ramsons(5512, S["ramsons_1"], 6, 6), 48),
    "cowparsley_0": (ATLAS, lambda: build_cowparsley(5601, S["cowparsley_0"], 3, 2, 10), 48),
    "cowparsley_1": (ATLAS, lambda: build_cowparsley(5612, S["cowparsley_1"], 3, 2, 8), 48),
}
SMALL_FAR = {
    "mayblossom_0_far": (ATLAS, lambda: build_may(5301, FAR["mayblossom_0"], 0, far=True), 12),
    "mayblossom_1_far": (ATLAS, lambda: build_may(5312, FAR["mayblossom_1"], 0, far=True), 12),
    "bluebell_0_far": (ATLAS, lambda: build_bluebell(5421, FAR["bluebell_0"], 3, 3, far=True), 18),
    "bluebell_1_far": (ATLAS, lambda: build_bluebell(5422, FAR["bluebell_1"], 3, 3, far=True), 18),
    "ramsons_0_far": (ATLAS, lambda: build_ramsons(5521, FAR["ramsons_0"], 2, 2, far=True), 12),
    "ramsons_1_far": (ATLAS, lambda: build_ramsons(5522, FAR["ramsons_1"], 2, 2, far=True), 12),
    "cowparsley_0_far": (ATLAS, lambda: build_cowparsley(5621, FAR["cowparsley_0"], 1, 1, 2, far=True), 12),
    "cowparsley_1_far": (ATLAS, lambda: build_cowparsley(5622, FAR["cowparsley_1"], 1, 1, 2, far=True), 12),
}
ATLASES = {ATLAS: build_spring_textures}
# For bu.check() and bu.load_model(): name -> (atlas, builder, triangle limit).
PLANTS = {name: (atlas, (lambda cls=cls, sp=sp: cls(sp).build()), limit) for name, (atlas, cls, sp, limit) in TREES.items()}
PLANTS.update(SMALL)
PLANTS.update(SMALL_FAR)
FAR_ATLAS = {name + "_far": atlas for name, (atlas, _, _, _) in TREES.items()}  # (written by far_twin; for the previews)
# Whose leaves are whose, for colours().
LEAVES = dict({"spring_%d" % i: CELLS[s] for i, s in enumerate(SPECIES)},
              **{"bluebell_": BB_DRIFT, "ramsons_": RS_SIDE + [RS_TOP], "cowparsley_": CP_STAND + [CP_LEAVES], "mayblossom_": MAY_SPRAYS + [MAY_WHOLE]})


def tree_far_twin(name):
    """tools/plants/textured_far.py's far_twin (the script runs its whole list when imported: take its functions only)."""
    path = os.path.join(HERE, "textured_far.py")
    ns = {"__file__": path, "__name__": "textured_far"}
    exec(compile(open(path).read().split("\nnames = sys.argv")[0], path, "exec"), ns)
    ns["far_twin"](name, *TREE_FAR[name])


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    # What the stage is for: the bluebells are violet-blue (not pink, not navy), the beech is lime.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128

    def px(rects):
        return np.concatenate([alb[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects])
    bb = px(BB_DRIFT)
    blue = bb[(bb[:, 2] > bb[:, 1] * 1.25) & (bb[:, 2] > 120)]
    m = blue.mean(0)
    good = len(blue) > 0.2 * len(bb) and m[2] > 170 and 0.4 < m[0] / m[2] < 0.68 and m[1] < m[0] * 1.15
    print("bluebells: %.0f%% of the drift is bells, mean sRGB %s" % (100 * len(blue) / len(bb), m.round().astype(int)))
    if not good:
        print("   FAIL: the bluebells are not violet-blue")
    be = px(CELLS["beech"]).mean(0)
    lime = be[1] > 140 and be[1] > be[0] * 1.15 and be[0] > be[2] * 1.8
    print("beech leaf mean sRGB %s" % be.round().astype(int))
    if not lime:
        print("   FAIL: the beech is not lime green")
    wh = px(MAY_SPRAYS)
    share = ((wh.min(1) > 180)).mean()
    print("hawthorn sprays: %.0f%% blossom" % (100 * share))
    if share < 0.3:
        print("   FAIL: the hawthorn is not mostly blossom")
    return ok and good and lime and share >= 0.3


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
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in s)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def woodland(sc):
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.075, 0.04, 1)
    return sc


def is_low(name):
    return not name.startswith(("spring_", "mayblossom_"))


def render_one(name):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    low = is_low(name)
    sc = woodland(bu.stage((640, 640) if low else (640, 800)))
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, -58, 24 if low else 7, fill=0.8 if low else 0.66)
    sc.render.filepath = os.path.join(PREV, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_row(names, out, res, gap, el, lens=85):
    import bpy
    bp.reset_scene()
    x, all_obs = 0.0, []
    bu.human(x, 0.0)
    x += 1.0
    for name in names:
        j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        acc = j["accessors"][j["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
        x += -acc["min"][0] + gap
        all_obs += bu.load_model(name, x=x)
        x += acc["max"][0]
    sc = woodland(bu.stage(res, samples=40))
    lo, hi = bu.bounds(all_obs)
    bu.aim(sc, [-0.6, -1.0, 0.0], [x + 0.3, 1.0, max(hi[2], 1.9)], -90, el, lens=lens, fill=1.0)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


def render_floor(out):
    """The woodland floor as a rider sees it (the eye 1.5 m up): drifts of bluebells and ramsons under the trees, cow
    parsley and a hawthorn where the light gets in. The trees at twice their size, as the woods stand them."""
    import bpy
    bp.reset_scene()
    rng = np.random.default_rng(77)
    saved = bu.PLANTS
    bu.PLANTS = PLANTS
    try:
        for i in range(150):  # the carpet: bluebells to the left and ahead, ramsons to the right
            x, y = rng.uniform(-9, 9), rng.uniform(1.2, 22)
            if abs(x) < 0.7:  # the trail
                continue
            blue = x + 0.25 * y * math.sin(y * 0.4) < 1.0
            bu.load_model(("bluebell_%d" if blue else "ramsons_%d") % int(rng.integers(2)), x=x, y=y, rot=rng.uniform(0, 6.28))
        for x, y, n in ((-3.2, 7.5, "spring_1"), (3.4, 10.0, "spring_0"), (-6.5, 15.0, "spring_3"), (6.5, 17.0, "spring_1"), (-2.0, 20.0, "spring_2"),
                        (1.8, 24.0, "spring_1"), (-9.0, 24.0, "spring_0"), (9.5, 26.0, "spring_3")):
            for ob in bu.load_model(n, x=x, y=y, rot=rng.uniform(0, 6.28)):
                ob.scale = (2.2, 2.2, 2.2)
        bu.load_model("mayblossom_0", x=5.2, y=6.5, rot=1.0)
        for x, y in ((2.3, 4.2), (3.0, 5.6), (1.9, 6.6), (-2.2, 3.4)):
            bu.load_model("cowparsley_%d" % int(rng.integers(2)), x=x, y=y, rot=rng.uniform(0, 6.28))
    finally:
        bu.PLANTS = saved
    sc = woodland(bu.stage((1280, 720), samples=32))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 24
    cam.location = (0.0, -1.5, 1.5)
    cam.rotation_euler = (math.radians(84), 0, 0)
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


def render_lineup(out):
    """Three rows beside a 1.8 m figure: the trees and their far twins; the hawthorns; the floor's plants, closer."""
    from PIL import Image
    saved = bu.PLANTS
    bu.PLANTS = dict(PLANTS, **{n: (a, None, 0) for n, a in FAR_ATLAS.items()})
    low = [n for n in SMALL if is_low(n)]
    try:
        render_row(list(TREES) + [n + "_far" for n in TREES], "/tmp/spring_row_a.png", (2400, 760), 0.5, 4.0)
        render_row(["mayblossom_0", "mayblossom_1", "mayblossom_0_far", "mayblossom_1_far"], "/tmp/spring_row_b.png", (2400, 800), 0.6, 4.0)
        render_row(low + [n + "_far" for n in low], "/tmp/spring_row_c.png", (2400, 520), 0.3, 12.0)
    finally:
        bu.PLANTS = saved
    rows = [Image.open("/tmp/spring_row_%s.png" % c).convert("RGB") for c in "abc"]
    im = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS]
    what = {a for a in args if a not in names and a not in ATLASES and a not in ("lineup", "floor")}
    what = what or ({"previews"} if ("lineup" in args or "floor" in args) else {"textures", "models", "far", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names
    if "textures" in what:
        build_spring_textures()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name) and name not in SMALL_FAR:
                mb = finish_plant(fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget")
                bp.export_model(name, atlas, mb)
    if "far" in what:
        for name, (atlas, fn, limit) in SMALL_FAR.items():
            if sel(name) or sel(name[:-4]):
                mb = finish_plant(fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget")
                bp.export_model(name, atlas, mb)
        # far_twin thins and grows the cards of a lean build of each tree (Tree.far), written beside the
        # models for it to read and removed after.
        for name in [n for n in TREES if sel(n)]:
            atlas, cls, sp, limit = TREES[name]
            src = os.path.join(MODEL_DIR, name + "_farsrc.glb")
            bp.export_model(name + "_farsrc", atlas, finish_plant(cls(dict(sp, far=True)).build()))
            try:
                tree_far_twin(name)
            finally:
                os.remove(src)
    if "check" in what and not check():
        sys.exit(1)
    if "colours" in what:
        colours()
    if "previews" in what:
        only = [a for a in ("lineup", "floor") if a in args]
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        for name in PLANTS:
            if sel(name) and name not in SMALL_FAR and not (names == [] and only):
                render_one(name)
        bu.PLANTS = saved
        if not names and (not only or "lineup" in only):
            render_lineup(os.path.join(PREV, "spring_lineup.png"))
        if not names and (not only or "floor" in only):
            render_floor(os.path.join(PREV, "spring_floor.png"))


if __name__ == "__main__":
    main()
