# build_wild.py - the trees and grass of the Savanna and the Rainforest, textured. The Savanna's: umbrella thorn
# (Vachellia tortilis, acacia_0..2: a dark, fissured trunk forking above head height into limbs that fan up
# and out to a flat-topped, layered crown of fine feathery leaves, far wider than it is deep), baobab
# (Adansonia digitata: a huge smooth swollen trunk, grey with a copper sheen and fluted, a few short
# thick branches from its shoulder and twigs with a little leaf at their ends) and the tall golden grass
# (savgrass_0/1: red oat grass, Themeda triandra, in clumps a metre high, its rusty heads nodding). The
# Rainforest's: its canopy trees (jungle_0..2: a straight grey-brown trunk blotched with lichens and moss, low buttresses at
# its foot, a dense crown of broad leaves; three kinds of leaf: glossy drip-tipped ones, the big hands of a
# Cecropia with their silver backs, large dark ovals; a liana or two hanging from the boughs) and the
# emergent kapoks (Ceiba pentandra, kapok_0/1: plank buttresses, a very tall smooth grey-brown trunk, great level
# limbs and a broad flat crown high up).
#
# The Rainforest stands thick with them and the Savanna's grass is in thousands, so every model is lighter
# than the plain one it replaces; the far twins are a three-sided stem and the whole crown from the side on
# three crossed cards, painted for them in the atlas, with a few cards of its top. Two atlases: "savanna"
# and "jungle".
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_wild.py              # textures + models + check + previews
#     python3 -I tools/plants/build_wild.py textures     # only the atlases
#     python3 -I tools/plants/build_wild.py models       # only the .glb files, far twins too (needs the atlases)
#     python3 -I tools/plants/build_wild.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_wild.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_wild.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_wild.py models previews kapok_1      # a model's name narrows models/previews
#     python3 -I tools/plants/build_wild.py textures jungle              # an atlas's name narrows all of them
#
# Output (relative to the repo root):
#     game/assets/models/{acacia_0,acacia_1,acacia_2,baobab,savgrass_0,savgrass_1,jungle_0,jungle_1,jungle_2,
#         kapok_0,kapok_1}.glb and their _far.glb twins
#     game/assets/plants/textures/{savanna,jungle}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, wild_lineup.png
#
# Conventions as build_tropic.py (whose helpers' homes this imports): Y up, metres, origin at the base, one
# mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:<atlas>", no images embedded,
# baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside
# [0,1]. The models keep the height and footprint of the plain ones they replace. Below 1.5 m the trees
# are their trunks and buttresses only, and no wider below head height (2.2 m: core/scenery.cpp's girth(),
# which keeps a trail clear of them) than the plain ones were. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_more as bm  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, cell_uv, fbm, finish_cards, fit, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _blob_points, _dir, _inside, _mix, _twig, bezier, card, finish_plant, gnarl, paint_bark, tube  # noqa: E402
from build_broadleaf import _fits, draw_twigs, grow_spray, layered, leaf2  # noqa: E402
from build_more import dot  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
SAVANNA, JUNGLE = "savanna", "jungle"

# ----------------------------------------------------------------------------------------------
# atlas layouts (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# "savanna"
AC_BARK = (0, 0, 56, 1024)  # the thorn's bark: dark, deeply fissured
BB_BARK = (56, 0, 248, 1024)  # the baobab's: smooth, folded (a quarter of the way round the trunk)
AC_TOPS = [(248, 0, 536, 288), (536, 0, 824, 288)]  # a patch of the thorn's crown from above
BB_TWIGS = [(824, 0, 1024, 288), (708, 700, 1024, 1024)]  # a baobab's twigs, a little leaf at their ends (the foot at the bottom centre)
AC_SIDES = [(248, 288, 636, 468), (636, 288, 1024, 468)]  # a stretch of the thorn's crown from the side: flat on top, ragged under
AC_WHOLE = (248, 468, 700, 700)  # the thorn's whole crown from the side, its limbs fanning up from the fork at the bottom centre (far twin)
BB_WHOLE = (700, 468, 1024, 700)  # the baobab's branches from the side (far twin)
SG_CLUMPS = [(248, 700, 478, 1024), (478, 700, 708, 1024)]  # a clump of tall grass
AC_PPM, BB_PPM = 50.0, 37.0  # the whole crowns' scale: pixels to the metre
# "jungle"
JG_BARK = (0, 0, 64, 1024)  # a canopy tree's bark: grey-brown, smooth, blotched with lichens and moss
KP_BARK = (64, 0, 160, 1024)  # the kapok's: grey-brown, smooth, mossed (half the way round the trunk)
LIANA = (160, 0, 224, 1024)  # a liana hanging, its end at the bottom
JG_SPRAYS = [[(224, 0, 490, 300)], [(490, 0, 757, 300)], [(757, 0, 1024, 300)]]  # a leafy bough of each kind (its foot at the bottom centre)
JG_CLOUDS = [(224, 300, 524, 560), (524, 300, 824, 560)]  # a mass of leaves at a distance: dark, light
KP_SPRAYS = [(824, 300, 1024, 560), (224, 560, 464, 800)]  # a kapok's bough
KP_WHOLE = (464, 560, 1024, 800)  # the kapok's whole crown from the side (far twin, and the heart of the near one)
JG_WHOLE = [(224, 800, 474, 1024), (474, 800, 724, 1024)]  # a canopy tree's whole crown from the side (far twins): dark, light
JG_BUTT = (724, 800, 852, 1024)  # a buttress from the side, the trunk on its left (not on a model now: the near ones' are solid, in JG_BARK)
KP_BUTT = (852, 800, 1024, 1024)  # the kapok's (its far twin's; the near model's are solid, in KP_BARK)
LIANA_M = 6.6  # metres of liana to the strip
JG_GIRTH, KP_GIRTH = 2 * math.pi * 0.3, 2 * math.pi * 0.5 / 2  # metres across the bark strips (tools/plants/bark_strips.py: the girth they go round, by their wraps)


# ----------------------------------------------------------------------------------------------
# painting: helpers
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def _blotch(cv, rng, rect, col, thresh, k, beta=2.6, fmin=1, sy=1.0):
    """Patches of another colour over an opaque strip (periodic across it), where a noise is over `thresh`."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    m = smoothstep(thresh, thresh + 0.3, fbm(rng, h, w, beta, fmin, sx=1.0, sy=sy)) * k
    cv.rgb[_sub(rect)] += (col - cv.rgb[_sub(rect)]) * m[..., None]
    return m


def _creases(cv, rng, rect, k, fmin=10, sx=7.0):
    """Fine dark lines across a trunk (periodic across the strip)."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    m = smoothstep(1.1, 1.9, fbm(rng, h, w, 1.0, fmin, sx=sx, sy=1.0))
    cv.rgb[_sub(rect)] *= (1 - k * m)[..., None]
    cv.hgt[_sub(rect)] -= 1.4 * m


def twigs_from(rng, starts, inside, rect, step, wig, branch_p, w0, turn=(0.5, 0.95), pull=None):
    """Twigs from `starts` = [(point, heading, length)], kept where inside(q) (once they have come into it):
    the segments (a, b, wa, wb) and the nodes (point, heading, depth, index along its twig or -1 at a tip, fraction)."""
    segs, nodes = [], []

    def grow(p, a, length, w, depth, side0):
        n = max(2, int(length / step))
        side, entered = side0, depth > 0
        for i in range(n):
            a += rng.normal(0, wig) + (pull(p, a) if pull else 0.0)
            q = p + step * _dir(a)
            entered = entered or inside(q)
            if (entered and not inside(q)) or not _inside(q, rect, 3):
                break
            f = i / n
            segs.append((p, q, max(w * (1 - 0.6 * f), 1.2), max(w * (1 - 0.6 * (i + 1) / n), 1.2)))
            if entered:
                nodes.append((q, a, depth, i, f))
            if depth < len(branch_p) and i >= 1 and rng.random() < branch_p[depth]:
                side = -side
                grow(q.copy(), a + side * rng.uniform(*turn), length * (1 - f) * rng.uniform(0.55, 0.9) + 2 * step, max(w * 0.6, 1.3), depth + 1, side)
            p = q
        nodes.append((p, a, depth, -1, 1.0))

    for p, a, length in starts:
        grow(np.array(p, float), a, length, w0, 0, 1 if rng.random() < 0.5 else -1)
    return segs, nodes


def _cut(cv, rect, cov):
    """Cut an opaque cell down to `cov` (at the canvas's own resolution)."""
    s = _sub(rect)
    cv.rgb[s] *= cov[..., None]
    cv.a[s] *= cov
    cv.rough[s] *= cov
    cv.hgt[s] *= cov


# ----------------------------------------------------------------------------------------------
# painting: the Savanna
# ----------------------------------------------------------------------------------------------
def acacia_col(rng, shaded, lit=0.5):
    c = _mix(rgb(50, 68, 32), rgb(122, 136, 64), float(np.clip(rng.normal(lit, 0.25), 0, 1)))
    if rng.random() < 0.05:  # a leaf gone yellow
        c = _mix(rgb(150, 148, 70), rgb(182, 168, 92), rng.random())
    return c * (0.6 if shaded else 1.0) * rng.uniform(0.92, 1.08)


def acacia_tuft(cv, rng, p, a, rect, shaded, n=5, ln=(5.0, 8.0), lit=0.5, spread=1.0):
    """The feathers of tiny leaflets at a thorn's node, a handful standing off the twig any way."""
    for _ in range(n):
        b = a + rng.normal(0, spread)
        l = rng.uniform(*ln)
        if _fits(p, b, l, rect, 3):
            leaf2(cv, p, b, l, l * 0.36, acacia_col(rng, shaded, lit), peak=0.8, pw=0.6, hamp=0.8, rough=rng.uniform(0.5, 0.62), shade=0.14, rib=0.0,
                  hbase=0.0 if shaded else 0.8)


AC_TWIG = (rgb(64, 52, 42), rgb(112, 96, 78))


def paint_acacia_top(cv, rng, rect):
    """A patch of the crown looked down on (or up at): zigzag twigs out from its middle, set thick with tufts of
    fine leaves, gaps of daylight between them."""
    cx, cy = (rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5
    r0 = (rect[2] - rect[0]) * 0.5 - 7
    ph = rng.uniform(0, 6.28, 2)

    def inside(q):
        th = math.atan2(q[1] - cy, q[0] - cx)
        return math.hypot(q[0] - cx, q[1] - cy) < r0 * (1 - 0.14 * (0.5 + 0.5 * math.sin(3 * th + ph[0])) - 0.1 * (0.5 + 0.5 * math.sin(7 * th + ph[1])))

    starts = [((cx, cy), 2 * math.pi * (k + rng.uniform(-0.3, 0.3)) / 9, r0 * rng.uniform(0.85, 1.1)) for k in range(9)]
    segs, nodes = twigs_from(rng, starts, inside, rect, 7.0, 0.32, (0.5, 0.42, 0.3), 4.2)
    spots = [(q + rng.normal(0, 4, 2), a) for q, a, depth, i, f in nodes for _ in range(3)]
    back, front = layered(rng, spots, None, 0.4)
    for (q, a), _ in back:
        acacia_tuft(cv, rng, q, a, rect, True, n=4)
    draw_twigs(cv, rng, segs, *AC_TWIG)
    for (q, a), _ in front:
        acacia_tuft(cv, rng, q, a, rect, False, n=4, lit=0.6)


def paint_acacia_side(cv, rng, rect):
    """A stretch of the crown from the side: dead flat on top, a thin layer of leaf, twigs slanting up into it
    from below and a ragged underside."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    ph = rng.uniform(0, 6.28, 3)
    xn = lambda x: (x - (x0 + x1) * 0.5) / (w * 0.5)
    top = lambda x: y0 + 7 + 3 * math.sin(x * 0.045 + ph[0]) + 14 * abs(xn(x)) ** 4
    thick = lambda x: h * (0.36 + 0.1 * math.sin(x * 0.06 + ph[1]) + 0.07 * math.sin(x * 0.13 + ph[2])) * (1 - 0.55 * abs(xn(x)) ** 3)
    inside = lambda q: x0 + 6 < q[0] < x1 - 6 and top(q[0]) < q[1] < top(q[0]) + thick(q[0])
    starts = []
    for k in range(6):  # the branchlets that carry it
        bx = x0 + w * (0.14 + 0.72 * (k + rng.uniform(0.2, 0.8)) / 6)
        a = float(np.clip(xn(bx) * 0.9 + rng.normal(0, 0.45), -1.2, 1.2))
        starts.append(((bx, y1 - 3), a, h * 1.5))
    flat = lambda p, a: 0.1 * ((1.35 if a > 0 else -1.35) - a) if inside(p) else 0.0  # (they level out in the leaf)
    segs, nodes = twigs_from(rng, starts, inside, rect, 8.0, 0.22, (0.45, 0.4, 0.25), 4.6, turn=(0.5, 1.1), pull=flat)
    spots = [(q + rng.normal(0, 4, 2), a) for q, a, depth, i, f in nodes for _ in range(2)]
    for _ in range(int(w * h * 0.011)):
        x = rng.uniform(x0 + 8, x1 - 8)
        spots.append((np.array([x, top(x) + thick(x) * rng.random() ** 1.5]), rng.normal(0, 1.2)))
    spots = [(q, a) for q, a in spots if inside(q) or rng.random() < 0.3]
    for (q, a), _ in layered(rng, spots, None, 1.0)[0]:  # the under side in the shade
        t = (q[1] - top(q[0])) / max(thick(q[0]), 1.0)
        if t > 0.35 or rng.random() < 0.3:
            acacia_tuft(cv, rng, q, a, rect, True, n=4, lit=0.35)
    draw_twigs(cv, rng, segs, *AC_TWIG)
    for q, a in spots:
        t = (q[1] - top(q[0])) / max(thick(q[0]), 1.0)
        if t < 0.75 and rng.random() < 0.8:
            acacia_tuft(cv, rng, q, a, rect, False, n=4, lit=0.75 - 0.5 * t)
    x = x0 + 9.0
    while x < x1 - 9:  # the top itself: a level line of the youngest shoots
        acacia_tuft(cv, rng, np.array([x, top(x) + rng.uniform(4, 9)]), rng.normal(0, 0.5), rect, False, n=3, ln=(6.0, 9.0), lit=0.85, spread=0.7)
        x += rng.uniform(3.0, 6.0)


def paint_acacia_whole(cv, rng, rect):
    """The whole crown from the side, at a distance: the limbs fanning up from the fork (the cell's bottom
    centre) and spreading into a wide flat-topped layer of leaf, thinnest at its rim."""
    x0, y0, x1, y1 = rect
    cx, hw, h = (x0 + x1) * 0.5, (x1 - x0) * 0.5 - 5, y1 - y0
    ph = rng.uniform(0, 6.28, 3)
    xn = lambda x: (x - cx) / hw
    top = lambda x: y0 + 6 + 2.5 * math.sin(x * 0.05 + ph[0]) + 16 * abs(xn(x)) ** 3.5
    thick = lambda x: h * (0.3 + 0.045 * math.sin(x * 0.07 + ph[1]) + 0.03 * math.sin(x * 0.17 + ph[2])) * (1 - 0.6 * abs(xn(x)) ** 2.5)
    inside = lambda q: abs(xn(q[0])) < 1 and top(q[0]) < q[1] < top(q[0]) + thick(q[0])
    fork = np.array([cx, y1 - 3.0])
    ends = []
    for k, f in enumerate(np.linspace(-0.74, 0.74, 6)):
        ex = cx + (f + rng.normal(0, 0.04)) * hw
        e = np.array([ex, top(ex) + thick(ex) * 0.8])
        mid = fork + (e - fork) * np.array([0.42, 0.62]) + rng.normal(0, 3, 2)
        ends.append((mid, e))
    pts = []
    for _ in range(int(hw * h * 0.2)):
        x = rng.uniform(x0 + 6, x1 - 6)
        pts.append(np.array([x, top(x) + thick(x) * rng.random() ** 1.3 * 1.08]))
    for q in pts:  # the shade under it first
        if (q[1] - top(q[0])) / max(thick(q[0]), 1) > 0.3:
            acacia_tuft(cv, rng, q, rng.normal(0, 1.3), rect, True, n=3, ln=(4.5, 7.5), lit=0.3)
    for mid, e in ends:
        w = rng.uniform(7.0, 9.5)
        _twig(cv, rng, fork, mid, w, w * 0.72, *AC_TWIG, nseg=4, wig=0.05)
        _twig(cv, rng, mid, e, w * 0.72, 2.6, *AC_TWIG, nseg=5, wig=0.06)
        for sg in (-1, 1):  # (each forks again under the leaf)
            e2 = np.array([e[0] + sg * rng.uniform(0.12, 0.2) * hw, 0.0])
            e2[1] = top(e2[0]) + thick(e2[0]) * 0.6
            if abs(xn(e2[0])) < 0.95:
                _twig(cv, rng, mid + (e - mid) * rng.uniform(0.3, 0.6), e2, 3.4, 1.6, *AC_TWIG, nseg=4, wig=0.08)
    for q in pts:
        t = (q[1] - top(q[0])) / max(thick(q[0]), 1)
        if t < 0.8:
            acacia_tuft(cv, rng, q, rng.normal(0, 1.2), rect, False, n=3, ln=(4.5, 7.5), lit=0.8 - 0.55 * t)
    x = x0 + 8.0
    while x < x1 - 8:
        acacia_tuft(cv, rng, np.array([x, top(x) + rng.uniform(3, 7)]), rng.normal(0, 0.5), rect, False, n=3, ln=(4.0, 6.5), lit=0.9, spread=0.7)
        x += rng.uniform(2.5, 5.0)


BB_WOOD = (rgb(104, 92, 86), rgb(168, 152, 140))


def paint_baobab_bark(cv, rng, rect):
    """A baobab's bark: smooth and tight, grey with a pink and copper sheen, folded lengthways, creased across,
    pocked where the elephants have been at it."""
    paint_bark(cv, rng, rect, rgb(118, 104, 96), rgb(152, 138, 128), rgb(178, 164, 152), 1.8, 0, 0.1, warm=rgb(170, 136, 116))
    cv.hgt[_sub(rect)] *= 0.45
    _blotch(cv, rng, rect, rgb(196, 186, 176), 0.9, 0.5, sy=1.6)  # pale, where the skin is newest
    _blotch(cv, rng, rect, rgb(120, 108, 96), 1.0, 0.5, beta=2.2, fmin=2, sy=1.2)
    _creases(cv, rng, rect, 0.3, fmin=8, sx=5.0)
    for _ in range(26):  # scars
        p = np.array([rng.uniform(rect[0] + 14, rect[2] - 14), rng.uniform(rect[1] + 20, rect[3] - 20)])
        r = rng.uniform(2.5, 6.0)
        cv.capsule(p, p + np.array([rng.normal(0, 1), rng.uniform(3, 12)]), r, r * 0.8, rgb(96, 82, 74), rgb(112, 96, 86), hamp=-1.6, rough=0.9, shade=0.2, hbase=0.0)
        cv.capsule(p + np.array([0, 2.0]), p + np.array([0, 6.0]), r * 0.5, r * 0.4, rgb(70, 60, 54), rgb(84, 72, 64), hamp=-0.8, rough=0.9, shade=0.1, hbase=-1.6)
    cv.rough[_sub(rect)] = np.clip(cv.rough[_sub(rect)] - 0.16, 0, 1)


def baobab_leaf(cv, rng, p, a, rect, s=1.0, shaded=False):
    """A baobab's leaf: five or seven leaflets from the end of its stalk, like the fingers of a hand."""
    n = 5 if rng.random() < 0.6 else 7
    for k in range(n):
        b = a + (k - (n - 1) / 2) * 0.5 + rng.normal(0, 0.06)
        ln = s * rng.uniform(12, 16) * (1 - 0.35 * abs(k - (n - 1) / 2) / (n / 2))
        c = _mix(rgb(62, 100, 36), rgb(128, 156, 60), rng.random()) * (0.64 if shaded else 1.0) * rng.uniform(0.94, 1.06)
        if _fits(p, b, ln, rect, 3):
            leaf2(cv, p, b, ln, ln * 0.36, c, peak=0.65, pw=0.75, hamp=1.0, rough=rng.uniform(0.45, 0.6), shade=0.2, rib=0.25, hbase=0.0 if shaded else 0.8)


def paint_baobab_twigs(cv, rng, rect, nmain=3, w0=11.0, leafy=0.5):
    """The end of a baobab's branch: stubby crooked twigs, bare for the most part, tufts of leaves at some of
    their ends (it stands leafless most of the year, and never thick with them)."""
    segs, nodes = grow_spray(rng, rect, nmain, 0.75, 0.86, 11.0, 0.2, (0.45, 0.35, 0.2), w0, margin=9, lump=0.2, turn=(0.5, 1.05), spread=8.0)
    tips = [(q, a) for q, a, depth, i, f in nodes if (i == -1 or (f > 0.5 and rng.random() < 0.3)) and rng.random() < leafy]
    for q, a in tips:
        for _ in range(2):
            baobab_leaf(cv, rng, q + rng.normal(0, 3, 2), a + rng.normal(0, 1.0), rect, shaded=True)
    draw_twigs(cv, rng, segs, *BB_WOOD, hamp=1.6)
    for q, a in tips:
        for _ in range(int(rng.integers(1, 4))):
            baobab_leaf(cv, rng, q + rng.normal(0, 4, 2), a + rng.normal(0, 1.1), rect)


def paint_baobab_whole(cv, rng, rect):
    """The baobab's head from the side, at a distance: a few thick branches from the top of the trunk (the
    cell's bottom centre), soon tapering, forking into crooked twigs; a thin haze of leaf at their ends."""
    segs, nodes = grow_spray(rng, rect, 5, 0.95, 0.8, 9.0, 0.14, (0.3, 0.3, 0.2), 22.0, margin=6, lump=0.12, turn=(0.45, 0.9), spread=34.0)
    tips = [(q, a) for q, a, depth, i, f in nodes if i == -1 and rng.random() < 0.5]
    for q, a in tips:
        for _ in range(2):
            baobab_leaf(cv, rng, q + rng.normal(0, 3, 2), a + rng.normal(0, 1.2), rect, s=0.42, shaded=True)
    draw_twigs(cv, rng, segs, *BB_WOOD, hamp=2.0)
    for q, a in tips:
        for _ in range(int(rng.integers(1, 4))):
            baobab_leaf(cv, rng, q + rng.normal(0, 4, 2), a + rng.normal(0, 1.2), rect, s=0.42)


GOLD = (rgb(124, 92, 54), rgb(204, 174, 94), rgb(228, 206, 132))


def _gold(rng):
    k = rng.random()
    t = np.array([0.9, 0.98, 0.78]) if k < 0.1 else np.array([1.02, 0.88, 0.72]) if k < 0.26 else np.array([0.92, 0.9, 0.86]) if k < 0.34 else np.ones(3)
    return (t * (1 + rng.normal(0, 0.07))).astype(np.float32)


def paint_savgrass(cv, rng, rect, nheads):
    """A clump of red oat grass, dry: a thatch of old leaves at the foot, long golden blades arching out of it,
    and over them thin stalks with nodding heads of rust-red spikelets and their dark awns."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    for _ in range(26):  # the thatch
        bx = cx + rng.normal(0, w * 0.1)
        ang = float(np.clip(rng.normal(0, 0.8) + (bx - cx) / (w * 0.3), -1.4, 1.4))
        bp._blade(cv, rng, (bx, by), ang, rng.uniform(0.16, 0.42) * h, rng.uniform(5, 7.5), rect, _gold(rng) * 0.8, cols=GOLD)
    jobs = [("b", cx + rng.normal(0, w * 0.075), rng.uniform(0.5, 0.9) * h) for _ in range(40)]
    jobs += [("s", cx + rng.normal(0, w * 0.05), rng.uniform(0.86, 0.97) * h) for _ in range(nheads)]
    for i in rng.permutation(len(jobs)):
        kind, bx, ln = jobs[i]
        ang = float(np.clip(rng.normal(0, 0.24 if kind == "b" else 0.12) + (bx - cx) / (w * 0.75), -0.8, 0.8))
        if kind == "b":
            bp._blade(cv, rng, (bx, by), ang, ln, rng.uniform(4.2, 6.6), rect, _gold(rng), cols=GOLD)
            continue
        tint = _gold(rng)
        p0, p1, p2 = bp._blade(cv, rng, (bx, by), ang, ln, 3.0, rect, tint, droop=rng.uniform(0.1, 0.3), taper=6.0, cols=GOLD)
        for j in range(11):  # its head: clusters of spikelets hanging from the last third of the stalk
            t = 0.66 + 0.34 * j / 10
            q = (1 - t) ** 2 * p0 + 2 * t * (1 - t) * p1 + t * t * p2
            tan = 2 * (1 - t) * (p1 - p0) + 2 * t * (p2 - p1)
            a = math.atan2(tan[0], -tan[1]) + (1 if j % 2 else -1) * rng.uniform(0.5, 1.1)
            c = _mix(rgb(150, 92, 52), rgb(196, 138, 76), rng.random()) * tint
            for da in (-0.3, 0.0, 0.3):
                ln2 = rng.uniform(9, 14)
                if _fits(q, a + da, ln2 + 9, rect, 3):
                    cv.leaf(q, a + da, ln2, rng.uniform(3.4, 4.6), c, hamp=1.0, rough=0.8, shade=0.15, rib=0.0)
                    e = q + _dir(a + da) * ln2 * 0.8
                    cv.capsule(e, e + _dir(a + da + rng.normal(0, 0.3)) * rng.uniform(5, 9), 0.6, 0.45, rgb(92, 62, 40), rgb(120, 84, 52), hamp=0.5, rough=0.8)


def build_savanna_textures():
    rng = np.random.default_rng(9606)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_bark(cv, rng, AC_BARK, rgb(40, 33, 28), rgb(88, 74, 62), rgb(134, 118, 100), 9.0, 0, 0.6, warm=rgb(118, 96, 70), plates=0.35)
    paint_baobab_bark(cv, rng, BB_BARK)
    for rect in AC_TOPS:
        paint_acacia_top(cv, rng, rect)
    for rect in AC_SIDES:
        paint_acacia_side(cv, rng, rect)
    paint_acacia_whole(cv, rng, AC_WHOLE)
    paint_baobab_twigs(cv, rng, BB_TWIGS[0], nmain=2, w0=10.0)
    paint_baobab_twigs(cv, rng, BB_TWIGS[1], nmain=3, w0=12.0)
    paint_baobab_whole(cv, rng, BB_WHOLE)
    paint_savgrass(cv, rng, SG_CLUMPS[0], 5)
    paint_savgrass(cv, rng, SG_CLUMPS[1], 8)
    finish_cards(cv, SAVANNA, 1.0)


# ----------------------------------------------------------------------------------------------
# painting: the Rainforest
# ----------------------------------------------------------------------------------------------
def paint_pale_bark(cv, rng, rect):
    """A rainforest tree's bark: thin and smooth, grey-brown and damp (in the forest's shade it is never the pale
    grey of a tree in the open), ringed with fine lines, and mottled with crusts of lichen (pale grey, sage), dark
    where the wet runs down it, and sheets of moss."""
    paint_bark(cv, rng, rect, rgb(48, 40, 32), rgb(100, 88, 72), rgb(140, 128, 108), 5.0, 0, 0.16, warm=rgb(104, 90, 64))
    cv.hgt[_sub(rect)] *= 0.5
    _blotch(cv, rng, rect, rgb(172, 174, 154), 1.05, 0.75, beta=2.4, fmin=2)
    _blotch(cv, rng, rect, rgb(118, 134, 98), 0.95, 0.6, beta=2.4, fmin=2)
    _blotch(cv, rng, rect, rgb(58, 50, 42), 0.6, 0.6, beta=2.2, fmin=3)
    m = _blotch(cv, rng, rect, rgb(58, 84, 36), 0.8, 0.85, beta=2.8, fmin=1, sy=0.6)
    cv.hgt[_sub(rect)] += 1.2 * m
    _creases(cv, rng, rect, 0.22, fmin=14, sx=9.0)
    cv.rough[_sub(rect)] = np.clip(cv.rough[_sub(rect)] - 0.08, 0, 1)


def paint_kapok_bark(cv, rng, rect):
    """A kapok's bark: smooth grey-brown with a cast of green, faintly folded, ringed, patched pale with lichen
    and green with moss."""
    paint_bark(cv, rng, rect, rgb(54, 50, 44), rgb(108, 102, 90), rgb(146, 140, 124), 7.0, 0, 0.14, warm=rgb(96, 110, 78))
    cv.hgt[_sub(rect)] *= 0.5
    _blotch(cv, rng, rect, rgb(176, 178, 160), 1.1, 0.7, beta=2.4, fmin=2)
    _blotch(cv, rng, rect, rgb(64, 88, 42), 0.9, 0.75, beta=2.4, fmin=2)
    _creases(cv, rng, rect, 0.2, fmin=12, sx=8.0)
    cv.rough[_sub(rect)] = np.clip(cv.rough[_sub(rect)] - 0.1, 0, 1)


def paint_buttress(cv, rng, rect, cols, power, moss):
    """A buttress from the side: a thin plank of the trunk's own wood standing out from it (the trunk on the
    left), its top edge sweeping down in a hollow curve to the ground; damp and mossy towards the foot."""
    paint_bark(cv, rng, rect, *cols, 3.0, 0, 0.2, warm=rgb(120, 130, 96))
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    X = ((np.arange(w) + 0.5) / w)[None, :]
    Y = (1 - (np.arange(h) + 0.5) / h)[:, None]  # up from the ground
    wob = 0.02 * np.sin(X * 23 + rng.uniform(0, 6)) * X
    prof = 0.97 * np.clip(1 - X / 0.97, 0, 1) ** power + wob + 0.012
    d = (prof - Y) * h  # pixels under the top edge
    s = _sub(rect)
    n = fbm(rng, h, w, 2.2, 2)
    col = cv.rgb[s]
    col = col + (rgb(64, 84, 40) - col) * (moss * smoothstep(0.0, 1.0, n + 0.3) * smoothstep(0.5, 0.0, Y))[..., None]  # moss low down
    col = col * (1 - 0.3 * smoothstep(0.25, 0.0, Y) + 0.22 * np.exp(-(d / (5.0 * SS)) ** 2))[..., None]  # the damp foot; light on the edge
    cv.rgb[s] = col
    cv.hgt[s] = 0.5 * cv.hgt[s] + 2.0 * smoothstep(0, 10 * SS, d)
    _cut(cv, rect, np.clip(d + 0.5, 0, 1) * (X < 0.985))


def broad_col(rng, shaded, lo, hi, flush=0.04):
    c = _mix(lo, hi, rng.random() ** 1.2)
    k = rng.random()
    if k < flush:  # a young leaf, flushed red
        c = _mix(rgb(150, 70, 44), rgb(186, 112, 64), rng.random())
    elif k < flush + 0.04:  # an old one, yellow
        c = _mix(rgb(160, 150, 60), rgb(192, 172, 70), rng.random())
    return c * (0.6 if shaded else 1.0) * rng.uniform(0.93, 1.07)


def paint_broad_spray(cv, rng, rect, lo, hi, ln, wid, pw=0.7, rib=0.25, veins=0.1, step=12.0, twig=(rgb(70, 62, 48), rgb(124, 116, 94))):
    """A bough of broad leaves: alternate along the twigs, each on a short stalk, hanging a little, glossy,
    drawn out to a drip tip."""
    segs, nodes = grow_spray(rng, rect, 5, 1.15, 0.84, step, 0.14, (0.36, 0.24), 5.0, margin=10, lump=0.26, turn=(0.45, 0.9), spread=12.0)
    leaves = []
    for q, a, depth, i, f in nodes:
        if i == -1:
            leaves += [(q, a + da + rng.normal(0, 0.15)) for da in (-0.7, 0.0, 0.7)]
        elif f > 0.1 or depth:
            leaves.append((q, a + (1 if i % 2 else -1) * rng.uniform(0.6, 1.2)))
            if rng.random() < 0.5:
                leaves.append((q, a - (1 if i % 2 else -1) * rng.uniform(0.6, 1.2)))
    back, front = layered(rng, leaves, None, 0.42)

    def draw(items):
        for (q, a), shaded in items:
            l = rng.uniform(*ln)
            for _ in range(6):
                if _fits(q, a, l, rect, 4):
                    leaf2(cv, q, a, l, l * wid * rng.uniform(0.9, 1.1), broad_col(rng, shaded, lo, hi), peak=0.62, pw=pw, hamp=1.4,
                          rough=rng.uniform(0.28, 0.42), shade=0.22, rib=rib, veins=veins, nv=6, hbase=0.0 if shaded else 1.2)
                    break
                l *= 0.85
    draw(back)
    draw_twigs(cv, rng, segs, *twig)
    draw(front)


def hand(cv, rng, c, rect, r, n, col, a0=None, wid=0.36, peak=0.6, stalk=None):
    """A leaf like a hand: `n` lobes or leaflets standing out all round from the end of its stalk."""
    a0 = rng.uniform(0, 6.28) if a0 is None else a0
    gap = 0.9  # (where the stalk comes in)
    for k in range(n):
        a = a0 + gap / 2 + (2 * math.pi - gap) * (k + 0.5) / n + rng.normal(0, 0.05)
        l = r * rng.uniform(0.85, 1.05) * (0.75 + 0.25 * math.sin(math.pi * (k + 0.5) / n))
        if _fits(c, a, l, rect, 3):
            leaf2(cv, c, a, l, l * wid, col * rng.uniform(0.94, 1.06), peak=peak, pw=0.75, hamp=1.2, rough=0.42, shade=0.2, rib=0.3, hbase=stalk or 0.0)
    dot(cv, c, 1.6, rgb(150, 160, 90), hamp=0.6, rough=0.5, hbase=1.5)


def paint_cecropia(cv, rng, rect):
    """A Cecropia's bough: a few thick pale ringed twigs, each ending in an umbrella of big leaves cut into nine
    or ten fingers, light green, the ones turned over silver-white beneath."""
    segs, nodes = grow_spray(rng, rect, 4, 0.95, 0.7, 15.0, 0.1, (0.3, 0.18), 6.5, margin=34, lump=0.12, turn=(0.5, 0.9), spread=10.0)
    leaves = []
    for q, a, depth, i, f in nodes:
        if i == -1 or (f > 0.45 and rng.random() < 0.5):
            for k in range(3 if i == -1 else 1):
                b = a + rng.normal(0, 1.0) + (k - 1) * 1.1 * (i == -1)
                leaves.append((q, q + _dir(b) * rng.uniform(16, 34), b))
    back, front = layered(rng, leaves, None, 0.4)

    def draw(items):
        for (q, c, b), shaded in items:
            if not _inside(c, rect, 30):
                continue
            cv.capsule(q, c, 1.1, 0.9, rgb(130, 140, 84), rgb(150, 160, 96), hamp=1.0, rough=0.5, hbase=0.4)
            col = _mix(rgb(64, 112, 38), rgb(138, 178, 66), rng.random())
            if rng.random() < 0.22:
                col = _mix(rgb(176, 190, 160), rgb(206, 214, 190), rng.random())
            hand(cv, rng, c, rect, rng.uniform(22, 30), int(rng.integers(8, 11)), col * (0.62 if shaded else 1.0), a0=b + math.pi, wid=0.42, peak=0.5,
                 stalk=0.0 if shaded else 1.2)
    draw(back)
    draw_twigs(cv, rng, segs, rgb(120, 116, 98), rgb(176, 172, 150), hamp=1.6)
    draw(front)


def paint_kapok_spray(cv, rng, rect):
    """A kapok's bough: leaves of five to nine narrow leaflets like the fingers of a hand, crowded at the twigs' ends."""
    segs, nodes = grow_spray(rng, rect, 5, 1.15, 0.82, 11.0, 0.15, (0.4, 0.3), 5.0, margin=14, lump=0.24, turn=(0.45, 0.95), spread=12.0)
    leaves = []
    for q, a, depth, i, f in nodes:
        for _ in range(3 if i == -1 else (1 if f > 0.25 or depth else 0)):
            leaves.append(q + _dir(a + rng.normal(0, 1.1)) * rng.uniform(6, 16))
    back, front = layered(rng, leaves, None, 0.42)

    def draw(items):
        for c, shaded in items:
            if _inside(c, rect, 12):
                col = _mix(rgb(48, 92, 34), rgb(112, 156, 62), rng.random())
                hand(cv, rng, c, rect, rng.uniform(13, 18), int(rng.integers(5, 9)), col * (0.62 if shaded else 1.0), wid=0.3, peak=0.7,
                     stalk=0.0 if shaded else 1.0)
    draw(back)
    draw_twigs(cv, rng, segs, rgb(92, 92, 82), rgb(150, 150, 136))
    draw(front)


def paint_mass(cv, rng, rect, lo, hi, ln, wid, nblob=12, dens=0.05, stem=None, margin=7, spread=1.0, flat=1.0, hands=0.0, shape=None):
    """A whole crown or a great bough of it at a distance: a lumpy mass of leaves in three layers, the deepest
    in the dark, the upper ones in the light; `stem`: (width at the foot, colours) of the limbs showing through
    from the cell's bottom centre. `shape`: (top, bottom) of a whole crown filling the cell, as heights (0..1 up it) at
    xn = -1..1 across it; otherwise a lumpy mass about the cell's middle."""
    y0, y1 = rect[1], rect[3]
    if shape:
        cx, hw, hh = (rect[0] + rect[2]) * 0.5, (rect[2] - rect[0]) * 0.5 - margin, y1 - y0 - 2 * margin
        ph = rng.uniform(0, 6.28, 4)
        lump = lambda xn: 0.06 * math.sin(xn * 9 + ph[0]) + 0.04 * math.sin(xn * 17 + ph[1])
        top = lambda xn: shape[0](xn) * (1 + lump(xn)) - 0.03
        bot = lambda xn: shape[1](xn) + 0.05 * math.sin(xn * 11 + ph[2]) + 0.03 * math.sin(xn * 23 + ph[3])
        at = lambda xn, t: (cx + xn * hw, y1 - margin - t * hh)
        blobs, pts = [], []
        for _ in range(int(dens * 4 * hw * hh)):
            xn, t = rng.uniform(-1, 1), rng.random()
            if bot(xn) < t < top(xn):
                pts.append(at(xn, t))
        if stem:
            for xn in np.linspace(-0.62, 0.62, 5):
                e = at(xn + rng.normal(0, 0.05), bot(xn) + 0.22)
                _twig(cv, rng, (cx, y1 - 3), ((cx + e[0]) * 0.5, e[1] + (y1 - e[1]) * 0.3), stem[0], stem[0] * 0.6, stem[1], stem[2], nseg=4, wig=0.04)
                _twig(cv, rng, ((cx + e[0]) * 0.5, e[1] + (y1 - e[1]) * 0.3), e, stem[0] * 0.6, 2.0, stem[1], stem[2], nseg=4, wig=0.05)
    else:
        (cx, cy), blobs, pts = _blob_points(rng, rect, margin, nblob, spread, 0.26, 0.44, dens)
        if stem:
            for bx, by, r in blobs[::2]:
                _twig(cv, rng, (cx, y1 - 3), (bx, by), stem[0], 2.0, stem[1], stem[2], nseg=7, wig=0.04)
    order = rng.permutation(len(pts))
    for layer in range(3):
        for i in order[:int(len(pts) * (1.0, 0.7, 0.45)[layer])]:
            p = np.array(pts[i]) + rng.normal(0, 2.5, 2)
            up = 1 - (p[1] - y0) / (y1 - y0)  # (how high in the crown: the sun is overhead)
            near = min((math.hypot(p[0] - bx, p[1] - by) / r for bx, by, r in blobs), default=0.2)
            lit = float(np.clip((0.15, 0.45, 0.75)[layer] + 0.3 * (up - 0.5) * flat + 0.2 * (0.5 - near) + rng.normal(0, 0.12), 0, 1))
            c = _mix(lo * 0.5, hi, lit) * rng.uniform(0.92, 1.08)
            if layer and rng.random() < 0.015:
                c = _mix(rgb(160, 96, 50), rgb(190, 170, 70), rng.random())
            a = rng.normal(0, 1.3) if layer else rng.uniform(0, 6.28)
            l = rng.uniform(*ln)
            if rng.random() < hands and _inside(p, rect, int(l) + 3):
                hand(cv, rng, p, rect, l * 0.8, 8, c, wid=0.42, peak=0.5, stalk=0.5 * layer)
            elif _fits(p, a, l, rect, 3):
                leaf2(cv, p, a, l, l * wid, c, peak=0.62, pw=0.7, hamp=1.0, rough=rng.uniform(0.35, 0.5), shade=0.2, rib=0.15, hbase=0.5 * layer)


def paint_liana(cv, rng, rect):
    """A liana hanging from a bough: two woody stems twisting round one another, heart-shaped leaves of a climber
    along them, thin roots let down from it; it ends (the cell's bottom) in a tassel of them."""
    cx, w = (rect[0] + rect[2]) * 0.5, rect[2] - rect[0]
    y0, y1 = rect[1] + 3, rect[3] - 3
    ph = rng.uniform(0, 6.28, 4)
    stems = [lambda y, s=s: cx + s * 7 * math.sin(y * 0.021 + ph[0]) + 5 * math.sin(y * 0.0083 + ph[1 + (s > 0)]) for s in (-1, 1)]
    leaves = []
    for k, fx in enumerate(stems):
        end = y1 - (40 if k else 110)
        ys = np.arange(y0, end, 6.0)
        for ya, yb in zip(ys, ys[1:]):
            t = (ya - y0) / (end - y0)
            r = (2.6 if k == 0 else 1.8) * (1 - 0.6 * t ** 3)
            c = _mix(rgb(70, 54, 38), rgb(112, 92, 66), 0.5 + 0.5 * math.sin(ya * 0.3))
            cv.capsule((fx(ya), ya), (fx(yb), yb), r, r, c * 0.9, c, hamp=1.8, rough=0.85, shade=0.25, hbase=0.5 * k)
            if rng.random() < 0.3 and t < 0.92:
                leaves.append((np.array([fx(ya), ya]), (1 if rng.random() < 0.5 else -1) * rng.uniform(1.6, 2.6)))
        for _ in range(3):  # the roots it lets down
            ya = rng.uniform(y0 + 0.3 * (end - y0), end)
            x, n = fx(ya) + rng.normal(0, 2), int(rng.uniform(8, 24))
            for i in range(n):
                if ya + 6 > y1:
                    break
                x2 = float(np.clip(x + rng.normal(0, 0.7), rect[0] + 4, rect[2] - 4))
                cv.capsule((x, ya), (x2, ya + 6), 0.7, 0.6, rgb(96, 78, 56), rgb(120, 100, 72), hamp=0.6, rough=0.8)
                x, ya = x2, ya + 6
    for q, a in leaves:
        l = rng.uniform(13, 19)
        e = q + _dir(a) * 5
        for _ in range(5):
            if _fits(e, a, l, rect, 3):
                cv.capsule(q, e, 0.8, 0.7, rgb(96, 110, 60), rgb(96, 110, 60), hamp=0.6, rough=0.6)
                leaf2(cv, e, a, l, l * 0.72, _mix(rgb(40, 88, 34), rgb(96, 144, 54), rng.random()), peak=0.42, pw=0.6, hamp=1.3, rough=0.35, shade=0.22,
                      rib=0.3, hbase=2.0)
                break
            l *= 0.82


# (dark and light ends of each kind's leaves)
BROAD = [(rgb(26, 66, 28), rgb(86, 136, 48)), (rgb(64, 112, 38), rgb(138, 178, 66)), (rgb(22, 62, 42), rgb(62, 122, 78))]
KAPOK = (rgb(48, 92, 34), rgb(112, 156, 62))
# a whole crown's outline from the side: its (top, bottom) as heights up the cell at xn = -1..1 across it
JG_SHAPE = (lambda xn: max(0.0, 1 - abs(xn) ** 2.6) ** 0.5, lambda xn: 0.1 + 0.3 * abs(xn) ** 1.6)  # a round-topped dome
KP_SHAPE = (lambda xn: max(0.0, 1 - abs(xn) ** 3.2) ** 0.4, lambda xn: 0.34 - 0.2 * abs(xn) ** 1.2 + 0.5 * abs(xn) ** 4)  # broad and flat, on level limbs


def build_jungle_textures():
    rng = np.random.default_rng(9707)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_pale_bark(cv, rng, JG_BARK)
    paint_kapok_bark(cv, rng, KP_BARK)
    paint_liana(cv, rng, LIANA)
    paint_broad_spray(cv, rng, JG_SPRAYS[0][0], *BROAD[0], (22, 31), 0.4)
    paint_cecropia(cv, rng, JG_SPRAYS[1][0])
    paint_broad_spray(cv, rng, JG_SPRAYS[2][0], *BROAD[2], (30, 42), 0.5, pw=0.55, rib=0.4, veins=0.14, step=15.0)
    paint_mass(cv, rng, JG_CLOUDS[0], *BROAD[0], (11, 17), 0.42, dens=0.05)
    paint_mass(cv, rng, JG_CLOUDS[1], *BROAD[1], (11, 16), 0.42, dens=0.045, hands=0.3)
    for rect in KP_SPRAYS:
        paint_kapok_spray(cv, rng, rect)
    paint_mass(cv, rng, KP_WHOLE, *KAPOK, (7, 11), 0.34, dens=0.075, stem=(12.0, rgb(58, 54, 46), rgb(120, 114, 100)), flat=0.8, margin=5, shape=KP_SHAPE)
    paint_mass(cv, rng, JG_WHOLE[0], *BROAD[0], (7, 11), 0.42, dens=0.085, stem=(7.0, rgb(54, 46, 38), rgb(116, 104, 86)), margin=5, shape=JG_SHAPE)
    paint_mass(cv, rng, JG_WHOLE[1], *BROAD[1], (7, 11), 0.42, dens=0.075, stem=(7.0, rgb(54, 46, 38), rgb(116, 104, 86)), hands=0.3, margin=5, shape=JG_SHAPE)
    paint_buttress(cv, rng, JG_BUTT, (rgb(48, 40, 32), rgb(100, 88, 72), rgb(138, 126, 106)), 1.7, 0.85)
    paint_buttress(cv, rng, KP_BUTT, (rgb(54, 50, 44), rgb(108, 102, 90), rgb(144, 138, 122)), 2.1, 0.8)
    finish_cards(cv, JUNGLE, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def tubew(mb, pts, radii, sides, rect, vper, wraps=1, ground=False, v0=0.0, lump=None):
    """build_utah.tube() for a stout trunk: the bark strip goes `wraps` times round it (`sides` a multiple of that),
    and lump(i, j) scales the radius at ring i, side j (a fluted, swollen trunk)."""
    pts = [np.array(p, float) for p in pts]
    n = len(pts)
    s, e1, rings = v0, None, []
    x0, y0, x1, y1 = rect[0] + 1.0, rect[1] + 2.0, rect[2] - 1.0, rect[3] - 2.0
    for i in range(n):
        t = unit(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)])
        if i:
            s += float(np.linalg.norm(pts[i] - pts[i - 1]))
        if e1 is None:
            e1 = unit(np.array([1.0, 0, 0]) - t * t[0])
        e1 = unit(e1 - t * np.dot(e1, t))
        e2 = np.cross(t, e1)
        m = (s / vper) % 2.0
        v = (y1 - (y1 - y0) * (m if m <= 1 else 2 - m)) / SIZE
        ids, nr = [], []
        for j in range(sides):
            a = 2 * math.pi * j / sides
            d = e1 * math.cos(a) + e2 * math.sin(a)
            p = pts[i] + d * radii[i] * (lump(i, j) if lump else 1.0)
            if ground and i == 0:
                p[1] = 0.0
            ids.append(mb.vert(p))
            nr.append(d)
        rings.append((ids, nr, v))
    for (ia, na, va), (ib, nb, vb) in zip(rings, rings[1:]):
        for j in range(sides):
            k = (j + 1) % sides
            fa = (j * wraps / sides) % 1.0
            ua, ub = (x0 + (x1 - x0) * fa) / SIZE, (x0 + (x1 - x0) * (fa + wraps / sides)) / SIZE
            mb.tri((ia[j], ia[k], ib[k]), ((ua, va), (ub, va), (ub, vb)), (na[j], na[k], nb[k]))
            mb.tri((ia[j], ib[k], ib[j]), ((ua, va), (ub, vb), (ua, vb)), (na[j], nb[k], nb[j]))


def spray(mb, rng, p, axis, s, rect, cn, back=0.4, floor=None, roll=None, wide=1.0):
    """One cell on a card about `p`, along `axis`, turned any way round it (or by `roll`); kept above `floor`."""
    axis = unit(axis)
    e1 = unit(np.cross(axis, UP if abs(axis[1]) < 0.9 else np.array([1.0, 0, 0])))
    a = rng.uniform(0, math.pi) if roll is None else roll
    side = e1 * math.cos(a) + np.cross(axis, e1) * math.sin(a)
    w = s * (rect[2] - rect[0]) / (rect[3] - rect[1]) * wide
    base = np.asarray(p, float) - axis * s * back
    if floor is not None:
        lo = min(base[1], base[1] + axis[1] * s) - abs(side[1]) * w * 0.5
        if lo < floor:
            base = base + UP * (floor - lo)
    card(mb, rng, base, axis, side, s, w, rect, cn)


def shell_spray(mb, rng, p, nrm, s, rect, cn, floor=None, turn=0.7, wide=1.0):
    """One cell on a card about `p`, facing out along `nrm` (the crown's shell there), its foot down the shell and
    turned up to `turn` either way; kept above `floor`."""
    nrm = unit(nrm)
    h = unit(np.array([nrm[0], 0.0, nrm[2]]) + 1e-6)
    u = unit(UP - nrm * nrm[1]) if abs(nrm[1]) < 0.9 else unit(h - nrm * np.dot(h, nrm))
    a = rng.normal(0, turn)
    u = unit(u * math.cos(a) + np.cross(nrm, u) * math.sin(a))
    side = np.cross(nrm, u)
    w = s * (rect[2] - rect[0]) / (rect[3] - rect[1]) * wide
    base = np.asarray(p, float) - u * s * 0.5
    if floor is not None:
        lo = min(base[1], base[1] + u[1] * s) - abs(side[1]) * w * 0.5
        if lo < floor:
            base = base + UP * (floor - lo)
    card(mb, rng, base, u, side, s, w, rect, cn)


def flat_card(mb, rng, c, nrm, sx, sz, rect, cn, az=None):
    """A cell laid flat (its face along `nrm`), sx by sz, about `c`."""
    az = rng.uniform(0, 6.28) if az is None else az
    h = np.array([math.cos(az), 0.0, math.sin(az)])
    nrm = unit(nrm)
    u = unit(h - nrm * np.dot(h, nrm))
    card(mb, rng, np.asarray(c, float) - u * sz * 0.5, u, np.cross(nrm, u), sz, sx, rect, cn)


def shell_spots(rng, n, heart, ext, fr, ty=(-0.7, 0.95), have=()):
    """`n` places through a crown's shell (an ellipsoid about `heart`), each the candidate farthest from those there are."""
    pts, out = [np.asarray(p, float) for p in have], []
    for _ in range(n):
        best, bd = None, -1.0
        for _ in range(24):
            y, phi = rng.uniform(*ty), rng.uniform(0, 2 * math.pi)
            r = math.sqrt(max(0.0, 1 - y * y))
            p = heart + np.array([r * math.cos(phi), y, r * math.sin(phi)]) * ext * rng.uniform(*fr)
            d = min((float(np.linalg.norm((p - q) / ext)) for q in pts), default=9.0)
            if d > bd:
                best, bd = p, d
        pts.append(best)
        out.append(best)
    return out


def buttress_card(mb, az, r_in, reach, h, rect, bend=0.0, segs=1):
    """A plank buttress on a card standing out from the trunk along `az`, `reach` from the axis and `h` high
    at the trunk; `bend`: how far its foot swings aside (segs > 1: a curve). The far twins' (a near model's is
    solid: buttress())."""
    out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
    at = lambda u: out * (r_in + (reach - r_in) * u) + tang * bend * u * u
    nr = unit(out * 0.55 + UP * 0.6)
    for s in range(segs):
        ua, ub = s / segs, (s + 1) / segs
        pts = [at(ua), at(ub), at(ub) + UP * h, at(ua) + UP * h]
        mb.quad(pts, [cell_uv(rect, ua, 0), cell_uv(rect, ub, 0), cell_uv(rect, ub, 1), cell_uv(rect, ua, 1)], [nr] * 4)


BUTT_SINK = 0.1  # a buttress's underside lies this far under y = 0 (the game sets a tree a little into the ground besides)
TOE_SINK, TOE_PLANK = 0.05, 0.7  # (buttress_round(): its root's top edge, this far under y = 0 where it ends; where the root leaves the plank)


def buttress(mb, az, r_in, reach, h, bark, vper, girth, thick, power=2.0, root=0.15, bend=0.0, rings=4):
    """A plank buttress, solid: a plate of the trunk's own wood standing out from it along `az`, from `r_in`
    (inside the trunk) to `reach` from the axis and `h` high at the trunk, its top edge sweeping down in a hollow
    curve (`power`) to a surface root `root` high that dives into the soil at `reach`; `bend`: how far its foot
    swings aside. `thick` = half its width (at the ground by the trunk, at the ground at its end, at its top edge
    by the trunk, at its top edge at its end): thick at its foot, a narrow rounded edge on top. Two sides and
    the top, closed at its end; open inside the trunk and under the ground (BUTT_SINK).

    Its bark is the trunk's own strip `bark`, at the trunk's scale (`vper` metres up the strip; its width is
    `girth` metres, as round the trunk: the game draws the strip from the full-size scan, tools/plants/
    bark_strips.py), the grain upright as the trunk's: across the strip along the buttress (turning back where the
    strip ends: no face leaves it), up the strip with height. The top edge takes the texels just under it."""
    out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
    at = lambda u: out * (r_in + (reach - r_in) * u) + tang * bend * u * u
    tb0, tb1, te0, te1 = thick
    first = len(mb.verts)
    u_end = 0.8  # (the last ring; from there the root goes down to a point in the soil at `reach`)
    us = [u_end * i / (rings - 1) for i in range(rings)]
    cs = [at(u) for u in us]
    top = [(h - root) * (1 - u) ** power + root for u in us]
    side = [unit(np.cross(UP, out * (reach - r_in) + tang * 2 * bend * u)) for u in us]
    tb = [_mix(tb0, tb1, u / u_end) for u in us]
    te = [_mix(te0, te1, u / u_end) for u in us]
    tip = at(1.0) - UP * BUTT_SINK
    # positions: [ring][-1 left, +1 right] -> (the foot, the top edge)
    P = [{sg: (c + side[i] * sg * tb[i] - UP * BUTT_SINK, c + side[i] * sg * te[i] + UP * top[i]) for sg in (-1, 1)} for i, c in enumerate(cs)]
    # the strip: across it with the distance along the buttress, there and back; up it with height
    x0, y0, x1, y1 = bark[0] + 1.0, bark[1] + 2.0, bark[2] - 1.0, bark[3] - 2.0
    dist = [0.0]
    for a, b in zip(cs + [tip], (cs + [tip])[1:]):
        dist.append(dist[-1] + float(np.hypot(b[0] - a[0], b[2] - a[2])))
    fu, f, sgn = [], (az * 2.3 % 1.0) * max(0.0, 1 - dist[-1] / girth), 1.0
    for i, d in enumerate(dist):
        if i:
            step = (d - dist[i - 1]) / girth
            assert step < 1.0, "a buttress's ring further from the last than the strip is wide"
            if not 0.0 <= f + sgn * step <= 1.0:
                sgn = -sgn
            f += sgn * step
        fu.append(f)
    kv = min(1.0, vper / (h + BUTT_SINK)) / vper  # (a plank taller than the strip is long: the bark drawn out a little)
    v_off = (az * 1.7 % 1.0) * (1 - (h + BUTT_SINK) * kv)
    uv = lambda i, y: ((x0 + (x1 - x0) * fu[i]) / SIZE, (y1 - (y1 - y0) * (v_off + (y + BUTT_SINK) * kv)) / SIZE)
    n = rings
    # normals: each side's own, turned a little upwards at the top edge; the top's rounded across
    def ring_avg(fn):
        seg = [fn(i) for i in range(n - 1)]
        return [unit(seg[max(i - 1, 0)] + seg[min(i, n - 2)]) for i in range(n)]
    def side_n(sg):
        def f(i):
            g = unit(np.cross(P[i + 1][sg][0] - P[i][sg][0], P[i][sg][1] - P[i][sg][0]))
            return g if np.dot(g, side[i]) * sg > 0 else -g
        return ring_avg(f)
    ns = {sg: side_n(sg) for sg in (-1, 1)}
    def up_n(i):
        e = (cs[i + 1] + UP * top[i + 1]) - (cs[i] + UP * top[i])
        g = unit(np.cross(side[i], e))
        return g if g[1] > 0 else -g
    nu = ring_avg(up_n)
    n_tip = unit(unit(tip - cs[-1]) + UP * 0.6)

    def face(pts, uvs, nrs):  # (wound so that it faces the way its normals do)
        g = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        if np.dot(g, np.sum(nrs, axis=0)) < 0:
            pts, uvs, nrs = pts[::-1], uvs[::-1], nrs[::-1]
        (mb.quad if len(pts) == 4 else lambda p, t, m: mb.tri([mb.vert(q) for q in p], t, m))(pts, uvs, nrs)

    edge_v = lambda i: top[i] - 2 * te[i]  # (the top edge's far side: the texels that far under it)
    for sg in (-1, 1):
        nt = [unit(ns[sg][i] + nu[i] * 0.35) for i in range(n)]
        for i in range(n - 1):
            j = i + 1
            face([P[i][sg][0], P[j][sg][0], P[j][sg][1], P[i][sg][1]], [uv(i, -BUTT_SINK), uv(j, -BUTT_SINK), uv(j, top[j]), uv(i, top[i])],
                 [ns[sg][i], ns[sg][j], nt[j], nt[i]])
        face([P[-1][sg][0], tip, P[-1][sg][1]], [uv(n - 1, -BUTT_SINK), uv(n, -BUTT_SINK), uv(n - 1, top[-1])], [ns[sg][-1], n_tip, nt[-1]])
    nl, nr_ = [unit(nu[i] + ns[-1][i] * 0.8) for i in range(n)], [unit(nu[i] + ns[1][i] * 0.8) for i in range(n)]
    for i in range(n - 1):
        j = i + 1
        face([P[i][-1][1], P[j][-1][1], P[j][1][1], P[i][1][1]], [uv(i, top[i]), uv(j, top[j]), uv(j, edge_v(j)), uv(i, edge_v(i))], [nl[i], nl[j], nr_[j], nr_[i]])
    face([P[-1][-1][1], tip, P[-1][1][1]], [uv(n - 1, top[-1]), uv(n, top[-1] - te[-1]), uv(n - 1, edge_v(n - 1))], [nl[-1], n_tip, nr_[-1]])
    mb.sunk = getattr(mb, "sunk", []) + list(range(first, len(mb.verts)))  # (finish_tree leaves these under the ground)


def buttress_round(mb, az, r_in, reach, h, bark, vper, girth, thick, power=2.0, root=0.15, bend=0.0, rings=8, fillet=(0.6, 0.1)):
    """A plank buttress for a tree seen from close by (the canopy giant's): as buttress(), solid and barked as the
    trunk, but round wherever its edge shows, and no point at its end.

    In section it is a foot under the ground (BUTT_SINK), a shoulder each side and a crest between them: a rounded
    bead along the whole of its top edge, not a card's edge or a flat strip. `thick` = half its width (at the ground
    by the trunk, at the ground at its end, at its shoulders by the trunk, at its shoulders at its end); the bead is
    as high as 0.8 of the shoulders' half width.

    Its top edge, from the trunk: `fillet` = (how much higher than `h` it leaves the trunk, over what share of its
    length it comes down to the plank's own curve): it comes out of the trunk all but upright, thin there and
    swelling to its width, so the trunk's outline runs into the buttress's without a step. Then the plank's hollow
    curve (`power`), down to the root's height TOE_PLANK of the way out, the rings closer where it turns, so that
    no corner shows in its outline; from there the root runs on, a round root lying on the ground, all but level
    and then rounding over into the soil just short of `reach`: where it ends is where the ground closes over it
    (TOE_SINK). Its last ring is all under the ground, open."""
    out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
    tb0, tb1, ts0, ts1 = thick
    reach -= tb1  # (its end is as wide as that: no further from the axis than a point at `reach`)
    at = lambda u: out * (r_in + (reach - r_in) * u) + tang * bend * u * u
    first = len(mb.verts)
    fh, fu_ = fillet
    top_at = lambda u: ((h - root) * max(0.0, 1 - u / TOE_PLANK) ** power + fh * max(0.0, 1 - u / fu_) ** 3
                        + (root + TOE_SINK) * (1 - max(0.0, (u - 0.55) / 0.45) ** 5) - TOE_SINK)
    # Two rings along the root; the others where the top edge turns (as much of its turning, and a little of its
    # length, between each two).
    fine = np.linspace(0.0, TOE_PLANK, 401)
    x, y = fine * (reach - r_in), np.array([top_at(u) for u in fine])
    seg = np.hypot(np.diff(x), np.diff(y))
    ang = np.arctan2(np.diff(y), np.diff(x))
    m = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(ang, prepend=ang[0])) + 0.5 * seg / seg.sum())])
    us = [float(np.interp(m[-1] * i / (rings - 3), m, fine)) for i in range(rings - 2)] + [TOE_PLANK + (1 - TOE_PLANK) * f for f in (0.6, 1.0)]
    n = rings
    cs = [at(u) for u in us]
    top = [top_at(u) for u in us]
    side = [unit(np.cross(UP, out * (reach - r_in) + tang * 2 * bend * u)) for u in us]
    tb = [_mix(tb0, tb1, u) for u in us]
    swell = lambda u: 0.3 + 0.7 * smoothstep(0.0, 1.0, u / (1.5 * fu_))  # (thin where it comes out of the trunk)
    ts = [_mix(ts0, ts1, u) * swell(u) for u in us]
    tb[-1] *= 0.7  # (its end drawn in)
    ts[-1] *= 0.7
    sh = [max(top[i] - 0.8 * ts[i], -BUTT_SINK + 0.005) for i in range(n)]  # the shoulders' height
    # positions: [ring][-1 left, +1 right] -> (the foot, the shoulder); C: the crest
    P = [{sg: (c + side[i] * sg * tb[i] - UP * BUTT_SINK, c + side[i] * sg * ts[i] + UP * sh[i]) for sg in (-1, 1)} for i, c in enumerate(cs)]
    C = [c + UP * top[i] for i, c in enumerate(cs)]
    # the strip: across it with the distance along the buttress, there and back; up it with height
    x0, y0, x1, y1 = bark[0] + 1.0, bark[1] + 2.0, bark[2] - 1.0, bark[3] - 2.0
    dist = [0.0]
    for a, b in zip(cs, cs[1:]):
        dist.append(dist[-1] + float(np.hypot(b[0] - a[0], b[2] - a[2])))
    fu, f, sgn = [], (az * 2.3 % 1.0) * max(0.0, 1 - dist[-1] / girth), 1.0
    for i, d in enumerate(dist):
        if i:
            step = (d - dist[i - 1]) / girth
            assert step < 1.0, "a buttress's ring further from the last than the strip is wide"
            if not 0.0 <= f + sgn * step <= 1.0:
                sgn = -sgn
            f += sgn * step
        fu.append(f)
    tall = h + fh + BUTT_SINK
    kv = min(1.0, vper / tall) / vper  # (a plank taller than the strip is long: the bark drawn out a little)
    v_off = (az * 1.7 % 1.0) * (1 - tall * kv)
    uv = lambda i, y: ((x0 + (x1 - x0) * fu[i]) / SIZE, (y1 - (y1 - y0) * (v_off + (y + BUTT_SINK) * kv)) / SIZE)

    # normals: each side's own at its foot; the crest's, upwards square to the top edge; the shoulders' between the two
    def ring_avg(fn):
        seg = [fn(i) for i in range(n - 1)]
        return [unit(seg[max(i - 1, 0)] + seg[min(i, n - 2)]) for i in range(n)]

    def side_n(sg):
        def f(i):
            g = unit(np.cross(P[i + 1][sg][0] - P[i][sg][0], P[i][sg][1] - P[i][sg][0]))
            return g if np.dot(g, side[i]) * sg > 0 else -g
        return ring_avg(f)

    def up_n(i):
        g = unit(np.cross(side[i], C[i + 1] - C[i]))
        return g if g[1] > 0 else -g
    ns = {sg: side_n(sg) for sg in (-1, 1)}
    nu = ring_avg(up_n)

    def face(pts, uvs, nrs):  # (wound so that it faces the way its normals do)
        g = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        if np.dot(g, np.sum(nrs, axis=0)) < 0:
            pts, uvs, nrs = pts[::-1], uvs[::-1], nrs[::-1]
        mb.quad(pts, uvs, nrs)

    for sg in (-1, 1):
        nm = [unit(ns[sg][i] + nu[i] * 0.75) for i in range(n)]
        for i in range(n - 1):
            j = i + 1
            face([P[i][sg][0], P[j][sg][0], P[j][sg][1], P[i][sg][1]], [uv(i, -BUTT_SINK), uv(j, -BUTT_SINK), uv(j, sh[j]), uv(i, sh[i])],
                 [ns[sg][i], ns[sg][j], nm[j], nm[i]])
            face([P[i][sg][1], P[j][sg][1], C[j], C[i]], [uv(i, sh[i]), uv(j, sh[j]), uv(j, top[j]), uv(i, top[i])], [nm[i], nm[j], nu[j], nu[i]])
    mb.sunk = getattr(mb, "sunk", []) + list(range(first, len(mb.verts)))  # (finish_tree leaves these under the ground)


def finish_tree(mb):
    """As build_utah.finish_plant (every vertex on or above the ground), but the buttresses' feet stay under it."""
    under = {i: mb.verts[i] for i in getattr(mb, "sunk", []) if mb.verts[i][1] < 0}
    mb = finish_plant(mb)
    for i, v in under.items():
        mb.verts[i] = v
    return mb


def fit_crown(mb, size, y0, name=""):
    """Bring the model to `size` = (x, y, z) extents by stretching what is above `y0` (the crown): sideways
    about the axis, upwards from y0. What is below stays as it is."""
    v = np.array(mb.verts, float)
    hi = v[:, 1] > y0
    ex = v.max(0) - v.min(0)
    k = np.array([size[0] / ex[0], (size[1] - y0) / (v[:, 1].max() - y0), size[2] / ex[2]])
    print("   crown stretched by", k.round(2).tolist())
    assert np.abs(k - 1).max() < 0.2, (name, "the crown wants stretching by", k.round(2).tolist())
    c = (v[hi].max(0) + v[hi].min(0)) * 0.5
    v[hi, 0] = (v[hi, 0] - c[0]) * k[0] + c[0] * 0.5  # (and half way back over its foot)
    v[hi, 2] = (v[hi, 2] - c[2]) * k[2] + c[2] * 0.5
    v[hi, 1] = y0 + (v[hi, 1] - y0) * k[1]
    mb.verts = [tuple(float(x) for x in r) for r in v]
    return mb


def _ell(rx, rz, phi):
    """An ellipse's radius along phi."""
    return rx * rz / math.hypot(rz * math.cos(phi), rx * math.sin(phi))


def build_acacia(seed, size, fork, nl=4, nrim=9, far=False):
    """An umbrella thorn: a short dark trunk, a little crooked, forking at `fork` into `nl` limbs that fan up and
    out and fork again under the crown: a flat layer of leaf, cards of it laid level side by side and a second
    tier under them, and stretches of it seen from the side standing round the rim and through the middle,
    so that from the trail it is a flat-topped parasol. The far twin: the stem, the whole crown from the side
    on three crossed cards, its top laid over them."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    H, rx, rz = size[1], size[0] * 0.5, size[2] * 0.5
    th = 1.3  # how deep the layer of leaf is
    k = math.sqrt(rx * rz) / 4.0
    lean = np.array([rng.normal(0, 0.22), 0.0, rng.normal(0, 0.22)])
    F = lean + UP * fork
    hub = UP * (H - 2.4)
    cn = lambda p: unit(unit((np.asarray(p, float) - hub) * np.array([1, 2.0, 1]) + 1e-6) * 0.55 + UP * 0.75)
    if far:
        tube(mb, [np.zeros(3), F], [0.27, 0.16], 3, AC_BARK, 1.6, ground=True)
        a0 = rng.uniform(0, math.pi)
        for i in range(3):
            az = a0 + i * math.pi / 3 + rng.normal(0, 0.06)
            side = np.array([math.cos(az), 0, math.sin(az)]) * 2 * _ell(rx, rz, az) * 0.98
            card_strip(mb, rng, [(lean + UP * (fork - 0.05), side, 0.0), (lean * 0.3 + UP * H, side, 1.0)], AC_WHOLE, cn)
        for i in range(2):  # (its top, looked up at from under it)
            flat_card(mb, rng, UP * (H - 0.55 - 0.3 * i), UP, (1.6 - 0.5 * i) * rx, (1.6 - 0.5 * i) * rz, AC_TOPS[i], cn, az=math.pi / 2 + i)
        return fit_crown(mb, size, fork + 0.4)
    kink = np.array([rng.normal(0, 0.07), 0.0, rng.normal(0, 0.07)])
    tube(mb, [np.zeros(3), lean * 0.4 + kink + UP * fork * 0.5, F], [0.3, 0.185, 0.165], 5, AC_BARK, 1.6, twist=0.3, ground=True, v0=rng.uniform(0, 1))
    phi0 = rng.uniform(0, 6.28)
    for i in range(nl):
        phi = phi0 + 2 * math.pi * (i + rng.uniform(-0.18, 0.18)) / nl
        out = np.array([math.cos(phi), 0, math.sin(phi)])
        rr = _ell(rx, rz, phi) * rng.uniform(0.5, 0.64)
        pe = out * rr + UP * (H - th + rng.uniform(0.0, 0.3))
        ctrl = np.array([F[0] + 0.42 * (pe[0] - F[0]), F[1] + 0.7 * (pe[1] - F[1]), F[2] + 0.42 * (pe[2] - F[2])])
        path = gnarl(rng, bezier(F + out * 0.05, ctrl, pe, 3), 0.07)
        tube(mb, path, [0.105, 0.085, 0.06, 0.028], 3, AC_BARK, 1.6, twist=0.3, v0=rng.uniform(0, 1))
        for sg in (-1, 1):  # it forks again
            phi2 = phi + sg * rng.uniform(0.45, 0.8)
            e = np.array([math.cos(phi2), 0, math.sin(phi2)]) * _ell(rx, rz, phi2) * rng.uniform(0.62, 0.8) + UP * (H - th + rng.uniform(0.15, 0.45))
            tube(mb, [path[1 if sg < 0 else 2], e], [0.05, 0.02], 3, AC_BARK, 1.6, v0=rng.uniform(0, 1))
    # the layer of leaf from above and below
    disc = []
    for tier, n, rmax, y, s in ((0, 10, 0.66, H - 0.5, 3.05 * k), (1, 4, 0.5, H - th + 0.1, 2.5 * k)):
        for _ in range(n):
            best, bd = None, -1.0
            for _ in range(24):
                a, r = rng.uniform(0, 6.28), rmax * math.sqrt(rng.random())
                p = np.array([r * math.cos(a), float(tier), r * math.sin(a)])
                d = min((float(np.linalg.norm(p - q)) for q in disc), default=9.0)
                if d > bd:
                    best, bd = p, d
            disc.append(best)
            rho = math.hypot(best[0], best[2])
            out = unit(np.array([best[0], 0, best[2]]) + 1e-6)
            c = np.array([best[0] * rx, y - 0.3 * rho ** 2 + rng.uniform(-0.1, 0.1), best[2] * rz])
            ss = s * rng.uniform(0.92, 1.08)
            flat_card(mb, rng, c, UP + out * 0.14 * rho + rng.normal(0, 0.04, 3), ss, ss, AC_TOPS[int(rng.integers(2))], cn)
    # and from the side: round the rim, and across the middle
    aspect = (AC_SIDES[0][3] - AC_SIDES[0][1]) / (AC_SIDES[0][2] - AC_SIDES[0][0])
    a0 = rng.uniform(0, 6.28)
    for i in range(nrim + 5):
        rim = i < nrim
        if rim:
            phi = a0 + 2 * math.pi * (i + rng.uniform(-0.2, 0.2)) / nrim
            out = np.array([math.cos(phi), 0, math.sin(phi)])
            c = out * np.array([rx, 0, rz]) * rng.uniform(0.68, 0.78)
            tang = unit(np.array([-rx * math.sin(phi), 0, rz * math.cos(phi)]))
            b = rng.normal(0, 0.25)
            side = unit(tang * math.cos(b) + out * math.sin(b))
            axis = unit(UP + out * rng.uniform(0.1, 0.4))
            drop = 0.3
        else:
            phi, rho = rng.uniform(0, 6.28), rng.uniform(0.1, 0.42)
            c = np.array([rho * math.cos(phi) * rx, 0, rho * math.sin(phi) * rz])
            b = rng.uniform(0, math.pi)
            side = np.array([math.cos(b), 0, math.sin(b)])
            axis = unit(UP + rng.normal(0, 0.12, 3))
            drop = 0.05
        w = rng.uniform(3.1, 3.7) * k
        cut = rng.uniform(0.3, 0.42)  # (not all of the twigs under it)
        h = w * aspect * rng.uniform(0.95, 1.1) * (1 - cut)
        top = c + UP * (H - drop - rng.uniform(0.0, 0.15))
        card_strip(mb, rng, [(top - axis * h, side * w, cut), (top, side * w, 1.0)], AC_SIDES[int(rng.integers(2))], cn)
    return fit_crown(mb, size, fork + 0.4)


def build_baobab(seed, size, far=False):
    """A baobab: a vast trunk, swollen and fluted, spreading at the foot and drawing in at the shoulder five metres
    up; from there a handful of short thick branches, each forking into stubby twigs with a little leaf at their
    ends. The far twin: the trunk five-sided, its head from the side on three crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    H, R = size[1], (size[0] + size[2]) * 0.25
    hub = UP * 5.4
    cn = lambda p: unit(unit(np.asarray(p, float) - hub + 1e-6) * 0.6 + UP * 0.6)
    ph = rng.uniform(0, 6.28, 3)
    flute = lambda i, j: 1 + (0.07 * math.sin(3 * j * math.pi / 4 + ph[0] + 0.3 * i) + 0.045 * math.sin(5 * j * math.pi / 4 + ph[1]) + rng.normal(0, 0.015)) * (i < 5)
    off = lambda y: np.array([0.08 * math.sin(y * 0.9 + ph[2]), y, 0.08 * math.cos(y * 0.7 + ph[2])])
    if far:
        tube(mb, [off(0.0), off(0.6), off(4.3), off(5.5)], [1.9, 1.72, 1.45, 0.8], 4, BB_BARK, 3.0, ground=True)
        a0 = rng.uniform(0, math.pi)
        w = 2 * R * 1.02
        for i in range(3):
            az = a0 + i * math.pi / 3 + rng.normal(0, 0.06)
            side = np.array([math.cos(az), 0, math.sin(az)]) * w
            card_strip(mb, rng, [(UP * 5.25, side, 0.0), (UP * H, side, 0.82)], BB_WHOLE, cn)
        return fit_crown(mb, size, 5.6)
    tubew(mb, [off(0.0), off(0.55), off(2.6), off(4.3), off(5.2), off(5.75)], [1.86, 1.7, 1.62, 1.42, 1.1, 0.45], 8, BB_BARK, 3.0, wraps=4, ground=True,
          lump=flute)
    nb = 7
    a0 = rng.uniform(0, 6.28)
    for i in range(nb):
        az = a0 + 2 * math.pi * (i + rng.uniform(-0.22, 0.22)) / (nb - 1)
        el = math.radians(78 if i == 0 else rng.uniform(14, 50))
        out = np.array([math.cos(az), 0, math.sin(az)])
        d = unit(out * math.cos(el) + UP * math.sin(el))
        p0 = off(5.5) if i == 0 else off(5.1) + out * 0.7
        L = rng.uniform(2.2, 2.8) * R / 4.24 * (0.8 if i == 0 else 1.0)
        mid = p0 + d * L * 0.5 + UP * 0.2 + rng.normal(0, 0.14, 3)
        pe = p0 + d * L + rng.normal(0, 0.1, 3)
        r0 = 0.62 if i == 0 else rng.uniform(0.48, 0.58)
        tube(mb, [p0, mid, pe], [r0, r0 * 0.62, 0.17], 4, BB_BARK, 3.0, v0=rng.uniform(0, 1))
        ends = [(pe, unit(pe - mid), rng.uniform(1.5, 1.9))]
        for q, r, sg in ((mid, 0.2, 1), (pe, 0.15, -1)):
            b = sg * rng.uniform(0.6, 1.1)
            t = np.array([d[0] * math.cos(b) - d[2] * math.sin(b), d[1] + rng.uniform(0.0, 0.5), d[0] * math.sin(b) + d[2] * math.cos(b)])
            t = unit(t if i else t + out * sg * 0.6)
            e = q + t * rng.uniform(0.9, 1.3)
            tube(mb, [q, e], [r, 0.05], 3, BB_BARK, 3.0, v0=rng.uniform(0, 1))
            ends.append((e, t, rng.uniform(1.25, 1.65)))
        for e, t, s in ends:  # (two cards of twigs at each end, crossed)
            roll = rng.uniform(0, math.pi)
            for k in range(2):
                spray(mb, rng, e, t + rng.normal(0, 0.15, 3), s * (1.0 - 0.15 * k), BB_TWIGS[int(rng.integers(2))], cn, back=0.04, floor=5.3, roll=roll + k * 1.57)
    return fit_crown(mb, size, 5.8)


def build_savgrass(seed, size, ninner, nouter):
    """A clump of tall grass: cards of it crossing at the middle, more leaning out round them (as build_plants.py's dry grass)."""
    mb = bp.build_drygrass(seed, ninner, nouter, size[1], 0.82, SG_CLUMPS, 0.16, (10, 34))
    return fit(mb, size)


def build_savgrass_far(seed, size):
    """The far twin: three crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        az = a0 + i * math.pi / 3 + rng.normal(0, 0.1)
        side = np.array([math.cos(az), 0, math.sin(az)])
        card_strip(mb, rng, [(np.zeros(3), side * size[0], 0.0), (UP * size[1], side * size[0], 1.0)], SG_CLUMPS[i % 2],
                   lambda p: unit(UP * 0.85 + unit(np.array([p[0], 0, p[2]]) + 1e-3) * 0.45))
    return fit(mb, size)


def _crown(heart, ext):
    return lambda p: unit(unit((np.asarray(p, float) - heart) / ext * ext.max() + 1e-6) * 0.8 + UP * 0.45)


def build_jungle(seed, size, cb, kind, ncards=40, nl=5, far=False):
    """A rainforest canopy tree: a straight pale trunk, three low buttresses at its foot, bare to `cb`; boughs
    going up and out into a dense round-topped crown of leafy sprays (`kind`: which leaves), a mass of leaf on
    crossed cards at its heart so that no daylight comes through, a liana or two hanging from the boughs. The
    far twin: the stem, the whole crown from the side on three crossed cards and leaf laid round its dome."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    H, rx, rz = size[1], size[0] * 0.5, size[2] * 0.5
    lean = np.array([rng.normal(0, 0.012), 0.0, rng.normal(0, 0.012)])
    at = lambda y: lean * y + UP * y
    ext = np.array([rx, (H - cb) * 0.5, rz])
    heart = at(cb + ext[1])
    cn = _crown(heart, ext)
    r0 = 0.02 * H + 0.03
    cells, cloud, whole = JG_SPRAYS[kind], JG_CLOUDS[kind == 1], JG_WHOLE[kind == 1]
    a0 = rng.uniform(0, math.pi)
    if far:
        tube(mb, [np.zeros(3), at(cb + 1.0)], [r0 * 1.35, r0 * 0.75], 3, JG_BARK, 2.0, ground=True)
        for i in range(3):
            az = a0 + i * math.pi / 3 + rng.normal(0, 0.06)
            side = np.array([math.cos(az), 0, math.sin(az)]) * 2 * _ell(rx, rz, az)
            card_strip(mb, rng, [(at(cb - 0.5), side, 0.0), (at(H), side, 1.0)], whole, cn)
        for i in range(5):
            az = a0 + 0.5 + i * 2 * math.pi / 5 + rng.normal(0, 0.15)
            out = np.array([math.cos(az), 0, math.sin(az)])
            shell_spray(mb, rng, heart + out * ext * 0.55 + UP * ext[1] * rng.uniform(-0.1, 0.35), out + UP * 0.45, 1.25 * min(rx, rz), cloud, cn, turn=0.3)
        return fit_crown(mb, size, cb - 0.6)
    tube(mb, [at(0), at(0.6), at(cb), at(cb + ext[1] * 1.1)], [r0 * 1.45, r0, r0 * 0.8, r0 * 0.3], 5, JG_BARK, 2.0, ground=True, v0=rng.uniform(0, 1))
    for i in range(3):
        buttress(mb, a0 + 2 * math.pi * (i + rng.uniform(-0.2, 0.2)) / 3, r0 * 0.5, rng.uniform(0.8, 0.98), rng.uniform(1.0, 1.3), JG_BARK, 2.0,
                 JG_GIRTH, (0.34 * r0, 0.04, 0.024, 0.015), power=1.9, root=0.11, bend=rng.normal(0, 0.12), rings=4)
    spots = []
    phi0 = rng.uniform(0, 6.28)
    for i in range(nl):
        f = (i + rng.uniform(0.2, 0.8)) / nl
        phi = phi0 + i * 2.39996 + rng.normal(0, 0.2)
        el = math.radians(_mix(12, 58, f) + rng.normal(0, 6))
        d = np.array([math.cos(phi) * math.cos(el), math.sin(el), math.sin(phi) * math.cos(el)])
        p0 = at(cb + ext[1] * 0.9 * f)
        pe = p0 + d * _ell(rx, rz, phi) * rng.uniform(0.5, 0.62)
        pe[1] = min(pe[1], H - 1.2)
        path = gnarl(rng, bezier(p0, (p0 + pe) * 0.5 + UP * 0.35, pe, 2), 0.08)
        r = r0 * rng.uniform(0.4, 0.5) * (1 - 0.3 * f)
        tube(mb, path, [r, r * 0.62, 0.03], 3, JG_BARK, 2.0, v0=rng.uniform(0, 1))
        spots += [(path[1], unit(path[2] - path[0])), (path[2], unit(path[2] - path[1]))]
    for p in shell_spots(rng, ncards - len(spots), heart, ext, (0.42, 0.7), have=[q for q, _ in spots]):
        spots.append((p, unit((p - heart) / ext + rng.normal(0, 0.2, 3))))
    s0 = 0.4 * (rx + rz)
    for p, tan in spots:
        out = unit(np.array([p[0] - heart[0], 0.0, p[2] - heart[2]]) + 1e-6)
        nrm = unit((p - heart) / ext + out * 0.25) + rng.normal(0, 0.3, 3)
        shell_spray(mb, rng, p + rng.normal(0, 0.06, 3), nrm, s0 * rng.uniform(0.9, 1.12), cells[int(rng.integers(len(cells)))], cn, floor=max(2.6, cb - 1.3))
    for i in range(2):  # the heart of it
        az = a0 + 0.3 + i * math.pi / 2 + rng.normal(0, 0.1)
        side = np.array([math.cos(az), 0, math.sin(az)]) * 2 * _ell(rx, rz, az) * 0.7
        card_strip(mb, rng, [(at(cb - 0.2), side, 0.0), (at(H - 0.7), side, 1.0)], cloud, cn)
    flat_card(mb, rng, heart - UP * ext[1] * 0.5, UP, 1.35 * rx, 1.35 * rz, cloud, cn)
    for i in range(2):  # lianas
        phi = rng.uniform(0, 6.28)
        p = at(0) + np.array([math.cos(phi), 0, math.sin(phi)]) * rng.uniform(0.55, 0.95)
        h = cb + rng.uniform(0.6, 1.6) - 1.75
        side = np.array([math.cos(phi + 1.2), 0, math.sin(phi + 1.2)]) * 0.42
        card_strip(mb, rng, [(p + UP * 1.75, side, 0.0), (p + UP * (1.75 + h) + rng.normal(0, 0.12, 3) * np.array([1, 0, 1]), side, min(1.0, h / LIANA_M))], LIANA, cn)
    return fit_crown(mb, size, cb - 1.0)


def build_kapok(seed, size, cb, ncards=36, nl=6, far=False):
    """A kapok: five plank buttresses, a very tall smooth grey trunk bare to `cb`, then great limbs standing out
    level and a broad flat crown: the whole of it from the side on crossed cards at its heart, leafy boughs all
    through and round it. The far twin: the stem and three of its buttresses, the crossed cards, leaf laid over them."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    H, rx, rz = size[1], size[0] * 0.5, size[2] * 0.5
    lean = np.array([rng.normal(0, 0.008), 0.0, rng.normal(0, 0.008)])
    at = lambda y: lean * y + UP * y
    ext = np.array([rx, (H - cb) * 0.5, rz])
    heart = at(cb + ext[1])
    cn = _crown(heart, ext)
    a0 = rng.uniform(0, math.pi)
    butt = [(a0 + 2 * math.pi * (i + rng.uniform(-0.18, 0.18)) / 5, rng.uniform(1.35, 1.62), rng.uniform(2.3, 3.0), rng.normal(0, 0.22)) for i in range(5)]
    if far:
        tube(mb, [np.zeros(3), at(cb + 1.5)], [0.6, 0.3], 3, KP_BARK, 2.4, ground=True)
        for az, reach, h, bend in butt[::2]:
            buttress_card(mb, az, 0.2, reach, h, KP_BUTT)
    else:
        tubew(mb, [at(0), at(2.2), at(cb), at(cb + ext[1] * 1.2)], [0.62, 0.47, 0.4, 0.14], 6, KP_BARK, 2.4, wraps=2, ground=True, v0=rng.uniform(0, 1))
        for az, reach, h, bend in butt:
            buttress(mb, az, 0.25, reach, h, KP_BARK, 2.4, KP_GIRTH, (0.115, 0.05, 0.028, 0.018), power=2.1, root=0.15, bend=bend, rings=5)
    wc = 2 * (H - cb + 0.6) * (KP_WHOLE[2] - KP_WHOLE[0]) / (KP_WHOLE[3] - KP_WHOLE[1])  # the whole cell's width, at the crown's depth
    for i in range(3 if far else 2):
        az = a0 + 0.3 + i * math.pi / (3 if far else 2) + rng.normal(0, 0.06)
        w = 2 * _ell(rx, rz, az) * (1.0 if far else 0.8)
        side = np.array([math.cos(az), 0, math.sin(az)]) * w
        card_strip(mb, rng, [(at(cb - 0.6), side, 0.0), (at(H - (0.0 if far else 0.5)), side, 1.0)], KP_WHOLE, cn)
    if far:
        for i in range(4):
            az = a0 + 0.9 + i * math.pi / 2 + rng.normal(0, 0.15)
            out = np.array([math.cos(az), 0, math.sin(az)])
            shell_spray(mb, rng, heart + out * ext * 0.6 + UP * ext[1] * rng.uniform(0.0, 0.3), out + UP * 0.5, 0.8 * min(rx, rz), JG_CLOUDS[0], cn, turn=0.3)
        return fit_crown(mb, size, cb - 0.7)
    spots = []
    phi0 = rng.uniform(0, 6.28)
    for i in range(nl):
        f = (i + rng.uniform(0.2, 0.8)) / nl
        phi = phi0 + i * 2.39996 + rng.normal(0, 0.2)
        el = math.radians(_mix(4, 42, f) + rng.normal(0, 5))
        d = np.array([math.cos(phi) * math.cos(el), math.sin(el), math.sin(phi) * math.cos(el)])
        p0 = at(cb + ext[1] * 0.8 * f)
        pe = p0 + d * _ell(rx, rz, phi) * rng.uniform(0.58, 0.72)
        pe[1] = min(pe[1], H - 1.3)
        path = gnarl(rng, bezier(p0, (p0 + pe) * 0.5 + UP * 0.5, pe, 2), 0.1)
        r = rng.uniform(0.2, 0.25) * (1 - 0.3 * f)
        tube(mb, path, [r, r * 0.6, 0.04], 3, KP_BARK, 2.4, v0=rng.uniform(0, 1))
        spots += [(path[1], unit(path[2] - path[0])), (path[2], unit(path[2] - path[1]))]
    for p in shell_spots(rng, ncards - len(spots), heart, ext, (0.45, 0.74), ty=(-0.55, 0.95), have=[q for q, _ in spots]):
        spots.append((p, unit((p - heart) / ext + rng.normal(0, 0.2, 3))))
    s0 = 0.31 * (rx + rz)
    for p, tan in spots:
        out = unit(np.array([p[0] - heart[0], 0.0, p[2] - heart[2]]) + 1e-6)
        nrm = unit((p - heart) / ext + out * 0.25) + rng.normal(0, 0.3, 3)
        shell_spray(mb, rng, p + rng.normal(0, 0.08, 3), nrm, s0 * rng.uniform(0.9, 1.12), KP_SPRAYS[int(rng.integers(2))], cn, floor=cb - 1.2)
    return fit_crown(mb, size, cb - 1.3)


# Extents (x, y, z) of the plain models these replace: the new ones stay within 15% (they are stretched to them).
OLD_SIZE = {"acacia_0": (8.64, 5.82, 7.49), "acacia_1": (9.42, 6.62, 6.75), "acacia_2": (7.47, 4.97, 6.86), "baobab": (8.18, 9.23, 8.78),
            "savgrass_0": (0.85, 1.20, 0.80), "savgrass_1": (1.36, 1.21, 0.77),
            "jungle_0": (6.27, 9.96, 5.97), "jungle_1": (7.33, 11.35, 7.59), "jungle_2": (6.20, 8.45, 5.69),
            "kapok_0": (10.64, 16.64, 10.32), "kapok_1": (10.64, 14.28, 9.48)}
S = OLD_SIZE
PLANTS = {
    # name: (atlas, builder, triangle limit: no more than the plain model had)
    # (the Rainforest's trees but for their solid buttresses, 21 triangles each, a kapok's 27: game/tests/models_test.cpp's budgets)
    "acacia_0": (SAVANNA, lambda: build_acacia(3101, S["acacia_0"], 1.95), 228),
    "acacia_1": (SAVANNA, lambda: build_acacia(3112, S["acacia_1"], 2.05, nrim=7), 192),
    "acacia_2": (SAVANNA, lambda: build_acacia(3123, S["acacia_2"], 1.85), 228),
    "baobab": (SAVANNA, lambda: build_baobab(3201, S["baobab"]), 362),
    "savgrass_0": (SAVANNA, lambda: build_savgrass(3301, S["savgrass_0"], 3, 7), 42),
    "savgrass_1": (SAVANNA, lambda: build_savgrass(3312, S["savgrass_1"], 3, 9), 48),
    "jungle_0": (JUNGLE, lambda: build_jungle(3401, S["jungle_0"], 4.2, 0), 250),
    "jungle_1": (JUNGLE, lambda: build_jungle(3412, S["jungle_1"], 4.8, 1), 250),
    "jungle_2": (JUNGLE, lambda: build_jungle(3423, S["jungle_2"], 3.7, 2), 250),
    "kapok_0": (JUNGLE, lambda: build_kapok(3501, S["kapok_0"], 11.4), 330),
    "kapok_1": (JUNGLE, lambda: build_kapok(3512, S["kapok_1"], 9.2), 330),
    "acacia_0_far": (SAVANNA, lambda: build_acacia(3101, S["acacia_0"], 1.95, far=True), 26),
    "acacia_1_far": (SAVANNA, lambda: build_acacia(3112, S["acacia_1"], 2.05, far=True), 26),
    "acacia_2_far": (SAVANNA, lambda: build_acacia(3123, S["acacia_2"], 1.85, far=True), 26),
    "baobab_far": (SAVANNA, lambda: build_baobab(3201, S["baobab"], far=True), 30),
    "savgrass_0_far": (SAVANNA, lambda: build_savgrass_far(3321, (0.89, 1.1, 0.95)), 9),
    "savgrass_1_far": (SAVANNA, lambda: build_savgrass_far(3322, (1.15, 1.1, 0.9)), 9),
    "jungle_0_far": (JUNGLE, lambda: build_jungle(3401, S["jungle_0"], 4.2, 0, far=True), 26),
    "jungle_1_far": (JUNGLE, lambda: build_jungle(3412, S["jungle_1"], 4.8, 1, far=True), 26),
    "jungle_2_far": (JUNGLE, lambda: build_jungle(3423, S["jungle_2"], 3.7, 2, far=True), 26),
    "kapok_0_far": (JUNGLE, lambda: build_kapok(3501, S["kapok_0"], 11.4, far=True), 26),
    "kapok_1_far": (JUNGLE, lambda: build_kapok(3512, S["kapok_1"], 9.2, far=True), 26),
}
ATLASES = {SAVANNA: build_savanna_textures, JUNGLE: build_jungle_textures}
# atlas: {model prefix: the cells of its leaves}, for colours()
LEAVES = {SAVANNA: {"acacia_": AC_TOPS + AC_SIDES, "baobab": BB_TWIGS, "savgrass_": SG_CLUMPS},
          JUNGLE: {"jungle_0": JG_SPRAYS[0], "jungle_1": JG_SPRAYS[1], "jungle_2": JG_SPRAYS[2], "kapok_": KP_SPRAYS}}
# model prefix: how far from its foot it may reach below 1.5 m (a trunk; a trunk and its buttresses; the baobab's whole girth),
# and below 2.2 m (core/scenery.cpp's girth(): what the plain model's was)
REACH = {"acacia_": (0.45, 0.5), "jungle_": (1.0, 1.47), "kapok_": (1.7, 1.7), "baobab": (2.12, 2.12)}


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:  # sizes; nothing but the trunks below 1.5 m; a far twin a third of the near model at most
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"])
        tris = j["accessors"][pr["indices"]]["count"] // 3
        size = pos.max(0) - pos.min(0)
        near = name[:-4] if name.endswith("_far") else name
        ratio = size / np.array(OLD_SIZE[near])
        tol = 0.25 if name.endswith("_far") else 0.15
        bad, note = [], ""
        if np.abs(ratio - 1).max() > tol:
            bad.append("size %s of the old model's" % ratio.round(2).tolist())
        lim = next((v for k, v in REACH.items() if near.startswith(k)), None)
        if lim:
            reach = [float(np.hypot(pos[pos[:, 1] < y, 0], pos[pos[:, 1] < y, 2]).max()) for y in (1.5, 2.2)]
            note = "  reach below 1.5 m %.2f, below 2.2 m %.2f" % tuple(reach)
            if reach[0] > lim[0] + 0.005 or (reach[1] > lim[1] + 0.005 and near == name):  # (a far twin never stands by a trail)
                bad.append("reaches too far (%.2f, %.2f allowed)" % lim)
        if name.endswith("_far"):
            nj, _ = bu.load_glb(os.path.join(MODEL_DIR, near + ".glb"))
            nt = nj["accessors"][nj["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
        print("%-16s %3d triangles %3d vertices  size %s (x%s)%s%s" % (name, tris, len(pos), size.round(2).tolist(), ratio.round(2).tolist(), note,
                                                                     "".join("   FAIL: " + s for s in bad)))
        ok = ok and not bad
    return ok


def colours():
    """The mean colour (sRGB, averaged in linear light) of each plant's own leaves, for core/meshes.cpp's leafColour."""
    from PIL import Image
    for atlas, cells in LEAVES.items():
        alb = np.asarray(Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB"), np.float64) / 255
        mask = np.asarray(Image.open(os.path.join(TEX, atlas + "_mask.png")).convert("L")) >= 128
        lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
        for name, rects in cells.items():
            px = np.concatenate([lin[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects])
            m = px.mean(0)
            s = np.where(m <= 0.0031308, m * 12.92, 1.055 * m ** (1 / 2.4) - 0.055)
            print('{"%s", 0x%02x%02x%02x},   // cut-out cover %.0f%%' % (name, *(int(round(v * 255)) for v in s),
                                                                     100 * np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in rects])))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
bm.GROUND[SAVANNA] = (0.36, 0.2, 0.1, 1)
bm.GROUND[JUNGLE] = (0.1, 0.12, 0.05, 1)
ROWS = [  # (atlas, the models, the picture's height, the gap between them, the camera's elevation)
    (SAVANNA, ["acacia_0", "acacia_1", "acacia_2", "baobab", "savgrass_0", "savgrass_1"], 620, 0.6, 3.0),
    (SAVANNA, ["acacia_0_far", "acacia_1_far", "acacia_2_far", "baobab_far", "savgrass_0_far", "savgrass_1_far"], 620, 0.6, 3.0),
    (JUNGLE, ["jungle_0", "jungle_1", "jungle_2", "kapok_0", "kapok_1"], 1040, 0.6, 3.0),
    (JUNGLE, ["jungle_0_far", "jungle_1_far", "jungle_2_far", "kapok_0_far", "kapok_1_far"], 1040, 0.6, 3.0),
]


def render_one(name, az=-58, el=None, suffix=""):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = name.startswith("savgrass")
    sc = bm.ground(bu.stage((640, 640) if small else (640, 800)), PLANTS[name][0])
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, az, (14 if small else 4) if el is None else el, fill=0.8 if small else 0.7)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(out, atlases):
    """A row for each group beside a 1.8 m figure: the Savanna's, their far twins, the Rainforest's and theirs."""
    from PIL import Image
    rows = []
    for i, (atlas, names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/wild_row_%d.png" % i
        if atlas in atlases or not os.path.exists(path):
            bm.render_row(names, path, (2400, h), gap, el, atlas)
        rows.append(Image.open(path).convert("RGB"))
    im = Image.new("RGB", (2400, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS]
    atlases = [a for a in args if a in ATLASES] or list(ATLASES)
    what = {a for a in args if a not in PLANTS and a not in ATLASES and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: PLANTS[n][0] in atlases and (not names or n in names or n[:-4] in names)
    if "textures" in what:
        for atlas in atlases:
            ATLASES[atlas]()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name):
                mb = finish_tree(fn())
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
                render_lineup(os.path.join(PREV, "wild_lineup.png"), atlases)
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
