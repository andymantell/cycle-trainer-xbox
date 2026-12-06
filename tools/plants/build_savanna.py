# build_savanna.py - what grows and stands between the Savanna's umbrella thorns (an East African bushed
# grassland: the Maasai Mara, Laikipia, the Serengeti), textured.
#
#   thornbush_0/1   Senegalia mellifera / Croton bushes, 2.6 and 1.9 m: a dense rounded grey-green mound sitting in
#                   the grass, sprays of thorny shoots standing out of it all over, its dark stems showing at the foot.
#   whistling_0/1   whistling thorns (Vachellia drepanolobium), 2.5 and 3.8 m: a thin grey stem branching from low
#                   down, spindly limbs, sparse feathery leaf in a flattish top; black ant-galls and long white
#                   thorns along the twigs.
#   euphorbia_0     a candelabra euphorbia (Euphorbia candelabrum), 8 m: a short grey trunk, limbs going out and
#                   turning up, a dense dome of upright succulent green arms.
#   fevertree_0     a fever tree (Vachellia xanthophloea), 14 m: a tall trunk and steep limbs in powdery
#                   yellow-green bark, sparse feathery leaf in small flat tiers at the branches' ends.
#   redoat_0/1      tussocks of red oat grass (Themeda triandra), 0.85 and 0.62 m, dry: a wide soft clump of
#                   arching tawny and rust blades, rust-red seed heads nodding over it.
#   sansevieria_0   a clump of Sansevieria 1.5 m across: fans of stiff upright strap leaves.
#   termite_1/2     Macrotermes mounds, 1.3 and 2.4 m: a lumpy cone of red-orange earth with turrets on its flanks,
#                   vent holes; _2 with a thorn bush growing out of one side. Geometry, wearing an opaque piece of
#                   the atlas (as a rock would).
#
# The grasses, the Sansevieria and the bushes stand in thousands, so they are a few cards each and have far
# twins (crossed cards; the bushes' and mounds' a low-poly mound). The whistling thorns have one too (the whole
# tree from the side on crossed cards); the two tall trees need none (a far tree is its baked impostor:
# tools/impostors.py, everything 2 m and taller). All share one atlas, "bushland".
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_savanna.py              # textures + models + check + previews
#     python3 -I tools/plants/build_savanna.py textures     # only the atlas
#     python3 -I tools/plants/build_savanna.py models       # only the .glb files, far twins too (needs the atlas)
#     python3 -I tools/plants/build_savanna.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_savanna.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_savanna.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_savanna.py models previews termite_2     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{thornbush_0,thornbush_1,whistling_0,whistling_1,redoat_0,redoat_1,sansevieria_0,
#         termite_1,termite_2}.glb and their _far.glb twins, {euphorbia_0,fevertree_0}.glb
#     game/assets/plants/textures/bushland_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, savanna_lineup.png
#
# Conventions as build_wild.py and build_rainforest.py (whose helpers this imports): Y up, metres, origin at the
# base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:bushland", no images
# embedded, baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside
# [0,1]. The two tall trees have nothing but their trunks below 2.2 m. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_more as bm  # noqa: E402
import build_broadleaf as bb  # noqa: E402
import build_wild as bw  # noqa: E402
import build_coast as bc  # noqa: E402
import build_rainforest as br  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, cell_uv, fbm, finish_cards, fit, ground_normal, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, bezier, card, finish_plant, gnarl, paint_bark, tube  # noqa: E402
from build_broadleaf import _fits, draw_twigs, layered, leaf2  # noqa: E402
from build_more import dot  # noqa: E402
from build_wild import _blotch, _creases, _sub, flat_card  # noqa: E402
from build_rainforest import aspect, cross_cards, hdir, strap, weld  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "bushland"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
TB_BARK = (0, 0, 36, 1024)  # a thorn bush's and a whistling thorn's stems: dark grey-brown
EU_BARK = (36, 0, 100, 1024)  # the euphorbia's trunk and limbs: grey, corky
FV_BARK = (100, 0, 184, 1024)  # the fever tree's: powdery lime-yellow, smooth
EARTH = (184, 0, 440, 256)  # a termite mound's earth, opaque: red-orange, runnelled, with vent holes (the mound's foot at the bottom)
TB_CANOPY = (440, 0, 680, 256)  # a thorn bush's surface, opaque
TB_PPM = 170.0  # its pixels to the metre
TB_SKIRT = (680, 0, 1024, 128)  # the bush's foot from the side: leaf along the top, the stems and the dark under it (it joins its mirror image)
WT_WHOLE = [(680, 128, 852, 256), (852, 128, 1024, 256)]  # a whole whistling thorn from the side (far twins)
TB_SPRAYS = [(184, 256, 394, 520), (394, 256, 604, 520)]  # a spray of a thorn bush's shoots in leaf (its foot at the bottom centre)
WT_SPRAYS = [(604, 256, 814, 520), (814, 256, 1024, 520)]  # a whistling thorn's branch end: thorns, galls, a little leaf
EU_ARMS = [(184, 520, 394, 760), (394, 520, 604, 760)]  # a candelabra of the euphorbia's arms from the side
FV_TOP = (604, 520, 804, 720)  # a tier of the fever tree's leaf from above
SV_FANS = [(804, 520, 914, 760), (914, 520, 1024, 760)]  # a fan of Sansevieria leaves
FV_SIDE = (184, 760, 484, 892)  # a tier of the fever tree's leaf from the side: flat on top
EU_TOP = (184, 892, 316, 1024)  # the euphorbia's crown from above: the arms' tips
RO_CLUMPS = [(484, 760, 724, 960), (724, 760, 964, 960)]  # a tussock of red oat grass from the side

# (dark, light) ends of the leaves' greens
BUSH = (rgb(64, 76, 40), rgb(146, 152, 88))  # Senegalia / Croton: grey-green
WHISTLE = (rgb(76, 90, 46), rgb(152, 158, 92))  # the whistling thorn: paler, greyer
FEVER = (rgb(52, 80, 34), rgb(126, 152, 64))  # the fever tree: a fresher green
TWIG_DARK = (rgb(46, 39, 33), rgb(92, 80, 68))
TWIG_GREY = (rgb(92, 88, 80), rgb(156, 150, 138))
TWIG_FEVER = (rgb(122, 120, 56), rgb(192, 186, 98))
OAT = (rgb(112, 72, 44), rgb(194, 148, 86), rgb(218, 184, 122))  # a dry blade: at its foot, along it, at its tip


# ----------------------------------------------------------------------------------------------
# painting: helpers
# ----------------------------------------------------------------------------------------------
def fill(cv, box, col, rough=0.7, hgt=0.0):
    """Make a box of the canvas opaque, one colour."""
    s = np.s_[int(box[1] * SS):int(box[3] * SS), int(box[0] * SS):int(box[2] * SS)]
    cv.rgb[s], cv.a[s], cv.hgt[s], cv.rough[s] = col, 1.0, hgt, rough


def grow_full(rng, least, *args, **kw):
    """build_broadleaf.py's grow_spray, tried until it has filled its cell (a twig that leaves the outline early ends there)."""
    best = None
    for _ in range(24):
        segs, nodes = bb.grow_spray(rng, *args, **kw)
        if best is None or len(nodes) > len(best[1]):
            best = (segs, nodes)
        if len(nodes) >= least:
            break
    return best


def tuft(cv, rng, p, a, rect, pal, shaded, n=5, ln=(5.0, 8.0), lit=0.5, spread=1.0, wid=0.36, hb=0.8):
    """The feathers of tiny leaflets at a thorn's node (as build_wild.py's, in any green)."""
    for _ in range(n):
        b = a + rng.normal(0, spread)
        l = rng.uniform(*ln)
        if _fits(p, b, l, rect, 3):
            c = _mix(pal[0], pal[1], float(np.clip(rng.normal(lit, 0.25), 0, 1)))
            if rng.random() < 0.04:  # a leaf gone yellow
                c = _mix(rgb(150, 146, 70), rgb(184, 168, 92), rng.random())
            c = c * (0.6 if shaded else 1.0) * rng.uniform(0.92, 1.08)
            leaf2(cv, p, b, l, l * wid, c, peak=0.8, pw=0.6, hamp=0.8, rough=rng.uniform(0.5, 0.62), shade=0.14, rib=0.0, hbase=0.0 if shaded else hb)


# ----------------------------------------------------------------------------------------------
# painting: the thorn bush
# ----------------------------------------------------------------------------------------------
def paint_bush_canopy(cv, rng, rect):
    """The bush's surface, close to: nothing but small grey-green leaves, the dark of the bush between them, lit
    in clumps where the shoots stand out."""
    fill(cv, rect, rgb(42, 50, 28), rough=0.8)
    x0, y0, x1, y1 = rect
    lumps = [(rng.uniform(x0, x1), rng.uniform(y0, y1), rng.uniform(22, 44)) for _ in range(16)]
    pts = [np.array([rng.uniform(x0 + 4, x1 - 4), rng.uniform(y0 + 4, y1 - 4)]) for _ in range(int((x1 - x0) * (y1 - y0) * 0.085))]
    for layer in range(3):
        if layer == 1:  # a few twigs through it
            for _ in range(26):
                p = np.array([rng.uniform(x0 + 8, x1 - 8), rng.uniform(y0 + 8, y1 - 8)])
                q = p + _dir(rng.normal(0, 0.7)) * rng.uniform(14, 34)
                if _inside(q, rect, 5):
                    cv.capsule(p, q, 1.2, 0.8, TWIG_DARK[0], TWIG_DARK[1], hamp=1.0, rough=0.85, hbase=0.4)
        for i in rng.permutation(len(pts))[:int(len(pts) * (1.0, 0.75, 0.5)[layer])]:
            p = pts[i] + rng.normal(0, 2.0, 2)
            near = min(math.hypot(p[0] - bx, p[1] - by) / r for bx, by, r in lumps)
            lit = float(np.clip((0.2, 0.5, 0.8)[layer] + 0.22 * (1 - min(near, 1.6)) + rng.normal(0, 0.1), 0, 1))
            tuft(cv, rng, p, rng.uniform(0, 6.28), rect, BUSH, layer == 0, n=3, ln=(4.5, 7.5), lit=lit, spread=1.5, wid=0.46, hb=0.6 * layer)


def paint_bush_spray(cv, rng, rect, k):
    """A spray of the bush's shoots standing out of it: zigzag dark twigs from the cell's foot, thick with small
    leaves, ragged at its edge."""
    segs, nodes = grow_full(rng, 120, rect, 4, 0.5, 0.86, 8.0, 0.24, (0.62, 0.5, 0.36), 5.0, margin=17, lump=0.36, spread=18.0)
    spots = [(q + rng.normal(0, 4.5, 2), a) for q, a, depth, i, f in nodes for _ in range(3)]
    back, front = layered(rng, spots, None, 0.42)
    for (q, a), _ in back:
        tuft(cv, rng, q, a, rect, BUSH, True, n=4, ln=(5.0, 8.5), wid=0.46)
    draw_twigs(cv, rng, segs, *TWIG_DARK)
    for (q, a), _ in front:
        tuft(cv, rng, q, a, rect, BUSH, False, n=4, ln=(5.0, 8.5), lit=0.55 + 0.1 * k, wid=0.46)


def paint_bush_skirt(cv, rng, rect):
    """The bush's foot from the side: its leaf closed along the top of the cell and hanging ragged below; under
    that the dark stems coming up out of the grass, daylight between them."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    band = y0 + 0.5 * h
    fill(cv, (x0, y0, x1, band), rgb(42, 50, 28), rough=0.8)
    hang = [np.array([rng.uniform(x0 + 5, x1 - 5), band + (h * 0.42) * rng.random() ** 1.3]) for _ in range(int(w * 1.6))]
    for q in hang:  # the shade under the bush
        if rng.random() < 0.8:
            tuft(cv, rng, q, rng.normal(3.14, 0.9), rect, BUSH, True, n=4, ln=(5.0, 8.0), lit=0.25, wid=0.46)
    for i in range(9):  # the stems
        bx = x0 + w * (i + rng.uniform(0.15, 0.85)) / 9
        a = rng.normal(0, 0.38)
        p, wd = np.array([bx, y1 - 2.0]), rng.uniform(3.6, 7.0)
        for s in range(9):
            a += rng.normal(0, 0.16)
            q = p + _dir(a) * h * 0.1
            if not _inside(q, rect, 3):
                break
            tone = rng.uniform(0.9, 1.1)
            cv.capsule(p, q, wd * 0.5, wd * 0.47, TWIG_DARK[0] * tone, TWIG_DARK[1] * tone, hamp=1.6, rough=0.86, shade=0.3, hbase=0.5)
            wd *= 0.95
            if s == 3 and rng.random() < 0.6:  # a fork
                e = q + _dir(a + rng.choice([-1, 1]) * rng.uniform(0.5, 0.9)) * h * 0.35
                if _inside(e, rect, 3):
                    cv.capsule(q, e, wd * 0.3, wd * 0.2, TWIG_DARK[0], TWIG_DARK[1], hamp=1.2, rough=0.86, shade=0.3, hbase=0.4)
            p = q
    for _ in range(int(w * h * 0.03)):  # the leaf over them
        p = np.array([rng.uniform(x0 + 4, x1 - 4), rng.uniform(y0 + 4, band + 6)])
        tuft(cv, rng, p, rng.uniform(0, 6.28), rect, BUSH, False, n=3, ln=(4.5, 7.5), lit=0.4 + 0.3 * rng.random(), spread=1.5, wid=0.46)
    for q in hang:
        if rng.random() < 0.7:
            tuft(cv, rng, q, rng.normal(3.14, 1.0), rect, BUSH, False, n=3, ln=(5.0, 8.0), lit=0.45, wid=0.46)
    for _ in range(30):  # the grass it stands in
        bx = rng.uniform(x0 + 8, x1 - 8)
        bp._blade(cv, rng, (bx, y1 - 3.0), rng.normal(0, 0.45), rng.uniform(0.2, 0.5) * h, rng.uniform(2.2, 3.4), rect, oat_tint(rng), droop=rng.uniform(0.1, 0.5), cols=OAT)


# ----------------------------------------------------------------------------------------------
# painting: the whistling thorn
# ----------------------------------------------------------------------------------------------
def thorns(cv, rng, q, a, rect, ln=(8.0, 12.0), r=0.6):
    """A pair of long straight white thorns at a node."""
    for sg in (-1, 1):
        b = a + sg * rng.uniform(0.9, 1.4)
        e = q + _dir(b) * rng.uniform(*ln)
        if _inside(e, rect, 3):
            cv.capsule(q, e, r, r * 0.45, rgb(206, 202, 190), rgb(240, 238, 230), hamp=0.6, rough=0.5, shade=0.1, hbase=1.4)


def gall(cv, rng, q, a, rect, r):
    """An ant-gall: a black hollow ball on the twig, its own two thorns standing out of it."""
    if not _inside(q, rect, int(r) + 4):
        return
    thorns(cv, rng, q, a, rect, ln=(r + 7.0, r + 11.0))
    dot(cv, q, r, rgb(24, 21, 20), hamp=2.6, rough=0.42, hbase=1.6, shade=0.25)
    dot(cv, q + np.array([-0.3, -0.35]) * r, r * 0.34, rgb(74, 66, 62), hamp=0.5, rough=0.35, hbase=3.4, shade=0.0)  # (its shine)


def paint_whistling(cv, rng, rect, k=0):
    """A whistling thorn's branch end from the side: thin grey zigzag twigs fanning up from the cell's foot to a
    level top, a pair of white thorns at each node, black galls on some, and not much leaf: wisps of small
    grey-green feathers lying level, most of them towards the top; daylight all through it."""
    x0, y0, x1, y1 = rect
    cx, by, w, h = (x0 + x1) * 0.5, y1 - 3.0, x1 - x0, y1 - y0
    high = lambda q: (by - q[1]) / (h - 12)  # 0 at the cell's foot, 1 at its top
    inside = lambda q: 0 <= high(q) <= 1 and abs(q[0] - cx) < (w * 0.5 - 8) * (0.14 + 0.86 * max(high(q), 0.0) ** 0.75)
    best = None
    for _ in range(24):
        starts = [((cx + (i - 1) * 3.0, by), a + rng.normal(0, 0.1), h * rng.uniform(0.95, 1.25)) for i, a in enumerate((-0.6, -0.05, 0.5))]
        segs, nodes = bw.twigs_from(rng, starts, inside, rect, 9.0, 0.28, (0.6, 0.5, 0.3), 4.0, turn=(0.5, 1.0))
        if best is None or len(nodes) > len(best[1]):
            best = (segs, nodes)
        if len(nodes) >= 95:
            break
    segs, nodes = best
    spots = [(q + rng.normal(0, 3.0, 2) * np.array([2.0, 0.6]), a) for q, a, depth, i, f in nodes for _ in range(4) if rng.random() < 0.15 + 0.7 * high(q) ** 1.5]
    back, front = layered(rng, spots, None, 0.35)
    side = lambda: rng.choice([-1.57, 1.57]) + rng.normal(0, 0.45)
    for (q, a), _ in back:
        tuft(cv, rng, q, side(), rect, WHISTLE, True, n=3, ln=(5.0, 8.5), spread=0.4, wid=0.34)
    draw_twigs(cv, rng, segs, *TWIG_GREY)
    for q, a, depth, i, f in nodes:
        if rng.random() < 0.55:
            thorns(cv, rng, q, a, rect)
    for (q, a), _ in front:
        tuft(cv, rng, q, side(), rect, WHISTLE, False, n=3, ln=(5.0, 8.5), lit=0.5 + 0.25 * high(q), spread=0.4, wid=0.34)
    for q, a, depth, i, f in nodes:  # the galls last: black against the leaf and the sky
        if (depth >= 1 or f > 0.4) and rng.random() < 0.1:
            gall(cv, rng, q + rng.normal(0, 1.0, 2), a, rect, 3.7 * rng.uniform(0.8, 1.25))


def paint_whistling_whole(cv, rng, rect, k=0):
    """The whole tree from the side, for the far twins: the thin stem forking a quarter of the way up, five spindly
    limbs fanning to a level top, a thin wisp of leaf lying along each one's end; galls as black specks."""
    x0, y0, x1, y1 = rect
    cx, by, w, h = (x0 + x1) * 0.5, y1 - 3.0, x1 - x0, y1 - y0
    fork = np.array([cx + rng.normal(0, 2.0), by - h * 0.27])
    limbs, ends = [((cx, by), fork, 4.6, 3.6)], []
    for i in range(5):
        xn = -0.8 + 1.6 * i / 4 + rng.normal(0, 0.05)
        e = np.array([cx + xn * (w * 0.5 - 16), y0 + 14 + 9 * abs(xn) ** 2 + rng.uniform(0, 9)])
        mid = fork + (e - fork) * np.array([0.42, 0.6]) + rng.normal(0, 1.5, 2)
        limbs += [(fork, mid, 3.0, 2.2), (mid, e, 2.2, 1.2)]
        ends.append((e, 1.0))
        e2 = mid + np.array([(1 if rng.random() < 0.5 else -1) * rng.uniform(9, 17), -rng.uniform(3, 10)])
        if _inside(e2, rect, 10):
            limbs.append((mid, e2, 1.6, 1.0))
            ends.append((e2, 0.7))
    wisps = [(e + rng.normal(0, 1.0, 2) * np.array([9.0 * s, 2.6]), rng.choice([-1.57, 1.57]) + rng.normal(0, 0.5)) for e, s in ends for _ in range(int(20 * s))]
    for q, a in wisps[::2]:
        tuft(cv, rng, q, a, rect, WHISTLE, True, n=3, ln=(3.4, 5.6), spread=0.5, wid=0.36)
    for a, b, wa, wb in limbs:
        bu._twig(cv, rng, a, b, wa, wb, *TWIG_GREY, nseg=4, wig=0.05)
    for q, a in wisps[1::2]:
        tuft(cv, rng, q, a, rect, WHISTLE, False, n=3, ln=(3.4, 5.6), lit=0.6, spread=0.5, wid=0.36)
    for a, b, wa, wb in limbs[1:]:
        if rng.random() < 0.7:
            dot(cv, np.asarray(a) + (np.asarray(b) - np.asarray(a)) * rng.uniform(0.3, 0.9), rng.uniform(1.5, 2.1), rgb(24, 21, 20), hamp=1.0, rough=0.45, hbase=2.0)


# ----------------------------------------------------------------------------------------------
# painting: the euphorbia
# ----------------------------------------------------------------------------------------------
EU_GREEN = (rgb(44, 74, 40), rgb(104, 138, 72))


def paint_arm(cv, rng, pts, wd, k, hbase, grey_below=None):
    """One succulent arm along `pts`: a ribbed green column pinched in at each year's growth, a pale ridge down
    it, its tip the yellower green of new growth; grey and woody below `grey_below`."""
    ph, s = rng.uniform(0, 6.28), 0.0
    tone = rng.uniform(0.9, 1.08) * k
    n = len(pts) - 1
    rad = lambda s_: wd * 0.5 * (0.8 + 0.2 * abs(math.sin(s_ * 0.085 + ph)))
    for i in range(n):
        a, b = pts[i], pts[i + 1]
        s2 = s + float(np.linalg.norm(b - a))
        f = i / n
        lo, hi = EU_GREEN[0] * tone, EU_GREEN[1] * tone
        if f > 0.82:
            lo, hi = _mix(lo, rgb(96, 128, 60) * tone, 0.6), _mix(hi, rgb(150, 172, 88) * tone, 0.6)
        if grey_below is not None and a[1] > grey_below:
            g = min(1.0, (a[1] - grey_below) / 30.0)
            lo, hi = _mix(lo, rgb(72, 66, 56) * tone, g), _mix(hi, rgb(128, 118, 100) * tone, g)
        cv.capsule(a, b, rad(s), rad(s2), lo, hi, hamp=2.2, rough=0.42, shade=0.32, hbase=hbase)
        s = s2
    for a, b in zip(pts[2:], pts[3:]):  # the ridge that catches the light, the wing in shade beside it
        off = np.array([-0.16 * wd, 0.0])
        cv.capsule(a + off, b + off, 0.9, 0.9, EU_GREEN[1] * tone * 1.22, EU_GREEN[1] * tone * 1.22, hamp=0.6, rough=0.4, shade=0.0, hbase=hbase + 1.6)
        cv.capsule(a - off * 1.4, b - off * 1.4, 0.8, 0.8, EU_GREEN[0] * tone * 0.8, EU_GREEN[0] * tone * 0.8, hamp=0.2, rough=0.5, shade=0.0, hbase=hbase + 0.4)


def paint_euphorbia_arms(cv, rng, rect, n=9):
    """A candelabra of arms from the side: from the cell's foot they go out and turn straight up, side by side,
    as close as organ pipes, to a domed top; a darker rank behind fills the gaps."""
    x0, y0, x1, y1 = rect
    cx, by, w, h = (x0 + x1) * 0.5, y1 - 3.0, x1 - x0, y1 - y0
    for rank, m in ((0, n + 1), (1, n)):
        order = sorted(range(m), key=lambda i: -abs((i + 0.5) / m - 0.5))  # the middle ones in front
        for i in order:
            xn = 2 * (i + 0.5) / m - 1 + rng.normal(0, 0.035)
            x = cx + xn * (w * 0.5 - 13)
            top = y0 + 9 + 20 * abs(xn) ** 2.2 + rng.uniform(0, 12) + (10 if rank == 0 else 0)
            p0 = np.array([cx + xn * 7, by - h * rng.uniform(0.0, 0.06)])
            ctrl = np.array([x, by - h * (0.05 + 0.2 * abs(xn))])
            pts = bezier(p0, ctrl, np.array([x, top]), 16)
            paint_arm(cv, rng, pts, rng.uniform(13.0, 16.0), 0.56 if rank == 0 else 1.0, 1.5 * rank + 0.6 * (1 - abs(xn)), grey_below=by - h * 0.17)


def paint_euphorbia_top(cv, rng, rect):
    """The crown looked down on: the arms' tips, each a four-winged star, close together, dark between."""
    cx, cy = (rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5
    R = (rect[2] - rect[0]) * 0.5 - 6
    for _ in range(520):  # the arms below, in shade
        a, r = rng.uniform(0, 6.28), R * math.sqrt(rng.random()) * 0.97
        dot(cv, (cx + r * math.cos(a), cy + r * math.sin(a)), rng.uniform(3.0, 5.0), _mix(EU_GREEN[0], EU_GREEN[1], rng.random() * 0.3) * 0.55, hamp=1.0, rough=0.5)
    pts = []
    for _ in range(60):
        best, bd = None, -1.0
        for _ in range(20):
            a, r = rng.uniform(0, 6.28), R * math.sqrt(rng.random()) * 0.94
            p = np.array([cx + r * math.cos(a), cy + r * math.sin(a)])
            d = min((float(np.linalg.norm(p - q)) for q in pts), default=99.0)
            if d > bd:
                best, bd = p, d
        pts.append(best)
        a0, c = rng.uniform(0, 1.57), _mix(EU_GREEN[0], EU_GREEN[1], rng.uniform(0.5, 1.0)) * rng.uniform(0.95, 1.15)
        for j in range(4):
            if _fits(best, a0 + j * 1.5708, 7.5, rect, 2):
                leaf2(cv, best, a0 + j * 1.5708, rng.uniform(5.5, 7.5), 4.2, c, peak=0.5, pw=0.8, hamp=1.6, rough=0.42, shade=0.25, rib=0.3, hbase=2.0)
        dot(cv, best, 2.2, rgb(146, 170, 90), hamp=1.4, rough=0.4, hbase=3.4)


# ----------------------------------------------------------------------------------------------
# painting: the fever tree
# ----------------------------------------------------------------------------------------------
def paint_fever_bark(cv, rng, rect):
    """Powdery lime-yellow bark, smooth: greener in patches, brown where it has flaked, fine dark lenticels across it."""
    paint_bark(cv, rng, rect, rgb(150, 156, 66), rgb(184, 186, 86), rgb(206, 204, 108), 2.0, 0, 0.06, warm=rgb(204, 192, 94))
    cv.hgt[_sub(rect)] *= 0.35
    _blotch(cv, rng, rect, rgb(146, 160, 70), 0.6, 0.6, beta=2.4, fmin=1)  # greener
    _blotch(cv, rng, rect, rgb(118, 96, 58), 1.55, 0.75, beta=2.0, fmin=5, sy=0.5)  # flaked
    _creases(cv, rng, rect, 0.22, fmin=12, sx=6.0)
    cv.rough[_sub(rect)] = np.clip(cv.rough[_sub(rect)] - 0.08, 0, 1)


def paint_tier_top(cv, rng, rect, pal, twig, nstart=7, branch=(0.42, 0.34, 0.2)):
    """A tier of a thorn tree's leaf looked down on (or up at): twigs out from its middle, feathers of fine leaf
    along them, more daylight than leaf (build_wild.py's umbrella thorn, thinner)."""
    cx, cy = (rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5
    r0 = (rect[2] - rect[0]) * 0.5 - 7
    ph = rng.uniform(0, 6.28, 2)

    def inside(q):
        th = math.atan2(q[1] - cy, q[0] - cx)
        return math.hypot(q[0] - cx, q[1] - cy) < r0 * (1 - 0.2 * (0.5 + 0.5 * math.sin(3 * th + ph[0])) - 0.12 * (0.5 + 0.5 * math.sin(5 * th + ph[1])))

    starts = [((cx, cy), 2 * math.pi * (k + rng.uniform(-0.3, 0.3)) / nstart, r0 * rng.uniform(0.95, 1.2)) for k in range(nstart)]
    segs, nodes = bw.twigs_from(rng, starts, inside, rect, 7.0, 0.22, branch, 4.0)
    spots = [(q + rng.normal(0, 4, 2), a) for q, a, depth, i, f in nodes for _ in range(2)]
    back, front = layered(rng, spots, None, 0.4)
    for (q, a), _ in back:
        tuft(cv, rng, q, a, rect, pal, True, n=4)
    draw_twigs(cv, rng, segs, *twig)
    for (q, a), _ in front:
        tuft(cv, rng, q, a, rect, pal, False, n=4, lit=0.6)


def paint_tier_side(cv, rng, rect, pal, twig):
    """A tier from the side: flat on top, a thin layer of leaf, the twigs slanting up into it and levelling out,
    ragged and open underneath."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    ph = rng.uniform(0, 6.28, 3)
    xn = lambda x: (x - (x0 + x1) * 0.5) / (w * 0.5)
    top = lambda x: y0 + 7 + 3 * math.sin(x * 0.045 + ph[0]) + 16 * abs(xn(x)) ** 3.5
    thick = lambda x: h * (0.3 + 0.08 * math.sin(x * 0.06 + ph[1]) + 0.06 * math.sin(x * 0.13 + ph[2])) * (1 - 0.6 * abs(xn(x)) ** 3)
    inside = lambda q: x0 + 6 < q[0] < x1 - 6 and top(q[0]) < q[1] < top(q[0]) + thick(q[0])
    starts = []
    for k in range(4):
        bx = x0 + w * (0.3 + 0.4 * (k + rng.uniform(0.2, 0.8)) / 4)
        a = float(np.clip(xn(bx) * 2.4 + rng.normal(0, 0.4), -1.25, 1.25))
        starts.append(((bx, y1 - 3), a, h * 1.8))
    flat = lambda p, a: 0.1 * ((1.4 if a > 0 else -1.4) - a) if inside(p) else 0.0
    segs, nodes = bw.twigs_from(rng, starts, inside, rect, 8.0, 0.2, (0.5, 0.42, 0.25), 4.4, turn=(0.5, 1.1), pull=flat)
    spots = [(q + rng.normal(0, 4, 2), a) for q, a, depth, i, f in nodes for _ in range(2)]
    for _ in range(int(w * h * 0.0075)):
        x = rng.uniform(x0 + 8, x1 - 8)
        spots.append((np.array([x, top(x) + thick(x) * rng.random() ** 1.5]), rng.normal(0, 1.2)))
    spots = [(q, a) for q, a in spots if inside(q) or rng.random() < 0.25]
    for (q, a), _ in layered(rng, spots, None, 1.0)[0]:
        if (q[1] - top(q[0])) / max(thick(q[0]), 1.0) > 0.35 or rng.random() < 0.3:
            tuft(cv, rng, q, a, rect, pal, True, n=4, lit=0.35)
    draw_twigs(cv, rng, segs, *twig)
    for q, a in spots:
        t = (q[1] - top(q[0])) / max(thick(q[0]), 1.0)
        if t < 0.75 and rng.random() < 0.8:
            tuft(cv, rng, q, a, rect, pal, False, n=4, lit=0.75 - 0.5 * t)
    x = x0 + 9.0
    while x < x1 - 9:  # the top itself: a level line of the youngest shoots
        tuft(cv, rng, np.array([x, top(x) + rng.uniform(4, 9)]), rng.normal(0, 0.5), rect, pal, False, n=3, ln=(6.0, 9.0), lit=0.85, spread=0.7)
        x += rng.uniform(4.0, 8.0)


# ----------------------------------------------------------------------------------------------
# painting: grass, Sansevieria, earth
# ----------------------------------------------------------------------------------------------
def oat_tint(rng):
    """Red oat grass in the dry season: tawny, a good share of it rust and red-brown, a little still olive, some bleached."""
    k = rng.random()
    t = (np.array([1.04, 0.78, 0.62]) if k < 0.28 else np.array([0.96, 0.66, 0.54]) if k < 0.4 else np.array([0.84, 0.94, 0.7]) if k < 0.5
         else np.array([1.05, 1.03, 0.98]) if k < 0.62 else np.ones(3))
    return (t * (1 + rng.normal(0, 0.07))).astype(np.float32)


def paint_redoat(cv, rng, rect, nheads):
    """A tussock of red oat grass from the side: a low thatch spreading at the foot, a wide fan of thin blades
    arching over and out to both sides, their tips hanging; over it thin stalks leaning every way, each with a
    nodding head of rust-red spikelets and dark awns."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    for _ in range(40):  # the thatch
        bx = cx + rng.normal(0, w * 0.13)
        ang = float(np.clip(rng.normal(0, 0.9) + (bx - cx) / (w * 0.22), -1.5, 1.5))
        bp._blade(cv, rng, (bx, by), ang, rng.uniform(0.2, 0.46) * h, rng.uniform(4.5, 7.0), rect, oat_tint(rng) * 0.78, droop=rng.uniform(0.2, 0.7), cols=OAT)
    jobs = [("b", cx + rng.normal(0, w * 0.1), rng.uniform(0.6, 1.1) * h) for _ in range(70)]
    jobs += [("s", cx + rng.normal(0, w * 0.07), rng.uniform(0.72, 1.04) * h) for _ in range(nheads)]
    for i in rng.permutation(len(jobs)):
        kind, bx, ln = jobs[i]
        lean = (bx - cx) / (w * 0.26)
        if kind == "b":
            ang = float(np.clip(rng.normal(0, 0.5) + lean, -1.3, 1.3))
            bp._blade(cv, rng, (bx, by), ang, ln, rng.uniform(3.2, 5.4), rect, oat_tint(rng), droop=rng.uniform(0.35, 1.0), taper=2.2, cols=OAT)
            continue
        ang = float(np.clip(rng.normal(0, 0.55) + lean, -1.1, 1.1))
        tint = oat_tint(rng)
        p0, p1, p2 = bp._blade(cv, rng, (bx, by), ang, ln, 2.6, rect, tint, droop=rng.uniform(0.25, 0.55), taper=6.0, cols=OAT)
        for j in range(9):  # its head: clusters of spikelets along the last third of the stalk
            t = 0.64 + 0.36 * j / 8
            q = (1 - t) ** 2 * p0 + 2 * t * (1 - t) * p1 + t * t * p2
            tan = 2 * (1 - t) * (p1 - p0) + 2 * t * (p2 - p1)
            a = math.atan2(tan[0], -tan[1]) + (1 if j % 2 else -1) * rng.uniform(0.5, 1.1)
            c = _mix(rgb(132, 74, 48), rgb(182, 116, 72), rng.random()) * (0.5 + 0.5 * tint)
            for da in (-0.3, 0.0, 0.3):
                ln2 = rng.uniform(8, 12)
                if _fits(q, a + da, ln2 + 8, rect, 3):
                    cv.leaf(q, a + da, ln2, rng.uniform(3.4, 4.6), c, hamp=1.0, rough=0.8, shade=0.15, rib=0.0)
                    e = q + _dir(a + da) * ln2 * 0.8
                    cv.capsule(e, e + _dir(a + da + rng.normal(0, 0.3)) * rng.uniform(5, 8), 0.6, 0.45, rgb(84, 50, 34), rgb(116, 72, 46), hamp=0.5, rough=0.8)


def paint_sansevieria(cv, rng, rect, n=10):
    """A fan of Sansevieria: stiff strap leaves standing from one foot, a little apart at their tips, each a dull
    grey-green edged paler, banded darker across; a dry brown tip on the old ones."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3.0
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    leaves = []
    for i in range(n):
        xn = 2 * (i + rng.uniform(0.25, 0.75)) / n - 1
        leaves.append((xn, rng.uniform(0.62, 0.97) * h * (1 - 0.18 * abs(xn))))
    order = rng.permutation(n)
    for rank in (0, 1):
        for i in order[:n // 2] if rank == 0 else order[n // 2:]:
            xn, ln = leaves[i]
            a0 = xn * 0.34 + rng.normal(0, 0.05)
            r = rng.random()
            lo, hi = _mix(rgb(36, 60, 36), rgb(64, 86, 44), r), _mix(rgb(92, 122, 62), rgb(138, 150, 80), r)
            k = 0.62 if rank == 0 else 1.0
            tip = strap(cv, rng, (cx + xn * w * 0.2, by), a0, rng.normal(0, 0.12) + 0.1 * xn, ln, rng.uniform(9.0, 12.5), lo * k, hi * k, rect, rough=0.36,
                        hbase=1.2 * rank, n=14, rib=_mix(lo, hi, 0.2) * k * 0.9, m=4)
            if rng.random() < 0.6 and _inside(tip, rect, 4):
                dot(cv, tip, 1.5, rgb(130, 100, 62) * k, hamp=0.4, rough=0.7, hbase=1.2 * rank + 1.0)


def paint_earth(cv, rng, rect):
    """A termite mound's earth: red-orange laterite cemented hard, lumpy, runnelled down by the rain, paler and
    dustier on the lumps; vent holes in it, dark, each with a lip of fresh darker earth. (The mound's foot is the
    cell's bottom: the wash at the foot is paler and has dry grass against it.)"""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    big, mid, fine = fbm(rng, h, w, 2.6, 1), fbm(rng, h, w, 2.0, 4), fbm(rng, h, w, 1.1, 14)
    run = fbm(rng, h, w, 1.8, 3, sx=1.0, sy=4.0)
    t = np.clip(0.55 + 0.13 * big + 0.14 * mid + 0.08 * fine + 0.1 * run, 0, 1)
    dark, mdl, light = rgb(146, 64, 32), rgb(196, 98, 50), rgb(230, 148, 90)
    col = np.where(t[..., None] < 0.5, dark + (mdl - dark) * (t[..., None] * 2), mdl + (light - mdl) * (t[..., None] * 2 - 1))
    Y = ((np.arange(h) + 0.5) / h)[:, None]
    col = col + (rgb(206, 150, 100) - col) * (0.5 * smoothstep(0.84, 1.0, Y + 0.05 * mid))[..., None]  # the wash at the foot
    s = _sub(rect)
    cv.rgb[s], cv.a[s] = col, 1.0
    cv.hgt[s] = 2.6 * mid + 1.2 * fine + 2.0 * run + 1.6 * big
    cv.rough[s] = np.clip(0.9 + 0.04 * fine, 0, 1)
    x0, y0, x1, y1 = rect
    holes = []
    for _ in range(26):
        best, bd = None, -1.0
        for _ in range(4):
            p = np.array([rng.uniform(x0 + 16, x1 - 16), rng.uniform(y0 + 14, y1 - 46)])
            d = min((float(np.linalg.norm(p - q)) for q in holes), default=99.0)
            if d > bd:
                best, bd = p, d
        holes.append(best)
        r = 2.0 + 4.4 * rng.random() ** 2.2
        a = rng.normal(1.57, 0.5)
        e = _dir(a) * r * rng.uniform(0.0, 0.7)
        cv.capsule(best - e + (0, 2.2), best + e + (0, 2.2), r * 1.3, r * 1.3, rgb(150, 64, 32), rgb(150, 64, 32), hamp=1.4, rough=0.92, shade=0.0, hbase=1.5)  # its lip
        cv.capsule(best - e, best + e, r, r, rgb(40, 16, 10), rgb(40, 16, 10), hamp=-3.5, rough=0.95, shade=0.0, hbase=-5.0)
    for _ in range(26):  # dry grass against its foot
        bx = rng.uniform(x0 + 8, x1 - 8)
        bp._blade(cv, rng, (bx, y1 - 2.0), rng.normal(0, 0.5), rng.uniform(10, 26), rng.uniform(2.0, 3.0), rect, oat_tint(rng), droop=rng.uniform(0.1, 0.5), cols=OAT)


def build_textures():
    rng = np.random.default_rng(9717)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_bark(cv, rng, TB_BARK, rgb(36, 31, 28), rgb(86, 77, 68), rgb(134, 124, 112), 9.0, 0, 0.5, warm=rgb(110, 94, 76))
    paint_bark(cv, rng, EU_BARK, rgb(66, 60, 52), rgb(126, 116, 100), rgb(170, 160, 142), 6.0, 0, 0.4, warm=rgb(140, 122, 92), plates=0.25)
    _creases(cv, rng, EU_BARK, 0.25, fmin=8, sx=5.0)
    paint_fever_bark(cv, rng, FV_BARK)
    paint_earth(cv, rng, EARTH)
    paint_bush_canopy(cv, rng, TB_CANOPY)
    paint_bush_skirt(cv, rng, TB_SKIRT)
    for k, rect in enumerate(WT_WHOLE):
        paint_whistling_whole(cv, rng, rect, k)
    for k, rect in enumerate(TB_SPRAYS):
        paint_bush_spray(cv, rng, rect, k)
    for k, rect in enumerate(WT_SPRAYS):
        paint_whistling(cv, rng, rect, k)
    for rect in EU_ARMS:
        paint_euphorbia_arms(cv, rng, rect)
    paint_tier_top(cv, rng, FV_TOP, FEVER, TWIG_FEVER)
    for rect in SV_FANS:
        paint_sansevieria(cv, rng, rect)
    paint_tier_side(cv, rng, FV_SIDE, FEVER, TWIG_FEVER)
    paint_euphorbia_top(cv, rng, EU_TOP)
    paint_redoat(cv, rng, RO_CLUMPS[0], 7)
    paint_redoat(cv, rng, RO_CLUMPS[1], 10)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: the thorn bush
# ----------------------------------------------------------------------------------------------
def bush_dome(mb, rng, ex, ez, rings, top, nseg, lump, lop, a0, skirt):
    """A lumpy dome (as build_coast.py's gorse): a piece of the bush's opaque surface to each face; `skirt`: the
    lowest band wears the bush's foot instead, cut out, a segment to the cell and its mirror image by turns
    (nseg even). Returns the surface: (azimuth, 0 at the foot .. 1 at the crown) -> point; and its normals."""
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
                if skirt and j == 0:
                    ua, ub = (0.0, 1.0) if k % 2 == 0 else (1.0, 0.0)
                    pts, uv = [a, b, c, d], [cell_uv(TB_SKIRT, ua, 0), cell_uv(TB_SKIRT, ub, 0), cell_uv(TB_SKIRT, ub, 1), cell_uv(TB_SKIRT, ua, 1)]
                else:
                    w = 0.5 * (np.linalg.norm(b - a) + np.linalg.norm(c - d))
                    h = 0.5 * (np.linalg.norm(d - a) + np.linalg.norm(c - b))
                    u0, u1, v0, v1 = bc._patch(rng, TB_CANOPY, w, h, TB_PPM)
                    sq = max(0.5 * (1 - np.linalg.norm(c - d) / max(np.linalg.norm(b - a), 1e-9)) * (u1 - u0), 0.0)  # the face narrows upwards: so does its piece
                    pts, uv = [b, a, d, c], [(u0, v0), (u1, v0), (u1 - sq, v1), (u0 + sq, v1)]
                mb.quad(pts, uv, [nfn(q) for q in pts])
            else:
                w, h = np.linalg.norm(b - a), np.linalg.norm(crown - (a + b) / 2)
                u0, u1, v0, v1 = bc._patch(rng, TB_CANOPY, w, h, TB_PPM)
                pts = [b, a, crown]
                mb.tri([mb.vert(q) for q in pts], [(u0, v0), (u1, v0), ((u0 + u1) / 2, v1)], [nfn(q) for q in pts])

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


BUSH_RINGS = [(0.93, 0.0), (1.02, 0.27), (0.94, 0.58), (0.58, 0.87)]  # (of the half-widths, of the height)


def bush_sprays(mb, rng, surface, nfn, a0, n, nlow, s, tlo=0.3, az0=None, fan=None):
    """Sprays of shoots standing out of a bush's surface: `n` all over it above `tlo`, `nlow` more low down leaning out."""
    for k in range(n + nlow):
        low = k >= n
        t = rng.uniform(0.16, 0.3) if low else tlo + (0.96 - tlo) * ((k + 0.5) / n) ** 0.8
        az = a0 + 0.7 + k * 2.39996 + rng.normal(0, 0.2) if az0 is None else az0 + rng.uniform(-fan, fan)
        out, tang = hdir(az), hdir(az + math.pi / 2)
        p = surface(az, t)
        nr = nfn(p)
        rect = TB_SPRAYS[int(rng.integers(2))]
        h = s * rng.uniform(0.85, 1.15) * (0.85 if low else 1.0)
        axis = unit(nr * (1.0 if low else 0.6) + UP * (0.5 if low else 0.9) + rng.normal(0, 0.12, 3))
        b = rng.normal(0, 0.5) + (math.pi / 2 if k % 4 == 3 else 0.0)  # across the bush's face, as a shingle; one in four a fin
        sd = unit(tang * math.cos(b) + out * math.sin(b))
        sd = unit(sd - axis * np.dot(sd, axis))
        base = p - axis * h * 0.42  # its foot inside the bush
        base[1] = max(base[1], 0.02)
        card(mb, rng, base, axis, sd, h, h * aspect(rect), rect, nfn)


def build_thornbush(seed, size, nseg, nspray, nlow, nstem, lop=(0.0, 0.0), lump=0.13):
    """A thorn bush: a dense lumpy mound, wider than it is high, down to the ground all round (its lowest band cut
    out: the stems and the dark under it show between the hanging leaf); `nstem` dark stems inside, from the foot;
    sprays of shoots standing out of it all over."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    H = size[1] * 0.82  # the sprays stand over the dome and out of it
    ex, ez = size[0] * 0.5 * 0.8, size[2] * 0.5 * 0.8
    a0 = rng.uniform(0, 6.28)
    for i in range(nstem):
        az = a0 + i * 2.39996
        foot = hdir(az) * rng.uniform(0.1, 0.34) * np.array([ex, 0, ez])
        top = hdir(az + rng.normal(0, 0.5)) * rng.uniform(0.5, 0.74) * np.array([ex, 0, ez]) + UP * H * rng.uniform(0.3, 0.4)
        r = rng.uniform(0.04, 0.055)
        tube(mb, [foot, top], [r, r * 0.6], 3, TB_BARK, 1.3, ground=True, v0=rng.uniform(0, 1))
    surface, nfn = bush_dome(mb, rng, ex, ez, [(r, y * H) for r, y in BUSH_RINGS], H, nseg, lump, lop, a0, True)
    bush_sprays(mb, rng, surface, nfn, a0, nspray, nlow, 0.8 * (size[1] / 2.6) ** 0.7 + 0.45)
    return fit(mb, size)


def build_thornbush_far(seed, size, nseg=5):
    """The far twin: the mound in two dozen faces."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    H = size[1]
    bush_dome(mb, rng, size[0] * 0.5, size[2] * 0.5, [(0.84, 0.0), (1.0, 0.34 * H), (0.62, 0.82 * H)], H, nseg, 0.08, (0, 0), rng.uniform(0, 6.28), False)
    return fit(mb, size)


# ----------------------------------------------------------------------------------------------
# geometry: the trees
# ----------------------------------------------------------------------------------------------
def to_height(mb, H):
    """Scale a model (about its foot) to stand `H` high."""
    k = H / max(v[1] for v in mb.verts)
    mb.verts = [(x * k, y * k, z * k) for x, y, z in mb.verts]
    return mb


def build_whistling(seed, H, R, nl, nlow):
    """A whistling thorn: a thin stem, a little crooked, forking at a quarter of its height into `nl` spindly limbs
    that go up and out to a flattish top; `nlow` more branches off the stem below the fork. On each limb a
    crossed pair of sprays at its end, one laid out level beyond it, and a side twig with a spray of its own."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    k = H / 3.0
    r0 = 0.03 + 0.024 * k
    s0 = 0.62 + 0.42 * k  # a spray's height
    lean = np.array([rng.normal(0, 0.1), 0.0, rng.normal(0, 0.1)]) * k
    fork = H * rng.uniform(0.24, 0.3)
    F = lean + UP * fork
    cn = bw._crown(UP * H * 0.7, np.array([R, H * 0.35, R]))
    kink = np.array([rng.normal(0, 0.05), 0.0, rng.normal(0, 0.05)]) * k
    tube(mb, [np.zeros(3), lean * 0.45 + kink + UP * fork * 0.5, F], [r0 * 1.35, r0, r0 * 0.9], 4, TB_BARK, 1.3, twist=0.4, ground=True, v0=rng.uniform(0, 1))
    phi0 = rng.uniform(0, 6.28)

    def sprig(p, ax, h, n=2):
        rect = WT_SPRAYS[int(rng.integers(2))]
        cross_cards(mb, rng, p - ax * h * 0.1, ax, h * 0.82, h * aspect(rect) * 1.5, rect, cn, n=n)

    for i in range(nl):
        phi = phi0 + 2 * math.pi * (i + rng.uniform(-0.2, 0.2)) / nl
        out = hdir(phi)
        rr = R * (0.2 if i == 0 else rng.uniform(0.5, 0.8))
        top = H - 0.66 * s0 - (0.0 if i == 0 else rng.uniform(0.0, 0.1) * H)
        pe = F * np.array([0.6, 0, 0.6]) + out * rr + UP * top
        ctrl = F + out * rr * 0.32 + UP * (top - fork) * 0.66
        path = gnarl(rng, bezier(F, ctrl, pe, 3), 0.05 * k)
        tube(mb, path, [r0 * 0.74, r0 * 0.56, r0 * 0.42, r0 * 0.22], 3, TB_BARK, 1.3, v0=rng.uniform(0, 1))
        d = unit(path[3] - path[2])
        sprig(pe, unit(UP + out * 0.22 + d * 0.15), s0 * rng.uniform(0.9, 1.12))
        if i:  # a spray laid out level beyond it: the flat of the top
            rect = WT_SPRAYS[int(rng.integers(2))]
            ax = unit(out + UP * rng.uniform(0.1, 0.3) + rng.normal(0, 0.12, 3))
            h = s0 * rng.uniform(0.85, 1.0)
            card(mb, rng, pe + UP * rng.uniform(0.2, 0.5) * s0 - ax * h * 0.25, ax, unit(np.cross(ax, UP)), h, h * aspect(rect) * 1.12, rect, cn)
        sg = 1 if i % 2 else -1  # a side twig half way up
        o2 = hdir(phi + sg * rng.uniform(0.8, 1.5))
        q = path[1] if i % 2 else path[2]
        e = q + (o2 * 0.75 + UP * 0.45) * s0 * rng.uniform(0.4, 0.6)
        tube(mb, [q, e], [r0 * 0.36, r0 * 0.2], 3, TB_BARK, 1.3, v0=rng.uniform(0, 1))
        sprig(e, unit(o2 * 0.25 + UP), s0 * rng.uniform(0.74, 0.9), n=1)
    for i in range(nlow):  # branching from low down
        y = fork * rng.uniform(0.5, 0.85)
        o = hdir(phi0 + 1.3 + i * 2.6 + rng.normal(0, 0.3))
        q = lean * (y / fork) * 0.7 + UP * y
        e = q + (o * 0.85 + UP * 0.55) * s0 * rng.uniform(0.65, 0.9)
        tube(mb, [q, (q + e) * 0.5 + UP * 0.05 * k, e], [r0 * 0.45, r0 * 0.34, r0 * 0.2], 3, TB_BARK, 1.3, v0=rng.uniform(0, 1))
        sprig(e, unit(o * 0.3 + UP), s0 * rng.uniform(0.7, 0.85))
    return to_height(mb, H)


def build_whistling_far(seed, name, rect):
    """The far twin: the whole tree from the side on three crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    size = near_size(name)
    a0 = rng.uniform(0, math.pi)
    w = 0.5 * (size[0] + size[2])
    for i in range(3):
        side = hdir(a0 + i * math.pi / 3 + rng.normal(0, 0.08))
        card_strip(mb, rng, [(np.zeros(3), side * w, 0.0), (UP * size[1], side * w, 1.0)], rect, bw._crown(UP * size[1] * 0.7, np.array([w, size[1], w]) * 0.5))
    return mb


def build_euphorbia(seed, H=8.0, R=3.3, nl=10, cb=2.6):
    """A candelabra euphorbia: a short stout grey trunk; from its top `nl` limbs go out nearly level and turn
    up; on them a dome of upright arms as close as organ pipes: candelabras of them on cards standing in rings,
    each ring's tops a little lower than the last, so that the crown is a round-topped cone standing on its point.
    Its top from above on flat cards inside. Nothing but the trunk below 2.3 m."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    lean = np.array([rng.normal(0, 0.012), 0.0, rng.normal(0, 0.012)])
    at = lambda y: lean * y + UP * y
    top = lambda rho: H - 1.25 * rho ** 2.2  # the dome's surface
    heart = at(H - 2.0)
    ext = np.array([R, 2.4, R])
    cn = lambda p: unit(unit((np.asarray(p, float) - heart) / ext + 1e-6) * 0.6 + UP * 0.7)
    tube(mb, [at(0.0), at(0.5), at(1.8), at(cb + 0.5)], [0.4, 0.29, 0.25, 0.28], 6, EU_BARK, 2.5, ground=True, v0=rng.uniform(0, 1))
    phi0 = rng.uniform(0, 6.28)
    for i in range(nl):
        f = (i + 0.5) / nl
        phi = phi0 + i * 2.39996 + rng.normal(0, 0.12)
        out = hdir(phi)
        rho = 0.3 + 0.52 * math.sqrt(f)
        p0 = at(cb + 0.55 * (1 - f))
        pe = at(0) * 0 + out * R * rho + UP * (top(rho) - 1.5)
        ctrl = out * R * rho * 0.92 + UP * (p0[1] + 0.22 * (pe[1] - p0[1]))
        tube(mb, bezier(p0, ctrl, pe, 3), [0.15, 0.115, 0.09, 0.06], 3, EU_BARK, 2.5, v0=rng.uniform(0, 1))

    def arms(rho, phi, h, turn, leanout):
        out, tang = hdir(phi), hdir(phi + math.pi / 2)
        rect = EU_ARMS[int(rng.integers(2))]
        axis = unit(UP + out * leanout)
        side = unit(tang * math.cos(turn) + out * math.sin(turn))
        tip = out * R * rho + UP * (top(rho) + 0.1)
        base = tip - axis * h
        base[1] = max(base[1], cb - 0.2)
        card(mb, rng, base, axis, side, h, h * aspect(rect) * rng.uniform(1.0, 1.12), rect, cn)

    a0 = rng.uniform(0, 6.28)
    for n, rho, h, lo in ((12, 0.82, 2.5, 0.3), (9, 0.55, 3.0, 0.16), (10, 0.96, 1.9, 0.5)):  # the rings: the rim, inside it, the skirt of young arms outside
        for i in range(n):
            arms(rho * rng.uniform(0.95, 1.04), a0 + 2 * math.pi * (i + rng.uniform(-0.2, 0.2)) / n, h * rng.uniform(0.92, 1.1), rng.normal(0, 0.3), lo + rng.normal(0, 0.05))
        a0 += 0.5
    for i in range(4):  # the middle: across each other
        phi = a0 + i * math.pi / 2
        for turn in (0.0, math.pi / 2):
            arms(0.2, phi, 3.3 * rng.uniform(0.95, 1.05), turn + rng.normal(0, 0.2), 0.05)
    flat_card(mb, rng, at(H - 0.75), UP, 1.15 * R, 1.15 * R, EU_TOP, cn)
    flat_card(mb, rng, at(H - 1.5), UP, 1.75 * R, 1.75 * R, EU_TOP, cn)
    return to_height(mb, H)


def build_fevertree(seed, H=14.2, fork=4.6):
    """A fever tree: a straight yellow-green trunk forking at `fork` into four steep limbs; each goes on up as its
    own leader and throws two branches out to the sides. At every branch's end a flat tier of leaf: two cards of it
    laid level, one over the other, and the tier from the side on a crossed pair; the tiers overlap into a broad
    open crown in two or three storeys, the sky and the yellow limbs showing through it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    lean = np.array([rng.normal(0, 0.012), 0.0, rng.normal(0, 0.012)])
    at = lambda y: lean * y + UP * y
    cn = bw._crown(at(H - 4.0), np.array([5.6, 4.5, 5.6]))
    tube(mb, [at(0.0), at(0.5), at(2.6), at(fork)], [0.42, 0.31, 0.26, 0.23], 6, FV_BARK, 4.0, ground=True, v0=rng.uniform(0, 1))
    F = at(fork)
    tiers = []
    phi0 = rng.uniform(0, 6.28)
    for i in range(4):
        phi = phi0 + 2 * math.pi * (i + rng.uniform(-0.15, 0.15)) / 4
        out = hdir(phi)
        pe = F + out * rng.uniform(1.2, 1.9) + UP * (rng.uniform(3.0, 4.4) + (0.6 if i % 2 else 0.0))
        path = gnarl(rng, bezier(F, F + out * 0.3 + UP * 1.9, pe, 2), 0.1)
        tube(mb, path, [0.17, 0.13, 0.095], 4, FV_BARK, 4.0, v0=rng.uniform(0, 1))
        for j in range(3):
            if j == 1:  # its leader, on up
                e = pe + out * rng.uniform(0.6, 1.4) + UP * rng.uniform(3.2, 4.8)
                o2 = out
            else:
                o2 = hdir(phi + (j - 1) * rng.uniform(0.7, 1.1) + rng.normal(0, 0.1))
                e = pe + o2 * rng.uniform(1.6, 2.6) + UP * rng.uniform(1.4, 3.2)
            e[1] = min(e[1], H - 0.7 - rng.uniform(0, 0.5))
            tube(mb, bezier(pe, pe + o2 * 0.4 + UP * 0.9, e, 2), [0.095, 0.066, 0.034], 3, FV_BARK, 4.0, v0=rng.uniform(0, 1))
            tiers.append((e, rng.uniform(3.7, 4.6)))
    cut = 0.52  # (not the twigs hanging under a tier)
    for c, s in tiers:
        flat_card(mb, rng, c + UP * 0.42, UP + rng.normal(0, 0.05, 3), s, s, FV_TOP, cn)
        flat_card(mb, rng, c + UP * 0.1 + rng.normal(0, 0.3, 3) * np.array([1, 0, 1]), UP + rng.normal(0, 0.08, 3), s * 0.85, s * 0.85, FV_TOP, cn)
        a = rng.uniform(0, math.pi)
        for k in range(2):
            side = hdir(a + k * math.pi / 2 + rng.normal(0, 0.1))
            w = s * rng.uniform(1.0, 1.08)
            h = w / aspect(FV_SIDE) * (1 - cut) * 1.2
            tp = c + UP * 0.62
            card_strip(mb, rng, [(tp - UP * h, side * w, cut), (tp, side * w, 1.0)], FV_SIDE, cn)
    return to_height(mb, 14.0)


# ----------------------------------------------------------------------------------------------
# geometry: grass, Sansevieria
# ----------------------------------------------------------------------------------------------
def build_redoat(seed, size, ninner, nouter):
    """A tussock: `ninner` cards of it crossing at the middle, as wide as the clump, `nouter` smaller ones leaning out
    round it, each bent once: a wide soft clump, not a sheaf."""
    mb = bp.build_drygrass(seed, ninner, nouter, size[1], size[0] * 1.05, RO_CLUMPS, 0.05 * size[0], (16, 34))
    return fit(mb, size)


def build_redoat_far(seed, size):
    """The far twin: two crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, math.pi)
    for i in range(2):
        side = hdir(a0 + i * math.pi / 2 + rng.normal(0, 0.1))
        card_strip(mb, rng, [(np.zeros(3), side * size[0], 0.0), (UP * size[1], side * size[0], 1.0)], RO_CLUMPS[i], ground_normal)
    return fit(mb, size)


def build_sansevieria(seed, size, n, far=False):
    """A clump of Sansevieria: `n` fans of upright leaves standing about a patch of ground, the outer ones leaning
    a little out. (The far twin: a few of them, wider.)"""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    R = size[0] * 0.5
    pts = []
    for i in range(n):
        best, bd = None, -1.0
        for _ in range(20):
            a, r = rng.uniform(0, 6.28), R * 0.72 * math.sqrt(rng.random())
            p = hdir(a) * r
            d = min((float(np.linalg.norm(p - q)) for q in pts), default=9.0)
            if d > bd:
                best, bd = p, d
        pts.append(best)
        rho = float(np.linalg.norm(best)) / R
        out = unit(best + 1e-6)
        rect = SV_FANS[i % 2]
        h = size[1] * (rng.uniform(0.86, 1.0) if i < 3 else rng.uniform(0.68, 0.95))
        axis = unit(UP + out * (0.1 + 0.4 * rho) + rng.normal(0, 0.05, 3) * np.array([1, 0, 1]))
        card(mb, rng, best, axis, hdir(rng.uniform(0, math.pi)), h, h * aspect(rect) * (2.0 if far else 1.3), rect, ground_normal)
    return fit(mb, size)


# ----------------------------------------------------------------------------------------------
# geometry: the termite mounds
# ----------------------------------------------------------------------------------------------
def lump_cone(mb, rng, c, y0, y1, R, prof, nseg, lump, lean, vtop):
    """A lumpy cone of earth about `c`: rings `prof` = [(share of R, share of the way up from y0 to y1)], then
    its tip, leaning by `lean`. The earth goes round it once there and once back (so nseg is even and it has
    no seam), the cell's foot at the ground and its top at `vtop` metres. Smooth normals from its own faces."""
    a0 = rng.uniform(0, 6.28)
    c = np.asarray(c, float)
    n = len(prof)
    wob = [[1 + lump * rng.uniform(-1, 1) for _ in range(nseg)] for _ in range(n)]
    dy = [[lump * 0.6 * rng.uniform(-1, 1) * (y1 - y0) / n if j else 0.0 for _ in range(nseg)] for j in range(n)]

    def pt(j, k):
        k %= nseg
        r, t = prof[j]
        p = c + lean * t + hdir(a0 + 2 * math.pi * k / nseg) * R * r * wob[j][k]
        p[1] = max(y0 + (y1 - y0) * t + dy[j][k], 0.0)
        return p

    tip = c + lean + UP * y1
    half = nseg // 2
    u = lambda i: (i % nseg) / half if (i % nseg) <= half else 2 - (i % nseg) / half
    uv = lambda p, i: cell_uv(EARTH, u(i), float(np.clip(p[1] / vtop, 0, 1)), inset=3.0)
    t0 = len(mb.tris)
    for j in range(n):
        for k in range(nseg):
            a, b = pt(j, k), pt(j, k + 1)
            ua, ub = k, (k + 1 if k + 1 < nseg else (nseg if half * 2 == nseg else 0))
            if j + 1 < n:
                cc, d = pt(j + 1, k + 1), pt(j + 1, k)
                mb.quad([a, b, cc, d], [uv(a, ua), uv(b, ub), uv(cc, ub), uv(d, ua)], [UP] * 4)
            else:
                mb.tri([mb.vert(q) for q in (a, b, tip)], [uv(a, ua), uv(b, ub), cell_uv(EARTH, 0.5 * (u(ua) + u(ub)), float(np.clip(tip[1] / vtop, 0, 1)), inset=3.0)], [UP] * 3)
    acc, key = {}, lambda v: tuple(round(float(x), 5) for x in v)
    mid = c + lean * 0.3 + UP * (y0 + 0.25 * (y1 - y0))
    for i in range(t0, len(mb.tris)):
        p = [np.array(mb.verts[j]) for j in mb.tris[i]]
        g = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(g, (p[0] + p[1] + p[2]) / 3 - mid) < 0:
            g = -g
        for q in p:
            acc[key(q)] = acc.get(key(q), 0) + g
    for i in range(t0, len(mb.tris)):
        mb.nrm[i] = [tuple(unit(unit(acc[key(mb.verts[j])]) + UP * 0.12)) for j in mb.tris[i]]
    return a0


MOUND = [(1.0, 0.0), (0.88, 0.14), (0.7, 0.4), (0.5, 0.66), (0.33, 0.86), (0.16, 0.96)]  # (blunt: weathered round, not a peak)
TURRET = [(1.0, 0.0), (0.74, 0.45), (0.36, 0.9)]


def build_termite(seed, size, turrets, bush=None, far=False):
    """A Macrotermes mound: a broad lumpy cone, leaning a little, `turrets` = [(bearing, how far out, foot,
    top, radius)] (shares of the mound's radius and height) on its flanks, grown into it. `bush`: (bearing, sprays):
    a thorn bush growing out of that side. The far twin: the cone alone, in thirty faces."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    R, H = 0.5 * (size[0] + size[2]) * 0.5, size[1]
    lean = np.array([rng.normal(0, 0.1), 0.0, rng.normal(0, 0.1)]) * R
    if far:
        lump_cone(mb, rng, np.zeros(3), 0.0, H, R, [(1.0, 0.0), (0.76, 0.42), (0.36, 0.88)], 6, 0.1, lean, H)
        return fit(mb, size)
    lump_cone(mb, rng, np.zeros(3), 0.0, H, R, MOUND, 8, 0.2, lean, H)
    for az, d, f0, f1, r in turrets:
        lump_cone(mb, rng, hdir(az) * d * R, f0 * H, f1 * H, r * R, TURRET, 6, 0.2, hdir(az + rng.normal(0, 0.8)) * 0.1 * R, H)
    fit(mb, size)
    if bush:
        az, n = bush
        ctr = hdir(az) * R * 0.5 + UP * H * 0.2
        nfn = lambda p: unit(unit(np.asarray(p, float) - ctr + 1e-6) + UP * 0.4)
        foot = hdir(az) * R * 0.62
        for i in range(2):  # its stems, out of the earth
            e = foot + hdir(az + (i - 0.5) * 1.2) * 0.3 + UP * H * 0.4
            tube(mb, [foot + hdir(az + i * 2.0) * 0.08 + UP * H * 0.1, e], [0.04, 0.025], 3, TB_BARK, 1.3, v0=rng.uniform(0, 1))
        for i in range(n):
            f = (i + 0.5) / n
            o = hdir(az + rng.uniform(-0.9, 0.9))
            p = foot + o * rng.uniform(0.0, 0.45) + UP * H * (0.16 + 0.34 * f)
            axis = unit(UP * 0.9 + o * 0.45 + hdir(az) * 0.25 + rng.normal(0, 0.1, 3))
            rect = TB_SPRAYS[int(rng.integers(2))]
            h = rng.uniform(0.95, 1.3)
            sd = unit(np.cross(axis, hdir(az + (math.pi / 2 if i % 2 else 0.0) + rng.normal(0, 0.3))))
            card(mb, rng, p - axis * h * 0.2, axis, sd, h, h * aspect(rect), rect, nfn)
    return mb


def near_size(name):
    v = np.array(finish_plant(PLANTS[name][1]()).verts)
    return v.max(0) - v.min(0)


# Extents (x, y, z) of the models that are made to measure, metres.
SIZES = {"thornbush_0": (3.6, 2.6, 3.3), "thornbush_1": (2.7, 1.9, 2.5), "redoat_0": (1.0, 0.86, 0.94), "redoat_1": (0.8, 0.62, 0.76),
         "sansevieria_0": (1.5, 0.74, 1.42), "termite_1": (1.9, 1.3, 1.75), "termite_2": (3.0, 2.4, 2.8)}
FAR = {"thornbush_0": (3.2, 2.3, 2.95), "thornbush_1": (2.4, 1.7, 2.25), "redoat_0": (0.96, 0.84, 0.92), "redoat_1": (0.78, 0.6, 0.74),
       "sansevieria_0": (1.4, 0.7, 1.3), "termite_1": (1.8, 1.25, 1.65), "termite_2": (2.85, 2.3, 2.65)}
S = SIZES
PLANTS = {
    # name: (atlas, builder, triangle limit)
    "thornbush_0": (ATLAS, lambda: build_thornbush(4101, S["thornbush_0"], 6, 24, 7, 4, (0.1, -0.06)), 190),
    "thornbush_1": (ATLAS, lambda: build_thornbush(4112, S["thornbush_1"], 6, 20, 6, 4, (-0.12, 0.1), 0.15), 190),
    "whistling_0": (ATLAS, lambda: build_whistling(4201, 2.5, 1.15, 4, 2), 230),
    "whistling_1": (ATLAS, lambda: build_whistling(4212, 3.8, 1.75, 5, 1), 230),
    "euphorbia_0": (ATLAS, lambda: build_euphorbia(4301), 400),
    "fevertree_0": (ATLAS, lambda: build_fevertree(4401), 520),
    "redoat_0": (ATLAS, lambda: build_redoat(4501, S["redoat_0"], 3, 4), 30),
    "redoat_1": (ATLAS, lambda: build_redoat(4512, S["redoat_1"], 3, 3), 30),
    "sansevieria_0": (ATLAS, lambda: build_sansevieria(4601, S["sansevieria_0"], 14), 30),
    "termite_1": (ATLAS, lambda: build_termite(4701, S["termite_1"], [(0.6, 0.5, 0.0, 0.8, 0.44), (3.5, 0.52, 0.0, 0.56, 0.42)]), 260),
    "termite_2": (ATLAS, lambda: build_termite(4712, S["termite_2"], [(0.8, 0.44, 0.04, 0.84, 0.36), (2.7, 0.52, 0.0, 0.62, 0.4), (4.4, 0.4, 0.1, 0.92, 0.3),
                                                                      (5.5, 0.64, 0.0, 0.42, 0.36)], bush=(3.6, 7)), 260),
    "thornbush_0_far": (ATLAS, lambda: build_thornbush_far(4121, FAR["thornbush_0"]), 25),
    "thornbush_1_far": (ATLAS, lambda: build_thornbush_far(4122, FAR["thornbush_1"]), 25),
    "whistling_0_far": (ATLAS, lambda: build_whistling_far(4221, "whistling_0", WT_WHOLE[0]), 6),
    "whistling_1_far": (ATLAS, lambda: build_whistling_far(4222, "whistling_1", WT_WHOLE[1]), 6),
    "redoat_0_far": (ATLAS, lambda: build_redoat_far(4521, FAR["redoat_0"]), 4),
    "redoat_1_far": (ATLAS, lambda: build_redoat_far(4522, FAR["redoat_1"]), 4),
    "sansevieria_0_far": (ATLAS, lambda: build_sansevieria(4621, FAR["sansevieria_0"], 4, far=True), 8),
    "termite_1_far": (ATLAS, lambda: build_termite(4721, FAR["termite_1"], [], far=True), 30),
    "termite_2_far": (ATLAS, lambda: build_termite(4722, FAR["termite_2"], [], far=True), 30),
}
# model prefix: the cells of its leaves (the mounds': of their earth), for colours()
LEAVES = {"thornbush_": [TB_CANOPY] + TB_SPRAYS, "whistling_": WT_SPRAYS, "euphorbia_": EU_ARMS, "fevertree_": [FV_TOP, FV_SIDE], "redoat_": RO_CLUMPS,
          "sansevieria_": SV_FANS, "termite_": [EARTH]}
# model prefix: (the most vertices, the least and greatest height in metres, the least and greatest width)
LIMITS = {"thornbush_": (250, 1.8, 3.0, 2.3, 4.0), "whistling_": (250, 2.3, 4.0, 1.5, 4.5), "euphorbia_": (600, 7.0, 9.0, 5.5, 8.5),
          "fevertree_": (600, 13.0, 15.0, 8.0, 13.0), "redoat_": (60, 0.58, 0.9, 0.7, 1.05), "sansevieria_": (70, 0.6, 0.8, 1.3, 1.7),
          "termite_": (250, 1.2, 2.5, 1.6, 3.6)}
TREES = ("euphorbia_", "fevertree_")
CLEAR = 2.2  # below this a tall tree is only its trunk, within REACH of its foot
REACH = 0.5


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = [ATLAS], PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"])
        tris = j["accessors"][pr["indices"]]["count"] // 3
        size = pos.max(0) - pos.min(0)
        far = name.endswith("_far")
        near = name[:-4] if far else name
        nv, hlo, hhi, wlo, whi = next(v for k, v in LIMITS.items() if near.startswith(k))
        bad, note = [], ""
        if len(pos) > nv:
            bad.append("%d vertices, over %d" % (len(pos), nv))
        if abs(pos[:, 1].min()) > 1e-4:
            bad.append("its foot at %.4f m" % pos[:, 1].min())
        if not far and not hlo <= pos[:, 1].max() <= hhi:
            bad.append("%.2f m high, not %.1f to %.1f" % (pos[:, 1].max(), hlo, hhi))
        if not far and not wlo <= size[0] <= whi:
            bad.append("%.2f m wide, not %.1f to %.1f" % (size[0], wlo, whi))
        if near.startswith(TREES):
            low = pos[pos[:, 1] < CLEAR]
            reach = float(np.hypot(low[:, 0], low[:, 2]).max())
            note = "  reach below %.1f m %.2f" % (CLEAR, reach)
            if reach > REACH:
                bad.append("reaches %.2f m below %.1f m" % (reach, CLEAR))
        if far:  # a third of the near model at most, and about its size (tests/models_test.cpp)
            nj, nb = bu.load_glb(os.path.join(MODEL_DIR, near + ".glb"))
            npr = nj["meshes"][0]["primitives"][0]
            npos = bu.accessor(nj, nb, npr["attributes"]["POSITION"])
            nsize = npos.max(0) - npos.min(0)
            nt = nj["accessors"][npr["indices"]]["count"] // 3
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
            if abs(size[1] - nsize[1]) > 0.2 * nsize[1] or abs(size[0] - nsize[0]) > 0.3 * nsize[0]:
                bad.append("size %s, the near model %s" % (size.round(2).tolist(), nsize.round(2).tolist()))
        print("%-18s %3d triangles %4d vertices  size %s  height %.2f%s%s" % (name, tris, len(pos), [round(float(x), 2) for x in size], pos[:, 1].max(), note,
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
bm.GROUND[ATLAS] = (0.4, 0.29, 0.14, 1)  # dry grass on red earth
ROWS = [  # (the models, the picture's height, the gap between them, the camera's elevation)
    (["redoat_0", "redoat_1", "sansevieria_0", "redoat_0_far", "redoat_1_far", "sansevieria_0_far"], 560, 0.3, 8.0),
    (["termite_1", "termite_2", "thornbush_0", "thornbush_1", "termite_1_far", "termite_2_far", "thornbush_0_far", "thornbush_1_far"], 480, 0.5, 6.0),
    (["whistling_0", "whistling_1", "whistling_0_far", "whistling_1_far", "euphorbia_0", "fevertree_0"], 1260, 0.9, 3.0),
]
SMALL = ("redoat_", "sansevieria_", "termite_", "thornbush_")


def render_one(name, az=-58, el=None, suffix=""):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = name.startswith(SMALL)
    sc = bm.ground(bu.stage((640, 640) if small else (640, 800)), ATLAS)
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, az, (12 if small else 5) if el is None else el, fill=0.8 if small else 0.7)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(out):
    """A row for each group beside a 1.8 m figure: the grasses and the Sansevieria; the mounds and bushes; the trees."""
    from PIL import Image
    rows = []
    for i, (names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/savanna_row_%d.png" % i
        bm.render_row(names, path, (2400, h), gap, el, ATLAS)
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
    what = {a for a in args if a not in PLANTS and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names or n[:-4] in names
    if "textures" in what:
        build_textures()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name):
                mb = weld(finish_plant(fn()))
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
                render_lineup(os.path.join(PREV, "savanna_lineup.png"))
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
