# build_fjordgeo.py - the Fjord stage's (western Norway) ground-level plants as real geometry, for where the rider is
# close enough (1 to 10 m, at a cyclist's eye height) to see a picture on a card for what it is. After photographs of
# each (crowberry's bottle-brush shoots and black berries, lingonberry in flower and in fruit, reindeer lichen under
# pines, wood cranesbill, globeflower, meadowsweet, a lady fern's shuttlecock, bladderwrack wet on a shore stone):
#   crowberrygeo_0/1    crowberry (Empetrum nigrum): a mat 0.6 - 1.0 m across, a hand high. Trailing reddish stems,
#                       every shoot (a cut-out, on crossed bent surfaces) set thick with short needle leaves, its end
#                       rising; _0 with glossy black berries (each modelled), _1 plain, creeping over a rock's edge.
#   lingonberrygeo_0/1  lingonberry (Vaccinium vitis-idaea): a patch 0.5 m across of short upright stems, every small
#                       leathery oval leaf a surface (some reddened); _0 with clusters of red berries, _1 with nodding
#                       white-pink bells (each modelled).
#   cladoniageo_0/1     reindeer lichen (Cladonia stellaris / rangiferina): pale grey-green cushions like cauliflower
#                       heads, 10 - 20 cm, in a patch on a mat of lichen and pine litter; _1 sparser, a few
#                       lingonberry sprigs and fallen pine needles between the cushions.
#   cranesbillgeo_0     wood cranesbill (Geranium sylvaticum): a clump 0.5 m tall. Deeply lobed palmate leaves on long
#                       stalks; violet-purple five-petalled flowers with white centres, in pairs on forking stems.
#   globeflowergeo_0    globeflower (Trollius europaeus): deeply divided dark leaves low down; butter-yellow globes
#                       (the sepals closed over, a few standing off) on stalks 0.5 - 0.6 m tall.
#   meadowsweetgeo_0    meadowsweet (Filipendula ulmaria), by water: 0.8 - 1.1 m; reddish stems, dark pinnate leaves
#                       (every leaflet a surface), frothy creamy-white flower heads whose side branches overtop the middle.
#   ladyferngeo_0/1     lady fern (Athyrium filix-femina): a shuttlecock 0.7 - 1.0 m of lacy bright green fronds, the
#                       blade narrowing to both ends, every pinna a surface; _1 smaller.
#   wrackgeo_0/1        bladderwrack (Fucus vesiculosus) at the tide line: an olive-brown, wet tangle of flat forked
#                       fronds with paired air bladders, lying on and hanging off a grey granite stone 0.6 - 0.9 m
#                       (the stone is in the model); _1 more weed on a smaller stone.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump
# (the airy ones' far level, an outline drawn solid, sits inside the box: see INSIDE):
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "fjordgeo". Skins the geometry is wrapped in (stems, berries, bells, petals, the globe's sepals, the
# lichen's and the stone's own surface: opaque, the shape is the mesh's), and cut-out cells where the detail is
# finer than triangles can afford: a crowberry shoot's needles, a lingonberry leaf, the palmate leaves, a
# meadowsweet leaflet and a tuft of its froth, a fern's pinna, a wrack frond's forks; and, for the lower levels,
# whole sprigs, leaves, fronds and flower heads.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_fjordgeo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_fjordgeo.py textures     # only the atlas
#     python3 -I tools/plants/build_fjordgeo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_fjordgeo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_fjordgeo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_fjordgeo.py lineup       # only the line-up
#     python3 -I tools/plants/build_fjordgeo.py models previews wrackgeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{crowberrygeo_0/1,lingonberrygeo_0/1,cladoniageo_0/1,cranesbillgeo_0,globeflowergeo_0,
#                         meadowsweetgeo_0,ladyferngeo_0/1,wrackgeo_0/1}{,_mid,_far}.glb
#     game/assets/plants/textures/fjordgeo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, fjordgeo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_moorgeo.py and build_alpinegeo.py (whose mounds, fringes, stones and small parts these are
# made with) and build_woodgeo.py (whose male fern the lady fern follows): Y up, metres, origin at the base, one
# mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:fjordgeo", no images embedded,
# baseColorFactor = mean linear colour of the atlas's opaque texels (so: the textures before the models), DirectX
# normal maps, UVs inside [0,1] and kept inside their cells (the lower levels' skins to a smaller middle). Smooth
# normals. What lies on the ground (the mats, the lichen, the stone) touches y = 0 all across its footprint. Fixed
# seeds: deterministic. Colours kept short of saturated: in the game's light a strong red or yellow reads as a blob.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
import build_alpinegeo as ag  # noqa: E402  (Mound, tiled(), the fringes, the cobble)
from build_plants import Canvas, MeshBuilder, fbm, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import PAD, _d, _rolled, blade, blit, cell_canvas, cubic, cuv, dirh, disc, fill, gauss, gtube, leaf_frame, mid_of, perp, piece, ramp, ring, spindle, strip, surf  # noqa: E402
from build_woodfloor2 import fcoef, fsum, mx, px, streaks  # noqa: E402
from build_alpinegeo import Mound, ball, dot, flat, leaf4, nz, paint_fringe, tiled, tri3  # noqa: E402
from build_moorgeo import cross2, stem_skin  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "fjordgeo"
LINEUP_COPY = "/mnt/project-files/fjordgeo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LODS = ("", "_mid", "_far")
NEAR = {"crowberrygeo": (1000, 3000), "lingonberrygeo": (1000, 3000), "cladoniageo": (800, 3000), "cranesbillgeo": (1000, 3000), "globeflowergeo": (1000, 3000),
        "meadowsweetgeo": (1000, 3000), "ladyferngeo": (1000, 3000), "wrackgeo": (1000, 3000)}
FLAT = ("crowberrygeo", "cladoniageo", "wrackgeo")  # (these lie on the ground: their lowest points are at y = 0 all across them)
INSIDE = ("lingonberrygeo", "cranesbillgeo", "globeflowergeo", "meadowsweetgeo", "ladyferngeo")  # (their far level is smaller than the full model's box, as an airy plant's solid outline is: inside it, not filling it)
MOUND = FLAT  # (... but under their middle, where they are a mound)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Skins (opaque; a cell's bottom is the part's base). Stems: crowberry's (reddish), lingonberry's, a herb's (the
# cranesbill's and the globeflower's), meadowsweet's (red-brown), the fern's stipe (dark scales at its foot).
CB_STEM = (0, 0, 32, 160)
LB_STEM = (32, 0, 64, 160)
HB_STEM = (64, 0, 96, 160)
MS_STEM = (96, 0, 128, 160)
LF_STIPE = (128, 0, 160, 160)
# A lingonberry leaf, cut out: dark green, reddened. Berries: crowberry's black, lingonberry's red. A lingonberry
# bell (its mouth at the top). The globeflower's globe (its sepals overlapping round it) and one sepal. A
# cranesbill petal (white at its foot) and the flower's middle.
LB_LEAF = [(160, 0, 208, 96), (208, 0, 256, 96)]
CB_BERRY = (160, 96, 208, 144)
LB_BERRY = (208, 96, 256, 144)
LB_BELL = (256, 0, 304, 80)
GF_GLOBE = (256, 80, 352, 160)
CR_PETAL = (304, 0, 352, 80)
CR_CENTRE = (352, 0, 400, 48)
GF_SEPAL = (352, 48, 400, 128)
# Cut out: a cranesbill flower and a globe looked at whole (the lower levels'); a tuft of meadowsweet's froth; a
# fallen pair of pine needles; a lady fern's pinna, twice (its foot at the left); a meadowsweet leaflet, twice, and
# the three-lobed one at a leaf's end; the lichen's and the crowberry's fringes (solid at the bottom).
CR_FLOWER = (400, 0, 464, 64)
GF_FLOWER = (400, 64, 464, 128)
MS_FROTH = (464, 0, 560, 96)
PN_NEEDLE = (560, 0, 592, 160)
LF_PINNA = [(592, 0, 752, 48), (592, 48, 752, 96)]
MS_LEAFLET = [(752, 0, 816, 96), (816, 0, 880, 96)]
MS_TERMINAL = (880, 0, 976, 96)
CL_FRINGE = (592, 96, 784, 160)
CB_FRINGE = (784, 96, 976, 160)
# Shoots, cut out (the base at the bottom): crowberry; lingonberry sprigs (plain, in fruit, in flower); a lady
# fern's whole blade, twice, and bladderwrack fronds, twice; a whole meadowsweet leaf (the lower levels').
CB_SPRIG = [(0, 160, 80, 416), (80, 160, 160, 416)]
LB_SPRAY = [(160, 160, 272, 416), (272, 160, 384, 416), (384, 160, 496, 416)]
LF_FROND = [(496, 160, 624, 416), (624, 160, 752, 416)]
WR_FROND = [(752, 160, 848, 416), (848, 160, 944, 416)]
MS_LEAF = (944, 160, 1024, 416)
# Surfaces (opaque, mirrored: they tile): crowberry's shoots massed; the lichen's cushion; lichen crumbs and pine
# litter; granite; wrack lying on wrack. Tufts of the lichen's branches, cut out.
CB_MAT = (0, 416, 192, 608)
CL_SKIN = (192, 416, 384, 608)
CL_MAT = (384, 416, 576, 608)
W_ROCK = (576, 416, 768, 608)
WR_MASS = (768, 416, 960, 608)
CL_TUFT = [(960, 416, 1024, 512), (960, 512, 1024, 608)]
# Palmate leaves, cut out (the stalk joins at LEAF_FY of the cell's height): cranesbill's, globeflower's; a whole
# meadowsweet flower head from the side (the lower levels').
CR_LEAF = [(0, 608, 160, 768), (160, 608, 320, 768)]
GF_LEAF = [(320, 608, 480, 768), (480, 608, 640, 768)]
MS_HEAD = (640, 608, 800, 768)
LEAF_FY = 0.25


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def bead(sub, p, r, col, hamp=2.5, rough=0.22, shine=0.5):
    """A berry painted small: round, shaded, a small highlight."""
    p = np.asarray(p, float)
    sub.capsule(p, p, r, r, col, col, hamp=hamp, rough=rough, shade=0.0)
    dot(sub, p + np.array([-0.3, -0.35]) * r, r * 0.28, _mix(col, rgb(236, 236, 236), shine), hamp=hamp, rough=rough)


def cb_green(rng):
    return _mix(rgb(30, 58, 28), rgb(70, 100, 40), rng.random()) * rng.uniform(0.9, 1.08)


def cb_fresh(rng):
    return _mix(rgb(84, 116, 44), rgb(126, 146, 58), rng.random())


def cb_shoot(sub, rng, p, ang, ln, sc=1.0, dark=1.0):
    """A crowberry shoot from the side: a bottle-brush of short blunt needles standing off a reddish stem all
    round it, the year's growth at its end a paler green."""
    p = np.asarray(p, float)
    n = max(3, int(ln / (3.3 * sc)))
    tip = p + _d(ang) * ln
    sub.capsule(p, tip, 1.5 * sc, 0.9 * sc, rgb(116, 58, 44) * dark, rgb(140, 84, 52) * dark, hamp=0.8, rough=0.6)
    for i in range(n):
        f = (i + 0.5) / n
        q = p + _d(ang) * ln * f
        for s in (-1, 1):
            a = ang + s * math.radians(rng.uniform(46, 86))
            c = (cb_fresh(rng) if (f > 0.74 and rng.random() < 0.7) else cb_green(rng)) * dark
            L = rng.uniform(9.5, 13) * sc * (1 - 0.35 * max(0.0, f - 0.85) / 0.15)
            sub.capsule(q, q + _d(a) * L, 1.7 * sc, 0.9 * sc, c * 0.78, c, hamp=1.3, rough=0.35)
    for _ in range(5):
        c = cb_fresh(rng) * dark
        sub.capsule(tip, tip + _d(ang + rng.normal(0, 0.55)) * rng.uniform(6, 9) * sc, 1.5 * sc, 0.8 * sc, c * 0.85, c, hamp=1.3, rough=0.35)


def paint_crowberry(cv, rng):
    stem_skin(cv, rng, CB_STEM, [(0.0, rgb(92, 58, 46)), (0.6, rgb(136, 72, 52)), (1.0, rgb(148, 88, 58))], rough=0.7)
    n1 = nz(rng, CB_BERRY, 2.0, 2.0)

    def berry(u, v):  # black, glossy: the faintest blue in its shine; the flower's scar a dull dot on top
        c = mx(rgb(12, 12, 16), rgb(34, 36, 46), 0.4 + 0.25 * n1 + 0.3 * np.sin(v * math.pi))
        crown = smoothstep(0.88, 0.95, v)
        return mx(c, rgb(60, 50, 44), 0.7 * crown), -1.0 * crown, 0.16
    fill(cv, CB_BERRY, berry)
    for rect in CB_SPRIG:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        p, ang, ln = np.array([w / 2, h - PAD]), rng.normal(0, 0.03), (h - 2 * PAD) * 0.94
        for k in range(4):  # (its side shoots, close to it)
            f, s = 0.12 + 0.5 * k / 3 + rng.uniform(-0.04, 0.04), 1 if k % 2 else -1
            a = ang + s * math.radians(rng.uniform(16, 26))
            cb_shoot(sub, rng, p + _d(ang) * ln * f, a, min(ln * (0.8 - f) * rng.uniform(0.7, 1.0), (w / 2 - PAD - 13) / abs(math.sin(a - ang))), dark=0.9)
        cb_shoot(sub, rng, p, ang, ln)
        blit(cv, sub, rect)
    sub = cell_canvas(CB_MAT)  # the mat looked down on: shoots over shoots, dark between
    w = CB_MAT[2] - CB_MAT[0]
    flat(sub, rgb(18, 24, 15), 0.7, nz(rng, CB_MAT, 2.0, 2.0), 0.2)
    for k in range(520):
        cb_shoot(sub, rng, rng.uniform(-8, w + 8, 2), rng.uniform(0, 6.28), rng.uniform(30, 52), sc=0.46, dark=0.5 + 0.5 * k / 520)
    blit(cv, sub, CB_MAT)
    paint_fringe(cv, rng, CB_FRINGE, lambda s, p: cb_shoot(s, rng, p + np.array([0.0, 6.0]), rng.normal(0, 0.8), rng.uniform(16, 30), sc=0.5), 260)


def lb_green(rng):
    return _mix(rgb(28, 68, 30), rgb(66, 114, 46), rng.random()) * rng.uniform(0.9, 1.08)


def lb_red(rng):
    return _mix(rgb(120, 52, 40), rgb(162, 78, 50), rng.random())


def lb_berry(rng):
    return _mix(rgb(148, 22, 30), rgb(190, 48, 42), rng.random())


def lb_sprig(sub, rng, p, ang, ln, kind, sc=1.0):
    """A lingonberry stem from the side: oval leathery leaves alternating all the way up, close; `kind`: 1 a
    cluster of berries hanging from its top to one side, 2 of bells."""
    p = np.asarray(p, float)
    n = max(4, int(ln / (8.5 * sc)))
    tip = p + _d(ang) * ln
    side = int(rng.choice([-1, 1]))
    sub.capsule(p, tip, 1.6 * sc, 1.0 * sc, rgb(104, 74, 50), rgb(126, 110, 58), hamp=1.0, rough=0.6)
    for i in range(n + 2):
        f = min((i + 1.0) / n, 1.0)
        if f < 0.2:
            continue
        s = 1 if i % 2 else -1
        a = ang + s * math.radians(rng.uniform(36, 70)) if i < n else ang + rng.normal(0, 0.35)
        L = rng.uniform(17, 23) * sc
        c = lb_red(rng) if rng.random() < (0.2 if f < 0.5 else 0.07) else lb_green(rng)
        sub.leaf(p + _d(ang) * ln * f, a, L, L * 0.62, c, hamp=1.5, rough=0.28, rib=0.24)
    for k in range(int(rng.integers(4, 7)) if kind else 0):
        d = ang + side * rng.uniform(1.2, 2.5)
        if kind == 1:
            bead(sub, tip + _d(d) * rng.uniform(6, 14) * sc, rng.uniform(5.0, 6.0) * sc, lb_berry(rng))
        else:
            a0 = tip + _d(d) * rng.uniform(2, 6) * sc
            sub.capsule(a0, a0 + _d(d + rng.normal(0, 0.2)) * 8.5 * sc, 2.8 * sc, 4.0 * sc, rgb(222, 150, 156), rgb(250, 240, 236), hamp=2.0, rough=0.4, shade=0.12)


def paint_lingonberry(cv, rng):
    stem_skin(cv, rng, LB_STEM, [(0.0, rgb(92, 68, 48)), (0.4, rgb(118, 82, 50)), (1.0, rgb(126, 116, 60))], rough=0.65)
    for i, rect in enumerate(LB_LEAF):
        h, w = px(rect)
        n2 = fbm(rng, h, w, 2.0, 1.0)

        def leaf(u, v, i=i, n2=n2, w=w):  # oval, widest past its middle, blunt; leathery and glossy, the midrib sunk, the edge rolled under
            x = np.abs(u - 0.5) * 2
            hw = 0.92 * np.sin(np.pi * np.clip(v, 0, 1) ** 1.25) ** 0.55
            alpha = np.clip((hw - x) * w / 2 + 0.5, 0, 1) * (v > 0.012)
            c = mx(rgb(28, 70, 30), rgb(64, 114, 46), 0.5 + 0.3 * n2 + 0.15 * (v - 0.5))
            if i == 1:  # (reddened: by cold, or the young ones)
                c = mx(c, mx(rgb(128, 54, 40), rgb(166, 84, 52), 0.5 + 0.3 * n2), 0.85 * smoothstep(-0.6, 0.6, n2 + 1.2 * (v - 0.4)))
            rib = gauss(u - 0.5, 0.035)
            c = c * (1 - 0.16 * smoothstep(0.22, 0.0, hw - x))[..., None]
            c = mx(c, rgb(120, 156, 84) if i == 0 else rgb(190, 130, 90), 0.6 * rib)
            return c, -2.0 * rib + 2.5 * (1 - x * x), 0.24, alpha
        fill(cv, rect, leaf)
    n1 = nz(rng, LB_BERRY, 2.0, 2.0)

    def berry(u, v):  # red, glossy; the calyx's dark scar on top
        c = mx(rgb(142, 20, 28), rgb(192, 50, 42), 0.45 + 0.25 * n1 + 0.25 * np.sin(v * math.pi))
        crown = smoothstep(0.86, 0.94, v)
        return mx(c, rgb(64, 26, 22), 0.85 * crown), -1.2 * crown, 0.2
    fill(cv, LB_BERRY, berry)

    def bell(u, v):  # from its red calyx to the mouth: pink, then white, the lobes' edges turned back
        c = ramp(v, [(0.0, rgb(170, 70, 76)), (0.14, rgb(226, 156, 162)), (0.45, rgb(246, 224, 224)), (1.0, rgb(252, 244, 240))])
        return c * (1 - 0.06 * np.sin(u * 2 * math.pi * 4) ** 2 * smoothstep(0.6, 1.0, v))[..., None], 1.0 * np.sin(v * math.pi), 0.4
    fill(cv, LB_BELL, bell)
    for kind, rect in enumerate(LB_SPRAY):
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        lb_sprig(sub, rng, (w / 2 - 16, h - PAD), -0.1, (h - 2 * PAD) * 0.5, 0, sc=0.92)  # (a shorter one beside it)
        lb_sprig(sub, rng, (w / 2 + 4, h - PAD), rng.normal(0, 0.03), (h - 2 * PAD) * 0.86, kind)
        blit(cv, sub, rect)


def cl_pale(rng):
    return _mix(rgb(170, 176, 148), rgb(226, 228, 204), rng.random()) * rng.uniform(0.95, 1.04)


def cl_floret(sub, rng, p, r, dark=1.0):
    """The end of a reindeer lichen's branch looked down on: a little star of forking tips, pale; many together
    are the cushion's cauliflower."""
    p = np.asarray(p, float)
    a0, n = rng.uniform(0, 6.28), int(rng.integers(5, 8))
    c = cl_pale(rng) * dark
    for k in range(n):
        a = a0 + k * 2 * math.pi / n + rng.normal(0, 0.15)
        q = p + _d(a) * r * rng.uniform(0.55, 1.0)
        sub.capsule(p, q, r * 0.2, r * 0.16, c * 0.82, c, hamp=1.6, rough=0.9)
        dot(sub, q, r * 0.26, c * 1.06, hamp=2.6, rough=0.9)
    dot(sub, p, r * 0.34, c * 1.08, hamp=3.0, rough=0.9)


def cl_branch(sub, rng, p, ang, ln, depth, wd=2.2):
    """A reindeer lichen's branch from the side: forking and forking again, the ends in little whorls."""
    p = np.asarray(p, float)
    q = p + _d(ang) * ln
    c = cl_pale(rng) * (0.9 if depth > 1 else 1.0)
    sub.capsule(p, q, wd, wd * 0.8, c * 0.86, c, hamp=1.6, rough=0.9)
    if depth == 0:
        for a in (-0.8, 0.0, 0.8):
            sub.capsule(q, q + _d(ang + a + rng.normal(0, 0.2)) * ln * 0.55, wd * 0.7, wd * 0.5, c, c * 1.05, hamp=1.6, rough=0.9)
        return
    for s in ((-1, 1) if rng.random() < 0.7 else (-1, 0, 1)):
        cl_branch(sub, rng, q, ang * 0.75 + s * rng.uniform(0.3, 0.6), ln * rng.uniform(0.66, 0.85), depth - 1, wd * 0.82)


def pine_needles(sub, rng, p, ang, L, wd=1.5):
    """A fallen pair of Scots pine needles: joined in a short sheath, a little apart, twisted; rust-brown."""
    p = np.asarray(p, float)
    c = _mix(rgb(128, 84, 46), rgb(176, 124, 66), rng.random())
    for s in (-1, 1):
        mid = p + _d(ang + s * 0.07) * L * 0.5
        sub.capsule(p, mid, wd, wd * 0.9, c * 0.85, c, hamp=1.4, rough=0.6)
        sub.capsule(mid, mid + _d(ang + s * rng.uniform(0.04, 0.12)) * L * 0.5, wd * 0.9, wd * 0.5, c, c * 1.08, hamp=1.4, rough=0.6)
    sub.capsule(p, p + _d(ang) * L * 0.08, wd * 1.5, wd * 1.3, rgb(84, 60, 44), rgb(96, 70, 48), hamp=1.6, rough=0.8)


def paint_cladonia(cv, rng):
    sub = cell_canvas(CL_SKIN)  # the cushion's surface: branch ends crowded like a cauliflower's, shadow between
    w = CL_SKIN[2] - CL_SKIN[0]
    flat(sub, rgb(112, 116, 94), 0.9, nz(rng, CL_SKIN, 2.0, 2.0), 0.15)
    for k in range(1100):
        cl_floret(sub, rng, rng.uniform(-6, w + 6, 2), rng.uniform(4.5, 7.5), dark=0.74 + 0.26 * k / 1100)
    blit(cv, sub, CL_SKIN)
    for rect in CL_TUFT:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for x in (-13, 0, 13):
            cl_branch(sub, rng, (w / 2 + x * 0.6, h - PAD), x * 0.02 + rng.normal(0, 0.06), (h - 2 * PAD) * 0.27, 3)
        blit(cv, sub, rect)
    sub = cell_canvas(CL_MAT)  # between the cushions: dark litter, pine needles on it, crumbs and low crusts of lichen, a little moss
    w = CL_MAT[2] - CL_MAT[0]
    flat(sub, rgb(58, 48, 37), 0.85, nz(rng, CL_MAT, 2.0, 2.0), 0.25)
    field = fbm(rng, 48, 48, 2.4, 1.0)
    at = lambda p: field[int(p[1] / w * 48) % 48, int(p[0] / w * 48) % 48]
    for _ in range(200):
        p = rng.uniform(-4, w + 4, 2)
        if at(p) < -0.5:
            c = _mix(rgb(58, 84, 36), rgb(100, 120, 50), rng.random())
            for _ in range(5):
                sub.capsule(p, p + _d(rng.uniform(0, 6.28)) * rng.uniform(4, 8), 1.4, 0.6, c * 0.8, c, hamp=1.4, rough=0.7)
    for _ in range(170):
        pine_needles(sub, rng, rng.uniform(-10, w + 10, 2), rng.uniform(0, 6.28), rng.uniform(26, 38), wd=1.0)
    for _ in range(900):
        p = rng.uniform(-4, w + 4, 2)
        if at(p) > -0.15:
            cl_floret(sub, rng, p, rng.uniform(3.6, 6.0), dark=rng.uniform(0.8, 0.98))
    for _ in range(40):
        pine_needles(sub, rng, rng.uniform(-10, w + 10, 2), rng.uniform(0, 6.28), rng.uniform(26, 38), wd=1.0)
    blit(cv, sub, CL_MAT)

    def edge(s, p):
        if rng.random() < 0.75:
            cl_floret(s, rng, p, rng.uniform(3.6, 6.0), dark=rng.uniform(0.8, 1.0))
        else:
            pine_needles(s, rng, p, rng.normal(0, 1.0), rng.uniform(18, 30), wd=1.0)
    paint_fringe(cv, rng, CL_FRINGE, edge, 420)
    sub = cell_canvas(PN_NEEDLE)
    pine_needles(sub, rng, (16.0, 160 - PAD - 1), 0.0, 160 - 2 * PAD - 4, wd=2.6)
    blit(cv, sub, PN_NEEDLE)


def palmate(sub, rng, p, size, lobes, col, vein, wid=0.36, teeth=(0.45, 0.62, 0.78), rough=0.5):
    """A palmate leaf looked down on: lobes (angle, share of `size`) from the stalk's end at p, each with lobes
    of its own towards its end, pointed; a pale vein down each."""
    p = np.asarray(p, float)
    for a, k in lobes:
        L, c = size * k, col()
        for f in teeth:
            for s in (-1, 1):
                sub.leaf(p + _d(a) * L * f, a + s * rng.uniform(0.45, 0.65), L * 0.42 * (1.28 - f), L * 0.15, c * rng.uniform(0.92, 1.0), hamp=1.2, rough=rough, rib=0.0)
        sub.leaf(p, a, L, L * wid, c, hamp=1.8, rough=rough, rib=0.0)
    for a, k in lobes:
        sub.capsule(p, p + _d(a) * size * k * 0.82, 1.1, 0.3, vein, vein, hamp=1.0, rough=rough)


def cr_violet(rng):
    return _mix(rgb(126, 82, 178), rgb(152, 104, 198), rng.random())


def paint_cranesbill(cv, rng):
    stem_skin(cv, rng, HB_STEM, [(0.0, rgb(112, 76, 62)), (0.18, rgb(92, 116, 58)), (1.0, rgb(106, 144, 66))], k=10, amp=0.08, rough=0.55)
    n1 = nz(rng, CR_PETAL, 2.0, 2.0)

    def petal(u, v):  # white at its foot (the flower's pale eye), then violet-purple; darker veins from the foot out
        c = ramp(v, [(0.0, rgb(238, 234, 238)), (0.2, rgb(216, 200, 226)), (0.42, rgb(152, 108, 196)), (1.0, rgb(132, 86, 182))])
        lines = np.abs(np.sin((u - 0.5) * 2 * math.pi * 3.5)) ** 10 * smoothstep(0.1, 0.4, v) * smoothstep(1.0, 0.7, v)
        c = mx(c, rgb(98, 52, 150), 0.5 * lines)
        return c * (1 + 0.03 * n1)[..., None], 1.0 * gauss(u - 0.5, 0.25) - 0.6 * lines, 0.5
    fill(cv, CR_PETAL, petal)
    sub = cell_canvas(CR_CENTRE)  # the eye: greenish white, the anthers a ring of blue-grey dots round the style
    flat(sub, rgb(226, 228, 214), 0.6)
    for k in range(10):
        dot(sub, np.array([24.0, 24.0]) + _d(k * 2 * math.pi / 10) * 11, 2.6, rgb(84, 80, 128), hamp=2.0)
    dot(sub, (24.0, 24.0), 5.0, rgb(170, 190, 120), hamp=2.5)
    dot(sub, (24.0, 24.0), 2.2, rgb(150, 96, 150), hamp=3.0)
    blit(cv, sub, CR_CENTRE)
    sub = cell_canvas(CR_FLOWER)
    c0 = np.array([32.0, 32.0])
    for k in range(5):
        e = _d(0.3 + k * 2 * math.pi / 5)
        sub.capsule(c0 + e * 9, c0 + e * 19, 6.0, 9.0, rgb(160, 120, 200), cr_violet(rng), hamp=0.8, rough=0.5, shade=0.0)
        sub.capsule(c0 + e * 2, c0 + e * 9, 3.0, 6.0, rgb(238, 234, 238), rgb(196, 170, 216), hamp=0.8, rough=0.5, shade=0.0)
    dot(sub, c0, 3.2, rgb(150, 150, 140), hamp=1.5)
    blit(cv, sub, CR_FLOWER)
    for rect in CR_LEAF:  # seven lobes, cut most of the way to the stalk, each lobed and sharp-toothed; fresh green
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        tone = rng.uniform(0.9, 1.05)
        lobes = [(math.radians(a + rng.normal(0, 3)), k * rng.uniform(0.92, 1.0)) for a, k in ((-112, 0.6), (-74, 0.74), (-37, 0.92), (0, 1.0), (37, 0.92), (74, 0.74), (112, 0.6))]
        palmate(sub, rng, (w / 2, h - PAD - LEAF_FY * (h - 2 * PAD)), (1 - LEAF_FY) * (h - 2 * PAD) * 0.97, lobes,
                lambda: _mix(rgb(54, 104, 42), rgb(96, 146, 60), rng.random()) * tone, rgb(140, 176, 96))
        blit(cv, sub, rect)


def paint_globeflower(cv, rng):
    n1 = nz(rng, GF_GLOBE, 2.0, 2.0)

    def globe(u, v):  # the sepals lapped one over the next round it: butter yellow, greener at the foot; each one's edge a faint line
        c = ramp(v, [(0.0, rgb(190, 180, 70)), (0.2, rgb(232, 198, 56)), (0.7, rgb(240, 206, 62)), (1.0, rgb(234, 196, 50))])
        ph = (u * 5 + 0.35 * np.sin(v * math.pi)) % 1.0
        edge = smoothstep(0.86, 0.98, ph)
        return c * (1 - 0.2 * edge + 0.05 * (ph - 0.5) + 0.03 * n1)[..., None], 2.0 * ph - 2.0 * edge, 0.42
    fill(cv, GF_GLOBE, globe)
    fill(cv, GF_SEPAL, lambda u, v: (ramp(v, [(0.0, rgb(206, 186, 62)), (0.3, rgb(236, 202, 58)), (1.0, rgb(244, 212, 72))]) * (1 - 0.1 * np.abs(u - 0.5))[..., None], 1.5 * gauss(u - 0.5, 0.3), 0.42))
    sub = cell_canvas(GF_FLOWER)  # the globe from the side
    c0 = np.array([32.0, 33.0])
    dot(sub, c0, 24.0, rgb(232, 196, 54), hamp=3.0, rough=0.42)
    for a, r in ((-0.9, 15), (0.9, 15), (0.0, 13), (-2.3, 13), (2.3, 13)):
        q = c0 + _d(a) * 9
        sub.capsule(q, q, r, r, rgb(238, 204, 60), rgb(238, 204, 60), hamp=2.0, rough=0.42, shade=0.14)
    blit(cv, sub, GF_FLOWER)
    for rect in GF_LEAF:  # five segments, cut to the stalk, each three-lobed and jagged; dark and a little glossy
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        tone = rng.uniform(0.9, 1.05)
        lobes = [(math.radians(a + rng.normal(0, 4)), k * rng.uniform(0.92, 1.0)) for a, k in ((-104, 0.68), (-52, 0.88), (0, 1.0), (52, 0.88), (104, 0.68))]
        palmate(sub, rng, (w / 2, h - PAD - LEAF_FY * (h - 2 * PAD)), (1 - LEAF_FY) * (h - 2 * PAD) * 0.97, lobes,
                lambda: _mix(rgb(32, 82, 36), rgb(70, 122, 50), rng.random()) * tone, rgb(112, 152, 84), wid=0.3, teeth=(0.36, 0.5, 0.64, 0.8), rough=0.4)
        blit(cv, sub, rect)


def ms_green(rng):
    return _mix(rgb(34, 78, 34), rgb(74, 120, 48), rng.random()) * rng.uniform(0.92, 1.06)


def ms_cream(rng):
    return _mix(rgb(222, 216, 186), rgb(250, 247, 232), rng.random() ** 0.6)


def froth(sub, rng, c, r, n):
    """Meadowsweet's flowers massed: specks of cream, their stamens a haze round them; a few green-cream buds."""
    c = np.asarray(c, float)
    for k in range(n):
        p = c + _d(rng.uniform(0, 6.28)) * r * rng.random() ** 0.7
        if rng.random() < 0.12:
            dot(sub, p, rng.uniform(1.4, 2.0), rgb(196, 200, 148), hamp=2.0, rough=0.7)
            continue
        col = ms_cream(rng) * (0.86 + 0.14 * k / n)
        for a in range(3):
            sub.capsule(p, p + _d(rng.uniform(0, 6.28)) * rng.uniform(2.5, 4.5), 0.7, 0.4, col, col, hamp=1.0, rough=0.85, shade=0.0)
        dot(sub, p, rng.uniform(1.5, 2.3), col, hamp=2.2, rough=0.85)


def paint_meadowsweet(cv, rng):
    stem_skin(cv, rng, MS_STEM, [(0.0, rgb(104, 62, 50)), (0.5, rgb(136, 78, 60)), (1.0, rgb(122, 116, 66))], k=10, amp=0.08, rough=0.6, ridges=5)
    for i, rect in enumerate(MS_LEAFLET):
        h, w = px(rect)
        n2 = fbm(rng, h, w, 2.0, 1.0)

        def leaflet(u, v, n2=n2, w=w, i=i):  # egg-shaped, pointed, doubly saw-toothed; dark, the veins sunk deep to every tooth
            x = np.abs(u - 0.5) * 2
            hw = 0.92 * np.sin(np.pi * np.clip(v, 0, 1) ** 0.78) ** 0.62
            teeth = 0.11 * np.abs(((v * 9) % 1.0) - 0.45) + 0.04 * np.abs(((v * 27) % 1.0) - 0.5)
            alpha = np.clip((hw - teeth - x) * w / 2 + 0.5, 0, 1) * (v > 0.012)
            c = mx(rgb(34, 78, 34), rgb(74, 120, 48), 0.5 + 0.3 * n2 + 0.2 * i)
            rib = gauss(u - 0.5, 0.03)
            veins = np.abs(np.sin((v * 9 - x * 2.4) * math.pi)) ** 8 * (x > 0.05)
            c = c * (1 - 0.16 * veins + 0.05 * x)[..., None]
            c = mx(c, rgb(128, 160, 88), 0.6 * rib)
            return c, -2.0 * rib - 1.2 * veins + 1.0 * (1 - x * x), 0.5, alpha
        fill(cv, rect, leaflet)
    sub = cell_canvas(MS_TERMINAL)  # the end leaflet: three-lobed (five, sometimes), toothed
    w, h = MS_TERMINAL[2] - MS_TERMINAL[0], MS_TERMINAL[3] - MS_TERMINAL[1]
    palmate(sub, rng, (w / 2, h - PAD), (h - 2 * PAD) * 0.96, [(-0.95, 0.56), (-0.5, 0.8), (0.0, 1.0), (0.5, 0.8), (0.95, 0.56)], lambda: ms_green(rng), rgb(124, 156, 86), wid=0.44, teeth=(0.5, 0.68, 0.84))
    blit(cv, sub, MS_TERMINAL)
    sub = cell_canvas(MS_LEAF)  # a whole leaf (the lower levels'): pairs of leaflets up the stalk, tiny ones between, the lobed one at the end
    w, h = MS_LEAF[2] - MS_LEAF[0], MS_LEAF[3] - MS_LEAF[1]
    hh = h - 2 * PAD
    for k in range(4):
        y = h - PAD - hh * (0.2 + 0.15 * k)
        for s in (-1, 1):
            c = ms_green(rng)
            sub.leaf((w / 2, y), s * math.radians(66 - 4 * k), 33 - 2 * abs(k - 2), 21, c, hamp=1.6, rough=0.5, rib=0.2)
            sub.leaf((w / 2, y + hh * 0.07), s * math.radians(80), 9, 7, c * 0.95, hamp=1.2, rough=0.5, rib=0.1)
    palmate(sub, rng, (w / 2, h - PAD - hh * 0.74), hh * 0.25, [(-0.95, 0.7), (0.0, 1.0), (0.95, 0.7)], lambda: ms_green(rng), rgb(124, 156, 86), wid=0.5)
    sub.capsule((w / 2, h - PAD), (w / 2, h - PAD - hh * 0.76), 1.8, 1.0, rgb(126, 80, 60), rgb(118, 124, 70), hamp=1.4, rough=0.6)
    blit(cv, sub, MS_LEAF)
    sub = cell_canvas(MS_FROTH)
    froth(sub, rng, (48.0, 48.0), 41.0, 620)
    blit(cv, sub, MS_FROTH)
    sub = cell_canvas(MS_HEAD)  # a whole head from the side: thin green branches, the froth in tufts, the outer ones the higher
    w, h = MS_HEAD[2] - MS_HEAD[0], MS_HEAD[3] - MS_HEAD[1]
    p = np.array([w / 2, h - PAD])
    tufts = [(np.array([w / 2 + x * (w / 2 - 30), h - PAD - (0.36 + 0.34 * abs(x) + rng.uniform(0.0, 0.2)) * (h - 2 * PAD - 26)]), rng.uniform(17, 25)) for x in np.linspace(-1, 1, 9) + rng.normal(0, 0.05, 9)]
    for c, r in tufts:
        sub.capsule(p, c, 1.2, 0.7, rgb(120, 130, 76), rgb(150, 160, 100), hamp=1.0, rough=0.6)
    for c, r in tufts:
        froth(sub, rng, c, r, int(r * r * 0.42))
    blit(cv, sub, MS_HEAD)


def lf_env(sb):
    """How long a lady fern's pinnae are along its blade (0 = the lowest pair, 1 = the tip), as a share of the
    longest: the blade is widest at its middle and narrows to both ends."""
    sb = np.clip(sb, 0, 1)
    return (0.2 + 0.8 * smoothstep(0.0, 0.5, sb)) * (1 - sb ** 2.4) ** 0.9 / 0.836


def lf_green(rng):
    return _mix(rgb(78, 140, 44), rgb(128, 182, 66), rng.random()) * rng.uniform(0.94, 1.05)


def paint_lf_pinna(cv, rng, rect, nl):
    """A lady fern's pinna unrolled: `nl` pinnules a side, each narrow, pointed and cut into teeth, leaning to the
    pinna's tip, shorter towards it; clear of each other nearly to the costa (it is lace)."""
    h, w = px(rect)
    tone = rng.random((nl + 3, 2)).astype(np.float32)
    n1 = fbm(rng, h, w, 2.0, 2.0)

    def fn(u, v):
        d = np.abs(v - 0.5) * 2
        x = u * nl - 0.45 * d
        k = np.floor(x)
        a = x - k
        dd = d / np.maximum(1 - 0.8 * u ** 1.6, 0.04)  # (0 at the costa, 1 at the pinnule's point)
        hw = 0.42 * np.clip(1 - dd, 0, 1) ** 0.6 * (1 - 0.3 * (0.5 + 0.5 * np.cos(dd * 2 * math.pi * 4.5)))
        lobe = (hw - np.abs(a - 0.5)) * (w / nl) + 0.5
        solid = (0.11 - d) * (h / 2) + 0.5
        alpha = np.clip(np.maximum(lobe, solid), 0, 1) * (u < 0.985) * (u > 0.004)
        t = tone[np.clip(k.astype(int) + 1, 0, nl + 2), (v > 0.5).astype(int)][..., None]
        c = rgb(80, 142, 44) * (1 - t) + rgb(126, 182, 64) * t
        c = c * (0.9 + 0.12 * np.clip(1 - dd, 0, 1) + 0.04 * n1)[..., None]
        costa = gauss(d, 0.06)[..., None] * 0.8
        c = c * (1 - costa) + rgb(166, 198, 100) * costa
        return c, 1.4 * np.clip(1 - np.abs(a - 0.5) / np.maximum(hw, 1e-3), 0, 1) * (d > 0.12) + 1.2 * gauss(d, 0.07), 0.5, alpha
    fill(cv, rect, fn)


LF_PAIRS = 30


def paint_lf_frond(cv, rng, rect):
    """A whole blade for the mid and far levels: pinnae in pairs up the rachis, their lengths by lf_env; each a
    comb of narrow pinnules with air between."""
    sub = cell_canvas(rect)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    cx, yb, hh, hw = w / 2, h - PAD, h - 2 * PAD, w / 2 - PAD
    sp = hh / LF_PAIRS
    for k in range(LF_PAIRS):
        sb = (k + 0.5) / LF_PAIRS
        ln = hw * float(lf_env(sb)) * rng.uniform(0.94, 1.0)
        fwd = math.radians(6 + 34 * sb * sb)
        for s in (-1, 1):
            p, ang = np.array([cx, yb - sb * hh - s * 0.2 * sp]), s * (math.pi / 2 - fwd)
            m = max(3, int(ln / 2.7))
            col = lf_green(rng)
            for i in range(m):
                g = (i + 0.5) / m
                q = p + _d(ang) * g * ln
                for s2 in (-1, 1):
                    sub.leaf(q, ang + s2 * math.radians(62), sp * 0.6 * (1 - 0.8 * g ** 1.6), ln / m * 0.9, col * rng.uniform(0.9, 1.08), hamp=0.8, rough=0.5, rib=0.04)
            sub.capsule(p, p + _d(ang) * ln * 0.95, 0.7, 0.3, rgb(160, 192, 96), rgb(140, 180, 80), hamp=1.0, rough=0.5)
    sub.leaf((cx, yb - 0.955 * hh), 0.0, 0.045 * hh, sp * 0.8, lf_green(rng), hamp=0.8, rough=0.5)
    sub.capsule((cx, yb), (cx, yb - 0.97 * hh), 1.8, 0.5, rgb(150, 172, 84), rgb(136, 172, 74), hamp=1.4, rough=0.5)
    blit(cv, sub, rect)


def paint_ladyfern(cv, rng):
    n1 = nz(rng, LF_STIPE, 2.0, 2.0)

    def stipe(u, v):  # dark and swollen at its foot, then straw-green, green up the rachis
        c = ramp(v, [(0.0, rgb(58, 40, 30)), (0.12, rgb(110, 84, 50)), (0.28, rgb(142, 150, 74)), (1.0, rgb(126, 166, 68))])
        return c * (1 + 0.08 * n1)[..., None], 0.6 * n1, 0.6
    fill(cv, LF_STIPE, stipe)
    x0, y0, x1, y1 = LF_STIPE
    for _ in range(110):  # its scales: dark brown, pointing up, thick at the foot
        fy = rng.random() ** 2.2 * 0.4
        x, y = rng.uniform(x0 + 2, x1 - 2), y1 - 2 - fy * (y1 - y0 - 4)
        cv.capsule((x, y), (x + rng.normal(0, 1.0), y - rng.uniform(4, 9)), rng.uniform(0.9, 1.5), 0.3, _mix(rgb(60, 40, 28), rgb(120, 84, 50), rng.random()), rgb(140, 104, 66), hamp=1.6, rough=0.8)
    paint_lf_pinna(cv, rng, LF_PINNA[0], 15)
    paint_lf_pinna(cv, rng, LF_PINNA[1], 13)
    for rect in LF_FROND:
        paint_lf_frond(cv, rng, rect)


def wr_olive(rng):
    return _mix(rgb(58, 50, 22), rgb(106, 88, 36), rng.random()) * rng.uniform(0.9, 1.08)


def wr_ochre(rng):
    return _mix(rgb(128, 108, 46), rgb(164, 142, 66), rng.random())


def wr_frond(sub, rng, p, ang, ln, wd, depth, dark=1.0):
    """A bladderwrack frond: a flat strap with a midrib, air bladders in pairs either side of it; it forks in
    two, and each half again; the last ends swollen, warty, paler (where it fruits). Wet: it shines."""
    p = np.asarray(p, float)
    q = p + _d(ang) * ln
    c = wr_olive(rng) * dark
    sub.capsule(p, q, wd, wd, c * 0.84, c, hamp=1.0, rough=0.24, shade=0.22)
    sub.capsule(p, q, wd * 0.24, wd * 0.2, c * 1.3, c * 1.3, hamp=2.4, rough=0.26, shade=0.0)
    n = int(ln / (wd * 3.4))
    for i in range(n):
        if rng.random() < 0.75:
            b = p + _d(ang) * ln * (i + 0.6) / n
            for s in (-1, 1):
                dot(sub, b + _d(ang + s * 1.5708) * wd * 0.56, wd * 0.44, c * 1.42, hamp=3.2, rough=0.18)
    if depth == 0:
        o = wr_ochre(rng) * dark
        e = q + _d(ang) * wd * 3.0
        sub.capsule(q, e, wd * 0.95, wd * 1.2, _mix(c, o, 0.6), o, hamp=2.6, rough=0.3, shade=0.2)
        for _ in range(7):
            dot(sub, q + (e - q) * rng.uniform(0.1, 1.0) + rng.normal(0, wd * 0.5, 2), wd * 0.2, o * 0.72, hamp=1.0, rough=0.3)
        return
    for s in (-1, 1):
        wr_frond(sub, rng, q, ang * 0.7 + s * rng.uniform(0.16, 0.3), ln * rng.uniform(0.72, 0.86), wd * 0.94, depth - 1, dark)


def paint_wrack(cv, rng):
    for rect in WR_FROND:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        wr_frond(sub, rng, (w / 2, h - PAD), rng.normal(0, 0.03), 58.0, 4.3, 3)
        blit(cv, sub, rect)
    sub = cell_canvas(WR_MASS)  # weed on weed: straps every way, wet and dark between
    w = WR_MASS[2] - WR_MASS[0]
    flat(sub, rgb(24, 22, 12), 0.25, nz(rng, WR_MASS, 2.0, 2.0), 0.2)
    for k in range(190):
        wr_frond(sub, rng, rng.uniform(-10, w + 10, 2), rng.uniform(0, 6.28), rng.uniform(22, 36), 4.3, 1, dark=0.55 + 0.45 * k / 190)
    blit(cv, sub, WR_MASS)
    h, w = px(W_ROCK)
    n1, n2 = fbm(rng, h, w, 2.2, 1.0), fbm(rng, h, w, 1.6, 5.0)
    s1, s2, s3 = (fbm(rng, h, w, 0.7, 14.0) for _ in range(3))
    n3 = fbm(rng, h, w, 2.6, 2.0)

    def granite(u, v):  # grey, speckled (feldspar pale, quartz glassy grey, mica black); a hairline crack; a few barnacles' white
        c = mx(rgb(124, 123, 120), rgb(170, 168, 162), 0.5 + 0.25 * n1)
        c = mx(c, rgb(206, 202, 194), 0.85 * smoothstep(0.7, 1.2, s1))
        c = mx(c, rgb(104, 104, 104), 0.7 * smoothstep(0.8, 1.3, s2))
        c = mx(c, rgb(38, 36, 36), smoothstep(1.05, 1.45, s3))
        crack = smoothstep(0.03, 0.0, np.abs(n3))
        c = mx(c, rgb(52, 50, 48), 0.6 * crack)
        c = mx(c, rgb(224, 222, 212), 0.9 * smoothstep(1.9, 2.1, n2 + 0.9 * s2))
        return c, 0.5 * n1 + 0.4 * s1 - 0.4 * s3 - 2.0 * crack, 0.7
    fill(cv, W_ROCK, granite)


def build_fjordgeo_textures():
    rng = np.random.default_rng(6623)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_crowberry(cv, rng)
    paint_lingonberry(cv, rng)
    paint_cladonia(cv, rng)
    paint_cranesbill(cv, rng)
    paint_globeflower(cv, rng)
    paint_meadowsweet(cv, rng)
    paint_ladyfern(cv, rng)
    paint_wrack(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: skins over lumps
# ----------------------------------------------------------------------------------------------
def lump_shell(mb, ptfn, cell, N, fs, tile, fit=None):
    """A skin over a lump: ptfn(f, th) from its top (f = 0) down to its foot (1), `N` round; laid on by how far
    over it a point is from its top (its sides are not smeared), mirrored so that it tiles."""
    ths = [2 * math.pi * j / N for j in range(N)]
    P = [[ptfn(f, th) for th in ths] for f in fs]
    run = np.cumsum([[0.0] * N] + [[float(np.linalg.norm(P[i][j] - P[i - 1][j])) for j in range(N)] for i in range(1, len(P))], axis=0)
    UV = [[(run[i][j % N] * math.cos(ths[j % N]) / tile + 7.3, run[i][j % N] * math.sin(ths[j % N]) / tile + 5.1) for j in range(N + 1)] for i in range(len(P))]
    tmp = MeshBuilder()
    surf(tmp, P, UV, hint=UP, wrap=True)
    tiled(mb, tmp, cell, fit=N < 16 if fit is None else fit)


def moved(mb, tmp, off):
    for t, uv, n in zip(tmp.tris, tmp.uvs, tmp.nrm):
        mb.tri([mb.vert(np.array(tmp.verts[i]) + off) for i in t], uv, n)


class Draped(Mound):
    """A mat lying over a rock (a mound of its own, `off` from the mat's middle): as high as itself and the rock."""
    rock, off = None, np.zeros(3)

    def under(self, x, z):
        return self.rock.height(np.asarray(x, float) - self.off[0], np.asarray(z, float) - self.off[2]) if self.rock is not None else 0.0

    def height(self, x, z):
        return Mound.height(self, x, z) + self.under(x, z)

    def pt(self, q, th, lift=0.0, k=1.0):
        x, z = self.xz(q, th)
        return np.array([x, float(Mound.height(self, x, z)) * k + float(self.under(x, z)) + lift, z])


# ----------------------------------------------------------------------------------------------
# crowberry
# ----------------------------------------------------------------------------------------------
def crowberry_skel(seed, R, H, nmain, nsprig, nberry, rock=False):
    rng = np.random.default_rng(seed)
    m = Draped(rng, R, H, nbump=7, lob=0.22, power=0.5, low=0.55)
    if rock:  # a low slab under one side of it, its far edge bare
        az = rng.uniform(0, 6.28)
        m.rock, m.off = Mound(rng, R * 0.8, 0.06, nbump=3, lob=0.14, power=0.2, low=0.82), dirh(az) * R * 0.62
    mains = []
    for k in range(nmain):  # the stems trail out from the middle over the mat
        az = k * 2 * math.pi / nmain + rng.normal(0, 0.2)
        mains.append([m.pt(0.1 + 0.95 * j / 4 * rng.uniform(0.85, 1.0), az + 0.3 * math.sin(j * 1.3 + k), lift=0.006) for j in range(5)])
    sprigs = []
    for i in range(nsprig):
        q, th = 1.03 * math.sqrt((i + 0.5) / nsprig), i * GA + rng.normal(0, 0.15)
        p = m.pt(q, th, k=0.8)
        n, out = m.normal(p), dirh(math.atan2(p[2], p[0]))
        if q < 0.84:  # trailing outwards, its end rising
            d = unit(n * rng.uniform(0.35, 0.9) + out * rng.uniform(0.4, 1.2) * (0.35 + q) + rng.normal(0, 0.28, 3))
        else:  # at the edge: out along the ground
            d = unit(out + UP * rng.uniform(0.0, 0.4) + rng.normal(0, 0.22, 3))
        sprigs.append(dict(p=p + UP * (0.01 if q > 0.84 else 0.0), d=d, L=rng.uniform(0.075, 0.12), var=int(rng.integers(2)), spin=rng.uniform(0, 6.28), bend=rng.uniform(-0.1, 0.14)))
    berries = []
    for i in rng.choice(nsprig * 3 // 4, size=nberry // 2, replace=False) if nberry else []:  # on the older wood below the leafy ends, two or three together
        sp = sprigs[int(i)]
        c = sp["p"] + sp["d"] * sp["L"] * rng.uniform(0.3, 0.62) + UP * 0.006
        for _ in range(2):
            berries.append((c + rng.normal(0, 0.006, 3) + UP * 0.004, rng.uniform(0.0042, 0.0052)))
    return dict(m=m, mains=mains, sprigs=sprigs, berries=berries)


def crowberry(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    if m.rock is not None:
        N, qs = {"": (16, [0.0, 0.5, 0.8, 0.94, 1.0]), "_mid": (10, [0.0, 0.7, 0.94, 1.0]), "_far": (8, [0.0, 0.88, 1.0])}[lod]
        tmp = MeshBuilder()
        m.rock.shell(tmp, W_ROCK if lod == "" else mid_of(W_ROCK, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.4, 0.4), rim=0.99)
        moved(mb, tmp, m.off)
    if lod == "_far":  # the mat and all that trails out of it as one low skin, its foot where the shoots end: on the ground in every corner of its box
        tips = np.array([sp["p"] + sp["d"] * sp["L"] for sp in sk["sprigs"]])
        az, rad = np.arctan2(tips[:, 2], tips[:, 0]), np.hypot(tips[:, 0], tips[:, 2])

        def low(f, th):
            r = f * 0.97 * float(rad[np.abs((az - th + math.pi) % (2 * math.pi) - math.pi) < 0.4].max())
            x, z = r * math.cos(th), r * math.sin(th)
            return np.array([x, float(Mound.height(m, x, z)) * 0.95 + float(m.under(x, z)) + 0.004 if f < 1.0 else 0.0, z])
        lump_shell(mb, low, mid_of(CB_MAT, 0.3), 8, [0.0, 0.55, 1.0], 0.5, fit=True)
    else:
        N, qs = {"": (18, [0.0, 0.25, 0.5, 0.72, 0.9, 1.0]), "_mid": (12, [0.0, 0.45, 0.8, 1.0])}[lod]
        m.shell(mb, CB_MAT if lod == "" else mid_of(CB_MAT, 0.6), N, qs, tile=(0.24, 0.24), k=0.72, rim=0.95)
    if lod != "_far":
        m.fringe(mb, [CB_FRINGE], 18, lod, q0=0.8, reach=(1.03, 1.12))
    if lod == "":
        for pts in sk["mains"]:
            for a, b in zip(pts[:-1], pts[1:]):
                strip(mb, a, b, 0.004, UP, CB_STEM, 0.2, 0.9)
        for c, r in sk["berries"]:
            ball(mb, c, r, CB_BERRY)
    step = {"": 1, "_mid": 4, "_far": len(sk["sprigs"]) // 14}[lod]
    for i, sp in enumerate(sk["sprigs"]):
        if i % step:
            continue
        k = {"": 1.0, "_mid": 1.55, "_far": 2.6}[lod]
        e1, e2 = perp(sp["d"], dirh(sp["spin"]) + UP * 0.01)
        base, L = sp["p"] - sp["d"] * 0.01 * k, sp["L"] * k
        if lod == "_far":  # (from the ground, or the rock, up: the mat under it is a few triangles now)
            base = np.array([base[0], float(m.under(base[0], base[2])) + 0.003, base[2]])
        piece(mb, base, sp["d"], e1, L, L * 0.34, CB_SPRIG[sp["var"]], droop=sp["bend"], rows=3 if lod == "" else 2)
        if lod != "_far":
            piece(mb, base, sp["d"], e2, L, L * 0.34, CB_SPRIG[1 - sp["var"]], droop=0.0, rows=2)
    return mb


# ----------------------------------------------------------------------------------------------
# lingonberry
# ----------------------------------------------------------------------------------------------
def lingon_stem(rng, base, h, lean_az, lean, kind):
    """One upright stem: its leaves alternate all round it, held up and out; at its top, on some, a cluster
    (kind 1: berries, 2: bells) hanging to one side."""
    axis = unit(UP * math.cos(lean) + dirh(lean_az) * math.sin(lean))
    bow = dirh(rng.uniform(0, 6.28)) * h * rng.uniform(0.0, 0.1)
    pts = [base, base + axis * h * 0.5 + bow, base + axis * h]
    e1, e2 = perp(axis, dirh(rng.uniform(0, 6.28)))
    leaves, a0 = [], rng.uniform(0, 6.28)
    n = max(4, int(h / 0.0105))
    for k in range(n):
        f = 0.22 + 0.78 * (k + 0.5) / n
        az = a0 + k * GA + rng.normal(0, 0.2)
        rad = e1 * math.cos(az) + e2 * math.sin(az)
        el = math.radians(rng.uniform(25, 60) + 25 * f * f)
        d = unit(rad * math.cos(el) + axis * math.sin(el))
        nr = unit(axis * math.cos(el) - rad * math.sin(el) + rng.normal(0, 0.15, 3))
        leaves.append(dict(p=base + axis * h * f + bow * (1 - abs(2 * f - 1)), d=d, nr=unit(nr - d * np.dot(nr, d)), L=rng.uniform(0.016, 0.024), var=int(rng.random() < (0.22 if f < 0.5 else 0.07))))
    cluster = []
    if kind:
        side = e1 * math.cos(a0) + e2 * math.sin(a0)
        for k in range(int(rng.integers(3, 7))):
            cluster.append(dict(c=pts[2] + side * rng.uniform(0.004, 0.012) - UP * rng.uniform(0.002, 0.012) + rng.normal(0, 0.004, 3), r=rng.uniform(0.0036, 0.0045),
                                d=unit(side * rng.uniform(0.2, 0.9) - UP + rng.normal(0, 0.25, 3)), spin=rng.uniform(0, 6.28)))
    return dict(pts=pts, axis=axis, h=h, leaves=leaves, cluster=cluster, kind=kind if cluster else 0, spin=rng.uniform(0, 3.14))


def lingon_emit(mb, st, lod, i=0, scale=1.0):
    pts, h, axis = st["pts"], st["h"], st["axis"]
    if lod == "":
        gtube(mb, pts, [0.0017, 0.0014, 0.001], 3, LB_STEM, 0.0, 1.0)
        for lf in st["leaves"]:
            piece(mb, lf["p"], lf["d"], lf["nr"], lf["L"], lf["L"] * 0.6, LB_LEAF[lf["var"]], droop=0.14, rows=2)
        for c in st["cluster"]:
            if st["kind"] == 1:
                ball(mb, c["c"], c["r"], LB_BERRY)
            else:  # a bell: an urn in three sides, open at its mouth, hanging
                q, fd, s = pts[2] + (c["c"] - pts[2]) * 0.5, c["d"], 0.0075
                f1, f2 = perp(fd, axis + UP * 0.01)
                r1, r2 = ring(q + fd * s * 0.5, f1, f2, s * 0.36, 3, c["spin"]), ring(q + fd * s, f1, f2, s * 0.3, 3, c["spin"])
                surf(mb, [[q] * 3, r1, r2], [[cuv(LB_BELL, j / 3, f) for j in range(4)] for f in (0.0, 0.5, 1.0)], wrap=True,
                     N=[[unit(x - q - fd * s * 0.7) for x in r1], [unit(x - q - fd * s * 0.5) for x in r1], [unit(x - q - fd * s * 0.9) for x in r2]])
        return
    cell = LB_SPRAY[st["kind"]]
    e1, e2 = perp(axis, dirh(st["spin"]))
    base = pts[0] - axis * h * 0.02
    if lod == "_mid":
        cross2(mb, base, axis, h * 1.14, h * 0.5, cell, cell, st["spin"], droop=0.05, rows=(3, 2), flip=i % 2 == 1)
    else:
        piece(mb, base, axis, e1, h * 1.14 * scale, h * 0.5 * scale, cell, droop=0.05, rows=2, flip=i % 2 == 1)


def lingonberry_skel(seed, R, H, nstem, kind, share):
    rng = np.random.default_rng(seed)
    on, a0 = fcoef(rng, (2, 3, 5), 0.18), rng.uniform(0, 6.28)
    stems = []
    for i in range(nstem):
        q, az = math.sqrt((i + 0.5) / nstem), a0 + i * GA + rng.normal(0, 0.25)
        base = dirh(az) * R * 0.9 * q * (1 + fsum(on, az))
        h = H * (1.0 - 0.4 * q * q) * rng.uniform(0.6, 1.0)
        stems.append(lingon_stem(rng, base, h, az + rng.normal(0, 0.7), math.radians(4 + 22 * q + rng.uniform(0, 8)), kind if (rng.random() < share and h > 0.55 * H) else 0))
    return dict(stems=stems, R=R, H=H, a0=a0)


def lingonberry(sk, lod):
    mb = MeshBuilder()
    R = sk["R"]
    for i, st in enumerate(sk["stems"]):
        if lod == "_far" and i % 3:
            continue
        lingon_emit(mb, st, lod, i, scale=1.25)
    for k in range(8):  # low inside the patch: more of it, at all slants
        az, tilt = sk["a0"] + k * math.pi / 4 + 0.3 * math.sin(k * 2.7), 0.3 + 0.2 * (1 + math.sin(k * 1.9 + 1.0))
        d = dirh(az) * math.cos(tilt) + UP * math.sin(tilt)
        piece(mb, dirh(az) * R * (0.1 + 0.16 * (k % 3)) + UP * 0.008, d, UP * math.cos(tilt) - dirh(az) * math.sin(tilt), R * 0.5, R * 0.22, LB_SPRAY[0],
              droop=0.2 + 0.1 * (k % 2), rows=3 if lod == "" else 2, flip=k % 3 == 0)
    return mb


# ----------------------------------------------------------------------------------------------
# reindeer lichen
# ----------------------------------------------------------------------------------------------
def cl_pt(dm, f, th, k=1.0):
    """A point on a cushion: from its top (f = 0) round over its widest and in under it to its foot (1), which is
    in the mat."""
    if f >= 1.0:
        return dm["c"] + np.array([math.cos(th), 0.0, math.sin(th)]) * dm["r"] * 0.84 * k - UP * 0.012
    phi = f * 1.8
    r = dm["r"] * k * (1 + fsum(dm["on"], th) + 0.07 * math.cos(4 * th + 5 * phi + dm["ph"]))
    return dm["c"] + np.array([r * math.sin(phi) * math.cos(th), dm["h"] * k * (0.3 + 0.7 * math.cos(phi)), r * math.sin(phi) * math.sin(th)])


def cladonia_skel(seed, R, ndome, nsub, ntuft, nfree, nsprig, nneedle, rdome=(0.05, 0.1)):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, 0.03, nbump=5, lob=0.2, power=0.5, low=0.6)
    domes = []
    for r in sorted(rng.uniform(*rdome, ndome), reverse=True):  # 10 to 20 cm across; crowded, one against the next
        for _ in range(300):
            c = m.pt(0.82 * math.sqrt(rng.random()), rng.uniform(0, 6.28))
            if all(np.hypot(c[0] - o["c"][0], c[2] - o["c"][2]) > (r + o["r"]) * 0.8 for o in domes):
                dm = dict(c=c, r=r, h=r * rng.uniform(0.8, 1.08), on=fcoef(rng, (2, 3, 5), 0.12), ph=rng.uniform(0, 6.28))
                dm["subs"] = [dict(f=rng.uniform(0.12, 0.72), th=k * 2 * math.pi / nsub + rng.normal(0, 0.4), r=r * rng.uniform(0.3, 0.46), spin=rng.uniform(0, 6.28), k=rng.uniform(0.5, 0.9)) for k in range(nsub)]
                dm["tufts"] = [dict(th=k * 2 * math.pi / ntuft + rng.normal(0, 0.25), f=rng.uniform(0.62, 0.9), L=r * rng.uniform(0.42, 0.7), spin=rng.uniform(0, 6.28), var=int(rng.integers(2)),
                                    lean=rng.normal(0, 0.25, 3)) for k in range(ntuft)]
                domes.append(dm)
                break
    clear = lambda p, k: all(np.hypot(p[0] - o["c"][0], p[2] - o["c"][2]) > o["r"] * k for o in domes)
    free, sprigs, needles = [], [], []
    while len(free) < nfree:  # loose tufts on the mat between them
        p = m.pt(0.95 * math.sqrt(rng.random()), rng.uniform(0, 6.28))
        if clear(p, 0.9):
            free.append(dict(p=p, d=unit(UP + rng.normal(0, 0.3, 3)), L=rng.uniform(0.03, 0.05), spin=rng.uniform(0, 6.28), var=int(rng.integers(2))))
    while len(sprigs) < nsprig:
        p = m.pt(0.8 * math.sqrt(rng.random()), rng.uniform(0, 6.28))
        if clear(p, 1.05):
            sprigs.append(lingon_stem(rng, p - UP * 0.004, rng.uniform(0.07, 0.12), rng.uniform(0, 6.28), math.radians(rng.uniform(3, 20)), 0))
    while len(needles) < nneedle:
        p = m.pt(0.95 * math.sqrt(rng.random()), rng.uniform(0, 6.28))
        if clear(p, 1.0):
            needles.append(dict(p=p + UP * rng.uniform(0.004, 0.009), d=unit(dirh(rng.uniform(0, 6.28)) + UP * rng.uniform(-0.05, 0.25)), L=rng.uniform(0.04, 0.055), tilt=rng.normal(0, 0.3)))
    return dict(m=m, domes=domes, free=free, sprigs=sprigs, needles=needles)


def cladonia(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (16, [0.0, 0.35, 0.62, 0.82, 0.95]), "_mid": (10, [0.0, 0.5, 0.95]), "_far": (6, [0.0, 0.95])}[lod]
    m.shell(mb, CL_MAT if lod == "" else mid_of(CL_MAT, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.3, 0.3))
    if lod != "_far":
        m.fringe(mb, [CL_FRINGE], 16, lod, q0=0.8, reach=(1.03, 1.12))
    N, fs = {"": (10, [0.0, 0.25, 0.5, 0.75, 1.0]), "_mid": (6, [0.0, 0.42, 0.78, 1.0]), "_far": (4, [0.0, 0.6, 1.0])}[lod]
    cell = CL_SKIN if lod == "" else mid_of(CL_SKIN, 0.6 if lod == "_mid" else 0.3)
    for i, dm in enumerate(sk["domes"]):
        if lod == "_far" and i >= 5:  # (the biggest)
            continue
        k = 1.0 if lod != "_far" else 1.2
        lump_shell(mb, lambda f, th, dm=dm, k=k: cl_pt(dm, f, th, k), cell, N, fs, 0.16 if lod == "" else 0.32, fit=lod != "")
        if lod == "_far":
            continue
        ctr = dm["c"] + UP * dm["h"] * 0.3
        for j, sb in enumerate(dm["subs"]):  # heads on the head: the cauliflower
            if lod == "_mid" and (i + j) % 4:
                continue
            p = cl_pt(dm, sb["f"], sb["th"])
            n = unit(p - ctr)
            r = sb["r"] * (1.0 if lod == "" else 1.25)
            disc(mb, p - n * r * 0.45, n, r, mid_of(CL_SKIN, 0.42, 0.25 + 0.5 * ((j * 0.618 + i * 0.37) % 1.0)), 6 if lod == "" else 4, dome=r * (0.45 + sb["k"]), a0=sb["spin"], hint=dirh(sb["spin"]), uvr=0.46)
        for j, tf in enumerate(dm["tufts"]):  # branch ends standing out of it, low on its sides: its edge is not a line
            if lod == "_mid" and (i + j) % 6:
                continue
            p = cl_pt(dm, tf["f"], tf["th"])
            d = unit(unit(p - ctr) + UP * 0.6 + tf["lean"])
            L = tf["L"] * (1.0 if lod == "" else 1.4)
            if lod == "":
                cross2(mb, p - d * L * 0.3, d, L, L * 0.66, CL_TUFT[tf["var"]], CL_TUFT[1 - tf["var"]], tf["spin"], droop=0.1, rows=(2, 2))
            else:
                e1, _ = perp(d, dirh(tf["spin"]) + UP * 0.013)
                piece(mb, p - d * L * 0.3, d, e1, L, L * 0.66, CL_TUFT[tf["var"]], droop=0.1, rows=2)
    if lod == "_far":
        return mb
    for i, tf in enumerate(sk["free"]):
        if lod == "_mid" and i % 3:
            continue
        if lod == "":
            cross2(mb, tf["p"] - UP * 0.004, tf["d"], tf["L"], tf["L"] * 0.66, CL_TUFT[tf["var"]], CL_TUFT[1 - tf["var"]], tf["spin"], droop=0.1, rows=(2, 2))
        else:
            e1, _ = perp(tf["d"], dirh(tf["spin"]) + UP * 0.013)
            piece(mb, tf["p"] - UP * 0.004, tf["d"], e1, tf["L"] * 1.5, tf["L"], CL_TUFT[tf["var"]], droop=0.1, rows=2)
    for i, st in enumerate(sk["sprigs"]):
        lingon_emit(mb, st, lod, i)
    for i, nd in enumerate(sk["needles"]):
        if lod == "_mid" and i % 4:
            continue
        d = nd["d"]
        nr = unit(UP - d * np.dot(UP, d) + np.cross(d, UP) * nd["tilt"])
        k = 1.0 if lod == "" else 1.6
        piece(mb, nd["p"], d, nr, nd["L"] * k, nd["L"] * 0.2 * k, PN_NEEDLE, droop=0.05, rows=2)
    return mb


# ----------------------------------------------------------------------------------------------
# wood cranesbill, globeflower
# ----------------------------------------------------------------------------------------------
def herb_skel(seed, H, nbasal, nstem, kind, S=(0.085, 0.12)):
    """A clump: leaves on long stalks from the foot, each blade held out nearly flat at its stalk's end; stems
    with a smaller leaf or two, and the flowers: kind 0 (cranesbill) forking at the top, a pair of flowers to each
    fork; kind 1 (globeflower) one globe at the top, a second on a side branch of some."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    leaves, stems, branches, flowers = [], [], [], []

    def leaf(base, az, ls, e0, size):
        out = dirh(az)
        end = base + out * ls * rng.uniform(0.55, 0.8) + UP * ls * rng.uniform(0.45, 0.72)
        ctl = [base, base + (out * math.cos(e0) + UP * math.sin(e0)) * ls * 0.45, end - out * ls * 0.25 + UP * ls * rng.uniform(0.0, 0.1), end]
        nr = unit(UP + out * rng.uniform(0.15, 0.75) + rng.normal(0, 0.2, 3))
        d = out + np.cross(UP, out) * rng.normal(0, 0.3)
        leaves.append(dict(ctl=ctl, d=unit(d - nr * np.dot(d, nr)), nr=nr, S=size, var=int(rng.integers(2)), cup=rng.uniform(0.06, 0.18)))

    for i in range(nbasal):
        az = a0 + i * GA + rng.normal(0, 0.2)
        ls = H * (rng.uniform(0.3, 0.64) if kind == 0 else rng.uniform(0.2, 0.46))
        leaf(dirh(az) * 0.02 + UP * 0.004, az, ls, math.radians(rng.uniform(55, 80)), rng.uniform(*S))
    for i in range(nstem):
        az0 = a0 + 1.0 + i * 2 * math.pi / nstem + rng.normal(0, 0.3)
        lean = math.radians(rng.uniform(3, 9) if i == 0 else rng.uniform(6, 17))
        axis = unit(UP * math.cos(lean) + dirh(az0) * math.sin(lean))
        h = H * ((0.86 if kind == 0 else 0.96) if i == 0 else rng.uniform(0.62, 0.86 if kind == 0 else 0.94))
        fr, zig = [0.0, 0.36, 0.68, 1.0], rng.uniform(0, 6.28)
        pts = [dirh(az0) * 0.022 * (i > 0) + axis * h * f + dirh(zig + j * 2.5) * 0.01 * (0 < j < 3) for j, f in enumerate(fr)]
        stems.append(dict(pts=pts, radii=[0.0036, 0.003, 0.0025, 0.002]))
        for j in (1, 2):
            leaf(pts[j], zig + j * 2.5 + rng.normal(0, 0.4), rng.uniform(0.035, 0.07), math.radians(rng.uniform(20, 45)), rng.uniform(*S) * (0.82 - 0.14 * j))
        if kind == 0:
            for b in range(int(rng.integers(2, 4))):
                bz, el, bl = zig + b * 2.2 + rng.normal(0, 0.3), math.radians(rng.uniform(48, 74)), h * rng.uniform(0.1, 0.2)
                tip = pts[-1] + (dirh(bz) * math.cos(el) + UP * math.sin(el)) * bl
                branches.append((pts[-1], tip))
                for f in range(2):
                    fz = bz + (f - 0.5) * rng.uniform(1.5, 2.6)
                    c = tip + unit(dirh(fz) * 0.7 + UP * 0.8) * rng.uniform(0.018, 0.036)
                    flowers.append(dict(b=tip, c=c, n=unit(UP * rng.uniform(0.45, 1.0) + dirh(fz) * rng.uniform(0.3, 0.9) + rng.normal(0, 0.12, 3)), r=rng.uniform(0.0135, 0.0165), spin=rng.uniform(0, 6.28),
                                        cup=rng.uniform(0.08, 0.3)))
        else:
            r = rng.uniform(0.0165, 0.02)
            ax = unit(axis + UP * 0.6 + rng.normal(0, 0.1, 3))
            flowers.append(dict(b=pts[-1], c=pts[-1] + ax * r * 0.78, n=ax, r=r, spin=rng.uniform(0, 6.28)))
            if rng.random() < 0.5:
                bz = zig + rng.uniform(0, 6.28)
                tip = pts[2] + unit(dirh(bz) * 0.42 + UP) * h * rng.uniform(0.16, 0.26)
                branches.append((pts[2], tip))
                r = rng.uniform(0.014, 0.017)
                ax = unit(tip - pts[2] + UP * 0.03)
                flowers.append(dict(b=tip, c=tip + ax * r * 0.78, n=ax, r=r, spin=rng.uniform(0, 6.28)))
    return dict(leaves=leaves, stems=stems, branches=branches, flowers=flowers, kind=kind)


def pad(mb, lf, cells, lod, k=1.0):
    """A palmate leaf's blade: its cell on a shallow dish, the stalk's end at (0.5, LEAF_FY) of it."""
    c, d, S = lf["ctl"][3], lf["d"], lf["S"] * k
    side = unit(np.cross(d, lf["nr"]))
    nr = np.cross(side, d)
    fys, fxs = ((0.0, 0.34, 0.67, 1.0), (0.0, 0.5, 1.0)) if lod == "" else ((0.0, 1.0), (0.0, 1.0))
    P, UV, N = [], [], []
    for fy in fys:
        row, uv, nn = [], [], []
        for fx in fxs:
            x, y = fx - 0.5, fy - LEAF_FY
            lift = lf["cup"] * (4 * x * x + 1.6 * y * y) - 0.1 * max(y, 0.0) ** 2
            row.append(c + side * x * S + d * y * S + nr * lift * S)
            uv.append(cuv(cells[lf["var"]], fx, fy))
            nn.append(unit(nr - side * lf["cup"] * 8 * x - d * lf["cup"] * 3.2 * y))
        P.append(row)
        UV.append(uv)
        N.append(nn)
    surf(mb, P, UV, N=N)


def geranium(mb, fl):
    """A cranesbill flower: five broad petals, flat or a little dished, white at their feet; the pale eye."""
    c, n, r = fl["c"], fl["n"], fl["r"]
    e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.013)
    uv = lambda fx, fy: cuv(CR_PETAL, fx, fy)
    for k in range(5):
        a = k * 2 * math.pi / 5
        e, sd = e1 * math.cos(a) + e2 * math.sin(a), e2 * math.cos(a) - e1 * math.sin(a)
        b, lift = c + e * r * 0.1, n * r * fl["cup"]
        Lp, Tp, Rp = c + e * r * 0.74 - sd * r * 0.42 + lift * 0.55, c + e * r + lift, c + e * r * 0.74 + sd * r * 0.42 + lift * 0.55
        nn = unit(n - e * 0.25)
        tri3(mb, [b, Lp, Tp], [uv(0.5, 0.0), uv(0.0, 0.74), uv(0.5, 1.0)], [nn, unit(nn - sd * 0.3), nn])
        tri3(mb, [b, Tp, Rp], [uv(0.5, 0.0), uv(0.5, 1.0), uv(1.0, 0.74)], [nn, nn, unit(nn + sd * 0.3)])
    disc(mb, c + n * 0.0006, n, r * 0.2, CR_CENTRE, 5, dome=r * 0.12, hint=e1, uvr=0.46)


def globe(mb, fl):
    """A globeflower: the sepals closed over into a ball, a dimple at its top; three of the outer ones standing off."""
    c, ax, r = fl["c"], fl["n"], fl["r"]
    e1, e2 = perp(ax, dirh(fl["spin"]) + UP * 0.013)
    lv = ((-0.78, 0.0), (-0.38, 0.84), (0.2, 1.0), (0.7, 0.62), (0.86, 0.0))
    P = [[c + ax * r * y] * 6 if w == 0.0 else ring(c + ax * r * y, e1, e2, r * w, 6, 0.3 * i) for i, (y, w) in enumerate(lv)]
    N = [[(-ax if i == 0 else ax)] * 6 if w == 0.0 else [unit(p - c) for p in P[i]] for i, (y, w) in enumerate(lv)]
    surf(mb, P, [[cuv(GF_GLOBE, j / 6, f) for j in range(7)] for f in (0.0, 0.25, 0.55, 0.85, 1.0)], wrap=True, N=N)
    for k in range(3):
        a = fl["spin"] + k * 2.1 + 0.5
        e = e1 * math.cos(a) + e2 * math.sin(a)
        d = unit(e * 0.8 + ax * 0.62)
        leaf4(mb, c - ax * r * 0.7 + e * r * 0.15, d, unit(e * 0.62 - ax * 0.8) * -1.0, r * 1.5, r * 1.0, GF_SEPAL, bend=0.3, cup=-0.3)


def herb(sk, lod):
    mb = MeshBuilder()
    kind = sk["kind"]
    cells = CR_LEAF if kind == 0 else GF_LEAF
    stem = HB_STEM if lod == "" else mid_of(HB_STEM, 0.5, 0.6)
    for i, st in enumerate(sk["stems"]):
        if lod == "":
            gtube(mb, st["pts"], st["radii"], 4, HB_STEM, 0.0, 1.0)
        elif lod == "_mid" or i % 2 == 0:
            for a, b in ((0, 2), (2, 3)) if lod == "_mid" else ((0, 3),):
                strip(mb, st["pts"][a], st["pts"][b], 0.007 if lod == "_mid" else 0.011, dirh(i * 1.3), stem)
    for i, (a, b) in enumerate(sk["branches"]):
        if lod == "":
            gtube(mb, [a, b], [0.002, 0.0015], 3, HB_STEM, 0.5, 1.0)
        elif lod == "_mid":
            strip(mb, a, b, 0.005, dirh(i * 1.3), stem)
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far" and i % 3:
            continue
        if lod == "":
            pts, _ = cubic(lf["ctl"], [0.0, 0.5, 1.0])
            gtube(mb, pts, [0.0022, 0.0018, 0.0014], 3, HB_STEM, 0.1, 0.9)
        elif lod == "_mid":
            strip(mb, lf["ctl"][0], lf["ctl"][3], 0.005, lf["nr"], stem)
        pad(mb, lf, cells, lod, k={"": 1.0, "_mid": 1.08, "_far": 1.45}[lod])
    for i, fl in enumerate(sk["flowers"]):
        c, n, r = fl["c"], fl["n"], fl["r"]
        if lod == "":
            if kind == 0:
                e1, _ = perp(unit(c - fl["b"]), dirh(fl["spin"]))
                strip(mb, fl["b"], c, 0.002, e1, HB_STEM, 0.6, 1.0)
                geranium(mb, fl)
            else:
                globe(mb, fl)
            continue
        if kind == 0:  # the whole flower looked down on
            if lod == "_far" and i % 3:
                continue
            k = 1.2 if lod == "_mid" else 1.9
            e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.013)
            cell = CR_FLOWER if lod == "_mid" else mid_of(CR_FLOWER, 0.85)
            surf(mb, [[c - (e1 + e2) * r * k, c + (e1 - e2) * r * k], [c - (e1 - e2) * r * k, c + (e1 + e2) * r * k]], [[cuv(cell, 0, 0), cuv(cell, 1, 0)], [cuv(cell, 0, 1), cuv(cell, 1, 1)]],
                 N=[[n, n], [n, n]])
        elif lod == "_mid":  # the globe a ball still
            spindle(mb, c - n * r * 0.85, c + n * r * 0.9, r * 1.02, 4, mid_of(GF_GLOBE, 0.7), fat=0.5)
        else:  # its picture from the side, standing
            e1 = dirh(fl["spin"])
            k = 1.3
            cell = mid_of(GF_FLOWER, 0.9)
            surf(mb, [[c - e1 * r * k - UP * r * k, c + e1 * r * k - UP * r * k], [c - e1 * r * k + UP * r * k, c + e1 * r * k + UP * r * k]], [[cuv(cell, 0, 0), cuv(cell, 1, 0)], [cuv(cell, 0, 1), cuv(cell, 1, 1)]],
                 N=[[unit(UP + np.cross(e1, UP) * 0.5)] * 2] * 2)
    return mb


# ----------------------------------------------------------------------------------------------
# meadowsweet
# ----------------------------------------------------------------------------------------------
def meadowsweet_skel(seed, H, nstem):
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems, leaves, heads, branches = [], [], [], []

    def leaf(base, az, L, e0):
        out = dirh(az)
        end = base + out * L * rng.uniform(0.74, 0.88) + UP * L * rng.uniform(0.02, 0.34)
        ctl = [base, base + (out * math.cos(e0) + UP * math.sin(e0)) * L * 0.4, end - out * L * 0.3 + UP * L * 0.09, end]
        if min(c[1] for c in ctl) < 0.03:
            ctl = [c + UP * (0.03 - min(c[1], 0.03)) * (i > 0) for i, c in enumerate(ctl)]
        leaves.append(dict(ctl=ctl, out=out, L=L, roll=rng.normal(0, 0.25), var=int(rng.integers(2)), dr=rng.uniform(0.08, 0.25, 8)))

    def head(c, ax, size):
        n = max(5, int(round(11 * size)))
        tufts = []
        for k in range(n):  # the side branches overtop the middle
            r, a = math.sqrt((k + 0.5) / n), k * GA + rng.normal(0, 0.2)
            rad = perp(ax, dirh(a))[0]
            tufts.append(dict(p=c + ax * (0.03 + 0.085 * r * rng.uniform(0.7, 1.2)) * size + rad * 0.075 * size * r, n=unit(ax + rad * 0.55 * r), r=rng.uniform(0.022, 0.031) * size ** 0.5, spin=rng.uniform(0, 6.28)))
        heads.append(dict(c=c, ax=ax, size=size, tufts=tufts, spin=rng.uniform(0, 3.14)))

    for i in range(nstem):
        az0 = a0 + i * 2 * math.pi / nstem + rng.normal(0, 0.3)
        base = dirh(az0) * 0.035 * (i > 0)
        lean = math.radians(rng.uniform(2, 7) if i == 0 else rng.uniform(5, 13))
        axis = unit(UP * math.cos(lean) + dirh(az0) * math.sin(lean))
        h = H * (0.9 if i == 0 else rng.uniform(0.66, 0.86))
        fr, zig = [0.0, 0.2, 0.4, 0.58, 0.76, 1.0], rng.uniform(0, 6.28)
        pts = [base + axis * h * f + dirh(zig + j * 2.4) * 0.012 * (0 < j < 5) for j, f in enumerate(fr)]
        stems.append(dict(pts=pts, radii=[0.0056 * (1 - 0.6 * f) for f in fr]))
        for j in range(1, 5):
            leaf(pts[j], zig + j * 2.4 + rng.normal(0, 0.3), rng.uniform(0.2, 0.3) * (1.12 - 0.13 * j), math.radians(rng.uniform(30, 50)))
        for j in range(2):
            leaf(base + dirh(az0 + j * 2.2) * 0.012, az0 + rng.uniform(-1.2, 1.2) + j * 2.6, rng.uniform(0.28, 0.38), math.radians(rng.uniform(50, 68)))
        head(pts[-1], unit(axis + UP * 0.5), 1.0)
        for j in (4, 3):
            if rng.random() < (0.8 if j == 4 else 0.45):
                bz, el = zig + j * 2.4 + 1.2 + rng.normal(0, 0.3), math.radians(rng.uniform(54, 70))
                tip = pts[j] + (dirh(bz) * math.cos(el) + UP * math.sin(el)) * h * rng.uniform(0.12, 0.2)
                branches.append((pts[j], tip))
                head(tip, unit(tip - pts[j] + UP * 0.1), rng.uniform(0.55, 0.75))
    return dict(stems=stems, leaves=leaves, heads=heads, branches=branches)


def ms_leaf(mb, lf, lod):
    """A pinnate leaf: the stalk; four pairs of leaflets held out flat, a bent cut-out each; the lobed one at its
    end. The lower levels': the whole leaf on one bent surface."""
    L = lf["L"]
    if lod != "":
        (p0, p1), (t0, t1) = cubic(lf["ctl"], [0.0, 0.6])
        s, nr = _rolled(t1, lf["out"], lf["roll"])
        d = unit(lf["ctl"][3] - p0)
        k = 1.0 if lod == "_mid" else 1.3
        piece(mb, p0, d, unit(nr - d * np.dot(nr, d)), float(np.linalg.norm(lf["ctl"][3] - p0)) * 1.04, L * 0.32 * k, MS_LEAF, droop=0.1, rows=3 if lod == "_mid" else 2)
        return
    fs = [0.0, 0.3, 0.48, 0.64, 0.8]
    pts, tan = cubic(lf["ctl"], fs)
    for i in range(len(fs)):
        s, nr = _rolled(tan[i], lf["out"], lf["roll"] * fs[i])
        if i + 1 < len(fs):
            strip(mb, pts[i], pts[i + 1], 0.0034 - 0.0004 * i, nr, MS_STEM, 0.3, 0.95)
        if i == 0:
            continue
        ln = L * 0.27 * (1.0 - 0.16 * abs(i - 2.5))
        for si, sg in enumerate((-1, 1)):
            ang = math.radians(68 - 6 * i)
            d = unit(tan[i] * math.cos(ang) + s * sg * math.sin(ang) + nr * 0.1)
            piece(mb, pts[i] + tan[i] * 0.004 * sg, d, unit(nr - d * np.dot(nr, d)), ln, ln * 0.62, MS_LEAFLET[(lf["var"] + i + si) % 2], droop=lf["dr"][2 * i - 2 + si], rows=3, flip=sg < 0)
    s, nr = _rolled(tan[-1], lf["out"], lf["roll"])
    piece(mb, pts[-1], tan[-1], nr, L * 0.3, L * 0.3, MS_TERMINAL, droop=0.2, rows=3)


def meadowsweet(sk, lod):
    mb = MeshBuilder()
    stem = MS_STEM if lod == "" else mid_of(MS_STEM, 0.5, 0.6)
    for i, st in enumerate(sk["stems"]):
        if lod == "":
            gtube(mb, st["pts"], st["radii"], 4, MS_STEM, 0.0, 1.0)
        elif lod == "_mid":
            gtube(mb, st["pts"][::2] + [st["pts"][-1]], [r * 1.3 for r in st["radii"][::2] + [st["radii"][-1]]], 3, stem, 0.0, 1.0)
        else:
            strip(mb, st["pts"][0], st["pts"][-1], 0.012, dirh(i * 1.3), stem)
    for i, (a, b) in enumerate(sk["branches"]):
        if lod == "":
            gtube(mb, [a, 0.5 * (a + b) + UP * 0.006, b], [0.0028, 0.0024, 0.002], 3, MS_STEM, 0.5, 1.0)
        elif lod == "_mid":
            strip(mb, a, b, 0.007, dirh(i * 1.3), stem)
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far" and i % 3:
            continue
        ms_leaf(mb, lf, lod)
    for i, hd in enumerate(sk["heads"]):
        c, ax, size = hd["c"], hd["ax"], hd["size"]
        if lod == "":
            for j, tf in enumerate(hd["tufts"]):  # each tuft of froth a shallow dome, and a sheet standing through it (it is as deep as wide)
                e1, e2 = perp(tf["n"], dirh(tf["spin"]) + UP * 0.013)
                strip(mb, c, tf["p"] - tf["n"] * tf["r"] * 0.3, 0.0018, e1, mid_of(MS_STEM, 0.5, 0.85))
                disc(mb, tf["p"], tf["n"], tf["r"], MS_FROTH, 6, dome=tf["r"] * 0.5, a0=tf["spin"], hint=e1, uvr=0.46)
                piece(mb, tf["p"] - tf["n"] * tf["r"] * 0.75, tf["n"], e1, tf["r"] * 1.6, tf["r"] * 1.9, MS_FROTH, droop=0.0, rows=2)
            continue
        e1, e2 = perp(ax, dirh(hd["spin"]) + UP * 0.013)
        k = 1.0 if lod == "_mid" else 1.15
        piece(mb, c, ax, e1, 0.155 * size * k, 0.19 * size * k, MS_HEAD, droop=0.0, rows=2)
        if lod == "_mid":
            piece(mb, c, ax, e2, 0.155 * size, 0.19 * size, MS_HEAD, droop=0.0, rows=2)
        if lod == "_mid" or size > 0.9:
            disc(mb, c + ax * 0.09 * size, ax, 0.09 * size * k, MS_FROTH, 5 if lod == "_mid" else 4, dome=0.035 * size, a0=hd["spin"], hint=e1, uvr=0.46)
    return mb


# ----------------------------------------------------------------------------------------------
# lady fern
# ----------------------------------------------------------------------------------------------
LF_BARE = 0.2  # the bare stalk's share of a frond's length


def ladyfern_skel(seed, H, nfrond, npair):
    rng = np.random.default_rng(seed)
    k = H / 0.9
    a0 = rng.uniform(0, 6.28)
    fronds = []
    for i in range(nfrond):  # a shuttlecock: all from one crown, up and out, their ends arching over
        az = a0 + i * 2 * math.pi / nfrond + rng.normal(0, 0.2)
        out = dirh(az)
        L = H * 1.3 * (1.0 if i == 0 else rng.uniform(0.76, 1.0))
        e0 = math.radians(rng.uniform(62, 76))
        base = out * 0.03 * k + UP * 0.03 * k
        end = base + out * L * rng.uniform(0.46, 0.6) + UP * L * rng.uniform(0.6, 0.72)
        tip = unit(out * 1.0 - UP * rng.uniform(0.25, 0.9))
        ctl = [base, base + (out * math.cos(e0) + UP * math.sin(e0)) * L * 0.45, end - tip * L * 0.3, end]
        fronds.append(dict(ctl=ctl, out=out, L=L, hw=L * rng.uniform(0.115, 0.135), roll=rng.normal(0, 0.22), np=npair,
                           jit=rng.uniform(0.9, 1.05, (npair, 2)), dr=rng.uniform(0.12, 0.34, (npair, 2)), var=int(rng.integers(2))))
    return dict(fronds=fronds, k=k)


def ladyfern(sk, lod):
    mb = MeshBuilder()
    k = sk["k"]
    if lod != "_far":  # the crown: a dark scaly stump the fronds stand in
        e1, e2 = np.array([1.0, 0, 0]), np.array([0, 0, 1.0])
        sides = 6 if lod == "" else 3
        P = [ring(np.zeros(3), e1, e2, 0.05 * k, sides), ring(UP * 0.045 * k, e1, e2, 0.04 * k, sides), [UP * 0.07 * k] * sides]
        cell = LF_STIPE if lod == "" else mid_of(LF_STIPE, 0.5, 0.12)
        surf(mb, P, [[cuv(cell, j / sides, f) for j in range(sides + 1)] for f in (0.0, 0.1, 0.2)],
             hint=[[p * [1, 0, 1] for p in P[0]], [p * [1, 0, 1] + UP * 0.02 for p in P[1]], [UP] * sides], wrap=True)
    for fi, fr in enumerate(sk["fronds"]):
        L, hw = fr["L"], fr["hw"]
        sat = lambda sb: LF_BARE + (1 - LF_BARE) * sb  # where along the frond a share of its blade is
        frame = lambda t, tn: [v for v in _rolled(tn, fr["out"], fr["roll"] * t)]
        if lod == "":
            ts = np.linspace(0, 1, 9) ** 0.9
            pts, tan = cubic(fr["ctl"], ts)
            gtube(mb, pts, [0.004 * k ** 0.5 * (1 - 0.8 * t) + 0.0005 for t in ts], 3, LF_STIPE, 0.0, 1.0, close=True)
            n = fr["np"]
            sp = (1 - LF_BARE) * L / n * 0.93
            for j in range(n):
                sb = (j + 0.5) / n * 0.95
                env = float(lf_env(sb))
                for si, sg in enumerate((-1, 1)):
                    (p,), (t,) = cubic(fr["ctl"], [sat(sb + sg * 0.012)])
                    s, nr = frame(sat(sb), t)
                    fwd = math.radians(6 + 34 * sb * sb)
                    d = unit(s * sg * math.cos(fwd) + t * math.sin(fwd) + nr * 0.1)
                    ln = hw * env * fr["jit"][j, si]
                    wb = sp * 1.2 * (0.7 + 0.3 * env)
                    dr = fr["dr"][j, si]
                    nn = unit(nr - d * np.dot(nr, d))
                    qs = (-1, 0, 1) if env > 0.86 else (-1, 1)  # (the long ones keeled; the short ones flat)
                    P = [[p + d * ln * f - nn * dr * ln * f * f + t * q * wb * 0.5 * wf - nn * abs(q) * wb * 0.1 * wf for q in qs]
                         for f, wf in ((0.0, 1.0), (0.5, 0.78), (1.0, 0.0))]
                    cell = LF_PINNA[(fr["var"] + j) % 2]
                    fa = [0.5 + 0.5 * q * sg for q in qs]
                    surf(mb, P, [[cuv(cell, f, a) for a in fa] for f in (0.0, 0.5, 1.0)], hint=nn)
            (p,), (t,) = cubic(fr["ctl"], [sat(0.95)])
            s, nr = frame(1.0, t)
            ln = (1 - sat(0.95)) * L * 1.05
            P = [[p + t * ln * f + s * q * sp * 1.1 * wf - nr * 0.1 * ln * f * f for q in (-1, 0, 1)] for f, wf in ((0.0, 1.0), (0.5, 0.7), (1.0, 0.0))]
            surf(mb, P, [[cuv(LF_PINNA[fr["var"]], f, a) for a in (0.0, 0.5, 1.0)] for f in (0.0, 0.5, 1.0)], hint=nr)
            continue
        # the mid and far levels: the blade as one surface cut out by a whole frond's picture, a shallow V along
        # its rachis; no wider than the picture is at each row
        cell = LF_FROND[fr["var"]]
        if lod == "_mid":
            pts, tan = cubic(fr["ctl"], [0.0, LF_BARE * 0.55, LF_BARE * 1.05])
            gtube(mb, pts, [0.0055 * k ** 0.5, 0.0045 * k ** 0.5, 0.004 * k ** 0.5], 3, mid_of(LF_STIPE, 0.5, 0.3), 0.0, 1.0)
            sbs = [0.0, 0.14, 0.32, 0.52, 0.72, 0.88, 1.0]
        else:
            sbs = [-0.6, 0.25, 0.65, 1.0]
        P, UV, hint = [], [], []
        for sb in sbs:
            (p,), (t,) = cubic(fr["ctl"], [sat(sb) if sb >= 0 else LF_BARE * 0.4])
            s, nr = frame(sat(max(sb, 0.0)), t)
            e = 0.0 if (sb >= 1.0 or sb < 0) else min(1.0, float(lf_env(sb)) + 0.09)
            w = hw * 1.02 * e
            P.append([p + s * q * w + nr * abs(q) * w * 0.14 for q in (-1, 0, 1)])
            UV.append([cuv(cell, 0.5 + 0.5 * q * e, max(sb, 0.0)) for q in (-1, 0, 1)])
            hint.append([nr] * 3)
        surf(mb, P, UV, hint=hint)
    return mb


# ----------------------------------------------------------------------------------------------
# bladderwrack on its stone
# ----------------------------------------------------------------------------------------------
def foot(st, th):
    """How far over the stone (from its top) this side of it goes into the ground."""
    key = round(th % (2 * math.pi), 4)
    if key not in st["foot"]:
        lo, hi = math.pi / 2, math.pi
        for _ in range(24):
            md = 0.5 * (lo + hi)
            lo, hi = (md, hi) if ag.cobble_pt(st, md, th)[1] > 0 else (lo, md)
        st["foot"][key] = lo
    return st["foot"][key]


def stone_pt(st, f, th):
    """A point on the stone: f from its top (0) to the ground (1); past 1, out along the ground from its foot."""
    p = ag.cobble_pt(st, foot(st, th) * min(f, 1.0) ** 0.9, th)
    if f >= 1.0:
        a = ag.cobble_pt(st, foot(st, th) * 0.8, th)
        out = unit((p - a) * [1, 0, 1])
        p = np.array([p[0], 0.0, p[2]]) + out * (f - 1.0) * st["len"]
    return p


def stone_nrm(st, f, th, e=0.02):
    if f >= 1.0 or f < 0.06:
        return UP.copy()
    a = stone_pt(st, f + e, th) - stone_pt(st, f - e, th)
    b = stone_pt(st, f, th + e) - stone_pt(st, f, th - e)
    n = np.cross(b, a)
    if np.linalg.norm(n) < 1e-9:
        return UP.copy()
    n = unit(n)
    return n if np.dot(n, stone_pt(st, f, th) - np.array([0.0, st["cy"], 0.0])) > 0 else -n


def wrack_skel(seed, D, hk, nfrond, arc, cover):
    """The stone (a cobble), and the weed on it: fronds fixed all over its seaward side (`arc`: how far round it,
    radians) and top, each lying down over it the way it fell when the tide left, the lower ones out onto the
    ground. `cover`: how far down from the top the weed lies thick."""
    rng = np.random.default_rng(seed)
    st = ag.cobble_skel(seed, D, hk, W_ROCK)
    st["foot"] = {}
    st["len"] = float(np.mean([sum(float(np.linalg.norm(ag.cobble_pt(st, foot(st, th) * ((i + 1) / 8) ** 0.9, th) - ag.cobble_pt(st, foot(st, th) * (i / 8) ** 0.9, th))) for i in range(8))
                               for th in np.linspace(0, 6.28, 9)[:-1]]))
    th0 = rng.uniform(0, 6.28)
    fronds = []
    for i in range(nfrond):
        th = th0 + (rng.random() - 0.5) * arc + rng.normal(0, 0.15)
        f0 = rng.uniform(0.0, 0.92) ** 0.8 * (1.0 if abs(th - th0) < arc * 0.4 else 0.75)
        L = rng.uniform(0.17, 0.3) * (D / 0.75) ** 0.4
        drift = rng.normal(0, 0.5)
        n = 5
        fs = [f0 + L / st["len"] * j / (n - 1) for j in range(n)]
        lift = 0.006 + 0.016 * rng.random() ** 1.5 + 0.012 * (i / nfrond)
        up = rng.uniform(0.0, 0.03) if rng.random() < 0.25 else 0.0  # (the end of one lying over another: lifted)
        pts = []
        for j, f in enumerate(fs):
            t = th + drift * (f - f0)
            p = stone_pt(st, f, t) + stone_nrm(st, f, t) * (lift + up * (j / (n - 1)) ** 2)
            p[1] = max(p[1], 0.004 + 0.004 * (i % 3))
            pts.append(p)
        out = unit((stone_pt(st, 1.0, th) - stone_pt(st, 0.0, th)) * [1, 0, 1])
        fronds.append(dict(pts=pts, out=out, W=L * 0.37, var=int(rng.integers(2)), roll=rng.normal(0, 0.25), flip=rng.random() < 0.5, f0=f0))
    return dict(st=st, fronds=fronds, th0=th0, arc=arc, cover=cover)


def wrack(sk, lod):
    mb = MeshBuilder()
    st = sk["st"]
    N, fs = {"": (20, list(np.linspace(0, 1, 8))), "_mid": (10, [0.0, 0.35, 0.7, 1.0]), "_far": (6, [0.0, 0.55, 1.0])}[lod]
    lump_shell(mb, lambda f, th: stone_pt(st, f, th) * ([1, 1, 1] if f < 1.0 else [1, 0, 1]), W_ROCK if lod == "" else mid_of(W_ROCK, 0.6 if lod == "_mid" else 0.3), N, fs, 0.5 if lod == "" else 0.9, fit=lod != "")
    # the weed lying thick: a skin of it a finger above the stone, its edge tucked into the stone
    na, nf = {"": (11, 6), "_mid": (6, 4), "_far": (4, 3)}[lod]
    arc = min(sk["arc"] * 0.9, 2 * math.pi)
    full = arc >= 2 * math.pi - 1e-6
    P, UV = [], []
    for i in range(nf):
        f = sk["cover"] * i / (nf - 1)
        row, uv = [], []
        for j in range(na + (0 if full else 1)):
            th = sk["th0"] + (j / na - 0.5) * arc
            edge = (i == nf - 1) or (not full and j in (0, na))
            p = stone_pt(st, f, th) + stone_nrm(st, f, th) * (-0.006 if edge else 0.012 + 0.006 * math.sin(3.1 * i + 1.7 * j))
            row.append(p)
            uv.append((f * st["len"] * math.cos(th) / 0.3 + 7.3, f * st["len"] * math.sin(th) / 0.3 + 5.1))
        if full:
            uv.append(uv[0])
        P.append(row)
        UV.append(uv)
    tmp = MeshBuilder()
    surf(tmp, P, UV, hint=UP, wrap=full)
    tiled(mb, tmp, WR_MASS if lod == "" else mid_of(WR_MASS, 0.6 if lod == "_mid" else 0.3), fit=lod != "")
    step, k = {"": (1, 1.0), "_mid": (3, 1.75), "_far": (12, 2.6)}[lod]
    for i, fr in enumerate(sk["fronds"]):
        if i % step:
            continue
        pts = fr["pts"] if lod == "" else ([fr["pts"][0], fr["pts"][2], fr["pts"][4]] if lod == "_mid" else [fr["pts"][0], fr["pts"][4]])
        n = len(pts)
        tan = [unit(pts[min(j + 1, n - 1)] - pts[max(j - 1, 0)]) for j in range(n)]
        w = fr["W"] * k
        blade(mb, pts, tan, fr["out"], [w] * n, WR_FROND[fr["var"]], cols=3 if lod == "" else 2, fold=0.0, droop=0.3 if lod == "" else 0.0,
              roll=[fr["roll"] * j / (n - 1) for j in range(n)], fx=(1.0, 0.0) if fr["flip"] else (0.0, 1.0))
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "crowberrygeo_0": (crowberry_skel, crowberry, 9901, dict(R=0.42, H=0.06, nmain=10, nsprig=300, nberry=60)),
    "crowberrygeo_1": (crowberry_skel, crowberry, 9912, dict(R=0.33, H=0.05, nmain=9, nsprig=330, nberry=0, rock=True)),
    "lingonberrygeo_0": (lingonberry_skel, lingonberry, 10001, dict(R=0.25, H=0.17, nstem=44, kind=1, share=0.55)),
    "lingonberrygeo_1": (lingonberry_skel, lingonberry, 10012, dict(R=0.24, H=0.15, nstem=44, kind=2, share=0.6)),
    "cladoniageo_0": (cladonia_skel, cladonia, 10101, dict(R=0.38, ndome=11, nsub=4, ntuft=8, nfree=20, nsprig=0, nneedle=0)),
    "cladoniageo_1": (cladonia_skel, cladonia, 10112, dict(R=0.3, ndome=6, nsub=4, ntuft=8, nfree=26, nsprig=7, nneedle=44, rdome=(0.05, 0.085))),
    "cranesbillgeo_0": (herb_skel, herb, 10201, dict(H=0.5, nbasal=24, nstem=7, kind=0)),
    "globeflowergeo_0": (herb_skel, herb, 10301, dict(H=0.58, nbasal=18, nstem=11, kind=1, S=(0.08, 0.115))),
    "meadowsweetgeo_0": (meadowsweet_skel, meadowsweet, 10401, dict(H=1.08, nstem=5)),
    "ladyferngeo_0": (ladyfern_skel, ladyfern, 10501, dict(H=0.92, nfrond=9, npair=26)),
    "ladyferngeo_1": (ladyfern_skel, ladyfern, 10512, dict(H=0.68, nfrond=7, npair=22)),
    "wrackgeo_0": (wrack_skel, wrack, 10601, dict(D=0.78, hk=0.56, nfrond=140, arc=4.2, cover=0.8)),
    "wrackgeo_1": (wrack_skel, wrack, 10612, dict(D=0.56, hk=0.6, nfrond=156, arc=2 * math.pi, cover=0.9)),
}
_FULL, _SKEL = {}, {}


def _box(mb):
    v = np.array(mb.verts, float)
    return v.min(0), v.max(0)


def build(name, lod=""):
    """The model at one level. The full one lies or stands as it was made; the others are set into its bounding
    box (they are the same skeleton, so by little), so that all three have one origin and one size."""
    skel, emit, seed, par = KINDS[name]
    if name not in _SKEL:
        _SKEL[name] = skel(seed, **par)
    sk = _SKEL[name]
    if name not in _FULL:
        _FULL[name] = _box(finish_plant(emit(sk, "")))
    mb = finish_plant(emit(sk, lod))
    if lod == "":
        return mb
    lo, hi = _box(mb)
    flo, fhi = _FULL[name]
    if name.startswith(INSIDE) and lod == "_far":  # (the same origin; inside the box, drawn in about the origin if a lobe reaches out of it, never stretched to it)
        with np.errstate(divide="ignore", invalid="ignore"):
            k = min(1.0, float(np.nanmin(np.concatenate([np.where(lo < flo, flo / lo, 1.0), np.where(hi > fhi, fhi / hi, 1.0)]))))
        if k < 1.0:
            mb.verts = [tuple(float(c) * k for c in v) for v in mb.verts]
            mb = finish_plant(mb)
            lo, hi = _box(mb)
        assert lo[1] == 0.0 and (lo >= flo - 1e-6).all() and (hi <= fhi + 1e-6).all() and ((hi - lo) > 0.6 * (fhi - flo)).all(), (name + lod, "is not inside the full model's box", lo, hi, flo, fhi)
        return mb
    k = (fhi - flo) / np.maximum(hi - lo, 1e-9)
    assert 0.5 < k.min() and k.max() < 2.0, (name + lod, "does not fill the full model's box", k)
    mb.verts = [tuple(float(c) for c in (np.array(v) - lo) * k + flo) for v in mb.verts]
    return finish_plant(mb)


ATLASES = {ATLAS: build_fjordgeo_textures}
# For bu.check() and bu.load_model(): name -> (atlas, builder, triangle limit).
PLANTS = {name + lod: (ATLAS, (lambda name=name, lod=lod: build(name, lod)), budget(name, lod)[1]) for name in KINDS for lod in LODS}


def cells_mean(rects, alb, mask):
    return np.mean([wg.cell_mean(r, alb, mask) for r in rects], axis=0)


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    # Each level inside its budget from below as well; the three levels of a model in one box; what lies on the
    # ground touching it all across its footprint.
    for name in KINDS:
        box = {}
        for lod in LODS:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + lod + ".glb"))
            pr = j["meshes"][0]["primitives"][0]
            tris = j["accessors"][pr["indices"]]["count"] // 3
            acc = j["accessors"][pr["attributes"]["POSITION"]]
            box[lod] = np.array(acc["min"] + acc["max"])
            lo, hi = budget(name, lod)
            if not lo <= tris <= hi:
                ok = False
                print("   FAIL: %s%s has %d triangles, outside %d..%d" % (name, lod, tris, lo, hi))
            inside = name.startswith(INSIDE) and lod == "_far"  # (on the ground, in the box, and most of its size)
            if inside and box[lod][1] == 0.0 and (box[lod][:3] >= box[""][:3] - 2e-3).all() and (box[lod][3:] <= box[""][3:] + 2e-3).all() and ((box[lod][3:] - box[lod][:3]) > 0.6 * (box[""][3:] - box[""][:3])).all():
                pass
            elif np.abs(box[lod] - box[""]).max() > 2e-3:
                ok = False
                print("   FAIL: %s%s is not in the full model's box: %s vs %s" % (name, lod, box[lod].round(3).tolist(), box[""].round(3).tolist()))
            if name.startswith(FLAT):  # in each third by third of its footprint that it reaches, something within 15 mm of y = 0
                pos = bu.accessor(j, b, pr["attributes"]["POSITION"]).astype(np.float64)  # (but under the middle of a hummock, a patch)
                f = np.clip(((pos[:, [0, 2]] - box[""][[0, 2]]) / (box[""][[3, 5]] - box[""][[0, 2]]) * 3).astype(int), 0, 2)
                low = [pos[(f[:, 0] == a) & (f[:, 1] == c), 1].min() for a in range(3) for c in range(3)
                       if ((f[:, 0] == a) & (f[:, 1] == c)).sum() >= 3 and not (name.startswith(MOUND) and a == 1 and c == 1)]
                if box[lod][1] != 0.0 or max(low) > 0.015:
                    ok = False
                    print("   FAIL: %s%s does not lie on the ground: lowest points by ninth %s" % (name, lod, np.round(low, 3).tolist()))
        s = box[""][3:] - box[""][:3]
        print("%-18s %.2f x %.2f x %.2f m (x, y, z), all three levels%s" % (name, *s, " (the far one inside it: %.2f x %.2f x %.2f m)" % tuple(box["_far"][3:] - box["_far"][:3]) if name.startswith(INSIDE) else ""))
    # What they are for: crowberry dark green with black berries; lingonberry's berries red (and not orange), its
    # bells white-pink; the lichen pale grey-green; the cranesbill violet; the globeflower butter yellow;
    # meadowsweet's froth cream; the lady fern a bright green; the wrack olive-brown on grey stone. And none of the
    # strong colours past what the game's light can carry (the red no brighter than 200, the yellow's blue above 40).
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    cm = lambda r: wg.cell_mean(r, alb, mask)
    cs, cb, ll, lb, bl, ck = cells_mean(CB_SPRIG, alb, mask), cm(CB_BERRY), cm(LB_LEAF[0]), cm(LB_BERRY), cm(LB_BELL), cm(CL_SKIN)
    cp, gg, mf, fp, wf, wr = cm(CR_PETAL), cm(GF_GLOBE), cm(MS_FROTH), cells_mean(LF_PINNA, alb, mask), cells_mean(WR_FROND, alb, mask), cm(W_ROCK)
    for what, m, good in (("crowberry shoot", cs, cs[1] > cs[0] * 1.15 and cs[1] > cs[2] * 1.5 and cs.sum() < 300), ("crowberry berry", cb, cb.max() < 70),
                          ("lingonberry leaf", ll, ll[1] > ll[0] * 1.4 and ll.sum() < 280), ("lingonberry berry", lb, 140 < lb[0] < 200 and lb[1] < 70 and lb[2] < 70),
                          ("lingonberry bell", bl, bl.min() > 170 and bl[0] >= bl[2]), ("reindeer lichen", ck, ck.min() > 140 and ck.max() - ck.min() < 45 and ck[1] >= ck[0] > ck[2]),
                          ("cranesbill petal", cp, cp[2] > cp[1] * 1.3 and cp[2] > cp[0] and cp[0] > cp[1]), ("globeflower", gg, gg[0] > 215 and gg[1] > 180 and 40 < gg[2] < 100),
                          ("meadowsweet froth", mf, mf.min() > 195 and mf[0] >= mf[2]), ("lady fern pinna", fp, fp[1] > fp[0] * 1.3 and fp[1] > 140 and fp[1] > fp[2] * 2),
                          ("wrack frond", wf, wf[0] >= wf[1] > wf[2] * 1.5 and wf.sum() < 300), ("granite", wr, wr.max() - wr.min() < 20 and 110 < wr.mean() < 185)):
        print("%-18s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"crowberrygeo": (-58, 26), "lingonberrygeo": (-58, 20), "cladoniageo": (-58, 26), "cranesbillgeo": (-58, 16), "globeflowergeo": (-58, 16), "meadowsweetgeo": (-58, 12),
        "ladyferngeo": (-58, 16), "wrackgeo": (-58, 22)}
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("crowberrygeo_0", "crowberrygeo_1"), 24, 0.08), (("lingonberrygeo_0", "lingonberrygeo_1"), 18, 0.06), (("cladoniageo_0", "cladoniageo_1"), 26, 0.08),
    (("cranesbillgeo_0", "globeflowergeo_0"), 14, 0.08), (("meadowsweetgeo_0",), 12, 0.12), (("ladyferngeo_0", "ladyferngeo_1"), 14, 0.1), (("wrackgeo_0", "wrackgeo_1"), 22, 0.1),
]


def fjord(sc):
    """Dark wet soil under them."""
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.07, 0.06, 0.045, 1)
    return sc


def render_lineup(out):
    """A row to each pair of models: both at the full, mid and far levels, all close up and at one scale within a
    row; under each its triangle count."""
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=20)
    except TypeError:
        font = ImageFont.load_default()
    rows = []
    W = 2000
    for kinds, el, gap in ROWS:
        names = [k + lod for k in kinds for lod in LODS]
        path = "/tmp/fjordgeo_row_%s.png" % kinds[0]
        xs = wg.render_row(names, path, W, el, gap)
        im = Image.open(path).convert("RGB")
        dr = ImageDraw.Draw(im)
        for name, x in zip(names, xs):
            j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
            tris = j["accessors"][j["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            label = "%s  %d tris" % (name, tris)
            tw = dr.textlength(label, font=font)
            dr.text((x * W - tw / 2, im.height - 28), label, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        rows.append(im)
    im = Image.new("RGB", (W, sum(r.height for r in rows)), (24, 22, 18))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)
    print("wrote", out)
    if os.path.isdir(os.path.dirname(LINEUP_COPY) + "/"):
        im.save(LINEUP_COPY)
        print("wrote", LINEUP_COPY)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS or a in KINDS]
    what = {a for a in args if a not in names and a not in ATLASES and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names or any(n == k + lod for k in names for lod in LODS)
    if "textures" in what:
        build_fjordgeo_textures()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name):
                mb = fn()
                lod = "_" + name.rsplit("_", 1)[1] if name.endswith(("_mid", "_far")) else ""
                lo, hi = budget(name, lod)
                assert lo <= len(mb.tris) <= hi, (name, len(mb.tris), "outside the triangle budget %d..%d" % (lo, hi))
                bp.export_model(name, atlas, mb)
    if "check" in what and not check():
        sys.exit(1)
    if "previews" in what:
        saved = bu.PLANTS, wg.woodland
        bu.PLANTS, wg.woodland = PLANTS, fjord
        try:
            if "lineup" not in args:
                for name in PLANTS:
                    if sel(name) and (names or not name.endswith(("_mid", "_far"))):
                        az, el = VIEW[name.split("_")[0]]
                        wg.render_one(name, az=az, el=el)
            if not names or "lineup" in args:
                render_lineup(os.path.join(PREV, ATLAS + "_lineup.png"))
        finally:
            bu.PLANTS, wg.woodland = saved


if __name__ == "__main__":
    main()
