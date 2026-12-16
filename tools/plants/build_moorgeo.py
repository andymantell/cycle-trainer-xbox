# build_moorgeo.py - the Moor stage's (Dartmoor) ground-level plants as real geometry, for where the rider is close
# enough (1 to 10 m, at a cyclist's eye height) to see a picture on a card for what it is. After photographs of each
# (ling in flower and gone grey, bell heather's magenta bells, western gorse in flower, soft rush, cotton grass in a
# bog, a red sphagnum hummock and a red-and-green carpet, purple moor grass, tormentil in short turf):
#   heathergeo_0/1      ling (Calluna vulgaris): a clump 0.4 - 0.7 m across. Wiry woody stems forking up from the foot;
#                       every shoot clad in tiny scale leaves (a cut-out, on crossed bent surfaces); in late summer
#                       spikes of small pale mauve-pink flowers (each one modelled). _1 lower, older, half dead: grey
#                       wood, bare twigs on one side.
#   bellheathergeo_0    bell heather (Erica cinerea): a smaller tuft; needle leaves in whorls; vivid magenta-purple
#                       bells (each modelled) clustered at the shoots' tops.
#   gorsegeo_0/1        western gorse (Ulex gallii): a low dense spiny dome, 0.5 - 1.0 m. Dark green spines (sprays of
#                       them a cut-out, standing off a dark inside), bright yellow pea flowers (a standard and a keel
#                       each) scattered over it; _1 sparser, with dead brown patches.
#   rushgeo_0/1         soft rush (Juncus effusus): a clump of smooth round green stems fanning out, every one a tube;
#                       a little brown tuft of flowers partway up one side of most; dead straw-coloured stems lying
#                       out at the foot.
#   cottongrassgeo_0    common cotton grass (Eriophorum angustifolium) in a patch of bog: tufts of narrow leaves
#                       reddening from their tips; thin stalks, each with a few nodding white cottony heads.
#   sphagnumgeo_0/1     a sphagnum hummock (_0: red, with ochre and lime) and a lower carpet (_1: green-gold, touched
#                       with red): lumpy, pillowed, lying on the ground and thinning into it.
#   tussockgeo_0/1      purple moor grass (Molinia caerulea): a tussock, its raised base of old dead straw-coloured
#                       leaves, fresh blue-green blades arching out of it (every blade a surface); _1 mostly bleached.
#   tormentilgeo_0      tormentil (Potentilla erecta): a sprawl of thin stems in short grass, small toothed leaves in
#                       whorls, four-petalled yellow flowers.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump
# (the airy ones' far level, an outline drawn solid, sits inside the box: see INSIDE):
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "moorgeo". Skins the geometry is wrapped in (stems, blades, petals, bells, cotton, the moss's own
# surface: opaque, the shape is the mesh's), and cut-out cells where the detail is finer than triangles can afford:
# a heather shoot's scale leaves, a gorse spray's spines, a rush's flower tuft, a cotton head's hairs, a tormentil
# leaf's teeth, a tuft of turf; and, for the lower levels, whole fans of blades and stems and whole flowers.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_moorgeo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_moorgeo.py textures     # only the atlas
#     python3 -I tools/plants/build_moorgeo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_moorgeo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_moorgeo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_moorgeo.py lineup       # only the line-up
#     python3 -I tools/plants/build_moorgeo.py models previews rushgeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{heathergeo_0/1,bellheathergeo_0,gorsegeo_0/1,rushgeo_0/1,cottongrassgeo_0,sphagnumgeo_0/1,
#                         tussockgeo_0/1,tormentilgeo_0}{,_mid,_far}.glb
#     game/assets/plants/textures/moorgeo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, moorgeo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_alpinegeo.py (whose mounds, fringes and small parts these are made with), build_woodfloor2.py
# and build_woodgeo.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL,
# TEXCOORD_0, material "plant:moorgeo", no images embedded, baseColorFactor = mean linear colour of the atlas's
# opaque texels, DirectX normal maps, UVs inside [0,1] and kept inside their cells (the lower levels' skins to a
# smaller middle). Smooth normals. What lies on the ground (the moss, the turf) touches y = 0 all across its
# footprint. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
import build_alpinegeo as ag  # noqa: E402  (Mound, tiled(), the fringes, the rosettes)
from build_plants import Canvas, MeshBuilder, fbm, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import PAD, _d, blade, blit, cell_canvas, cubic, cuv, dirh, disc, fill, gauss, gtube, mid_of, perp, piece, ramp, ring, spindle, strip, surf  # noqa: E402
from build_woodfloor2 import fcoef, fsum, mx, px, streaks  # noqa: E402
from build_alpinegeo import Mound, dot, flat, nz, paint_fringe, tiled, tri3  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "moorgeo"
LINEUP_COPY = "/mnt/project-files/moorgeo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LOOSE = {"": 1.0, "_mid": 2.4, "_far": 4.0}  # (how much bigger a mound's skin is laid on at the lower levels: their big triangles each inside one tile of it)
LODS = ("", "_mid", "_far")
NEAR = {"heathergeo": (1000, 3000), "bellheathergeo": (1000, 3000), "gorsegeo": (1000, 3000), "rushgeo": (1000, 3000), "cottongrassgeo": (1000, 3000),
        "sphagnumgeo": (600, 3000), "tussockgeo": (1000, 3000), "tormentilgeo": (1000, 3000)}
FLAT = ("sphagnumgeo", "tormentilgeo", "cottongrassgeo")  # (these lie on the ground: their lowest points are at y = 0 all across them)
INSIDE = ("heathergeo", "bellheathergeo", "rushgeo", "tussockgeo")  # (their far level is smaller than the full model's box, as an airy plant's solid outline is: inside it, not filling it)
MOUND = FLAT  # (... but under their middle, where they are a mound)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Skins (opaque; a cell's bottom is the part's base). Stems: ling's brown wood, its grey dead wood, gorse's, a rush's
# (its brown sheath at the foot), a dead rush's straw, cotton grass's stalk.
HE_STEM = (0, 0, 32, 160)
HE_DEAD = (32, 0, 64, 160)
GO_STEM = (64, 0, 96, 160)
RU_STEM = (96, 0, 128, 160)
RU_DEAD = (128, 0, 160, 160)
CG_STALK = (160, 0, 192, 160)
# Moor grass blades: blue-green, yellower green; dead: bleached, tawny. A cotton grass leaf (green, red from its tip).
MO_BLADE = [(192, 0, 240, 160), (240, 0, 288, 160)]
MO_STRAW = [(288, 0, 336, 160), (336, 0, 384, 160)]
CG_LEAF = (384, 0, 432, 160)
# Petals: gorse's yellow, tormentil's; a bell heather bell (its mouth at the top); a ling flower; cotton.
GO_PETAL = (432, 0, 480, 80)
TO_PETAL = (432, 80, 480, 160)
BH_BELL = (480, 0, 528, 80)
HE_FLOWER = (480, 80, 528, 160)
CG_COTTON = (528, 0, 592, 80)
TO_CENTRE = (528, 80, 592, 144)
# Cut out: a tormentil flower and a gorse flower looked at whole (the lower levels'); a rush's flower tuft and a
# tormentil leaf (their bases at the bottom); a cotton head's hairs (from its foot at the bottom); a tuft of turf.
TO_FLOWER = (592, 0, 656, 64)
GO_FLOWER = (656, 0, 720, 64)
RU_TUFT = (592, 64, 656, 160)
TO_LEAF = (656, 64, 720, 160)
CG_WISP = (720, 0, 816, 96)
GR_TUFT = [(816, 0, 912, 160), (912, 0, 1024, 160)]
# Shoots, cut out (the base at the bottom): ling in leaf, in flower, dead; bell heather in leaf and with its bells
# (the lower levels'); gorse sprays, green and dead.
HE_SHOOT = [(0, 160, 96, 416), (96, 160, 192, 416)]
HE_SPIKE = [(192, 160, 288, 416), (288, 160, 384, 416)]
HE_BARE = (384, 160, 480, 416)
BH_SHOOT = (480, 160, 576, 416)
BH_SPIKE = (576, 160, 672, 416)
GO_SPRAY = [(672, 160, 800, 416), (800, 160, 928, 416)]
GO_DEAD = (928, 160, 1024, 416)
# The moss's own surface, red and green-gold (opaque, mirrored: tiles); gorse's spines massed (likewise, with holes);
# a tussock's thatch of dead leaves; what a ling clump is inside its outer shoots (cut out: ragged), alive and dead.
SP_SKIN = [(0, 416, 192, 608), (192, 416, 384, 608)]
GO_MASS = (384, 416, 576, 608)
MO_THATCH = (576, 416, 768, 608)
HE_MASS = [(768, 416, 960, 608), (576, 800, 768, 992)]
# Fringes, cut out (solid at the bottom, thinning to nothing at the top): the moss's two, the turf's, the bog's.
SP_FRINGE = [(0, 608, 192, 672), (0, 672, 192, 736)]
GR_FRINGE = (0, 736, 192, 800)
BOG_FRINGE = (864, 608, 1024, 672)
# Wet peat with moss and litter on it, and short turf looked down on (opaque, mirrored).
BOG_MAT = (192, 608, 384, 800)
GR_MAT = (384, 608, 576, 800)
# Fans, cut out, for the lower levels (the base at the bottom): moor grass (green, bleached), a rush clump (green,
# with more dead), cotton grass leaves.
MO_TUFT = [(576, 608, 720, 800), (720, 608, 864, 800)]
RU_CLUMP = [(0, 800, 192, 1024), (192, 800, 384, 1024)]
CG_TUFT = (384, 800, 576, 1024)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def arc(sub, p, ang, L, curl, w, c0, c1, n=7, hamp=1.0, rough=0.5, taper=0.85):
    """A blade painted small: from p towards `ang`, curling over by `curl` radians, drawn to a point."""
    p = np.asarray(p, float)
    for i in range(n):
        f0, f1 = i / n, (i + 1) / n
        q = p + _d(ang + curl * f1 ** 1.6) * L / n
        sub.capsule(p, q, w * (1 - taper * f0), w * (1 - taper * f1), _mix(c0, c1, f0), _mix(c0, c1, f1), hamp=hamp, rough=rough)
        p = q


def stem_skin(cv, rng, rect, stops, k=6, amp=0.12, rough=0.75, ridges=0, hamp=1.2):
    n = streaks(rng, *px(rect), k)

    def fn(u, v):
        rd = np.sin(u * 2 * math.pi * ridges) if ridges else 0.0 * u
        return ramp(v, stops) * (1 + amp * n + 0.06 * rd)[..., None], hamp * n + 1.0 * rd, rough
    fill(cv, rect, fn)


def he_green(rng):
    return _mix(rgb(34, 62, 32), rgb(84, 112, 50), rng.random()) * rng.uniform(0.9, 1.08)


def he_mauve(rng):
    return _mix(rgb(176, 112, 166), rgb(226, 178, 214), rng.random())


def he_rope(sub, rng, a, ang, ln, col, flower=0.0, f0=0.0, sc=1.0):
    """A ling shoot painted small: a cord of tiny scale leaves, overlapping, in four ranks; its flowers (to one
    side more than the other, hanging a little) from `f0` of its length on."""
    a = np.asarray(a, float)
    n = max(2, int(ln / (2.3 * sc)))
    sub.capsule(a, a + _d(ang) * ln, 1.1 * sc, 0.6 * sc, rgb(84, 62, 44), rgb(70, 84, 44), hamp=0.8, rough=0.7)
    side = int(rng.choice([-1, 1]))
    for i in range(n):
        f = (i + 0.5) / n
        q = a + _d(ang) * ln * f
        for s in (-1, 1):
            sub.leaf(q, ang + s * math.radians(rng.uniform(22, 40)), 5.6 * sc, 2.7 * sc, col(), hamp=1.2, rough=0.55, rib=0.1)
        if flower and f > f0 and rng.random() < flower:
            s = side if rng.random() < 0.75 else -side
            d = ang + s * math.radians(rng.uniform(60, 112))
            c = q + _d(d) * 2.6 * sc
            m = he_mauve(rng)
            sub.capsule(c, c + _d(d) * 3.6 * sc, 2.3 * sc, 1.7 * sc, m * 0.92, m, hamp=1.6, rough=0.6, shade=0.1)


def he_shoot(sub, rng, w, h, kind):
    """A whole ling shoot in a cell: its side shoots alternate, close to it; `kind`: leaf, flower, bare."""
    p, ang = np.array([w / 2, h - PAD]), rng.normal(0, 0.03)
    ln = (h - 2 * PAD) * 0.93
    if kind == "bare":  # grey twigs, a few rusty leaves left on them, old dry flowers
        wood = lambda: _mix(rgb(104, 96, 86), rgb(160, 152, 140), rng.random())
        for k in range(11):
            f = 0.12 + 0.76 * k / 10
            s = 1 if k % 2 else -1
            b0 = p + _d(ang) * ln * f
            a = ang + s * math.radians(rng.uniform(20, 38))
            l1 = min(ln * (1 - f) * 0.8 + 12, (w / 2 - PAD - 5) / abs(math.sin(a - ang))) * rng.uniform(0.6, 1.0)
            b1 = b0 + _d(a) * l1
            if rng.random() < 0.4:
                he_rope(sub, rng, b0 + (b1 - b0) * 0.4, a, l1 * 0.6, lambda: _mix(rgb(112, 70, 40), rgb(150, 110, 70), rng.random()))
            sub.capsule(b0, b1, 1.4, 0.6, wood(), wood(), hamp=1.4, rough=0.85)
            for _ in range(3):  # (last year's flowers, dry)
                q = b0 + (b1 - b0) * rng.uniform(0.4, 1.0) + rng.normal(0, 1.5, 2)
                dot(sub, q, rng.uniform(1.3, 2.0), _mix(rgb(150, 120, 96), rgb(186, 160, 136), rng.random()), hamp=1.2)
        sub.capsule(p, p + _d(ang) * ln, 2.2, 0.8, wood(), wood(), hamp=1.8, rough=0.85)
        return
    fl = 0.8 if kind == "flower" else 0.0
    for k in range(12):
        f = 0.06 + 0.72 * k / 11
        s = 1 if k % 2 else -1
        a = ang + s * math.radians(rng.uniform(17, 30))
        l1 = min(ln * rng.uniform(0.3, 0.46) * (1.05 - 0.55 * f), (w / 2 - PAD - 8) / abs(math.sin(a - ang)))
        he_rope(sub, rng, p + _d(ang) * ln * f, a, l1, lambda: he_green(rng), flower=fl * 0.8, f0=0.45)
    he_rope(sub, rng, p, ang, ln, lambda: he_green(rng) * 1.05, flower=fl, f0=0.3)


def paint_heather(cv, rng):
    stem_skin(cv, rng, HE_STEM, [(0.0, rgb(84, 68, 56)), (0.5, rgb(108, 76, 52)), (1.0, rgb(132, 86, 52))], rough=0.8)
    stem_skin(cv, rng, HE_DEAD, [(0.0, rgb(118, 112, 104)), (0.6, rgb(146, 140, 130)), (1.0, rgb(132, 120, 106))], amp=0.2, rough=0.85)
    fill(cv, HE_FLOWER, lambda u, v: (ramp(v, [(0.0, rgb(186, 124, 176)), (0.5, rgb(214, 160, 204)), (1.0, rgb(232, 198, 224))]), 1.0 * gauss(u - 0.5, 0.2), 0.6))
    for rect, kind in ((HE_SHOOT[0], "leaf"), (HE_SHOOT[1], "leaf"), (HE_SPIKE[0], "flower"), (HE_SPIKE[1], "flower"), (HE_BARE, "bare")):
        sub = cell_canvas(rect)
        he_shoot(sub, rng, rect[2] - rect[0], rect[3] - rect[1], kind)
        blit(cv, sub, rect)
    for i, rect in enumerate(HE_MASS):  # inside the clump: shoots over shoots, dark; solid in the middle, ragged at the rim
        sub = cell_canvas(rect)
        w = rect[2] - rect[0]
        c0 = np.array([w / 2, w / 2])
        dot(sub, c0, 0.27 * w, rgb(24, 22, 18) if i == 0 else rgb(46, 42, 38), hamp=0.0)
        for k in range(300):
            p = c0 + _d(rng.uniform(0, 6.28)) * 0.38 * w * rng.random() ** 0.6
            dark = 0.5 + 0.5 * k / 300
            a, L = rng.normal(0, 0.9), rng.uniform(18, 32)
            if i == 0:
                he_rope(sub, rng, p, a, L, lambda: he_green(rng) * dark, flower=0.6 if rng.random() < 0.4 else 0.0, sc=1.15)
            elif rng.random() < 0.25:
                he_rope(sub, rng, p, a, L, lambda: _mix(he_green(rng), rgb(130, 92, 56), rng.random() * 0.8) * dark, sc=1.15)
            else:
                g = _mix(rgb(96, 88, 78), rgb(156, 148, 136), rng.random()) * dark
                sub.capsule(p, p + _d(a) * L, 1.3, 0.6, g, g, hamp=1.3, rough=0.85)
        blit(cv, sub, rect)


def bh_green(rng):
    return _mix(rgb(30, 66, 34), rgb(78, 116, 52), rng.random()) * rng.uniform(0.9, 1.08)


def bh_magenta(rng):
    return _mix(rgb(168, 28, 134), rgb(222, 58, 180), rng.random())


def bh_shoot(sub, rng, w, h, bells):
    """A bell heather shoot: needles in whorls of three standing off it, tufts of smaller ones in their axils; its
    bells (the lower levels': the full one's are modelled) in a cluster at its top, nodding."""
    p, ang = np.array([w / 2, h - PAD]), rng.normal(0, 0.03)
    ln = (h - 2 * PAD) * (0.86 if bells else 0.95)
    n = int(ln / 5.5)
    sub.capsule(p, p + _d(ang) * ln, 1.6, 0.8, rgb(104, 70, 50), rgb(120, 84, 60), hamp=1.4, rough=0.75)
    for i in range(n):
        f = (i + 0.5) / n
        q = p + _d(ang) * ln * f
        for s in (-1, 1, 0):
            a = ang + s * math.radians(rng.uniform(42, 74)) + (rng.normal(0, 0.35) if s == 0 else 0.0)
            L = rng.uniform(10, 14) * (0.6 if s == 0 else 1.0) * (1 - 0.25 * f)
            c = bh_green(rng)
            sub.capsule(q, q + _d(a) * L, 1.5, 0.5, c * 0.82, c, hamp=1.2, rough=0.4)
        if i % 3 == 1 and f < 0.8:  # (an axillary tuft: a short leafy side shoot)
            s = 1 if (i // 3) % 2 else -1
            b = q + _d(ang + s * 0.9) * 5
            for _ in range(7):
                c = bh_green(rng) * 1.08
                sub.capsule(b, b + _d(ang + s * 0.5 + rng.normal(0, 0.6)) * rng.uniform(6, 10), 1.2, 0.4, c * 0.85, c, hamp=1.2, rough=0.4)
    if bells:
        for k in range(20):
            f = 0.7 + 0.32 * rng.random()
            s = 1 if k % 2 else -1
            q = p + _d(ang) * ln * f + rng.normal(0, 1.5, 2)
            d = ang + s * math.radians(rng.uniform(70, 138))
            m = bh_magenta(rng)
            a, b = q + _d(d) * 3.5, q + _d(d) * 12.5
            sub.capsule(a, b, 4.4, 3.0, m, m * 0.84, hamp=2.2, rough=0.35, shade=0.25)
            dot(sub, b + _d(d) * 1.2, 1.6, m * 0.6, hamp=1.0)


def paint_bellheather(cv, rng):
    def bell(u, v):  # magenta-purple, glossy; darker at the pinched mouth, a paler shine down one side
        c = ramp(v, [(0.0, rgb(176, 40, 132)), (0.35, rgb(214, 50, 172)), (0.8, rgb(196, 40, 156)), (1.0, rgb(132, 22, 104))])
        return c * (1 + 0.16 * gauss(u - 0.3, 0.1))[..., None], 1.0 * np.sin(v * math.pi), 0.3
    fill(cv, BH_BELL, bell)
    for rect, bells in ((BH_SHOOT, False), (BH_SPIKE, True)):
        sub = cell_canvas(rect)
        bh_shoot(sub, rng, rect[2] - rect[0], rect[3] - rect[1], bells)
        blit(cv, sub, rect)


def go_green(rng):
    return _mix(rgb(40, 74, 36), rgb(92, 126, 54), rng.random()) * rng.uniform(0.9, 1.08)


def go_brown(rng):
    return _mix(rgb(104, 72, 42), rgb(170, 128, 78), rng.random()) * rng.uniform(0.9, 1.08)


def go_shoot(sub, rng, p, ang, ln, col, depth=1, size=1.0):
    """A gorse shoot from the side: stiff furrowed spines standing off it all the way up, the bigger ones with
    spines of their own; every end a sharp point."""
    p = np.asarray(p, float)
    n = max(3, int(ln / 6.5))
    for i in range(n):
        f = (i + 0.5) / n
        q = p + _d(ang) * ln * f
        for s in (-1, 1):
            a = ang + s * math.radians(rng.uniform(48, 82))
            L = rng.uniform(17, 27) * size * (1 - 0.35 * f)
            c = col()
            sub.capsule(q, q + _d(a) * L, 2.0 * size, 0.3, c * 0.8, c * 1.05, hamp=1.3, rough=0.45)
            for _ in range(2 if size > 0.8 else 1):  # (its own small spines)
                g, s2 = rng.uniform(0.25, 0.7), rng.choice([-1, 1])
                c = col()
                sub.capsule(q + _d(a) * L * g, q + _d(a) * L * g + _d(a + s2 * rng.uniform(0.7, 1.2)) * L * 0.42, 1.2 * size, 0.25, c * 0.85, c, hamp=1.1, rough=0.45)
    c = col()
    sub.capsule(p, p + _d(ang) * ln, 2.4 * size, 0.6, c * 0.7, c * 0.95, hamp=1.6, rough=0.6)
    if depth:
        for k in range(3):
            f = rng.uniform(0.15, 0.55)
            s = 1 if k % 2 else -1
            a = ang + s * math.radians(rng.uniform(24, 38))
            go_shoot(sub, rng, p + _d(ang) * ln * f, a, min(ln * rng.uniform(0.4, 0.55) * (1 - 0.4 * f), 30 / abs(math.sin(a - ang))), col, depth - 1, size * 0.8)


def paint_gorse(cv, rng):
    stem_skin(cv, rng, GO_STEM, [(0.0, rgb(96, 78, 58)), (0.5, rgb(100, 86, 56)), (1.0, rgb(70, 96, 46))], ridges=4, rough=0.8)

    def petal(u, v):  # deep yellow; a touch of orange and a few red-brown lines at its foot
        c = ramp(v, [(0.0, rgb(236, 162, 8)), (0.3, rgb(250, 200, 10)), (1.0, rgb(255, 216, 24))])
        lines = np.abs(np.sin((u - 0.5) * 2 * math.pi * 4)) ** 8 * smoothstep(0.5, 0.0, v)
        return c * (1 - 0.22 * lines)[..., None], 1.0 * gauss(u - 0.5, 0.2), 0.5
    fill(cv, GO_PETAL, petal)
    sub = cell_canvas(GO_FLOWER)  # the whole flower: the standard up, the wings and keel forward under it
    c0 = np.array([32.0, 38.0])
    sub.capsule(c0, c0 + _d(0.0) * 20, 6, 12, rgb(246, 190, 10), rgb(255, 216, 24), hamp=1.2, rough=0.5, shade=0.1)
    for a in (-2.1, 2.1, 3.14):
        sub.capsule(c0, c0 + _d(a) * 15, 5, 7, rgb(240, 176, 8), rgb(252, 206, 16), hamp=1.5, rough=0.5, shade=0.1)
    blit(cv, sub, GO_FLOWER)
    for rect, col in ((GO_SPRAY[0], lambda: go_green(rng)), (GO_SPRAY[1], lambda: go_green(rng) if rng.random() > 0.08 else go_brown(rng)), (GO_DEAD, lambda: go_brown(rng))):
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        go_shoot(sub, rng, (w / 2, h - PAD), rng.normal(0, 0.04), (h - 2 * PAD) * 0.88, col, size=1.0 if w > 100 else 0.8)
        blit(cv, sub, rect)
    sub = cell_canvas(GO_MASS)  # spines massed: dark between them, a few holes
    w = GO_MASS[2] - GO_MASS[0]
    hole = nz(rng, GO_MASS, 2.0, 3.0)
    flat(sub, rgb(18, 28, 16), 0.7, hole, 0.2)
    sub.a[:] = smoothstep(1.3, 1.1, hole)
    sub.rgb *= sub.a[..., None]
    sub.rough *= sub.a
    sub.hgt *= sub.a
    for k in range(2400):
        p, a, L = rng.uniform(-6, w + 6, 2), rng.uniform(0, 6.28), rng.uniform(10, 17)
        col = go_green(rng) * (0.55 + 0.45 * k / 2400)
        sub.capsule(p, p + _d(a) * L, 1.3, 0.3, col * 0.85, col, hamp=1.2, rough=0.45)
    blit(cv, sub, GO_MASS)


def ru_green(rng):
    return _mix(rgb(52, 100, 40), rgb(104, 146, 58), rng.random()) * rng.uniform(0.92, 1.06)


def ru_straw(rng):
    return _mix(rgb(160, 130, 78), rgb(222, 200, 142), rng.random()) * rng.uniform(0.92, 1.05)


def ru_tuft(sub, rng, p, ang, size):
    """A soft rush's flowers: a loose tuft of short stalks out of one side of the stem, a brown capsule at each end."""
    p = np.asarray(p, float)
    for _ in range(int(26 * size) + 6):
        a, L = ang + rng.normal(0, 0.55), rng.uniform(0.25, 1.0) * 64 * size
        q = p + _d(a) * L
        c = _mix(rgb(104, 68, 38), rgb(168, 122, 70), rng.random())
        sub.capsule(p, q, 0.9, 0.6, rgb(128, 106, 60), c, hamp=0.8, rough=0.7)
        for _ in range(3):
            b = q + rng.normal(0, 2.6 * max(size, 0.5), 2)
            sub.capsule(b, b + _d(a + rng.normal(0, 0.5)) * 3.0, 2.2, 1.4, c * 0.85, c * 1.1, hamp=1.8, rough=0.7)


def paint_rush(cv, rng):
    stem_skin(cv, rng, RU_STEM, [(0.0, rgb(92, 56, 34)), (0.05, rgb(120, 82, 46)), (0.1, rgb(140, 132, 70)), (0.18, rgb(58, 106, 42)), (0.8, rgb(84, 132, 52)), (0.96, rgb(116, 148, 60)),
                                 (1.0, rgb(168, 146, 88))], k=14, amp=0.06, rough=0.38, ridges=7, hamp=0.5)
    stem_skin(cv, rng, RU_DEAD, [(0.0, rgb(120, 84, 50)), (0.15, rgb(186, 158, 100)), (0.7, rgb(214, 194, 138)), (1.0, rgb(196, 170, 112))], k=12, amp=0.12, rough=0.7, ridges=7, hamp=0.8)
    sub = cell_canvas(RU_TUFT)
    ru_tuft(sub, rng, (32.0, 96 - PAD), 0.0, 1.0)
    blit(cv, sub, RU_TUFT)
    for i, rect in enumerate(RU_CLUMP):  # a whole clump from the side (the lower levels')
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        p = np.array([w / 2, h - PAD])
        for _ in range(26 + 26 * i):  # the dead ones, lying out low
            a = rng.uniform(-1.25, 1.25)
            c = ru_straw(rng)
            x = p + np.array([rng.normal(0, 7), 0.0])
            sub.capsule(x, x + _d(a) * min(rng.uniform(40, 110), (w / 2 - 10) / max(abs(math.sin(a)), 0.1)), 1.7, 0.8, c * 0.85, c, hamp=1.2, rough=0.7)
        for k in range(64 - 14 * i):
            a = float(np.clip(rng.normal(0, 0.24), -0.52, 0.52))
            L = (h - 2 * PAD - 6) * (1 - 0.3 * abs(a) / 0.52) * rng.uniform(0.62, 1.0)
            L = min(L, (w / 2 - 8) / max(abs(math.sin(a)), 0.05))
            x = p + np.array([rng.normal(0, 8), 0.0])
            c = ru_green(rng) * (0.7 + 0.3 * k / 64) if rng.random() > 0.1 * (1 + 2 * i) else ru_straw(rng)
            if rng.random() < 0.55:
                ru_tuft(sub, rng, x + _d(a) * L * rng.uniform(0.62, 0.8), a + rng.choice([-1, 1]) * 0.9, 0.16)
            sub.capsule(x, x + _d(a) * L, 1.9, 0.7, c * 0.8, c * 1.05, hamp=1.5, rough=0.4)
        blit(cv, sub, rect)


def cg_leafcol(rng):
    return _mix(rgb(62, 104, 44), rgb(104, 136, 58), rng.random()), _mix(rgb(128, 44, 30), rgb(176, 78, 40), rng.random())


def paint_cottongrass(cv, rng):
    n1 = streaks(rng, *px(CG_LEAF), 10)

    def leaf(u, v):  # narrow, channelled, keeled; green, then red-brown from the tip down (unevenly), the very tip dead
        x = np.abs(u - 0.5) * 2
        red = smoothstep(0.3, 0.75, v + 0.12 * n1)
        c = mx(mx(rgb(64, 108, 46), rgb(98, 134, 58), 0.5 + 0.3 * n1), mx(rgb(150, 56, 34), rgb(110, 40, 30), v), red)
        c = mx(c, rgb(150, 120, 80), smoothstep(0.93, 1.0, v))
        return c * (1 - 0.14 * gauss(u - 0.5, 0.06) + 0.05 * x)[..., None], -1.5 * gauss(u - 0.5, 0.08) + 0.5 * n1, 0.45
    fill(cv, CG_LEAF, leaf)
    stem_skin(cv, rng, CG_STALK, [(0.0, rgb(110, 70, 44)), (0.2, rgb(96, 116, 56)), (0.8, rgb(126, 132, 66)), (1.0, rgb(150, 120, 70))], k=10, amp=0.08, rough=0.5)
    n2 = streaks(rng, *px(CG_COTTON), 10)
    fill(cv, CG_COTTON, lambda u, v: (mx(rgb(226, 226, 220), rgb(252, 252, 248), 0.6 + 0.3 * n2), 1.5 * n2, 0.9))
    sub = cell_canvas(CG_WISP)  # the hairs, from the head's foot (its brown scales) out
    p = np.array([48.0, 96 - PAD])
    for k in range(230):
        a, L = rng.normal(0, 0.5), rng.uniform(44, 84)
        L *= 1 - 0.3 * min(abs(a), 1.2) / 1.2
        c = _mix(rgb(206, 206, 200), rgb(255, 255, 252), 0.3 + 0.7 * k / 230 * rng.random() ** 0.3)
        arc(sub, p + rng.normal(0, 2.0, 2), a, L, rng.normal(0, 0.25), 1.7, c, c, n=4, hamp=1.0, rough=0.9, taper=0.6)
    for a in (-0.6, 0.0, 0.6):
        sub.leaf(p + np.array([0.0, 2.0]), a, 15, 7, rgb(84, 62, 44), hamp=1.5, rough=0.7)
    blit(cv, sub, CG_WISP)
    sub = cell_canvas(CG_TUFT)  # a tuft of its leaves from the side (the lower levels')
    w, h = CG_TUFT[2] - CG_TUFT[0], CG_TUFT[3] - CG_TUFT[1]
    for k in range(26):
        a = float(np.clip(rng.normal(0, 0.3), -0.65, 0.65))
        g, r = cg_leafcol(rng)
        r = _mix(g, r, 0.75)
        L = (h - 2 * PAD - 8) * rng.uniform(0.5, 1.0) * (1 - 0.35 * abs(a))
        arc(sub, (w / 2 + rng.normal(0, 9), h - PAD), a, L, np.sign(a) * rng.uniform(0.1, 0.7), 2.4, g * (0.7 + 0.3 * k / 26), r, hamp=1.3, rough=0.45)
    blit(cv, sub, CG_TUFT)


SP_COLS = {"red": (rgb(132, 26, 34), rgb(206, 74, 62)), "wine": (rgb(96, 20, 36), rgb(150, 40, 52)), "ochre": (rgb(170, 122, 44), rgb(214, 172, 70)), "lime": (rgb(126, 160, 48), rgb(188, 204, 86)),
           "green": (rgb(84, 128, 44), rgb(140, 172, 62))}


def sp_col(rng, kind, t):
    """A capitulum's colour by which moss it is (`t`: a slow field over the cell, so that the mosses lie in patches)."""
    if kind == 0:  # the hummock: red (S. capillifolium), going wine in its hollows; a patch of ochre, a little lime
        name = "lime" if t > 1.45 else "ochre" if t > 1.0 else "wine" if t < -0.9 else "red"
        if name == "red" and rng.random() < 0.1:
            name = "ochre"
    else:  # the carpet: lime and green-gold; ochre; here and there a few red heads
        name = "red" if t > 1.6 else "ochre" if t > 0.95 else "green" if t < -0.4 else "lime"
        if name != "red" and rng.random() < 0.04:
            name = "red"
    a, b = SP_COLS[name]
    return _mix(a, b, rng.random()) * rng.uniform(0.92, 1.06)


def sp_head(sub, rng, p, c, r):
    """A sphagnum capitulum looked down on: a star of short blunt branches, a dense paler knot in its middle."""
    p = np.asarray(p, float)
    a0, n = rng.uniform(0, 6.28), int(rng.integers(7, 10))
    for k in range(n):
        a = a0 + k * 2 * math.pi / n + rng.normal(0, 0.1)
        sub.capsule(p, p + _d(a) * r, r * 0.3, r * 0.2, c * 0.78, c * rng.uniform(0.9, 1.08), hamp=1.6, rough=0.75)
    dot(sub, p, r * 0.36, c * 1.2, hamp=2.4, rough=0.75)


def paint_sphagnum(cv, rng):
    for i, rect in enumerate(SP_SKIN):
        sub = cell_canvas(rect)
        w = rect[2] - rect[0]
        flat(sub, rgb(54, 16, 20) if i == 0 else rgb(52, 62, 22), 0.8, nz(rng, rect, 2.0, 2.0), 0.25)
        field = fbm(rng, 48, 48, 2.6, 1.0)
        for _ in range(1500):
            p = rng.uniform(-4, w + 4, 2)
            sp_head(sub, rng, p, sp_col(rng, i, field[int(p[1] / w * 48) % 48, int(p[0] / w * 48) % 48]), rng.uniform(4.6, 7.0))
        blit(cv, sub, rect)
        paint_fringe(cv, rng, SP_FRINGE[i], lambda s, p, i=i: sp_head(s, rng, p, sp_col(rng, i, rng.normal(0, 0.6)), rng.uniform(4.6, 7.0)), 330)


def mo_green(rng, var=0):
    a, b = [(rgb(64, 110, 84), rgb(116, 156, 112)), (rgb(84, 124, 60), rgb(140, 164, 76))][var]
    return _mix(a, b, rng.random()) * rng.uniform(0.94, 1.05)


def mo_straw(rng, var=0):
    a, b = [(rgb(186, 162, 110), rgb(232, 216, 170)), (rgb(160, 112, 60), rgb(212, 164, 98))][var]
    return _mix(a, b, rng.random()) * rng.uniform(0.94, 1.05)


def paint_moorgrass(cv, rng):
    for i, rect in enumerate(MO_BLADE + MO_STRAW):
        n1 = streaks(rng, *px(rect), 12)

        def bladefn(u, v, i=i, n1=n1):  # flat, a pale midrib, fine veins along it; the green ones yellowing at the tip
            x = np.abs(u - 0.5) * 2
            if i < 2:
                a, b = [(rgb(64, 112, 86), rgb(112, 152, 110)), (rgb(84, 126, 62), rgb(136, 162, 76))][i]
                c = mx(mx(a, b, 0.5 + 0.3 * n1 + 0.15 * v), rgb(196, 176, 96), 0.8 * smoothstep(0.84, 1.0, v + 0.05 * n1))
                c = mx(c, rgb(150, 184, 140), 0.5 * gauss(u - 0.5, 0.05))
            else:
                a, b = [(rgb(190, 166, 112), rgb(232, 216, 170)), (rgb(162, 114, 62), rgb(210, 162, 96))][i - 2]
                c = mx(a, b, 0.5 + 0.35 * n1)
                c = mx(c, rgb(110, 84, 56), 0.5 * smoothstep(1.4, 2.0, n1 + 0.8 * np.sin(v * 37.0)))  # (spotted where it rots)
            lines = np.sin(u * 2 * math.pi * 5) ** 2
            return c * (1 - 0.07 * lines + 0.04 * x)[..., None], -1.2 * gauss(u - 0.5, 0.08) + 0.5 * lines, 0.5 if i < 2 else 0.75
        fill(cv, rect, bladefn)
    sub = cell_canvas(MO_THATCH)  # the tussock's foot: dead leaves over dead leaves, combed downwards, dark between
    w = MO_THATCH[2] - MO_THATCH[0]
    flat(sub, rgb(46, 36, 24), 0.85, nz(rng, MO_THATCH, 2.0, 2.0), 0.25)
    for k in range(1300):
        p = rng.uniform(-10, w + 10, 2)
        c = mo_straw(rng, int(rng.random() < 0.4)) * (0.5 + 0.5 * k / 1300)
        arc(sub, p, rng.normal(0, 0.9), rng.uniform(22, 56), rng.normal(0, 0.5), 1.7, c * 0.85, c, n=4, hamp=1.3, rough=0.75, taper=0.6)
    blit(cv, sub, MO_THATCH)
    for i, rect in enumerate(MO_TUFT):  # a fan of blades from the side (the lower levels')
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for k in range(40):
            a = float(np.clip(rng.normal(0, 0.3), -0.6, 0.6))
            dead = rng.random() < (0.22 if i == 0 else 0.85)
            c = mo_straw(rng, int(rng.random() < 0.3)) if dead else mo_green(rng, int(rng.random() < 0.4))
            L = (h - 2 * PAD - 8) * rng.uniform(0.55, 1.0) * (1 - 0.3 * abs(a))
            arc(sub, (w / 2 + rng.normal(0, 6), h - PAD), a, L, np.sign(a) * rng.uniform(0.15, 0.8) + rng.normal(0, 0.1), 2.7, c * (0.7 + 0.3 * k / 40), c * 1.05, hamp=1.3, rough=0.55)
        blit(cv, sub, rect)


def gr_green(rng):
    return _mix(rgb(58, 104, 36), rgb(128, 164, 62), rng.random()) * rng.uniform(0.92, 1.06)


def gr_blades(sub, rng, p, n=3, L=(10, 18), spread=0.7):
    for _ in range(n):
        c = gr_green(rng) if rng.random() > 0.12 else mo_straw(rng)
        arc(sub, np.asarray(p, float) + rng.normal(0, 2.0, 2), rng.normal(0, spread), rng.uniform(*L), rng.normal(0, 0.5), 1.5, c * 0.8, c, n=4, hamp=1.2, rough=0.5)


def paint_turf(cv, rng):
    for rect in GR_TUFT:  # short grass from the side: fine leaves, some bent over, a dead one or two
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for k in range(44):
            a = float(np.clip(rng.normal(0, 0.32), -0.7, 0.7))
            c = gr_green(rng) if rng.random() > 0.12 else mo_straw(rng)
            L = (h - 2 * PAD - 6) * rng.uniform(0.45, 1.0) * (1 - 0.35 * abs(a))
            arc(sub, (w / 2 + rng.normal(0, w * 0.13), h - PAD), a, L, np.sign(a) * rng.uniform(0.0, 0.6) + rng.normal(0, 0.15), 2.3, c * (0.65 + 0.35 * k / 44), c * 1.05, hamp=1.3, rough=0.5)
        blit(cv, sub, rect)
    sub = cell_canvas(GR_MAT)  # the turf looked down on: grazed short, mossy between
    w = GR_MAT[2] - GR_MAT[0]
    flat(sub, rgb(44, 54, 26), 0.8, nz(rng, GR_MAT, 2.0, 2.0), 0.25)
    for _ in range(1500):
        gr_blades(sub, rng, rng.uniform(-6, w + 6, 2), n=2, L=(9, 20), spread=3.14)
    blit(cv, sub, GR_MAT)
    paint_fringe(cv, rng, GR_FRINGE, lambda s, p: gr_blades(s, rng, p), 300)
    sub = cell_canvas(BOG_MAT)  # wet peat: black-brown, patches of moss (olive, ochre, a little red), dead leaves lying on it
    w = BOG_MAT[2] - BOG_MAT[0]
    flat(sub, rgb(38, 28, 20), 0.5, nz(rng, BOG_MAT, 2.0, 2.0), 0.3)
    field = fbm(rng, 48, 48, 2.4, 1.0)
    for _ in range(900):
        p = rng.uniform(-4, w + 4, 2)
        t = field[int(p[1] / w * 48) % 48, int(p[0] / w * 48) % 48]
        if t > -0.2:
            sp_head(sub, rng, p, sp_col(rng, 1, t - 0.6) * 0.82, rng.uniform(4.6, 7.0))
    for _ in range(420):
        p = rng.uniform(-8, w + 8, 2)
        c = mo_straw(rng, 1) * rng.uniform(0.6, 1.0) if rng.random() > 0.25 else rgb(120, 50, 34)
        arc(sub, p, rng.uniform(0, 6.28), rng.uniform(18, 50), rng.normal(0, 0.5), 1.5, c * 0.85, c, n=4, hamp=1.3, rough=0.7, taper=0.6)
    blit(cv, sub, BOG_MAT)

    def bog(s, p):
        if rng.random() < 0.6:
            sp_head(s, rng, p, sp_col(rng, 1, rng.normal(-0.3, 0.6)) * 0.85, rng.uniform(4.6, 7.0))
        else:
            c = mo_straw(rng, 1) if rng.random() > 0.3 else rgb(120, 50, 34)
            arc(s, p, rng.normal(0, 0.9), rng.uniform(12, 24), rng.normal(0, 0.5), 1.5, c * 0.85, c, n=4, hamp=1.2, rough=0.7)
    paint_fringe(cv, rng, BOG_FRINGE, bog, 300)


def paint_tormentil(cv, rng):
    def petal(u, v):  # clear yellow, an orange spot at its foot
        c = ramp(v, [(0.0, rgb(236, 150, 14)), (0.22, rgb(250, 204, 20)), (1.0, rgb(255, 226, 50))])
        return c * (1 - 0.05 * np.sin((u - 0.5) * 2 * math.pi * 3) ** 2)[..., None], 1.0 * gauss(u - 0.5, 0.25), 0.55
    fill(cv, TO_PETAL, petal)
    sub = cell_canvas(TO_CENTRE)
    flat(sub, rgb(226, 178, 24), 0.7)
    for k in range(16):  # its ring of stamens round the green carpels
        dot(sub, np.array([32.0, 32.0]) + _d(k * 2 * math.pi / 16) * 19, 3.0, rgb(214, 150, 20), hamp=2.0)
    dot(sub, (32.0, 32.0), 9.0, rgb(150, 168, 50), hamp=2.5)
    blit(cv, sub, TO_CENTRE)
    sub = cell_canvas(TO_FLOWER)
    c0 = np.array([32.0, 32.0])
    for k in range(4):
        e = _d(0.4 + k * math.pi / 2)
        sub.capsule(c0 + e * 4, c0 + e * 18, 4.0, 10.0, rgb(244, 180, 18), rgb(255, 224, 44), hamp=0.8, rough=0.55, shade=0.0)
    dot(sub, c0, 5.5, rgb(206, 160, 30), hamp=1.5)
    blit(cv, sub, TO_FLOWER)
    sub = cell_canvas(TO_LEAF)  # a stem leaf: three leaflets, toothed towards their ends, and its two leaf-like stipules
    p = np.array([32.0, 96 - PAD - 2])
    for a, L in ((-1.5, 28), (1.5, 28), (-0.66, 56), (0.66, 56), (0.0, 68)):
        c = _mix(rgb(52, 108, 38), rgb(98, 150, 56), rng.random())
        for f in (0.5, 0.66, 0.8):  # the teeth
            for s in (-1, 1):
                sub.leaf(p + _d(a) * L * f + _d(a + s * 1.57) * L * 0.1 * (1.3 - f), a + s * 0.5, L * 0.3 * (1.2 - f) + 3, L * 0.13, c * 0.95, hamp=1.2, rough=0.5, rib=0.0)
        sub.leaf(p, a, L, L * 0.36, c, hamp=1.6, rough=0.5, rib=0.25)
    blit(cv, sub, TO_LEAF)


def build_moorgeo_textures():
    rng = np.random.default_rng(5519)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_heather(cv, rng)
    paint_bellheather(cv, rng)
    paint_gorse(cv, rng)
    paint_rush(cv, rng)
    paint_cottongrass(cv, rng)
    paint_sphagnum(cv, rng)
    paint_moorgrass(cv, rng)
    paint_turf(cv, rng)
    paint_tormentil(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: the shrubs (ling, bell heather)
# ----------------------------------------------------------------------------------------------
dome = ag.ar_dome  # (a point on a shrub's dome: `phi` from its top, `az` round it)


def cross2(mb, base, d, L, W, c1, c2, spin, droop=0.0, rows=(3, 2), flip=False):
    """A cut-out shoot on two bent surfaces crossed along it, so that it is not a card from any side."""
    e1, e2 = perp(d, dirh(spin) + UP * 0.013)
    piece(mb, base, d, e1, L, W, c1, droop=droop, rows=rows[0], flip=flip)
    piece(mb, base, d, e2, L, W, c2, droop=0.0, rows=rows[1], flip=not flip)


def shrub_skel(seed, R, H, nmain, nshoot, flower, nfl, dead=0.0, L=(0.11, 0.17), erect=0.85):
    """Shoots ending all over a dome, each on a twig from one of the woody stems that fork up from the foot. A
    shoot is in leaf, in flower (its flowers' places along it) or, on the dead side of an old clump, bare."""
    rng = np.random.default_rng(seed)
    a0, d0 = rng.uniform(0, 6.28), rng.uniform(0, 6.28)
    sk = dict(R=R, H=H, on=fcoef(rng, (1, 2, 3), 0.14), a0=a0, dead=dead)
    maz = [a0 + 0.4 + k * 2 * math.pi / nmain + rng.normal(0, 0.15) for k in range(nmain)]
    tips = []
    for i in range(nshoot):
        phi = math.radians(5 + 85 * ((i + 0.5) / nshoot) ** 0.62)
        az = a0 + i * GA + rng.normal(0, 0.12)
        tip = dome(sk, phi, az, rng.uniform(0.82, 1.0))
        a = unit(UP * (erect + 0.5 * math.cos(phi)) + dirh(az) * math.sin(phi) * 0.75 + rng.normal(0, 0.1, 3))
        ln = rng.uniform(*L)
        base = tip - a * ln
        base[1] = max(base[1], 0.012)
        a, ln = unit(tip - base), float(np.linalg.norm(tip - base))
        bare = rng.random() < dead * (1.0 + 1.1 * math.cos(az - d0))
        kind = "bare" if bare else "flower" if (rng.random() < flower and phi < math.radians(80)) else "leaf"
        fls = [dict(f=rng.uniform(0.34, 0.97) if nfl > 8 else rng.uniform(0.74, 1.0), az=k * GA + rng.normal(0, 0.4), tilt=rng.uniform(-0.6, 0.1)) for k in range(nfl)] if kind == "flower" else []
        main = min(range(nmain), key=lambda m: abs(((az - maz[m] + math.pi) % (2 * math.pi)) - math.pi))
        tips.append(dict(p=base, a=a, L=ln, az=az, phi=phi, kind=kind, fls=fls, main=main, var=int(rng.integers(2)), spin=rng.uniform(0, 6.28), bend=rng.uniform(-0.1, 0.12)))
    mains = []
    for k in range(nmain):
        mine = [t for t in tips if t["main"] == k]
        if not mine:
            continue
        b = dirh(maz[k]) * 0.025
        M = np.mean([t["p"] for t in mine], axis=0) * [0.55, 0.5, 0.55]
        mains.append(dict(ctl=[b, b + (M - b) * [0.55, 0.12, 0.55], b + (M - b) * [0.85, 0.6, 0.85], M], r=0.005 + 0.0006 * len(mine), grey=sum(t["kind"] == "bare" for t in mine) > 0.3 * len(mine)))
        for t in mine:
            t["M"], t["grey"] = M, mains[-1]["grey"]
    sk.update(tips=tips, mains=mains)
    return sk


def shrub_far(mb, sk, mass, stem, tipfn, ntip):
    """A shrub from 15 m on: not a solid, but lobes with ragged edges (the cut-out of its inside: three sheets
    standing across each other, off its middle and of different heights, and some lying on the dome), open at the
    foot, where the stems show; some of its shoots, big, standing out of the outline. Inside the full model's box."""
    R, H, a0 = sk["R"], sk["H"], sk["a0"]
    for mn in sk["mains"]:
        b, M = mn["ctl"][0], mn["ctl"][3]
        strip(mb, b, M, mn["r"] * 3.4, unit((M - b) * [1, 0, 1]), mid_of(stem, 0.5, 0.3))
    for k in range(3):
        az = a0 + 0.5 + k * math.pi / 3 + 0.25 * math.sin(k * 2.3 + a0)
        along, nr = dirh(az), dirh(az + math.pi / 2)
        r1, r0 = (float(np.linalg.norm(dome(sk, math.radians(78), az + x)[[0, 2]])) for x in (0.0, math.pi))
        y0, top, f = (0.1, 0.2, 0.14)[k] * H, (0.86, 0.72, 0.94)[k] * H, (0.92, 0.86, 0.76)[k]
        piece(mb, along * (r1 - r0) * 0.5 + nr * R * 0.08 * (k - 1) + UP * y0, UP, nr, top - y0, (r1 + r0) * f, mass, droop=0.08 * (1 - 2 * (k % 2)), rows=3, flip=k == 1)
    for k in range(6):
        az, ph = a0 + 1.1 + k * GA, math.radians((72, 50, 30, 66, 44, 76)[k])
        lo, hi = dome(sk, ph + 0.3, az, 0.8), dome(sk, ph - 0.3, az, 0.84)
        d = unit(hi - lo)
        nr = dirh(az) * math.sin(ph) + UP * math.cos(ph)
        piece(mb, lo, d, unit(nr - d * np.dot(nr, d)), float(np.linalg.norm(hi - lo)) * 1.1, R * 0.78, mass, droop=0.16, rows=2, flip=k % 2 == 1)
    step = max(1, len(sk["tips"]) // ntip)
    for i, t in enumerate(sk["tips"]):
        if i % step == step // 2:
            e1, _ = perp(t["a"], dirh(t["az"] + 1.57) + UP * 0.01)
            piece(mb, t["p"] - t["a"] * t["L"] * 0.5, t["a"], e1, t["L"] * 1.5, t["L"] * 0.75, tipfn(t), droop=t["bend"], rows=2)


def he_cell(t):
    return HE_BARE if t["kind"] == "bare" else (HE_SPIKE if t["kind"] == "flower" else HE_SHOOT)[t["var"]]


def shrub_wood(mb, sk, lod, live, grey):
    for mn in sk["mains"]:
        ts = np.linspace(0, 1, 4) if lod == "" else [0.0, 0.5, 1.0]
        pts, _ = cubic(mn["ctl"], ts)
        cell = grey if mn["grey"] else live
        gtube(mb, pts, [mn["r"] * (1 - 0.45 * t) for t in ts], 4 if lod == "" else 3, cell if lod == "" else mid_of(cell, 0.5, 0.3), 0.0, 0.6)
    for i, t in enumerate(sk["tips"]):
        cell = grey if (t["grey"] or t["kind"] == "bare") else live
        if lod == "":
            gtube(mb, [t["M"], t["p"] + t["a"] * t["L"] * 0.1], [0.0034, 0.002], 3, cell, 0.5, 1.0)
        elif i % 4 == 0:
            strip(mb, t["M"], t["p"], 0.007, unit(np.cross(t["p"] - t["M"], dirh(t["az"] + 1.57))), mid_of(cell, 0.5, 0.7))


def shrub_inside(mb, sk, lod, mass, n=12):
    R, a0 = sk["R"], sk["a0"]
    for k in range(n):  # what is inside the outer shoots: more shoots, dark
        az, ph = a0 + k * GA, math.radians((74, 56, 34)[k % 3])
        lo, hi = dome(sk, ph + 0.3, az, 0.7), dome(sk, ph - 0.3, az, 0.72)
        d = unit(hi - lo)
        nr = dirh(az) * math.sin(ph) + UP * math.cos(ph)
        piece(mb, lo, d, unit(nr - d * np.dot(nr, d)), float(np.linalg.norm(hi - lo)) * 1.1, R * 0.66, mass, droop=0.16, rows=3 if lod == "" else 2, flip=k % 2 == 1)


def heather(sk, lod):
    mb = MeshBuilder()
    mass = HE_MASS[1 if sk["dead"] > 0.25 else 0]
    if lod == "_far":
        shrub_far(mb, sk, mass, HE_DEAD if sk["dead"] > 0.25 else HE_STEM, he_cell, 14)
        return mb
    shrub_wood(mb, sk, lod, HE_STEM, HE_DEAD)
    for i, t in enumerate(sk["tips"]):
        p, a, L = t["p"], t["a"], t["L"]
        cell = he_cell(t)
        if lod == "":
            other = cell if t["kind"] == "bare" else (HE_SPIKE if t["kind"] == "flower" else HE_SHOOT)[1 - t["var"]]
            cross2(mb, p, a, L, L * 0.4, cell, other, t["spin"], droop=t["bend"], flip=i % 2 == 1)
            e1, e2 = perp(a, dirh(t["spin"]) + UP * 0.013)
            for fl in t["fls"]:  # the flowers: small open bells standing off the spike, hanging a little
                rad = e1 * math.cos(fl["az"]) + e2 * math.sin(fl["az"])
                fd = unit(rad + a * fl["tilt"] * 0.5 - UP * 0.25)
                q = p + a * L * fl["f"] + rad * 0.003
                f1, f2 = perp(fd, a + rad * 0.01)
                s = 0.0066
                rg = ring(q + fd * s, f1, f2, s * 0.52, 3, fl["az"])
                surf(mb, [[q] * 3, rg], [[cuv(HE_FLOWER, j / 3, f) for j in range(4)] for f in (0.0, 1.0)], wrap=True, N=[[unit(x - q - fd * s * 0.3) for x in rg]] * 2)
        else:
            e1, _ = perp(a, dirh(t["spin"]) + UP * 0.013)
            piece(mb, p, a, e1, L * 1.08, L * 0.56, cell, droop=t["bend"], rows=2, flip=i % 2 == 1)
    shrub_inside(mb, sk, lod, mass)
    return mb


def bellheather(sk, lod):
    mb = MeshBuilder()
    if lod == "_far":  # some of its shoots, bigger, each a surface turned its own way; its stems as threads
        for mn in sk["mains"]:
            b, M = mn["ctl"][0], mn["ctl"][3]
            strip(mb, b, M, mn["r"] * 3.4, unit((M - b) * [1, 0, 1]), mid_of(HE_STEM, 0.5, 0.3))
        for i, t in enumerate(sk["tips"]):
            if i % 2 == 0:
                e1, _ = perp(t["a"], dirh(t["spin"]) + UP * 0.013)
                piece(mb, t["p"] - t["a"] * t["L"] * 0.15, t["a"], e1, t["L"] * 1.15, t["L"] * 0.66, BH_SPIKE if t["kind"] == "flower" else BH_SHOOT, droop=t["bend"], rows=2, flip=i % 4 == 0)
        return mb
    shrub_wood(mb, sk, lod, HE_STEM, HE_DEAD)
    for i, t in enumerate(sk["tips"]):
        p, a, L = t["p"], t["a"], t["L"]
        e1, e2 = perp(a, dirh(t["spin"]) + UP * 0.013)
        if lod == "":
            cross2(mb, p, a, L * 0.95, L * 0.36, BH_SHOOT, BH_SHOOT, t["spin"], droop=t["bend"], flip=i % 2 == 1)
            for fl in t["fls"]:  # the bells: urns, pinched at the mouth, nodding out of the shoot's top
                rad = e1 * math.cos(fl["az"]) + e2 * math.sin(fl["az"])
                fd = unit(rad * 0.9 - UP * (0.35 - 0.5 * fl["tilt"]) + a * 0.1)
                q = p + a * L * fl["f"] + rad * 0.003
                f1, f2 = perp(fd, a + rad * 0.01)
                s = 0.0095
                r1, r2 = ring(q + fd * s * 0.42, f1, f2, s * 0.36, 3, fl["az"]), ring(q + fd * s, f1, f2, s * 0.2, 3, fl["az"])
                surf(mb, [[q] * 3, r1, r2], [[cuv(BH_BELL, j / 3, f) for j in range(4)] for f in (0.0, 0.45, 1.0)], wrap=True,
                     N=[[unit(x - q - fd * s * 0.42 - fd * s * 0.2) for x in r1], [unit(x - q - fd * s * 0.42) for x in r1], [unit(x - q - fd * s * 0.9) for x in r2]])
        else:
            cell = BH_SPIKE if t["kind"] == "flower" else BH_SHOOT
            cross2(mb, p, a, L * 1.08, L * 0.5, cell, cell, t["spin"], droop=t["bend"], rows=(2, 2), flip=i % 2 == 1)
    return mb


# ----------------------------------------------------------------------------------------------
# western gorse
# ----------------------------------------------------------------------------------------------
def gorse_skel(seed, R, H, nmain, nspray, nflower, dead=0.0, k_in=0.74):
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    sk = dict(R=R, H=H, on=fcoef(rng, (1, 2, 3, 5), 0.14), a0=a0, k_in=k_in, dead=dead)
    patches = [(unit(dirh(rng.uniform(0, 6.28)) * math.sin(ph) + UP * math.cos(ph)), rng.uniform(0.35, 0.6)) for ph in rng.uniform(0.3, 1.5, int(round(dead * 12)))]
    sprays = []
    for i in range(nspray):
        phi = math.radians(3 + 89 * ((i + 0.5) / nspray) ** 0.6)
        az = a0 + i * GA + rng.normal(0, 0.12)
        out = dirh(az) * math.sin(phi) + UP * math.cos(phi)
        d = unit(out + UP * 0.25 + rng.normal(0, 0.28, 3))
        L = rng.uniform(0.12, 0.185)
        tip = dome(sk, phi, az, rng.uniform(0.86, 1.0))
        p = tip - d * L
        p[1] = max(p[1], 0.01)
        isdead = any(float(np.dot(out, c)) > math.cos(r) for c, r in patches)
        sprays.append(dict(p=p, d=unit(tip - p), L=float(np.linalg.norm(tip - p)), out=out, dead=isdead, var=int(rng.integers(2)), spin=rng.uniform(0, 6.28), bend=rng.uniform(-0.1, 0.1)))
    live = [s for s in sprays if not s["dead"]]
    flowers = []
    for i in rng.choice(len(live), size=nflower, replace=True):  # on the outer ends of the live sprays, a few together
        s = live[int(i)]
        n = unit(s["out"] + rng.normal(0, 0.35, 3))
        flowers.append(dict(c=s["p"] + s["d"] * s["L"] * rng.uniform(0.55, 0.96) + rng.normal(0, 0.012, 3), n=n, r=rng.uniform(0.0115, 0.015), roll=rng.normal(0, 0.5)))
    mains = []
    for k in range(nmain):
        az = a0 + k * 2 * math.pi / nmain + rng.normal(0, 0.2)
        top = dome(sk, math.radians(rng.uniform(25, 70)), az, 0.7)
        b = dirh(az) * 0.03
        mains.append(dict(ctl=[b, b + (top - b) * [0.5, 0.15, 0.5], b + (top - b) * [0.8, 0.6, 0.8], top], r=rng.uniform(0.009, 0.013)))
    sk.update(sprays=sprays, flowers=flowers, mains=mains)
    return sk


def dome_shell(mb, sk, cell, N, phis, k, tile=(0.3, 0.3)):
    """A shrub's inside as a skin over a smaller dome, down to the ground: laid on by how far over it a point is."""
    azs = [2 * math.pi * j / N for j in range(N)]
    P = [[dome(sk, ph, az, k) for az in azs] for ph in phis]
    P.append([p * [0.9, 0.0, 0.9] for p in P[-1]])
    run = np.cumsum([[0.0] * N] + [[float(np.linalg.norm(P[i][j] - P[i - 1][j])) for j in range(N)] for i in range(1, len(P))], axis=0)
    UV = [[(run[i][j % N] * math.cos(azs[j % N]) / tile[0] + 7.3, run[i][j % N] * math.sin(azs[j % N]) / tile[1] + 5.1) for j in range(N + 1)] for i in range(len(P))]
    tmp = MeshBuilder()
    surf(tmp, P, UV, hint=UP, wrap=True)
    tiled(mb, tmp, cell, fit=N < 16)


def pea(mb, fl):
    """A gorse flower: the standard standing, folded along its middle; the wings and keel a beak under it."""
    c, n, r = fl["c"], fl["n"], fl["r"]
    u, s = perp(n, UP + dirh(fl["roll"]) * 0.3)
    u, s = u * math.cos(fl["roll"]) + s * math.sin(fl["roll"]), s * math.cos(fl["roll"]) - u * math.sin(fl["roll"])
    uv = lambda fx, fy: cuv(GO_PETAL, fx, fy)
    L, M, Rr = c + u * r + s * (-0.62 * r) + n * 0.4 * r, c + u * 1.12 * r + n * 0.05 * r, c + u * r + s * 0.62 * r + n * 0.4 * r
    tri3(mb, [c, L, M], [uv(0.5, 0.0), uv(0.0, 1.0), uv(0.5, 0.9)], [unit(n - s * 0.6)] * 3)
    tri3(mb, [c, M, Rr], [uv(0.5, 0.0), uv(0.5, 0.9), uv(1.0, 1.0)], [unit(n + s * 0.6)] * 3)
    tipk = c + n * 0.95 * r - u * 0.12 * r
    for sg in (-1, 1):
        tri3(mb, [c, tipk, c - u * 0.5 * r + s * sg * 0.32 * r + n * 0.4 * r], [uv(0.5, 0.05), uv(0.5, 0.75), uv(0.5 + 0.5 * sg, 0.5)], [unit(n * 0.6 + s * sg + u * 0.4)] * 3)


def gorse(sk, lod):
    mb = MeshBuilder()
    N, phis = {"": (16, [0.0, 0.35, 0.7, 1.05, 1.35, 1.57]), "_mid": (10, [0.0, 0.6, 1.15, 1.57]), "_far": (6, [0.0, 1.05])}[lod]
    dome_shell(mb, sk, GO_MASS if lod == "" else mid_of(GO_MASS, 0.6 if lod == "_mid" else 0.3), N, [math.radians(x * 57.2958) for x in phis], sk["k_in"] * {"": 1.0, "_mid": 0.9, "_far": 0.94}[lod])
    if lod != "_far":
        for mn in sk["mains"]:
            ts = np.linspace(0, 1, 4) if lod == "" else [0.0, 0.5, 1.0]
            pts, _ = cubic(mn["ctl"], ts)
            gtube(mb, pts, [mn["r"] * (1 - 0.4 * t) for t in ts], 4 if lod == "" else 3, GO_STEM if lod == "" else mid_of(GO_STEM, 0.5, 0.3), 0.0, 0.8)
    step = {"": 1, "_mid": 2, "_far": max(1, len(sk["sprays"]) // 21)}[lod]
    k = {"": 1.0, "_mid": 1.35, "_far": 2.5}[lod]
    for i, sp in enumerate(sk["sprays"]):
        if i % step:
            continue
        cells = (GO_DEAD, GO_DEAD) if sp["dead"] else (GO_SPRAY[sp["var"]], GO_SPRAY[1 - sp["var"]])
        base, L = sp["p"] - sp["d"] * sp["L"] * (k - 1) * 0.6, sp["L"] * (1 + (k - 1) * 0.6)
        W = sp["L"] * k * (0.5 if not sp["dead"] else 0.4)
        if lod == "":
            cross2(mb, base, sp["d"], L, W, cells[0], cells[1], sp["spin"], droop=sp["bend"], flip=i % 2 == 1)
        else:
            e1, _ = perp(sp["d"], dirh(sp["spin"]) + UP * 0.013)
            piece(mb, base, sp["d"], e1, L, W, cells[0], droop=sp["bend"], rows=2, flip=i % 2 == 1)
    for i, fl in enumerate(sk["flowers"]):
        if lod == "":
            pea(mb, fl)
            continue
        if (lod == "_mid" and i % 3) or (lod == "_far" and i % 16):
            continue
        c, n = fl["c"], fl["n"]
        e1, e2 = perp(n, UP + dirh(i) * 0.2)
        if lod == "_far":  # a fleck of yellow
            r, cell = fl["r"] * 2.2, mid_of(GO_PETAL, 0.3, 0.7)
            tri3(mb, [c + (e1 * math.cos(a) + e2 * math.sin(a)) * r for a in (0.0, 2.1, 4.2)], [cuv(cell, 0, 0), cuv(cell, 1, 0), cuv(cell, 0.5, 1)], [n] * 3)
        else:
            r = fl["r"] * 1.6
            surf(mb, [[c - e1 * r - e2 * r, c + e1 * r - e2 * r], [c - e1 * r + e2 * r, c + e1 * r + e2 * r]], [[cuv(GO_FLOWER, 0, 1), cuv(GO_FLOWER, 1, 1)], [cuv(GO_FLOWER, 0, 0), cuv(GO_FLOWER, 1, 0)]],
                 N=[[n, n], [n, n]])
    return mb


# ----------------------------------------------------------------------------------------------
# soft rush
# ----------------------------------------------------------------------------------------------
def rush_skel(seed, H, Rb, nstem, ndead, lean=32.0):
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems = []
    for i in range(nstem):
        q, az = math.sqrt((i + 0.5) / nstem), a0 + i * GA + rng.normal(0, 0.25)
        b = dirh(az) * Rb * q
        b[1] = 0.012 * (1 - q)
        ln = math.radians(max(0.0, lean * q ** 1.2 + rng.normal(0, 5)))
        a = unit(UP * math.cos(ln) + dirh(az + rng.normal(0, 0.3)) * math.sin(ln))
        h = H * (1 - 0.3 * q * q) * rng.uniform(0.62, 1.0)
        bow = dirh(az) * rng.uniform(0.0, 0.13) * h - UP * rng.uniform(0.0, 0.05) * h
        pts = [b + a * h * t + bow * t * t for t in (0.0, 0.35, 0.7, 1.0)]
        sw = unit(np.cross(a, dirh(rng.uniform(0, 6.28)) + UP * 0.1))
        tuft = dict(f=rng.uniform(0.6, 0.8), d=unit(sw * 0.85 + a * 0.5), L=rng.uniform(0.035, 0.055), spin=rng.uniform(0, 6.28)) if rng.random() < 0.6 else None
        stems.append(dict(pts=pts, a=a, r=rng.uniform(0.0026, 0.0036), tuft=tuft, az=az, straw=rng.random() < 0.06))
    dead = []
    for i in range(ndead):  # dead ones, lying out round the foot, some broken over
        az = a0 + 1.0 + i * GA + rng.normal(0, 0.3)
        b = dirh(az) * Rb * rng.uniform(0.5, 1.05) + UP * 0.006
        el = math.radians(rng.uniform(6, 50))
        ln = H * rng.uniform(0.2, 0.48)
        d = dirh(az + rng.normal(0, 0.35)) * math.cos(el) + UP * math.sin(el)
        mid = b + d * ln * 0.55
        end = mid + unit(d - UP * rng.uniform(0.3, 1.6)) * ln * 0.45
        end[1] = max(end[1], 0.004)
        dead.append(dict(pts=[b, mid, end], az=az))
    reach = max(float(np.hypot(p[0], p[2])) for s in stems + dead for p in s["pts"])
    return dict(stems=stems, dead=dead, H=H, Rb=Rb, a0=a0, reach=reach, top=max(s["pts"][-1][1] for s in stems))


def rush(sk, lod):
    mb = MeshBuilder()
    Rb = sk["Rb"]
    if lod == "_far":  # the clump's outline on sheets standing across each other; a few stems out of it
        for k in range(3):
            az = sk["a0"] + 0.3 + k * math.pi / 3
            piece(mb, dirh(az) * 0.02 * (k - 1), UP, dirh(az + math.pi / 2), sk["top"] * (0.97 - 0.06 * k), sk["reach"] * (1.9 - 0.15 * k), RU_CLUMP[k % 2], droop=0.0, rows=3, flip=k == 1)
        for i, st in enumerate(sk["stems"]):
            if i % max(1, len(sk["stems"]) // 9) == 3:
                strip(mb, st["pts"][0], st["pts"][3] * [0.94, 0.97, 0.94], 0.012, dirh(st["az"]), mid_of(RU_STEM, 0.5, 0.6))
        disc(mb, np.array([0.0, 0.003, 0.0]), UP, Rb * 1.5, mid_of(MO_THATCH, 0.3), 5, dome=0.03, uvr=0.45)
        return mb
    disc(mb, np.array([0.0, 0.003, 0.0]), UP, Rb * 1.6, MO_THATCH if lod == "" else mid_of(MO_THATCH, 0.5), 9 if lod == "" else 5, dome=0.035, a0=sk["a0"], uvr=0.46)  # the litter at its foot
    for i, st in enumerate(sk["stems"]):
        pts, r = st["pts"], st["r"]
        cell = RU_DEAD if st["straw"] else RU_STEM
        if lod == "":
            gtube(mb, pts, [r, r * 0.86, r * 0.62, 0.0], 3, cell, 0.0, 1.0, close=True)
        else:  # a ribbon, a little wider; it faces out of the clump
            face = unit(dirh(st["az"] + (0.9 if i % 2 else -0.9)) + UP * 0.2)
            surf(mb, [[pts[0] - np.cross(st["a"], face) * r * 1.5, pts[0] + np.cross(st["a"], face) * r * 1.5], [pts[2] - np.cross(st["a"], face) * r, pts[2] + np.cross(st["a"], face) * r], [pts[3]] * 2],
                 [[cuv(mid_of(cell, 0.6, 0.5), fx, fy) for fx in (0.2, 0.8)] for fy in (0.0, 0.7, 1.0)], hint=face)
        tf = st["tuft"]
        if tf and (lod == "" or i % 2 == 0):
            j = 1 if tf["f"] < 0.7 else 2
            f = (tf["f"] - (0.35, 0.7)[j - 1]) / (0.35, 0.3)[j - 1]
            q = pts[j] + (pts[j + 1] - pts[j]) * f
            k = 1.0 if lod == "" else 1.5
            if lod == "":
                cross2(mb, q, tf["d"], tf["L"], tf["L"] * 0.66, RU_TUFT, RU_TUFT, tf["spin"], droop=0.1, rows=(2, 2))
            else:
                e1, _ = perp(tf["d"], dirh(tf["spin"]) + UP * 0.013)
                piece(mb, q, tf["d"], e1, tf["L"] * k, tf["L"] * 0.66 * k, RU_TUFT, droop=0.1, rows=2)
    for i, dd in enumerate(sk["dead"]):
        if lod == "_mid" and i % 2:
            continue
        a, m, b = dd["pts"]
        w = 0.0055 if lod == "" else 0.009
        face = unit(UP + dirh(dd["az"] + 1.57) * 0.6)
        if lod == "":
            gtube(mb, [a, m, b], [0.0028, 0.0024, 0.0012], 3, RU_DEAD, 0.1, 1.0)
        else:
            strip(mb, a, b, w, face, mid_of(RU_DEAD, 0.6, 0.6))
    return mb


# ----------------------------------------------------------------------------------------------
# moor grass, cotton grass: blades
# ----------------------------------------------------------------------------------------------
def arch(rng, p0, out, el0, el1, L, sag=0.0):
    """A blade's middle line: out of p0 at `el0` from upright, arching over to `el1` by its end, `L` long."""
    d0 = out * math.sin(el0) + UP * math.cos(el0)
    d1 = out * math.sin(el1) + UP * math.cos(el1)
    ctl = [p0, p0 + d0 * L * 0.36, p0 + d0 * L * 0.62 + d1 * L * 0.08, p0 + d0 * L * 0.62 + d1 * L * 0.38 - UP * sag]
    for c in ctl[2:]:
        c[1] = max(c[1], 0.004)
    return ctl


def blades(mb, items, lod_rows=None):
    for b in items:
        n = lod_rows or b["rows"]
        pts, tan = cubic(b["ctl"], np.linspace(0, 1, n))
        w = b["w"]
        widths = [w * x for x in np.interp(np.linspace(0, 1, n), [0.0, 0.3, 0.7, 1.0], [0.8, 1.0, 0.62, 0.06])]
        blade(mb, pts, tan, b["out"], widths, b["cell"], cols=2, fold=0.0, roll=[b["roll"] * (0.4 + 0.6 * i / (n - 1)) for i in range(n)])


def tussock_skel(seed, Rb, Hb, nblade, nhang, green, L=(0.3, 0.5)):
    rng = np.random.default_rng(seed)
    m = Mound(rng, Rb, Hb, nbump=4, lob=0.1, power=0.36, low=0.75)
    bl = []
    for i in range(nblade):
        q, th = 0.92 * math.sqrt((i + 0.5) / nblade), i * GA + rng.normal(0, 0.2)
        p0 = m.pt(q, th, lift=-0.004)
        out = dirh(math.atan2(p0[2], p0[0]) + rng.normal(0, 0.35)) if q > 0.12 else dirh(rng.uniform(0, 6.28))
        isgreen = rng.random() < green * (1.25 - 0.5 * q)  # (the fresh ones from its middle, the old outside them)
        el0 = math.radians(max(2.0, 6 + 46 * q + rng.normal(0, 9)))
        el1 = el0 + math.radians(rng.uniform(35, 85) if isgreen else rng.uniform(55, 120))
        ln = rng.uniform(*L) * (1 - 0.15 * q) * (1.0 if isgreen else 0.85)
        cell = MO_BLADE[int(rng.random() < 0.35)] if isgreen else MO_STRAW[int(rng.random() < 0.35)]
        bl.append(dict(ctl=arch(rng, p0, out, el0, el1, ln), out=out, w=rng.uniform(0.0055, 0.0085), cell=cell, rows=4, roll=rng.normal(0, 0.5), q=q, th=th, green=isgreen))
    hang = []
    for i in range(nhang):  # the old leaves, down over its foot and out onto the ground
        q, th = rng.uniform(0.45, 0.98), i * GA + rng.normal(0, 0.2)
        p0 = m.pt(q, th, lift=-0.003)
        out = dirh(math.atan2(p0[2], p0[0]) + rng.normal(0, 0.4))
        ln = rng.uniform(0.14, 0.26)
        end = p0 + out * ln * 0.85
        end[1] = rng.uniform(0.004, 0.03)
        ctl = [p0, p0 + out * ln * 0.25 + UP * ln * 0.2, p0 + out * ln * 0.6 + UP * ln * 0.05, end]
        hang.append(dict(ctl=ctl, out=out, w=rng.uniform(0.005, 0.008), cell=MO_STRAW[int(rng.random() < 0.5)], rows=3, roll=rng.normal(0, 0.6)))
    ends = np.array([cubic(b["ctl"], [0.7, 1.0])[0] for b in bl + hang]).reshape(-1, 3)
    return dict(m=m, blades=bl, hang=hang, green=green, reach=float(np.hypot(ends[:, 0], ends[:, 2]).max()), top=float(ends[:, 1].max()), Rb=Rb, Hb=Hb)


def tussock(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (14, [0.0, 0.3, 0.55, 0.78, 0.93, 1.0]), "_mid": (8, [0.0, 0.5, 0.9, 1.0]), "_far": (6, [0.0, 0.7, 1.0])}[lod]
    m.shell(mb, MO_THATCH if lod == "" else mid_of(MO_THATCH, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.2, 0.2), rim=0.97)
    if lod == "":
        blades(mb, sk["blades"])
        blades(mb, sk["hang"])
        return mb
    # The blades in fans (a cut-out): each lying along the blades it stands for, arching with them, turned about
    # its length so that no two are in one plane; as much air in it as there is between the blades.
    n = 54 if lod == "_mid" else 9
    rng = np.random.default_rng(77)
    nh = 14 if lod == "_mid" else 5
    for i in range(nh):  # (the old leaves, down over its foot)
        th = i * 2 * math.pi / nh + 0.4
        out = dirh(th)
        d = unit(out + UP * 0.45)
        piece(mb, m.pt(0.35, th, lift=-0.01), d, unit(UP - d * np.dot(UP, d)), sk["Rb"] * 1.9, sk["Rb"] * (1.5 if lod == "_mid" else 2.6), MO_TUFT[1], droop=0.62, rows=3, flip=i % 2 == 1)
    k = 0.9 if lod == "_far" else 1.0
    for i in range(n):
        q, th = 0.9 * math.sqrt((i + 0.5) / n), i * GA
        p0 = m.pt(q * 0.8, th, lift=-0.01)
        out = dirh(th)
        el = math.radians(8 + 50 * q)
        d = out * math.sin(el) + UP * math.cos(el)
        nr = UP * math.sin(el) - out * math.cos(el)
        side = np.cross(d, nr)
        tw = rng.uniform(-0.8, 0.8)
        nr = nr * math.cos(tw) + side * math.sin(tw)
        ln = (0.36 + 0.1 * rng.random()) * (sk["top"] / 0.42) ** 0.5 * (1.15 if lod == "_far" else 1.0) * k
        isgreen = rng.random() < sk["green"] * (1.25 - 0.5 * q)
        piece(mb, p0, d, nr, ln, ln * (0.62 if lod == "_mid" else 0.8), MO_TUFT[0 if isgreen else 1], droop=0.3 + 0.25 * q, rows=3, flip=i % 2 == 1)
    return mb


def cottongrass_skel(seed, R, ntuft, nleaf, nstalk):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, 0.03, nbump=5, lob=0.22, power=0.5, low=0.55)
    tufts, leaves = [], []
    for t in range(ntuft):
        q, th = 0.8 * math.sqrt((t + 0.5) / ntuft), t * GA + rng.normal(0, 0.3)
        c = m.pt(q, th)
        tufts.append(dict(c=c, spin=rng.uniform(0, 6.28), h=rng.uniform(0.22, 0.34)))
        for j in range(nleaf):
            out = dirh(j * GA + rng.normal(0, 0.3))
            p0 = c + out * 0.012 * math.sqrt(j) - UP * 0.004
            el0 = math.radians(max(2.0, 5 + 28 * j / nleaf + rng.normal(0, 8)))
            leaves.append(dict(ctl=arch(rng, p0, out, el0, el0 + math.radians(rng.uniform(20, 95)), rng.uniform(0.2, 0.4)), out=out, w=rng.uniform(0.007, 0.0105), cell=CG_LEAF, rows=4,
                               roll=rng.normal(0, 0.5)))
    stalks = []
    for s in range(nstalk):
        t = tufts[s % ntuft]
        b = t["c"] + dirh(rng.uniform(0, 6.28)) * 0.015
        h = rng.uniform(0.3, 0.5)
        lean = dirh(rng.uniform(0, 6.28)) * rng.uniform(0.02, 0.16)
        pts = [b, b + (UP + lean * 0.5) * h * 0.4, b + (UP + lean) * h * 0.78, b + (UP + lean * 1.7) * h + UP * -0.01 * 0]
        heads = []
        for k in range(int(rng.integers(2, 5))):  # the spikelets on their thin stalks, hanging from its top: each a nodding tuft of cotton
            hz = rng.uniform(0, 6.28) if k else math.atan2(lean[2], lean[0])
            pd = unit(dirh(hz) * 0.8 + UP * rng.uniform(-0.3, 0.5))
            pe = pts[3] + pd * rng.uniform(0.014, 0.034)
            dd = unit(dirh(hz) * rng.uniform(0.5, 0.9) - UP * rng.uniform(0.35, 1.0))
            heads.append(dict(pe=pe, d=dd, L=rng.uniform(0.036, 0.048), spin=rng.uniform(0, 6.28)))
        stalks.append(dict(pts=pts, heads=heads))
    return dict(m=m, tufts=tufts, leaves=leaves, stalks=stalks)


def cottongrass(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (16, [0.0, 0.3, 0.55, 0.75, 0.88, 0.95]), "_mid": (10, [0.0, 0.45, 0.8, 0.95]), "_far": (7, [0.0, 0.6, 0.95])}[lod]
    m.shell(mb, BOG_MAT if lod == "" else mid_of(BOG_MAT, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.3 * LOOSE[lod], 0.3 * LOOSE[lod]))
    m.fringe(mb, [BOG_FRINGE, SP_FRINGE[1]], 16, lod, q0=0.8, reach=(1.04, 1.16))
    if lod == "":
        blades(mb, sk["leaves"])
    else:
        for i, t in enumerate(sk["tufts"]):
            if lod == "_far" and i % 2:
                continue
            k = 1.0 if lod == "_mid" else 1.35
            for j in range(2 if lod == "_mid" else 1):
                az = t["spin"] + j * math.pi / 3
                lean = unit(UP + dirh(az + 1.57) * 0.25 * (j - 1))
                piece(mb, t["c"] - UP * 0.005, lean, dirh(az), t["h"] * 1.05 * k, t["h"] * 0.95 * k, CG_TUFT, droop=0.1 * (j - 1), rows=3 if lod == "_mid" else 2, flip=(i + j) % 2 == 1)
    for i, st in enumerate(sk["stalks"]):
        pts = st["pts"]
        if lod == "":
            gtube(mb, pts, [0.0022, 0.002, 0.0017, 0.0014], 3, CG_STALK, 0.0, 1.0)
        elif lod == "_mid":
            strip(mb, pts[0], pts[2], 0.006, dirh(i * 1.3), mid_of(CG_STALK, 0.5))
            strip(mb, pts[2], pts[3], 0.005, dirh(i * 1.3), mid_of(CG_STALK, 0.5))
        elif i % 2 == 0:
            strip(mb, pts[0], pts[3], 0.009, dirh(i * 1.3), mid_of(CG_STALK, 0.5))
        for k, hd in enumerate(st["heads"]):
            pe, d, L = hd["pe"], hd["d"], hd["L"]
            e1, e2 = perp(d, dirh(hd["spin"]) + UP * 0.013)
            if lod == "":
                strip(mb, pts[3], pe, 0.0022, e1, CG_STALK, 0.6, 1.0)
                spindle(mb, pe, pe + d * L * 0.9, L * 0.3, 4, CG_COTTON, fat=0.6)  # the cotton's body; its loose hairs on two crossed surfaces
                cross2(mb, pe, d, L * 1.35, L * 1.25, CG_WISP, CG_WISP, hd["spin"], droop=0.12, rows=(2, 2))
            elif lod == "_mid" or (k == 0 and i % 2 == 0):
                kk = 1.0 if lod == "_mid" else 1.5
                piece(mb, pe - d * L * 0.3 * (kk - 1), d, e1, L * 1.35 * kk, L * 1.25 * kk, CG_WISP, droop=0.12, rows=2)
                if lod == "_mid" and k == 0:
                    piece(mb, pe, d, e2, L * 1.35, L * 1.25, CG_WISP, droop=0.0, rows=2)
    return mb


# ----------------------------------------------------------------------------------------------
# sphagnum
# ----------------------------------------------------------------------------------------------
def sphagnum_skel(seed, R, H, kind, npillow, nbump, nblade):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, H, nbump=nbump, lob=0.2, power=0.5, low=0.42)
    pil = [dict(q=0.86 * math.sqrt(rng.random()), th=rng.uniform(0, 6.28), r=R * rng.uniform(0.05, 0.11), other=rng.random() < 0.22, spin=rng.uniform(0, 6.28), k=rng.uniform(0.35, 0.7)) for _ in range(npillow)]
    bl = []
    for i in range(nblade):  # a few sedge leaves grown up through it
        p0 = m.pt(0.85 * math.sqrt(rng.random()), rng.uniform(0, 6.28), lift=-0.004)
        out = dirh(rng.uniform(0, 6.28))
        el0 = math.radians(rng.uniform(5, 40))
        bl.append(dict(ctl=arch(rng, p0, out, el0, el0 + math.radians(rng.uniform(20, 80)), rng.uniform(0.06, 0.12)), out=out, w=rng.uniform(0.004, 0.006),
                       cell=(MO_STRAW[1], CG_LEAF, MO_BLADE[1])[i % 3], rows=3, roll=rng.normal(0, 0.5)))
    return dict(m=m, kind=kind, pil=pil, blades=bl)


def sphagnum(sk, lod):
    mb = MeshBuilder()
    m, kind = sk["m"], sk["kind"]
    N, qs = {"": (36, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.69, 0.77, 0.84, 0.9, 0.95]), "_mid": (16, [0.0, 0.25, 0.5, 0.7, 0.86, 0.95]), "_far": (8, [0.0, 0.5, 0.82, 0.95])}[lod]
    cell = SP_SKIN[kind]
    m.shell(mb, cell if lod == "" else mid_of(cell, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.21 * LOOSE[lod], 0.25 * LOOSE[lod]))
    m.fringe(mb, [SP_FRINGE[kind]], 24, lod, q0=0.84, reach=(1.02, 1.1))
    if lod == "_far":
        blades(mb, sorted(sk["blades"], key=lambda b: -max(c[1] for c in b["ctl"]))[:2])  # (the tallest: the box is theirs)
        return mb
    for i, pl in enumerate(sk["pil"]):  # the small pillows on the big ones
        if lod == "_mid" and i % 3:
            continue
        p = m.pt(pl["q"], pl["th"])
        n = unit(m.normal(p) + UP * 0.8)
        r = pl["r"] * (1.0 if lod == "" else 1.4)
        c = SP_SKIN[1 - kind if pl["other"] else kind]
        disc(mb, p - n * r * 0.3, n, r, mid_of(c, 0.42, 0.25 + 0.5 * ((i * 0.618) % 1.0)), 7 if lod == "" else 5, dome=r * (0.3 + pl["k"]), a0=pl["spin"], hint=dirh(pl["spin"]), uvr=0.46)
    blades(mb, sk["blades"] if lod == "" else sk["blades"][::3])
    return mb


# ----------------------------------------------------------------------------------------------
# tormentil
# ----------------------------------------------------------------------------------------------
def tormentil_skel(seed, R, nstem, ngrass, nflower):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, 0.012, nbump=3, lob=0.2, power=0.5, low=0.7)
    grass = []
    for i in range(ngrass):
        q, th = 0.93 * math.sqrt((i + 0.5) / ngrass), i * GA + rng.normal(0, 0.3)
        grass.append(dict(p=m.pt(q, th, lift=-0.003), d=unit(UP + rng.normal(0, 0.22, 3) * [1, 0, 1]), h=rng.uniform(0.04, 0.085) * (1 - 0.3 * q * q), spin=rng.uniform(0, 6.28), var=int(rng.integers(2))))
    stems, nodes = [], []
    for s in range(nstem):  # the stems sprawl out from the rootstock over the turf, forking, their ends rising
        hd, L = s * 2 * math.pi / nstem + rng.normal(0, 0.25), R * rng.uniform(0.55, 0.92)
        rise = rng.uniform(0.02, 0.07)
        pts = [np.array([0.0, 0.02, 0.0])]
        for j in range(1, 6):
            hd += rng.normal(0, 0.28)
            p = pts[-1] + dirh(hd) * L / 5
            p[1] = 0.03 + rise * (j / 5) ** 2 + rng.normal(0, 0.004)
            pts.append(p)
            lvs = [dict(d=unit(dirh(hd + da + rng.normal(0, 0.25)) + UP * rng.uniform(0.0, 0.5)), L=rng.uniform(0.02, 0.028) * (1.1 - 0.06 * j)) for da in (-1.7, 0.0, 1.7, 3.1)[:3 + (j % 2)]]
            nodes.append(dict(p=p, hd=hd, leaves=lvs, j=j))
        stems.append(dict(pts=pts))
    flowers = []
    for i in rng.choice([k for k, nd in enumerate(nodes) if nd["j"] >= 2], size=nflower, replace=False):
        nd = nodes[int(i)]
        lean = rng.normal(0, 0.3, 3) * [1, 0, 1] + dirh(nd["hd"]) * 0.3
        c = nd["p"] + unit(UP + lean) * rng.uniform(0.022, 0.05)
        flowers.append(dict(b=nd["p"], c=c, n=unit(UP + lean * rng.uniform(0.2, 1.1)), r=rng.uniform(0.0068, 0.0082), spin=rng.uniform(0, 6.28), cup=rng.uniform(0.05, 0.3)))
    return dict(m=m, grass=grass, stems=stems, nodes=nodes, flowers=flowers)


def tormentil(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (16, [0.0, 0.35, 0.62, 0.82, 0.94]), "_mid": (10, [0.0, 0.5, 0.94]), "_far": (7, [0.0, 0.6, 0.94])}[lod]
    m.shell(mb, GR_MAT if lod == "" else mid_of(GR_MAT, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.14 * LOOSE[lod], 0.14 * LOOSE[lod]))
    m.fringe(mb, [GR_FRINGE], 16, lod, q0=0.8, reach=(1.04, 1.14))
    step, k = {"": (1, 1.0), "_mid": (3, 1.5), "_far": (15, 2.4)}[lod]
    for i, g in enumerate(sk["grass"]):
        if i % step:
            continue
        c = GR_TUFT[g["var"]]
        if lod == "":
            cross2(mb, g["p"], g["d"], g["h"], g["h"] * 0.8, c, GR_TUFT[1 - g["var"]], g["spin"], droop=0.1, rows=(2, 2), flip=i % 2 == 1)
        else:
            e1, _ = perp(g["d"], dirh(g["spin"]) + UP * 0.013)
            piece(mb, g["p"], g["d"], e1, g["h"] * (1 + 0.3 * (k - 1)), g["h"] * 0.8 * k, c, droop=0.1, rows=2, flip=i % 2 == 1)
    if lod != "_far":
        for st in sk["stems"]:
            if lod == "":
                gtube(mb, st["pts"], [0.0015 - 0.00012 * j for j in range(6)], 3, GO_STEM, 0.3, 1.0)
            else:
                strip(mb, st["pts"][0], st["pts"][3], 0.004, UP, mid_of(GO_STEM, 0.5, 0.8))
                strip(mb, st["pts"][3], st["pts"][5], 0.004, UP, mid_of(GO_STEM, 0.5, 0.8))
        for i, nd in enumerate(sk["nodes"]):
            for j, lf in enumerate(nd["leaves"]):
                if lod == "_mid" and (i + j) % 3:
                    continue
                kk = 1.0 if lod == "" else 1.7
                d = lf["d"]
                piece(mb, nd["p"], d, unit(UP - d * np.dot(UP, d) + dirh(i + j) * 0.2), lf["L"] * kk, lf["L"] * 0.72 * kk, TO_LEAF, droop=0.18, rows=2)
    for i, fl in enumerate(sk["flowers"]):
        if lod == "_far" and i % 2:
            continue
        c, n, r = fl["c"], fl["n"], fl["r"]
        e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.013)
        if lod == "":
            strip(mb, fl["b"], c, 0.0016, e1, GO_STEM, 0.6, 1.0)
            for k4 in range(4):  # four petals, each notched at its end (two triangles, the notch between them)
                a = k4 * math.pi / 2
                e, sd = e1 * math.cos(a) + e2 * math.sin(a), e2 * math.cos(a) - e1 * math.sin(a)
                b, lift = c + e * r * 0.14, n * r * fl["cup"]
                Lp, Mp, Rp = c + e * r - sd * r * 0.5 + lift, c + e * r * 0.86 + lift * 0.8, c + e * r + sd * r * 0.5 + lift
                nn = unit(n - e * 0.25)
                tri3(mb, [b, Lp, Mp], [cuv(TO_PETAL, 0.5, 0.0), cuv(TO_PETAL, 0.0, 1.0), cuv(TO_PETAL, 0.5, 0.85)], [nn, unit(nn - sd * 0.3), nn])
                tri3(mb, [b, Mp, Rp], [cuv(TO_PETAL, 0.5, 0.0), cuv(TO_PETAL, 0.5, 0.85), cuv(TO_PETAL, 1.0, 1.0)], [nn, nn, unit(nn + sd * 0.3)])
            disc(mb, c + n * 0.0004, n, r * 0.3, TO_CENTRE, 5, dome=r * 0.12, hint=e1, uvr=0.46)
        else:  # the whole flower looked down on
            kk = 1.25 if lod == "_mid" else 1.6
            if lod == "_far":
                c = fl["b"] + (c - fl["b"]) * 0.5
            if lod == "_mid":
                strip(mb, fl["b"], c, 0.004, e1, mid_of(GO_STEM, 0.4, 0.8))
            cell = TO_FLOWER if lod == "_mid" else mid_of(TO_FLOWER, 0.85)
            surf(mb, [[c - (e1 + e2) * r * kk, c + (e1 - e2) * r * kk], [c - (e1 - e2) * r * kk, c + (e1 + e2) * r * kk]], [[cuv(cell, 0, 0), cuv(cell, 1, 0)], [cuv(cell, 0, 1), cuv(cell, 1, 1)]],
                 N=[[n, n], [n, n]])
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "heathergeo_0": (shrub_skel, heather, 9101, dict(R=0.3, H=0.42, nmain=7, nshoot=92, flower=0.62, nfl=9)),
    "heathergeo_1": (shrub_skel, heather, 9112, dict(R=0.27, H=0.27, nmain=6, nshoot=84, flower=0.3, nfl=9, dead=0.5, L=(0.09, 0.14), erect=0.6)),
    "bellheathergeo_0": (shrub_skel, bellheather, 9201, dict(R=0.17, H=0.27, nmain=5, nshoot=56, flower=0.65, nfl=6, L=(0.1, 0.15), erect=1.0)),
    "gorsegeo_0": (gorse_skel, gorse, 9301, dict(R=0.42, H=0.5, nmain=6, nspray=230, nflower=130)),
    "gorsegeo_1": (gorse_skel, gorse, 9312, dict(R=0.33, H=0.36, nmain=5, nspray=150, nflower=45, dead=0.5, k_in=0.66)),
    "rushgeo_0": (rush_skel, rush, 9401, dict(H=0.86, Rb=0.12, nstem=110, ndead=44, lean=23.0)),
    "rushgeo_1": (rush_skel, rush, 9412, dict(H=0.58, Rb=0.1, nstem=76, ndead=50, lean=30.0)),
    "cottongrassgeo_0": (cottongrass_skel, cottongrass, 9501, dict(R=0.34, ntuft=12, nleaf=13, nstalk=14)),
    "sphagnumgeo_0": (sphagnum_skel, sphagnum, 9601, dict(R=0.4, H=0.2, kind=0, npillow=46, nbump=10, nblade=16)),
    "sphagnumgeo_1": (sphagnum_skel, sphagnum, 9612, dict(R=0.5, H=0.09, kind=1, npillow=60, nbump=13, nblade=22)),
    "tussockgeo_0": (tussock_skel, tussock, 9701, dict(Rb=0.15, Hb=0.17, nblade=250, nhang=110, green=0.72, L=(0.22, 0.36))),
    "tussockgeo_1": (tussock_skel, tussock, 9712, dict(Rb=0.14, Hb=0.14, nblade=210, nhang=150, green=0.1, L=(0.2, 0.34))),
    "tormentilgeo_0": (tormentil_skel, tormentil, 9801, dict(R=0.16, nstem=8, ngrass=120, nflower=20)),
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


ATLASES = {ATLAS: build_moorgeo_textures}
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
    # What they are for: ling's flowers pale mauve-pink and bell heather's magenta; gorse and tormentil yellow; the
    # rush green and its dead stems straw; the cotton white; one moss red and the other green-gold; the moor
    # grass blue-green, its dead leaves bleached.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    cm = lambda r: wg.cell_mean(r, alb, mask)
    hf, bb, gp, tp, rs, rd, ct = cm(HE_FLOWER), cm(BH_BELL), cm(GO_PETAL), cm(TO_PETAL), cm(RU_STEM), cm(RU_DEAD), cm(CG_COTTON)
    s0, s1, mg, ms, gs = cm(SP_SKIN[0]), cm(SP_SKIN[1]), cells_mean(MO_BLADE, alb, mask), cells_mean(MO_STRAW, alb, mask), cells_mean(GO_SPRAY, alb, mask)
    for what, m, good in (("ling flower", hf, hf[0] > 190 and hf[2] > hf[1] * 1.15 and hf[1] > 130), ("bell heather bell", bb, bb[0] > 170 and bb[1] < 70 and bb[2] > 120),
                          ("gorse petal", gp, gp[0] > 235 and gp[1] > 180 and gp[2] < 60), ("tormentil petal", tp, tp[0] > 235 and tp[1] > 190 and tp[2] < 80),
                          ("gorse spines", gs, gs[1] > gs[0] * 1.2 and gs.sum() < 300), ("rush stem", rs, rs[1] > rs[0] * 1.2 and rs[1] > rs[2] * 1.8),
                          ("dead rush stem", rd, rd[0] > 170 and rd[0] > rd[1] > rd[2]), ("cotton", ct, ct.min() > 225),
                          ("red sphagnum", s0, s0[0] > s0[1] * 1.6), ("green sphagnum", s1, s1[1] > s1[0] and s1[1] > s1[2] * 2),
                          ("moor grass blade", mg, mg[1] > mg[0] * 1.25 and mg[2] > 70), ("dead moor grass", ms, ms[0] > 180 and ms[0] > ms[1] > ms[2])):
        print("%-18s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"heathergeo": (-58, 16), "bellheathergeo": (-58, 16), "gorsegeo": (-58, 16), "rushgeo": (-58, 12), "cottongrassgeo": (-58, 18), "sphagnumgeo": (-58, 26), "tussockgeo": (-58, 16),
        "tormentilgeo": (-58, 32)}
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("heathergeo_0", "heathergeo_1"), 14, 0.08), (("bellheathergeo_0", "tormentilgeo_0"), 22, 0.05), (("gorsegeo_0", "gorsegeo_1"), 14, 0.1), (("rushgeo_0", "rushgeo_1"), 12, 0.1),
    (("cottongrassgeo_0",), 16, 0.1), (("tussockgeo_0", "tussockgeo_1"), 14, 0.08), (("sphagnumgeo_0", "sphagnumgeo_1"), 26, 0.08),
]


def moor(sc):
    """Wet black peat under them."""
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.075, 0.06, 0.045, 1)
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
        path = "/tmp/moorgeo_row_%s.png" % kinds[0]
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
    if os.path.isdir(os.path.dirname(LINEUP_COPY)):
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
        build_moorgeo_textures()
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
        bu.PLANTS, wg.woodland = PLANTS, moor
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
