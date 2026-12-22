# build_meadowgeo.py - the flowers of short grazed turf (the British coast and coast path, the Norwegian fjord
# meadows) as real geometry, for where the rider is close enough (1 to 10 m, at a cyclist's eye height) to see a
# picture on a card for what it is. After photographs of each (thrift in flower and gone over, sea campion on a
# rock, a meadow buttercup's leaf and flower, white clover in a lawn, red clover in a meadow, bird's-foot trefoil):
#   thriftgeo_0/1       thrift, sea pink (Armeria maritima): a cushion 0.2 - 0.35 m across, a dense tuft of narrow
#                       grass-like dark green leaves; many leafless stalks, 10 - 20 cm, each with a round pink
#                       pompom head over its papery brown sheath. _1 a bigger cushion, some heads faded brown.
#   seacampiongeo_0     sea campion (Silene uniflora): a low sprawl, 0.3 - 0.4 m, of grey-green waxy pointed leaves
#                       in pairs; white flowers, five petals each cut in two, the inflated purple-veined bladder
#                       (the calyx) behind each.
#   buttercupgeo_0/1    meadow buttercup (Ranunculus acris): deeply cut leaves low down on long stalks; branching
#                       stems, 30 - 60 cm, a glossy butter-yellow cup of five petals at each end. _1 a looser patch
#                       of several plants.
#   clovergeo_0/1       _0 white clover (Trifolium repens): a patch 0.5 m across lying in the turf, its trefoil
#                       leaves (many with the pale chevron), white globe heads on short stalks. _1 red clover
#                       (Trifolium pratense): a clump 15 - 30 cm tall, larger pointed leaflets, pink-purple heads.
#   trefoilgeo_0        bird's-foot trefoil (Lotus corniculatus): a sprawl 0.3 m across in short grass, small
#                       leaves, clusters of yellow pea flowers, their buds and tips orange-red.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump
# (the airy ones' far level, an outline drawn solid, sits inside the box: see INSIDE):
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "meadowgeo". Skins the geometry is wrapped in (stalks, petals, the heads' florets, the bladder: opaque,
# the shape is the mesh's), and cut-out cells where the detail is finer than triangles can afford: a tuft of
# thrift's leaves, a campion shoot, a buttercup leaf, a clover leaf, a trefoil shoot, a tuft of turf; and, for the
# lower levels, whole flowers and heads.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_meadowgeo.py              # textures + models + check + previews
#     python3 -I tools/plants/build_meadowgeo.py textures     # only the atlas
#     python3 -I tools/plants/build_meadowgeo.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_meadowgeo.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_meadowgeo.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_meadowgeo.py lineup       # only the line-up
#     python3 -I tools/plants/build_meadowgeo.py models previews thriftgeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{thriftgeo_0/1,seacampiongeo_0,buttercupgeo_0/1,clovergeo_0/1,trefoilgeo_0}{,_mid,_far}.glb
#     game/assets/plants/textures/meadowgeo_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, meadowgeo_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_moorgeo.py and build_fjordgeo.py (whose blades, fans and leaves these are made with),
# build_alpinegeo.py and build_woodgeo.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION,
# NORMAL, TEXCOORD_0, material "plant:meadowgeo", no images embedded, baseColorFactor = mean linear colour of the
# atlas's opaque texels, DirectX normal maps, UVs inside [0,1] and kept inside their cells (the lower levels' skins
# to a smaller middle). Smooth normals. What lies on the ground (the cushion, the mats, the turf) touches y = 0 all
# across its footprint. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
import build_alpinegeo as ag  # noqa: E402  (Mound, tiled(), the fringes)
import build_moorgeo as mg  # noqa: E402  (arc(), stem_skin(), the turf's blades, cross2())
import build_fjordgeo as fg  # noqa: E402  (palmate(), pad(): a palmate leaf painted and on its dish)
from build_plants import Canvas, MeshBuilder, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import PAD, _d, blit, cell_canvas, cubic, cuv, dirh, disc, fill, gauss, gtube, mid_of, perp, piece, ramp, ring, strip, surf  # noqa: E402
from build_woodfloor2 import mx, px, streaks  # noqa: E402
from build_alpinegeo import Mound, dot, flat, nz, paint_fringe, tri3  # noqa: E402
from build_moorgeo import arc, cross2, stem_skin  # noqa: E402
from build_fjordgeo import LEAF_FY, pad, palmate  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "meadowgeo"
LINEUP_COPY = "/mnt/project-files/meadowgeo-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LOOSE = {"": 1.0, "_mid": 2.4, "_far": 4.0}  # (how much bigger a mound's skin is laid on at the lower levels: their big triangles each inside one tile of it)
LODS = ("", "_mid", "_far")
NEAR = {"thriftgeo": (1000, 3000), "seacampiongeo": (1000, 3000), "buttercupgeo": (1000, 3000), "clovergeo": (1000, 3000), "trefoilgeo": (1000, 3000)}
FLAT = ("thriftgeo", "seacampiongeo", "clovergeo_0", "trefoilgeo")  # (these lie on the ground: their lowest points are at y = 0 all across them)
INSIDE = ("buttercupgeo", "clovergeo_1")  # (their far level is smaller than the full model's box, as an airy plant's solid outline is: inside it, not filling it)
MOUND = FLAT  # (... but under their middle, where they are a mound)


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Skins (opaque; a cell's bottom is the part's base). Stalks: thrift's (leafless, drying towards the head), a green
# herb's (buttercup, clover, campion, trefoil). Petals: sea campion's white, a buttercup's yellow, a trefoil's
# (orange-red at its foot) and its red bud. The campion's bladder; a buttercup's middle.
TH_STALK = (0, 0, 32, 160)
HB_STEM = (32, 0, 64, 160)
SC_PETAL = (64, 0, 112, 80)
BC_PETAL = (64, 80, 112, 160)
TF_PETAL = (112, 0, 160, 80)
TF_BUD = (112, 80, 160, 160)
SC_CALYX = (160, 0, 224, 96)
BC_CENTRE = (160, 96, 224, 160)
# The heads' florets, wrapped round a ball (the sheath or the stalk's end at the bottom): thrift in flower and
# faded; white clover; red clover.
TH_HEAD = (224, 0, 320, 96)
TH_DEAD = (320, 0, 416, 96)
WC_HEAD = (416, 0, 512, 96)
RC_HEAD = (512, 0, 608, 96)
# Cut out, for the lower levels: the heads from the side (thrift, thrift faded, white clover, red clover); a
# campion flower and a buttercup looked into; a cluster of trefoil flowers looked down on.
TH_FLOWER = (224, 96, 288, 160)
TH_FLOWERD = (288, 96, 352, 160)
SC_FLOWER = (352, 96, 416, 160)
BC_FLOWER = (416, 96, 480, 160)
WC_FLOWER = (480, 96, 544, 160)
RC_FLOWER = (544, 96, 608, 160)
TF_FLOWER = (608, 0, 704, 96)
# Leaves, cut out: a trefoil's (five leaflets, its base at the bottom); white clover's three leaflets looked down
# on (with and without the chevron) and red clover's (pointed), the stalk's end in the cell's middle.
TF_LEAF = (608, 96, 672, 160)
WC_LEAF = [(704, 0, 800, 96), (800, 0, 896, 96)]
RC_LEAF = (896, 0, 1024, 128)
# Cut out (the base at the bottom): a tuft of thrift's leaves from the side; a campion shoot; a trefoil shoot; a
# tuft of turf. A buttercup's stem leaf (the stalk's end at LEAF_FY of the cell, as its basal leaves).
TH_TUFT = [(0, 160, 128, 320), (128, 160, 256, 320)]
SC_SHOOT = [(256, 160, 352, 320), (352, 160, 448, 320)]
TF_SHOOT = [(448, 160, 544, 320), (544, 160, 640, 320)]
GR_TUFT = [(640, 160, 736, 320), (736, 160, 848, 320)]
BC_UPPER = (848, 160, 1008, 320)
# Looked down on (opaque, mirrored: they tile): thrift's cushion, campion's leaves massed, a mat of clover, turf.
TH_CUSHION = (0, 320, 192, 512)
SC_MAT = (192, 320, 384, 512)
WC_MAT = (384, 320, 576, 512)
GR_MAT = (576, 320, 768, 512)
BC_LEAF = [(768, 320, 928, 480), (768, 480, 928, 640)]
# Fringes, cut out (solid at the bottom, thinning to nothing at the top): each of the four's edge.
TH_FRINGE = (0, 512, 192, 576)
SC_FRINGE = (192, 512, 384, 576)
WC_FRINGE = (384, 512, 576, 576)
GR_FRINGE = (576, 512, 768, 576)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def th_green(rng):
    return _mix(rgb(38, 76, 40), rgb(86, 122, 60), rng.random()) * rng.uniform(0.9, 1.08)


def th_pink(rng):
    return _mix(rgb(212, 108, 156), rgb(240, 166, 200), rng.random())


def th_brown(rng):
    return _mix(rgb(142, 106, 74), rgb(210, 182, 148), rng.random())


def th_leaves(sub, rng, p, n=4, L=(14, 26), spread=0.9):
    for _ in range(n):
        c = th_green(rng) if rng.random() > 0.1 else th_brown(rng) * 0.85
        arc(sub, np.asarray(p, float) + rng.normal(0, 1.5, 2), rng.normal(0, spread), rng.uniform(*L), rng.normal(0, 0.4), 1.9, c * 0.8, c, n=4, hamp=1.3, rough=0.5)


def florets(sub, rng, n, pos, col, eye, r=6.5):
    """Small five-petalled flowers packed together: what a thrift head's surface is."""
    for _ in range(n):
        p, c, a0 = np.asarray(pos(), float), col(), rng.uniform(0, 6.28)
        for k in range(5):
            sub.leaf(p, a0 + k * 1.2566, r, r * 0.66, c * rng.uniform(0.92, 1.06), hamp=1.4, rough=0.6, rib=0.0)
        dot(sub, p, r * 0.2, eye, hamp=1.8)


def paint_thrift(cv, rng):
    stem_skin(cv, rng, TH_STALK, [(0.0, rgb(92, 114, 58)), (0.55, rgb(118, 132, 70)), (1.0, rgb(152, 130, 86))], k=10, amp=0.08, rough=0.55)
    for rect, side, tone, base, eye in ((TH_HEAD, TH_FLOWER, th_pink, rgb(190, 90, 136), rgb(248, 220, 234)), (TH_DEAD, TH_FLOWERD, th_brown, rgb(112, 84, 60), rgb(120, 92, 66))):
        col = lambda tone=tone: tone(rng)
        sub = cell_canvas(rect)  # round the ball: florets all over it, the papery sheath's scales at the bottom
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        flat(sub, base, 0.7, nz(rng, rect, 2.0, 2.0), 0.15)
        florets(sub, rng, 250, lambda: rng.uniform(-3, w + 3, 2), col, eye)
        for x in np.arange(2.0, w, 5.0):
            sub.leaf((x + rng.normal(0, 1.0), h + 2.0), rng.normal(0, 0.3), rng.uniform(11, 16), 7, _mix(rgb(150, 112, 78), rgb(198, 162, 122), rng.random()), hamp=1.3, rough=0.75, rib=0.1)
        blit(cv, sub, rect)
        sub = cell_canvas(side)  # the head from the side (the lower levels')
        c0 = np.array([32.0, 31.0])
        for a in np.linspace(-0.9, 0.9, 7):
            sub.leaf((32.0, 60.0), a, 20, 8, _mix(rgb(150, 112, 78), rgb(198, 162, 122), rng.random()), hamp=1.3, rough=0.75, rib=0.1)
        dot(sub, c0, 23.0, base, hamp=3.0)
        florets(sub, rng, 46, lambda: c0 + _d(rng.uniform(0, 6.28)) * 20.0 * math.sqrt(rng.random()), col, eye, r=6.0)
        blit(cv, sub, side)
    for i, rect in enumerate(TH_TUFT):  # its leaves from the side: narrow, a little fleshy, the old ones brown
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for k in range(64):
            a = float(np.clip(rng.normal(0, 0.42), -0.95, 0.95))
            c = th_green(rng) if rng.random() > 0.08 + 0.1 * i else th_brown(rng) * 0.85
            L = (h - 2 * PAD - 6) * rng.uniform(0.5, 1.0) * (1 - 0.3 * abs(a))
            L = min(L, (w / 2 - 8) / max(abs(math.sin(a)), 0.05))
            arc(sub, (w / 2 + rng.normal(0, 7), h - PAD), a, L, np.sign(a) * rng.uniform(0.0, 0.5) + rng.normal(0, 0.12), 2.7, c * (0.62 + 0.38 * k / 64), c * 1.05, hamp=1.3, rough=0.5)
        blit(cv, sub, rect)
    sub = cell_canvas(TH_CUSHION)  # the cushion looked down on: rosettes of those leaves, packed, dark between
    w = TH_CUSHION[2] - TH_CUSHION[0]
    flat(sub, rgb(22, 38, 22), 0.7, nz(rng, TH_CUSHION, 2.0, 2.0), 0.2)
    for k in range(250):
        p = rng.uniform(-6, w + 6, 2)
        dark = 0.62 + 0.38 * k / 250
        for _ in range(15):
            c = (th_green(rng) if rng.random() > 0.07 else th_brown(rng) * 0.8) * dark
            arc(sub, p, rng.uniform(0, 6.28), rng.uniform(15, 29), rng.normal(0, 0.35), 2.0, c * 0.78, c, n=4, hamp=1.3, rough=0.5)
    blit(cv, sub, TH_CUSHION)
    paint_fringe(cv, rng, TH_FRINGE, lambda s, p: th_leaves(s, rng, p), 330)


def sc_green(rng):
    return _mix(rgb(96, 128, 104), rgb(150, 174, 142), rng.random()) * rng.uniform(0.92, 1.06)


def sc_shoot(sub, rng, w, h):
    """A sea campion shoot: pointed waxy leaves in pairs, each pair across the one below; a tuft of small ones at its end."""
    p, ang = np.array([w / 2, h - PAD]), rng.normal(0, 0.04)
    ln = (h - 2 * PAD) * 0.84
    sub.capsule(p, p + _d(ang) * ln, 1.7, 1.0, rgb(140, 146, 110), rgb(150, 166, 128), hamp=1.3, rough=0.5)
    n = 9
    for i in range(n):
        f = (i + 0.4) / n
        q = p + _d(ang) * ln * f
        wide = i % 2 == 0
        for s in (-1, 1):
            a = ang + s * math.radians(rng.uniform(52, 74) if wide else rng.uniform(16, 28))
            L = rng.uniform(25, 32) * (1 - 0.3 * f) * (1.0 if wide else 0.6)
            sub.leaf(q, a, L, L * (0.4 if wide else 0.5), sc_green(rng) * (1.0 if wide else 0.88), hamp=1.6, rough=0.4, rib=0.22)
    for a in (-0.5, 0.5, 0.0):
        sub.leaf(p + _d(ang) * ln, ang + a, 15, 6.5, sc_green(rng) * 1.05, hamp=1.6, rough=0.4, rib=0.22)


def paint_seacampion(cv, rng):
    def petal(u, v):  # white; a little green at its foot, a faint crease down it
        c = ramp(v, [(0.0, rgb(212, 224, 192)), (0.22, rgb(240, 242, 232)), (1.0, rgb(250, 250, 246))])
        return c * (1 - 0.05 * gauss(u - 0.5, 0.05))[..., None], 1.0 * gauss(u - 0.5, 0.25), 0.55
    fill(cv, SC_PETAL, petal)
    n1 = nz(rng, SC_CALYX, 2.0, 2.0)

    def calyx(u, v):  # the bladder: papery, pale pinkish green; a net of purple-brown veins, the long ones strongest
        c = ramp(v, [(0.0, rgb(150, 152, 110)), (0.25, rgb(204, 190, 172)), (0.8, rgb(206, 180, 176)), (1.0, rgb(176, 138, 150))])
        lines = np.abs(np.sin(u * 2 * math.pi * 5)) ** 12
        net = np.abs(np.sin(v * math.pi * 6 + 1.6 * np.sin(u * 2 * math.pi * 5))) ** 12 * 0.6
        t = np.maximum(lines, net)
        return mx(c, rgb(126, 72, 104), 0.62 * t) * (1 + 0.04 * n1)[..., None], 1.2 * np.sin(v * math.pi) - 0.8 * t, 0.5
    fill(cv, SC_CALYX, calyx)
    sub = cell_canvas(SC_FLOWER)  # the flower looked into: five petals, each cut in two nearly to its foot
    c0 = np.array([32.0, 32.0])
    for k in range(5):
        a = 0.3 + k * 2 * math.pi / 5
        for s in (-1, 1):
            sub.capsule(c0 + _d(a) * 4, c0 + _d(a + s * 0.24) * 22, 3.0, 6.0, rgb(232, 236, 222), rgb(250, 250, 246), hamp=0.8, rough=0.55, shade=0.0)
    dot(sub, c0, 4.0, rgb(196, 208, 166), hamp=1.5)
    blit(cv, sub, SC_FLOWER)
    for rect in SC_SHOOT:
        sub = cell_canvas(rect)
        sc_shoot(sub, rng, rect[2] - rect[0], rect[3] - rect[1])
        blit(cv, sub, rect)
    sub = cell_canvas(SC_MAT)  # its leaves massed, looked down on
    w = SC_MAT[2] - SC_MAT[0]
    flat(sub, rgb(48, 62, 48), 0.6, nz(rng, SC_MAT, 2.0, 2.0), 0.2)
    for k in range(1300):
        L = rng.uniform(20, 30)
        sub.leaf(rng.uniform(-8, w + 8, 2), rng.uniform(0, 6.28), L, L * 0.4, sc_green(rng) * (0.6 + 0.4 * k / 1300), hamp=1.5, rough=0.4, rib=0.22)
    blit(cv, sub, SC_MAT)

    def edge(s, p):
        for _ in range(2):
            L = rng.uniform(18, 26)
            s.leaf(p, rng.normal(0, 0.9), L, L * 0.4, sc_green(rng), hamp=1.5, rough=0.4, rib=0.22)
    paint_fringe(cv, rng, SC_FRINGE, edge, 320)


def paint_buttercup(cv, rng):
    stem_skin(cv, rng, HB_STEM, [(0.0, rgb(110, 84, 60)), (0.15, rgb(88, 118, 56)), (1.0, rgb(104, 142, 64))], k=10, amp=0.08, rough=0.55)

    def petal(u, v):  # butter yellow, lacquered: a shine down one side; a little deeper at its foot
        c = ramp(v, [(0.0, rgb(226, 180, 24)), (0.2, rgb(244, 204, 28)), (1.0, rgb(250, 214, 40))])
        return c * (1 + 0.06 * gauss(u - 0.35, 0.12) - 0.04 * np.sin((u - 0.5) * 2 * math.pi * 3) ** 2)[..., None], 1.0 * gauss(u - 0.5, 0.25), 0.22
    fill(cv, BC_PETAL, petal)
    sub = cell_canvas(BC_CENTRE)  # its many stamens in rings round the green carpels
    c0 = np.array([32.0, 32.0])
    flat(sub, rgb(218, 186, 36), 0.6)
    for rr, n in ((23, 20), (16, 14)):
        for k in range(n):
            dot(sub, c0 + _d(k * 2 * math.pi / n + rr) * rr, 3.0, _mix(rgb(214, 160, 24), rgb(236, 192, 40), rng.random()), hamp=2.0)
    dot(sub, c0, 9.0, rgb(150, 170, 60), hamp=2.5)
    blit(cv, sub, BC_CENTRE)
    sub = cell_canvas(BC_FLOWER)  # the whole flower looked into
    for k in range(5):
        e = _d(0.3 + k * 2 * math.pi / 5)
        sub.capsule(c0 + e * 5, c0 + e * 17, 5.0, 11.0, rgb(240, 198, 26), rgb(250, 214, 40), hamp=0.8, rough=0.25, shade=0.0)
    dot(sub, c0, 6.0, rgb(204, 182, 50), hamp=1.5)
    blit(cv, sub, BC_FLOWER)
    col = lambda tone: (lambda: _mix(rgb(50, 100, 40), rgb(96, 144, 60), rng.random()) * tone)
    for rect in BC_LEAF:  # a basal leaf: cut nearly to the stalk into five, each part cut again and sharp-toothed
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        lobes = [(math.radians(a + rng.normal(0, 4)), k * rng.uniform(0.92, 1.0)) for a, k in ((-108, 0.64), (-56, 0.88), (0, 1.0), (56, 0.88), (108, 0.64))]
        palmate(sub, rng, (w / 2, h - PAD - LEAF_FY * (h - 2 * PAD)), (1 - LEAF_FY) * (h - 2 * PAD) * 0.97, lobes, col(rng.uniform(0.9, 1.05)), rgb(134, 170, 92), wid=0.24, teeth=(0.34, 0.48, 0.62, 0.76))
        blit(cv, sub, rect)
    sub = cell_canvas(BC_UPPER)  # a stem leaf: three narrow strips
    w, h = BC_UPPER[2] - BC_UPPER[0], BC_UPPER[3] - BC_UPPER[1]
    palmate(sub, rng, (w / 2, h - PAD - LEAF_FY * (h - 2 * PAD)), (1 - LEAF_FY) * (h - 2 * PAD) * 0.97, [(-0.72, 0.84), (0.0, 1.0), (0.72, 0.84)], col(1.0), rgb(134, 170, 92), wid=0.15, teeth=(0.55,))
    blit(cv, sub, BC_UPPER)


def cl_green(rng):
    return _mix(rgb(50, 110, 46), rgb(100, 152, 66), rng.random()) * rng.uniform(0.92, 1.06)


def rc_green(rng):
    return _mix(rgb(56, 104, 48), rgb(100, 140, 66), rng.random()) * rng.uniform(0.92, 1.06)


def trefoil_leaf(sub, rng, p, r, rot, c, chev, pointed=False):
    """A clover leaf looked down on: three leaflets about the stalk's end (round and a little notched, or pointed),
    a midvein in each, and across each (`chev`) the pale chevron."""
    p = np.asarray(p, float)
    pale = _mix(c, rgb(200, 222, 184), 0.62)
    for k in range(3):
        a = rot + k * 2.0944 + rng.normal(0, 0.08)
        e, sd = _d(a), _d(a + math.pi / 2)
        ck = c * rng.uniform(0.94, 1.05)
        if pointed:
            sub.leaf(p + e * r * 0.05, a, r * 0.95, r * 0.52, ck, hamp=1.5, rough=0.5, rib=0.0)
        else:
            sub.capsule(p + e * r * 0.2, p + e * r * 0.62, r * 0.13, r * 0.36, ck * 0.92, ck, hamp=1.5, rough=0.5, shade=0.1)
        sub.capsule(p + e * r * 0.1, p + e * r * 0.86, max(0.6, r * 0.02), 0.4, ck * 0.8, ck * 0.84, hamp=0.5, rough=0.5)
        if chev:
            apex, back, half = (0.66, 0.42, 0.21) if not pointed else (0.62, 0.36, 0.17)
            for s in (-1, 1):
                sub.capsule(p + e * r * apex, p + e * r * back + sd * s * r * half, r * 0.035, r * 0.03, pale, pale, hamp=0.4, rough=0.5, shade=0.0)


def head_florets(sub, rng, n, pos, col, tip, L=8.0, turn=None):
    """A clover head's florets: small narrow flowers standing out of it, the lowest (the oldest) turned down."""
    for _ in range(n):
        p = np.asarray(pos(), float)
        a = rng.normal(0, 0.5) if turn is None else turn(p)
        c = col(p)
        sub.capsule(p, p + _d(a) * L, 2.6, 1.8, c * 0.9, _mix(c, tip, 0.5), hamp=1.6, rough=0.6, shade=0.15)


def paint_clover(cv, rng):
    for i, rect in enumerate(WC_LEAF):
        sub = cell_canvas(rect)
        trefoil_leaf(sub, rng, (48.0, 48.0), 43.0, rng.uniform(0, 6.28), _mix(rgb(58, 118, 50), rgb(92, 146, 62), 0.3 + 0.5 * i), i == 0)
        blit(cv, sub, rect)
    sub = cell_canvas(RC_LEAF)
    trefoil_leaf(sub, rng, (64.0, 64.0), 59.0, 0.0, rgb(78, 124, 58), True, pointed=True)
    blit(cv, sub, RC_LEAF)
    sub = cell_canvas(WC_MAT)  # a mat of white clover looked down on: leaf over leaf, dark between
    w = WC_MAT[2] - WC_MAT[0]
    flat(sub, rgb(34, 56, 30), 0.7, nz(rng, WC_MAT, 2.0, 2.0), 0.2)
    for k in range(430):
        trefoil_leaf(sub, rng, rng.uniform(-8, w + 8, 2), rng.uniform(12, 19), rng.uniform(0, 6.28), cl_green(rng) * (0.6 + 0.4 * k / 430), rng.random() < 0.6)
    blit(cv, sub, WC_MAT)
    paint_fringe(cv, rng, WC_FRINGE, lambda s, p: trefoil_leaf(s, rng, p, rng.uniform(10, 14), rng.uniform(0, 6.28), cl_green(rng), rng.random() < 0.6), 260)
    white = lambda: _mix(rgb(226, 224, 206), rgb(250, 250, 242), rng.random())
    pink = lambda: _mix(rgb(192, 92, 146), rgb(230, 160, 198), rng.random())
    for rect, side, kind in ((WC_HEAD, WC_FLOWER, 0), (RC_HEAD, RC_FLOWER, 1)):
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        base, tip = (rgb(178, 186, 150), rgb(255, 255, 250)) if kind == 0 else (rgb(162, 76, 122), rgb(242, 214, 230))
        old = lambda y, hh: smoothstep(0.66, 0.9, y / hh) if kind == 0 else 0.0  # (white clover's lower florets brown and turn down)
        sub = cell_canvas(rect)  # round the ball
        flat(sub, base, 0.7, nz(rng, rect, 2.0, 2.0), 0.15)
        head_florets(sub, rng, 250, lambda: rng.uniform(-3, w + 3, 2), lambda p: _mix(white() if kind == 0 else pink(), rgb(178, 142, 110), old(p[1], h) * rng.uniform(0.4, 0.9)), tip,
                     turn=lambda p: rng.normal(0, 0.5) + (math.pi if rng.random() < old(p[1], h) else 0.0))
        blit(cv, sub, rect)
        sub = cell_canvas(side)  # from the side (the lower levels'): the florets out from its middle
        c0 = np.array([32.0, 32.0])
        dot(sub, c0, 19.0, base, hamp=3.0)
        head_florets(sub, rng, 80, lambda: c0 + _d(rng.uniform(0, 6.28)) * 19.0 * math.sqrt(rng.random()),
                     lambda p: _mix(white() if kind == 0 else pink(), rgb(178, 142, 110), old(p[1] + 8, 64.0) * rng.uniform(0.4, 0.9)), tip, L=7.0,
                     turn=lambda p: math.atan2(p[0] - 32.0, 32.0 - p[1]) + rng.normal(0, 0.25))
        blit(cv, sub, side)


def tf_green(rng):
    return _mix(rgb(58, 110, 50), rgb(104, 148, 70), rng.random()) * rng.uniform(0.92, 1.06)


def tf_leaf(sub, rng, p, ang, sc=1.0):
    """A bird's-foot trefoil leaf: three leaflets at the end of a short stalk and a pair at its foot."""
    p = np.asarray(p, float)
    q = p + _d(ang) * 20 * sc
    c = tf_green(rng)
    sub.capsule(p, q, 1.0 * sc, 0.8 * sc, c * 0.8, c * 0.85, hamp=1.0, rough=0.5)
    for a in (-1.25, 1.25):
        sub.leaf(p, ang + a + rng.normal(0, 0.1), 17 * sc, 9 * sc, c * rng.uniform(0.9, 1.0), hamp=1.5, rough=0.5, rib=0.15)
    for a in (-0.8, 0.8, 0.0):
        sub.leaf(q, ang + a + rng.normal(0, 0.08), 27 * sc, 12.5 * sc, c * rng.uniform(0.95, 1.06), hamp=1.5, rough=0.5, rib=0.15)


def paint_trefoil(cv, rng):
    def petal(u, v):  # egg-yolk yellow; orange-red at its foot, red lines up from there
        c = ramp(v, [(0.0, rgb(226, 122, 28)), (0.14, rgb(246, 196, 24)), (1.0, rgb(252, 218, 38))])
        lines = np.abs(np.sin((u - 0.5) * 2 * math.pi * 3)) ** 8 * smoothstep(0.45, 0.05, v)
        return mx(c, rgb(204, 84, 28), 0.4 * lines), 1.0 * gauss(u - 0.5, 0.2), 0.5
    fill(cv, TF_PETAL, petal)
    fill(cv, TF_BUD, lambda u, v: (ramp(v, [(0.0, rgb(232, 150, 30)), (0.5, rgb(214, 96, 30)), (1.0, rgb(196, 70, 32))]), 1.0 * gauss(u - 0.5, 0.2), 0.5))
    sub = cell_canvas(TF_FLOWER)  # a cluster looked down on: the flowers out from the stalk's end like the spokes of half a wheel
    c0 = np.array([48.0, 48.0])
    for k in range(5):
        e = _d(0.4 + k * 2 * math.pi / 5 + rng.normal(0, 0.12))
        if k == 3:  # (a bud, red)
            sub.capsule(c0 + e * 8, c0 + e * 30, 4.0, 5.0, rgb(226, 130, 30), rgb(200, 76, 32), hamp=1.5, rough=0.5, shade=0.15)
            continue
        sub.capsule(c0 + e * 8, c0 + e * 27, 6.0, 11.5, rgb(244, 190, 24), rgb(252, 218, 38), hamp=1.2, rough=0.5, shade=0.1)
        sub.capsule(c0 + e * 24, c0 + e * 40, 6.0, 3.0, rgb(250, 204, 28), rgb(232, 128, 28), hamp=1.6, rough=0.5, shade=0.15)
    dot(sub, c0, 6.0, rgb(92, 132, 60), hamp=1.5)
    blit(cv, sub, TF_FLOWER)
    sub = cell_canvas(TF_LEAF)
    tf_leaf(sub, rng, (32.0, 64 - PAD - 2), 0.0)
    blit(cv, sub, TF_LEAF)
    for rect in TF_SHOOT:  # a shoot: its leaves to one side and the other up a thin stem
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        p, ang = np.array([w / 2, h - PAD]), rng.normal(0, 0.04)
        ln = (h - 2 * PAD) * 0.8
        sub.capsule(p, p + _d(ang) * ln, 1.5, 0.9, rgb(96, 110, 60), rgb(104, 140, 66), hamp=1.3, rough=0.5)
        for i in range(7):
            tf_leaf(sub, rng, p + _d(ang) * ln * (i + 0.3) / 7, ang + (1 if i % 2 else -1) * rng.uniform(0.75, 1.1), 0.62)
        tf_leaf(sub, rng, p + _d(ang) * ln, ang, 0.56)
        blit(cv, sub, rect)


def gr_green(rng):
    return _mix(rgb(58, 106, 38), rgb(124, 162, 62), rng.random()) * rng.uniform(0.92, 1.06)


def gr_straw(rng):
    return _mix(rgb(160, 136, 82), rgb(214, 196, 140), rng.random())


def gr_blades(sub, rng, p, n=3, L=(10, 18), spread=0.7):
    for _ in range(n):
        c = gr_green(rng) if rng.random() > 0.1 else gr_straw(rng)
        arc(sub, np.asarray(p, float) + rng.normal(0, 2.0, 2), rng.normal(0, spread), rng.uniform(*L), rng.normal(0, 0.5), 1.5, c * 0.8, c, n=4, hamp=1.2, rough=0.5)


def paint_turf(cv, rng):
    for rect in GR_TUFT:  # short grass from the side: fine leaves, some bent over, a dead one or two
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for k in range(44):
            a = float(np.clip(rng.normal(0, 0.32), -0.7, 0.7))
            c = gr_green(rng) if rng.random() > 0.1 else gr_straw(rng)
            L = (h - 2 * PAD - 6) * rng.uniform(0.45, 1.0) * (1 - 0.35 * abs(a))
            arc(sub, (w / 2 + rng.normal(0, w * 0.13), h - PAD), a, L, np.sign(a) * rng.uniform(0.0, 0.6) + rng.normal(0, 0.15), 2.3, c * (0.65 + 0.35 * k / 44), c * 1.05, hamp=1.3, rough=0.5)
        blit(cv, sub, rect)
    sub = cell_canvas(GR_MAT)  # the turf looked down on: grazed short, mossy between
    w = GR_MAT[2] - GR_MAT[0]
    flat(sub, rgb(44, 56, 26), 0.8, nz(rng, GR_MAT, 2.0, 2.0), 0.25)
    for _ in range(1500):
        gr_blades(sub, rng, rng.uniform(-6, w + 6, 2), n=2, L=(9, 20), spread=3.14)
    blit(cv, sub, GR_MAT)
    paint_fringe(cv, rng, GR_FRINGE, lambda s, p: gr_blades(s, rng, p), 300)


def build_meadowgeo_textures():
    rng = np.random.default_rng(6143)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_thrift(cv, rng)
    paint_seacampion(cv, rng)
    paint_buttercup(cv, rng)
    paint_clover(cv, rng)
    paint_trefoil(cv, rng)
    paint_turf(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: small parts
# ----------------------------------------------------------------------------------------------
def orb(mb, c, r, rect, up=UP, sides=6, tall=1.0, spin=0.0, rings=(0.5, -0.45)):
    """A head: a ball (`tall` times as high as wide) with the cell wrapped round it, its bottom at the cell's."""
    c, up = np.asarray(c, float), unit(up)
    e1, e2 = perp(up, np.array([1.0, 0.0, 0.3]))
    lv = [(1.0, 0.0)] + [(y, math.sqrt(1 - y * y)) for y in rings] + [(-1.0, 0.0)]
    P, N = [], []
    for y, w in lv:
        m = c + up * r * tall * y
        P.append([m] * sides if w == 0.0 else ring(m, e1, e2, r * w, sides, spin))
        N.append([up * (1.0 if y > 0 else -1.0)] * sides if w == 0.0 else [unit(p - c) for p in P[-1]])
    surf(mb, P, [[cuv(rect, j / sides, 0.5 + 0.47 * y) for j in range(sides + 1)] for y, _ in lv], wrap=True, N=N)


def quad(mb, c, e1, e2, r, cell, n):
    """A cell on a square about c: e1 to its right, e2 to its top."""
    surf(mb, [[c - e1 * r - e2 * r, c + e1 * r - e2 * r], [c - e1 * r + e2 * r, c + e1 * r + e2 * r]], [[cuv(cell, 0, 0), cuv(cell, 1, 0)], [cuv(cell, 0, 1), cuv(cell, 1, 1)]], N=[[n, n], [n, n]])


def side_on(mb, c, r, cell, az, crossed=True):
    """A head's picture from the side, standing: on two squares across each other, or on one."""
    for k in range(2 if crossed else 1):
        e1 = dirh(az + k * math.pi / 2)
        quad(mb, c, e1, UP, r, cell, unit(np.cross(e1, UP) * (1 if k == 0 else -1) + UP * 0.6))


def petals(mb, c, n, e1, e2, r, cell, cup, notch=0.0, sh=1.0, wid=0.5, npet=5):
    """A flower's petals, two triangles each: from its foot at the middle out to its two shoulders (`sh` of the
    way out, `wid` to each side) and its end (`notch` short of r: cut in two, if it is deep)."""
    for k in range(npet):
        a = k * 2 * math.pi / npet
        e, sd = e1 * math.cos(a) + e2 * math.sin(a), e2 * math.cos(a) - e1 * math.sin(a)
        b, lift = c + e * r * 0.12, n * r * cup
        Lp, Mp, Rp = c + e * r * sh - sd * r * wid + lift * sh * sh, c + e * r * (1 - notch) + lift * (1 - notch) ** 2, c + e * r * sh + sd * r * wid + lift * sh * sh
        nn = unit(n - e * (0.25 + 0.6 * cup))
        tri3(mb, [b, Lp, Mp], [cuv(cell, 0.5, 0.0), cuv(cell, 0.0, sh), cuv(cell, 0.5, 1 - notch)], [nn, unit(nn - sd * 0.3), nn])
        tri3(mb, [b, Mp, Rp], [cuv(cell, 0.5, 0.0), cuv(cell, 0.5, 1 - notch), cuv(cell, 1.0, sh)], [nn, nn, unit(nn + sd * 0.3)])


def fan4(mb, c, e1, e2, r, cell, n, dish=0.15):
    """A clover leaf: its cell on four triangles about the stalk's end, the leaflets held up a little from it."""
    cs = [c + (e1 * sx + e2 * sy) * r + n * r * dish for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    uvs = [cuv(cell, fx, fy) for fx, fy in ((0, 0), (1, 0), (1, 1), (0, 1))]
    ns = [unit(n - unit(p - c) * dish * 2.2) for p in cs]
    for i in range(4):
        j = (i + 1) % 4
        tri3(mb, [c, cs[i], cs[j]], [cuv(cell, 0.5, 0.5), uvs[i], uvs[j]], [n, ns[i], ns[j]])


def every(n, target):
    """Which of n to keep so that about `target` are left."""
    return max(1, int(math.ceil(n / max(target, 1))))


def turf(mb, sk, lod, step=(1, 3, 15)):
    """Tufts of grass standing out of a mat."""
    st, k = {"": (step[0], 1.0), "_mid": (step[1], 1.5), "_far": (step[2], 2.4)}[lod]
    for i, g in enumerate(sk["grass"]):
        if i % st:
            continue
        c = GR_TUFT[g["var"]]
        if lod == "":
            cross2(mb, g["p"], g["d"], g["h"], g["h"] * 0.8, c, GR_TUFT[1 - g["var"]], g["spin"], droop=0.1, rows=(2, 2), flip=i % 2 == 1)
        else:
            e1, _ = perp(g["d"], dirh(g["spin"]) + UP * 0.013)
            piece(mb, g["p"], g["d"], e1, g["h"] * (1 + 0.3 * (k - 1)), g["h"] * 0.8 * k, c, droop=0.1, rows=2, flip=i % 2 == 1)


def grass_on(rng, m, n, h=(0.04, 0.085), q1=0.93):
    out = []
    for i in range(n):
        q, th = q1 * math.sqrt((i + 0.5) / n), i * GA + rng.normal(0, 0.3)
        out.append(dict(p=m.pt(q, th, lift=-0.003), d=unit(UP + rng.normal(0, 0.22, 3) * [1, 0, 1]), h=rng.uniform(*h) * (1 - 0.3 * q * q), spin=rng.uniform(0, 6.28), var=int(rng.integers(2))))
    return out


# ----------------------------------------------------------------------------------------------
# thrift
# ----------------------------------------------------------------------------------------------
def thrift_skel(seed, R, H, nhead, ntuft, dead=0.0, stalk=(0.1, 0.2)):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, H, nbump=6, lob=0.1, power=0.55, low=0.6)
    tufts = [dict(q=0.95 * math.sqrt((i + 0.5) / ntuft), th=i * GA + rng.normal(0, 0.2), az=rng.uniform(0, 6.28), L=rng.uniform(0.04, 0.062), spin=rng.uniform(0, 6.28), var=int(rng.integers(2)))
             for i in range(ntuft)]
    heads = []
    for i in range(nhead):  # the stalks: out of the cushion all over it, nearly upright, the outer ones leaning out a little
        q, th = 0.78 * math.sqrt((i + 0.5) / nhead), i * GA + rng.normal(0, 0.25)
        p = m.pt(q, th, lift=-0.004)
        out = dirh(math.atan2(p[2], p[0]) + rng.normal(0, 0.4))
        h = rng.uniform(*stalk) * (1 - 0.2 * q)
        a = unit(UP + out * q * rng.uniform(0.05, 0.3) + rng.normal(0, 0.06, 3) * [1, 0, 1])
        top = p + a * h
        mid = p + a * h * 0.5 + out * h * rng.uniform(-0.03, 0.04)
        isdead = rng.random() < dead
        heads.append(dict(pts=[p, mid, top], a=unit(top - mid), r=rng.uniform(0.0098, 0.0125) * (0.88 if isdead else 1.0), dead=isdead, spin=rng.uniform(0, 6.28)))
    return dict(m=m, tufts=tufts, heads=heads)


def thrift(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (24, [0.0, 0.16, 0.32, 0.48, 0.62, 0.75, 0.86, 0.94]), "_mid": (12, [0.0, 0.4, 0.7, 0.94]), "_far": (7, [0.0, 0.6, 0.94])}[lod]
    m.shell(mb, TH_CUSHION if lod == "" else mid_of(TH_CUSHION, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.12 * LOOSE[lod], 0.12 * LOOSE[lod]))
    m.fringe(mb, [TH_FRINGE], 18, lod, q0=0.84, reach=(1.03, 1.12))
    if lod != "_far":
        for i, t in enumerate(sk["tufts"]):  # its leaves standing off it
            if lod == "_mid" and i % 4:
                continue
            p = m.pt(t["q"], t["th"])
            d = unit(m.normal(p) + dirh(t["az"]) * 0.45)
            k = 1.0 if lod == "" else 1.5
            if lod == "":
                cross2(mb, p - d * 0.004, d, t["L"], t["L"] * 0.85, TH_TUFT[t["var"]], TH_TUFT[1 - t["var"]], t["spin"], droop=0.1, rows=(2, 2), flip=i % 2 == 1)
            else:
                e1, _ = perp(d, dirh(t["spin"]) + UP * 0.013)
                piece(mb, p - d * 0.004, d, e1, t["L"] * k, t["L"] * 0.85 * k, TH_TUFT[t["var"]], droop=0.1, rows=2, flip=i % 2 == 1)
    nh = len(sk["heads"])
    for i, hd in enumerate(sk["heads"]):
        pts, a, r = hd["pts"], hd["a"], hd["r"]
        c = pts[2] + a * r * 0.75
        if lod == "":
            gtube(mb, pts, [0.0014, 0.0012, 0.001], 3, TH_STALK, 0.0, 1.0)
            orb(mb, c, r, TH_DEAD if hd["dead"] else TH_HEAD, up=a, sides=6, spin=hd["spin"])
            continue
        cell = TH_FLOWERD if hd["dead"] else TH_FLOWER
        if lod == "_mid":
            strip(mb, pts[0], pts[2], 0.004, dirh(hd["spin"]), mid_of(TH_STALK, 0.5, 0.6))
            side_on(mb, c, r * 1.2, cell, hd["spin"])
        elif i % every(nh, 9) == 0:  # (fewer, bigger: the pink is what is left of it)
            strip(mb, pts[0], pts[2], 0.007, dirh(hd["spin"] + 1.57), mid_of(TH_STALK, 0.5, 0.6))
            side_on(mb, c - UP * r * 0.4, r * 1.6, mid_of(cell, 0.9), hd["spin"], crossed=False)
    return mb


# ----------------------------------------------------------------------------------------------
# sea campion
# ----------------------------------------------------------------------------------------------
def seacampion_skel(seed, R, H, nshoot, nflower):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, H, nbump=5, lob=0.2, power=0.5, low=0.55)
    shoots = []
    for i in range(nshoot):  # leafy shoots lying out over it, their ends turning up; each ends inside its outline
        q, th = 0.96 * math.sqrt((i + 0.5) / nshoot), i * GA + rng.normal(0, 0.2)
        e = dirh(th + m.rot + rng.normal(0, 0.7))
        el, L = math.radians(rng.uniform(8, 50)), rng.uniform(0.06, 0.1)
        x, z = m.xz(q, th)
        bx, bz = x - e[0] * L * math.cos(el), z - e[2] * L * math.cos(el)
        b = np.array([bx, float(m.height(bx, bz)) + 0.002, bz])
        shoots.append(dict(p=b, d=e * math.cos(el) + UP * math.sin(el), L=L, spin=rng.uniform(0, 6.28), var=int(rng.integers(2))))
    flowers = []
    for i in range(nflower):
        q, th = 0.8 * math.sqrt((i + 0.5) / nflower), i * GA + rng.normal(0, 0.3)
        p = m.pt(q, th, lift=-0.003)
        out = dirh(math.atan2(p[2], p[0]) + rng.normal(0, 0.6))
        a = unit(UP * rng.uniform(0.7, 1.0) + out * q * rng.uniform(0.1, 0.6) + rng.normal(0, 0.1, 3) * [1, 0, 1])
        b = p + a * rng.uniform(0.05, 0.105)
        n = unit(UP * rng.uniform(0.35, 1.0) + out * rng.uniform(0.3, 1.0) + rng.normal(0, 0.15, 3))  # (they look out and up, a little nodding)
        flowers.append(dict(p=p, b=b, n=n, r=rng.uniform(0.012, 0.0145), Lc=rng.uniform(0.015, 0.019), spin=rng.uniform(0, 6.28), cup=rng.uniform(0.0, 0.2)))
    return dict(m=m, shoots=shoots, flowers=flowers)


def seacampion(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (22, [0.0, 0.2, 0.4, 0.58, 0.74, 0.86, 0.94]), "_mid": (12, [0.0, 0.4, 0.72, 0.94]), "_far": (7, [0.0, 0.6, 0.94])}[lod]
    m.shell(mb, SC_MAT if lod == "" else mid_of(SC_MAT, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.15 * LOOSE[lod], 0.15 * LOOSE[lod]))
    m.fringe(mb, [SC_FRINGE], 18, lod, q0=0.8, reach=(1.04, 1.14))
    ns = len(sk["shoots"])
    for i, s in enumerate(sk["shoots"]):
        if (lod == "_mid" and i % every(ns, 44)) or (lod == "_far" and i % every(ns, 5)):
            continue
        k = {"": 1.0, "_mid": 1.4, "_far": 2.0}[lod]
        if lod == "":
            cross2(mb, s["p"], s["d"], s["L"], s["L"] * 0.6, SC_SHOOT[s["var"]], SC_SHOOT[1 - s["var"]], s["spin"], droop=0.14, rows=(3, 2), flip=i % 2 == 1)
        else:
            d = s["d"]
            piece(mb, s["p"], d, unit(UP - d * np.dot(UP, d) + dirh(s["spin"]) * 0.3), s["L"] * (1 + 0.4 * (k - 1)), s["L"] * 0.6 * k, SC_SHOOT[s["var"]], droop=0.14, rows=2, flip=i % 2 == 1)
    for i, fl in enumerate(sk["flowers"]):
        if lod == "_far" and i % 2:
            continue
        n, r, Lc = fl["n"], fl["r"], fl["Lc"]
        e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.013)
        b = fl["b"]
        c = b + n * Lc
        if lod == "":
            gtube(mb, [fl["p"], b], [0.0012, 0.001], 3, HB_STEM, 0.3, 1.0)
            r1, r2 = ring(b + n * Lc * 0.45, e1, e2, Lc * 0.42, 5, fl["spin"]), ring(b + n * Lc * 0.96, e1, e2, Lc * 0.22, 5, fl["spin"])  # the bladder
            surf(mb, [[b] * 5, r1, r2], [[cuv(SC_CALYX, j / 5, f) for j in range(6)] for f in (0.0, 0.5, 1.0)], wrap=True,
                 N=[[-n] * 5, [unit(x - b - n * Lc * 0.45) for x in r1], [unit(x - b - n * Lc * 0.7) for x in r2]])
            petals(mb, c, n, e1, e2, r, SC_PETAL, fl["cup"], notch=0.3, sh=1.0, wid=0.6)
        elif lod == "_mid":
            strip(mb, fl["p"], b, 0.004, e1, mid_of(HB_STEM, 0.4, 0.7))
            surf(mb, [[b] * 3, ring(b + n * Lc * 0.5, e1, e2, Lc * 0.42, 3, fl["spin"]), [c] * 3], [[cuv(mid_of(SC_CALYX, 0.7), j / 3, f) for j in range(4)] for f in (0.0, 0.5, 1.0)], wrap=True, hint=[[-n] * 3, [e1] * 3, [n] * 3][0])
            quad(mb, c, e1, e2, r * 1.15, SC_FLOWER, n)
        else:
            quad(mb, c, e1, e2, r * 1.45, mid_of(SC_FLOWER, 0.9), n)
    return mb


# ----------------------------------------------------------------------------------------------
# meadow buttercup
# ----------------------------------------------------------------------------------------------
def buttercup_skel(seed, H, plants, nbasal, nstem, S=(0.065, 0.09)):
    """Each plant: leaves on long stalks from the foot, each blade held out at its stalk's end; stems with a leaf
    or two (narrower the higher), forking in their upper half, a flower at the end of each fork."""
    rng = np.random.default_rng(seed)
    leaves, stems, branches, flowers = [], [], [], []

    def leaf(base, az, ls, e0, size, upper=False):
        out = dirh(az)
        end = base + out * ls * rng.uniform(0.55, 0.8) + UP * ls * rng.uniform(0.45, 0.72)
        ctl = [base, base + (out * math.cos(e0) + UP * math.sin(e0)) * ls * 0.45, end - out * ls * 0.25 + UP * ls * rng.uniform(0.0, 0.1), end]
        nr = unit(UP + out * rng.uniform(0.15, 0.75) + rng.normal(0, 0.2, 3))
        d = out + np.cross(UP, out) * rng.normal(0, 0.3)
        leaves.append(dict(ctl=ctl, d=unit(d - nr * np.dot(d, nr)), nr=nr, S=size, var=int(rng.integers(2)), cup=rng.uniform(0.06, 0.18), upper=upper))

    def flower(b, ax):
        r = rng.uniform(0.0108, 0.013)
        n = unit(ax + UP * 0.7 + rng.normal(0, 0.3, 3))
        flowers.append(dict(b=b, c=b + n * 0.002, n=n, r=r, spin=rng.uniform(0, 6.28), cup=rng.uniform(0.3, 0.6)))

    for px_, pz_, sc in plants:
        o = np.array([px_, 0.0, pz_])
        a0 = rng.uniform(0, 6.28)
        for i in range(nbasal):
            az = a0 + i * GA + rng.normal(0, 0.2)
            leaf(o + dirh(az) * 0.018 + UP * 0.004, az, H * sc * rng.uniform(0.16, 0.36), math.radians(rng.uniform(50, 80)), rng.uniform(*S) * (0.8 + 0.2 * sc))
        for i in range(nstem):
            az0 = a0 + 1.0 + i * 2 * math.pi / nstem + rng.normal(0, 0.3)
            lean = math.radians(rng.uniform(2, 8) if i == 0 else rng.uniform(5, 15))
            axis = unit(UP * math.cos(lean) + dirh(az0) * math.sin(lean))
            h = H * sc * (0.84 if i == 0 else rng.uniform(0.52, 0.82))
            zig = rng.uniform(0, 6.28)
            pts = [o + dirh(az0) * 0.02 * (i > 0) + axis * h * f + dirh(zig + j * 2.5) * 0.01 * (0 < j < 3) for j, f in enumerate((0.0, 0.36, 0.68, 1.0))]
            stems.append(dict(pts=pts, radii=[0.0032, 0.0027, 0.0022, 0.0017]))
            leaf(pts[1], zig + 2.5 + rng.normal(0, 0.4), rng.uniform(0.03, 0.06), math.radians(rng.uniform(20, 45)), rng.uniform(*S) * 0.72)
            leaf(pts[2], zig + 5.0 + rng.normal(0, 0.4), rng.uniform(0.008, 0.02), math.radians(rng.uniform(20, 45)), rng.uniform(*S) * 0.7, upper=True)
            forks = [(pts[2], 1)] + [(pts[3], int(rng.integers(2, 4)))]
            for start, nb in forks:
                for b in range(nb):
                    bz, el, bl = zig + b * 2.3 + rng.normal(0, 0.4), math.radians(rng.uniform(55, 80)), h * rng.uniform(0.14, 0.28)
                    d = dirh(bz) * math.cos(el) + UP * math.sin(el)
                    tip = start + d * bl
                    mid = start + d * bl * 0.5 + dirh(bz) * bl * 0.07
                    branches.append([start, mid, tip])
                    flower(tip, unit(tip - mid))
    return dict(leaves=leaves, stems=stems, branches=branches, flowers=flowers)


def buttercup(sk, lod):
    mb = MeshBuilder()
    stem = HB_STEM if lod == "" else mid_of(HB_STEM, 0.5, 0.6)
    rich = len(sk["flowers"]) < 30  # (one plant: its lower levels can afford more to each part)
    for i, st in enumerate(sk["stems"]):
        if lod == "":
            gtube(mb, st["pts"], st["radii"], 4, HB_STEM, 0.0, 1.0)
        elif lod == "_mid" or i % every(len(sk["stems"]), 4) == 0:
            for a, b in ((0, 2), (2, 3)) if lod == "_mid" else ((0, 3),):
                strip(mb, st["pts"][a], st["pts"][b], 0.006 if lod == "_mid" else 0.01, dirh(i * 1.3), stem)
    for i, br in enumerate(sk["branches"]):
        if lod == "":
            gtube(mb, br, [0.0017, 0.0014, 0.0011], 3, HB_STEM, 0.5, 1.0)
        elif lod == "_mid" or i % every(len(sk["branches"]), 14) == 0:
            strip(mb, br[0], br[2], 0.0045 if lod == "_mid" else 0.008, dirh(i * 1.3), stem)
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far" and i % every(nl, 9):
            continue
        if lod == "":
            pts, _ = cubic(lf["ctl"], [0.0, 0.5, 1.0])
            gtube(mb, pts, [0.002, 0.0017, 0.0013], 3, HB_STEM, 0.1, 0.9)
        elif lod == "_mid":
            strip(mb, lf["ctl"][0], lf["ctl"][3], 0.005, lf["nr"], stem)
        pad(mb, lf, [BC_UPPER, BC_UPPER] if lf["upper"] else BC_LEAF, lod, k={"": 1.0, "_mid": 1.1, "_far": 1.6}[lod])
    nf = len(sk["flowers"])
    for i, fl in enumerate(sk["flowers"]):
        c, n, r = fl["c"], fl["n"], fl["r"]
        e1, e2 = perp(n, dirh(fl["spin"]) + UP * 0.013)
        if lod == "":  # five broad petals, a shallow cup; the stamens' boss in it
            petals(mb, c, n, e1, e2, r, BC_PETAL, fl["cup"], notch=-0.02, sh=0.74, wid=0.44)
            disc(mb, c + n * r * 0.04, n, r * 0.3, BC_CENTRE, 5, dome=r * 0.14, hint=e1, uvr=0.46)
        elif lod == "_mid":
            quad(mb, c + n * r * 0.2, e1, e2, r * 1.25, BC_FLOWER, n)
            if rich:  # (and across it, so that it is not lost from the side)
                quad(mb, c + n * r * 0.3, e1, n, r * 1.1, BC_FLOWER, unit(e2 + n * 0.5))
        elif i % every(nf, 14) == 0:
            quad(mb, c, e1, e2, r * 1.8, mid_of(BC_FLOWER, 0.85), n)
    return mb


# ----------------------------------------------------------------------------------------------
# white clover, red clover
# ----------------------------------------------------------------------------------------------
def whiteclover_skel(seed, R, nleaf, nhead, ngrass):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, 0.024, nbump=6, lob=0.2, power=0.5, low=0.6)
    leaves = []
    for i in range(nleaf):  # leaves held just clear of the mat, each turned its own way
        q, th = 0.95 * math.sqrt((i + 0.5) / nleaf), i * GA + rng.normal(0, 0.3)
        p = m.pt(q, th)
        leaves.append(dict(c=p + UP * rng.uniform(0.008, 0.028) * (1 - 0.6 * q * q), n=unit(m.normal(p) + rng.normal(0, 0.28, 3)), S=rng.uniform(0.014, 0.02), spin=rng.uniform(0, 6.28), var=int(rng.random() < 0.4)))
    heads = []
    for i in range(nhead):
        q, th = 0.82 * math.sqrt((i + 0.5) / nhead), i * GA + 1.0 + rng.normal(0, 0.4)
        p = m.pt(q, th, lift=-0.003)
        a = unit(UP + rng.normal(0, 0.16, 3) * [1, 0, 1])
        heads.append(dict(p=p, top=p + a * rng.uniform(0.035, 0.07), a=a, r=rng.uniform(0.0085, 0.0108), spin=rng.uniform(0, 6.28)))
    return dict(m=m, leaves=leaves, heads=heads, grass=grass_on(rng, m, ngrass, h=(0.035, 0.065)))


def whiteclover(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (26, [0.0, 0.18, 0.36, 0.52, 0.66, 0.78, 0.88, 0.94]), "_mid": (12, [0.0, 0.4, 0.72, 0.94]), "_far": (7, [0.0, 0.6, 0.94])}[lod]
    m.shell(mb, WC_MAT if lod == "" else mid_of(WC_MAT, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.17 * LOOSE[lod], 0.17 * LOOSE[lod]))
    m.fringe(mb, [WC_FRINGE, GR_FRINGE], 20, lod, q0=0.82, reach=(1.03, 1.12))
    turf(mb, sk, lod, step=(1, 3, 12))
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if (lod == "_mid" and i % every(nl, 48)) or (lod == "_far" and i % every(nl, 5)):
            continue
        e1, e2 = perp(lf["n"], dirh(lf["spin"]) + UP * 0.013)
        k = {"": 1.0, "_mid": 1.6, "_far": 2.6}[lod]
        if lod == "":
            fan4(mb, lf["c"], e1, e2, lf["S"], WC_LEAF[lf["var"]], lf["n"])
        else:
            quad(mb, lf["c"], e1, e2, lf["S"] * k, WC_LEAF[lf["var"]], lf["n"])
    nh = len(sk["heads"])
    for i, hd in enumerate(sk["heads"]):
        a, r = hd["a"], hd["r"]
        c = hd["top"] + a * r * 0.8
        if lod == "":
            gtube(mb, [hd["p"], hd["top"]], [0.0011, 0.001], 3, HB_STEM, 0.3, 1.0)
            orb(mb, c, r, WC_HEAD, up=a, sides=6, spin=hd["spin"])
        elif lod == "_mid":
            strip(mb, hd["p"], hd["top"], 0.0035, dirh(hd["spin"]), mid_of(HB_STEM, 0.4, 0.7))
            side_on(mb, c, r * 1.2, WC_FLOWER, hd["spin"])
        elif i % every(nh, 8) == 0:
            side_on(mb, c - UP * r * 0.3, r * 1.6, mid_of(WC_FLOWER, 0.9), hd["spin"], crossed=False)
    return mb


def redclover_skel(seed, H, nstem, nbasal, ngrass):
    """A clump: stems rising out and up from the stock, a leaf on its stalk partway up each and a pair close under
    the head; leaves on long stalks from the foot."""
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    stems, leaves, heads = [], [], []

    def leaf(base, az, ls, size, rise=0.6):
        out = dirh(az)
        c = base + out * ls * rng.uniform(0.5, 0.8) + UP * ls * rise * rng.uniform(0.7, 1.2)
        leaves.append(dict(b=base, c=c, n=unit(UP + out * rng.uniform(0.0, 0.6) + rng.normal(0, 0.22, 3)), S=size, spin=az + rng.normal(0, 0.3)))

    for i in range(nbasal):
        az = a0 + i * GA + rng.normal(0, 0.2)
        leaf(dirh(az) * 0.02 + UP * 0.004, az, rng.uniform(0.05, 0.12), rng.uniform(0.027, 0.036), rise=rng.uniform(0.5, 1.1))
    for i in range(nstem):
        az = a0 + 0.7 + i * 2 * math.pi / nstem + rng.normal(0, 0.3)
        out = dirh(az)
        lean = rng.uniform(0.1, 0.55) if i else 0.05
        h = H * (rng.uniform(0.55, 1.0) if i else 1.0)
        b = out * 0.02 * (i > 0) + UP * 0.003
        top = b + UP * h * 0.92 + out * h * lean
        mid = b + UP * h * 0.4 + out * h * lean * 0.72
        stems.append(dict(pts=[b, mid, top], az=az))
        leaf(mid, az + rng.normal(0, 1.2), rng.uniform(0.03, 0.06), rng.uniform(0.026, 0.034))
        a = unit(top - mid + UP * h * 0.2)
        for s in (0.0, math.pi):  # (the pair under the head)
            leaf(top - a * 0.004, az + 1.57 + s + rng.normal(0, 0.3), rng.uniform(0.012, 0.022), rng.uniform(0.02, 0.027), rise=0.25)
        if rng.random() < 0.85 or i == 0:
            heads.append(dict(top=top, a=a, r=rng.uniform(0.0125, 0.015), spin=rng.uniform(0, 6.28)))
    grass = [dict(p=dirh(k * GA) * 0.05 * math.sqrt(k + 0.5) + UP * -0.003, d=unit(UP + rng.normal(0, 0.25, 3) * [1, 0, 1]), h=rng.uniform(0.06, 0.11), spin=rng.uniform(0, 6.28), var=int(rng.integers(2)))
             for k in range(ngrass)]
    return dict(stems=stems, leaves=leaves, heads=heads, grass=grass)


def redclover(sk, lod):
    mb = MeshBuilder()
    stem = HB_STEM if lod == "" else mid_of(HB_STEM, 0.5, 0.6)
    turf(mb, sk, lod, step=(1, 2, 6))
    for i, st in enumerate(sk["stems"]):
        if lod == "":
            gtube(mb, st["pts"], [0.0024, 0.002, 0.0016], 3, HB_STEM, 0.0, 1.0)
        elif lod == "_mid" or i % 3 == 0:
            strip(mb, st["pts"][0], st["pts"][2], 0.006 if lod == "_mid" else 0.01, dirh(st["az"] + 1.57), stem)
    nl = len(sk["leaves"])
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far" and i % every(nl, 12):
            continue
        e2, e1 = perp(lf["n"], dirh(lf["spin"]) + UP * 0.013)  # (e2: the way the end leaflet points)
        k = {"": 1.0, "_mid": 1.1, "_far": 1.8}[lod]
        if lod == "":
            gtube(mb, [lf["b"], lf["c"]], [0.0013, 0.001], 3, HB_STEM, 0.3, 1.0)
            fan4(mb, lf["c"], -e1, e2, lf["S"], RC_LEAF, lf["n"], dish=0.2)
        else:
            if lod == "_mid" and i % 2 == 0:
                strip(mb, lf["b"], lf["c"], 0.004, lf["n"], stem)
            quad(mb, lf["c"], -e1, e2, lf["S"] * k, RC_LEAF, lf["n"])
    for i, hd in enumerate(sk["heads"]):
        a, r = hd["a"], hd["r"]
        c = hd["top"] + a * r * 0.9
        if lod == "":
            orb(mb, c, r, RC_HEAD, up=a, sides=6, tall=1.15, spin=hd["spin"], rings=(0.62, 0.0, -0.6))
        elif lod == "_mid":
            orb(mb, c, r * 1.05, mid_of(RC_HEAD, 0.7), up=a, sides=4, tall=1.15, spin=hd["spin"], rings=(0.0,))
        else:
            side_on(mb, c, r * 1.5, mid_of(RC_FLOWER, 0.9), hd["spin"], crossed=False)
    return mb


# ----------------------------------------------------------------------------------------------
# bird's-foot trefoil
# ----------------------------------------------------------------------------------------------
def trefoil_skel(seed, R, nstem, ngrass, ncluster):
    rng = np.random.default_rng(seed)
    m = Mound(rng, R, 0.012, nbump=3, lob=0.2, power=0.5, low=0.7)
    stems, nodes = [], []
    for s in range(nstem):  # the stems sprawl out from the stock over the turf, their ends rising
        hd, L = s * 2 * math.pi / nstem + rng.normal(0, 0.25), R * rng.uniform(0.55, 0.9)
        rise = rng.uniform(0.02, 0.06)
        pts = [np.array([0.0, 0.02, 0.0])]
        for j in range(1, 6):
            hd += rng.normal(0, 0.28)
            p = pts[-1] + dirh(hd) * L / 5
            p[1] = 0.028 + rise * (j / 5) ** 2 + rng.normal(0, 0.004)
            pts.append(p)
            side = [dict(d=unit(dirh(hd + da + rng.normal(0, 0.3)) + UP * rng.uniform(0.2, 0.8)), L=rng.uniform(0.04, 0.06), spin=rng.uniform(0, 6.28), var=int(rng.integers(2))) for da in ((-1.2, 1.2) if j % 2 else (0.3,))]
            nodes.append(dict(p=p, hd=hd, shoots=side, j=j))
        stems.append(dict(pts=pts))
    clusters = []
    for i in rng.choice([k for k, nd in enumerate(nodes) if nd["j"] >= 2], size=ncluster, replace=False):
        nd = nodes[int(i)]
        lean = rng.normal(0, 0.3, 3) * [1, 0, 1] + dirh(nd["hd"]) * 0.3
        c = nd["p"] + unit(UP + lean) * rng.uniform(0.03, 0.065)
        az0, nfl = rng.uniform(0, 6.28), int(rng.integers(3, 7))
        fls = []
        for k in range(nfl):  # the flowers out from the stalk's end, most of the way round it, level or a little up
            az = az0 + k * 5.2 / nfl + rng.normal(0, 0.12)
            n = unit(dirh(az) + UP * rng.uniform(0.1, 0.5))
            fls.append(dict(c=c + n * 0.003, n=n, r=rng.uniform(0.0085, 0.0105), roll=rng.normal(0, 0.25), bud=rng.random() < 0.2))
        clusters.append(dict(b=nd["p"], c=c, fls=fls, spin=az0))
    return dict(m=m, grass=grass_on(rng, m, ngrass), stems=stems, nodes=nodes, clusters=clusters)


def pea(mb, fl, cell):
    """A pea flower: the standard standing, folded along its middle; the wings and keel a beak under it."""
    c, n, r = fl["c"], fl["n"], fl["r"]
    u, s = perp(n, UP + dirh(fl["roll"]) * 0.3)
    u, s = u * math.cos(fl["roll"]) + s * math.sin(fl["roll"]), s * math.cos(fl["roll"]) - u * math.sin(fl["roll"])
    uv = lambda fx, fy: cuv(cell, fx, fy)
    L, M, Rr = c + u * r + s * (-0.62 * r) + n * 0.4 * r, c + u * 1.12 * r + n * 0.05 * r, c + u * r + s * 0.62 * r + n * 0.4 * r
    tri3(mb, [c, L, M], [uv(0.5, 0.0), uv(0.0, 1.0), uv(0.5, 0.9)], [unit(n - s * 0.6)] * 3)
    tri3(mb, [c, M, Rr], [uv(0.5, 0.0), uv(0.5, 0.9), uv(1.0, 1.0)], [unit(n + s * 0.6)] * 3)
    tipk = c + n * 1.05 * r - u * 0.1 * r
    for sg in (-1, 1):
        tri3(mb, [c, tipk, c - u * 0.5 * r + s * sg * 0.32 * r + n * 0.4 * r], [uv(0.5, 0.25), uv(0.5, 0.75), uv(0.5 + 0.5 * sg, 0.5)], [unit(n * 0.6 + s * sg + u * 0.4)] * 3)


def trefoil(sk, lod):
    mb = MeshBuilder()
    m = sk["m"]
    N, qs = {"": (16, [0.0, 0.35, 0.62, 0.82, 0.94]), "_mid": (10, [0.0, 0.5, 0.94]), "_far": (7, [0.0, 0.6, 0.94])}[lod]
    m.shell(mb, GR_MAT if lod == "" else mid_of(GR_MAT, 0.6 if lod == "_mid" else 0.3), N, qs, tile=(0.14 * LOOSE[lod], 0.14 * LOOSE[lod]))
    m.fringe(mb, [GR_FRINGE], 16, lod, q0=0.8, reach=(1.04, 1.14))
    turf(mb, sk, lod, step=(1, 3, 19))
    if lod != "_far":
        for st in sk["stems"]:
            if lod == "":
                gtube(mb, st["pts"], [0.0015 - 0.00012 * j for j in range(6)], 3, HB_STEM, 0.3, 1.0)
            else:
                strip(mb, st["pts"][0], st["pts"][3], 0.004, UP, mid_of(HB_STEM, 0.5, 0.8))
                strip(mb, st["pts"][3], st["pts"][5], 0.004, UP, mid_of(HB_STEM, 0.5, 0.8))
    for i, nd in enumerate(sk["nodes"]):
        for j, sh in enumerate(nd["shoots"]):
            if (lod == "_mid" and (i + j) % 2) or (lod == "_far" and (i * 2 + j) % 12):
                continue
            d = sh["d"]
            if lod == "":
                cross2(mb, nd["p"], d, sh["L"], sh["L"] * 0.6, TF_SHOOT[sh["var"]], TF_SHOOT[1 - sh["var"]], sh["spin"], droop=0.2, rows=(3, 2))
            else:
                kk = 1.4 if lod == "_mid" else 2.0
                piece(mb, nd["p"], d, unit(UP - d * np.dot(UP, d) + dirh(i + j) * 0.2), sh["L"] * kk, sh["L"] * 0.6 * kk, TF_SHOOT[sh["var"]], droop=0.2, rows=2)
    for i, cl in enumerate(sk["clusters"]):
        if lod == "_far" and i % 2:
            continue
        c = cl["c"]
        if lod == "":
            strip(mb, cl["b"], c, 0.0018, dirh(cl["spin"]), HB_STEM, 0.6, 1.0)
            for fl in cl["fls"]:
                pea(mb, fl, TF_BUD if fl["bud"] else TF_PETAL)
        else:  # the whole cluster looked down on
            n = unit(UP + (c - cl["b"]) * 4.0)
            e1, e2 = perp(n, dirh(cl["spin"]) + UP * 0.013)
            if lod == "_mid":
                strip(mb, cl["b"], c, 0.004, e1, mid_of(HB_STEM, 0.4, 0.8))
            quad(mb, c + n * 0.004, e1, e2, 0.019 if lod == "_mid" else 0.027, TF_FLOWER if lod == "_mid" else mid_of(TF_FLOWER, 0.9), n)
            if lod == "_mid":  # (and from the side: a flower standing)
                quad(mb, c + n * 0.006, e1, n, 0.011, mid_of(TF_PETAL, 0.8, 0.6), unit(e2 + n * 0.5))
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "thriftgeo_0": (thrift_skel, thrift, 7101, dict(R=0.13, H=0.065, nhead=34, ntuft=120)),
    "thriftgeo_1": (thrift_skel, thrift, 7112, dict(R=0.18, H=0.09, nhead=46, ntuft=150, dead=0.32, stalk=(0.11, 0.2))),
    "seacampiongeo_0": (seacampion_skel, seacampion, 7201, dict(R=0.19, H=0.07, nshoot=170, nflower=26)),
    "buttercupgeo_0": (buttercup_skel, buttercup, 7301, dict(H=0.5, plants=[(0.0, 0.0, 1.0)], nbasal=16, nstem=5)),
    "buttercupgeo_1": (buttercup_skel, buttercup, 7312, dict(H=0.56, plants=[(-0.17, 0.05, 1.0), (0.14, -0.12, 0.8), (0.1, 0.17, 0.64)], nbasal=10, nstem=3)),
    "clovergeo_0": (whiteclover_skel, whiteclover, 7401, dict(R=0.26, nleaf=230, nhead=22, ngrass=46)),
    "clovergeo_1": (redclover_skel, redclover, 7412, dict(H=0.27, nstem=13, nbasal=22, ngrass=26)),
    "trefoilgeo_0": (trefoil_skel, trefoil, 7501, dict(R=0.16, nstem=8, ngrass=110, ncluster=15)),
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


ATLASES = {ATLAS: build_meadowgeo_textures}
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
                pos = bu.accessor(j, b, pr["attributes"]["POSITION"]).astype(np.float64)  # (but under the middle of a cushion, a patch)
                f = np.clip(((pos[:, [0, 2]] - box[""][[0, 2]]) / (box[""][[3, 5]] - box[""][[0, 2]]) * 3).astype(int), 0, 2)
                low = [pos[(f[:, 0] == a) & (f[:, 1] == c), 1].min() for a in range(3) for c in range(3)
                       if ((f[:, 0] == a) & (f[:, 1] == c)).sum() >= 3 and not (name.startswith(MOUND) and a == 1 and c == 1)]
                if box[lod][1] != 0.0 or max(low) > 0.015:
                    ok = False
                    print("   FAIL: %s%s does not lie on the ground: lowest points by ninth %s" % (name, lod, np.round(low, 3).tolist()))
        s = box[""][3:] - box[""][:3]
        print("%-18s %.2f x %.2f x %.2f m (x, y, z), all three levels%s" % (name, *s, " (the far one inside it: %.2f x %.2f x %.2f m)" % tuple(box["_far"][3:] - box["_far"][:3]) if name.startswith(INSIDE) else ""))
    # What they are for: thrift's heads pink (and not magenta), its faded ones papery brown, its leaves dark green;
    # sea campion white, its bladder pinkish, its leaves grey-green; the buttercup butter yellow; white clover's
    # heads white and red clover's pink-purple, their leaves green; the trefoil yellow, its bud orange-red.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    cm = lambda r: wg.cell_mean(r, alb, mask)
    th, td, tl, sp, sx, sl = cm(TH_HEAD), cm(TH_DEAD), cells_mean(TH_TUFT, alb, mask), cm(SC_PETAL), cm(SC_CALYX), cells_mean(SC_SHOOT, alb, mask)
    bc, wh, rh, wl, tp, tb = cm(BC_PETAL), cm(WC_HEAD), cm(RC_HEAD), cells_mean(WC_LEAF, alb, mask), cm(TF_PETAL), cm(TF_BUD)
    for what, m, good in (("thrift head", th, th[0] > 195 and th[2] > th[1] * 1.15 and 105 < th[1] < 170 and th[0] > th[2]), ("faded thrift head", td, 130 < td[0] < 215 and td[0] > td[1] > td[2]),
                          ("thrift leaves", tl, tl[1] > tl[0] * 1.2 and tl.sum() < 330), ("campion petal", sp, sp.min() > 222),
                          ("campion bladder", sx, sx[0] > sx[1] and sx[0] > 150 and sx[2] > 120), ("campion leaves", sl, sl[1] > sl[0] and sl[1] > sl[2] and sl[2] > 0.72 * sl[1]),
                          ("buttercup petal", bc, bc[0] > 230 and bc[1] > 185 and bc[2] < 80), ("white clover head", wh, wh.min() > 185 and wh[0] >= wh[2]),
                          ("red clover head", rh, rh[0] > 170 and rh[1] < 140 and rh[2] > rh[0] * 0.6 and rh[0] > rh[2]), ("clover leaf", wl, wl[1] > wl[0] * 1.3 and wl[1] > wl[2] * 1.5),
                          ("trefoil petal", tp, tp[0] > 230 and tp[1] > 150 and tp[2] < 70), ("trefoil bud", tb, tb[0] > 195 and tb[1] < 140 and tb[2] < 70)):
        print("%-18s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s is not the colour it should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"thriftgeo": (-58, 16), "seacampiongeo": (-58, 26), "buttercupgeo": (-58, 14), "clovergeo": (-58, 24), "trefoilgeo": (-58, 30)}
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("thriftgeo_0", "thriftgeo_1"), 16, 0.06), (("seacampiongeo_0", "trefoilgeo_0"), 24, 0.06), (("buttercupgeo_0", "buttercupgeo_1"), 12, 0.2), (("clovergeo_0", "clovergeo_1"), 20, 0.08),
]


def meadow(sc):
    """Dark soil and old turf under them."""
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.07, 0.075, 0.04, 1)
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
        path = "/tmp/meadowgeo_row_%s.png" % kinds[0]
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
        build_meadowgeo_textures()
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
        bu.PLANTS, wg.woodland = PLANTS, meadow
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
