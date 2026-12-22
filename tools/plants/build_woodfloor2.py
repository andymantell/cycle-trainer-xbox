# build_woodfloor2.py - the English woods' floor as real geometry, for where the rider is close enough to see that
# tools/plants/build_woodfloor.py's litter, fungi and stump are pictures on cards. After photographs of each (a
# beech wood's copper floor in November, litter and fungi close up, moss over a log and over old litter, bracken
# green and gone brown, wood sorrel, wood anemone, sulphur tuft at the foot of a mossy trunk):
#   leafgeo_0/1     AUTUMN's fallen leaves: a loose patch of single oak leaves (lobed) and beech leaves (oval, wavy
#                   edged), copper, tan, yellow-brown, a few still yellow-green; every leaf a curled surface of its
#                   own lying ON the ground or on the leaves under it, some cupped, some with their tips turned up.
#   leafgeo_2/3     the same in SPRING: last year's leaves, dark, wet, flat, frayed and holed, a few rotted to lace.
#   twiggeo_0/1     a scatter of fallen twigs: thin forking sticks, solid tubes, grey-brown, a few with lichen.
#   stumpgeo_0      a sawn, rotting broadleaf stump: fluted bark, root flares going under the soil, the cut face
#                   weathered grey (rings, cracks), moss on the rim and down the shaded side; sulphur tuft (Hypholoma
#                   fasciculare) crowded at its foot and up one side: every cap a dome with gills under it, on a stem.
#   stumpgeo_1      an older, softer stump, broken and hollow at the top, mostly moss; tiers of bracket fungi (turkey
#                   tail's zoned shelves, two bigger pale-edged brackets).
#   mossgeo_0/1     a cushion of feather moss: a lumpy mound, shoots standing off it, its edge a ragged fringe thinning
#                   into the ground (so that it can sit over a root or a stone and look grown there); a few old
#                   leaves caught on top.
#   brackengeo_0/1  bracken (Pteridium aquilinum), green: tall stiff stipes, each carrying a broad triangular blade
#                   held near-horizontal; the pinnae and their pinnules modelled (a pinnule's lobes are a cut-out).
#   brackengeo_2/3  the same in AUTUMN, rust-brown, some fronds broken over and lying down.
#   sorrelgeo_0     wood sorrel (Oxalis acetosella): trefoils of three heart-shaped folded leaflets on thin stalks;
#                   white cups of five petals, veined lilac.
#   anemonegeo_0    wood anemone (Anemone nemorosa): a whorl of three deeply cut three-part leaves on each stem, a white
#                   six-tepalled flower above it (some open to the sky, some nodding half shut); leaves from the ground.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump:
#   <name>.glb       near: within about 5 m of the camera (see NEAR below for each kind's triangles)
#   <name>_mid.glb     200 -   500 triangles: to about 14 m
#   <name>_far.glb      30 -    80 triangles: beyond, out to about 60 m (the silhouette and the average colour)
# One atlas, "woodfloor2". Skins the geometry is wrapped in (bark, cut wood, moss, caps, gills, brackets, sorrel
# leaflets, petals, stems: opaque, the shape is the mesh's), and cut-out cells where the detail is finer than
# triangles can afford: a leaf's lobes and teeth (the mesh follows its outline, lobe by lobe), a bracken pinnule's
# lobes, a moss shoot, the moss's fringe, an anemone leaf's cuts; and, for the lower levels, a whole pinna and frond.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_woodfloor2.py              # textures + models + check + previews
#     python3 -I tools/plants/build_woodfloor2.py textures     # only the atlas
#     python3 -I tools/plants/build_woodfloor2.py models       # only the .glb files, all three levels (needs the atlas)
#     python3 -I tools/plants/build_woodfloor2.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_woodfloor2.py previews     # Cycles previews (CPU) of each model + the line-up
#     python3 -I tools/plants/build_woodfloor2.py lineup       # only the line-up
#     python3 -I tools/plants/build_woodfloor2.py models previews stumpgeo_0   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{leafgeo_0..3,twiggeo_0/1,stumpgeo_0/1,mossgeo_0/1,brackengeo_0..3,sorrelgeo_0,anemonegeo_0}{,_mid,_far}.glb
#     game/assets/plants/textures/woodfloor2_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, woodfloor2_lineup.png (the line-up also to LINEUP_COPY, if its folder is there)
#
# Conventions as build_woodgeo.py (whose surfaces, tubes and cells these are made with): Y up, metres, origin at
# the base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:woodfloor2", no images
# embedded, baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside
# [0,1] and kept inside their cells (the lower levels' skins to a smaller middle). Smooth normals. The models that
# lie flat (leaves, twigs, moss) touch y = 0 all across their patch. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_woodgeo as wg  # noqa: E402  (surf(), gtube(), the cells' UVs, the previews)
from build_plants import Canvas, MeshBuilder, fbm, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _mix, finish_plant  # noqa: E402
from build_woodgeo import PAD, _d, _rolled, blit, cell_canvas, cubic, cuv, dirh, disc, fill, gauss, gtube, mid_of, perp, piece, ramp, ring, strip, surf  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "woodfloor2"
LINEUP_COPY = "/mnt/project-files/woodfloor2-lineup.png"  # (a shared folder: the line-up is copied there when it exists)
GA = 2.39996  # the golden angle
LODS = ("", "_mid", "_far")
NEAR = {"leafgeo": (600, 2000), "twiggeo": (600, 2000), "mossgeo": (600, 1500), "stumpgeo": (1000, 3000), "brackengeo": (1000, 3000),
        "sorrelgeo": (1000, 3000), "anemonegeo": (1000, 3000)}
FLAT = ("leafgeo", "twiggeo", "mossgeo")  # (these lie on the ground: their lowest points are at y = 0 all across them)
GREEN, BROWN = 0, 1


def budget(name, lod):
    return {"": NEAR[name.split("_")[0]], "_mid": (200, 500), "_far": (30, 80)}[lod]


# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# Fallen leaves, cut out, the stalk at the bottom: eight of autumn, four of spring (see LEAF_KINDS).
LEAF = [(80 * i, 0, 80 * i + 80, 160) for i in range(12)]
# Skins (opaque). A twig's bark (U once round it), and one with lichen.
TW_BARK = [(960, 0, 992, 176), (992, 0, 1024, 176)]
# The stumps: furrowed bark (U round the stump, mirrored: tiles), an old stump's soft bare wood, the sawn face
# looked down on, moss; a bracket's zoned top (U along its rim, V from the wood out to the rim), its pale pores;
# sulphur tuft's cap looked down on (a young one, an older one), its gills looked up at, its stem.
BARK = [(0, 176, 256, 432), (256, 176, 512, 432)]
CUT = (512, 176, 704, 368)
MOSS = (704, 176, 896, 432)
BRK_TOP = [(896, 176, 1024, 272), (576, 784, 704, 880)]
BRK_UNDER = (896, 272, 960, 336)
GILL = (960, 272, 1024, 336)
CAP = [(896, 336, 960, 400), (960, 336, 1024, 400)]
MSTEM = (896, 400, 928, 432)
# Cut-outs of moss: a few shoots standing (the base at the bottom), the fringe of a cushion (solid at the bottom,
# thinning to single shoots at the top), a ragged patch (for a stump's side).
MOSS_TUFT = [(512, 368, 576, 432), (576, 368, 640, 432), (640, 368, 704, 432)]
MOSS_FRINGE = [(0, 432, 128, 624), (128, 432, 256, 624)]
MOSS_PATCH = (256, 432, 448, 624)
# Bracken, [GREEN] and [BROWN]: a pinnule lying along X (its base on the left: the mesh tapers with it), a whole
# pinna likewise, a whole blade (base at the bottom), the stipe.
BR_PINNULE = [[(448, 432, 640, 480), (448, 480, 640, 528)], [(448, 528, 640, 576), (448, 576, 640, 624)]]
BR_PINNA = [[(640, 432, 896, 480), (640, 480, 896, 528)], [(640, 528, 896, 576), (640, 576, 896, 624)]]
BR_FROND = [(0, 624, 288, 1024), (288, 624, 576, 1024)]
BR_STIPE = [(704, 784, 736, 1024), (736, 784, 768, 1024)]
# Wood sorrel: a leaflet (its crease up the middle), a petal, the stalk. Wood anemone: a tepal, the flower's
# middle looked into, the stem, plain leaf green (the far level); cut-outs of one division of a leaf and of a whole leaf.
SO_LEAF = (896, 432, 960, 496)
SO_PETAL = (960, 432, 1024, 496)
AN_TEPAL = (896, 496, 960, 560)
AN_CENTRE = (960, 496, 1024, 560)
SO_STEM = (896, 560, 928, 624)
AN_STEM = (928, 560, 960, 624)
AN_GREEN = (960, 560, 1024, 624)
AN_SEG = [(576, 624, 672, 784), (672, 624, 768, 784)]
AN_LEAF = (768, 624, 1024, 880)


def mx(a, b, t):
    """Colour a to colour b by the field t."""
    t = np.clip(np.asarray(t, np.float32), 0, 1)[..., None]
    return a * (1 - t) + b * t


def tri(t):
    """0..1..0 as t goes 0..1..2: a skin mirrored so that it tiles."""
    return 1.0 - abs(1.0 - (t % 2.0))


def over(cv, sub, rect):
    """Lay a cell's canvas over what is painted in the cell already."""
    x0, y0 = int(rect[0] * SS), int(rect[1] * SS)
    sl = (slice(y0, y0 + sub.h), slice(x0, x0 + sub.w))
    a = sub.a
    cv.rgb[sl] = cv.rgb[sl] * (1 - a[..., None]) + sub.rgb
    cv.hgt[sl] = cv.hgt[sl] * (1 - a) + sub.hgt
    cv.rough[sl] = cv.rough[sl] * (1 - a) + sub.rough
    cv.a[sl] = cv.a[sl] + a * (1 - cv.a[sl])


def streaks(rng, h, w, k, beta=2.0, fmin=1.0):
    """Noise drawn out `k` times along V (tiles along U): grain, furrows."""
    m = max(2, h // k)
    n = fbm(rng, m, w, beta, fmin)
    y = (np.arange(h) + 0.5) / h * m - 0.5
    i0 = np.floor(y).astype(int)
    f = (y - i0)[:, None].astype(np.float32)
    return n[i0 % m] * (1 - f) + n[(i0 + 1) % m] * f


def px(rect):
    return (rect[3] - rect[1]) * SS, (rect[2] - rect[0]) * SS


# ----------------------------------------------------------------------------------------------
# painting: the leaves
# ----------------------------------------------------------------------------------------------
PET = 0.07  # the stalk's share of a leaf's length
# shape, lobes a side (oak), colours (dark, middle, light, veins), how green still, state, roughness
LEAF_KINDS = [
    dict(shape="oak", lobes=4.5, col=(rgb(118, 60, 28), rgb(162, 92, 42), rgb(194, 124, 60), rgb(206, 150, 92)), state="dry"),      # copper
    dict(shape="oak", lobes=3.5, col=(rgb(140, 102, 60), rgb(176, 138, 88), rgb(202, 168, 114), rgb(216, 188, 140)), state="dry"),  # tan
    dict(shape="oak", lobes=4.5, col=(rgb(140, 96, 34), rgb(184, 138, 48), rgb(210, 170, 70), rgb(222, 192, 116)), state="dry"),    # yellow-brown
    dict(shape="oak", lobes=3.5, col=(rgb(150, 124, 40), rgb(190, 168, 54), rgb(212, 194, 76), rgb(214, 204, 120)), state="dry", green=rgb(126, 140, 50)),
    dict(shape="beech", col=(rgb(132, 64, 28), rgb(178, 96, 38), rgb(206, 130, 54), rgb(214, 154, 90)), state="dry"),               # copper
    dict(shape="beech", col=(rgb(150, 84, 30), rgb(196, 122, 42), rgb(218, 152, 60), rgb(224, 176, 104)), state="dry"),             # orange
    dict(shape="beech", col=(rgb(134, 98, 60), rgb(170, 132, 84), rgb(196, 160, 108), rgb(208, 180, 132)), state="dry"),            # tan
    dict(shape="beech", col=(rgb(160, 136, 42), rgb(200, 178, 56), rgb(220, 200, 82), rgb(220, 208, 124)), state="dry", green=rgb(128, 146, 52)),
    dict(shape="oak", lobes=4.5, col=(rgb(46, 30, 20), rgb(72, 48, 30), rgb(98, 68, 44), rgb(114, 88, 62)), state="rot"),
    dict(shape="oak", lobes=3.5, col=(rgb(84, 68, 50), rgb(112, 94, 72), rgb(138, 120, 96), rgb(150, 134, 108)), state="skel"),
    dict(shape="beech", col=(rgb(52, 32, 20), rgb(80, 50, 30), rgb(106, 70, 42), rgb(122, 90, 62)), state="rot"),
    dict(shape="beech", col=(rgb(80, 62, 44), rgb(108, 88, 64), rgb(134, 114, 88), rgb(148, 130, 104)), state="skel"),
]
AUTUMN_LEAVES, SPRING_LEAVES = [0, 0, 1, 2, 3, 4, 4, 4, 5, 5, 6, 7], [8, 8, 8, 10, 10, 10, 10, 9, 11, 1, 6]


def oak_hw(b, lobes=4.5, deep=0.42):
    """Half the width of an oak leaf at b along its blade (0..1), as a share of its greatest: widest beyond the
    middle, rounded lobes (the last at the tip), the sinuses between them going `deep` of the way to the midrib."""
    b = np.clip(b, 0, 1)
    env = np.minimum(b ** 0.75 * np.sqrt(np.clip(1 - b ** 3, 0, 1)) / 0.62, 1.0)
    lob = 0.5 + 0.5 * np.cos(2 * math.pi * (lobes * b - lobes % 1.0))
    return env * (1 - deep * (1 - lob) ** 0.8)


def beech_hw(b):
    """A beech leaf's: oval, pointed, its edge waving a little between the veins' ends."""
    b = np.clip(b, 0, 1)
    return np.clip(np.sin(math.pi * b ** 0.85), 0, 1) ** 0.7 * (1 + 0.035 * np.cos(2 * math.pi * 9 * b)) / 1.035


def leaf_hw(kd, b):
    return oak_hw(b, kd["lobes"]) if kd["shape"] == "oak" else beech_hw(b)


def paint_leaf(cv, rng, rect, kd):
    h, w = px(rect)
    n1, n2, n3, n4 = fbm(rng, h, w, 2.6, 1.0), fbm(rng, h, w, 1.4, 6.0), fbm(rng, h, w, 2.0, 3.0), fbm(rng, h, w, 0.7, 9.0)
    dark, midc, light, vein = kd["col"]
    state = kd["state"]
    nv = kd["lobes"] if kd["shape"] == "oak" else 8.0

    def fn(u, v):
        x = (u - 0.5) * 2
        ax = np.abs(x)
        b = np.clip((v - PET) / (1 - PET), 0, 1)
        hw = leaf_hw(kd, b) * 0.88
        if state != "dry":  # frayed
            hw = hw * (1 - 0.2 * np.clip(n3, 0, 1.4))
        q = ax / np.maximum(hw, 1e-3)
        alpha = np.clip((hw - ax) * w / 2 + 0.5, 0, 1) * (v > PET)
        rib = gauss(x, 0.028 + 0.035 * (1 - b))
        s = b - ax * 0.36  # (the side veins run out and towards the tip: one into each lobe)
        sv = gauss(((s * nv - nv % 1.0 + 0.5) % 1.0) - 0.5, 0.075) * smoothstep(0.02, 0.12, ax)
        c = ramp(np.clip(0.5 + 0.3 * n1 + 0.08 * n2, 0, 1), [(0.0, dark), (0.5, midc), (1.0, light)])
        if "green" in kd:  # still green along the veins and in patches
            c = mx(c, kd["green"], 0.2 + 0.45 * n3 + 0.5 * rib + 0.3 * sv - 0.5 * smoothstep(0.4, 1.0, q))
        edge = smoothstep(0.55, 1.0, q)
        c = c * (1 + 0.06 * n2 - (0.2 if state == "dry" else 0.1) * edge)[..., None]
        c = mx(c, dark * 0.55, 0.75 * smoothstep(1.2, 1.9, 0.7 * n4 + 0.9 * n3))  # spots
        c = mx(c, vein, 0.7 * rib + 0.42 * sv)
        if state == "rot":
            alpha = alpha * (1 - smoothstep(1.15, 1.35, n3 + 0.35 * n4))  # eaten through
        if state == "skel":  # only the veins and their net left, and a rag or two of blade
            net = smoothstep(0.2, 0.1, np.abs(n4))
            alpha = alpha * np.clip(np.maximum.reduce([smoothstep(0.2, 0.4, rib), smoothstep(0.4, 0.6, sv), net, smoothstep(0.7, 0.9, n3)]), 0, 1)
        stalk = np.clip((0.035 - ax) * w / 2 + 0.5, 0, 1) * (v < PET + 0.1) * (v > 0.012)
        alpha = np.maximum(alpha, stalk)
        hg = 1.6 * rib + 0.9 * sv + 0.35 * n2 - 0.7 * edge + 0.3 * n1
        return c, hg, {"dry": 0.72, "rot": 0.56, "skel": 0.65}[state], alpha
    fill(cv, rect, fn)


def paint_twig(cv, rng, rect, lichen):
    h, w = px(rect)
    n1, n2, n3 = fbm(rng, h, w, 2.0, 1.0), streaks(rng, h, w, 8, 1.6), fbm(rng, h, w, 0.6, 10.0)

    def fn(u, v):
        c = mx(rgb(78, 64, 52), rgb(146, 130, 110), 0.5 + 0.28 * n1 + 0.2 * n2)
        c = mx(c, rgb(170, 160, 140), 0.6 * smoothstep(1.7, 2.2, n3))  # lenticels
        c = mx(c, rgb(34, 28, 24), 0.6 * smoothstep(0.3, 0.0, np.abs(n2 + 0.4 * n1)))
        return c, 0.9 * n2 + 0.4 * n1, 0.85
    fill(cv, rect, fn)
    if lichen:  # grey-green crusts and leafy bits, a little yellow
        sub = cell_canvas(rect)
        ww, hh = rect[2] - rect[0], rect[3] - rect[1]
        for _ in range(46):
            p = np.array([rng.uniform(0, ww), rng.uniform(0, hh)])
            col = rgb(206, 178, 62) if rng.random() < 0.15 else _mix(rgb(142, 158, 132), rgb(190, 200, 176), rng.random())
            for _ in range(int(rng.integers(3, 8))):
                q = p + rng.normal(0, 2.6, 2)
                sub.capsule(q, q + rng.normal(0, 1.2, 2), rng.uniform(1.0, 2.6), rng.uniform(0.8, 2.0), col * rng.uniform(0.9, 1.08), col, hamp=1.6, rough=0.9)
        over(cv, sub, rect)


# ----------------------------------------------------------------------------------------------
# painting: the stumps and what grows on them
# ----------------------------------------------------------------------------------------------
def paint_bark(cv, rng):
    h, w = px(BARK[0])
    n1, n2, n3 = streaks(rng, h, w, 40, 3.0, 9.0), fbm(rng, h, w, 2.2, 1.0), fbm(rng, h, w, 1.0, 8.0)

    def bark(u, v):  # grey-brown plates between deep furrows; damp and green with algae towards the ground
        f = n1 + 0.16 * n2 + 0.1 * n3
        crack = smoothstep(0.3, 0.04, np.abs(f))
        c = mx(rgb(74, 62, 52), rgb(150, 136, 118), 0.5 + 0.2 * n2 + 0.16 * n3 + 0.22 * np.clip(np.abs(f) - 0.3, 0, 1.5))
        c = mx(c, rgb(18, 14, 11), 0.92 * crack)
        c = mx(c, rgb(78, 100, 42), 0.42 * np.clip(0.9 * smoothstep(0.45, 0.0, v) + 0.5 * n2 - 0.1, 0, 1) * (1 - crack))
        c = c * (0.8 + 0.2 * smoothstep(0.0, 0.3, v))[..., None]
        return c, -3.4 * crack + 0.9 * np.clip(np.abs(f), 0, 1.5) + 0.4 * n3, 0.9
    fill(cv, BARK[0], bark)
    n1, n2, n3, n4 = streaks(rng, h, w, 14, 1.2, 3.0), fbm(rng, h, w, 2.2, 1.0), fbm(rng, h, w, 1.0, 8.0), streaks(rng, w, h, 10, 1.4, 3.0).T

    def soft(u, v):  # bare wood gone soft: red-brown and grey along the grain, breaking into cubes; dark and wet low down
        c = mx(rgb(96, 60, 38), rgb(150, 118, 90), 0.5 + 0.25 * n2 + 0.22 * n1)
        c = mx(c, rgb(132, 126, 114), 0.7 * smoothstep(0.2, 1.0, n2 + 0.3 * n3))  # weathered grey
        crack = np.maximum(smoothstep(0.22, 0.0, np.abs(n1)), 0.8 * smoothstep(0.1, 0.0, np.abs(n4 + 0.3 * n2)))
        c = mx(c, rgb(30, 20, 14), 0.8 * crack)
        c = mx(c, rgb(64, 84, 36), 0.45 * (0.6 * smoothstep(0.5, 0.0, v) + 0.4 * n3))
        c = c * (0.7 + 0.3 * smoothstep(0.0, 0.4, v))[..., None]
        return c, -2.4 * crack + 0.6 * n1 + 0.3 * n3, 0.88
    fill(cv, BARK[1], soft)
    h, w = px(CUT)
    n1, n2, n3 = fbm(rng, h, w, 2.4, 1.0), fbm(rng, h, w, 1.4, 5.0), fbm(rng, h, w, 2.0, 2.0)
    cracks = [(rng.uniform(0, 6.28), rng.uniform(0.0, 0.35), rng.uniform(0.6, 1.0), rng.uniform(0.6, 1.3)) for _ in range(9)]

    def cut(u, v):  # weathered grey; the rings; cracks from the heart; the heart gone brown and soft; algae round the edge
        x, y = u - 0.5 + 0.03, v - 0.5 - 0.02
        r, a = np.hypot(x, y) * 2, np.arctan2(y, x)
        rt = np.hypot(u - 0.5, v - 0.5) * 2
        rings = 0.5 + 0.5 * np.sin((r * (1 + 0.05 * np.sin(3 * a + 1.0)) + 0.02 * n1) * 2 * math.pi * 19 + 1.2 * n3)
        c = mx(rgb(112, 104, 94), rgb(166, 158, 144), 0.5 + 0.3 * n1 + 0.1 * n2) * (0.9 + 0.13 * rings)[..., None]
        crack = np.zeros_like(r)
        for ak, r0, r1, wk in cracks:
            da = np.abs((a - ak + math.pi) % (2 * math.pi) - math.pi)
            crack = np.maximum(crack, gauss(da * np.maximum(r, 0.03), 0.007 * wk * (1.3 - 0.7 * r)) * smoothstep(r0 - 0.05, r0 + 0.1, r) * smoothstep(r1 + 0.05, r1 - 0.05, r))
        heart = gauss(r, 0.26) * (0.7 + 0.3 * n3)
        c = mx(c, rgb(72, 50, 34), 0.7 * heart)
        c = mx(c, rgb(84, 108, 52), 0.5 * smoothstep(0.55, 0.95, rt) * (0.35 + 0.5 * n1))
        c = mx(c, rgb(26, 22, 18), 0.85 * crack)
        c = mx(c, rgb(58, 48, 40), smoothstep(0.9, 0.95, rt))  # the bark round it
        return c, 0.5 * rings - 3.0 * crack - 1.2 * heart + 0.4 * n2, 0.8
    fill(cv, CUT, cut)


def moss_col(rng):
    return _mix(rgb(76, 118, 22), rgb(172, 198, 54), rng.random() ** 0.8) * rng.uniform(0.9, 1.08)


def moss_shoot(cv, rng, p, ang, ln, col=None):
    """A shoot of feather moss: a thread with little branches both sides, shorter to its tip, the tip brightest."""
    col = moss_col(rng) if col is None else col
    p, d = np.asarray(p, float), _d(ang)
    n = max(3, int(ln / 2.3))
    for i in range(n):
        g = (i + 0.6) / n
        ll = ln * 0.34 * (1 - 0.75 * g ** 1.5) + 0.9
        for s in (-1, 1):
            cv.leaf(p + d * ln * g, ang + s * math.radians(rng.uniform(48, 66)), ll, max(1.2, ll * 0.44), col * rng.uniform(0.86, 1.1), hamp=1.0, rough=0.78, rib=0.0)
    cv.capsule(p, p + d * ln * 0.85, 0.8, 0.45, col * 0.78, col, hamp=1.2, rough=0.78)
    cv.leaf(p + d * ln * 0.78, ang, ln * 0.27, 1.6, np.minimum(col * 1.16, 1.0), hamp=1.3, rough=0.75, rib=0.0)


def paint_moss(cv, rng):
    h, w = px(MOSS)
    n1, n2 = fbm(rng, h, w, 2.4, 1.0), fbm(rng, h, w, 1.2, 8.0)
    fill(cv, MOSS, lambda u, v: (mx(rgb(50, 84, 18), rgb(112, 146, 34), 0.5 + 0.3 * n1 + 0.15 * n2), 0.6 * n1, 0.8))
    sub = cell_canvas(MOSS)
    ww, hh = MOSS[2] - MOSS[0], MOSS[3] - MOSS[1]
    for _ in range(820):  # the shoots lying over one another every way
        moss_shoot(sub, rng, (rng.uniform(-4, ww + 4), rng.uniform(-4, hh + 4)), rng.uniform(0, 6.28), rng.uniform(11, 21))
    over(cv, sub, MOSS)
    for rect in MOSS_TUFT:  # a few shoots standing up from one foot
        sub = cell_canvas(rect)
        ww, hh = rect[2] - rect[0], rect[3] - rect[1]
        for k in range(int(rng.integers(5, 8))):
            a = rng.uniform(-0.6, 0.6)
            moss_shoot(sub, rng, (ww / 2 + rng.uniform(-4, 4), hh - PAD - 1), a, min((hh - 2 * PAD - 8) * rng.uniform(0.55, 1.0), (ww / 2 - PAD - 6) / max(abs(math.sin(a)), 0.2)))
        blit(cv, sub, rect)
    for rect in MOSS_FRINGE:  # solid at the bottom, then thinner, then single shoots and specks
        sub = cell_canvas(rect)
        ww, hh = rect[2] - rect[0], rect[3] - rect[1]
        x = 26.0
        while x < ww - 26:  # (its sides ragged too: the pieces overlap, and no straight edge shows)
            r = rng.uniform(10, 20)
            sub.capsule((x, hh), (x, hh - rng.uniform(16, 50)), r, r * 0.8, rgb(54, 88, 18), rgb(78, 116, 24), hamp=0.5, rough=0.8)
            x += r * 0.7
        for k in range(620):
            fy = rng.random() ** 1.9
            ln = rng.uniform(8, 15) * (1 - 0.3 * fy)
            y = hh - 4 - fy * (hh - 2 * PAD - 20)
            x = ww / 2 + (ww / 2 - PAD - 9) * float(np.clip(rng.normal(0, 0.5), -1, 1))
            moss_shoot(sub, rng, (x, y), rng.normal(0, 0.45) if fy > 0.25 else rng.uniform(0, 6.28), ln)
        blit(cv, sub, rect)
    sub = cell_canvas(MOSS_PATCH)  # a patch, thick in the middle, shoots straggling out of it all round
    ww = MOSS_PATCH[2] - MOSS_PATCH[0]
    c0 = np.array([ww / 2, ww / 2])
    lob = [(rng.uniform(0.05, 0.16), k, rng.uniform(0, 6.28)) for k in (2, 3, 5)]
    rad = lambda a: 1 + sum(am * math.cos(k * a + ph) for am, k, ph in lob)
    for _ in range(70):
        a, r = rng.uniform(0, 6.28), ww * 0.27 * math.sqrt(rng.random())
        q = c0 + np.array([math.cos(a), math.sin(a)]) * r * rad(a)
        sub.capsule(q, q + rng.normal(0, 4, 2), rng.uniform(10, 18), rng.uniform(8, 14), rgb(46, 78, 18), rgb(70, 108, 24), hamp=0.5, rough=0.8)
    for _ in range(900):
        a, r = rng.uniform(0, 6.28), ww * 0.39 * rng.random() ** 0.6
        q = c0 + np.array([math.cos(a), math.sin(a)]) * r * rad(a)
        ang = rng.uniform(0, 6.28) if r < ww * 0.2 else math.atan2(q[0] - c0[0], -(q[1] - c0[1])) + rng.normal(0, 0.6)
        moss_shoot(sub, rng, q, ang, rng.uniform(8, 14))
    blit(cv, sub, MOSS_PATCH)


def paint_fungi(cv, rng):
    for i, rect in enumerate(CAP):
        h, w = px(rect)
        n1, n2 = fbm(rng, h, w, 2.2, 1.0), fbm(rng, h, w, 0.8, 8.0)

        def cap(u, v, i=i, n1=n1, n2=n2):  # sulphur yellow, orange-brown at the middle, paler and a little green at the rim
            x, y = u - 0.5, v - 0.5
            r, a = np.clip(np.hypot(x, y) * 2 / 0.94, 0, 1.3), np.arctan2(y, x)
            if i == 0:
                c = ramp(r, [(0.0, rgb(184, 98, 30)), (0.22, rgb(208, 134, 40)), (0.48, rgb(230, 190, 62)), (0.85, rgb(238, 212, 96)), (1.0, rgb(218, 204, 110))])
            else:  # older: tawnier, the middle brick
                c = ramp(r, [(0.0, rgb(150, 70, 26)), (0.3, rgb(190, 110, 36)), (0.6, rgb(214, 162, 56)), (0.88, rgb(224, 190, 84)), (1.0, rgb(190, 170, 90))])
                c = mx(c, rgb(120, 70, 30), 0.5 * smoothstep(1.6, 2.2, n2))
            fib = np.sin(a * 36 + 2.5 * n1) * smoothstep(0.3, 1.0, r)
            return c * (1 + 0.035 * fib + 0.05 * n1)[..., None], 0.35 * fib + 0.3 * n1, 0.42
        fill(cv, rect, cap)
    h, w = px(GILL)
    n1 = fbm(rng, h, w, 2.2, 1.0)

    def gill(u, v):  # crowded gills, sulphur going olive
        x, y = u - 0.5, v - 0.5
        r, a = np.hypot(x, y) * 2, np.arctan2(y, x)
        g = 0.5 + 0.5 * np.sin(a * 44)
        c = mx(rgb(98, 94, 50), rgb(176, 166, 82), g) * (0.85 + 0.2 * np.clip(r, 0, 1) + 0.05 * n1)[..., None]
        return mx(c, rgb(214, 190, 100), smoothstep(0.3, 0.12, r)), 1.2 * g, 0.7
    fill(cv, GILL, gill)
    h, w = px(MSTEM)
    n1 = streaks(rng, h, w, 6, 1.4)

    def stem(u, v):  # rusty at the foot, sulphur above
        c = ramp(v, [(0.0, rgb(138, 76, 34)), (0.35, rgb(190, 142, 62)), (0.7, rgb(224, 200, 104)), (1.0, rgb(234, 216, 126))])
        return c * (1 + 0.07 * n1)[..., None], 0.6 * n1, 0.6
    fill(cv, MSTEM, stem)
    zones = [rgb(54, 38, 28), rgb(112, 114, 120), rgb(150, 84, 44), rgb(72, 56, 46), rgb(188, 148, 100), rgb(96, 62, 40), rgb(134, 128, 122), rgb(170, 118, 60)]
    for i, rect in enumerate(BRK_TOP):
        h, w = px(rect)
        n1, n2, n3 = streaks(rng, w, h, 10, 1.6).T, fbm(rng, h, w, 2.0, 2.0), streaks(rng, h, w, 6, 1.2, 4.0)

        def top(u, v, i=i, n1=n1, n2=n2, n3=n3):
            if i == 0:  # turkey tail: velvety zones of brown, grey, rust and tan, a cream rim
                z = v * 6.4 + 0.5 * n1 + 0.15 * n2
                k = np.floor(z).astype(int)
                f = smoothstep(0.0, 0.28, z - k)
                zc = np.array(zones, np.float32)
                c = zc[(k - 1) % len(zones)] * (1 - f[..., None]) + zc[k % len(zones)] * f[..., None]
                c = mx(c * (1 + 0.06 * n3)[..., None], rgb(236, 226, 198), smoothstep(0.9, 0.96, v + 0.012 * n1))
                return c, 0.9 * np.sin(z * 2 * math.pi) + 0.4 * n3, 0.86
            # a bigger, harder bracket: a grey-brown crust in broad ridges, the growing edge white
            z = v * 4.0 + 0.3 * n1
            c = ramp(np.clip(v + 0.05 * n1, 0, 1), [(0.0, rgb(70, 56, 44)), (0.45, rgb(112, 92, 72)), (0.78, rgb(150, 122, 92)), (0.88, rgb(224, 212, 188)), (1.0, rgb(242, 234, 216))])
            c = c * (0.9 + 0.1 * np.sin(z * 2 * math.pi) + 0.06 * n2)[..., None]
            return c, 1.2 * np.sin(z * 2 * math.pi) + 0.4 * n2, 0.8
        fill(cv, rect, top)
    h, w = px(BRK_UNDER)
    n1, n2 = fbm(rng, h, w, 2.2, 1.0), fbm(rng, h, w, 0.4, 12.0)
    fill(cv, BRK_UNDER, lambda u, v: (mx(rgb(206, 192, 160), rgb(240, 232, 208), 0.6 + 0.25 * n1 + 0.1 * n2), 0.5 * n2, 0.75))


# ----------------------------------------------------------------------------------------------
# painting: bracken
# ----------------------------------------------------------------------------------------------
BR_PAL = [
    dict(lo=rgb(58, 108, 34), hi=rgb(112, 160, 56), rib=rgb(150, 178, 88), rough=0.52),   # green
    dict(lo=rgb(104, 58, 30), hi=rgb(182, 124, 66), rib=rgb(150, 104, 60), rough=0.78),   # gone over: rust, tan
]
PINNULE_TAPER, PINNA_TAPER = 0.4, 0.3  # a cell's far end, as a share of its near end's width: the meshes taper likewise


def br_col(rng, pal):
    return _mix(pal["lo"], pal["hi"], rng.random()) * rng.uniform(0.93, 1.06)


def paint_pinnule(cv, rng, rect, nl, pal):
    """A pinnule lying along X: `nl` rounded lobes a side, leaning to the tip, joined along the midvein, the whole
    tapering as the mesh does."""
    h, w = px(rect)
    tone = rng.random((nl + 3, 2)).astype(np.float32)
    n1 = fbm(rng, h, w, 2.0, 2.0)

    def fn(u, v):
        d = np.abs(v - 0.5) * 2
        env = (1 - (1 - PINNULE_TAPER) * u) * np.sqrt(np.clip(1 - u ** 4, 0, 1)) * 0.96
        dd = d / np.maximum(env, 1e-3)
        x = u * nl - 0.4 * dd
        k = np.floor(x)
        a = x - k
        hw = np.where(dd < 0.45, 0.47, 0.47 * np.sqrt(np.clip(1 - ((dd - 0.45) / 0.53) ** 2, 0, 1)))
        lobe = (hw - np.abs(a - 0.5)) * (w / nl) + 0.5
        solid = (0.4 - dd) * env * (h / 2) + 0.5
        alpha = np.clip(np.maximum(lobe, solid), 0, 1) * np.clip((1 - dd) * env * (h / 2) + 0.5, 0, 1)
        t = tone[np.clip(k.astype(int) + 1, 0, nl + 2), (v > 0.5).astype(int)]
        c = mx(pal["lo"], pal["hi"], 0.15 + 0.7 * t + 0.12 * n1)
        dome = np.sqrt(np.clip(1 - ((a - 0.5) / np.maximum(hw, 1e-3)) ** 2, 0, 1))
        c = c * (0.86 + 0.16 * dome + 0.04 * n1)[..., None]
        c = mx(c, pal["rib"], 0.75 * gauss(dd, 0.09))
        return c, 1.5 * dome * (dd > 0.2) + 1.2 * gauss(dd, 0.1), pal["rough"], alpha
    fill(cv, rect, fn)


def br_pinna(cv, rng, p, ang, ln, wd, pal, taper=PINNA_TAPER):
    """A pinna painted whole: a comb of pinnules along a costa, `wd` long at its base, shorter to its tip."""
    p = np.asarray(p, float)
    m = max(4, int(ln / max(wd * 0.44, 2.2)))
    col = br_col(rng, pal)
    for i in range(m):
        g = (i + 0.5) / m
        ll = wd * (1 - (1 - taper) * g) * (0.96 if g < 0.9 else 0.6)
        for s in (-1, 1):
            cv.leaf(p + _d(ang) * g * ln, ang + s * math.radians(66), ll, max(1.3, ln / m * 0.86), col * rng.uniform(0.88, 1.1), hamp=0.8, rough=pal["rough"], rib=0.05)  # (gaps between them)
    cv.leaf(p + _d(ang) * ln * 0.88, ang, ln * 0.12, max(1.3, wd * 0.3), col, hamp=0.8, rough=pal["rough"])
    cv.capsule(p, p + _d(ang) * ln * 0.92, max(0.7, wd * 0.05), 0.4, pal["rib"], pal["rib"] * 0.95, hamp=1.0, rough=pal["rough"])


FROND_PAIRS = 11


def frond_env(sb):
    """How long bracken's pinnae are along its blade (0 = the lowest pair, 1 = the tip), as a share of the longest:
    a triangle."""
    sb = np.clip(sb, 0, 1)
    return (0.84 + 0.16 * smoothstep(0.0, 0.14, sb)) * (1 - 0.93 * sb) ** 0.9


def frond_at(j, n):
    """Where along the blade the j-th of n pairs of pinnae is."""
    return 0.02 + 0.9 * (j / n) ** 0.92


def paint_bracken(cv, rng):
    for season, pal in enumerate(BR_PAL):
        paint_pinnule(cv, rng, BR_PINNULE[season][0], 9, pal)
        paint_pinnule(cv, rng, BR_PINNULE[season][1], 7, pal)
        for rect in BR_PINNA[season]:
            sub = cell_canvas(rect)
            w, h = rect[2] - rect[0], rect[3] - rect[1]
            br_pinna(sub, rng, (PAD, h / 2), math.pi / 2, w - 2 * PAD, (h / 2 - PAD) * 0.94, pal)
            blit(cv, sub, rect)
        rect = BR_FROND[season]  # a whole blade for the far level
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        cx, yb, hh, hw = w / 2, h - PAD, h - 2 * PAD, w / 2 - PAD
        for j in range(FROND_PAIRS):
            sb = frond_at(j, FROND_PAIRS)
            fwd = math.radians(18 + 25 * sb)
            ln = hw * float(frond_env(sb)) * rng.uniform(0.92, 1.0) / math.cos(fwd) * 0.98
            ln = min(ln, (1 - sb) * hh / max(math.sin(fwd), 0.2) * 0.9)
            for s in (-1, 1):
                br_pinna(sub, rng, (cx, yb - sb * hh), s * (math.pi / 2 - fwd), ln, max(3.0, ln * 0.2), pal)
        br_pinna(sub, rng, (cx, yb - 0.92 * hh), 0.0, 0.075 * hh, 6.0, pal)
        sub.capsule((cx, yb), (cx, yb - 0.95 * hh), 2.4, 0.7, pal["rib"], pal["rib"], hamp=1.4, rough=pal["rough"])
        blit(cv, sub, rect)
        h, w = px(BR_STIPE[season])
        n1 = streaks(rng, h, w, 8, 1.6)
        stops = ([(0.0, rgb(50, 38, 26)), (0.12, rgb(92, 104, 44)), (0.4, rgb(122, 150, 62)), (1.0, rgb(134, 164, 72))] if season == GREEN else
                 [(0.0, rgb(52, 36, 24)), (0.2, rgb(120, 82, 46)), (0.6, rgb(160, 120, 70)), (1.0, rgb(172, 134, 84))])
        fill(cv, BR_STIPE[season], lambda u, v, n1=n1, stops=stops: (ramp(v, stops) * (1 + 0.07 * n1)[..., None], 0.6 * n1, 0.6))


# ----------------------------------------------------------------------------------------------
# painting: wood sorrel, wood anemone
# ----------------------------------------------------------------------------------------------
def an_seg(cv, rng, p, ang, ln, col, depth=1):
    """One division of a wood anemone's leaf: a point, and cut lobes each side that are cut again."""
    p = np.asarray(p, float)
    cv.leaf(p, ang, ln, ln * 0.24, col, hamp=1.0, rough=0.5, rib=0.14)
    for s in (-1, 1):
        for t, a, k in ((0.2, 40, 0.5), (0.45, 32, 0.4)):
            q = p + _d(ang) * ln * t
            aa = ang + s * math.radians(a + rng.normal(0, 4))
            if depth:
                an_seg(cv, rng, q, aa, ln * k * rng.uniform(0.9, 1.05), col * rng.uniform(0.94, 1.06), depth - 1)
            else:
                cv.leaf(q, aa, ln * k, ln * k * 0.32, col, hamp=1.0, rough=0.5, rib=0.14)


def paint_flowers(cv, rng):
    h, w = px(SO_LEAF)
    n1 = fbm(rng, h, w, 2.2, 1.0)

    def leaflet(u, v):  # fresh yellow-green, creased down the middle, fine veins fanning from the base
        c = mx(rgb(88, 152, 44), rgb(138, 192, 70), 0.5 + 0.3 * n1 + 0.2 * (v - 0.5))
        crease = gauss(u - 0.5, 0.03)
        veins = np.sin(np.arctan2(u - 0.5, v + 0.25) * 34) ** 2
        return mx(c * (0.95 + 0.07 * veins)[..., None], rgb(64, 120, 38), 0.6 * crease), -2.4 * crease + 0.5 * veins, 0.5
    fill(cv, SO_LEAF, leaflet)

    def petal(u, v):  # white, veined lilac from the base; a yellow-green spot where it joins
        th = np.arctan2(u - 0.5, v + 0.3)
        vein = gauss(((th * 6.5 + 0.5) % 1.0) - 0.5, 0.11) * smoothstep(1.0, 0.25, v) * smoothstep(0.02, 0.2, v)
        c = mx(np.broadcast_to(rgb(248, 242, 247), u.shape + (3,)), rgb(170, 122, 192), 0.7 * vein)
        c = mx(c, rgb(246, 226, 240), 0.5 * smoothstep(0.5, 1.0, v))
        return mx(c, rgb(212, 216, 110), smoothstep(0.16, 0.02, v)), 0.8 * vein, 0.55
    fill(cv, SO_PETAL, petal)
    fill(cv, SO_STEM, lambda u, v: (ramp(v, [(0.0, rgb(176, 124, 112)), (0.45, rgb(178, 162, 112)), (1.0, rgb(142, 182, 92))]), 0.0, 0.5))

    def tepal(u, v):  # white; faint veins; the least green at the base
        vein = np.sin(np.arctan2(u - 0.5, v + 0.5) * 40) ** 2
        c = np.broadcast_to(rgb(250, 250, 246), u.shape + (3,)) * (0.965 + 0.035 * vein)[..., None]
        c = mx(c, rgb(246, 232, 238), 0.35 * smoothstep(0.25, 0.5, np.abs(u - 0.5)))
        return mx(c, rgb(214, 226, 170), smoothstep(0.14, 0.0, v)), 0.6 * vein + 1.0 * gauss(u - 0.5, 0.2), 0.55
    fill(cv, AN_TEPAL, tepal)
    fill(cv, AN_CENTRE, lambda u, v: (np.broadcast_to(rgb(232, 230, 196), u.shape + (3,)), 0.0, 0.6))
    sub = cell_canvas(AN_CENTRE)  # a boss of green carpels, yellow anthers thick round it
    ww = AN_CENTRE[2] - AN_CENTRE[0]
    c0 = np.array([ww / 2, ww / 2])
    for k in range(70):
        a, r = k * GA, ww * 0.44 * math.sqrt((k + 0.5) / 70)
        q = c0 + np.array([math.cos(a), math.sin(a)]) * r
        col = _mix(rgb(132, 168, 60), rgb(160, 190, 78), rng.random()) if r < ww * 0.17 else _mix(rgb(226, 186, 40), rgb(246, 216, 76), rng.random())
        sub.capsule(q, q, 2.6, 2.6, col * 0.9, col, hamp=1.4, rough=0.6, shade=0.0)
    over(cv, sub, AN_CENTRE)
    fill(cv, AN_STEM, lambda u, v: (ramp(v, [(0.0, rgb(126, 84, 64)), (0.4, rgb(124, 116, 68)), (1.0, rgb(102, 142, 60))]), 0.0, 0.5))
    h, w = px(AN_GREEN)
    n1 = fbm(rng, h, w, 2.2, 1.0)
    fill(cv, AN_GREEN, lambda u, v: (mx(rgb(50, 98, 34), rgb(86, 136, 48), 0.5 + 0.3 * n1), 0.4 * n1, 0.5))
    green = lambda: _mix(rgb(50, 100, 34), rgb(84, 136, 48), rng.random())
    for rect in AN_SEG:
        sub = cell_canvas(rect)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        an_seg(sub, rng, (w / 2, h - PAD), 0.0, (h - 2 * PAD) * 0.98, green())
        blit(cv, sub, rect)
    sub = cell_canvas(AN_LEAF)  # a whole leaf: its stalk, three divisions
    w, h = AN_LEAF[2] - AN_LEAF[0], AN_LEAF[3] - AN_LEAF[1]
    hub = np.array([w / 2, h - PAD - 0.16 * h])
    sub.capsule((w / 2, h - PAD), hub, 2.4, 2.0, rgb(104, 96, 58), rgb(96, 132, 56), hamp=1.0, rough=0.5)
    for a, k in ((-66, 0.5), (66, 0.5), (0, 0.76)):
        an_seg(sub, rng, hub, math.radians(a), h * k, green())
    blit(cv, sub, AN_LEAF)


def build_woodfloor2_textures():
    rng = np.random.default_rng(7741)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    for rect, kd in zip(LEAF, LEAF_KINDS):
        paint_leaf(cv, rng, rect, kd)
    paint_twig(cv, rng, TW_BARK[0], False)
    paint_twig(cv, rng, TW_BARK[1], True)
    paint_bark(cv, rng)
    paint_moss(cv, rng)
    paint_fungi(cv, rng)
    paint_bracken(cv, rng)
    paint_flowers(cv, rng)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: the leaves
# ----------------------------------------------------------------------------------------------
def lpiece(mb, base, d, nr, length, width, rect, droop=0.1, rows=2, taper=PINNULE_TAPER, flip=False):
    """A cut-out cell that lies along X (its base on the left) on a bent, tapering surface: from `base` along `d`,
    its face towards `nr`, curling down towards its tip."""
    side = unit(np.cross(d, nr))
    P, UV = [], []
    for i in range(rows):
        f = i / (rows - 1)
        c = np.asarray(base, float) + d * f * length - nr * droop * length * f * f
        w = 1 - (1 - taper) * f
        a = -w if flip else w
        P.append([c - side * width * 0.5 * w, c + side * width * 0.5 * w])
        UV.append([cuv(rect, f, 0.5 - 0.5 * a), cuv(rect, f, 0.5 + 0.5 * a)])
    surf(mb, P, UV, hint=nr)


class Stack:
    """How high the ground, and what has been laid on it so far, stands, on a grid: what the next leaf rests on."""
    E, CS = 0.75, 0.0125

    def __init__(self, h=None):
        n = int(round(2 * self.E / self.CS))
        self.h = np.zeros((n, n)) if h is None else h

    def ij(self, p):
        n = self.h.shape[0]
        return min(max(int((p[0] + self.E) / self.CS), 0), n - 1), min(max(int((p[2] + self.E) / self.CS), 0), n - 1)

    def at(self, p):
        return float(self.h[self.ij(p)])

    def put(self, p, y):
        i = self.ij(p)
        self.h[i] = max(self.h[i], y)

    def copy(self):
        return Stack(self.h.copy())


EPS = 0.0015  # a leaf lies this far above what is under it


def leaf_rows(kd, lod):
    """A leaf's mesh: (v along the cell, half-width as a share of the cell's) of each row. The full one follows
    the outline (an oak's lobe by lobe, sinus by sinus: the cut-out only rounds them and cuts the teeth)."""
    if lod == "_far":
        return [(0.0, 0.92), (1.0, 0.92)]
    if lod == "_mid":
        return [(0.01, 0.45), (PET + 0.93 * 0.33, 1.0), (PET + 0.93 * 0.68, 1.0), (1.0, 0.42)]
    if kd["shape"] == "oak":
        bs = [j * 0.5 / kd["lobes"] for j in range(int(2 * kd["lobes"]))] + [0.955]
    else:
        bs = [0.0, 0.15, 0.4, 0.65, 0.87, 0.96]
    return [(0.0, 0.0)] + [(PET + (1 - PET) * b, min(1.0, float(leaf_hw(kd, b)) * 0.88 + 0.1)) for b in bs] + [(1.0, 0.0)]


def leaf_curl(lf, x, v):
    """How far a leaf's own curl lifts the point (x across, -1..1; v along): cupped, bent along its length, its
    tip turned up, twisted."""
    e = 2 * (v - 0.5)
    return (lf["cup"] * abs(x) ** 1.5 * lf["W"] * 0.5 + lf["bend"] * lf["L"] * 0.5 * e * e + lf["tipc"] * lf["L"] * float(smoothstep(0.55, 1.0, v)) ** 2
            + lf["tw"] * x * e * lf["W"] * 0.5)


def leaf_point(lf, x, v, scale=1.0):
    d, s = dirh(lf["az"]), dirh(lf["az"] + math.pi / 2)
    p = lf["c"] + d * (v - 0.5) * lf["L"] * scale + s * x * lf["W"] * 0.5 * scale
    h = (leaf_curl(lf, x, v) - lf["h0"]) * lf["hk"] + lf["base"]
    p[1] = max(h, lf["G"].at(p)) + EPS  # it lies on the ground, or draped on what was there before it
    return p


def lay_leaf(rng, G, c, season, kinds=None):
    """A leaf dropped at c on the stack G (which it then is part of)."""
    kind = int(rng.choice(kinds if kinds is not None else (AUTUMN_LEAVES if season == "autumn" else SPRING_LEAVES)))
    kd = LEAF_KINDS[kind]
    oak = kd["shape"] == "oak"
    L = rng.uniform(0.08, 0.125) if oak else rng.uniform(0.06, 0.09)
    crisp = 1.0 if (season == "autumn" and kd["state"] == "dry") else 0.3  # (a wet old leaf has gone limp and flat)
    lf = dict(c=np.array([c[0], 0.0, c[2]]), az=rng.uniform(0, 6.28), L=L, W=L * (0.58 if oak else 0.7) * rng.uniform(0.92, 1.08), kind=kind,
              flip=int(rng.choice([-1, 1])), cup=rng.uniform(-0.2, 0.6) * crisp, bend=rng.normal(0, 0.14) * crisp,
              tipc=(rng.uniform(0.12, 0.34) if rng.random() < 0.3 else 0.0) * crisp, tw=rng.normal(0, 0.28) * crisp, h0=0.0, hk=1.0, base=0.0, G=G.copy())
    rows = leaf_rows(kd, "")
    hs = [leaf_curl(lf, q * m, v) for v, m in rows for q in (-1, 0, 1)]
    hmax = (rng.uniform(0.012, 0.04) if crisp == 1.0 else rng.uniform(0.003, 0.012))
    lf["h0"], lf["hk"] = min(hs), min(1.0, hmax / max(max(hs) - min(hs), 1e-6))
    lf["base"] = min(lf["G"].at(leaf_point(lf, q * m, v)) for v, m in rows for q in (-1, 0, 1))
    vs, ms = [r[0] for r in rows], [r[1] for r in rows]
    for v in np.linspace(0, 1, 11):
        for q in np.linspace(-1, 1, 7):
            p = leaf_point(lf, q * float(np.interp(v, vs, ms)), v)
            G.put(p, p[1])
    return lf


def leaf(mb, lf, lod, scale=1.0):
    kd, cell = LEAF_KINDS[lf["kind"]], LEAF[lf["kind"]]
    rows = leaf_rows(kd, lod)
    qs = (-1, 0, 1) if lod == "" else (-1, 1)
    surf(mb, [[leaf_point(lf, q * m, v, scale) for q in qs] for v, m in rows], [[cuv(cell, 0.5 + 0.5 * q * m * lf["flip"], v) for q in qs] for v, m in rows], hint=UP)


def litter_skel(seed, R, n, season):
    rng = np.random.default_rng(seed)
    G = Stack()
    p1, p2 = rng.uniform(0, 6.28, 2)
    leaves = []
    drifts = [dirh(rng.uniform(0, 6.28)) * R * rng.uniform(0.0, 0.6) for _ in range(6)]
    for i in range(n):  # a loose patch, thicker to its middle, its outline uneven; two leaves in three in little drifts
        a = rng.uniform(0, 6.28)
        r = R * rng.random() ** 0.6 * (1 + 0.22 * math.sin(2 * a + p1) + 0.12 * math.sin(3 * a + p2)) * 0.9
        c = dirh(a) * r
        if rng.random() < 0.66:
            c = drifts[int(rng.integers(len(drifts)))] + dirh(a) * abs(rng.normal(0, 0.085))
        leaves.append(lay_leaf(rng, G, c, season))
    return dict(leaves=leaves)


def litter(sk, lod):
    mb = MeshBuilder()
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far":  # every other leaf, half as big again, as a flat cut-out
            if i % 2 == 0:
                leaf(mb, lf, lod, 1.45)
        else:
            leaf(mb, lf, lod)
    return mb


# ----------------------------------------------------------------------------------------------
# twigs
# ----------------------------------------------------------------------------------------------
def twig_skel(seed, R, n):
    rng = np.random.default_rng(seed)
    twigs = []
    for i in range(n):
        L = (0.58, 0.16, 0.42)[i] if i < 3 else rng.uniform(0.15, 0.6)
        r0 = 0.0028 + 0.0085 * (L / 0.6) ** 1.3
        nseg = max(4, int(round(L / 0.065)))
        a = rng.uniform(0, 6.28)
        c = dirh(a) * R * math.sqrt(rng.random()) * 0.8
        hd = rng.uniform(0, 6.28)
        pts, hds = [np.zeros(3)], []
        for j in range(nseg):
            hd += rng.normal(0, 0.17)
            hds.append(hd)
            pts.append(pts[-1] + dirh(hd) * L / nseg)
        mid = sum(pts) / len(pts)
        radii = [r0 * (1 - 0.72 * j / nseg) + 0.0011 for j in range(nseg + 1)]
        pts = [p - mid + c + UP * r for p, r in zip(pts, radii)]
        branches = []
        side = int(rng.choice([-1, 1]))
        for j in range(1, nseg):
            if rng.random() > 0.6:
                continue
            side = -side
            ba = hds[j] + side * rng.uniform(0.55, 1.0)
            bl = L * (1 - j / nseg) * rng.uniform(0.35, 0.7) + 0.03
            el = max(0.0, rng.normal(0.1, 0.22))  # (a forked stick lies on three points: some of its side twigs stand off the ground)
            br0 = radii[j] * rng.uniform(0.5, 0.7)

            def run(p0, ang, ln, el, r, k):
                out, p = [np.array(p0)], np.array(p0)
                for q in range(k):
                    ang_q = ang + rng.normal(0, 0.14)
                    p = p + (dirh(ang_q) * math.cos(el) + UP * math.sin(el)) * ln / k
                    out.append(p)
                rr = [r * (1 - 0.7 * q / k) + 0.0008 for q in range(k + 1)]
                return [np.array([p[0], max(p[1], rq), p[2]]) for p, rq in zip(out, rr)], rr
            bp_, br_ = run(pts[j], ba, bl, el, br0, 3)
            subs = []
            if bl > 0.09 and rng.random() < 0.6:
                q = int(rng.integers(1, 3))
                subs.append(run(bp_[q], ba - side * rng.uniform(0.5, 0.9), bl * rng.uniform(0.35, 0.55), max(0.0, el + rng.normal(0, 0.2)), br_[q] * 0.7, 2))
            branches.append(dict(pts=bp_, radii=br_, subs=subs, len=bl))
        twigs.append(dict(pts=pts, radii=radii, branches=branches, L=L, lichen=rng.random() < 0.3, v0=rng.uniform(0, 0.3)))
    return dict(twigs=twigs)


def twigs(sk, lod):
    mb = MeshBuilder()
    for tw in sk["twigs"]:
        cell = TW_BARK[int(tw["lichen"])]
        pts, radii, v0 = tw["pts"], tw["radii"], tw["v0"]
        v1 = min(1.0, v0 + tw["L"] / 0.62)
        if lod == "":
            sides = 5 if radii[0] > 0.0065 else 4
            gtube(mb, pts, radii, sides, cell, v0, v1, close=True)
            disc(mb, pts[0], unit(pts[0] - pts[1]), radii[0], mid_of(cell, 0.3, 0.2), sides, hint=UP)  # where it snapped off
            for br in tw["branches"]:
                gtube(mb, br["pts"], br["radii"], 4 if br["radii"][0] > 0.0042 else 3, cell, v0, min(1.0, v0 + br["len"] / 0.62), close=True)
                for sp, sr in br["subs"]:
                    gtube(mb, sp, sr, 3, cell, v0, v0 + 0.2, close=True)
            continue
        cell = mid_of(cell, 0.5, 0.5) if lod == "_mid" else mid_of(TW_BARK[0], 0.3)  # (far off: plain bark, no lichen's patches drawn out along it)
        if lod == "_mid":
            keep = sorted(set(list(range(0, len(pts), 2)) + [len(pts) - 1]))
            gtube(mb, [pts[i] for i in keep], [radii[i] * 1.25 for i in keep], 3, cell, 0.0, 1.0, close=True)
            for br in tw["branches"]:
                for k in (0, 2) if br["len"] > 0.07 else (0,):
                    a, b = br["pts"][k], br["pts"][3 if k or br["len"] <= 0.07 else 2]
                    strip(mb, a, b, br["radii"][k] * 2.6, UP, cell)
        else:
            m = len(pts) // 2
            for a, b, r in ((pts[0], pts[m], radii[0]), (pts[m], pts[-1], radii[m])):
                strip(mb, a + UP * r, b + UP * r * 0.6, r * 2.6, UP, cell)
            if tw["branches"]:
                br = max(tw["branches"], key=lambda b: b["len"])
                strip(mb, br["pts"][0], br["pts"][-1] + UP * 0.002, br["radii"][0] * 3.2, UP, cell)
    return mb


# ----------------------------------------------------------------------------------------------
# the stumps: sulphur tuft, brackets
# ----------------------------------------------------------------------------------------------
def fcoef(rng, ks, amp):
    return [(k, amp * rng.uniform(0.5, 1.0) / math.sqrt(k), rng.uniform(0, 6.28)) for k in ks]


def fsum(co, th):
    return sum(a * math.cos(k * th + p) for k, a, p in co)


def stump_r(sk, th, y):
    """The stump's radius towards th at the height y: out of round, fluted, spreading into its roots at the ground."""
    fl = sum(am * math.exp(-(((th - tk + math.pi) % (2 * math.pi) - math.pi) / 0.25) ** 2) for tk, am in sk["flare"])
    waist = fsum(sk["wn"], th + 5.0 * y / sk["H"]) - 0.05 * math.sin(math.pi * min(y / sk["H"], 1.0))  # (it leans and bulges; a little waisted)
    return sk["R"] * (1 + fsum(sk["rn"], th) + fsum(sk["fl"], th) + waist) * (1 - 0.07 * y / sk["H"]) + (0.3 * sk["R"] * fl + 0.015) * math.exp(-y / 0.065)


def stump_top(sk, th):
    return sk["H"] * (sk["tb"] + fsum(sk["hn"], th))


def stump_pt(sk, th, s):
    """A point of the stump's surface: s 0..1 from the ground up its side to the rim, 1..2 from the rim in over
    the top to the middle."""
    top = stump_top(sk, th)
    if s <= 1:
        y = top * s
        r = stump_r(sk, th, y)
    else:
        q = 2 - s
        r = stump_r(sk, th, top) * q
        y = sk["yc"] + (top - sk["yc"]) * (float(smoothstep(0.1, 0.62, q)) if sk["old"] else q * q)
    return np.array([r * math.cos(th), y, r * math.sin(th)])


def stump_out(sk, th, s):
    return unit(dirh(th) * (1 - float(smoothstep(0.85, 1.15, s))) + UP * float(smoothstep(0.85, 1.15, s)))


def stump_skel(seed, R, H, nroot, old, ncap=0, nbracket=0):
    rng = np.random.default_rng(seed)
    a0 = rng.uniform(0, 6.28)
    sk = dict(R=R, H=H, old=old, rn=fcoef(rng, (2, 3, 5, 7), 0.06), fl=fcoef(rng, (9, 11, 14, 17), 0.035), wn=fcoef(rng, (1, 2, 3), 0.05),
              hn=fcoef(rng, (1, 2, 3, 5), 0.1 if old else 0.05), tb=0.88 if old else 0.95, shade=rng.uniform(0, 6.28))
    sk["yc"] = H * (0.6 if old else 0.92)  # (the old one is hollow at the heart)
    sk["flare"] = [(a0 + k * 2 * math.pi / nroot + rng.normal(0, 0.25), rng.uniform(0.6, 1.0)) for k in range(nroot)]
    sk["roots"] = [dict(th=tk, ln=rng.uniform(0.22, 0.42) * R / 0.25 * am, r=0.05 * am * R / 0.25, wig=rng.normal(0, 0.3)) for tk, am in sk["flare"]]
    # moss: round the rim and over it, and down the shaded side (the old stump: nearly everywhere)
    patches = []
    for k in range(9 if old else 6):
        patches.append((a0 + k * 2 * math.pi / (9 if old else 6) + rng.normal(0, 0.2), rng.uniform(0.9, 1.12), rng.uniform(0.32, 0.5), rng.uniform(0.18, 0.3)))
    for k in range(9 if old else 5):
        th = (rng.uniform(0, 6.28) if old else sk["shade"] + rng.normal(0, 0.55))
        patches.append((th, rng.uniform(0.42, 0.82) if old else rng.uniform(0.3, 0.8), rng.uniform(0.3, 0.48), rng.uniform(0.16, 0.26)))  # (joining the rim's)
    sk["moss"] = patches
    rim = []
    M = 18
    for k in range(M):  # (round the rim: thick on it, hanging ragged down the side, creeping in over the top)
        th = k * 2 * math.pi / M + rng.normal(0, 0.06)
        shaded = math.cos(th - sk["shade"]) > -0.1
        if not old and not shaded and rng.random() < 0.45:
            continue
        rim.append(dict(th=th, dth=2 * math.pi / M * rng.uniform(0.62, 0.8), down=1 - (rng.uniform(0.26, 0.5) if (shaded or old) else rng.uniform(0.1, 0.2)),
                        inn=1 + (rng.uniform(0.22, 0.5) if (shaded or old) else rng.uniform(0.12, 0.25)), var=int(rng.integers(2)), flip=rng.random() < 0.5))
    sk["rim"] = rim
    sk["tufts"] = [(th + rng.normal(0, dth * 0.4), s + rng.normal(0, ds * 0.35), rng.uniform(0.022, 0.04), int(rng.integers(3)), rng.uniform(0, 6.28))
                   for th, s, dth, ds in patches for _ in range(3)]
    caps = []

    def clear(c, r):
        if any(np.linalg.norm(c - m["c"]) < 0.66 * (r + m["r"]) for m in caps):
            return False
        return math.hypot(c[0], c[2]) > stump_r(sk, math.atan2(c[2], c[0]), max(c[1], 0.0)) + r * 0.7 or c[1] > stump_top(sk, math.atan2(c[2], c[0])) + 0.01

    def foot(th, n, small):  # a tuft at the stump's foot: the stems from one spot, fanning out and up
        b0 = stump_pt(sk, th, 0.0) + dirh(th) * 0.03
        b0[1] = 0.0
        for _ in range(n):
            for _try in range(40):
                az, tl = th + rng.uniform(-1.6, 1.6), rng.uniform(0.08, 0.85)
                sl, r = (rng.uniform(0.02, 0.045), rng.uniform(0.008, 0.014)) if small else (rng.uniform(0.04, 0.095), rng.uniform(0.014, 0.032))
                b = b0 + dirh(rng.uniform(0, 6.28)) * rng.uniform(0, 0.028)
                c = b + (UP * math.cos(tl) + dirh(az) * math.sin(tl)) * sl
                if clear(c, r):
                    caps.append(dict(pts=[b, b + UP * sl * 0.5 * math.cos(tl) + dirh(az) * sl * 0.12 * math.sin(tl), c], c=c, r=r, a=unit(UP + dirh(az) * 0.3 * math.sin(tl)),
                                     h=r * (rng.uniform(0.75, 0.95) if small else rng.uniform(0.42, 0.75)), var=int(rng.random() < 0.35 and not small),
                                     spin=rng.uniform(0, 6.28), wob=rng.uniform(0.02, 0.1), grp=len(sk.get("grp", []))))
                    break

    def flank(th, n):  # a tuft up the stump's side: the stems out of the bark, turning up
        for _ in range(n):
            for _try in range(40):
                tb, s = th + rng.normal(0, 0.16), rng.uniform(0.1, 0.46)
                b, out = stump_pt(sk, tb, s), dirh(tb)
                sl, r = rng.uniform(0.025, 0.06), rng.uniform(0.013, 0.029)
                c = b + out * sl * rng.uniform(0.55, 0.9) + UP * sl * rng.uniform(0.3, 0.7)
                if clear(c, r):
                    caps.append(dict(pts=[b - out * 0.004, b + out * sl * 0.45 + UP * sl * 0.05, c], c=c, r=r, a=unit(UP + out * 0.4), h=r * rng.uniform(0.42, 0.75),
                                     var=int(rng.random() < 0.35), spin=rng.uniform(0, 6.28), wob=rng.uniform(0.02, 0.1), grp=len(sk.get("grp", []))))
                    break
    if ncap:
        between = lambda k: 0.5 * (sk["flare"][k][0] + sk["flare"][(k + 1) % nroot][0] + (2 * math.pi if k == nroot - 1 else 0.0))
        t0 = between(0)
        for fn, th, n in ((foot, t0, int(ncap * 0.46)), (flank, t0 + 0.12, int(ncap * 0.38)), (foot, between(2), ncap - int(ncap * 0.46) - int(ncap * 0.38))):
            n0 = len(caps)
            fn(th, n) if fn is flank else fn(th, n, fn is foot and th != t0)
            sk.setdefault("grp", []).append((n0, len(caps)))
    sk["caps"] = caps
    brackets = []
    if nbracket:  # tiers up the side, one shelf over the next and a little aside; two big ones low down
        cols = [sk["shade"] + math.pi + k * 1.5 + rng.normal(0, 0.2) for k in range(3)]
        per = [nbracket // 3 + (k < nbracket % 3) for k in range(3)]
        for th0, m in zip(cols, per):
            for i in range(m):
                s = 0.16 + 0.74 * (i + rng.uniform(0.0, 0.5)) / m
                brackets.append(dict(th=th0 + rng.normal(0, 0.24), s=s, r=rng.uniform(0.045, 0.088), thick=rng.uniform(0.006, 0.012), var=0, ph=rng.uniform(0, 6.28),
                                     up=rng.uniform(-0.12, 0.2)))
        for k in range(2):
            brackets.append(dict(th=cols[k] + 0.75, s=rng.uniform(0.3, 0.55), r=rng.uniform(0.1, 0.13), thick=rng.uniform(0.028, 0.04), var=1, ph=rng.uniform(0, 6.28), up=-0.1))
    sk["brackets"] = brackets
    return sk


def cap(mb, m, lod):
    """A sulphur tuft: a domed cap (its rim a little wavy), the gills under it, the stem."""
    c, a, r, h = m["c"], m["a"], m["r"], m["h"]
    e1, e2 = perp(a, np.array([1.0, 0.0, 0.0]))
    if lod == "_mid":  # a five-sided cap, a thread of a stem
        rim = ring(c - a * r * 0.1, e1, e2, r * 1.05, 5, m["spin"])
        cell = mid_of(CAP[m["var"]], 0.9)
        surf(mb, [[c + a * h] * 5, rim], [[cuv(cell, 0.5, 0.5)] * 6, [cuv(cell, 0.5 + 0.5 * math.cos(2 * math.pi * j / 5), 0.5 + 0.5 * math.sin(2 * math.pi * j / 5)) for j in range(6)]],
             hint=[[a] * 5, [p - c + a * r * 0.4 for p in rim]], wrap=True)
        strip(mb, m["pts"][0], c, r * 0.5, unit(np.array([c[0], 0.0, c[2]])), mid_of(MSTEM, 0.4))
        return
    sides = 8
    wav = lambda j, k: 1 + m["wob"] * math.sin(2 * (2 * math.pi * j / sides) + m["spin"]) * k
    rad = lambda j: e1 * math.cos(m["spin"] + 2 * math.pi * j / sides) + e2 * math.sin(m["spin"] + 2 * math.pi * j / sides)
    r1 = [c + a * h * 0.74 + rad(j) * r * 0.56 for j in range(sides)]
    r2 = [c - a * r * 0.1 + rad(j) * r * wav(j, 1.0) for j in range(sides)]
    uv = lambda k: [cuv(CAP[m["var"]], 0.5 + k * math.cos(2 * math.pi * j / sides), 0.5 + k * math.sin(2 * math.pi * j / sides)) for j in range(sides + 1)]
    surf(mb, [[c + a * h] * sides, r1, r2], [uv(0.0), uv(0.27), uv(0.47)], hint=[[a] * sides, [p - c for p in r1], [p - c + a * r * 0.15 for p in r2]], wrap=True)
    r3 = [c + a * r * 0.03 + rad(j) * r * 0.2 for j in range(sides)]
    ug = lambda k: [cuv(GILL, 0.5 + k * math.cos(2 * math.pi * j / sides), 0.5 + k * math.sin(2 * math.pi * j / sides)) for j in range(sides + 1)]
    surf(mb, [r2, r3], [ug(0.47), ug(0.12)], N=[[unit(rad(j) * 0.3 - a) for j in range(sides)]] * 2, wrap=True)
    rs = r * 0.15 + 0.0016
    gtube(mb, m["pts"], [rs * 1.15, rs, rs * 0.9], 4, MSTEM, 0.0, 1.0)


def bracket(mb, sk, b, lod):
    """A bracket: a half-round shelf out of the wood, its top zoned from the wood to its wavy rim, pale underneath."""
    n = dirh(b["th"])
    e = np.array([-n[2], 0.0, n[0]])
    p = stump_pt(sk, b["th"], b["s"]) - n * 0.01
    r, tk = b["r"] * (1.0 if lod == "" else 1.15 if lod == "_mid" else 1.5), b["thick"]
    nseg = {"": 6, "_mid": 3, "_far": 2}[lod]
    phis = np.linspace(-1.42, 1.42, nseg + 1)
    rim = [p + (n * math.cos(f) + e * math.sin(f)) * r * (1 + 0.1 * math.sin(3 * f + b["ph"])) + UP * r * (b["up"] + 0.07 * math.sin(5 * f + b["ph"])) for f in phis]
    cell = BRK_TOP[b["var"]] if lod != "_far" else mid_of(BRK_TOP[b["var"]], 0.5)
    hint = unit(UP + n * 0.3)
    if lod == "":
        mid = [p + (n * math.cos(f) + e * math.sin(f)) * r * 0.55 + UP * (tk * 0.9 + r * b["up"] * 0.5 + r * 0.05) for f in phis]
        surf(mb, [[p + UP * tk] * (nseg + 1), mid, rim], [[cuv(cell, j / nseg, f) for j in range(nseg + 1)] for f in (0.0, 0.55, 1.0)], hint=hint)
    else:
        surf(mb, [[p + UP * tk] * (nseg + 1), rim], [[cuv(cell, j / nseg, f) for j in range(nseg + 1)] for f in (0.0, 1.0)], hint=hint)
    if lod == "" or (lod == "_mid" and b["var"]):  # (a thin shelf's underside is not seen from the mid level's distance)
        cu = mid_of(BRK_UNDER, 0.6)
        surf(mb, [rim, [p - UP * tk * 0.8] * (nseg + 1)], [[cuv(cu, j / nseg, f) for j in range(nseg + 1)] for f in (1.0, 0.0)], hint=unit(n * 0.4 - UP))


def moss_shell(mb, sk, patch, n, cell):
    """A patch of moss on the stump: a skin a little off its surface, thickest in its middle, its edge a ragged cut-out."""
    th0, s0, dth, ds = patch
    P, UV, hint = [], [], []
    for i in range(n + 1):
        b = -1 + 2 * i / n
        row, uv, hr = [], [], []
        for j in range(n + 1):
            a = -1 + 2 * j / n
            th, s = th0 + a * dth, min(max(s0 + b * ds, 0.03), 1.92)
            out = stump_out(sk, th, s)
            row.append(stump_pt(sk, th, s) + out * (0.003 + 0.014 * (1 - max(abs(a), abs(b)) ** 2)))
            uv.append(cuv(cell, 0.5 + 0.5 * a, 0.5 + 0.5 * b))
            hr.append(out)
        P.append(row)
        UV.append(uv)
        hint.append(hr)
    surf(mb, P, UV, hint=hint)


def stump(sk, lod):
    mb = MeshBuilder()
    old = sk["old"]
    N = {"": 28, "_mid": 12, "_far": 6}[lod]
    ss = {"": [0.0, 0.07, 0.17, 0.32, 0.52, 0.74, 0.9, 1.0], "_mid": [0.0, 0.14, 0.5, 1.0], "_far": [0.0, 0.25, 1.0]}[lod]
    ths = [2 * math.pi * j / N for j in range(N)]
    bark = BARK[int(old)] if lod == "" else mid_of(BARK[int(old)], 0.6 if lod == "_mid" else 0.3)
    surf(mb, [[stump_pt(sk, th, s) for th in ths] for s in ss], [[cuv(bark, tri(2 * j / N), s) for j in range(N + 1)] for s in ss],
         hint=[[dirh(th) for th in ths]] * len(ss), wrap=True)
    qs = {"": [1.0, 0.62, 0.28, 0.0], "_mid": [1.0, 0.5, 0.0], "_far": [1.0, 0.0]}[lod]
    if old:  # broken and hollow: soft wood down into it
        cell = mid_of(BARK[1], {"": 0.9, "_mid": 0.6, "_far": 0.3}[lod])
        UV = [[cuv(cell, tri(2 * j / N), 0.1 + 0.6 * q) for j in range(N + 1)] for q in qs]
    else:  # the sawn face
        cell = CUT if lod == "" else mid_of(CUT, 0.7 if lod == "_mid" else 0.4)
        UV = [[cuv(cell, 0.5 + 0.48 * q * math.cos(2 * math.pi * j / N), 0.5 + 0.48 * q * math.sin(2 * math.pi * j / N)) for j in range(N + 1)] for q in qs]
    surf(mb, [[stump_pt(sk, th, 2 - q) for th in ths] for q in qs], UV, hint=UP, wrap=True)
    for ri, rt in enumerate(sk["roots"]):  # the roots: out of the flares, along the ground, under it
        if lod == "_far" and ri % 2:
            continue
        th, ln, r0 = rt["th"], rt["ln"], rt["r"]
        n = {"": 5, "_mid": 3, "_far": 2}[lod]
        start = stump_r(sk, th, 0.03) - r0 * 1.2
        pts, rr = [], []
        for i in range(n):
            f = i / (n - 1)
            tw = th + rt["wig"] * f * f
            rr.append(r0 * (1 - 0.8 * f))
            pts.append(dirh(tw) * (start + ln * f) + UP * rr[-1] * (0.75 - 0.35 * f))  # (half in the soil, sinking, tapering away)
        cell = mid_of(BARK[int(old)], {"": 0.9, "_mid": 0.5, "_far": 0.3}[lod], 0.25)
        if lod == "_far":
            strip(mb, pts[0] * [1, 0, 1] + UP * r0, pts[1] * [1, 0, 1] + UP * 0.002, r0 * 2.0, UP, cell)
        else:
            gtube(mb, pts, rr, 6 if lod == "" else 3, cell, 0.0, 1.0, close=True)
    for pi, patch in enumerate(sk["moss"]):
        if lod == "_far" and pi % 3:
            continue
        moss_shell(mb, sk, patch, {"": 3, "_mid": 2, "_far": 1}[lod], MOSS_PATCH)
    for k, rm in enumerate(sk["rim"]):
        if lod != "" and k % (3 if lod == "_mid" else 6):
            continue
        dth = rm["dth"] * {"": 1.0, "_mid": 2.6, "_far": 4.5}[lod]
        for end, s0 in ((rm["down"], 1.07), (rm["inn"], 0.95)):
            srow = {"": [s0, 2 - s0, 0.5 * (2 - s0 + end), end], "_mid": [s0, 2 - s0, end], "_far": [1.0, end]}[lod]
            P, UV, hint = [], [], []
            for i, sv in enumerate(srow):
                lift = 0.003 if i == len(srow) - 1 else 0.001 if (i == 0 and lod == "") else 0.009
                a, b = (stump_pt(sk, rm["th"] + sg * dth, sv) + stump_out(sk, rm["th"] + sg * dth, sv) * lift for sg in (-1, 1))
                fy = abs(sv - s0) / abs(end - s0)
                P.append([a, b])
                UV.append([cuv(MOSS_FRINGE[rm["var"]], 1.0 if rm["flip"] else 0.0, fy), cuv(MOSS_FRINGE[rm["var"]], 0.0 if rm["flip"] else 1.0, fy)])
                hint.append([stump_out(sk, rm["th"], sv)] * 2)
            surf(mb, P, UV, hint=hint)
    if lod == "":
        for th, s, size, k, spin in sk["tufts"]:  # shoots standing off the moss
            s = min(max(s, 0.05), 1.9)
            out = stump_out(sk, th, s)
            d = unit(out + dirh(spin) * 0.4 + UP * 0.5)
            piece(mb, stump_pt(sk, th, s) + out * 0.006, d, unit(np.cross(d, dirh(spin + 1.6) + UP * 0.01)), size, size * 0.95, MOSS_TUFT[k], droop=0.2, rows=2)
    for m in sk["caps"]:
        if lod != "_far":
            cap(mb, m, lod)
    if lod == "_far":  # each tuft of caps as one low yellow dome
        for n0, n1 in sk.get("grp", []):
            if n1 > n0:
                cs = np.array([m["c"] for m in sk["caps"][n0:n1]])
                c = cs.mean(0)
                R = float(np.linalg.norm(cs - c, axis=1).max()) * 0.85 + 0.015
                rim = ring(c - UP * R * 0.3, np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), R, 4, 0.6)
                x0, y0 = CAP[0][0] + 42, CAP[0][1] + 26  # (the cap's yellow, between its orange middle and its rim)
                cell = (x0, y0, x0 + 14, y0 + 14)
                surf(mb, [[c + UP * R * 0.3] * 4, rim], [[cuv(cell, 0.5, 0.5, 0.0)] * 5, [cuv(cell, 0.5 + 0.5 * math.cos(1.5708 * j), 0.5 + 0.5 * math.sin(1.5708 * j), 0.0) for j in range(5)]],
                     hint=[[UP] * 4, [p - c + UP * R for p in rim]], wrap=True)
    for bi, b in enumerate(sk["brackets"]):
        if lod == "_far" and not (b["var"] or bi % 4 == 0):
            continue
        bracket(mb, sk, b, lod)
    return mb


# ----------------------------------------------------------------------------------------------
# moss cushions
# ----------------------------------------------------------------------------------------------
def moss_skel(seed, R, H, nleaf, ntuft, nfringe):
    rng = np.random.default_rng(seed)
    sk = dict(R=R, H=H, ax=R * rng.uniform(0.86, 1.0), az=R * rng.uniform(0.62, 0.8), rot=rng.uniform(0, 3.14), on=fcoef(rng, (2, 3, 4, 6), 0.16))
    bumps = [(0.0, 0.0, 0.5 * R, 1.0)]
    for _ in range(int(rng.integers(5, 8))):  # the cushions it is made of
        a, r = rng.uniform(0, 6.28), R * rng.uniform(0.25, 0.72)
        bumps.append((r * math.cos(a), r * 0.7 * math.sin(a), R * rng.uniform(0.26, 0.42), rng.uniform(0.6, 0.98)))
    sk["bumps"] = bumps
    sk["tufts"] = [(0.9 * math.sqrt(rng.random()), rng.uniform(0, 6.28), rng.uniform(0.012, 0.022) * (H / 0.12) ** 0.5, int(rng.integers(3)), rng.uniform(0, 6.28), rng.uniform(0.3, 1.2))
                   for _ in range(ntuft)]
    sk["fringe"] = [(k * 2 * math.pi / nfringe + rng.normal(0, 0.05), rng.uniform(1.05, 1.16), int(rng.integers(2)), rng.random() < 0.5) for k in range(nfringe)]
    # a few old leaves caught on it
    n = Stack().h.shape[0]
    ax = (np.arange(n) + 0.5) * Stack.CS - Stack.E
    G = Stack(moss_height(sk, ax[:, None], ax[None, :]) + 0.004)
    sk["leaves"] = []
    for _ in range(nleaf):
        q, th = rng.uniform(0.1, 0.62), rng.uniform(0, 6.28)
        x, z = moss_xz(sk, q, th)
        sk["leaves"].append(lay_leaf(rng, G, np.array([x, 0.0, z]), "spring", kinds=[8, 10, 6, 1, 4, 0]))
    return sk


def moss_xz(sk, q, th):
    rho = q * (1 + fsum(sk["on"], th))
    u, w = rho * math.cos(th) * sk["ax"], rho * math.sin(th) * sk["az"]
    c, s = math.cos(sk["rot"]), math.sin(sk["rot"])
    return u * c - w * s, u * s + w * c


def moss_height(sk, x, z):
    """How high the cushion stands at (x, z): lumps, falling to nothing at its uneven outline."""
    x, z = np.asarray(x, float), np.asarray(z, float)
    c, s = math.cos(sk["rot"]), math.sin(sk["rot"])
    u, w = (x * c + z * s) / sk["ax"], (-x * s + z * c) / sk["az"]
    th = np.arctan2(w, u)
    q = np.hypot(u, w) / (1 + sum(a * np.cos(k * th + p) for k, a, p in sk["on"]))
    lump = 0.42 + 0.0 * q
    for bx, bz, br, bh in sk["bumps"]:  # (pillows: round-topped, creases where they meet)
        lump = np.maximum(lump, bh * (0.45 + 0.55 * np.sqrt(np.clip(1 - ((x - bx) ** 2 + (z - bz) ** 2) / (br * br), 0, 1))))
    return sk["H"] * np.clip(1 - q * q, 0, 1) ** 0.62 * lump


def moss_pt(sk, q, th, lift=0.0):
    x, z = moss_xz(sk, q, th)
    return np.array([x, float(moss_height(sk, x, z)) + lift, z])


def moss(sk, lod):
    mb = MeshBuilder()
    N = {"": 32, "_mid": 12, "_far": 7}[lod]
    qs = {"": [0.0, 0.13, 0.26, 0.39, 0.52, 0.64, 0.75, 0.85, 0.93], "_mid": [0.0, 0.3, 0.62, 0.92], "_far": [0.0, 0.5, 0.94]}[lod]
    ths = [2 * math.pi * j / N for j in range(N)]
    P = [[moss_pt(sk, q, th) * ([1, 1, 1] if q < 0.92 else [1, 0, 1]) for th in ths] for q in qs]
    cell = MOSS if lod == "" else mid_of(MOSS, 0.6 if lod == "_mid" else 0.3)
    # (the skin is laid on by how far over the cushion a point is from its top, not from above: its steep sides are not smeared)
    run = np.cumsum([[0.0] * N] + [[float(np.linalg.norm(P[i][j] - P[i - 1][j])) for j in range(N)] for i in range(1, len(qs))], axis=0)
    UV = [[cuv(cell, tri(run[i][j % N] * math.cos(ths[j % N]) / 0.17 + 7.3), tri(run[i][j % N] * math.sin(ths[j % N]) / 0.23 + 5.1)) for j in range(N + 1)] for i in range(len(qs))]
    surf(mb, P, UV, hint=UP, wrap=True)
    for k, (th, reach, var, flip) in enumerate(sk["fringe"]):  # the fringe: off the cushion's skirt, out onto the ground, thinning
        if lod != "" and k % 2:
            continue
        nf = len(sk["fringe"]) // (1 if lod == "" else 2)
        dth = 2 * math.pi / nf * (0.72 if lod == "" else 0.8)
        rows = [(0.76, -0.004), (0.9, 0.006 + 0.002 * (k % 3)), (reach, 0.002 + 0.001 * (k % 2))]  # (its inner edge tucked under the skin)
        if lod == "_far":
            rows = [rows[0], rows[2]]
        P, UV = [], []
        for i, (q, lift) in enumerate(rows):
            f = i / (len(rows) - 1)
            a, b = moss_pt(sk, q, th - dth, 0.0), moss_pt(sk, q, th + dth, 0.0)
            if q > 0.96:
                a[1] = b[1] = 0.0
            P.append([a + UP * lift, b + UP * lift])
            UV.append([cuv(MOSS_FRINGE[var], 1.0 if flip else 0.0, f), cuv(MOSS_FRINGE[var], 0.0 if flip else 1.0, f)])
        surf(mb, P, UV, hint=UP)
    for k, (q, th, size, var, spin, lean) in enumerate(sk["tufts"]):  # shoots standing off it
        if lod == "_far" or (lod == "_mid" and k % 2):
            continue
        p = moss_pt(sk, q, th)
        e = 0.01
        gx = (float(moss_height(sk, p[0] + e, p[2])) - float(moss_height(sk, p[0] - e, p[2]))) / (2 * e)
        gz = (float(moss_height(sk, p[0], p[2] + e)) - float(moss_height(sk, p[0], p[2] - e))) / (2 * e)
        d = unit(unit(np.array([-gx, 1.0, -gz])) + dirh(spin) * lean)  # (lying over, more than standing)
        size = size * (1.0 if lod == "" else 1.7)
        piece(mb, p - d * 0.004, d, unit(np.cross(d, dirh(spin + 1.3 + k) + UP * 0.01)), size, size * 0.95, MOSS_TUFT[var], droop=0.25, rows=2)
    for lf in sk["leaves"]:
        leaf(mb, lf, lod)
    return mb


# ----------------------------------------------------------------------------------------------
# bracken
# ----------------------------------------------------------------------------------------------
class Curve:
    """A cubic curve by its length: at(s) -> the point and the tangent a share s of the way along it."""

    def __init__(self, ctl, n=48):
        self.p, self.t = cubic(ctl, np.linspace(0, 1, n + 1))
        d = np.array([0.0] + [float(np.linalg.norm(self.p[i] - self.p[i - 1])) for i in range(1, n + 1)])
        self.len = float(d.sum())
        self.s = np.cumsum(d) / self.len

    def at(self, s):
        s = min(max(float(s), 0.0), 1.0)
        i = int(min(max(np.searchsorted(self.s, s), 1), len(self.s) - 1))
        f = (s - self.s[i - 1]) / max(self.s[i] - self.s[i - 1], 1e-9)
        return self.p[i - 1] * (1 - f) + self.p[i] * f, unit(self.t[i - 1] * (1 - f) + self.t[i] * f)


def bracken_skel(seed, H, nfrond, npair, season, down=0, psp=0.03):
    rng = np.random.default_rng(seed)
    k = H / 1.0
    a0 = rng.uniform(0, 6.28)
    fronds = []
    for i in range(nfrond):
        az = a0 + i * 2 * math.pi / nfrond + rng.normal(0, 0.3)
        out = dirh(az)
        fallen = i >= nfrond - down
        Hf = H * (1.0 if i == 0 else rng.uniform(0.72, 0.96))  # how high this frond arches
        hs = Hf * rng.uniform(0.5, 0.62)  # how high the bare stipe carries the blade's foot
        Lb = Hf * rng.uniform(0.74, 0.9)
        base = dirh(az + rng.normal(0, 0.6)) * rng.uniform(0.08, 0.24) * k  # (they come up singly, off a creeping rhizome)
        if fallen:  # the stipe broken over low down, the blade on the ground
            hb = hs * rng.uniform(0.28, 0.48)
            ctl = [base, base + UP * hb * 1.35 + out * 0.03, base + UP * hb * 1.15 + out * Lb * 0.5, base + out * (hb * 0.4 + Lb) + UP * 0.05]
        else:  # stiffly up, then arching over: the blade held out near level, its tip drooping
            ctl = [base, base + UP * hs * 0.9 + out * 0.04 * hs, base + UP * Hf * 1.12 + out * Lb * 0.34, base + UP * Hf * rng.uniform(0.8, 0.93) + out * Lb * rng.uniform(0.88, 1.0)]
        cvv = Curve(ctl)
        s0 = (hb * 1.2 if fallen else hs) / cvv.len
        fronds.append(dict(cv=cvv, out=out, s0=s0, hw=(1 - s0) * cvv.len * rng.uniform(0.44, 0.54), np=npair, jit=rng.uniform(0.88, 1.04, (npair, 2)),
                           dr=rng.uniform(0.1, 0.34, (npair, 2)) + (0.12 if fallen else 0.0), fj=rng.normal(0, 0.1, (npair, 2)), roll=rng.normal(0, 0.14) + (rng.normal(0, 0.35) if fallen else 0.0),
                           var=int(rng.integers(2)), fallen=fallen))
    return dict(fronds=fronds, k=k, season=season, psp=psp)


def pinna(mb, p, d, nn, ln, dr, season, var, lod, psp):
    """A pinna: near, every pinnule a tapering cut-out of its own, in pairs along it, leaning to its tip; a short
    one, and the lower levels', the whole pinna on one bent tapering surface."""
    pl0 = min(0.062, 0.2 * ln + 0.012)
    if lod == "" and ln > 0.1:
        m = int(np.clip(round(ln / psp), 4, 12))
        sp = ln * 0.93 / m
        c = unit(np.cross(nn, d))
        for i in range(m):
            f = (i + 0.5) / m * 0.93
            q = p + d * ln * f - nn * dr * ln * f * f
            tn, nq = unit(d - nn * 2 * dr * f), unit(nn + d * 2 * dr * f)
            pl = pl0 * (1 - 0.8 * f ** 1.3)
            for s2 in (-1, 1):
                e = unit(c * s2 * math.cos(0.3) + tn * math.sin(0.3) - nq * 0.2)
                lpiece(mb, q, e, unit(nq - e * np.dot(nq, e)), pl, sp * 1.22, BR_PINNULE[season][(i + var + (s2 > 0)) % 2], droop=0.12, flip=s2 < 0)
        f = 0.9
        tn, nq = unit(d - nn * 2 * dr * f), unit(nn + d * 2 * dr * f)
        lpiece(mb, p + d * ln * f - nn * dr * ln * f * f, tn, unit(nq - tn * np.dot(nq, tn)), ln * 0.13, sp * 1.1, BR_PINNULE[season][var], droop=0.15)
        return
    lpiece(mb, p, d, nn, ln, 2.1 * pl0, BR_PINNA[season][var], droop=dr, rows=3 if (lod == "" or ln > 0.2) else 2, taper=PINNA_TAPER)


def bracken(sk, lod):
    mb = MeshBuilder()
    k, season = sk["k"], sk["season"]
    for fr in sk["fronds"]:
        cvv, s0, hw, n = fr["cv"], fr["s0"], fr["hw"], fr["np"]
        at = lambda sb: cvv.at(s0 + (1 - s0) * sb)
        if lod == "_far":  # a thread of a stipe; the blade one folded cut-out
            (p0, _), (p1, _) = cvv.at(0.0), cvv.at(s0)
            strip(mb, p0, p1, 0.02 * k ** 0.5, unit(np.cross(fr["out"], UP)), mid_of(BR_STIPE[season], 0.3))
            P, UV, hint = [], [], []
            for sb, e in ((0.0, 1.0), (0.5, 0.62), (1.0, 0.0)):
                p, t = at(sb)
                s, nr = _rolled(t, fr["out"], fr["roll"] * sb)
                P.append([p + s * q * hw * e + nr * abs(q) * hw * e * 0.12 for q in (-1, 0, 1)])
                UV.append([cuv(BR_FROND[season], 0.5 + 0.5 * q * e, sb) for q in (-1, 0, 1)])
                hint.append([nr] * 3)
            surf(mb, P, UV, hint=hint)
            continue
        if lod == "":
            ts = list(np.linspace(0, s0, 4)) + list(s0 + (1 - s0) * np.linspace(0, 1, 7)[1:])
            gtube(mb, [cvv.at(s)[0] for s in ts], [0.0085 * k ** 0.5 * (1 - 0.86 * s) + 0.0008 for s in ts], 4, BR_STIPE[season], 0.0, 1.0, close=True)
        else:
            ts = [0.0, s0 * 0.5, s0, s0 + (1 - s0) * 0.5, 1.0]
            gtube(mb, [cvv.at(s)[0] for s in ts], [0.0105 * k ** 0.5 * (1 - 0.8 * s) + 0.001 for s in ts], 3, mid_of(BR_STIPE[season], 0.5), 0.0, 1.0, close=True)
        for j in range(n):
            sb = frond_at(j, n)
            p, t = at(sb)
            s, nr = _rolled(t, fr["out"], fr["roll"] * sb)
            for si, sg in enumerate((-1, 1)):
                fwd = math.radians(18 + 25 * sb) + fr["fj"][j, si]
                d = unit(s * sg * math.cos(fwd) + t * math.sin(fwd) + nr * 0.26)  # (held up a little from the rachis, then drooping)
                pinna(mb, p, d, unit(nr - d * np.dot(nr, d)), hw * float(frond_env(sb)) * fr["jit"][j, si], fr["dr"][j, si], season, (fr["var"] + j + si) % 2, lod, sk["psp"])
        p, t = at(0.86)
        s, nr = _rolled(t, fr["out"], fr["roll"])
        ln = 0.14 * (1 - s0) * cvv.len * 1.05
        lpiece(mb, p, t, unit(nr - t * np.dot(nr, t)), ln, ln * 0.36, BR_PINNA[season][fr["var"]], droop=0.2, rows=3 if lod == "" else 2, taper=PINNA_TAPER)
    return mb


# ----------------------------------------------------------------------------------------------
# wood sorrel, wood anemone
# ----------------------------------------------------------------------------------------------
def sorrel_skel(seed, R, nleaf, nflower):
    rng = np.random.default_rng(seed)
    p1 = rng.uniform(0, 6.28)
    spot = lambda: (lambda a: dirh(a) * R * rng.random() ** 0.55 * (1 + 0.2 * math.sin(2 * a + p1)) * 0.92)(rng.uniform(0, 6.28))
    leaves, flowers = [], []
    for i in range(nleaf):
        g = spot()
        hl = rng.uniform(0.028, 0.07) * (1 - 0.45 * float(np.dot(g, g)) / (R * R))
        lean = dirh(rng.uniform(0, 6.28)) * rng.uniform(0.0, 0.35)
        leaves.append(dict(g=g, top=g + UP * hl + lean * hl, n=unit(UP + lean * rng.uniform(0.3, 1.2)), spin=rng.uniform(0, 6.28), ll=rng.uniform(0.016, 0.024),
                           droop=rng.uniform(0.04, 0.38), fold=rng.uniform(0.15, 0.4)))
    for i in range(nflower):
        g = spot() * 0.85
        h, o = rng.uniform(0.06, 0.095), dirh(rng.uniform(0, 6.28))
        end = g + UP * h * rng.uniform(0.9, 1.0) + o * h * rng.uniform(0.1, 0.24)
        tilt = rng.uniform(0.25, 1.45)  # (some face up, more look sideways, a few hang)
        flowers.append(dict(ctl=[g, g + UP * h * 0.5, g + UP * h * 1.02 + o * h * 0.02, end], o=o, a=unit(UP * math.cos(tilt) + o * math.sin(tilt)),
                            pl=rng.uniform(0.0115, 0.015), open=rng.uniform(0.45, 1.0), spin=rng.uniform(0, 6.28)))
    return dict(leaves=leaves, flowers=flowers)


def trefoil(mb, lf, lod, stalk=True):
    """A wood sorrel leaf: three heart-shaped leaflets from the top of the stalk, each creased down its middle (its
    halves folding down), notched at its end, hanging a little."""
    top, n = lf["top"], lf["n"]
    e1, e2 = perp(n, np.array([1.0, 0.0, 0.0]))
    if lod == "_far":  # the three as one triangle each, half as big again
        cell = mid_of(SO_LEAF, 0.3)
        for k in range(3):
            a = lf["spin"] + k * 2.0944
            e = e1 * math.cos(a) + e2 * math.sin(a)
            sd = np.cross(n, e)
            ll = lf["ll"] * 1.6
            tip = top + e * ll - n * ll * lf["droop"]
            surf(mb, [[top, top], [tip - sd * ll * 0.55, tip + sd * ll * 0.55]], [[cuv(cell, 0.5, 0.0)] * 2, [cuv(cell, 0.0, 1.0), cuv(cell, 1.0, 1.0)]], N=[[n, n], [unit(n + e * 0.4)] * 2])
        return
    if lod == "":
        gtube(mb, [lf["g"], top], [0.0009, 0.0007], 3, SO_STEM, 0.0, 1.0)
    elif stalk:
        strip(mb, lf["g"], top, 0.0022, unit(np.cross(top - lf["g"], np.array([1.0, 0.0, 0.3]))), mid_of(SO_STEM, 0.4))
    cell = SO_LEAF if lod == "" else mid_of(SO_LEAF, 0.5)
    for k in range(3):
        a = lf["spin"] + k * 2.0944
        e = e1 * math.cos(a) + e2 * math.sin(a)
        sd = np.cross(n, e)
        ll, W = lf["ll"], lf["ll"] * 1.16
        P, UV = [], []
        rows = ((0.0, 0.0, 0.0), (0.42, 0.7, 0.0), (0.82, 1.0, 0.0), (1.0, 0.6, 0.2)) if lod == "" else ((0.0, 0.0, 0.0), (0.72, 1.0, 0.0), (1.0, 0.0, 0.1))
        for f, wf, notch in rows:
            c = top + e * ll * f - n * ll * lf["droop"] * f * (0.6 + 0.4 * f)
            row = [c - sd * W * 0.5 * wf - n * lf["fold"] * W * 0.5 * wf, c - e * ll * notch, c + sd * W * 0.5 * wf - n * lf["fold"] * W * 0.5 * wf]
            uv = [cuv(cell, 0.5 - 0.5 * wf, f), cuv(cell, 0.5, f - notch), cuv(cell, 0.5 + 0.5 * wf, f)]
            P.append(row if lod == "" else [row[0], row[2]] if wf else [row[1]] * 2)
            UV.append(uv if lod == "" else [uv[0], uv[2]] if wf else [uv[1]] * 2)
        surf(mb, P, UV, hint=n)


def sorrel(sk, lod):
    mb = MeshBuilder()
    for i, lf in enumerate(sk["leaves"]):
        if lod == "_far" and i % 3:
            continue
        trefoil(mb, lf, lod, stalk=i % 2 == 0)  # (the mid level: every other stalk)
    for i, fl in enumerate(sk["flowers"]):
        if lod == "_far" and i % 2:
            continue
        c, a, pl = fl["ctl"][3], fl["a"], fl["pl"]
        e1, e2 = perp(a, fl["o"])
        if lod == "":
            ts = [0.0, 0.4, 0.75, 1.0]
            pts, _ = cubic(fl["ctl"], ts)
            gtube(mb, pts, [0.0011, 0.001, 0.0009, 0.0008], 3, SO_STEM, 0.0, 1.0)
            g = 0.5 + 0.55 * fl["open"]  # how far the cup has opened
            for j in range(5):
                th = fl["spin"] + j * 1.2566
                e = e1 * math.cos(th) + e2 * math.sin(th)
                sd = np.cross(a, e)
                m = c + (a * math.cos(g * 0.6) + e * math.sin(g * 0.6)) * pl * 0.55
                tip = c + (a * math.cos(g * 0.6) + e * math.sin(g * 0.6)) * pl * 0.55 + (a * math.cos(g * 1.3) + e * math.sin(g * 1.3)) * pl * 0.45
                w, ni = pl * 0.3, unit(a * math.sin(g) - e * math.cos(g))
                surf(mb, [[c] * 3, [m - sd * w + ni * w * 0.25, m, m + sd * w + ni * w * 0.25], [tip - sd * w * 0.62 - (tip - m) * 0.2, tip, tip + sd * w * 0.62 - (tip - m) * 0.2]],
                     [[cuv(SO_PETAL, 0.5, 0.0)] * 3, [cuv(SO_PETAL, 0.0, 0.55), cuv(SO_PETAL, 0.5, 0.55), cuv(SO_PETAL, 1.0, 0.55)],
                      [cuv(SO_PETAL, 0.18, 0.9), cuv(SO_PETAL, 0.5, 1.0), cuv(SO_PETAL, 0.82, 0.9)]], hint=ni)
            continue
        cell = mid_of(SO_PETAL, 0.5 if lod == "_mid" else 0.3, 0.75)
        if lod == "_mid":  # a five-sided cup on a thread
            strip(mb, fl["ctl"][0], c, 0.0026, unit(np.cross(c - fl["ctl"][0], fl["o"])), mid_of(SO_STEM, 0.4))
            rim = ring(c + a * pl * 0.62, e1, e2, pl * 0.85, 5, fl["spin"])
            surf(mb, [[c] * 5, rim], [[cuv(cell, 0.5, 0.0)] * 6, [cuv(cell, j % 2, 1.0) for j in range(6)]], hint=[[-a] * 5, [p - c - a * pl for p in rim]], wrap=True)
        else:  # two triangles across each other
            for o in (0.0, 1.0472):
                t3 = ring(c + a * pl * 0.5 + UP * (0.0005 if o else 0.0), e1, e2, pl * 1.5, 3, fl["spin"] + o)
                surf(mb, [[t3[0], t3[1]], [t3[2], t3[2]]], [[cuv(cell, 0, 0), cuv(cell, 1, 0)], [cuv(cell, 0.5, 1)] * 2], N=[[a, a], [a, a]])
    return mb


def anemone_skel(seed, R, nstem, nbasal):
    rng = np.random.default_rng(seed)
    p1 = rng.uniform(0, 6.28)
    spot = lambda: (lambda a: dirh(a) * R * rng.random() ** 0.55 * (1 + 0.2 * math.sin(2 * a + p1)) * 0.86)(rng.uniform(0, 6.28))
    stems, basal = [], []
    for i in range(nstem):
        g, o = spot(), dirh(rng.uniform(0, 6.28))
        h, lean = rng.uniform(0.11, 0.19), rng.uniform(0.03, 0.2)
        nod = rng.random() < 0.3
        end = g + UP * h + o * h * lean
        ctl = [g, g + UP * h * 0.4 + o * h * lean * 0.2, g + UP * h * 0.78 + o * h * lean * 0.55, end]
        if nod:  # the stalk hooked over, the flower half shut and hanging
            ctl = [g, g + UP * h * 0.45, g + UP * h * 1.08 + o * h * lean * 0.3, end + o * 0.016 - UP * 0.012]
        stems.append(dict(ctl=ctl, o=o, nod=nod, wt=rng.uniform(0.54, 0.66), wspin=rng.uniform(0, 6.28), sl=rng.uniform(0.03, 0.046), tl=rng.uniform(0.0145, 0.02),
                          nt=int(rng.choice([6, 6, 6, 7])), spin=rng.uniform(0, 6.28), rise=rng.uniform(0.0, 0.35, 3), var=int(rng.integers(2))))
    for i in range(nbasal):
        g, o = spot() * 1.1, dirh(rng.uniform(0, 6.28))
        h = rng.uniform(0.04, 0.09)
        basal.append(dict(g=g, top=g + UP * h + o * h * rng.uniform(0.1, 0.5), o=o, sl=rng.uniform(0.034, 0.05), rise=rng.uniform(0.0, 0.3), var=int(rng.integers(2))))
    return dict(stems=stems, basal=basal)


def an_leaf(mb, hub, o, rise, sl, var, lod, stalk=0.0):
    """A wood anemone leaf at the end of its stalk: three divisions, each a bent cut-out; the lower levels' on one."""
    side = np.array([-o[2], 0.0, o[0]])
    if lod == "":
        for ang, kk in ((0.0, 1.0), (0.96, 0.84), (-0.96, 0.84)):
            d = unit(o * math.cos(ang) + side * math.sin(ang) + UP * rise)
            piece(mb, hub, d, unit(UP - d * np.dot(UP, d)), sl * kk, sl * kk * 0.6, AN_SEG[(var + (ang > 0)) % 2], droop=0.24, rows=3, w0=0.25)
        return
    d = unit(o + UP * rise)
    nr = unit(UP - d * np.dot(UP, d))
    if lod == "_mid":
        ln = (sl + stalk) * 1.02
        piece(mb, hub - d * stalk, d, nr, ln, ln * 0.95, AN_LEAF, droop=0.15, rows=2)
    else:
        cell = mid_of(AN_GREEN, 0.4)
        tip = hub + d * sl * 1.2
        surf(mb, [[hub, hub], [tip - side * sl * 0.7, tip + side * sl * 0.7]], [[cuv(cell, 0.5, 0.0)] * 2, [cuv(cell, 0.0, 1.0), cuv(cell, 1.0, 1.0)]], N=[[nr, nr], [nr, nr]])


def anemone(sk, lod):
    mb = MeshBuilder()
    for i, st in enumerate(sk["stems"]):
        if lod == "_far" and i % 2:
            continue
        pts, tan = cubic(st["ctl"], [0.0, 0.33, st["wt"], 0.85, 1.0])
        face = unit(np.cross(pts[-1] - pts[0] + UP * 0.001, st["o"] + np.array([0.3, 0.0, 0.1])))
        if lod == "":
            gtube(mb, pts, [0.0014, 0.0013, 0.0012, 0.001, 0.0009], 3, AN_STEM, 0.0, 1.0)
        elif lod == "_mid":
            strip(mb, pts[0], pts[2], 0.0034, face, mid_of(AN_STEM, 0.4))
            strip(mb, pts[2], pts[4], 0.003, face, mid_of(AN_STEM, 0.4, 0.8))
        else:
            strip(mb, pts[0], pts[4], 0.006, face, mid_of(AN_STEM, 0.3, 0.7))
        for k in range(3):  # the whorl
            o = dirh(st["wspin"] + k * 2.0944)
            hub = pts[2] + o * 0.012 + UP * 0.005
            if lod == "":
                strip(mb, pts[2], hub, 0.0016, UP, AN_STEM, 0.6, 0.95)
            an_leaf(mb, hub, o, st["rise"][k], st["sl"], st["var"] + k, lod, stalk=0.013)
        c, tl = pts[4], st["tl"]
        a = unit(st["o"] * 0.85 - UP * 0.5) if st["nod"] else unit(UP + st["o"] * 0.35)
        g = 0.6 if st["nod"] else 1.3  # how far the tepals have opened from the flower's axis
        e1, e2 = perp(a, st["o"] + UP * 0.01)
        if lod == "":
            for j in range(st["nt"]):
                th = st["spin"] + j * 2 * math.pi / st["nt"]
                e = e1 * math.cos(th) + e2 * math.sin(th)
                sd = np.cross(a, e)
                ln = tl * (1.0 if j % 2 == 0 else 0.92)
                m = c + (a * math.cos(g * 0.8) + e * math.sin(g * 0.8)) * ln * 0.5
                tip = m + (a * math.cos(g) + e * math.sin(g)) * ln * 0.5
                w, ni = ln * 0.27, unit(a * math.sin(g) - e * math.cos(g))
                surf(mb, [[c] * 3, [m - sd * w + ni * w * 0.22, m, m + sd * w + ni * w * 0.22], [tip] * 3],
                     [[cuv(AN_TEPAL, 0.5, 0.0)] * 3, [cuv(AN_TEPAL, 0.0, 0.5), cuv(AN_TEPAL, 0.5, 0.5), cuv(AN_TEPAL, 1.0, 0.5)], [cuv(AN_TEPAL, 0.5, 1.0)] * 3], hint=ni)
            disc(mb, c + a * tl * 0.05, a, tl * 0.25, AN_CENTRE, 5, dome=tl * 0.1, hint=e1, uvr=0.46)
        else:  # two triangles across each other: a six-pointed star
            cell = mid_of(AN_TEPAL, 0.5 if lod == "_mid" else 0.3, 0.6)
            R = tl * (1.1 if lod == "_mid" else 1.5) * (0.7 if st["nod"] else 1.0)
            for o in (0.0, 1.0472):
                t3 = ring(c + a * (tl * 0.3 + (0.0006 if o else 0.0)), e1, e2, R, 3, st["spin"] + o)
                surf(mb, [[t3[0], t3[1]], [t3[2], t3[2]]], [[cuv(cell, 0, 0), cuv(cell, 1, 0)], [cuv(cell, 0.5, 1)] * 2], N=[[a, a], [a, a]])
    for i, bl in enumerate(sk["basal"]):  # leaves of their own from the ground
        if lod == "_far" and i % 2:
            continue
        if lod == "":
            gtube(mb, [bl["g"], bl["top"]], [0.0012, 0.001], 3, AN_STEM, 0.0, 1.0)
        elif lod == "_mid":
            strip(mb, bl["g"], bl["top"], 0.003, unit(np.cross(bl["top"] - bl["g"], bl["o"] + np.array([0.3, 0.0, 0.1]))), mid_of(AN_STEM, 0.4))
        an_leaf(mb, bl["top"], bl["o"], bl["rise"], bl["sl"], bl["var"], lod)
    return mb


# ----------------------------------------------------------------------------------------------
# the models
# ----------------------------------------------------------------------------------------------
KINDS = {
    # name: (skeleton, emitter, seed, parameters)
    "leafgeo_0": (litter_skel, litter, 7101, dict(R=0.45, n=66, season="autumn")),
    "leafgeo_1": (litter_skel, litter, 7112, dict(R=0.42, n=56, season="autumn")),
    "leafgeo_2": (litter_skel, litter, 7123, dict(R=0.45, n=64, season="spring")),
    "leafgeo_3": (litter_skel, litter, 7134, dict(R=0.42, n=54, season="spring")),
    "twiggeo_0": (twig_skel, twigs, 7201, dict(R=0.42, n=10)),
    "twiggeo_1": (twig_skel, twigs, 7212, dict(R=0.4, n=8)),
    "stumpgeo_0": (stump_skel, stump, 7301, dict(R=0.25, H=0.4, nroot=5, old=False, ncap=27)),
    "stumpgeo_1": (stump_skel, stump, 7312, dict(R=0.26, H=0.36, nroot=4, old=True, nbracket=26)),
    "mossgeo_0": (moss_skel, moss, 7401, dict(R=0.3, H=0.12, nleaf=4, ntuft=160, nfringe=22)),
    "mossgeo_1": (moss_skel, moss, 7412, dict(R=0.19, H=0.085, nleaf=3, ntuft=110, nfringe=16)),
    "brackengeo_0": (bracken_skel, bracken, 7501, dict(H=1.15, nfrond=5, npair=9, season=GREEN, psp=0.04)),
    "brackengeo_1": (bracken_skel, bracken, 7512, dict(H=0.8, nfrond=4, npair=9, season=GREEN, psp=0.028)),
    "brackengeo_2": (bracken_skel, bracken, 7523, dict(H=1.05, nfrond=6, npair=9, season=BROWN, down=2, psp=0.044)),
    "brackengeo_3": (bracken_skel, bracken, 7534, dict(H=0.75, nfrond=4, npair=9, season=BROWN, down=2, psp=0.023)),
    "sorrelgeo_0": (sorrel_skel, sorrel, 7601, dict(R=0.2, nleaf=56, nflower=11)),
    "anemonegeo_0": (anemone_skel, anemone, 7701, dict(R=0.25, nstem=17, nbasal=16)),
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
    mb = emit(sk, lod)
    if lod == "":
        return finish_plant(mb)
    lo, hi = _box(mb)
    flo, fhi = _FULL[name]
    k = (fhi - flo) / np.maximum(hi - lo, 1e-9)
    assert 0.5 < k.min() and k.max() < 2.0, (name + lod, "does not fill the full model's box", k)
    mb.verts = [tuple(float(c) for c in (np.array(v) - lo) * k + flo) for v in mb.verts]
    return finish_plant(mb)


ATLASES = {ATLAS: build_woodfloor2_textures}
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
    # Each level inside its budget from below as well; the three levels of a model in one box; what lies flat
    # touching the ground all across it.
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
            if np.abs(box[lod] - box[""]).max() > 2e-3:
                ok = False
                print("   FAIL: %s%s is not in the full model's box: %s vs %s" % (name, lod, box[lod].round(3).tolist(), box[""].round(3).tolist()))
            if name.startswith(FLAT):  # in each third by third of its footprint that it reaches, something within 15 mm of y = 0
                pos = bu.accessor(j, b, pr["attributes"]["POSITION"]).astype(np.float64)  # (but under the middle of a moss cushion, where it is a mound)
                f = np.clip(((pos[:, [0, 2]] - box[""][[0, 2]]) / (box[""][[3, 5]] - box[""][[0, 2]]) * 3).astype(int), 0, 2)
                low = [pos[(f[:, 0] == a) & (f[:, 1] == c), 1].min() for a in range(3) for c in range(3)
                       if ((f[:, 0] == a) & (f[:, 1] == c)).sum() >= 3 and not (name.startswith("mossgeo") and a == 1 and c == 1)]
                if box[lod][1] != 0.0 or max(low) > 0.015:
                    ok = False
                    print("   FAIL: %s%s does not lie on the ground: lowest points by ninth %s" % (name, lod, np.round(low, 3).tolist()))
        s = box[""][3:] - box[""][:3]
        print("%-16s %.2f x %.2f x %.2f m (x, y, z), all three levels" % (name, *s))
    # What they are for: autumn's leaves copper and tan, spring's dark; the moss bright green; the caps sulphur
    # yellow; the bracken green, then rust; the flowers white.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    au, sp = cells_mean(LEAF[:8], alb, mask), cells_mean([LEAF[8], LEAF[10]], alb, mask)
    ms, cp = wg.cell_mean(MOSS, alb, mask), cells_mean(CAP, alb, mask)
    bg, bb = cells_mean(BR_PINNULE[GREEN], alb, mask), cells_mean(BR_PINNULE[BROWN], alb, mask)
    tp, pt = wg.cell_mean(AN_TEPAL, alb, mask), wg.cell_mean(SO_PETAL, alb, mask)
    for what, m, good in (("autumn leaves", au, au[0] > au[1] * 1.2 > au[2] * 1.8 and au[0] > 150), ("spring leaves", sp, sp.sum() < au.sum() * 0.5 and sp[0] > sp[2]),
                          ("moss", ms, ms[1] > ms[0] * 1.2 and ms[1] > 105 and ms[2] < 70), ("sulphur tuft cap", cp, cp[0] > 195 and cp[1] > 150 and cp[2] < 110),
                          ("green bracken", bg, bg[1] > bg[0] * 1.3), ("brown bracken", bb, bb[0] > bb[1] * 1.25 > bb[2] * 1.6),
                          ("anemone tepal", tp, tp.min() > 225), ("sorrel petal", pt, pt.min() > 190 and pt[2] > pt[1])):
        print("%-18s mean sRGB %s (#%02x%02x%02x)" % (what, m.round().astype(int), *m.round().astype(int)))
        if not good:
            ok = False
            print("   FAIL: the %s are not the colour they should be" % what)
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
VIEW = {"leafgeo": (-58, 34), "twiggeo": (-58, 34), "mossgeo": (-58, 24), "stumpgeo": (-62, 20), "brackengeo": (-58, 16), "sorrelgeo": (-58, 26), "anemonegeo": (-58, 26),
        "stumpgeo_1": (100, 16)}  # (from the side its brackets are on)
ROWS = [  # the line-up's rows: (models, the camera's elevation, the gap between them)
    (("leafgeo_0", "leafgeo_1"), 38, 0.06), (("leafgeo_2", "leafgeo_3"), 38, 0.06), (("twiggeo_0", "twiggeo_1"), 38, 0.06), (("stumpgeo_0", "stumpgeo_1"), 18, 0.08),
    (("mossgeo_0", "mossgeo_1"), 24, 0.06), (("brackengeo_0", "brackengeo_1"), 14, 0.1), (("brackengeo_2", "brackengeo_3"), 14, 0.1), (("sorrelgeo_0", "anemonegeo_0"), 24, 0.04),
]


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
        path = "/tmp/woodfloor2_row_%s.png" % kinds[0]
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
        build_woodfloor2_textures()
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
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        try:
            if "lineup" not in args:
                for name in PLANTS:
                    if sel(name) and (names or not name.endswith(("_mid", "_far"))):
                        az, el = VIEW.get(name[:10], VIEW[name.split("_")[0]])
                        wg.render_one(name, az=az, el=el)
            if not names or "lineup" in args:
                render_lineup(os.path.join(PREV, ATLAS + "_lineup.png"))
        finally:
            bu.PLANTS = saved


if __name__ == "__main__":
    main()
