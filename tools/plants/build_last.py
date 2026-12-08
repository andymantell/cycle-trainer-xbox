# build_last.py - the last of the plain plants, textured:
#
#   atlas "snowpine": the Winter stage's spruces under snow (Norway spruce, Picea abies, snowpine_0..2): a
#       straight trunk bare to head height, tier under tier of boughs weighed down by the snow lying along
#       them, the dark needles hanging out from under it.
#   atlas "hedge":    the Moor's hawthorns (Crataegus monogyna, hawthorn_0/1): a dark twisted trunk leaning
#       with the wind, the dense small-leaved crown flagged out to leeward, red with haws; and the Volcanic
#       island's hibiscus (hibiscus_0 red, Hibiscus rosa-sinensis; hibiscus_1 yellow, the Hawaiian
#       H. brackenridgei): a low bush of glossy dark leaves and big flowers.
#   atlas "meadow":   marram (Ammophila arenaria, marram: a tussock of stiff inrolled grey-green blades and
#       pale spikes, on the Coast's dunes), the Desert dunes' grass (dunegrass_0/1: the straw-coloured
#       tussocks of drinn, Stipagrostis pungens), Provence's field poppies among grass (Papaver rhoeas,
#       poppy_0/1) and the Autumn woods' fly agarics (Amanita muscaria, toadstool: solid caps, stems and gills).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_last.py              # textures + models + check + previews
#     python3 -I tools/plants/build_last.py textures     # only the atlases
#     python3 -I tools/plants/build_last.py models       # only the .glb files, far twins too (needs the atlases)
#     python3 -I tools/plants/build_last.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_last.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_last.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_last.py textures models meadow      # an atlas's name narrows all of them
#     python3 -I tools/plants/build_last.py models previews poppy_1     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{snowpine_0..2,hawthorn_0/1,hibiscus_0/1,marram,dunegrass_0/1,poppy_0/1,toadstool}.glb
#         and their _far.glb twins
#     game/assets/plants/textures/{snowpine,hedge,meadow}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, last_lineup.png
#
# Conventions as build_waterside.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION,
# NORMAL, TEXCOORD_0, material "plant:<atlas>", no images embedded, baseColorFactor = mean linear colour of
# the atlas's opaque texels, DirectX normal maps, UVs inside [0,1]. Sizes within 15% of the plain models these
# replace (OLD_SIZE); the trees carry nothing but trunk below 1.5 m. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_more as bm  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, cell_uv, finish_cards, fit, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, _twig, bezier, card, clump, finish_plant, paint_bark, sphere_dirs, tube  # noqa: E402
from build_broadleaf import _fits, draw_twigs, grow_spray, layered, leaf2  # noqa: E402
from build_more import dot  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS

# ----------------------------------------------------------------------------------------------
# atlas layouts (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
SN_BARK = (0, 0, 64, 1024)
SN_WHOLE = [(64, 0, 484, 560), (484, 0, 724, 560)]  # the whole crown from the side: a broad spruce, a narrow one
SN_SIDES = [(64, 560, 544, 792), (544, 560, 1024, 792), (64, 792, 544, 1024), (544, 792, 1024, 1024)]  # a bough from the side, the trunk on the left:
SN_DROP = (0.34, 0.24, 0.1, -0.06)  # how far its end hangs below its foot, of its length; its foot SN_ATTACH down the cell
SN_ATTACH = (0.2, 0.22, 0.3, 0.42)

HW_BARK = (0, 0, 64, 1024)
HW_SPRAYS = [(64, 0, 384, 340), (384, 0, 704, 340), (704, 0, 1024, 340)]  # a spray of hawthorn in leaf and haw, its foot at the bottom
HW_WHOLE = (64, 340, 564, 680)  # the whole crown from the side, the wind from the left: its foot HW_FOOT along the bottom
HW_FOOT = 0.2
HB_TOP = [(564, 340, 794, 570), (794, 340, 1024, 570)]  # hibiscus looked down on: red, yellow
HB_SIDE = [(64, 680, 544, 1024), (544, 680, 1024, 1024)]  # the bush from the side

MR_SIDE = [(0, 0, 341, 340), (341, 0, 682, 340)]  # a tussock of marram
DG_SIDE = [(682, 0, 1024, 340), (0, 340, 341, 680)]  # the desert's grass
PP_SIDE = [(341, 340, 682, 680), (682, 340, 1024, 680)]  # poppies among grass, from the side
PP_TOP = (0, 680, 256, 936)  # and looked down on
TS_SIDE = (256, 680, 640, 904)  # the toadstools from the side (the far twin)
TS_CAP = (640, 680, 864, 904)  # a cap from above (opaque; its rim at TS_RIM of the cell's half-width)
TS_GILL = (864, 680, 1024, 840)  # the gills from below (opaque)
TS_STEM = (256, 904, 320, 1024)  # the stem, its foot at the bottom (opaque)
TS_RIM = 0.9


# ----------------------------------------------------------------------------------------------
# painting: spruce under snow
# ----------------------------------------------------------------------------------------------
SNOW = (rgb(242, 245, 250), rgb(204, 216, 234), rgb(164, 182, 212))  # in the sun, in the sky's light, in shade
SPRUCE = (rgb(16, 30, 22), rgb(32, 56, 38), rgb(56, 84, 50))


def needle_col(rng, lit):
    c = _mix(SPRUCE[0], SPRUCE[1], lit * 2) if lit < 0.5 else _mix(SPRUCE[1], SPRUCE[2], lit * 2 - 1)
    return c * rng.uniform(0.9, 1.1)


def snow(cv, rng, a, b, ra, rb, lit=1.0, under=0.4, hb=2.0):
    """A pillow of snow from a to b: blue shade along its lower edge, its top in the light."""
    a, b = np.array(a, float), np.array(b, float)
    off = np.array([0.0, under * max(ra, rb)])
    sh = _mix(SNOW[2], SNOW[1], rng.random() * 0.6)
    cv.capsule(a + off, b + off, ra, rb, sh, sh, hamp=1.4, rough=0.9, shade=0.0, hbase=hb)
    c = _mix(SNOW[1], SNOW[0], lit) * rng.uniform(0.97, 1.0)
    cv.capsule(a, b, ra * 0.92, rb * 0.92, c, c, hamp=2.0, rough=0.85, shade=0.04, hbase=hb + 0.4)


def spruce_profile(t):
    """Half the crown's width (of its greatest) at fraction t up it: the skirt of the lowest boughs, then a straight
    taper to the leader."""
    return (0.62 + 0.38 * min(1.0, t / 0.1)) * max(0.0, 1 - t) ** 0.9 + 0.02


def _strand(cv, rng, p, a, ln, col, rect, hb):
    """A hanging branchlet: a cord of needles."""
    p = np.array(p, float)
    for i in range(max(2, int(ln / 4.0))):
        a += rng.normal(0, 0.08)
        q = p + _dir(a) * 4.0
        if not _inside(q, rect, 3):
            return
        cv.capsule(p, q, 1.7, 1.5, col * 0.9, col, hamp=0.9, rough=0.62, shade=0.2, hbase=hb)
        for sg in (-1, 1):
            e = q + _dir(a + sg * rng.uniform(0.5, 1.0)) * rng.uniform(3.5, 5.5)
            cv.capsule(q, e, 0.9, 0.5, col * 0.95, col * 1.12, hamp=0.8, rough=0.55, shade=0.1, hbase=hb)
        p = q


def paint_snow_spruce(cv, rng, rect, tiers):
    """The whole crown from the side: tier under tier of boughs bowed down by the snow lying along them, the dark
    branchlets hanging from under it; the leader and its first whorls on top."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    hw, hc = (rect[2] - rect[0]) * 0.5 - 6, rect[3] - rect[1] - 8
    _twig(cv, rng, (cx, by), (cx, by - hc * 0.97), 9.0, 1.6, rgb(58, 46, 40), rgb(96, 78, 64), wig=0.003)
    n = int(hw * hc * 0.016)
    for _ in range(n):  # the dark of the crown's inside
        t = rng.random() ** 1.1 * 0.93 + 0.03
        x = cx + rng.uniform(-1, 1) * hw * spruce_profile(t) * 0.62
        q = np.array([x, by - t * hc])
        if _inside(q, rect, 8):
            _strand(cv, rng, q, math.pi + rng.normal(0, 0.5), rng.uniform(10, 18), needle_col(rng, rng.uniform(0.0, 0.3)) * 0.9, rect, 0.0)
    for k in range(tiers - 1, -1, -1):  # from the top down: each tier stands out over the one above
        t = 0.045 + 0.9 * (k / (tiers - 1)) ** 1.08
        y = by - t * hc
        reach = hw * spruce_profile(t)
        el = math.radians(34 - 52 * t ** 0.8)  # how far below level the bough's end hangs
        jobs = [(s, 1.0, 0.0) for s in (-1, 1)] + [(1 if rng.random() < 0.5 else -1, rng.uniform(0.15, 0.6), rng.uniform(-0.2, 0.5)) for _ in range(2 if t < 0.7 else 1)]
        for s, share, dy in jobs:
            r = reach * share * rng.uniform(0.9, 1.06)
            y0 = y + dy * hc * 0.5 / tiers
            drop = r * math.tan(el) * rng.uniform(0.85, 1.15)
            p0 = np.array([cx, y0])
            p1 = np.array([cx + s * r * 0.55, y0 - r * 0.12 + drop * 0.25])
            p2 = np.array([cx + s * r, y0 + drop])
            pts = [(1 - u) ** 2 * p0 + 2 * u * (1 - u) * p1 + u * u * p2 for u in np.linspace(0, 1, max(4, int(r / 5)) + 1)]
            pts = [p for p in pts if _inside(p, rect, 6)]
            if len(pts) < 3:
                continue
            m = len(pts) - 1
            lit = float(np.clip(0.55 + 0.25 * s + rng.normal(0, 0.12), 0, 1))  # the sun from the right
            hb = 0.6 + 2.0 * (1 - k / tiers) + (0.8 if share < 1 else 0.0)
            for j, p in enumerate(pts):  # the hanging branchlets, longest at the bough's middle
                f = j / m
                for _ in range(2):
                    ln = (7 + (0.16 * hc / tiers + 15) * math.sin(math.pi * min(1.0, 0.25 + f * 0.8)) ** 0.8) * rng.uniform(0.6, 1.1)
                    _strand(cv, rng, p + rng.normal(0, 1.2, 2), math.pi - s * rng.uniform(0.0, 0.75), ln, needle_col(rng, lit * rng.uniform(0.3, 1.0)), rect, hb)
            tip = pts[-1]
            for da in (-0.5, 0.0, 0.5):  # and the shoots at its end
                _strand(cv, rng, tip, s * (math.pi / 2 + el * 0.6) + da * 0.8, rng.uniform(8, 13), needle_col(rng, 0.5 + 0.5 * lit), rect, hb + 0.2)
            thick = (2.6 + 0.014 * hw + 3.4 * (1 - t)) * (0.85 if share < 1 else 1.0)
            for j in range(m):  # the snow along its top
                f = (j + 0.5) / m
                if f < 0.06 or rng.random() < 0.06:
                    continue
                rr = thick * (0.55 + 0.6 * math.sin(math.pi * min(1.0, 0.2 + 0.8 * f)) ** 0.7) * rng.uniform(0.85, 1.15)
                up = np.array([0.0, -rr * 0.55])
                snow(cv, rng, pts[j] + up, pts[j + 1] + up, rr, rr * rng.uniform(0.85, 1.1), lit=float(np.clip(lit + rng.normal(0.1, 0.1), 0, 1)), hb=hb + 1.0)
    top = np.array([cx, by - hc * 0.975])
    for j in range(5):  # the leader
        q = top + np.array([rng.normal(0, 0.8), 6.0 * j])
        for s in (-1, 1):
            _strand(cv, rng, q, s * rng.uniform(0.5, 1.1), 5 + 2.2 * j, needle_col(rng, 0.7), rect, 3.0)
    snow(cv, rng, top + (0, 3), top + (0, 12), 2.4, 3.4, hb=4.0)


def paint_snow_side(cv, rng, rect, drop, attach):
    """A bough from the side, the trunk at the cell's left edge: bowed under the snow lying along its top, the
    branchlets hanging from it in a dark curtain, its end turning up again."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    p0 = np.array([rect[0] + 3.0, rect[1] + attach * h])
    r = w - 34
    p1 = p0 + np.array([r * 0.5, -r * 0.07 + drop * r * 0.2])
    p2 = p0 + np.array([r, drop * r])
    pts = [(1 - u) ** 2 * p0 + 2 * u * (1 - u) * p1 + u * u * p2 for u in np.linspace(0, 1, 41)]
    m = len(pts) - 1
    room = rect[3] - 8 - max(p[1] for p in pts)
    for layer in range(2):
        for j, p in enumerate(pts):
            f = j / m
            for _ in range(3):
                ln = min(room, 26 + 0.36 * h) * (0.3 + 0.7 * math.sin(math.pi * min(1.0, 0.22 + f * 0.8)) ** 0.8) * rng.uniform(0.55, 1.05)
                lit = rng.uniform(0.0, 0.35) if layer == 0 else rng.uniform(0.3, 1.0)
                _strand(cv, rng, p + rng.normal(0, 2.5, 2), math.pi - rng.uniform(-0.25, 0.7), ln * (1.0 if layer == 0 else 0.8), needle_col(rng, lit), rect, float(layer))
    for j in range(0, m, 2):  # twigs standing out along it, each under its own snow
        if j < 4:
            continue
        a = math.pi / 2 + rng.uniform(-0.5, 0.35)
        ln = rng.uniform(14, 30) * (1.1 - 0.5 * j / m)
        q = pts[j] + _dir(a) * ln
        if _inside(q, rect, 10):
            _strand(cv, rng, pts[j], a, ln, needle_col(rng, 0.7), rect, 1.5)
            if rng.random() < 0.75:
                snow(cv, rng, pts[j] + (0, -4), q + (0, -4), 4.6, 3.4, lit=rng.uniform(0.7, 1.0), hb=2.4)
    for da in (-0.5, 0.0, 0.5):
        _strand(cv, rng, pts[-1], math.pi / 2 + drop * 0.5 + da - 0.3, rng.uniform(14, 22), needle_col(rng, 0.8), rect, 1.5)
    for j in range(m):
        f = (j + 0.5) / m
        if f < 0.04 or rng.random() < 0.05:
            continue
        rr = min(attach * h - 6, 12.5) * (0.5 + 0.6 * math.sin(math.pi * min(1.0, 0.25 + 0.75 * f)) ** 0.7) * rng.uniform(0.85, 1.15)
        up = np.array([0.0, -rr * 0.6])
        snow(cv, rng, pts[j] + up, pts[j + 1] + up, rr, rr * rng.uniform(0.9, 1.1), lit=rng.uniform(0.75, 1.0), hb=3.0)


def build_snowpine_textures():
    rng = np.random.default_rng(7101)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_bark(cv, rng, SN_BARK, rgb(44, 36, 32), rgb(96, 80, 68), rgb(132, 118, 104), 2.2, 0, 0.45, warm=rgb(118, 92, 72), plates=0.5)
    bu.scan_bark(cv, SN_BARK, "pine_bark", 2.0, 2 * math.pi * 0.12)  # (photo-scanned, Poly Haven CC0)
    paint_snow_spruce(cv, rng, SN_WHOLE[0], 11)
    paint_snow_spruce(cv, rng, SN_WHOLE[1], 14)
    for rect, drop, attach in zip(SN_SIDES, SN_DROP, SN_ATTACH):
        paint_snow_side(cv, rng, rect, drop, attach)
    finish_cards(cv, "snowpine", 1.0)


# ----------------------------------------------------------------------------------------------
# painting: hawthorn
# ----------------------------------------------------------------------------------------------
def haw_col(rng, shaded):
    dark, mid, light = rgb(30, 52, 26), rgb(52, 82, 36), rgb(86, 114, 50)
    t = rng.random()
    c = _mix(dark, mid, t * 2) if t < 0.5 else _mix(mid, light, t * 2 - 1)
    if rng.random() < 0.05:
        c = _mix(rgb(150, 132, 52), rgb(142, 84, 40), rng.random())  # turning
    return c * (0.62 if shaded else 1.0) * rng.uniform(0.9, 1.1)


def haw_leaf(cv, rng, p, a, ln, shaded, rect):
    """A hawthorn leaf: small, cut into three to five blunt lobes."""
    if not _fits(p, a, ln, rect, 3):
        return
    c, hb = haw_col(rng, shaded), 0.0 if shaded else 1.0
    kw = dict(peak=0.9, pw=0.65, hamp=0.8, rough=0.5, shade=0.16, rib=0.18, hbase=hb)
    for sg in (-1, 1):
        leaf2(cv, p, a + sg * rng.uniform(0.95, 1.2), ln * 0.5, ln * 0.3, c * 0.96, **kw)
        leaf2(cv, p + _dir(a) * ln * 0.22, a + sg * rng.uniform(0.55, 0.8), ln * 0.6, ln * 0.32, c, **kw)
    leaf2(cv, p, a, ln, ln * 0.46, c * 1.03, **kw)


def haws(cv, rng, p, n, r, rect, hb=1.8):
    """A cluster of haws: dark red, each with a point of light."""
    for _ in range(n):
        b = np.array(p) + rng.normal(0, r * 1.5, 2)
        if not _inside(b, rect, r + 2):
            continue
        col = _mix(rgb(132, 14, 20), rgb(196, 34, 26), rng.random()) * rng.uniform(0.9, 1.08)
        br = r * rng.uniform(0.85, 1.15)
        cv.capsule(b, b, br, br, col, col, hamp=2.0, rough=0.3, shade=0.0, hbase=hb)
        g = b + np.array([-0.3, -0.35]) * br
        cv.capsule(g, g, br * 0.3, br * 0.3, col * 1.3 + 0.1, col * 1.3 + 0.1, hamp=0.3, rough=0.2, shade=0.0, hbase=hb + 1.5)


def paint_hawthorn_spray(cv, rng, rect):
    """A spray of hawthorn: crooked dark twigs, thick with small lobed leaves, bunches of haws along them."""
    segs, nodes = grow_spray(rng, rect, 7, 1.05, 0.84, 8.0, 0.2, (0.5, 0.34), 4.4, margin=7, lump=0.2, turn=(0.5, 1.1), spread=70.0)
    leaves, fruit = [], []
    for q, a, depth, i, f in nodes:
        if i == -1:
            for da in (-1.1, -0.4, 0.4, 1.1):
                leaves.append((q, a + da + rng.normal(0, 0.2), rng.uniform(10, 14)))
        elif f > 0.12 or depth:
            for sg in (-1, 1):
                leaves.append((q + rng.normal(0, 1.5, 2), a + sg * rng.uniform(0.5, 1.4), rng.uniform(10, 14.5)))
            if rng.random() < 0.04:
                fruit.append(q + _dir(a + rng.choice((-1, 1)) * 1.4) * rng.uniform(3, 7))
    back, front = layered(rng, leaves, None, 0.42)
    for (q, a, ln), _ in back:
        haw_leaf(cv, rng, q, a, ln, True, rect)
    draw_twigs(cv, rng, segs, rgb(46, 38, 34), rgb(86, 72, 62))
    for (q, a, ln), _ in front:
        haw_leaf(cv, rng, q, a, ln, False, rect)
    for q in fruit:
        haws(cv, rng, q, int(rng.integers(3, 7)), 2.1, rect)


def hawthorn_shape(u, v, ph):
    """Whether (u across from the windward edge, v up; both 0..1) is in the wind-cut crown: shorn low to windward, its
    top rising to leeward of the trunk and tailing away, its underside lifting off downwind."""
    if not 0 < u < 1:
        return False
    top = 0.97 * math.sin(math.pi * u ** 0.8) ** 0.55 * (0.9 + 0.1 * math.sin(u * 31 + ph) ** 2)
    bot = 0.5 * smoothstep(HW_FOOT + 0.08, 1.0, u) ** 0.8 + 0.3 * smoothstep(HW_FOOT - 0.03, 0.0, u) + 0.03 * math.sin(u * 23 + ph * 2)
    return bot <= v <= top


def paint_hawthorn_whole(cv, rng, rect):
    """The whole crown from the side: limbs sweeping downwind from the trunk's head, a dense flag of small leaves."""
    x0, by = rect[0] + 5, rect[3] - 3
    w, h = rect[2] - rect[0] - 10, rect[3] - rect[1] - 8
    ph = rng.uniform(0, 6.28)
    at = lambda u, v: np.array([x0 + u * w, by - v * h])
    foot = at(HW_FOOT, 0.0)
    for u, v in ((0.08, 0.42), (0.3, 0.8), (0.52, 0.72), (0.74, 0.62), (0.93, 0.55)):  # the limbs
        mid = _twig(cv, rng, foot, at(HW_FOOT + (u - HW_FOOT) * 0.5, v * 0.62), 7.5, 4.5, rgb(40, 33, 30), rgb(78, 66, 58), wig=0.05)
        _twig(cv, rng, mid, at(u, v), 4.5, 1.5, rgb(46, 38, 34), rgb(84, 70, 60), wig=0.07)
    pts = []
    while len(pts) < int(w * h * 0.034):
        u, v = rng.random(), rng.random()
        if hawthorn_shape(u, v, ph):
            pts.append((at(u, v), u, v))
    for layer in range(3):
        for i in rng.permutation(len(pts))[:int(len(pts) * (0.7, 0.8, 0.6)[layer])]:
            p, u, v = pts[i]
            p = p + rng.normal(0, 2.0, 2)
            a = float(rng.normal(0.9, 1.0))  # the shoots trained downwind
            if layer == 0:
                c = _mix(rgb(14, 24, 14), rgb(30, 48, 26), rng.random())
                if _inside(p, rect, 7):
                    dot(cv, p, rng.uniform(3.2, 5.5), c, hamp=0.4, rough=0.7)
                continue
            lit = float(np.clip(0.2 + 0.6 * v + 0.2 * u + rng.normal(0, 0.2), 0, 1))
            c = haw_col(rng, False) * (0.55 + 0.6 * lit) * (0.82 if layer == 1 else 1.0)
            for da in (-0.9, 0.0, 0.9):
                ln = rng.uniform(5.5, 8.0)
                if _fits(p, a + da, ln, rect, 3):
                    leaf2(cv, p, a + da, ln, ln * 0.62, c * rng.uniform(0.92, 1.08), peak=0.9, pw=0.6, hamp=0.8, rough=0.5, shade=0.16, rib=0.1, hbase=float(layer))
    for i in rng.permutation(len(pts))[:len(pts) // 24]:
        haws(cv, rng, pts[i][0], int(rng.integers(3, 6)), 1.5, rect, hb=2.6)


# ----------------------------------------------------------------------------------------------
# painting: hibiscus
# ----------------------------------------------------------------------------------------------
HB = [  # red (H. rosa-sinensis); yellow with a maroon eye (H. brackenridgei)
    dict(pet=(rgb(190, 20, 28), rgb(228, 44, 38)), shade=(rgb(118, 10, 22), rgb(156, 20, 28)), throat=rgb(88, 6, 18), column=rgb(226, 70, 60),
         anther=rgb(244, 204, 70)),
    dict(pet=(rgb(232, 186, 34), rgb(248, 216, 70)), shade=(rgb(172, 130, 20), rgb(204, 160, 30)), throat=rgb(132, 24, 22), column=rgb(244, 214, 110),
         anther=rgb(232, 150, 30)),
]


def hib_leaf_col(rng, shaded):
    dark, mid, light = rgb(20, 46, 24), rgb(36, 76, 34), rgb(66, 110, 46)
    t = rng.random()
    c = _mix(dark, mid, t * 2) if t < 0.5 else _mix(mid, light, t * 2 - 1)
    return c * (0.6 if shaded else 1.0) * rng.uniform(0.9, 1.1)


def hib_leaf(cv, rng, p, a, ln, shaded, rect):
    if _fits(p, a, ln, rect, 4):
        leaf2(cv, p, a, ln, ln * rng.uniform(0.52, 0.64), hib_leaf_col(rng, shaded), peak=0.72, pw=0.8, hamp=1.0, rough=rng.uniform(0.22, 0.36), shade=0.2,
              rib=0.3, veins=0.1, nv=6, hbase=0.0 if shaded else 0.8)


def hib_flower(cv, rng, c, r, cols, shaded, side=None):
    """A hibiscus flower: five broad overlapping petals, a dark eye, and the long column of stamens standing out of it
    (face on; or with `side` an angle, turned that way and seen from its side as a trumpet)."""
    hb = 0.6 if shaded else 1.6
    c = np.array(c, float)
    a0 = rng.uniform(0, 2 * math.pi)
    lo, hi = cols["shade"] if shaded else cols["pet"]
    if side is None:
        for i in range(5):
            a = a0 + i * 2 * math.pi / 5 + rng.normal(0, 0.08)
            leaf2(cv, c, a, r, r * 1.02, _mix(lo, hi, rng.random()), peak=1.7, pw=0.5, hamp=0.9, rough=0.55, shade=0.14, rib=0.0, veins=0.05, nv=9,
                  hbase=hb + 0.1 * i)
        dot(cv, c, r * 0.24, cols["throat"], hamp=0.3, rough=0.5, hbase=hb + 0.6, shade=0.0)
        ca = a0 + rng.uniform(0, 6.28)
        e = c + _dir(ca) * r * 0.62
    else:
        for da in (-0.75, 0.75, -0.38, 0.38, 0.0):
            leaf2(cv, c, side + da + rng.normal(0, 0.06), r * (1.05 - 0.2 * abs(da)), r * 0.78, _mix(lo, hi, rng.random()) * (0.86 if abs(da) > 0.5 else 1.0),
                  peak=1.7, pw=0.5, hamp=0.9, rough=0.55, shade=0.14, rib=0.0, hbase=hb + 0.3 - 0.3 * abs(da))
        for sg in (-1, 1):  # the calyx
            leaf2(cv, c, side + sg * 0.5, r * 0.34, r * 0.2, rgb(70, 104, 44), hamp=0.6, rough=0.5, rib=0.0, hbase=hb + 0.7)
        e = c + _dir(side + rng.normal(0, 0.12)) * r * 1.3
    if not _inside(e, cv_rect(cv), 2):
        return
    b = c if side is None else c + _dir(side) * r * 0.5
    cv.capsule(b, e, r * 0.07, r * 0.05, cols["column"], cols["column"], hamp=0.8, rough=0.5, hbase=hb + 1.0, shade=0.1)
    for _ in range(7):
        dot(cv, e + (b - e) * rng.uniform(0.0, 0.34) + rng.normal(0, r * 0.07, 2), r * 0.06, cols["anther"], hamp=0.4, hbase=hb + 1.3, shade=0.0)
    dot(cv, e, r * 0.07, rgb(150, 14, 30), hamp=0.4, hbase=hb + 1.5, shade=0.0)


def cv_rect(cv):
    return (0, 0, cv.w / cv.sx, cv.h / cv.sy)


def paint_hibiscus_side(cv, rng, rect, cols):
    """The bush from the side: woody shoots, big glossy toothed leaves, a flower at the end of a shoot here and there."""
    segs, nodes = grow_spray(rng, rect, 9, 1.0, 0.82, 16.0, 0.12, (0.4, 0.22), 5.0, margin=10, lump=0.16, turn=(0.45, 0.95), spread=250.0)
    leaves, flowers = [], []
    for q, a, depth, i, f in nodes:
        if i == -1:
            for da in (-0.9, 0.0, 0.9):
                leaves.append((q, a + da + rng.normal(0, 0.2), rng.uniform(27, 36)))
            if rng.random() < 0.5 and q[1] < rect[3] - 0.38 * (rect[3] - rect[1]):
                flowers.append((q + _dir(a) * 6, a))
        elif f > 0.1 or depth:
            s = 1 if i % 2 else -1
            leaves.append((q, a + s * rng.uniform(0.6, 1.2), rng.uniform(27, 38)))
            if rng.random() < 0.5:
                leaves.append((q, a - s * rng.uniform(0.6, 1.2), rng.uniform(24, 34)))
    for _ in range(26):  # (no light through the bush's heart)
        q = np.array([(rect[0] + rect[2]) * 0.5 + rng.normal(0, (rect[2] - rect[0]) * 0.17), rect[3] - rng.uniform(0.08, 0.55) * (rect[3] - rect[1])])
        leaves.append((q, rng.normal(0, 1.2), rng.uniform(26, 34)))
    back, front = layered(rng, leaves, None, 0.45)
    for (q, a, ln), _ in back:
        hib_leaf(cv, rng, q, a, ln, True, rect)
    draw_twigs(cv, rng, segs, rgb(62, 48, 36), rgb(108, 90, 66))
    for (q, a, ln), _ in front:
        hib_leaf(cv, rng, q, a, ln, False, rect)
    kept = []
    for j in rng.permutation(len(flowers)):
        q, a = flowers[j]
        r = rng.uniform(19, 23)
        if _inside(q, rect, r * 1.4) and all(np.linalg.norm(q - k) > 48 for k in kept) and len(kept) < 7:
            kept.append(q)
            hib_flower(cv, rng, q, r, cols, False, side=None if rng.random() < 0.6 else float(np.clip(a, -1.3, 1.3)))


def paint_hibiscus_top(cv, rng, rect, cols):
    """A patch of the bush looked down on: leaves lapping every way, flowers open to the sky."""
    c = np.array([(rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5])
    R = (rect[2] - rect[0]) * 0.5 - 6
    ph = rng.uniform(0, 6.28, 2)
    pts = []
    while len(pts) < 70:
        a, d = rng.uniform(0, 6.28), math.sqrt(rng.random())
        if d < 0.82 + 0.1 * math.sin(3 * a + ph[0]) + 0.06 * math.sin(5 * a + ph[1]):
            pts.append((c + np.array([math.cos(a), math.sin(a)]) * d * R, a))
    for j, (p, az) in enumerate(pts):
        out = math.atan2(math.cos(az), -math.sin(az))  # heading outward from the middle
        hib_leaf(cv, rng, p - _dir(out) * 12, out + rng.normal(0, 0.9), rng.uniform(24, 32), j < 28, rect)
    kept = []
    for p, _ in pts:
        r = rng.uniform(17, 20)
        if _inside(p, rect, r + 3) and all(np.linalg.norm(p - k) > 50 for k in kept) and len(kept) < 5:
            kept.append(p)
            hib_flower(cv, rng, p, r, cols, False)


def build_hedge_textures():
    rng = np.random.default_rng(7202)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_bark(cv, rng, HW_BARK, rgb(30, 25, 23), rgb(70, 60, 52), rgb(108, 98, 86), 7.0, 1, 0.55, warm=rgb(98, 100, 74))
    bu.scan_bark(cv, HW_BARK, "bark_willow", 1.6, 2 * math.pi * 0.11)  # (photo-scanned, Poly Haven CC0)
    for rect in HW_SPRAYS:
        paint_hawthorn_spray(cv, rng, rect)
    paint_hawthorn_whole(cv, rng, HW_WHOLE)
    for k in range(2):
        paint_hibiscus_side(cv, rng, HB_SIDE[k], HB[k])
        paint_hibiscus_top(cv, rng, HB_TOP[k], HB[k])
    finish_cards(cv, "hedge", 1.0)


# ----------------------------------------------------------------------------------------------
# painting: marram, the desert's grass, poppies, toadstools
# ----------------------------------------------------------------------------------------------
MARRAM = (rgb(146, 138, 96), rgb(98, 126, 110), rgb(140, 160, 138))  # a blade: at its foot, along it, at its tip
MARRAM_Y = (rgb(150, 138, 92), rgb(136, 146, 92), rgb(176, 176, 118))
DRINN = (rgb(146, 122, 78), rgb(192, 170, 106), rgb(218, 202, 146))
DRINN_G = (rgb(128, 116, 70), rgb(142, 150, 88), rgb(184, 182, 118))
STRAW = (rgb(128, 104, 64), rgb(186, 160, 102), rgb(204, 184, 130))
MEADOW = (rgb(52, 72, 30), rgb(84, 118, 44), rgb(132, 150, 72))


def _tint(rng, yellow=0.12, blue=0.16):
    k = rng.random()
    t = np.array([1.12, 1.05, 0.8]) if k < yellow else np.array([0.88, 0.96, 1.0]) if k < yellow + blue else np.ones(3)
    return (t * (1 + rng.normal(0, 0.07))).astype(np.float32)


def _bez(p, t):
    return (1 - t) ** 2 * p[0] + 2 * t * (1 - t) * p[1] + t * t * p[2]


def _heading(p, t):
    d = 2 * (1 - t) * (p[1] - p[0]) + 2 * t * (p[2] - p[1])
    return math.atan2(d[0], -d[1])


def _dome(a, hw, hh):
    """How far a blade may reach from the tussock's foot, its tip heading a: an ellipse hw wide, hh high."""
    return 1.0 / math.hypot(math.sin(a) / hw, math.cos(a) / hh)


def paint_tussock(cv, rng, rect, n, live, dead, w0, sigma, droop, nspike, spike, foot=0.03):
    """A tussock of stiff grass: a thatch of dead straw at its foot, the blades standing and arching out of it (a
    share `dead` of them straw), `nspike` stalks among them each ending in spike(p, the blade's three points)."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    hw, hh = w * 0.5 - 12, h - 14
    jobs = []
    for i in range(n):
        kind = "t" if i < n * 0.16 else "d" if i < n * (0.16 + dead) else "b"
        ang = float(np.clip(rng.normal(0, 0.95 if kind == "t" else sigma * 1.3 if kind == "d" else sigma), -1.4, 1.4))
        dr = min(rng.uniform(0.2, 0.9) if kind == "t" else rng.uniform(*droop), 1.5 - abs(ang))
        ln = _dome(abs(ang) + dr, hw, hh) * (rng.uniform(0.25, 0.5) if kind == "t" else rng.uniform(0.55, 1.0))
        jobs.append((kind, cx + rng.normal(0, w * foot), ang, dr, ln))
    order = [j for j in jobs if j[0] == "t"] + [jobs[i] for i in rng.permutation(len(jobs)) if jobs[i][0] != "t"]
    for kind, bx, ang, dr, ln in order:
        cols = STRAW if kind in "td" else live[int(rng.integers(len(live)))]
        bp._blade(cv, rng, (bx, by), ang, ln, rng.uniform(*w0), rect, _tint(rng) * (0.82 if kind == "t" else 1.0), droop=dr, nseg=20, taper=2.2, cols=cols)
    for _ in range(nspike):
        ang = float(np.clip(rng.normal(0, sigma * 0.6), -0.7, 0.7))
        ln = _dome(abs(ang), hw, hh) * rng.uniform(0.84, 0.98)
        p = bp._blade(cv, rng, (cx + rng.normal(0, w * foot), by), ang, ln, 2.8, rect, np.ones(3, np.float32), droop=rng.uniform(0.0, 0.1), nseg=20, taper=8.0,
                      cols=(STRAW[0], STRAW[1], STRAW[1]))
        spike(p)


def marram_spike(cv, rng, rect):
    def f(p):  # a dense, narrow, pale spike a hand long
        pts = [_bez(p, t) for t in np.linspace(0.78, 1.0, 7)]
        c = _mix(rgb(188, 170, 116), rgb(214, 200, 150), rng.random())
        for i, (a, b) in enumerate(zip(pts, pts[1:])):
            r = 3.2 * math.sin(math.pi * (i + 0.7) / 7.2) ** 0.6
            cv.capsule(a, b, r, r, c * 0.92, c * 1.05, hamp=1.6, rough=0.85, shade=0.25, hbase=1.0)
        for _ in range(16):
            q = _bez(p, rng.uniform(0.79, 0.99)) + rng.normal(0, 1.2, 2)
            dot(cv, q, 0.9, c * rng.uniform(0.75, 1.15), hamp=0.5, rough=0.9, hbase=2.6)
    return f


def drinn_plume(cv, rng, rect):
    def f(p):  # a loose head of feathery awns
        for t in np.linspace(0.74, 1.0, 9):
            q, a = _bez(p, t), _heading(p, t)
            for sg in (-1, 1):
                aa, ln = a + sg * rng.uniform(0.25, 0.7), rng.uniform(12, 22) * (1.15 - t * 0.5)
                if _fits(q, aa, ln, rect, 3):
                    cv.leaf(q, aa, ln, 2.6, _mix(rgb(206, 190, 140), rgb(236, 226, 190), rng.random()), hamp=0.7, rough=0.85, shade=0.1, rib=0.0)
    return f


def poppy_petals(rng):
    return _mix(rgb(196, 22, 16), rgb(236, 52, 28), rng.random())


def poppy_face(cv, rng, c, r, hb=2.0):
    """A field poppy looked into: four crumpled scarlet petals, two over two, a black blotch at the foot of each, the
    green capsule in a ring of dark stamens."""
    a0 = rng.uniform(0, math.pi)
    for i, k in ((0, 1.0), (2, 1.0), (1, 0.9), (3, 0.9)):
        a = a0 + i * math.pi / 2 + rng.normal(0, 0.1)
        leaf2(cv, c, a, r * k, r * 1.5 * k, poppy_petals(rng), peak=1.9, pw=0.45, hamp=0.9, rough=0.6, shade=0.12, rib=0.0, veins=0.06, nv=11, hbase=hb + 0.15 * i)
    for i in range(4):
        dot(cv, c + _dir(a0 + i * math.pi / 2) * r * 0.3, r * 0.17, rgb(26, 14, 20), hamp=0.3, rough=0.6, hbase=hb + 0.8, shade=0.0)
    for _ in range(14):
        dot(cv, c + _dir(rng.uniform(0, 6.28)) * r * rng.uniform(0.14, 0.26), r * 0.05, rgb(40, 30, 44), hamp=0.3, hbase=hb + 1.0, shade=0.0)
    dot(cv, c, r * 0.13, rgb(128, 150, 84), hamp=0.8, rough=0.5, hbase=hb + 1.2, shade=0.1)


def poppy_cup(cv, rng, c, a, r, hb=2.0):
    """A poppy from the side: a bowl of petals on the end of its stalk, opening along a."""
    for da in (-0.95, 0.95, -0.45, 0.45, 0.0):
        leaf2(cv, c, a + da + rng.normal(0, 0.08), r * (1.0 - 0.12 * abs(da)), r * 0.95, poppy_petals(rng) * (0.8 if abs(da) > 0.6 else 1.0), peak=1.9, pw=0.45,
              hamp=0.9, rough=0.6, shade=0.14, rib=0.0, hbase=hb + 0.4 - 0.3 * abs(da))
    dot(cv, c + _dir(a) * r * 0.16, r * 0.15, rgb(30, 16, 22), hamp=0.3, rough=0.6, hbase=hb + 0.8, shade=0.0)


def paint_poppies_side(cv, rng, rect, nflower):
    """Meadow grass to the knee and the poppies standing over it on thin hairy stalks: open flowers, a nodding bud or
    two, a seed head."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    for i in range(70):
        dead = i < 12
        ang = float(np.clip(rng.normal(0, 0.5), -1.2, 1.2))
        ln = rng.uniform(0.3, 0.72) * h * (0.6 if dead else 1.0) / max(math.cos(ang * 0.7), 0.6)
        bp._blade(cv, rng, (cx + rng.normal(0, w * 0.12), by), ang, ln, rng.uniform(4.0, 6.0), rect, _tint(rng, 0.18, 0.1), droop=rng.uniform(0.1, 0.7),
                  nseg=18, cols=STRAW if dead else MEADOW)
    stalk = (rgb(70, 96, 44), rgb(96, 124, 58), rgb(110, 134, 66))
    kinds = ["f"] * nflower + ["b", "s", "b"]
    kinds = [kinds[i] for i in rng.permutation(len(kinds))]
    for i, kind in enumerate(kinds):
        bx = cx + (i + 0.5 - len(kinds) / 2) / len(kinds) * w * 0.34 + rng.normal(0, w * 0.02)
        ang = float(np.clip((bx - cx) / (w * 0.17) * 0.62 + rng.normal(0, 0.08), -0.66, 0.66))
        r = rng.uniform(17, 21)
        ln = rng.uniform(0.6, 0.9) * (h - 12) / max(math.cos(ang * 0.8), 0.7) - (r if kind == "f" else 0)
        p = bp._blade(cv, rng, (bx, by), ang, ln, 2.6, rect, np.ones(3, np.float32), droop=rng.uniform(0.0, 0.2), nseg=22, taper=9.0, cols=stalk)
        for t in np.linspace(0.3, 0.95, 16):  # its bristles
            q, a = _bez(p, t), _heading(p, t)
            for sg in (-1, 1):
                cv.capsule(q, q + _dir(a + sg * 1.5) * 2.6, 0.5, 0.4, stalk[2], stalk[2], hamp=0.3, rough=0.7)
        tip, a = _bez(p, 1.0), _heading(p, 1.0)
        if kind == "f" and _inside(tip, rect, r + 3):
            if rng.random() < 0.45:
                poppy_face(cv, rng, tip, r * 0.92)
            else:
                poppy_cup(cv, rng, tip, float(np.clip(a + rng.normal(0, 0.3), -0.9, 0.9)), r)
        elif kind == "b":  # the bud hangs from a crook in its stalk
            e = tip + _dir(a + 2.2) * 9
            cv.capsule(tip, e, 1.2, 1.2, stalk[1], stalk[1], hamp=0.8, rough=0.6)
            leaf2(cv, e, math.pi + rng.normal(0, 0.2), 15, 8.5, rgb(96, 126, 62), peak=0.8, pw=0.8, hamp=1.4, rough=0.7, rib=0.2, hbase=1.0)
        elif _inside(tip, rect, 9):  # the pepper-pot
            leaf2(cv, tip, a, 12, 8.5, rgb(132, 140, 84), peak=1.4, pw=0.7, hamp=1.6, rough=0.6, rib=0.0, hbase=1.0)
            q = tip + _dir(a) * 11.5
            sd = _dir(a + math.pi / 2) * 5
            cv.capsule(q - sd, q + sd, 1.5, 1.5, rgb(98, 96, 60), rgb(98, 96, 60), hamp=0.8, rough=0.6, hbase=1.6)
    for i in range(22):  # the grass in front of the stalks
        ang = float(np.clip(rng.normal(0, 0.55), -1.2, 1.2))
        bp._blade(cv, rng, (cx + rng.normal(0, w * 0.13), by), ang, rng.uniform(0.25, 0.5) * h, rng.uniform(4.0, 6.0), rect, _tint(rng, 0.18, 0.1),
                  droop=rng.uniform(0.2, 0.8), nseg=16, cols=MEADOW)


def paint_poppies_top(cv, rng, rect):
    """Looked down on: the grass's tips and the poppies' open faces."""
    c = np.array([(rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5])
    R = (rect[2] - rect[0]) * 0.5 - 8
    for _ in range(44):
        a, d = rng.uniform(0, 6.28), math.sqrt(rng.random()) * R * 0.55
        p = c + np.array([math.cos(a), math.sin(a)]) * d
        out = math.atan2(math.cos(a), -math.sin(a)) + rng.normal(0, 0.7)
        ln = rng.uniform(26, 48)
        if _fits(p, out, ln, rect, 6):
            cv.leaf(p, out, ln, rng.uniform(4.0, 5.5), _mix(MEADOW[1], MEADOW[2], rng.random()) * _tint(rng, 0.2, 0.1), hamp=0.8, rough=0.7, rib=0.2)
    kept = []
    for _ in range(400):
        a, d = rng.uniform(0, 6.28), math.sqrt(rng.random()) * R * 0.78
        p, r = c + np.array([math.cos(a), math.sin(a)]) * d, rng.uniform(17, 21)
        if _inside(p, rect, r + 4) and all(np.linalg.norm(p - k) > 40 for k in kept) and len(kept) < 7:
            kept.append(p)
            poppy_face(cv, rng, p, r)


AGARIC = (rgb(150, 14, 10), rgb(206, 30, 16), rgb(232, 74, 22))  # the cap: in shade, red, the orange of its edge
WART = rgb(246, 240, 222)
STEM = (rgb(196, 186, 160), rgb(240, 234, 214))


def _opaque(cv, rect, col, hgt, rough):
    sub = np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]
    cv.rgb[sub], cv.a[sub], cv.hgt[sub], cv.rough[sub] = col, 1.0, hgt, rough


def paint_agaric_cap(cv, rng, rect):
    """A fly agaric's cap from above: scarlet, deepest at the crown, orange and finely lined at the rim, set with white
    warts in rough rings (the rim is at TS_RIM of the cell's half-width; red beyond it to the cell's edge)."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    yy, xx = np.mgrid[0:h, 0:w]
    dx, dy = (xx + 0.5) / w * 2 - 1, (yy + 0.5) / h * 2 - 1
    d, th = np.hypot(dx, dy) / TS_RIM, np.arctan2(dy, dx)
    n = bp.fbm(rng, h, w, 1.8, 2)
    col = _mix(AGARIC[1], AGARIC[0], 0.0) * np.ones((h, w, 3), np.float32)
    col = col + (AGARIC[0] - col) * (smoothstep(0.5, 0.0, d) * 0.45)[..., None]
    col = col + (AGARIC[2] - col) * (smoothstep(0.7, 1.0, d) * 0.75)[..., None]
    lines = 0.5 + 0.5 * np.cos(th * 46)
    col *= (1 - 0.14 * smoothstep(0.82, 1.0, d) * lines + 0.05 * n)[..., None]
    _opaque(cv, rect, col, 0.4 * n - 0.5 * smoothstep(0.82, 1.0, d) * lines, 0.32 + 0.05 * n)
    c = np.array([(rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5])
    R = (rect[2] - rect[0]) * 0.5 * TS_RIM
    for ring, m in ((0.0, 1), (0.2, 6), (0.4, 11), (0.6, 15), (0.78, 19), (0.93, 22)):
        for j in range(m):
            if rng.random() < 0.12:
                continue  # washed off by the rain
            a = 2 * math.pi * (j + rng.uniform(-0.3, 0.3)) / m + ring * 9
            p = c + np.array([math.cos(a), math.sin(a)]) * R * (ring + rng.normal(0, 0.035))
            r = rng.uniform(3.0, 6.0) * (1.1 - 0.5 * ring)
            for _ in range(3):  # a ragged flake
                q = p + rng.normal(0, r * 0.35, 2)
                if _inside(q, rect, r + 1):
                    dot(cv, q, r * rng.uniform(0.55, 0.9), WART * rng.uniform(0.9, 1.0), hamp=1.6, rough=0.9, hbase=1.0, shade=0.12)


def paint_agaric_gills(cv, rng, rect):
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    yy, xx = np.mgrid[0:h, 0:w]
    dx, dy = (xx + 0.5) / w * 2 - 1, (yy + 0.5) / h * 2 - 1
    d, th = np.hypot(dx, dy), np.arctan2(dy, dx)
    g = 0.5 + 0.5 * np.cos(th * 64)
    col = _mix(rgb(176, 164, 136), rgb(240, 232, 208), 0.35 + 0.65 * g[..., None]) * (0.72 + 0.28 * smoothstep(0.1, 0.9, d))[..., None]
    _opaque(cv, rect, col.astype(np.float32), 1.2 * g, 0.8)


def paint_agaric_stem(cv, rng, rect):
    """The stem: white, shaggy below, the torn skirt hanging two thirds of the way up it, rings of warts round the bulb."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    n = bp.fbm(rng, h, w, 1.6, 3, sx=1.0, sy=4.0)
    v = (np.arange(h)[::-1] / h)[:, None] * np.ones((1, w))  # 0 at the foot
    col = _mix(STEM[0], STEM[1], 0.5 + 0.3 * n[..., None]) * (0.86 + 0.14 * smoothstep(0.0, 0.5, v))[..., None]
    skirt = smoothstep(0.6, 0.7, v) * smoothstep(0.74, 0.7, v)
    col = col * (1 - 0.3 * smoothstep(0.52, 0.6, v) * smoothstep(0.62, 0.58, v))[..., None]  # its shadow
    col = col + (rgb(250, 246, 230) - col) * skirt[..., None]
    bulb = smoothstep(0.26, 0.0, v) * (0.5 + 0.5 * np.cos(v * 110))
    col = col * (1 - 0.22 * bulb)[..., None]
    _opaque(cv, rect, col.astype(np.float32), 0.8 * n + 2.0 * skirt + bulb, 0.85)


def _agaric_side(cv, rng, foot, hgt, R, flat, lean):
    """A fly agaric from the side: stem, skirt, cap (`flat`: 0 a round button, 1 spread open)."""
    foot = np.array(foot, float)
    top = foot + np.array([lean, -hgt])
    capb = top + np.array([0.0, R * (0.75 - 0.5 * flat)])  # the cap's lower edge
    cv.capsule(foot, foot + (capb - foot) * 0.2, R * 0.3, R * 0.24, STEM[0], STEM[1] * 0.92, hamp=2.0, rough=0.85, shade=0.25)
    cv.capsule(foot, capb, R * 0.2, R * 0.16, STEM[0], STEM[1], hamp=2.0, rough=0.85, shade=0.3, hbase=0.3)
    sk = foot + (capb - foot) * 0.68
    if flat > 0.3:
        cv.capsule(sk - (R * 0.26, 0), sk + (R * 0.26, 0), 1.6, 1.6, STEM[1], STEM[1], hamp=1.0, rough=0.85, hbase=1.6)
        cv.capsule(capb - (R * 0.86, -1.5), capb + (R * 0.86, 1.5), 2.2, 2.2, rgb(208, 198, 170), rgb(208, 198, 170), hamp=0.6, rough=0.8, hbase=1.0)  # the gills
    rows = 14
    for i in range(rows):  # the cap: a dome built of level slices
        f = i / (rows - 1)
        hw = R * math.sin(math.acos(min(1.0, f))) ** (0.6 + 0.5 * (1 - flat)) if f < 1 else 0.0
        y = capb[1] - f * R * (1.0 - 0.52 * flat)
        c = _mix(AGARIC[2], AGARIC[1], smoothstep(0.0, 0.25, f)) * (0.85 + 0.2 * f)
        cv.capsule((capb[0] - hw + lean * 0.2 * f, y), (capb[0] + hw + lean * 0.2 * f, y), 2.6, 2.6, c * 0.82, c * 1.1, hamp=1.0, rough=0.32, shade=0.0, hbase=2.0 + 2.0 * f)
    for _ in range(int(9 + 0.5 * R)):
        f = rng.uniform(0.08, 0.95)
        hw = R * math.sin(math.acos(f)) ** (0.6 + 0.5 * (1 - flat))
        q = np.array([capb[0] + rng.uniform(-0.9, 0.9) * hw + lean * 0.2 * f, capb[1] - f * R * (1.0 - 0.52 * flat)])
        dot(cv, q, rng.uniform(1.5, 2.8), WART * rng.uniform(0.9, 1.0), hamp=1.2, rough=0.9, hbase=5.0, shade=0.1)


def paint_agarics_side(cv, rng, rect):
    """The troop from the side, for the far twin: one spread open, one half open, a button; a few grass blades and leaves."""
    by, w = rect[3] - 4, rect[2] - rect[0]
    h = rect[3] - rect[1] - 10
    _agaric_side(cv, rng, (rect[0] + w * 0.36, by), h * 0.74, w * 0.25, 1.0, 5.0)
    _agaric_side(cv, rng, (rect[0] + w * 0.76, by), h * 0.5, w * 0.14, 0.45, -3.0)
    _agaric_side(cv, rng, (rect[0] + w * 0.6, by), h * 0.22, w * 0.07, 0.0, 1.0)
    for _ in range(9):
        bx = rect[0] + rng.uniform(0.1, 0.9) * w
        bp._blade(cv, rng, (bx, by), rng.normal(0, 0.6), rng.uniform(0.15, 0.3) * h, 4.0, rect, _tint(rng), cols=STRAW if rng.random() < 0.5 else MEADOW)


def build_meadow_textures():
    rng = np.random.default_rng(7303)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    for rect in MR_SIDE:
        paint_tussock(cv, rng, rect, 150, (MARRAM, MARRAM, MARRAM_Y), 0.16, (3.6, 5.0), 0.5, (0.1, 0.62), 5, marram_spike(cv, rng, rect))
    for rect in DG_SIDE:
        paint_tussock(cv, rng, rect, 105, (DRINN, DRINN, DRINN_G), 0.2, (3.2, 4.4), 0.46, (0.0, 0.34), 6, drinn_plume(cv, rng, rect), foot=0.04)
    paint_poppies_side(cv, rng, PP_SIDE[0], 6)
    paint_poppies_side(cv, rng, PP_SIDE[1], 5)
    paint_poppies_top(cv, rng, PP_TOP)
    paint_agarics_side(cv, rng, TS_SIDE)
    paint_agaric_cap(cv, rng, TS_CAP)
    paint_agaric_gills(cv, rng, TS_GILL)
    paint_agaric_stem(cv, rng, TS_STEM)
    finish_cards(cv, "meadow", 1.0)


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


def build_snowpine(seed, size, tiers, per, whole, far=False):
    """A spruce under snow: a trunk bare to head height; the whole crown on crossed cards at its heart and round
    them tier under tier of boughs, the lowest hanging steeply under their load, the top ones still reaching up.
    The far twin is the stem and three crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, radius = size[1], (size[0] + size[2]) / 4
    cn = lambda p: unit(unit(np.array([p[0], 0.0, p[2]]) + 1e-6) * 0.7 + UP * 0.6)
    lean = rng.normal(0, 0.008, 3) * np.array([1, 0, 1])
    at = lambda y: lean * y + UP * y
    r0 = 0.011 * height + 0.03
    if far:
        tube(mb, [np.zeros(3), at(FLOOR + 1.0)], [r0 * 1.3, r0 * 0.8], 3, SN_BARK, 2.0, ground=True)
    else:
        tube(mb, [np.zeros(3), at(FLOOR + 0.6), at(0.62 * height)], [r0 * 1.45, r0, r0 * 0.5], 4, SN_BARK, 2.0, twist=0.1, ground=True, v0=rng.uniform(0, 1))
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        az = a0 + i * math.pi / 3 + rng.normal(0, 0.08)
        side = np.array([math.cos(az), 0, math.sin(az)]) * 2 * radius * (0.94 if far else 0.9)
        card_strip(mb, rng, [(at(FLOOR), side, 0.0), (at(height), side, 1.0)], whole, cn)
    if far:
        return fit(mb, size)
    for k in range(tiers):
        t = k / (tiers - 1)
        tc = 0.1 + 0.74 * t ** 1.05  # where up the crown the tier's boughs leave the trunk
        R = radius * spruce_profile(max(0.0, tc - 0.08)) * 1.04
        n = max(3, int(round(per * (0.5 + 0.5 * R / radius))))
        az0 = rng.uniform(0, 2 * math.pi)
        for j in range(n):
            az = az0 + 2 * math.pi * (j + rng.uniform(-0.25, 0.25)) / n
            out = np.array([math.cos(az), 0, math.sin(az)])
            yaw = az + rng.normal(0, 0.3)  # (not quite edge on to whoever faces the trunk)
            along = np.array([math.cos(yaw), 0, math.sin(yaw)])
            c = int(np.clip(round(t * 3.4 + rng.normal(0, 0.5)), 0, 3))  # the hanging boughs low down, the lifting ones on top
            rect = SN_SIDES[c]
            ln = R * rng.uniform(0.9, 1.08)
            hd = ln * (rect[3] - rect[1]) / (rect[2] - rect[0]) * rng.uniform(0.95, 1.2)
            foot = at(FLOOR + (height - FLOOR) * tc + rng.uniform(-0.15, 0.15)) - out * 0.02
            top = foot + UP * hd * SN_ATTACH[c]
            tilt = UP * ln * rng.normal(0, 0.05)
            pts = [top - UP * hd, top - UP * hd + along * ln + tilt, top + along * ln + tilt, top]
            uv = [cell_uv(rect, 0, 0), cell_uv(rect, 1, 0), cell_uv(rect, 1, 1), cell_uv(rect, 0, 1)]
            n0 = len(mb.verts)
            bu.quad_out(mb, pts, uv, cn)
            _lift(mb, n0, FLOOR)
    return fit(_crown(mb, FLOOR, height), size)


def build_hawthorn(seed, size, nclump, far=False):
    """A hawthorn the wind has shaped: a twisted trunk leaning downwind (+x), limbs sweeping on the same way, the
    crown a dense flag of leaf: its whole side on a card along the wind, clumps of sprays all over it. The far twin
    is the stem, that card and two across it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    W, H, D = size
    head = np.array([0.2 * W, FLOOR + 0.02, rng.normal(0, 0.04)])  # the trunk's head, where the crown's card has its foot
    C = np.array([head[0] + 0.3 * W, FLOOR + (H - FLOOR) * 0.5, 0.0])  # the crown's middle
    ax = np.array([0.48 * W, (H - FLOOR) * 0.5, D * 0.5])
    cn = lambda p: unit(unit((np.asarray(p) - C) / ax + 1e-6) * 0.75 + UP * 0.5)
    pts = bu.gnarl(rng, bezier(np.zeros(3), np.array([0.02 * W, 0.6 * FLOOR, 0.0]), head, 3), 0.035)
    if far:
        tube(mb, [pts[0], pts[-1]], [0.1, 0.07], 3, HW_BARK, 1.6, ground=True)
    else:
        tube(mb, pts, [0.125, 0.1, 0.085, 0.075], 5, HW_BARK, 1.6, twist=0.9, ground=True, v0=rng.uniform(0, 1))
    wide = np.array([W * 0.97, 0, 0])
    foot = head + wide * (0.5 - HW_FOOT) - UP * 0.02
    n0 = len(mb.verts)
    card_strip(mb, rng, [(foot, wide, 0.0), (foot + UP * (H - FLOOR), wide, 1.0)], HW_WHOLE, cn, mirror=True)
    if far:
        for x, k in ((0.1, 0.8), (0.42, 0.66)):
            c = head + np.array([x * W, (H - FLOOR) * (1 - k) * 0.75, 0.0])
            card_strip(mb, rng, [(c, np.array([0, 0, D * 0.95]), 0.0), (c + UP * (H - FLOOR) * k, np.array([0, 0, D * 0.95]), 1.0)], HW_SPRAYS[0], cn)
        _lift(mb, n0, FLOOR)
        return fit(mb, size)
    for dz in (-1, 0, 1):  # the limbs
        end = C + np.array([rng.uniform(0.0, 0.2) * W, rng.uniform(0.0, 0.25), dz * D * 0.3])
        mid = head + (end - head) * 0.45 + UP * rng.uniform(0.1, 0.25) + np.array([0, 0, dz * 0.12])
        tube(mb, bu.gnarl(rng, bezier(head - UP * 0.06, mid, end, 2), 0.03), [0.062, 0.042, 0.02], 3, HW_BARK, 1.6, twist=0.9)
    for d in sphere_dirs(rng, nclump, -35, 80):
        c = C + d * ax * rng.uniform(0.62, 0.8)
        c[1] += 0.16 * (c[0] - C[0]) / ax[0]  # low to windward, lifting downwind
        s = rng.uniform(0.78, 0.98) * (0.8 + 0.2 * min(W / 3.2, 1.2))
        n0 = len(mb.verts)
        clump(mb, rng, c, unit(d + np.array([0.7, 0.15, 0.0])), s, HW_SPRAYS, cn, cap=True, cross=2)
        _lift(mb, n0, FLOOR)
    return fit(_crown(mb, FLOOR, H), size)


def mound_normal(p):
    return unit(np.array([0.0, 0.8, 0.0]) + unit([p[0], 0.0, p[2]]) * 0.6)


def build_hibiscus(seed, size, kind, ncap, nside):
    """A low rounded bush: its whole side on two crossed cards, `nside` more standing round them and leaning in,
    `ncap` cards of its top laid over the dome like tiles."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    ex, H, ez = size[0] * 0.5, size[1], size[2] * 0.5
    a0 = rng.uniform(0, 6.28)
    side_rect, top_rect = HB_SIDE[kind], HB_TOP[kind]
    for i in range(2):
        az = a0 + i * math.pi / 2 + rng.normal(0, 0.1)
        sd = np.array([math.cos(az), 0, math.sin(az)])
        card_strip(mb, rng, [(np.zeros(3), sd * (ex + ez) * 0.95, 0.0), (UP * H * 0.97, sd * (ex + ez) * 0.95, 1.0)], side_rect, mound_normal)
    for k in range(nside):
        az = a0 + 0.5 + 2 * math.pi * (k + rng.uniform(-0.25, 0.25)) / nside
        out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        h = 0.74 * H * rng.uniform(0.88, 1.06)
        w = h * (side_rect[2] - side_rect[0]) / (side_rect[3] - side_rect[1]) * 0.9
        axis = unit(UP - out * rng.uniform(0.1, 0.35) + rng.normal(0, 0.05, 3))
        b = rng.normal(0, 0.35)
        sd = unit(tang * math.cos(b) + out * math.sin(b))
        r = rng.uniform(0.5, 0.62)
        card(mb, rng, np.array([r * math.cos(az) * ex, 0.0, r * math.sin(az) * ez]), axis, sd, h, w, side_rect, mound_normal)
    for k in range(ncap):
        r = 0.7 * math.sqrt((k + 0.4) / ncap)
        az = a0 + k * 2.39996 + rng.normal(0, 0.15)
        out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        th = math.radians(8 + 60 * r ** 1.4 + rng.normal(0, 5))
        u = out * math.cos(th) - UP * math.sin(th)
        h = 0.62 * (ex + ez) * 0.5 * rng.uniform(0.9, 1.1)
        c = np.array([r * math.cos(az) * ex, H * 0.86 * max(0.0, 1 - r * r) ** 0.5 * rng.uniform(0.92, 1.0), r * math.sin(az) * ez])
        roll = rng.normal(0, 0.15)
        sd = unit(tang * math.cos(roll) + np.cross(u, tang) * math.sin(roll))
        n0 = len(mb.verts)
        card(mb, rng, c - u * h * 0.5, u, sd, h, h, top_rect, mound_normal)
        _lift(mb, n0, 0.12)
    return fit(mb, size)


def build_hibiscus_far(seed, size, kind):
    """The far twin: the bush's side on two crossed cards, a patch of its top laid flat in them."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, math.pi)
    for i in range(2):
        az = a0 + i * math.pi / 2 + rng.normal(0, 0.1)
        sd = np.array([math.cos(az), 0, math.sin(az)])
        card_strip(mb, rng, [(np.zeros(3), sd * size[0], 0.0), (UP * size[1], sd * size[0], 1.0)], HB_SIDE[kind], mound_normal)
    sd, fwd = np.array([math.cos(a0 + 0.6), 0, math.sin(a0 + 0.6)]), np.array([-math.sin(a0 + 0.6), 0, math.cos(a0 + 0.6)])
    d = size[0] * 0.66
    card(mb, rng, UP * size[1] * 0.66 - fwd * d * 0.5, fwd, sd, d, d, HB_TOP[kind], mound_normal)
    return fit(mb, size)


def build_tussock(seed, size, cells, ninner, nouter, spread, lean):
    """A tussock: cards of it crossing at the middle, more leaning out round them (as build_plants.py's dry grass)."""
    return fit(bp.build_drygrass(seed, ninner, nouter, size[1], 0.9 * (size[0] + size[2]) / 2, cells, spread, lean), size)


def build_poppies(seed, size, cells, ninner, nouter, spread, lean, ntop):
    """Poppies in grass: upright cards crossing and leaning out as a tussock's, and `ntop` cards of the flowers' faces
    lying nearly level among their heads, for whoever looks down on them."""
    rng = np.random.default_rng(seed + 1)
    mb = bp.build_drygrass(seed, ninner, nouter, size[1], 0.9 * (size[0] + size[2]) / 2, cells, spread, lean)
    for k in range(ntop):
        az = rng.uniform(0, 6.28)
        fwd, sd = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        tilt = math.radians(rng.uniform(3, 9))
        u = fwd * math.cos(tilt) + UP * math.sin(tilt)
        d = 0.62 * (size[0] + size[2]) / 2
        c = np.array([rng.normal(0, 0.05), size[1] * (0.6 + 0.08 * k), rng.normal(0, 0.05)])
        card(mb, rng, c - u * d * 0.5, u, sd, d, d, PP_TOP, mound_normal)
    return fit(mb, size)


def build_far(seed, size, cells, n=3):
    """The far twin: `n` crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, math.pi)
    for i in range(n):
        az = a0 + i * math.pi / n + rng.normal(0, 0.1)
        sd = np.array([math.cos(az), 0, math.sin(az)])
        card_strip(mb, rng, [(np.zeros(3), sd * size[0], 0.0), (UP * size[1], sd * size[0], 1.0)], cells[i % len(cells)], mound_normal)
    return fit(mb, size)


def _solid(mb, pts, uv, nr):
    """A triangle of a solid, wound to face the way its normals point."""
    if np.dot(np.cross(np.asarray(pts[1]) - pts[0], np.asarray(pts[2]) - pts[0]), np.sum(nr, axis=0)) < 0:
        pts, uv, nr = pts[::-1], uv[::-1], nr[::-1]
    mb.tri([mb.vert(p) for p in pts], uv, nr)


def agaric(mb, rng, foot, hgt, R, flat, sides, lean, gills=True):
    """One fly agaric, solid: a four-sided stem, the cap a dome of two rings (`flat`: 0 a button, 1 spread open) with
    the cap's picture laid over it from above, the gills a shallow cone under it."""
    foot = np.array(foot, float)
    top = foot + UP * hgt + lean
    rise = R * (1.0 - 0.6 * flat)  # the cap's height
    rim = top - UP * rise
    rot = rng.uniform(0, 6.28)
    ring = lambda f, j: rim + UP * rise * math.cos(f * math.pi / 2) ** (0.75 + 0.5 * flat) + np.array(
        [math.cos(rot + 2 * math.pi * j / sides), 0, math.sin(rot + 2 * math.pi * j / sides)]) * R * (f ** (1.0 - 0.25 * flat))
    heart = rim - UP * R * (0.35 + 0.5 * flat)
    cn = lambda p: unit((np.asarray(p) - heart) * np.array([1, 1.3, 1]))
    cuv = lambda f, j: cell_uv(TS_CAP, 0.5 + 0.5 * TS_RIM * f * math.cos(2 * math.pi * j / sides), 0.5 + 0.5 * TS_RIM * f * math.sin(2 * math.pi * j / sides), 3.0)
    f1 = 0.6
    for j in range(sides):
        a, b, c, d = ring(f1, j), ring(f1, j + 1), ring(1.0, j + 1), ring(1.0, j)
        _solid(mb, [top, a, b], [cuv(0, 0), cuv(f1, j), cuv(f1, j + 1)], [UP, cn(a), cn(b)])
        _solid(mb, [a, d, c], [cuv(f1, j), cuv(1, j), cuv(1, j + 1)], [cn(a), cn(d), cn(c)])
        _solid(mb, [a, c, b], [cuv(f1, j), cuv(1, j + 1), cuv(f1, j + 1)], [cn(a), cn(c), cn(b)])
    neck = rim + UP * rise * 0.28 * flat  # where the gills meet the stem
    if gills:
        guv = lambda f, j: cell_uv(TS_GILL, 0.5 + 0.47 * f * math.cos(2 * math.pi * j / sides), 0.5 + 0.47 * f * math.sin(2 * math.pi * j / sides), 2.0)
        for j in range(sides):
            c, d = ring(1.0, j + 1), ring(1.0, j)
            gn = lambda p: unit(-UP + unit(np.asarray(p) - rim) * 0.35)
            _solid(mb, [neck, d, c], [guv(0.1, j + 0.5), guv(1, j), guv(1, j + 1)], [-UP, gn(d), gn(c)])
    r0 = R * (0.2 + 0.08 * (1 - flat))
    stem = [foot, foot + (neck - foot) * 0.22, neck]
    rad = [r0 * 1.3, r0 * 0.95, r0 * 0.8]
    x0, x1 = TS_STEM[0] + 1.5, TS_STEM[2] - 1.5
    for i in range(2):
        for j in range(4):
            q = []
            for ii, jj in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)):
                ang = rot + math.pi / 2 * jj
                dv = np.array([math.cos(ang), 0, math.sin(ang)])
                v = (TS_STEM[3] - 2 - (TS_STEM[3] - TS_STEM[1] - 4) * (0.0, 0.22, 1.0)[ii]) / SIZE
                q.append((stem[ii] + dv * rad[ii], ((x0 + (x1 - x0) * jj / 4) / SIZE, v), dv))
            _solid(mb, [q[0][0], q[1][0], q[2][0]], [q[0][1], q[1][1], q[2][1]], [q[0][2], q[1][2], q[2][2]])
            _solid(mb, [q[0][0], q[2][0], q[3][0]], [q[0][1], q[2][1], q[3][1]], [q[0][2], q[2][2], q[3][2]])


def build_toadstool(seed, size):
    """A troop of three fly agarics: one spread open, one still domed, a button just through the leaves."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    agaric(mb, rng, (-0.07, 0, 0.02), 0.3, 0.17, 1.0, 7, np.array([0.025, 0, -0.01]))
    agaric(mb, rng, (0.2, 0, -0.1), 0.2, 0.095, 0.4, 6, np.array([-0.015, 0, 0.01]))
    agaric(mb, rng, (0.12, 0, 0.14), 0.085, 0.05, 0.0, 5, np.array([0.004, 0, 0.004]), gills=False)
    return fit(mb, size)


# Extents (x, y, z) of the plain models these replace: the new ones stay within 15% (the spruces a little taller
# and narrower, the hawthorns taller: room for a crown over a rider's head).
OLD_SIZE = {"snowpine_0": (4.43, 5.70, 4.39), "snowpine_1": (3.66, 6.39, 3.78), "snowpine_2": (2.70, 7.60, 2.57),
            "hawthorn_0": (3.09, 2.55, 1.76), "hawthorn_1": (3.46, 2.58, 1.86),
            "hibiscus_0": (1.41, 0.91, 0.96), "hibiscus_1": (1.51, 0.90, 1.13),
            "marram": (1.09, 0.92, 0.86), "dunegrass_0": (0.98, 1.03, 0.95), "dunegrass_1": (1.13, 1.01, 0.92),
            "poppy_0": (0.82, 0.78, 0.70), "poppy_1": (0.72, 0.76, 0.84), "toadstool": (0.59, 0.34, 0.47)}
SIZES = {"snowpine_0": (3.9, 6.3, 3.86), "snowpine_1": (3.4, 7.0, 3.44), "snowpine_2": (2.6, 8.3, 2.56),
         "hawthorn_0": (3.2, 2.92, 1.95), "hawthorn_1": (3.5, 2.95, 2.05),
         "hibiscus_0": (1.41, 0.95, 1.06), "hibiscus_1": (1.5, 0.93, 1.2),
         "marram": (1.05, 0.92, 0.9), "dunegrass_0": (0.98, 1.0, 0.95), "dunegrass_1": (1.1, 0.95, 0.95),
         "poppy_0": (0.82, 0.78, 0.74), "poppy_1": (0.76, 0.76, 0.84), "toadstool": (0.59, 0.31, 0.47)}
FAR = {"snowpine_0": (3.6, 6.2, 3.6), "snowpine_1": (3.15, 6.9, 3.15), "snowpine_2": (2.4, 8.2, 2.4),
       "hawthorn_0": (3.1, 2.9, 1.85), "hawthorn_1": (3.4, 2.93, 1.95),
       "hibiscus_0": (1.3, 0.9, 1.25), "hibiscus_1": (1.38, 0.88, 1.33),
       "marram": (0.92, 0.87, 0.9), "dunegrass_0": (0.88, 0.95, 0.86), "dunegrass_1": (0.96, 0.9, 0.94),
       "poppy_0": (0.72, 0.74, 0.7), "poppy_1": (0.7, 0.72, 0.68), "toadstool": (0.56, 0.3, 0.52)}
TREES = ("snowpine_", "hawthorn_")
S = SIZES
PLANTS = {
    # name: (atlas, builder, triangle limit)
    "snowpine_0": ("snowpine", lambda: build_snowpine(5101, S["snowpine_0"], 8, 9, SN_WHOLE[0]), 144),
    "snowpine_1": ("snowpine", lambda: build_snowpine(5112, S["snowpine_1"], 8, 9, SN_WHOLE[0]), 144),
    "snowpine_2": ("snowpine", lambda: build_snowpine(5123, S["snowpine_2"], 11, 8, SN_WHOLE[1]), 176),
    "hawthorn_0": ("hedge", lambda: build_hawthorn(5201, S["hawthorn_0"], 15), 194),
    "hawthorn_1": ("hedge", lambda: build_hawthorn(5212, S["hawthorn_1"], 16), 194),
    "hibiscus_0": ("hedge", lambda: build_hibiscus(5301, S["hibiscus_0"], 0, 9, 7), 60),
    "hibiscus_1": ("hedge", lambda: build_hibiscus(5312, S["hibiscus_1"], 1, 9, 7), 60),
    "marram": ("meadow", lambda: build_tussock(5401, S["marram"], MR_SIDE, 3, 8, 0.13, (12, 34)), 48),
    "dunegrass_0": ("meadow", lambda: build_tussock(5501, S["dunegrass_0"], DG_SIDE, 3, 6, 0.12, (8, 26)), 39),
    "dunegrass_1": ("meadow", lambda: build_tussock(5512, S["dunegrass_1"], DG_SIDE[::-1], 3, 7, 0.14, (10, 30)), 45),
    "poppy_0": ("meadow", lambda: build_poppies(5601, S["poppy_0"], PP_SIDE, 3, 6, 0.12, (6, 24), 2), 60),
    "poppy_1": ("meadow", lambda: build_poppies(5612, S["poppy_1"], PP_SIDE[::-1], 3, 5, 0.11, (6, 24), 2), 60),
    "toadstool": ("meadow", lambda: build_toadstool(5701, S["toadstool"]), 116),
    "snowpine_0_far": ("snowpine", lambda: build_snowpine(5101, FAR["snowpine_0"], 0, 0, SN_WHOLE[0], far=True), 12),
    "snowpine_1_far": ("snowpine", lambda: build_snowpine(5112, FAR["snowpine_1"], 0, 0, SN_WHOLE[0], far=True), 12),
    "snowpine_2_far": ("snowpine", lambda: build_snowpine(5123, FAR["snowpine_2"], 0, 0, SN_WHOLE[1], far=True), 12),
    "hawthorn_0_far": ("hedge", lambda: build_hawthorn(5201, FAR["hawthorn_0"], 0, far=True), 12),
    "hawthorn_1_far": ("hedge", lambda: build_hawthorn(5212, FAR["hawthorn_1"], 0, far=True), 12),
    "hibiscus_0_far": ("hedge", lambda: build_hibiscus_far(5321, FAR["hibiscus_0"], 0), 6),
    "hibiscus_1_far": ("hedge", lambda: build_hibiscus_far(5322, FAR["hibiscus_1"], 1), 6),
    "marram_far": ("meadow", lambda: build_far(5421, FAR["marram"], MR_SIDE), 6),
    "dunegrass_0_far": ("meadow", lambda: build_far(5521, FAR["dunegrass_0"], DG_SIDE), 6),
    "dunegrass_1_far": ("meadow", lambda: build_far(5522, FAR["dunegrass_1"], DG_SIDE[::-1]), 6),
    "poppy_0_far": ("meadow", lambda: build_far(5621, FAR["poppy_0"], PP_SIDE), 6),
    "poppy_1_far": ("meadow", lambda: build_far(5622, FAR["poppy_1"], PP_SIDE[::-1]), 6),
    "toadstool_far": ("meadow", lambda: build_far(5721, FAR["toadstool"], [TS_SIDE], 2), 4),
}
ATLASES = {"snowpine": build_snowpine_textures, "hedge": build_hedge_textures, "meadow": build_meadow_textures}
# atlas: model prefix: the cells of its leaves, for colours()
LEAVES = {"snowpine": {"snowpine_": SN_SIDES + SN_WHOLE},
          "hedge": {"hawthorn_": HW_SPRAYS + [HW_WHOLE], "hibiscus_0": [HB_SIDE[0], HB_TOP[0]], "hibiscus_1": [HB_SIDE[1], HB_TOP[1]]},
          "meadow": {"marram": MR_SIDE, "dunegrass_": DG_SIDE, "poppy_": PP_SIDE, "toadstool": [TS_SIDE]}}


def check(atlases):
    plants = {n: p for n, p in PLANTS.items() if p[0] in atlases}
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(atlases), plants, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in plants:  # sizes; the trees bare below 1.5 m; a far twin a third of the near model at most, and about its size
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"])
        tris = j["accessors"][pr["indices"]]["count"] // 3
        size = pos.max(0) - pos.min(0)
        far = name.endswith("_far")
        near = name[:-4] if far else name
        want = np.array(FAR[near] if far else SIZES[near])
        low = pos[pos[:, 1] < 1.5]
        reach = float(np.hypot(low[:, 0], low[:, 2]).max())
        bad = []
        if np.abs(size / want - 1).max() > 0.02:
            bad.append("size, not %s" % want.tolist())
        if not far and np.abs(size / np.array(OLD_SIZE[near]) - 1).max() > 0.15:
            bad.append("size %s of the old model's" % (size / np.array(OLD_SIZE[near])).round(2).tolist())
        if near.startswith(TREES) and reach > 0.75:
            bad.append("reaches %.2f m below 1.5 m" % reach)
        if far:
            nj, _ = bu.load_glb(os.path.join(MODEL_DIR, near + ".glb"))
            nt = nj["accessors"][nj["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            ns = np.array(SIZES[near])
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
            if abs(size[1] - ns[1]) > 0.2 * ns[1] or abs(size[0] - ns[0]) > 0.35 * ns[0]:
                bad.append("not the near model's size %s" % ns.tolist())
        print("%-16s %3d triangles %3d vertices  size %s  reach below 1.5 m %.2f%s" % (
            name, tris, len(pos), size.round(2).tolist(), reach, "".join("   FAIL: " + s for s in bad)))
        ok = ok and not bad
    return ok


def colours(atlases):
    """The mean colour (sRGB, averaged in linear light) of each plant's own leaves, for core/meshes.cpp's leafColour."""
    from PIL import Image
    for atlas in atlases:
        alb = np.asarray(Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB"), np.float64) / 255
        mask = np.asarray(Image.open(os.path.join(TEX, atlas + "_mask.png")).convert("L")) >= 128
        lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
        for name, rects in LEAVES[atlas].items():
            px = np.concatenate([lin[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects])
            m = px.mean(0)
            s = np.where(m <= 0.0031308, m * 12.92, 1.055 * m ** (1 / 2.4) - 0.055)
            print('{"%s", 0x%02x%02x%02x},   // cut-out cover %.0f%%' % (name, *(int(round(v * 255)) for v in s),
                                                                     100 * np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in rects])))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
bm.GROUND.update({"snowpine": (0.78, 0.8, 0.84, 1), "hedge": (0.14, 0.17, 0.07, 1), "meadow": (0.42, 0.34, 0.2, 1)})  # snow; moor grass; sandy earth
ROWS = [  # (atlas, the models, the picture's height, the gap between them, the camera's elevation)
    ("snowpine", ["snowpine_0", "snowpine_1", "snowpine_2", "snowpine_0_far", "snowpine_1_far", "snowpine_2_far"], 800, 0.6, 3.0),
    ("hedge", ["hawthorn_0", "hawthorn_1", "hawthorn_0_far", "hawthorn_1_far", "hibiscus_0", "hibiscus_1", "hibiscus_0_far", "hibiscus_1_far"], 600, 0.5, 5.0),
    ("meadow", ["marram", "dunegrass_0", "dunegrass_1", "poppy_0", "poppy_1", "toadstool", "marram_far", "dunegrass_0_far", "dunegrass_1_far", "poppy_0_far",
                "poppy_1_far", "toadstool_far"], 500, 0.35, 9.0),
]


def render_one(name, az=-58, el=None, suffix=""):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = not name.startswith(TREES)
    sc = bm.ground(bu.stage((640, 640) if small else (640, 800)), PLANTS[name][0])
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, az, (20 if small else 7) if el is None else el, fill=0.8 if small else 0.7)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(out, atlases):
    """A row for each atlas beside a 1.8 m figure: the models, then their far twins."""
    from PIL import Image
    rows = []
    for i, (atlas, names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/last_row_%d.png" % i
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
    atlases = [a for a in args if a in ATLASES] or sorted({PLANTS[n][0] for n in names}) or list(ATLASES)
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
                mb = finish_plant(fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget of", limit)
                bp.export_model(name, atlas, mb)
    ok = "check" not in what or check(atlases)
    if "colours" in what:
        colours(atlases)
    if "previews" in what:
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        try:
            for name in PLANTS:
                if sel(name) and not name.endswith("_far") and "lineup" not in args:
                    render_one(name)
            if not names:
                render_lineup(os.path.join(PREV, "last_lineup.png"), atlases)
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
