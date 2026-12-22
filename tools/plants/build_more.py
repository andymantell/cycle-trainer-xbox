# build_more.py - the Cherry blossom valley's cherries in full flower (Prunus x yedoensis, the
# Somei-yoshino, sakura_0..2: pale pink blossom on bare dark boughs, low-forking, wider than tall);
# the Moor's heather (Calluna vulgaris, heather_0/1: clumps of domed, springy bushes knee high, their tops
# a dusky mauve-purple of flower over dark green shoots and wiry brown wood); and Tuscany's and
# Provence's trees: Italian cypress
# (Cupressus sempervirens, cypress_0/1: a tall dark column on a short bare stem), olive (Olea
# europaea, olive_0/1: a stout twisted grey bole, a round silvery grey-green head) and stone pine
# (Pinus pinea, stonepine_0/1: a tall bare orange-plated trunk, limbs fanning into a flat umbrella).
#
# The cherries stand in their hundreds along the valley, the heaviest stage on the Xbox, so they keep
# the triangle count of the plain models they replace (228) and their far twins stay at 26: a short
# bole, five three-sided boughs and some seventy big cards of blossom. The far twins here are built
# directly (not by textured_far.py): a stem and a shell of a few big cards of a whole bough or crown,
# painted for it in the atlas, facing outward.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_more.py              # textures + models + check + previews
#     python3 -I tools/plants/build_more.py textures     # only the three atlases
#     python3 -I tools/plants/build_more.py models       # only the .glb files, far twins too (needs the atlases)
#     python3 -I tools/plants/build_more.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_more.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_more.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_more.py textures models sakura      # an atlas's name narrows everything to it
#     python3 -I tools/plants/build_more.py models previews olive_1     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{sakura_0..2,heather_0,heather_1,cypress_0,cypress_1,olive_0,olive_1,stonepine_0,stonepine_1}.glb
#         and their _far.glb twins
#     game/assets/plants/textures/<atlas>_{albedo.jpg,normal.png,rough.jpg,mask.png}, atlas = sakura, heather, med
#     game/assets/plants/previews/<name>.png, more_lineup.png
#
# Conventions as build_broadleaf.py (whose helpers this imports): Y up, metres, origin at the base, one
# mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:<atlas>", no images embedded,
# baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside
# [0,1]. The models keep about the height and footprint of the plain ones they replace; the trees have
# nothing but the trunk below 1.5 m (core/scenery.cpp's girth() and the trail's clearance go by that).
# Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_broadleaf as bb  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, finish_cards, fit, rgb, unit  # noqa: E402
from build_utah import UP, _blob_points, _dir, _inside, _mix, _twig, bezier, card, clump, finish_plant, gnarl, paint_bark, sphere_dirs, tube  # noqa: E402
from build_broadleaf import Tree, draw_twigs, grow_spray, layered, leaf2  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS

# ----------------------------------------------------------------------------------------------
# atlas layouts (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# "sakura": the bark; four sprays of blossom (the twig's foot at the bottom centre); two whole boughs
# in flower for the far twins.
SK_BARK = (0, 0, 64, 1024)
SK_SPRAYS = [(64, 0, 544, 380), (544, 0, 1024, 380), (64, 380, 544, 760), (544, 380, 1024, 760)]
SK_CLOUDS = [(64, 760, 544, 1024), (544, 760, 1024, 1024)]
# "heather": four bushes from the side, their shoots crowding up out of old wood (two in full flower, two
# half in flower and half green and gone over); two lobed patches of the tops seen from above (the same
# two ways); a leggy old plant, bare and grey; a whole clump from the side for the far twins (both ways).
HT_SIDE = [(0, 0, 512, 290), (512, 0, 1024, 290), (0, 290, 512, 580), (512, 290, 1024, 580)]
HT_TOP = [(0, 580, 360, 1024), (360, 580, 720, 1024)]
HT_DEAD = (720, 580, 1024, 820)
HT_FAR = [(720, 820, 1024, 922), (720, 922, 1024, 1024)]
# "med": the three barks; the cypress's upright plumes and the whole tree (far twin); the olive's leafy
# sprays and a whole bough of them (far twin); the stone pine's needle clumps, its whole crown from
# the side and a part of it from above (far twin).
MD_BARK = {"cypress": (0, 0, 48, 1024), "olive": (48, 0, 104, 1024), "pine": (104, 0, 160, 1024)}
CY_PLUMES = [(160, 0, 360, 448), (360, 0, 560, 448)]
CY_WHOLE = (904, 0, 1024, 640)
OL_SPRAYS = [(560, 0, 904, 320), (560, 320, 904, 640)]
OL_CLOUD = (560, 832, 792, 1024)
SP_CLUMPS = [(160, 448, 560, 736), (160, 736, 560, 1024)]
SP_SIDE = (560, 640, 1024, 832)
SP_TOP = (792, 832, 1024, 1024)


def soften(cv, rect, k):
    cv.hgt[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS] *= k


def dot(cv, p, r, col, hamp=1.0, rough=0.6, hbase=0.0, shade=0.1):
    cv.capsule(p, p, r, r, col, col, hamp=hamp, rough=rough, shade=shade, hbase=hbase)


# ----------------------------------------------------------------------------------------------
# painting: cherry blossom
# ----------------------------------------------------------------------------------------------
def petal_col(rng, shaded):
    if shaded:  # the flowers behind, in the shade of the others: a deeper, bluer pink
        return _mix(rgb(212, 166, 186), rgb(232, 196, 210), rng.random())
    c = _mix(rgb(242, 208, 221), rgb(249, 229, 236), rng.random() ** 0.8)
    return c if rng.random() > 0.12 else rgb(252, 240, 243)  # the odd one almost white in the sun


def blossom(cv, rng, c, r, shaded):
    """One flower face on: five notched petals about a deep pink eye."""
    hb = 0.0 if shaded else 1.0
    col = petal_col(rng, shaded)
    a0 = rng.uniform(0, 2 * math.pi)
    sq = rng.uniform(0.6, 1.0)  # turned a little away
    for i in range(5):
        a = a0 + i * 2 * math.pi / 5 + rng.normal(0, 0.1)
        ln = r * (sq + (1 - sq) * abs(math.sin(a - a0)))
        leaf2(cv, c, a, ln, r * 0.92, col * rng.uniform(0.96, 1.03), peak=1.7, pw=0.5, hamp=0.8, rough=0.62, shade=0.08, rib=0.0, hbase=hb)
    eye = _mix(rgb(196, 96, 128), rgb(222, 140, 164), rng.random()) * (0.85 if shaded else 1.0)
    dot(cv, c, r * 0.27, eye, hamp=0.5, rough=0.5, hbase=hb + 0.5, shade=0.0)


def paint_sakura_spray(cv, rng, rect):
    """A bough's end in full flower: clusters of blossom all along the dark twigs, no leaves yet."""
    segs, nodes = grow_spray(rng, rect, 6, 1.3, 0.86, 13.0, 0.17, (0.32, 0.2), 6.5, margin=10, lump=0.42, turn=(0.5, 1.0), spread=18.0)
    flowers = []
    for q, a, depth, i, f in nodes:
        if depth == 0 and i != -1 and f < 0.14:
            continue  # the foot of the bough is bare
        for _ in range(int(rng.integers(3, 6)) + (4 if i == -1 else 0)):
            c = q + rng.normal(0, 8.0 if i != -1 else 11.0, 2)
            r = rng.uniform(4.8, 6.4)
            if _inside(c, rect, r + 2):
                flowers.append((c, r))
    back, front = layered(rng, flowers, None, 0.42)
    for (c, r), _ in back:
        blossom(cv, rng, c, r, True)
    draw_twigs(cv, rng, segs, rgb(46, 34, 32), rgb(78, 58, 52))
    for (c, r), _ in front:
        if rng.random() < 0.07:  # a bud not open yet: a deeper pink
            dot(cv, c, r * 0.42, rgb(214, 120, 150) * rng.uniform(0.9, 1.1), hbase=1.0)
        else:
            blossom(cv, rng, c, r, False)


def paint_sakura_cloud(cv, rng, rect):
    """A whole limb's blossom at a distance: dark boughs under a billow of pale pink."""
    (cx, cy), blobs, pts = _blob_points(rng, rect, 8, 14, 1.0, 0.3, 0.5, 0.034)
    base = (cx, rect[3] - 3)
    for bx, by, r in blobs[::3]:
        _twig(cv, rng, (cx + rng.normal(0, 30), cy + 20), (bx, by), 4.5, 2.0, rgb(44, 33, 31), rgb(72, 54, 50))
    order = rng.permutation(len(pts))
    for layer in range(3):
        for i in order[:int(len(pts) * (1.0, 0.72, 0.5)[layer])]:
            p = np.array(pts[i]) + rng.normal(0, 3, 2)
            r = rng.uniform(2.6, 3.8) - 0.3 * layer
            if not _inside(p, rect, r + 2):
                continue
            lit = (cy - p[1]) / (rect[3] - rect[1]) + 0.5  # lighter towards the top
            if layer == 0:
                c = _mix(rgb(196, 146, 168), rgb(218, 176, 196), rng.random())
            elif layer == 1:
                c = _mix(rgb(224, 184, 202), rgb(240, 208, 221), np.clip(lit + rng.normal(0, 0.25), 0, 1))
            else:
                c = _mix(rgb(240, 206, 220), rgb(250, 232, 238), np.clip(lit + rng.normal(0, 0.25), 0, 1))
            dot(cv, p, r, c, hamp=1.0, rough=0.62, hbase=0.6 * layer)


def build_sakura_textures():
    rng = np.random.default_rng(9101)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    # cherry bark: dark grey-brown, smooth, banded round the stem with rows of lenticels
    paint_bark(cv, rng, SK_BARK, rgb(30, 23, 22), rgb(64, 49, 46), rgb(104, 86, 80), 0.7, 0, 0.35, warm=rgb(92, 60, 54))
    soften(cv, SK_BARK, 0.6)
    bu.scan_bark(cv, SK_BARK, "sakura_bark", 1.4, 2 * math.pi * 0.19, relief=0.6)  # (photo-scanned, Poly Haven CC0)
    for rect in SK_SPRAYS:
        paint_sakura_spray(cv, rng, rect)
    for rect in SK_CLOUDS:
        paint_sakura_cloud(cv, rng, rect)
    finish_cards(cv, "sakura", 0.9)


# ----------------------------------------------------------------------------------------------
# painting: heather
# ----------------------------------------------------------------------------------------------
# Ling in August, as whoever rides past it sees it (Geograph photos of Dartmoor, the Peak, the Pennines and
# the North York Moors in flower): springy domed bushes knee high, crowded into a carpet, their tops a dusky
# mauve-purple of flower spikes over dark green scale leaves and wiry brown wood; never the whole plant in
# flower, and last year's spikes still on it, rust and grey. Not bubble-gum pink, and (the first try at
# this, dark olive with a haze of flower) not so dark that a low mat of it reads as mud among bright grass.
# Bell heather among it is a deeper crimson-purple, in spots.
LING = dict(wood=(rgb(78, 60, 46), rgb(120, 98, 74)), leaf=(rgb(70, 80, 42), rgb(128, 134, 70)),
            flower=(rgb(138, 90, 144), rgb(168, 116, 168), rgb(194, 152, 192), rgb(156, 98, 144)))
SPENT = dict(wood=(rgb(84, 72, 60), rgb(128, 116, 102)), leaf=(rgb(76, 70, 44), rgb(112, 100, 62)),  # last year's: gone over, rust and grey
             flower=(rgb(100, 72, 54), rgb(132, 98, 70), rgb(154, 124, 96), rgb(122, 96, 88)))
BELL = dict(wood=LING["wood"], leaf=(rgb(42, 56, 32), rgb(74, 90, 48)),  # bell heather (Erica cinerea): fewer, bigger, crimson-purple bells
            flower=(rgb(120, 40, 84), rgb(150, 54, 104), rgb(172, 80, 128), rgb(134, 48, 100)))
HT_DARK = (rgb(60, 60, 38), rgb(96, 86, 60))  # the shade inside the bush
HT_DUSK = (rgb(94, 66, 98), rgb(122, 88, 122))  # ... and under its tops in flower: the flowers behind, in the shade of the others


def heather_shoot(cv, rng, p, ang, ln, rect, k=1.0, s=1.0, bloom=0.42, cols=LING, depth=0):
    """A shoot of ling: wiry wood below, then tiny scale leaves; above `bloom` of its length a spike of
    small bells (a `bloom` over 1: a shoot not in flower, its tip the paler green of this year's growth)."""
    p = np.array(p, float)
    step = 3.2 * s
    n = max(3, int(ln / step))
    a = ang
    fl = cols["flower"]
    for i in range(n):
        f = i / n
        a += rng.normal(0, 0.05)
        q = p + _dir(a) * step
        if not _inside(q, rect, 3):
            return
        woody = f < 0.3 and depth == 0
        fresh = 1.0 + 0.22 * max(0.0, f - 0.6) / 0.4 if bloom > 1 else 1.0
        c0 = (_mix(*cols["wood"], rng.random()) if woody else _mix(*cols["leaf"], rng.random()) * fresh) * k
        cv.capsule(p, q, (1.3 if woody else 0.9) * s, (1.2 if woody else 0.8) * s, c0, c0, hamp=1.0, rough=0.8, shade=0.2, hbase=0.2)
        if f > 0.16 or depth:
            for sg in (-1, 1):
                if f > bloom and rng.random() < 0.92:  # a bell
                    t = rng.random()
                    c = (_mix(fl[0], fl[1], t * 2) if t < 0.5 else _mix(fl[1], fl[2], t * 2 - 1)) if rng.random() > 0.2 else fl[3]
                    if f > 0.93:
                        c = _mix(c, cols["leaf"][1], 0.6)  # the tip still in bud
                    e = q + _dir(a + sg * rng.uniform(0.8, 1.5)) * rng.uniform(1.6, 3.0) * s
                    dot(cv, e, rng.uniform(1.7, 2.5) * s * (1 - 0.3 * max(0.0, f - 0.75) / 0.25), c * k * rng.uniform(0.9, 1.1), hamp=0.9,
                        rough=0.55, hbase=0.5)
                elif rng.random() < 0.8:  # a sprig of scale leaves
                    e = q + _dir(a + sg * rng.uniform(0.5, 0.9)) * rng.uniform(3.0, 5.0) * s
                    c = _mix(*cols["leaf"], rng.random()) * fresh * k
                    cv.capsule(q, e, 0.9 * s, 0.6 * s, c * 0.92, c * 1.06, hamp=0.7, rough=0.6, shade=0.15, hbase=0.3)
        if depth == 0 and 0.25 < f < 0.75 and rng.random() < 0.16:
            heather_shoot(cv, rng, q, a + (1 if rng.random() < 0.5 else -1) * rng.uniform(0.25, 0.5), ln * (1 - f) * rng.uniform(0.6, 0.95), rect,
                          k, s, bloom if bloom > 1 else 0.3, cols, 1)
        p = q


def _lumps(rng, n, lo, hi):
    """A ragged profile over 0..1 (lo..hi): the highest of a few bumps."""
    bumps = [(rng.uniform(0.05, 0.95), rng.uniform(0.07, 0.2), 1.0 if i == 0 else rng.uniform(0.25, 1.0)) for i in range(n)]
    return lambda t: lo + (hi - lo) * max(h * math.exp(-((t - m) / w) ** 2) for m, w, h in bumps)


def _heather_kind(rng, flower, spent, bell):
    """What a shoot in the light is: (its colours, where its flowers start), mostly plain green."""
    r = rng.random()
    if r < spent:
        return SPENT, rng.uniform(0.45, 0.6)
    if r < spent + bell:
        return BELL, rng.uniform(0.6, 0.75)
    if r < spent + bell + flower:
        return LING, rng.uniform(0.3, 0.5)
    return LING, 2.0


def paint_heather_side(cv, rng, rect, n, s=1.0, flower=0.5, spent=0.08, bell=0.0):
    """A bush from the side, the whole width of the cell: a dense dome of shoots crowding up out of old wood,
    its top lumpy, the shade of the bush behind them (dusky mauve under the tops in flower); those in
    flower (`flower` of them at most, in drifts) over the upper half of their length. Lighter towards the
    top, where the sky gets at it."""
    x0, x1, by = rect[0] + 8.0, rect[2] - 8.0, rect[3] - 3.0
    hc = rect[3] - rect[1] - 8
    top, drift = _lumps(rng, 8, 0.55, 1.0), _lumps(rng, 3, 0.35, 1.0)
    height = lambda t: hc * top(t) * max(0.0, 4 * t * (1 - t)) ** 0.42
    for _ in range(int(n * 4.2 / s)):  # the shade inside
        t = rng.uniform(0.04, 0.96)
        f = rng.random() ** 1.1 * 0.8
        q = np.array([_mix(x0, x1, t), by - 5 * s - f * height(t)])
        if _inside(q, rect, 8 * s) and height(t) > 0.2 * hc:
            c = _mix(*HT_DARK, rng.random()) if f < 0.45 or rng.random() > flower * drift(t) else _mix(*HT_DUSK, rng.random())
            dot(cv, q, rng.uniform(4, 7) * s, c, hamp=0.4, rough=0.85)
    shoots = []
    for _ in range(n):
        t = float(np.clip(0.5 + rng.normal(0, 0.3), 0, 1)) if rng.random() < 0.35 else rng.random()
        a = rng.normal(0, 0.2) + (t - 0.5) * 1.5 * (0.4 + abs(t - 0.5))  # leaning out at the ends
        up = rng.uniform(0.0, 0.5) if rng.random() < 0.55 else 0.0  # (many of the tips seen are of stems that start behind the others)
        ht = height(t)
        shoots.append((np.array([_mix(x0, x1, t), by + rng.uniform(-2, 0) - up * ht]), a,
                       ht * (rng.uniform(0.5, 1.0) - up) / max(math.cos(a), 0.7) * 0.95, t, up))
    for k in range(int(n * 0.12)):  # the old wood at the foot
        b, a, ln, _, up = shoots[k]
        if ln > 0.3 * hc and up == 0:
            _twig(cv, rng, b, b + _dir(a + rng.normal(0, 0.25)) * ln * 0.55, 4.0 * s, 1.6 * s, rgb(58, 44, 36), rgb(104, 86, 66), nseg=5, wig=0.08)
    back, front = layered(rng, shoots, None, 0.4)
    for (b, a, ln, t, up), _ in back:
        if ln > 8 * s:
            heather_shoot(cv, rng, b, a, ln * 0.92, rect, 0.74, s, 2.0 if rng.random() > flower * drift(t) else 0.45, depth=1 if up else 0)
    for (b, a, ln, t, up), _ in sorted(front, key=lambda it: it[0][4]):
        if ln > 8 * s:
            cols, bloom = _heather_kind(rng, flower * drift(t), spent, bell)
            heather_shoot(cv, rng, b, a, ln * (0.7 if cols is BELL else 1.0), rect, 0.92 + 0.3 * up, s, bloom, cols, 1 if up else 0)


def _mat_blobs(rng, rect, margin):
    """The outline of a mat looked down on: a middle and a few arms of smaller discs running out of it, lobed."""
    cx, cy = (rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5
    rx, ry = (rect[2] - rect[0]) * 0.5 - margin, (rect[3] - rect[1]) * 0.5 - margin
    r0 = min(rx, ry) * rng.uniform(0.44, 0.52)
    cx, cy = cx + rng.uniform(-0.12, 0.12) * rx, cy + rng.uniform(-0.12, 0.12) * ry
    blobs = [(cx, cy, r0)]
    a0 = rng.uniform(0, 2 * math.pi)
    for i in range(4):
        a, r, d = a0 + i * math.pi / 2 + rng.normal(0, 0.35), r0 * rng.uniform(0.5, 0.82), r0 * 0.85
        for _ in range(int(rng.integers(1, 4))):
            x = float(np.clip(cx + math.cos(a) * d, rect[0] + margin + r, rect[2] - margin - r))
            y = float(np.clip(cy + math.sin(a) * d, rect[1] + margin + r, rect[3] - margin - r))
            blobs.append((x, y, r))
            d, r, a = d + r * rng.uniform(0.9, 1.3), r * rng.uniform(0.6, 0.85), a + rng.normal(0, 0.3)
    return (cx, cy), blobs


def paint_heather_top(cv, rng, rect, flower=0.5, spent=0.06, bell=0.0):
    """A mat looked down on: a lobed patch with gaps in it, the shoots pointing every way, foreshortened, the
    dark of the bush between; in flower in drifts over part of it; leggy and grey at the rim."""
    (cx, cy), blobs = _mat_blobs(rng, rect, 10)
    R = min(rect[2] - rect[0], rect[3] - rect[1]) * 0.5
    gaps = [(b[0] + rng.normal(0, 0.5) * b[2], b[1] + rng.normal(0, 0.5) * b[2], rng.uniform(8, 15)) for b in blobs[1:int(rng.integers(2, 4))]]
    drifts = [(cx + rng.normal(0, 0.6) * R, cy + rng.normal(0, 0.6) * R, R * rng.uniform(0.35, 0.7)) for _ in range(3)]
    depth = lambda p: max(1 - math.hypot(p[0] - bx, p[1] - by) / r for bx, by, r in blobs)  # > 0 inside, 0 at the rim
    gap = lambda p: any(math.hypot(p[0] - gx, p[1] - gy) < r for gx, gy, r in gaps)
    pts = []
    while len(pts) < 5600:
        p = np.array([rng.uniform(rect[0] + 8, rect[2] - 8), rng.uniform(rect[1] + 8, rect[3] - 8)])
        d = depth(p)
        if d > 0 and not gap(p):
            pts.append((p, d))
    for p, d in pts[:3600]:  # the shade under the shoots
        if d > 0.06:
            dot(cv, p, rng.uniform(4, 7), _mix(*(HT_DUSK if rng.random() < flower * 0.6 else HT_DARK), rng.random()), hamp=0.4, rough=0.85)
    for p, d in pts[3600:3640]:  # old stems reaching out of the rim
        if d < 0.3:
            a = math.atan2(p[0] - cx, -(p[1] - cy)) + rng.normal(0, 0.5)
            e = p + _dir(a) * rng.uniform(18, 40)
            if _inside(e, rect, 5):
                _twig(cv, rng, p, e, 3.0, 1.4, rgb(72, 58, 46), rgb(128, 114, 96), nseg=4, wig=0.1)
    shoots = pts[3640:]
    for j, (p, d) in enumerate(shoots):
        out = math.atan2(p[0] - cx, -(p[1] - cy))
        rim = d < 0.22
        a = out + rng.normal(0, 0.45 if rim else 1.6)
        ln = rng.uniform(22, 38) if rim else rng.uniform(12, 26)
        if j < len(shoots) * 0.4:
            heather_shoot(cv, rng, p, a, ln, rect, 0.74, 1.0, 2.0 if rng.random() > flower else 0.3, LING, 1)
            continue
        near = 0.45 + 0.55 * max(math.exp(-((p[0] - dx) ** 2 + (p[1] - dy) ** 2) / (r * r)) for dx, dy, r in drifts)
        cols, bloom = _heather_kind(rng, flower * near, spent * (2.5 if rim else 1.0), bell)
        heather_shoot(cv, rng, p, a, ln, rect, 1.0, 1.0, bloom - 0.3 if bloom < 1 else bloom, cols, 1)


def paint_heather_dead(cv, rng, rect):
    """A leggy old plant at the mat's edge: bare grey-brown stems splayed low and wide, a few shoots, most gone over, at their ends."""
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    hw, hc = (rect[2] - rect[0]) * 0.5 - 8, rect[3] - rect[1] - 10
    for k in range(9):
        a = (k - 4) * 0.27 + rng.normal(0, 0.1)
        ln = min(hc / max(math.cos(a), 0.2), hw / max(abs(math.sin(a)), 0.2)) * rng.uniform(0.55, 0.88)
        b = foot + np.array([rng.normal(0, 6), 0.0])
        grey = rng.random()
        e = _twig(cv, rng, b, b + _dir(a) * ln, 6.5, 2.6, _mix(rgb(70, 54, 42), rgb(108, 98, 84), grey), _mix(rgb(104, 86, 66), rgb(142, 130, 112), grey),
                  nseg=7, wig=0.07)
        for _ in range(int(rng.integers(1, 4))):  # side twigs, bare
            f = rng.uniform(0.35, 0.9)
            q = b + _dir(a) * ln * f
            _twig(cv, rng, q, q + _dir(a + (1 if rng.random() < 0.5 else -1) * rng.uniform(0.5, 1.1)) * ln * rng.uniform(0.15, 0.3), 3.0, 1.5,
                  rgb(96, 82, 66), rgb(138, 126, 108), nseg=3, wig=0.1)
        if rng.random() < 0.75:
            for _ in range(int(rng.integers(2, 6))):
                cols, bloom = (SPENT, 0.4) if rng.random() < 0.6 else (LING, 2.0)
                heather_shoot(cv, rng, e + rng.normal(0, 3, 2), a * 0.5 + rng.normal(0, 0.5), rng.uniform(26, 56), rect, 1.0, 1.0, bloom, cols, 1)


def build_heather_textures():
    rng = np.random.default_rng(9202)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    for i, rect in enumerate(HT_SIDE):  # two in full flower, two half in flower and half green and gone over
        paint_heather_side(cv, rng, rect, 250, 1.0, *((0.95, 0.05, 0.03) if i < 2 else (0.5, 0.12, 0.03)))
    paint_heather_top(cv, rng, HT_TOP[0], 0.95, 0.05, 0.03)
    paint_heather_top(cv, rng, HT_TOP[1], 0.5, 0.12, 0.03)
    paint_heather_dead(cv, rng, HT_DEAD)
    paint_heather_side(cv, rng, HT_FAR[0], 520, 0.42, 0.95, 0.05)
    paint_heather_side(cv, rng, HT_FAR[1], 520, 0.42, 0.5, 0.12)
    finish_cards(cv, "heather", 1.0)


# ----------------------------------------------------------------------------------------------
# painting: cypress, olive, stone pine
# ----------------------------------------------------------------------------------------------
def cypress_profile(t):
    """Half the column's width (of its greatest) at fraction t up its foliage: soon full, long so, a point at the top."""
    return (0.5 + 0.5 * min(1.0, t / 0.2)) * max(0.0, 1 - t ** 2.6) ** 0.7


def paint_cypress(cv, rng, rect, s=1.0, stem=0.0):
    """Cypress foliage, dense and upright: cord-like scale-leaved sprays all climbing, near black inside.
    With `stem` the whole tree: that fraction of the cell's height bare trunk under the column."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    hw, hc = (rect[2] - rect[0]) * 0.5 - 5, rect[3] - rect[1] - 8
    y0, hf = by - stem * hc, hc * (1 - stem)
    _twig(cv, rng, (cx, by), (cx, y0 - hf * 0.12), (9.0 if stem else 6.0) * max(s, 0.7), 4.0 * s, rgb(84, 70, 58), rgb(124, 106, 88), wig=0.01)
    pts = []
    while len(pts) < int(hw * hf * 0.03 / (s * s)):
        t, xn = rng.random(), rng.uniform(-1, 1)
        if abs(xn) <= cypress_profile(t):
            pts.append((cx + xn * hw, y0 - t * hf, xn / max(cypress_profile(t), 0.3)))
    dark, mid, light, sun = rgb(20, 36, 24), rgb(42, 66, 40), rgb(70, 96, 54), rgb(98, 120, 66)
    order = rng.permutation(len(pts))
    for layer in range(3):
        for i in order[:int(len(pts) * (1.0, 0.75, 0.45)[layer])]:
            x, y, xn = pts[i]
            p = np.array([x, y]) + rng.normal(0, 2, 2)
            a = float(np.clip(xn * 0.4 + rng.normal(0, 0.25), -0.8, 0.8))
            lit = float(np.clip(0.5 + 0.35 * xn + rng.normal(0, 0.22), 0, 1))  # the light from one side
            if layer == 0:
                c, r, ln, nside = _mix(dark, mid, 0.1 + 0.5 * abs(xn)) * rng.uniform(0.9, 1.1), 3.4 * s, rng.uniform(18, 28) * s, 3
            elif layer == 1:
                c, r, ln, nside = _mix(dark, mid, 0.4 + 0.6 * lit) * rng.uniform(0.9, 1.1), 1.8 * s, rng.uniform(16, 25) * s, 4
            else:
                c, r, ln, nside = _mix(mid, sun if rng.random() < 0.2 else light, lit) * rng.uniform(0.92, 1.08), 1.4 * s, rng.uniform(14, 22) * s, 5
            r = max(r, 0.9)
            d = _dir(a)
            tip = p + d * ln
            if not (_inside(tip, rect, 3) and _inside(p, rect, 3)):
                continue
            cv.capsule(p, tip, r, r * 0.8, c * 0.92, c, hamp=0.6 + 0.5 * layer, rough=0.62, shade=0.16, hbase=0.5 * layer)
            for k in range(nside):
                f = (k + 1) / (nside + 1)
                q = p + d * ln * f
                e = q + _dir(a + (1 if k % 2 else -1) * rng.uniform(0.35, 0.65)) * ln * rng.uniform(0.3, 0.5) * (1.1 - 0.5 * f)
                if _inside(e, rect, 3):
                    cv.capsule(q, e, r * 0.9, r * 0.75, c * 0.95, c * 1.04, hamp=0.6 + 0.5 * layer, rough=0.62, shade=0.16, hbase=0.5 * layer)
    if s >= 1.0:
        for _ in range(int(rng.integers(3, 7))):  # a few round cones, grey-brown
            x, y, _ = pts[int(rng.integers(len(pts)))]
            if _inside((x, y), rect, 8):
                dot(cv, (x, y), 3.2, rgb(120, 108, 88) * rng.uniform(0.85, 1.1), hamp=2.0, rough=0.7, hbase=1.2, shade=0.25)


def olive_col(rng, shaded):
    if rng.random() < 0.3:  # a leaf turned over: silver beneath
        c = _mix(rgb(150, 160, 138), rgb(192, 198, 176), rng.random())
    else:
        c = _mix(rgb(66, 84, 58), rgb(118, 132, 94), rng.random())
    return c * (0.68 if shaded else 1.0) * rng.uniform(0.93, 1.07)


def paint_olive_spray(cv, rng, rect):
    """Olive twigs: narrow leathery leaves in opposite pairs, grey-green above and silvery under."""
    segs, nodes = grow_spray(rng, rect, 6, 1.2, 0.82, 10.0, 0.13, (0.34, 0.22), 4.5, margin=12, lump=0.3, turn=(0.45, 0.9), spread=14.0)
    leaves = []
    for q, a, depth, i, f in nodes:
        if i == -1:
            for da in (-0.5, 0.0, 0.5):
                leaves.append((q, a + da + rng.normal(0, 0.15), rng.uniform(17, 24)))
        elif f > 0.12 or depth:
            for sg in (-1, 1):
                leaves.append((q, a + sg * rng.uniform(0.45, 0.95), rng.uniform(16, 25)))
    back, front = layered(rng, leaves, None, 0.42)

    def draw(items):
        for (q, a, ln), shaded in items:
            if bb._fits(q, a, ln, rect, 4):
                leaf2(cv, q, a, ln, ln * 0.21, olive_col(rng, shaded), peak=0.9, pw=0.8, hamp=0.9, rough=rng.uniform(0.4, 0.55), shade=0.16,
                      rib=0.3, hbase=0.0 if shaded else 1.0)
    draw(back)
    draw_twigs(cv, rng, segs, rgb(96, 90, 80), rgb(136, 130, 116))
    draw(front)
    for _ in range(int(rng.integers(4, 10))):  # the odd olive, green going purple
        q = nodes[int(rng.integers(len(nodes)))][0] + rng.normal(0, 5, 2)
        if _inside(q, rect, 8):
            dot(cv, q, rng.uniform(2.6, 3.4), _mix(rgb(96, 112, 60), rgb(70, 52, 78), rng.random()), hamp=2.0, rough=0.35, hbase=1.4)


def paint_olive_cloud(cv, rng, rect):
    """A whole bough of olive at a distance: a loose mass of small leaves, silver flickering through the grey-green."""
    (cx, cy), blobs, pts = _blob_points(rng, rect, 7, 12, 1.0, 0.28, 0.46, 0.05)
    for bx, by, r in blobs[::3]:
        _twig(cv, rng, (cx, rect[3] - 3), (bx, by), 4.0, 1.6, rgb(84, 78, 70), rgb(120, 114, 102))
    order = rng.permutation(len(pts))
    for layer in range(2):
        for i in order[:int(len(pts) * (1.0, 0.6)[layer])]:
            p = np.array(pts[i]) + rng.normal(0, 2.5, 2)
            a = math.atan2(p[0] - cx, -(p[1] - rect[3])) + rng.normal(0, 0.8)
            ln = rng.uniform(8, 12)
            if bb._fits(p, a, ln, rect, 3):
                cv.leaf(p, a, ln, 2.8, olive_col(rng, layer == 0), hamp=0.8, rough=0.5)


def needle_brush(cv, rng, p, a, n, ln, rect, k=1.0, r=1.0, spread=0.8):
    """The end of a stone pine's shoot: long paired needles standing out all round it."""
    dark, mid, light = rgb(30, 52, 28), rgb(62, 94, 42), rgb(102, 132, 62)
    d = _dir(a)
    for j in range(n):
        q = p - d * ln * 0.55 * rng.random()
        na = a + float(np.clip(rng.normal(0, spread), -1.9, 1.9))
        e = q + _dir(na) * ln * rng.uniform(0.7, 1.05)
        if not (_inside(e, rect, 2) and _inside(q, rect, 2)):
            continue
        t = rng.random() ** 1.2
        c = (_mix(dark, mid, t * 2) if t < 0.5 else _mix(mid, light, t * 2 - 1)) * k * rng.uniform(0.92, 1.08)
        cv.capsule(q, e, r, r * 0.55, c * 0.9, c * 1.08, hamp=0.9, rough=rng.uniform(0.45, 0.58), shade=0.14, hbase=0.4 + 0.6 * (k > 0.9))


def paint_pine_clump(cv, rng, rect):
    """A stone pine's bough end from the side: stout upswept shoots, each a brush of long needles, a rounded mass."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    hw, hc = (rect[2] - rect[0]) * 0.5 - 40, rect[3] - rect[1] - 44
    shoots = []
    for i in range(34):
        a = rng.uniform(-1.3, 1.3)
        reach = 1.0 / math.hypot(math.sin(a) / hw, math.cos(a) / hc)  # to the edge of the half ellipse the cell holds
        shoots.append((a, reach * (rng.uniform(0.3, 1.0) if i > 12 else rng.uniform(0.85, 1.0))))
    back, front = layered(rng, shoots, None, 0.4)
    for items, k in ((back, 0.66), (front, 1.0)):
        for (a, ln), _ in items:
            tip = np.array([cx + rng.normal(0, 5), by]) + _dir(a) * ln
            if not _inside(tip, rect, 4):
                continue
            _twig(cv, rng, (cx, by), tip, 5.0, 2.4, rgb(86, 64, 48) * k, rgb(128, 98, 70) * k, nseg=5, wig=0.05)
            needle_brush(cv, rng, tip, a * 0.7 + rng.normal(0, 0.2), 46, rng.uniform(32, 44), rect, k)
            if k == 1.0 and rng.random() < 0.5:
                dot(cv, tip, 2.4, rgb(150, 124, 86), hamp=1.5, rough=0.7, hbase=1.6)  # next year's bud


def paint_pine_side(cv, rng, rect):
    """The whole umbrella from the side (far twin): limbs fanning up from the trunk's top under a flat-bottomed dome of needles."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    hw, hc = (rect[2] - rect[0]) * 0.5 - 12, rect[3] - rect[1] - 14
    top = lambda xn: hc * (0.3 + 0.7 * max(0.0, 1 - abs(xn) ** 2.2) ** 0.6)
    bot = lambda xn: hc * (0.1 + 0.32 * abs(xn) ** 1.5)
    for xn in np.linspace(-0.85, 0.85, 9):
        _twig(cv, rng, (cx + rng.normal(0, 3), by), (cx + xn * hw, by - bot(xn) - hc * 0.18), 7.0, 2.5, rgb(104, 70, 50), rgb(150, 104, 72), nseg=5,
              wig=0.04)
    pts = []
    while len(pts) < 1500:
        xn, y = rng.uniform(-1, 1), rng.uniform(0, hc)
        if bot(xn) < y < top(xn):
            pts.append((xn, y, (y - bot(xn)) / max(top(xn) - bot(xn), 1)))
    pts.sort(key=lambda t: t[2] + rng.normal(0, 0.25))  # the lit top of the dome over its shaded underside
    for xn, y, f in pts:
        p = np.array([cx + xn * hw, by - y])
        needle_brush(cv, rng, p, xn * 0.6 + rng.normal(0, 0.3), 9, rng.uniform(9, 13), rect, 0.7 + 0.3 * f + rng.normal(0, 0.06), r=0.9, spread=1.0)


def paint_pine_top(cv, rng, rect):
    """A piece of the crown looked down on (far twin): rounded billows of needle brushes."""
    (cx, cy), blobs, pts = _blob_points(rng, rect, 7, 11, 1.0, 0.26, 0.44, 0.02)
    order = rng.permutation(len(pts))
    for j, i in enumerate(order):
        p = np.array(pts[i])
        needle_brush(cv, rng, p, rng.uniform(-3.1, 3.1), 9, rng.uniform(9, 13), rect, 0.6 + 0.4 * j / len(order), r=0.9, spread=1.2)


def build_med_textures():
    rng = np.random.default_rng(9303)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    # cypress: thin grey-brown bark in long stringy strips
    paint_bark(cv, rng, MD_BARK["cypress"], rgb(58, 48, 40), rgb(112, 98, 84), rgb(150, 138, 122), 14.0, 0, 0.45, warm=rgb(124, 96, 72))
    # olive: grey, knotted and fissured, the grain winding round the bole
    paint_bark(cv, rng, MD_BARK["olive"], rgb(50, 46, 42), rgb(110, 106, 98), rgb(158, 154, 144), 6.0, 1, 0.55, warm=rgb(128, 118, 96), plates=0.3)
    # stone pine: big orange-brown plates, deep dark furrows between
    paint_bark(cv, rng, MD_BARK["pine"], rgb(44, 32, 27), rgb(150, 98, 66), rgb(196, 142, 102), 5.0, 0, 0.75, warm=rgb(172, 112, 80), plates=0.8)
    # (Photo-scanned, Poly Haven CC0: the stone pine's red-brown plates, the cypress's stringy bark.)
    bu.scan_bark(cv, MD_BARK["pine"], "pine_bark", 1.8, 2 * math.pi * 0.25)
    bu.scan_bark(cv, MD_BARK["cypress"], "japanese_cedar_bark", 1.6, 2 * math.pi * 0.17)
    for rect in CY_PLUMES:
        paint_cypress(cv, rng, rect)
    paint_cypress(cv, rng, CY_WHOLE, s=0.5, stem=0.18)
    for rect in OL_SPRAYS:
        paint_olive_spray(cv, rng, rect)
    paint_olive_cloud(cv, rng, OL_CLOUD)
    for rect in SP_CLUMPS:
        paint_pine_clump(cv, rng, rect)
    paint_pine_side(cv, rng, SP_SIDE)
    paint_pine_top(cv, rng, SP_TOP)
    finish_cards(cv, "med", 1.0)


# ----------------------------------------------------------------------------------------------
# geometry: lean trees
# ----------------------------------------------------------------------------------------------
class Lean(Tree):
    """A tree counted out triangle by triangle: a bole to its fork, a few boughs from there into a
    crown that may be wider one way than the other (`radius` = (x, z)), and `spots` places for its
    foliage: some along the boughs, the rest spread evenly through the crown's shell."""

    def __init__(self, sp):
        self.rx, self.rz = sp["radius"]
        super().__init__(dict(sp, radius=max(sp["radius"])))
        ext = np.array([self.rx, (self.H - self.cb) * 0.5, self.rz])
        heart = np.array([0.0, self.cb + (self.H - self.cb) * sp.get("heart", 0.35), 0.0]) + self.lean * self.H * 0.5
        self.heart, self.ext = heart, ext
        self.cn = lambda p: unit(unit((np.asarray(p) - heart) / ext * ext.max()) * 0.8 + UP * 0.45)

    def env(self, y, phi):
        k = self.rx * self.rz / math.hypot(self.rz * math.cos(phi), self.rx * math.sin(phi)) / self.R
        return super().env(y, phi) * k

    def at(self, y):
        return self.lean * y, 0.0

    def trunk(self):
        sp, rng = self.sp, self.rng
        fork = sp["fork"] * self.H
        n = sp.get("tsegs", 2)
        ys = [0.0] + [fork * (0.22 + 0.78 * i / (n - 1)) for i in range(n)] if n > 1 else [0.0, fork]
        drift = unit(np.array([rng.normal(), 0, rng.normal()])) * sp.get("bow", 0.0)
        pts, radii = [], []
        for i, y in enumerate(ys):
            f = y / fork
            p = np.array([0.0, y, 0.0]) + self.lean * y + drift * math.sin(math.pi * f) * fork
            if 0 < i < len(ys) - 1:
                p = p + rng.normal(0, sp["kink"], 3) * np.array([1, 0, 1])
            pts.append(p)
            radii.append(sp["trunk_r"] * (sp.get("flare", 1.5) if i == 0 else 1.08 - (1.08 - sp.get("ttop", 0.8)) * f))
        if self.far:
            pts, radii = [pts[0], pts[-1]], [radii[0], radii[-1]]
        tube(self.mb, pts, radii, 3 if self.far else sp.get("tsides", 5), sp["bark"], sp.get("vper", 1.6), twist=sp.get("twist", 0.2),
             ground=True, v0=rng.uniform(0, 1))
        self.top, self.rtop = pts[-1], radii[-1]

    def limbs(self):
        sp, rng, H = self.sp, self.rng, self.H
        n, segs = sp["limbs"], sp.get("lsegs", 2)
        phi0 = rng.uniform(0, 2 * math.pi)
        for k in range(n):
            u = (k + rng.uniform(0.2, 0.8)) / n
            phi = phi0 + k * (2 * math.pi / n if sp.get("even") else 2.39996) + rng.normal(0, 0.2)
            out = np.array([math.cos(phi), 0.0, math.sin(phi)])
            yt = self.cb + (H - self.cb) * _mix(sp["reach_t"][0], sp["reach_t"][1], u)
            rt = max(self.env(yt, phi) * rng.uniform(*sp.get("reach_r", (0.6, 0.85))), 0.15)
            pe = self.lean * yt + np.array([0.0, yt, 0.0]) + out * rt
            p0 = self.top + out * self.rtop * 0.4 - UP * self.rtop * rng.uniform(0.0, 1.0)
            corner = np.array([p0[0] + 0.3 * (pe[0] - p0[0]), pe[1] + sp.get("over", 0.0) * rt, p0[2] + 0.3 * (pe[2] - p0[2])])
            path = gnarl(rng, bezier(p0, _mix((p0 + pe) * 0.5, corner, sp["arch"]), pe, segs), sp["kink"])
            r0 = self.rtop * rng.uniform(*sp.get("limb_r", (0.5, 0.66)))
            rad = [max(r0 * (1 - 0.8 * i / segs), 0.014) for i in range(segs + 1)]
            v0 = rng.uniform(0, 1)
            if not self.far:
                tube(self.mb, path, rad, sp.get("lsides", 3), sp["bark"], sp.get("vper", 1.6), twist=sp.get("twist", 0.2), v0=v0)
            ln = sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:]))
            at = lambda f: (_mix(path[min(int(f * segs), segs - 1)], path[min(int(f * segs), segs - 1) + 1], f * segs - min(int(f * segs), segs - 1)),
                            unit(path[min(int(f * segs), segs - 1) + 1] - path[min(int(f * segs), segs - 1)]))
            for f in sp["leaf_t"]:
                self.spots.append((*at(f), f))
            for _ in range(sp.get("twigs", 0)):  # a side bough
                f = rng.uniform(0.3, 0.75)
                q, tan = at(f)
                a = (1 if rng.random() < 0.5 else -1) * rng.uniform(0.6, 1.2)
                d = unit(np.array([tan[0] * math.cos(a) - tan[2] * math.sin(a), tan[1] * 0.5 + sp.get("twig_up", 0.2),
                                   tan[0] * math.sin(a) + tan[2] * math.cos(a)]) + out * 0.25)
                e = q + d * ln * rng.uniform(0.35, 0.55)
                ax = self.lean * e[1]
                rr, lim = math.hypot(e[0] - ax[0], e[2] - ax[2]), self.env(e[1], math.atan2(e[2] - ax[2], e[0] - ax[0])) * 0.9
                if rr > lim > 0.05:
                    e = np.array([ax[0] + (e[0] - ax[0]) * lim / rr, e[1], ax[2] + (e[2] - ax[2]) * lim / rr])
                e[1] = min(e[1], H - 0.3)
                v0 = rng.uniform(0, 1)
                if not self.far:
                    tube(self.mb, [q, e], [max(r0 * (1 - 0.8 * f) * 0.7, 0.014), 0.01], 3, sp["bark"], sp.get("vper", 1.6), v0=v0)
                self.spots.append((e, unit(e - q), 1.0))

    def fill(self):
        """More places for foliage, each the candidate farthest from those there are."""
        sp, rng = self.sp, self.rng
        pts = [p for p, _, _ in self.spots]
        for _ in range(sp["spots"] - len(self.spots)):
            best, bd = None, -1.0
            for _ in range(24):
                y = self.cb + (self.H - self.cb) * rng.uniform(*sp.get("fill_t", (0.08, 0.92)))
                phi = rng.uniform(0, 2 * math.pi)
                r = self.env(y, phi) * rng.uniform(*sp.get("fill_r", (0.45, 0.85)))
                p = self.lean * y + np.array([r * math.cos(phi), y, r * math.sin(phi)])
                d = min((float(np.linalg.norm((p - q) / self.ext)) for q in pts), default=9.0)
                if d > bd:
                    best, bd = p, d
            pts.append(best)
            self.spots.append((best, unit((best - self.heart) / self.ext + rng.normal(0, 0.2, 3)), 1.0))

    def foliage(self):
        sp, rng = self.sp, self.rng
        floor, cells = sp.get("floor", 1.55), sp["cells"]
        for p, tan, f in self.spots:
            ax = self.lean * p[1]
            out = np.array([p[0] - ax[0], 0.0, p[2] - ax[2]])
            out = unit(out) if np.linalg.norm(out) > 0.05 else unit(np.array([rng.normal(), 0, rng.normal()]))
            wa, wb, wc, sg = sp["aim"]
            axis = unit(tan * wa + out * wb + UP * wc + rng.normal(0, sg, 3))
            s = rng.uniform(*sp["card"]) * (0.85 if f < 0.7 else 1.0)
            if sp.get("lay") == "tuft":  # needle clumps: crossed cards about an axis and a cap facing out along it
                c = np.array(p, float)
                c[1] = max(c[1], floor + s * 0.62)
                clump(self.mb, rng, c, axis, s, cells, self.cn, cap=True, cross=sp.get("cross", 1))
                continue
            # a spray: one card about the spot, turned any way round its own axis
            base = p - axis * s * sp.get("back", 0.4) + rng.normal(0, 0.06, 3)
            a = rng.uniform(0, math.pi)
            e1 = unit(np.cross(axis, UP if abs(axis[1]) < 0.9 else np.array([1.0, 0, 0])))
            hint = e1 * math.cos(a) + np.cross(axis, e1) * math.sin(a)
            bend = rng.uniform(0.25, 0.6) if rng.random() < sp.get("bent", 0.0) else 0.0
            self.leaf_card(base, axis, hint, s, cells[int(rng.integers(len(cells)))], bend)

    def build(self):
        self.trunk()
        self.limbs()
        self.fill()
        self.foliage()
        return self.mb


def far_shell(sp):
    """A far twin: a three-sided stem up into the crown and `n` big cards of whole boughs standing
    round its shell, each facing outward."""
    rng = np.random.default_rng(sp["seed"] + 1000)
    mb = MeshBuilder()
    H, cb = sp["height"], sp["crown_base"]
    lean = np.array([sp.get("lean", (0, 0))[0], 0.0, sp.get("lean", (0, 0))[1]])
    ext = np.array([sp["radius"][0], (H - cb) * 0.5, sp["radius"][1]])
    heart = np.array([0.0, cb + ext[1] * sp.get("far_heart", 1.0), 0.0]) + lean * H * 0.5
    cn = lambda p: unit(unit((np.asarray(p) - heart) / ext * ext.max()) * 0.8 + UP * 0.45)
    r = sp["trunk_r"]
    stem = [np.zeros(3), heart * np.array([1, sp.get("far_stem", 0.95), 1])]
    tube(mb, stem, [r * 1.3, r * 0.4], 3, sp["bark"], sp.get("vper", 1.6), ground=True)
    for d in sphere_dirs(rng, sp["far_n"], *sp.get("far_el", (-8, 78))):
        rect = sp["far_cells"][int(rng.integers(len(sp["far_cells"])))]
        h = sp["far_card"] * rng.uniform(0.92, 1.08)
        w = h * (rect[2] - rect[0]) / (rect[3] - rect[1])
        nrm = unit(d / ext * ext.max() + rng.normal(0, 0.15, 3))
        u = unit(UP - nrm * np.dot(UP, nrm)) if abs(nrm[1]) < 0.92 else unit(np.array([d[0], 0.0, d[2]]) + 1e-3)
        side = np.cross(nrm, u)
        base = heart + d * ext * sp.get("far_k", 0.5) - u * h * 0.5
        lo = min(base[1], base[1] + u[1] * h) - abs(side[1]) * w * 0.5
        if lo < sp.get("far_floor", 1.6):
            base = base + UP * (sp.get("far_floor", 1.6) - lo)
        card(mb, rng, base, u, side, h, w, rect, cn)
    return mb


def build_cypress(seed, height, radius, stem, tiers, per, far=False):
    """An Italian cypress: a short bare stem, then a column of upright plumes, tier over tier like
    tiles, each facing out and leaning in towards the tip; the whole tree on crossed cards inside
    them, so that no daylight comes through. The far twin is the stem and those crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    cn = lambda p: unit(unit([p[0], 0.0, p[2]]) * 0.85 + UP * 0.4)
    lean = rng.normal(0, 0.012, 3) * np.array([1, 0, 1])
    tube(mb, [np.zeros(3), lean * (stem + 0.6) + UP * (stem + 0.6)], [0.17, 0.085], 3 if far else 5, MD_BARK["cypress"], 1.6, ground=True)
    R = lambda y: radius * cypress_profile(float(np.clip((y - stem) / (height - stem), 0, 1)))
    a0 = rng.uniform(0, math.pi)
    f0 = 0.18 * 0.98  # the whole-tree cell's bare stem: the cards start where its foliage does
    for i in range(3 if far else 2):
        az = a0 + i * math.pi / (3 if far else 2) + rng.normal(0, 0.08)
        side = np.array([math.cos(az), 0, math.sin(az)]) * 2 * radius * (0.9 if far else 0.75)
        card_strip(mb, rng, [(lean * stem + UP * stem, side, f0), (lean * height + UP * height * (1.0 if far else 0.97), side, 1.0)], CY_WHOLE, cn)
    if far:
        return mb
    h = 1.55
    for k in range(tiers):
        y = stem + 0.2 + (height - stem - 0.2 - h * 0.9) * k / (tiers - 1)
        n = max(3, int(round(per * (0.45 + 0.55 * R(y + h * 0.5) / radius))))
        az0 = rng.uniform(0, 2 * math.pi)
        for j in range(n):
            az = az0 + 2 * math.pi * (j + rng.uniform(-0.2, 0.2)) / n
            out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
            rect = CY_PLUMES[int(rng.integers(2))]
            hh = h * rng.uniform(0.9, 1.1)
            yb = y + rng.uniform(-0.15, 0.15)
            rb, rt = R(yb + 0.3) * rng.uniform(0.4, 0.6), R(yb + hh) * rng.uniform(0.45, 0.7)
            base = lean * yb + UP * max(yb, stem + 0.03) + out * rb
            axis = unit(UP * hh + out * (rt - rb))
            b = rng.normal(0, 0.3)
            side = unit(tang * math.cos(b) + out * math.sin(b))
            w = min(hh * (rect[2] - rect[0]) / (rect[3] - rect[1]), 1.5 * R(yb + hh * 0.5) + 0.25)
            card(mb, rng, base, axis, side, hh, w, rect, cn)
    return mb


def stonepine_far(sp):
    """The far twin of a stone pine: the stem, the whole umbrella from the side on three crossed
    cards, a card of its top laid flat in it and four more tilted round the dome."""
    rng = np.random.default_rng(sp["seed"] + 1000)
    mb = MeshBuilder()
    H, cb, (rx, rz) = sp["height"] + 0.5, sp["crown_base"] - 0.9, sp["radius"]
    rx, rz = rx + 0.75, rz + 0.75
    lean = np.array([sp.get("lean", (0, 0))[0], 0.0, sp.get("lean", (0, 0))[1]])
    c = lean * (cb + H) * 0.5
    heart = c + UP * cb
    cn = lambda p: unit(unit((np.asarray(p) - heart) * np.array([1, 2.0, 1])) * 0.7 + UP * 0.6)
    tube(mb, [np.zeros(3), c + UP * (cb + 0.5)], [sp["trunk_r"] * 1.3, sp["trunk_r"] * 0.6], 3, sp["bark"], sp.get("vper", 1.6), ground=True)
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        az = a0 + i * math.pi / 3 + rng.normal(0, 0.08)
        d = np.array([math.cos(az), 0, math.sin(az)])
        side = d * 2 * rx * rz / math.hypot(rz * math.cos(az), rx * math.sin(az))
        card_strip(mb, rng, [(c + UP * cb, side, 0.0), (c + UP * H, side, 1.0)], SP_SIDE, cn)
    mid = c + UP * (cb + (H - cb) * 0.5)
    card(mb, rng, mid - np.array([0, 0, rz * 0.8]), np.array([0.0, 0, 1.0]), np.array([1.0, 0, 0]), rz * 1.6, rx * 1.6, SP_TOP, cn)
    for i in range(4):
        az = a0 + 0.5 + i * math.pi / 2 + rng.normal(0, 0.15)
        out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        u = unit(UP * 0.45 - out)  # up the dome, towards its top
        s = 0.9 * min(rx, rz)
        base = mid + out * np.array([rx, 0, rz]) * 0.78 - UP * (H - cb) * 0.05
        card(mb, rng, base, u, tang, s, s * 1.2, SP_TOP, cn)
    return mb


def olive(seed, height, radius, **kw):
    """An old olive: a short stout bole, twisted and leaning, forking into a few crooked limbs; a round open head."""
    sp = dict(seed=seed, height=height, crown_base=1.55, radius=radius, widest=0.45, skirt=0.7, top=2.2, lump=0.2, trunk_r=0.2, fork=0.5,
              tsegs=3, tsides=6, kink=0.06, bow=0.05, bark=MD_BARK["olive"], cells=OL_SPRAYS, limbs=5, lsegs=3, lsides=3, limb_r=(0.55, 0.7),
              reach_t=(0.15, 0.8), reach_r=(0.5, 0.8), arch=0.3, twigs=1, leaf_t=(0.6, 1.0), spots=112, card=(0.72, 0.98),
              aim=(0.4, 0.5, 0.35, 0.45), lay="clump", floor=1.55, vper=1.2, twist=1.4, flare=1.5, ttop=0.75, back=0.45,
              far_n=10, far_cells=[OL_CLOUD], far_card=1.4, far_k=0.66, far_floor=1.55, far_heart=0.95, far_el=(-25, 80))
    sp.update(kw)
    return sp


def stonepine(seed, height, radius, **kw):
    """A stone pine: a tall bare trunk, its limbs fanning up and out at the top into a broad, shallow, flat-bottomed dome."""
    sp = dict(seed=seed, height=height, crown_base=height * 0.72, radius=radius, widest=0.22, skirt=0.88, top=3.0, lump=0.14, trunk_r=0.25,
              fork=0.6, tsegs=3, tsides=6, kink=0.06, bow=0.012, bark=MD_BARK["pine"], cells=SP_CLUMPS, limbs=7, lsegs=3, lsides=3,
              limb_r=(0.5, 0.66), reach_t=(0.05, 0.5), reach_r=(0.55, 0.9), arch=0.45, twigs=1, twig_up=0.3, leaf_t=(0.7, 1.0), spots=46,
              card=(1.25, 1.65), aim=(0.15, 0.35, 0.8, 0.3), lay="tuft", cross=2, fill_t=(0.3, 0.95), fill_r=(0.2, 0.92), heart=0.0, vper=1.8,
              twist=0.15, flare=1.35, ttop=0.72, far_fn=stonepine_far)
    sp.update(kw)
    return sp


def sakura(seed, height, radius, **kw):
    """A Somei-yoshino: a short dark bole forking low into boughs that spread wide and arch over."""
    sp = dict(seed=seed, height=height, crown_base=2.05, radius=radius, widest=0.38, skirt=0.62, top=2.1, lump=0.16, trunk_r=0.19, fork=0.3,
              tsegs=2, tsides=5, kink=0.07, bark=SK_BARK, cells=SK_SPRAYS, limbs=5, lsegs=2, lsides=3, reach_t=(0.2, 0.75), reach_r=(0.5, 0.72),
              arch=0.25, leaf_t=(0.55, 0.85, 1.0), spots=74, card=(1.75, 2.25), aim=(0.45, 0.55, 0.25, 0.4), lay="clump",
              bent=0.0, floor=2.0, vper=1.4, twist=0.3, flare=1.45, far_n=10, far_cells=SK_CLOUDS, far_card=2.3, far_k=0.62, far_floor=2.0, far_heart=1.0, far_el=(-32, 80), fill_r=(0.55, 0.9))
    sp.update(kw)
    return sp


def heather_normal(p):
    return unit(np.array([0.0, 0.85, 0.0]) + unit([p[0], 0.0, p[2]]) * 0.5)


def heather_lobes(rng):
    """The clump's plan: (x, z, radius, height) of the bush in its middle and of those crowding round it, none the same."""
    lobes = [(0.0, 0.0, 0.62, 0.47)]
    a = rng.uniform(0, 2 * math.pi)
    for i in range(5):
        a += 2 * math.pi / 5 + rng.normal(0, 0.3)
        r, d = rng.uniform(0.32, 0.52), rng.uniform(0.55, 0.92)
        lobes.append((math.cos(a) * d, math.sin(a) * d, r, (0.23 + 0.42 * r) * rng.uniform(0.9, 1.1)))
    return lobes


def build_heather(seed, size, flower, nrim=18, nin=24, ntall=4, ndead=2):
    """A clump of ling: half a dozen domed bushes grown into one another, springy and knee high. Each is a
    card of its tops bent over it as the dome's crown (`flower`: how many of the cards in full flower, the
    rest half green and gone over), three cards of its shoots round the outside as the dome's shoulder,
    their feet out at its edge and their tips leaning in over the crown's rim (so that nothing overhangs, the
    whole of it faces the sky and whoever looks at it, and the crown is not seen edge on), and some of the
    `nin` cards of shoots standing through the crowns, a hand higher; `ntall` taller tufts stand out of the clump and `ndead` leggy bare plants
    lean out of its edge. Built in metres and then fitted to `size`, whose height is that of the tallest
    tuft: the domes are some three quarters of it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    lobes = heather_lobes(rng)
    dome = lambda x, z: max(hl * math.sqrt(max(0.0, 1 - (math.hypot(x - lx, z - lz) / (lr * 1.08)) ** 2)) for lx, lz, lr, hl in lobes)
    aspect = lambda rect: (rect[2] - rect[0]) / (rect[3] - rect[1])
    for k, (lx, lz, lr, hl) in enumerate(lobes):
        rect = HT_TOP[0 if rng.random() < flower else 1]
        d = math.hypot(lx, lz)
        out = np.array([lx, 0, lz]) / d if d > 0 else np.array([math.cos(1.0), 0, math.sin(1.0)])
        tang = np.array([-out[2], 0, out[0]])
        h = (2.0 if k else 2.2) * lr * rng.uniform(0.95, 1.08)
        w = h * aspect(rect)
        if k == 0:  # the middle's: up to a ridge across it and down again
            th = math.radians(rng.uniform(13, 18))
            fall = 2 * th
            c = np.array([lx, hl * 0.86 - math.sin(th) * h * 0.25, lz])
        else:  # a bush at the edge: rising a little out from the middle as far as its own, then down its shoulder
            th = math.radians(rng.uniform(4, 10))
            c = np.array([lx, hl * rng.uniform(0.8, 0.86), lz])
            fall = th + math.asin(min(0.7, 0.6 * c[1] / (0.5 * h)))
        u = out * math.cos(th) + UP * math.sin(th)
        down = unit(np.cross(tang, u) * (1 if np.cross(tang, u)[1] < 0 else -1))
        roll = rng.normal(0, 0.07)
        side = unit(tang * math.cos(roll) + np.cross(u, tang) * math.sin(roll))
        card(mb, rng, c - u * h * 0.5, u, side, h, w, rect, heather_normal, bend=fall, bend_dir=down)
    a0 = rng.uniform(0, 6.28)
    for k in range(nrim + nin + ntall + ndead):
        rim, tall, dead = k < nrim, nrim + nin <= k < nrim + nin + ntall, k >= nrim + nin + ntall
        j = k % len(lobes)
        lx, lz, lr, hl = lobes[j]
        if rim or dead:  # round the outside of the clump: a bush's own outer side, the middle one's between the others
            best = None
            for _ in range(24):
                az = rng.uniform(0, 2 * math.pi) if j == 0 else math.atan2(lz, lx) + (k // len(lobes) % 3 - 1) * 1.15 + rng.normal(0, 0.2)
                r = lr * rng.uniform(0.9, 1.0)
                base = np.array([lx + math.cos(az) * r, 0.0, lz + math.sin(az) * r])
                clear = min(math.hypot(base[0] - x, base[2] - z) / q for x, z, q, _ in lobes if (x, z) != (lx, lz))
                if best is None or clear > best[0]:
                    best = (clear, az, base)
                if clear > 0.95:
                    break
            _, az, base = best
        else:
            az = a0 + k * 2.39996 + rng.normal(0, 0.2)
            r = lr * math.sqrt(rng.uniform(0.0, 0.42))
            base = np.array([lx + math.cos(az) * r, 0.0, lz + math.sin(az) * r])
        out = np.array([math.cos(az), 0, math.sin(az)])
        tang = np.array([-out[2], 0, out[0]])
        if dead:
            rect, h, lean, b = HT_DEAD, rng.uniform(0.3, 0.4), rng.uniform(0.5, 0.8), rng.normal(0, 0.4)
            w = h * aspect(rect)
        else:
            rect = HT_SIDE[int(rng.integers(2)) + (0 if rng.random() < flower else 2)]
            if tall:
                h, lean, b = lobes[0][3] * rng.uniform(1.3, 1.42), rng.uniform(-0.15, 0.15), rng.uniform(0, math.pi)
                w = 0.6 * h * aspect(rect)
            elif rim:  # the shoulder: broadside to whoever looks at the bush from outside, leaning in on it
                lean, b = -rng.uniform(0.3, 0.5), rng.normal(0, 0.2)
                h = hl * rng.uniform(0.86, 0.98) * math.sqrt(1 + lean * lean)
                w = min(h * aspect(rect), 2.3 * lr)
            else:
                h, lean, b = max(dome(base[0], base[2]), 0.7 * hl) * rng.uniform(1.08, 1.24), rng.uniform(-0.1, 0.1), rng.uniform(0, math.pi)
                w = min(h * aspect(rect), 1.9 * lr)
        axis = unit(UP + out * lean + rng.normal(0, 0.05, 3))
        side = unit(tang * math.cos(b) + out * math.sin(b))
        card(mb, rng, base, axis, side, h, w, rect, heather_normal)
    return fit(mb, size)


def build_heather_far(seed, size, flower):
    """The far twin: the mat's edge on two crossed low cards, two patches of its tops sloping from its middle down to its edge either way."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, math.pi)
    for i in range(2):
        az = a0 + i * math.pi / 2 + rng.normal(0, 0.15)
        side = np.array([math.cos(az), 0, math.sin(az)])
        off = np.array([-side[2], 0, side[0]]) * rng.normal(0, 0.12) * size[0]
        card_strip(mb, rng, [(off, side * size[0] * 0.9, 0.0), (off + UP * size[1], side * size[0] * 0.9, 1.0)], HT_FAR[0 if flower else 1], heather_normal)
    for i in range(2):
        az = a0 + 0.7 + i * math.pi + rng.normal(0, 0.3)
        fwd, side = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        d = size[0] * rng.uniform(0.56, 0.64)
        u = unit(fwd * math.sqrt(d * d - (size[1] * 0.68) ** 2) - UP * size[1] * 0.68)  # from the mat's top down to its edge, as a roof's side
        card(mb, rng, UP * size[1] * 0.78 - fwd * size[0] * 0.05, u, side, d, d * 0.82, HT_TOP[i if flower else 1], heather_normal)
    return fit(mb, size)


TREES = {
    # name: (atlas, class, habit, triangle limit, far twin's limit); sizes as the plain models they replace
    "sakura_0": ("sakura", Lean, sakura(501, 5.5, (2.75, 1.65), lean=(0.02, -0.03)), 228, 26),
    "sakura_1": ("sakura", Lean, sakura(512, 6.3, (2.95, 1.6), fork=0.29, lean=(-0.03, 0.02)), 228, 26),
    "sakura_2": ("sakura", Lean, sakura(523, 4.65, (2.45, 1.5), fork=0.33, top=2.4), 228, 26),
    "olive_0": ("med", Lean, olive(701, 2.6, (0.78, 0.72), lean=(0.05, -0.03)), 400, 26),
    "olive_1": ("med", Lean, olive(712, 2.65, (0.78, 0.84), lean=(-0.04, 0.04)), 400, 26),
    "stonepine_0": ("med", Lean, stonepine(801, 8.9, (3.05, 2.1), lean=(0.012, -0.01)), 500, 24),
    "stonepine_1": ("med", Lean, stonepine(812, 7.2, (2.75, 1.9), lean=(-0.015, 0.008)), 500, 24),
}
# Extents (x, y, z) of the plain models these replace: the new ones stay within 15%.
OLD_SIZE = {"sakura_0": (7.0, 6.44, 5.61), "sakura_1": (7.48, 7.3, 5.71), "sakura_2": (6.3, 5.71, 5.41),
            "heather_0": (2.08, 0.61, 1.81), "heather_1": (1.96, 0.65, 2.01),
            "cypress_0": (1.43, 7.7, 1.56), "cypress_1": (1.44, 9.2, 1.48), "olive_0": (2.68, 2.98, 2.29), "olive_1": (2.33, 3.06, 2.45),
            "stonepine_0": (6.95, 9.66, 5.98), "stonepine_1": (6.42, 7.94, 5.67)}
HEATHER_SIZE = {"heather_0": (2.38, 0.7, 2.07), "heather_1": (2.24, 0.74, 2.3)}
SMALL = {
    # name: (atlas, builder, triangle limit); sizes (x, y, z extents) as the plain models they replace
    # (the heather: clumps of domed bushes wider and higher than the plain mounds, as far as the 15% goes; heather_0 in full flower, heather_1 half)
    "heather_0": ("heather", lambda: build_heather(601, HEATHER_SIZE["heather_0"], 0.85), 120),
    "heather_1": ("heather", lambda: build_heather(612, HEATHER_SIZE["heather_1"], 0.4), 120),
    "cypress_0": ("med", lambda: build_cypress(901, 7.7, 0.92, 1.5, 9, 7), 150),
    "cypress_1": ("med", lambda: build_cypress(912, 9.2, 0.8, 1.6, 11, 7), 180),
}
SMALL_FAR = {
    "heather_0_far": ("heather", lambda: build_heather_far(621, (2.38, 0.54, 2.07), True), 8),
    "heather_1_far": ("heather", lambda: build_heather_far(622, (2.24, 0.57, 2.3), False), 8),
    "cypress_0_far": ("med", lambda: build_cypress(901, 7.7, 0.84, 1.5, 0, 0, far=True), 12),
    "cypress_1_far": ("med", lambda: build_cypress(912, 9.2, 0.8, 1.6, 0, 0, far=True), 12),
}
ATLASES = {"sakura": build_sakura_textures, "heather": build_heather_textures, "med": build_med_textures}
LEAVES = {"sakura": {"sakura_": SK_SPRAYS}, "heather": {"heather_": HT_TOP},
          "med": {"cypress_": CY_PLUMES, "olive_": OL_SPRAYS, "stonepine_": SP_CLUMPS}}  # atlas: {model prefix: the cells of its leaves}, for colours()


def plants():
    """name -> (atlas, builder, triangle limit), far twins too (for bu.check() and bu.load_model())."""
    out = {}
    for name, (atlas, cls, sp, limit, far_limit) in TREES.items():
        out[name] = (atlas, (lambda cls=cls, sp=sp: cls(sp).build()), limit)
        out[name + "_far"] = (atlas, (lambda sp=sp: sp.get("far_fn", far_shell)(sp)), far_limit)
    out.update(SMALL)
    out.update(SMALL_FAR)
    return out


def check(PLANTS):
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = sorted({a for a, _, _ in PLANTS.values()}), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:  # sizes; nothing but the stem below 1.5 m; a far twin a third of the near model at most
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"])
        tris = j["accessors"][pr["indices"]]["count"] // 3
        size = pos.max(0) - pos.min(0)
        near = name[:-4] if name.endswith("_far") else name
        ratio = size / np.array(OLD_SIZE[near])
        tol = 0.25 if name.endswith("_far") else 0.15
        low = pos[pos[:, 1] < 1.5]
        reach = float(np.hypot(low[:, 0], low[:, 2]).max())
        bad = []
        if np.abs(ratio - 1).max() > tol:
            bad.append("size %s of the old model's" % ratio.round(2).tolist())
        if near not in ("heather_0", "heather_1") and reach > 0.45:
            bad.append("reaches %.2f m below 1.5 m" % reach)
        if name.endswith("_far"):
            nj, _ = bu.load_glb(os.path.join(MODEL_DIR, near + ".glb"))
            nt = nj["accessors"][nj["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
        print("%-16s size %s (x%s)  reach below 1.5 m %.2f%s" % (name, size.round(2).tolist(), ratio.round(2).tolist(), reach,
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
            print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in s)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
GROUND = {"sakura": (0.16, 0.2, 0.07, 1), "heather": (0.12, 0.1, 0.06, 1), "med": (0.3, 0.24, 0.13, 1)}


def ground(sc, atlas):
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = GROUND[atlas]
    return sc


def render_one(name, PLANTS):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = name.startswith("heather")
    sc = ground(bu.stage((640, 640) if small else (640, 800)), PLANTS[name][0])
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, -58, 24 if small else 7, fill=0.8 if small else 0.66)
    sc.render.filepath = os.path.join(PREV, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_row(names, out, res, gap, el, atlas, lens=85):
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
    sc = ground(bu.stage(res, samples=40), atlas)
    lo, hi = bu.bounds(all_obs)
    bu.aim(sc, [-0.6, -1.0, 0.0], [x + 0.3, 1.0, max(hi[2], 1.9)], -90, el, lens=lens, fill=1.0)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


ROWS = [  # (atlas, the models, the picture's height, the gap between them, the camera's elevation)
    ("sakura", ["sakura_0", "sakura_1", "sakura_2", "sakura_0_far", "sakura_1_far", "sakura_2_far"], 700, 0.6, 4.0),
    ("med", ["cypress_0", "cypress_1", "olive_0", "olive_1", "stonepine_0", "stonepine_1", "cypress_0_far", "cypress_1_far", "olive_0_far",
             "olive_1_far", "stonepine_0_far", "stonepine_1_far"], 760, 0.6, 3.0),
    ("heather", ["heather_0", "heather_1", "heather_0_far", "heather_1_far"], 560, 0.5, 12.0),
]


def render_lineup(out, atlases):
    """A row for each group beside a 1.8 m figure: the models, then their far twins."""
    from PIL import Image
    rows = []
    for i, (atlas, names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/more_row_%d.png" % i
        if atlas in atlases or not os.path.exists(path):
            render_row(names, path, (2400, h), gap, el, atlas)
        rows.append(Image.open(path).convert("RGB"))
    im = Image.new("RGB", (2400, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)
    print("wrote", out)


def main():
    PLANTS = plants()
    args = sys.argv[1:]
    atl = [a for a in args if a in ATLASES] or list(ATLASES)
    names = [a for a in args if a in PLANTS]
    what = {a for a in args if a not in PLANTS and a not in ATLASES and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: (n in names or n[:-4] in names) if names else PLANTS[n][0] in atl
    if "textures" in what:
        for a in atl:
            ATLASES[a]()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name):
                mb = finish_plant(fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget of", limit)
                bp.export_model(name, atlas, mb)
    ok = "check" not in what or check(PLANTS)
    if "colours" in what:
        colours()
    if "previews" in what:
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        try:
            for name in PLANTS:
                if sel(name) and not name.endswith("_far") and "lineup" not in args:
                    render_one(name, PLANTS)
            if not names:
                render_lineup(os.path.join(PREV, "more_lineup.png"), atl)
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
