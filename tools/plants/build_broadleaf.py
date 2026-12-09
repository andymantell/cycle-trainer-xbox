# build_broadleaf.py - the broadleaved trees: the Alpine valleys' sycamore maple (Acer pseudoplatanus,
# tree_0), European beech (Fagus sylvatica, tree_1) and rowan (Sorbus aucuparia, tree_2), and the Autumn
# woods' silver birch (Betula pendula, birch_0/1, its leaves turned) and the Fjords' in summer leaf
# (birch_2/3). Bark tubes for the trunk and limbs,
# alpha-tested cards of leaf sprays for the crown: the leaves themselves are painted in the atlas.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_broadleaf.py              # textures + models + far + check + previews
#     python3 -I tools/plants/build_broadleaf.py textures     # only the two atlases
#     python3 -I tools/plants/build_broadleaf.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_broadleaf.py far          # the _far twins (tools/plants/textured_far.py)
#     python3 -I tools/plants/build_broadleaf.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_broadleaf.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_broadleaf.py models previews tree_1   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{tree_0,tree_1,tree_2,birch_0,birch_1,birch_2,birch_3}.glb and their _far.glb twins
#     game/assets/plants/textures/<atlas>_{albedo.jpg,normal.png,rough.jpg,mask.png}, atlas = broadleaf, birch,
#         birchgreen
#     game/assets/plants/previews/<name>.png, broadleaf_lineup.png
#
# Conventions as build_plants.py / build_utah.py (whose helpers this imports): Y up, metres, origin at
# the base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:<atlas>", no
# images embedded, baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal
# maps, UVs inside [0,1], card normals bent outward and up from the crown's heart. The models keep
# about the height and footprint of the plain ones they replace, with nothing but the trunk below
# 1.5 m (core/scenery.cpp's girth() and the trail's clearance go by that). Fixed seeds: deterministic.
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
from build_plants import Canvas, MeshBuilder, cell_uv, fbm, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, bezier, card, finish_plant, gnarl, paint_bark, tube  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS

# ----------------------------------------------------------------------------------------------
# atlas layouts (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# "broadleaf": a bark strip and two leaf sprays (twig at the bottom centre) for each species.
BL_BARK = {"sycamore": (0, 0, 96, 1024), "beech": (96, 0, 192, 1024), "rowan": (192, 0, 288, 1024)}
BL_CELLS = {"sycamore": [(288, 0, 656, 341), (656, 0, 1024, 341)],
            "beech": [(288, 341, 656, 682), (656, 341, 1024, 682)],
            "rowan": [(288, 682, 656, 1024), (656, 682, 1024, 1024)]}
# "birch" and "birchgreen" (one layout, the same bark): the dark fissured foot of the trunk (white at its top), the white bark, the dark twig bark;
# three hanging sprays (they hang from the cell's bottom edge) and two upright ones.
BIRCH_FOOT = (0, 0, 96, 1024)
BIRCH_WHITE = (96, 0, 192, 1024)
BIRCH_TWIG = (192, 0, 224, 1024)
BIRCH_HANG = [(224, 0, 490, 640), (490, 0, 757, 640), (757, 0, 1024, 640)]
BIRCH_UP = [(224, 640, 624, 1024), (624, 640, 1024, 1024)]


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def leaf2(cv, p, ang, length, width, col, peak=0.75, pw=0.7, hamp=1.0, rough=0.5, shade=0.18, rib=0.12, veins=0.0,
          nv=7, hbase=0.0):
    """Canvas.leaf with a choice of outline (widest at 0.5 ** (1 / peak) of its length; `pw` < 1 fattens it),
    side veins and a height offset. Direction ang: 0 = up, clockwise positive."""
    dx, dy = math.sin(ang), -math.cos(ang)
    tip = (p[0] + dx * length, p[1] + dy * length)
    r = width * 0.6
    win = cv.window(min(p[0], tip[0]) - r, min(p[1], tip[1]) - r, max(p[0], tip[0]) + r, max(p[1], tip[1]) + r)
    if win is None:
        return
    sub, x, y = win
    al = ((x - p[0]) * dx + (y - p[1]) * dy) / length
    ac = (x - p[0]) * dy - (y - p[1]) * dx
    s = np.clip(al, 0, 1)
    hw = width * 0.5 * np.sin(np.pi * s ** peak) ** pw + 0.02 * width
    sd = np.maximum(np.abs(ac) - hw, np.maximum(-al, al - 1) * length)
    cov = np.clip(0.5 - sd * cv.pxs, 0, 1)
    if not cov.any():
        return
    q = np.clip(ac / np.maximum(hw, 1e-9), -1, 1)
    lum = 1 + shade * q + rib * (1 - np.abs(q)) ** 6 - 0.10 * (1 - s)
    if veins:
        lum = lum - veins * smoothstep(0.55, 1.0, np.cos(2 * np.pi * (s * nv - 0.6 * np.abs(q)))) * (np.abs(q) > 0.08)
    cv.put(sub, cov, col * lum[..., None], hbase + hamp * (1 - 0.7 * q * q), rough)


def grow_spray(rng, rect, nmain, fan, reach, step, wig, branch_p, w0, margin=10, lump=0.22, turn=(0.5, 0.95), spread=10.0,
               pull=0.0):
    """A twig system from the cell's bottom centre inside a lumpy outline: returns the twig segments
    (a, b, wa, wb) and the nodes (point, heading, depth, index along its twig or -1 at a tip, fraction)."""
    cx, cy = (rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5
    rx, ry = (rect[2] - rect[0]) * 0.5 - margin, (rect[3] - rect[1]) * 0.5 - margin
    ph = rng.uniform(0, 2 * math.pi, 3)

    def inside(q):
        dx, dy = (q[0] - cx) / rx, (q[1] - cy) / ry
        th = math.atan2(dy, dx)
        rr = 1 - lump * (0.5 + 0.5 * math.sin(3 * th + ph[0])) - 0.5 * lump * (0.5 + 0.5 * math.sin(5 * th + ph[1]))
        return math.hypot(dx, dy) < rr

    segs, nodes = [], []

    def grow(p, a, length, w, depth, side0):
        n = max(2, int(length / step))
        side, entered = side0, depth > 0
        for i in range(n):
            a += rng.normal(0, wig) - pull * a
            q = p + step * _dir(a)
            entered = entered or inside(q)  # (the foot of the spray is on the cell's edge, outside the outline)
            if (entered or i > 0.45 * n) and not inside(q):
                break
            if not _inside(q, rect, 3):
                break
            f = i / n
            segs.append((p, q, max(w * (1 - 0.6 * f), 1.3), max(w * (1 - 0.6 * (i + 1) / n), 1.3)))
            nodes.append((q, a, depth, i, f))
            if depth < len(branch_p) and i >= 2 and rng.random() < branch_p[depth]:
                side = -side
                grow(q.copy(), a + side * rng.uniform(*turn), length * (1 - f) * rng.uniform(0.55, 0.9) + 2 * step,
                     max(w * 0.6, 1.5), depth + 1, side)
            p = q
        nodes.append((p, a, depth, -1, 1.0))

    for k, a in enumerate(np.linspace(-fan, fan, nmain)):
        b = np.array([cx + (k - (nmain - 1) / 2) * spread / max(nmain - 1, 1) + rng.normal(0, 1.5), rect[3] - 3.0])
        grow(b, a + rng.normal(0, 0.08), (rect[3] - rect[1]) * reach * rng.uniform(0.85, 1.05) / max(math.cos(a * 0.8), 0.5), w0, 0,
             1 if rng.random() < 0.5 else -1)
    return segs, nodes


def draw_twigs(cv, rng, segs, ca, cb, hamp=1.2):
    for a, b, wa, wb in segs:
        cv.capsule(a, b, wa * 0.5, wb * 0.5, ca * rng.uniform(0.92, 1.08), cb, hamp=hamp, rough=0.85, shade=0.25, hbase=0.3)


def layered(rng, items, draw, back=0.45):
    """Draw a shuffled share of the leaves dark (the shaded layer behind), then the rest in the light."""
    order = rng.permutation(len(items))
    nb = int(len(items) * back)
    return [(items[i], True) for i in order[:nb]], [(items[i], False) for i in order[nb:]]


def _fits(p, a, ln, rect, m):
    return _inside(p, rect, m) and _inside(p + _dir(a) * ln, rect, m)


# --- sycamore maple: opposite pairs of five-lobed leaves on long red-tinged stalks
def maple_col(rng, shaded):
    dark, mid, light, sun = rgb(40, 64, 28), rgb(66, 98, 38), rgb(98, 130, 52), rgb(136, 150, 60)
    t = rng.random()
    c = _mix(dark, mid, t * 2) if t < 0.5 else _mix(mid, light, t * 2 - 1)
    if rng.random() < 0.05:
        c = sun
    return c * (0.66 if shaded else 1.0) * rng.uniform(0.9, 1.1)


def maple_leaf(cv, rng, p, ang, ln, col, hbase):
    for da, f in ((1.9, 0.52), (-1.9, 0.52), (0.95, 0.86), (-0.95, 0.86), (0.0, 1.0)):
        leaf2(cv, p, ang + da + rng.normal(0, 0.05), ln * f, ln * 0.66 * f ** 0.6, col * rng.uniform(0.95, 1.05), peak=0.85, pw=0.78,
              hamp=1.1, rough=0.6, shade=0.14, rib=0.3, veins=0.07, nv=4, hbase=hbase)


def paint_sycamore(cv, rng, rect):
    segs, nodes = grow_spray(rng, rect, 4, 0.9, 0.72, 16.0, 0.07, (0.2, 0.1), 6.5, margin=30, lump=0.3, turn=(0.6, 0.9))
    leaves = []
    for q, a, depth, i, f in nodes:
        if i == -1:
            for da in (-0.75, 0.0, 0.75):
                leaves.append((q, a + da + rng.normal(0, 0.15), rng.uniform(8, 20), rng.uniform(36, 50)))
        elif i % 2 == 1 and (f > 0.22 or depth):
            for s in (-1, 1):
                leaves.append((q, a + s * rng.uniform(0.75, 1.25), rng.uniform(16, 36), rng.uniform(34, 50)))
    back, front = layered(rng, leaves, None)

    def draw(items):
        for (q, a, stalk, ln), shaded in items:
            b = q + _dir(a) * stalk
            a2 = a + rng.normal(0, 0.3)
            c = b + _dir(a2) * ln * 0.45
            if not (_inside(c, rect, ln * 0.62) and _inside(b, rect, 4)):
                continue
            pc = rgb(150, 84, 62) if rng.random() < 0.6 else rgb(128, 122, 60)
            cv.capsule(q, b, 0.9, 0.8, pc * (0.7 if shaded else 1.0), pc * (0.7 if shaded else 1.0), hamp=0.8, rough=0.6, hbase=0.4)
            maple_leaf(cv, rng, b, a2, ln, maple_col(rng, shaded), 0.0 if shaded else 1.0)
    draw(back)
    draw_twigs(cv, rng, segs, rgb(92, 82, 70), rgb(120, 108, 90))
    draw(front)


# --- beech: flat zigzag sprays, alternate oval leaves in two ranks, glossy
def beech_col(rng, shaded):
    dark, mid, light, fresh = rgb(40, 72, 28), rgb(72, 114, 40), rgb(112, 152, 58), rgb(150, 176, 70)
    t = rng.random()
    c = _mix(dark, mid, t * 2) if t < 0.5 else _mix(mid, light, t * 2 - 1)
    if rng.random() < 0.07:
        c = fresh
    return c * (0.66 if shaded else 1.0) * rng.uniform(0.9, 1.1)


def paint_beech(cv, rng, rect):
    segs, nodes = grow_spray(rng, rect, 5, 1.0, 0.8, 10.0, 0.16, (0.3, 0.2), 4.5, margin=18, turn=(0.5, 0.85))
    leaves = []
    for q, a, depth, i, f in nodes:
        if i == -1:
            leaves.append((q, a + rng.normal(0, 0.15), rng.uniform(26, 34)))
        elif f > 0.12 or depth:
            s = 1 if i % 2 else -1
            leaves.append((q, a + s * rng.uniform(0.7, 1.05), rng.uniform(24, 34)))
            if rng.random() < 0.35:
                leaves.append((q, a - s * rng.uniform(0.7, 1.05), rng.uniform(22, 30)))
    back, front = layered(rng, leaves, None, 0.4)

    def draw(items):
        for (q, a, ln), shaded in items:
            if _fits(q, a, ln, rect, 5):
                leaf2(cv, q, a, ln, ln * 0.62, beech_col(rng, shaded), peak=0.86, pw=0.62, hamp=1.0, rough=rng.uniform(0.32, 0.45),
                      shade=0.2, rib=0.2, veins=0.10, nv=7, hbase=0.0 if shaded else 1.0)
    draw(back)
    draw_twigs(cv, rng, segs, rgb(70, 62, 56), rgb(98, 88, 76))
    draw(front)


# --- rowan: pinnate leaves of toothed leaflets, flat-topped bunches of scarlet berries
def rowan_col(rng, shaded):
    dark, mid, light = rgb(46, 76, 38), rgb(76, 112, 52), rgb(112, 142, 70)
    t = rng.random()
    c = _mix(dark, mid, t * 2) if t < 0.5 else _mix(mid, light, t * 2 - 1)
    if rng.random() < 0.025:
        c = rgb(150, 144, 62)  # an early yellowing leaf
    return c * (0.68 if shaded else 1.0) * rng.uniform(0.9, 1.1)


def rowan_leaf(cv, rng, p, ang, ln, shaded, rect):
    npair = int(rng.integers(5, 8))
    a, q = ang, np.array(p, float)
    pts = [q.copy()]
    for k in range(npair + 1):
        a += rng.normal(0, 0.05)
        q = q + _dir(a) * ln / (npair + 1)
        pts.append(q.copy())
    if not all(_inside(t, rect, 12) for t in pts):
        return
    base = rowan_col(rng, shaded)
    rc = rgb(120, 110, 60) * (0.7 if shaded else 1.0)
    hb = 0.0 if shaded else 1.0
    for k in range(1, npair + 1):
        cv.capsule(pts[k - 1], pts[k], 0.8, 0.7, rc, rc, hamp=0.7, rough=0.6, hbase=hb)
        for s in (-1, 1):
            ll = ln * rng.uniform(0.26, 0.33) * (1.0 - 0.25 * abs(k / npair - 0.45))
            leaf2(cv, pts[k], a + s * rng.uniform(1.0, 1.3), ll, ll * 0.36, base * rng.uniform(0.9, 1.1), peak=0.9, pw=0.5, hamp=0.9,
                  rough=0.55, shade=0.2, rib=0.22, hbase=hb)
    ll = ln * 0.3
    leaf2(cv, pts[-2], a + rng.normal(0, 0.1), ll, ll * 0.38, base, peak=0.9, pw=0.5, hamp=0.9, rough=0.55, shade=0.2, rib=0.22, hbase=hb)


def rowan_berries(cv, rng, p, a, r, rect):
    c = p + _dir(a) * r * 0.9
    if not _inside(c, rect, r + 4):
        return
    for _ in range(int(rng.integers(18, 30))):
        t, d = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()) * r
        b = c + np.array([math.cos(t) * d, math.sin(t) * d * 0.75])
        if rng.random() < 0.3:
            cv.capsule(p, b, 0.6, 0.5, rgb(120, 96, 60), rgb(150, 100, 60), hamp=0.5, rough=0.7, hbase=1.2)
        col = _mix(rgb(196, 44, 24), rgb(232, 96, 30), rng.random()) * rng.uniform(0.85, 1.08)
        br = rng.uniform(2.9, 3.7)
        cv.capsule(b, b, br, br, col, col, hamp=2.2, rough=0.3, shade=0.0, hbase=1.6)
        cv.capsule(b + np.array([-0.9, -1.0]), b + np.array([-0.9, -1.0]), br * 0.3, br * 0.3, col * 1.25 + 0.08, col * 1.25 + 0.08,
                   hamp=0.3, rough=0.2, shade=0.0, hbase=3.6)


def paint_rowan(cv, rng, rect):
    segs, nodes = grow_spray(rng, rect, 5, 0.95, 0.66, 17.0, 0.09, (0.26, 0.12), 5.5, margin=26, turn=(0.5, 0.9))
    leaves, tips = [], []
    for q, a, depth, i, f in nodes:
        if i == -1:
            tips.append((q, a))
            for da in (-0.8, 0.0, 0.8):
                leaves.append((q, a + da + rng.normal(0, 0.2), rng.uniform(54, 72)))
        elif i % 2 == 0 and (f > 0.15 or depth):
            s = 1 if (i // 2) % 2 else -1
            leaves.append((q, a + s * rng.uniform(0.6, 1.1), rng.uniform(54, 74)))
    back, front = layered(rng, leaves, None, 0.4)
    for (q, a, ln), shaded in back:
        rowan_leaf(cv, rng, q, a, ln, True, rect)
    draw_twigs(cv, rng, segs, rgb(84, 72, 64), rgb(116, 100, 86))
    for (q, a, ln), shaded in front:
        rowan_leaf(cv, rng, q, a, ln, False, rect)
    for q, a in tips:
        if rng.random() < 0.6:
            rowan_berries(cv, rng, q, a + rng.normal(0, 0.4), rng.uniform(13, 19), rect)


def build_broadleaf_textures():
    rng = np.random.default_rng(6601)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    # sycamore: grey, flaking in scales that leave pinkish-buff patches
    paint_bark(cv, rng, BL_BARK["sycamore"], rgb(66, 60, 54), rgb(118, 110, 100), rgb(156, 150, 140), 11.0, 0, 0.5,
               warm=rgb(150, 116, 92), plates=0.7)
    # beech: smooth silver-grey, faint bands and paler lichen blotches
    r = BL_BARK["beech"]
    paint_bark(cv, rng, r, rgb(100, 102, 98), rgb(138, 140, 134), rgb(168, 170, 162), 4.0, 0, 0.12, warm=rgb(160, 166, 148))
    cv.hgt[r[1] * SS:r[3] * SS, r[0] * SS:r[2] * SS] *= 0.35
    # rowan: smooth grey-brown with horizontal lenticels
    r = BL_BARK["rowan"]
    paint_bark(cv, rng, r, rgb(70, 62, 56), rgb(112, 102, 92), rgb(146, 138, 126), 2.5, 0, 0.3, warm=rgb(128, 106, 84))
    cv.hgt[r[1] * SS:r[3] * SS, r[0] * SS:r[2] * SS] *= 0.5
    for rect in BL_CELLS["sycamore"]:
        paint_sycamore(cv, rng, rect)
    for rect in BL_CELLS["beech"]:
        paint_beech(cv, rng, rect)
    for rect in BL_CELLS["rowan"]:
        paint_rowan(cv, rng, rect)
    finish_cards(cv, "broadleaf", 1.1)


# --- silver birch: white papery bark with dark lozenges; small rhombic leaves on hair-thin hanging twigs
def birch_col(rng, shaded):
    gold, yellow, pale, green, brown = rgb(198, 140, 28), rgb(226, 180, 40), rgb(238, 206, 78), rgb(150, 158, 52), rgb(150, 98, 40)
    t = rng.random()
    c = _mix(gold, yellow, t * 2) if t < 0.5 else _mix(yellow, pale, t * 2 - 1)
    u = rng.random()
    if u < 0.16:
        c = _mix(green, yellow, rng.random() * 0.6)
    elif u < 0.21:
        c = brown
    return c * (0.7 if shaded else 1.0) * rng.uniform(0.92, 1.08)


def birch_green_col(rng, shaded):
    """Summer: a fresh mid green, yellow-green where the sun comes through, the odd leaf turning early."""
    dark, mid, light, sun = rgb(60, 96, 32), rgb(94, 140, 42), rgb(132, 170, 56), rgb(170, 192, 70)
    t = rng.random()
    c = _mix(dark, mid, t * 2) if t < 0.5 else _mix(mid, light, t * 2 - 1)
    u = rng.random()
    if u < 0.10:
        c = _mix(light, sun, rng.random())
    elif u < 0.115:
        c = rgb(196, 184, 62)
    return c * (0.66 if shaded else 1.0) * rng.uniform(0.92, 1.08)


def paint_birch_spray(cv, rng, rect, hanging, col=birch_col, stalk_col=(rgb(150, 130, 50), rgb(190, 160, 50))):
    if hanging:
        segs, nodes = grow_spray(rng, rect, 5, 0.16, 0.92, 13.0, 0.05, (0.14, 0.08), 2.6, margin=14, lump=0.25, turn=(0.2, 0.45),
                                 spread=120.0, pull=0.05)
    else:
        segs, nodes = grow_spray(rng, rect, 5, 0.95, 0.78, 13.0, 0.08, (0.3, 0.16), 3.2, margin=18, turn=(0.4, 0.8))
    leaves = []
    for q, a, depth, i, f in nodes:
        if i == -1:
            leaves.append((q, a + rng.normal(0, 0.3), a))
        elif (f > 0.1 or depth) and (i % 2 == 0 or rng.random() < 0.35):
            s = 1 if (i // 2) % 2 else -1
            leaves.append((q, a + s * rng.uniform(0.7, 1.3), a))
    back, front = layered(rng, leaves, None, 0.35)

    def draw(items):
        for (q, a, tw), shaded in items:
            stalk = rng.uniform(7, 13)
            b = q + _dir(a) * stalk
            a2 = _mix(a, tw, 0.45 if hanging else 0.15) + rng.normal(0, 0.3)  # the blade dangles the way the twig hangs
            ln = rng.uniform(19, 27)
            if not (_fits(b, a2, ln, rect, 5) and _inside(q, rect, 3)):
                continue
            k = 0.7 if shaded else 1.0
            cv.capsule(q, b, 0.6, 0.5, stalk_col[0] * k, stalk_col[1] * k, hamp=0.5, rough=0.6, hbase=0.3)
            leaf2(cv, b, a2, ln, ln * 0.8, col(rng, shaded), peak=0.55, pw=0.8, hamp=0.9, rough=0.5, shade=0.16, rib=0.22,
                  veins=0.05, nv=5, hbase=0.0 if shaded else 1.0)
    draw(back)
    draw_twigs(cv, rng, segs, rgb(64, 44, 40), rgb(96, 66, 54), hamp=0.9)
    draw(front)


def paint_birch_bark(cv, rng):
    def sub(rect):
        return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]
    # A strip is stretched about five times wider round the trunk than it is tall along it, so the
    # marks are drawn on a canvas of their own in millimetres: 600 round the trunk, 1300 up it.
    r = BIRCH_WHITE
    w, h = (r[2] - r[0]) * SS, (r[3] - r[1]) * SS
    cw, ch = 600.0, 1300.0
    tc = Canvas(w, h, w / cw, h / ch)
    big, fine = fbm(rng, h, w, 2.2, 1, sx=1.0, sy=1.2), fbm(rng, h, w, 1.2, 6, sx=1.0, sy=0.6)
    white, cream, grey = rgb(232, 228, 216), rgb(212, 198, 174), rgb(176, 172, 164)
    col = white + (cream - white) * smoothstep(0.2, 1.6, big)[..., None] + (grey - white) * smoothstep(0.6, 1.8, -big)[..., None]
    tc.rgb[:], tc.a[:] = col * (1 + 0.035 * fine)[..., None], 1.0
    tc.hgt[:] = 0.5 * fine
    tc.rough[:] = np.clip(0.62 + 0.06 * fine, 0, 1)
    dark, soot = rgb(96, 84, 74), rgb(38, 34, 32)
    for _ in range(120):  # lenticels: dark dashes across the trunk
        x, y = rng.uniform(25, cw - 40), rng.uniform(10, ch - 10)
        ln = min(rng.uniform(8, 75), cw - 25 - x)
        t = rng.uniform(1.2, 3.2)
        c = _mix(dark, soot, rng.random() * 0.7)
        tc.capsule((x, y), (x + ln, y + rng.normal(0, 2.0)), t, t * 0.6, c, c, hamp=-0.6, rough=0.8, shade=0.0)
    for _ in range(8):  # the black lozenge and its "moustache" where a branch was shed
        x, y = rng.uniform(110, cw - 110), rng.uniform(70, ch - 70)
        hw, hh = rng.uniform(16, 30), rng.uniform(16, 30)
        for k in range(9):
            f = k / 8
            ww = hw * math.sin(math.pi * (0.08 + 0.84 * f)) ** 0.8
            tc.capsule((x - ww, y + (f - 0.5) * 2 * hh), (x + ww, y + (f - 0.5) * 2 * hh), 4.0, 4.0, soot * rng.uniform(0.9, 1.4), soot,
                       hamp=-1.2, rough=0.9, shade=0.0)
        for sd in (-1, 1):
            p0 = np.array([x + sd * hw * 0.5, y - hh * 0.7])
            reach, drop = rng.uniform(45, 85), rng.uniform(30, 60)
            for k in range(6):
                f0, f1 = k / 6, (k + 1) / 6
                a = p0 + np.array([sd * reach * f0, drop * f0 ** 1.8])
                b = p0 + np.array([sd * reach * f1, drop * f1 ** 1.8])
                tc.capsule(a, b, 5.0 * (1 - f0) + 1.2, 5.0 * (1 - f1) + 1.2, soot, _mix(soot, dark, f1), hamp=-0.8, rough=0.9, shade=0.0)
    cv.rgb[sub(r)], cv.a[sub(r)], cv.hgt[sub(r)], cv.rough[sub(r)] = tc.rgb, 1.0, tc.hgt, tc.rough
    # the foot of the trunk: black and rugged, fissured in tall diamonds, breaking up into the white
    # bark above (that part is the white strip mirrored, so the two meet without a seam)
    f = BIRCH_FOOT
    n1, n2 = fbm(rng, h, w, 2.4, 1.5, sx=1.0, sy=16.0), fbm(rng, h, w, 1.5, 5, sx=1.0, sy=9.0)
    ragged = fbm(rng, h, w, 2.2, 1.5, sx=1.0, sy=12.0)
    ridge = 0.75 * n1 + 0.45 * n2
    rug = rgb(24, 22, 22) + (rgb(92, 86, 80) - rgb(24, 22, 22)) * np.clip(ridge * 0.55 + 0.4, 0, 1)[..., None]
    yy = (np.arange(h) / h)[:, None]  # 0 at the top of the strip
    m = smoothstep(0.42, 0.62, yy + 0.2 * ragged + 0.08 * ridge)
    cv.rgb[sub(f)] = tc.rgb[::-1] * (1 - m[..., None]) + rug * m[..., None]
    cv.a[sub(f)] = 1.0
    cv.hgt[sub(f)] = tc.hgt[::-1] * (1 - m) + 2.4 * ridge * m
    cv.rough[sub(f)] = tc.rough[::-1] * (1 - m) + 0.9 * m
    # twig bark: dark purple-brown, pale lenticel flecks
    t = BIRCH_TWIG
    paint_bark(cv, rng, t, rgb(52, 36, 34), rgb(84, 58, 50), rgb(118, 88, 72), 3.0, 0, 0.2)
    for _ in range(60):
        x, y = rng.uniform(t[0] + 3, t[2] - 8), rng.uniform(t[1] + 3, t[3] - 3)
        cv.capsule((x, y), (x + rng.uniform(2, 5), y), 1.2, 1.2, rgb(168, 150, 128), rgb(168, 150, 128), hamp=0.4, rough=0.8, shade=0.0)


def build_birch_textures(atlas="birch", **leaf):
    rng = np.random.default_rng(7702)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_birch_bark(cv, rng)
    for rect in BIRCH_HANG:
        paint_birch_spray(cv, rng, rect, True, **leaf)
    for rect in BIRCH_UP:
        paint_birch_spray(cv, rng, rect, False, **leaf)
    finish_cards(cv, atlas, 1.1)


def build_birchgreen_textures():
    """The birch's atlas in summer leaf: the same bark (the same seed), green leaves on green stalks."""
    build_birch_textures("birchgreen", col=birch_green_col, stalk_col=(rgb(104, 124, 48), rgb(134, 152, 56)))


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def tube_seg(mb, pts, radii, sides, segs, twist=0.0):
    """A bark tube like build_utah.tube whose segments each name their strip and V span:
    segs[i] = (rect, va, vb), fractions up the strip from its bottom edge. The foot stands at y = 0."""
    pts = [np.array(p, float) for p in pts]
    n, s, e1, rings = len(pts), 0.0, None, []
    for i in range(n):
        t = unit(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)])
        if i:
            s += float(np.linalg.norm(pts[i] - pts[i - 1]))
        if e1 is None:
            e1 = unit(np.array([1.0, 0, 0]) - t * t[0])
        e1 = unit(e1 - t * np.dot(e1, t))
        e2 = np.cross(t, e1)
        ids, nr = [], []
        for j in range(sides):
            a = 2 * math.pi * j / sides + twist * s
            d = e1 * math.cos(a) + e2 * math.sin(a)
            p = pts[i] + d * radii[i]
            if i == 0:
                p[1] = 0.0
            ids.append(mb.vert(p))
            nr.append(d)
        rings.append((ids, nr))
    for i, ((ia, na), (ib, nb)) in enumerate(zip(rings, rings[1:])):
        rect, fa, fb = segs[i]
        x0, y0, x1, y1 = rect[0] + 1.0, rect[1] + 2.0, rect[2] - 1.0, rect[3] - 2.0
        va, vb = (y1 - (y1 - y0) * fa) / SIZE, (y1 - (y1 - y0) * fb) / SIZE
        for j in range(sides):
            k = (j + 1) % sides
            ua, ub = (x0 + (x1 - x0) * j / sides) / SIZE, (x0 + (x1 - x0) * (j + 1) / sides) / SIZE
            mb.tri((ia[j], ia[k], ib[k]), ((ua, va), (ub, va), (ub, vb)), (na[j], na[k], nb[k]))
            mb.tri((ia[j], ib[k], ib[j]), ((ua, va), (ub, vb), (ua, vb)), (na[j], nb[k], nb[j]))


def _smooth_stem(pts, radii, step, below):
    """A Catmull-Rom curve through the stem's rings, a ring every `step` metres or so below height
    `below` (the crown's foot: what shows), only the given rings above it (radii linear). The first
    ring (the foot, on the ground) and the last are kept as they are."""
    P = [np.array(p, float) for p in pts]
    ext = [P[0] * 2 - P[1]] + P + [P[-1] * 2 - P[-2]]
    out, rad = [P[0]], [radii[0]]
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        n = max(1, int(round(float(np.linalg.norm(p2 - p1)) / step))) if p1[1] < below else 1
        for j in range(1, n + 1):
            t = j / n
            q = 0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3)
            out.append(q)
            rad.append(radii[i] + (radii[i + 1] - radii[i]) * t)
    return out, rad


class Tree:
    """The skeleton and crown of one tree. `sp` (see TREES) gives its habit."""

    def __init__(self, sp):
        self.sp = sp
        self.rng = np.random.default_rng(sp["seed"])
        self.mb = MeshBuilder()
        self.H, self.cb, self.R = sp["height"], sp["crown_base"], sp["radius"]
        self.ph = self.rng.uniform(0, 2 * math.pi, 3)
        self.lean = np.array([sp.get("lean", (0, 0))[0], 0.0, sp.get("lean", (0, 0))[1]])
        heart = np.array([0.0, self.cb + (self.H - self.cb) * 0.35, 0.0]) + self.lean * self.H * 0.5
        self.cn = lambda p: unit(unit(np.asarray(p) - heart) * 0.8 + UP * 0.45)
        self.spots = []  # (point, heading) where foliage hangs
        self.far = bool(sp.get("far"))  # the same tree (the same random draws) with only a slim trunk and its cards

    def env(self, y, phi):
        """The crown's radius at height y towards azimuth phi: lumpy, never a ball."""
        sp = self.sp
        t = float(np.clip((y - self.cb) / (self.H - self.cb), 0, 1))
        tw = sp["widest"]
        if t < tw:
            f = sp["skirt"] + (1 - sp["skirt"]) * math.sin(math.pi / 2 * t / tw)
        else:
            f = max(0.0, 1 - ((t - tw) / (1 - tw)) ** sp["top"]) ** 0.5
        lump = 1 + sp["lump"] * math.sin(2 * phi + self.ph[0] + 1.3 * y) + 0.6 * sp["lump"] * math.sin(3 * phi + self.ph[1] - 0.9 * y)
        return self.R * f * lump

    def trunk(self):
        sp, rng, H = self.sp, self.rng, self.H
        top = sp["leader"] * H
        fork = sp.get("fork")
        ys = sorted(set([0.0, 0.07 * H, 0.2 * H] + list(np.linspace(0.36 * H, top, 5))))
        pts, radii = [], []
        wob = rng.normal(0, sp["kink"], (len(ys), 3)) * np.array([1, 0, 1])
        drift = unit(np.array([rng.normal(), 0, rng.normal()])) if fork else np.zeros(3)
        # A wood's trees grow up straight-ish, with long gentle sweeps rather than knees: each
        # ring's random kink is smoothed with its neighbours' (and the foot's held at none), and
        # the stem's drift above the fork eases in (smoothstep) instead of setting off at an angle.
        sm = wob.copy()
        sm[0] = 0
        for i in range(1, len(ys)):
            sm[i] = 0.25 * wob[i - 1] * (i > 1) + 0.5 * wob[i] + 0.25 * wob[min(i + 1, len(ys) - 1)]
        for i, y in enumerate(ys):
            p = np.array([0.0, y, 0.0]) + self.lean * y + sm[i]
            # (A wood's bole holds its girth up to the crown and thins in it: the taper's power is
            # doubled, so halfway up it's still ~85% of its girth, not 60%.)
            r = sp["trunk_r"] * (1.5 if i == 0 else 1.12 if i == 1 else 1.0 - 0.8 * (y / top) ** (2.0 * sp.get("taper", 1.0)))
            if fork and y > fork * H:  # above the fork the stem is one limb among the others
                k = (y - fork * H) / (top - fork * H)
                r = sp["trunk_r"] * (1.0 - 0.8 * fork ** (2.0 * sp.get("taper", 1.0))) * (0.62 - 0.5 * k)
                p = p + drift * 0.22 * self.R * k * k * (3 - 2 * k)
            pts.append(p)
            radii.append(max(r, 0.012))
        # Then a smooth curve through them (Catmull-Rom), a ring every ~30 cm where it shows (below
        # the crown), so the bends are curves, not elbows between straight pipes (the limbs find the
        # stem along it: at()). The distance stand-in keeps the few rings it had.
        self.tpts, self.trad = _smooth_stem(pts, radii, 0.3, self.cb)
        self.trunk_tube(pts if self.far else self.tpts, radii if self.far else self.trad)
        self.spots.append((pts[-1], unit(pts[-1] - pts[-2]), 1.0))
        self.spots.append((pts[-2] * 0.5 + pts[-1] * 0.5, unit(pts[-1] - pts[-2] + rng.normal(0, 0.4, 3)), 1.0))

    def trunk_tube(self, pts, radii):
        if self.far:  # the distance stand-in: a three-sided stem of a few rings, no limbs
            keep = sorted({0, 2, len(pts) // 2 + 1, len(pts) - 1})
            pts, radii = [pts[i] for i in keep], [radii[i] for i in keep]
        tube(self.mb, pts, radii, 3 if self.far else self.sp.get("tsides", 7), self.sp["bark"], self.sp.get("vper", 1.6), twist=self.sp.get("twist", 0.2),
             ground=True, v0=self.rng.uniform(0, 1))

    def at(self, y):
        """The trunk's centre and radius at height y."""
        pts, rad = self.tpts, self.trad
        for i in range(1, len(pts)):
            if y <= pts[i][1] or i == len(pts) - 1:
                f = float(np.clip((y - pts[i - 1][1]) / max(pts[i][1] - pts[i - 1][1], 1e-6), 0, 1))
                return _mix(pts[i - 1], pts[i], f), _mix(rad[i - 1], rad[i], f)

    def limb_bark(self):
        return self.sp["bark"]

    def limbs(self):
        sp, rng, H = self.sp, self.rng, self.H
        n = sp["limbs"]
        phi0 = rng.uniform(0, 2 * math.pi)
        for k in range(n):
            u = (k + rng.uniform(0.2, 0.8)) / n
            ya = _mix(sp["limb_from"][0], sp["limb_from"][1], u) * H
            p0, r_at = self.at(ya)
            phi = phi0 + k * 2.39996 + rng.normal(0, 0.25)
            out = np.array([math.cos(phi), 0.0, math.sin(phi)])
            tt = _mix(sp["reach_t"][0], sp["reach_t"][1], u ** sp.get("gamma", 1.0))
            yt = max(self.cb + (H - self.cb) * tt, ya + sp.get("min_rise", 0.0))
            rt = self.env(yt, phi) * rng.uniform(*sp.get("reach_r", (0.72, 0.9)))
            axis, _ = self.at(yt)
            pe = np.array([axis[0], yt, axis[2]]) + out * max(rt, 0.15)
            corner = np.array([p0[0] + 0.3 * (pe[0] - p0[0]), pe[1] + sp.get("over", 0.0) * rt, p0[2] + 0.3 * (pe[2] - p0[2])])
            ctrl = _mix((p0 + pe) * 0.5, corner, sp["arch"])
            path = gnarl(rng, bezier(p0 + out * r_at * 0.3, ctrl, pe, 3), sp["kink"])
            r0 = max(min(r_at * rng.uniform(0.5, 0.68), sp["trunk_r"] * 0.5), 0.022)
            rad = [r0, r0 * 0.72, r0 * 0.46, 0.012]
            v0 = rng.uniform(0, 1)
            if not self.far:
                tube(self.mb, path, rad, 4 if r0 > 0.075 else 3, self.limb_bark(), sp.get("vper", 1.6), twist=sp.get("twist", 0.2), v0=v0)
            ln = sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:]))
            for f in sp["leaf_t"]:
                i = min(int(f * 3), 2)
                g = f * 3 - i
                self.spots.append((_mix(path[i], path[i + 1], g), unit(path[i + 1] - path[i]), f))
            # side branches
            for _ in range(sp["twigs"]):
                f = rng.uniform(0.3, 0.85)
                i = min(int(f * 3), 2)
                q = _mix(path[i], path[i + 1], f * 3 - i)
                tan = unit(path[i + 1] - path[i])
                a = (1 if rng.random() < 0.5 else -1) * rng.uniform(0.6, 1.2)
                d = np.array([tan[0] * math.cos(a) - tan[2] * math.sin(a), tan[1] * 0.5 + sp.get("twig_up", 0.2), tan[0] * math.sin(a) + tan[2] * math.cos(a)])
                d = unit(d + out * 0.25)
                l2 = ln * rng.uniform(0.3, 0.5)
                e = q + d * l2
                ax, _ = self.at(e[1])
                rr = math.hypot(e[0] - ax[0], e[2] - ax[2])
                lim = self.env(e[1], math.atan2(e[2] - ax[2], e[0] - ax[0])) * 0.95
                if rr > lim > 0.05:
                    e = np.array([ax[0] + (e[0] - ax[0]) * lim / rr, e[1], ax[2] + (e[2] - ax[2]) * lim / rr])
                e[1] = min(e[1], H - 0.25)
                r1 = max(_mix(rad[i], rad[i + 1], f * 3 - i) * 0.6, 0.014)
                mid = (q + e) * 0.5 + rng.normal(0, sp["kink"] * 0.6, 3) + UP * 0.04 * l2
                v0 = rng.uniform(0, 1)
                if not self.far:
                    tube(self.mb, [q, e + (mid - (q + e) * 0.5) * 0.5], [r1, 0.008], 3, self.limb_bark(), sp.get("vper", 1.6), v0=v0)
                self.spots.append(((q + e) * 0.5, unit(e - q), 0.6))
                self.spots.append((e, unit(e - q), 1.0))

    def leaf_card(self, base, axis, hint, s, rect, bend=0.0):
        mb, rng = self.mb, self.rng
        axis = unit(axis)
        side = np.cross(axis, hint)
        if np.linalg.norm(side) < 1e-3:
            side = np.cross(axis, np.array([1.0, 0.0, 0.0]))
        side = unit(side)
        w = s * (rect[2] - rect[0]) / (rect[3] - rect[1])
        nrm = unit(np.cross(side, axis))
        if nrm[1] > 0:
            nrm = -nrm  # a bent card droops
        lo = min(base[1], base[1] + axis[1] * s) - abs(side[1]) * w * 0.5 - (s * 0.5 * math.sin(bend) if bend else 0.0)
        floor = self.sp.get("floor", 1.55)
        if lo < floor:
            base = base + UP * (floor - lo)
        card(mb, rng, base, axis, side, s, w, rect, self.cn, bend, nrm)

    def foliage(self):
        sp, rng = self.sp, self.rng
        cells = sp["cells"]
        for p, tan, f in self.spots:
            ax, _ = self.at(p[1])
            out = np.array([p[0] - ax[0], 0.0, p[2] - ax[2]])
            out = unit(out) if np.linalg.norm(out) > 0.05 else unit(np.array([rng.normal(), 0, rng.normal()]))
            n = int(rng.integers(sp["cards"][0], sp["cards"][1] + 1))
            roll0 = rng.uniform(0, math.pi)
            for k in range(n):
                wa, wb, wc, sg = sp["aim"]
                axis = unit(tan * wa + out * wb + UP * wc + rng.normal(0, sg, 3))
                s = rng.uniform(*sp["card"]) * (0.85 if f < 0.7 else 1.0)
                base = p - axis * s * 0.1 + rng.normal(0, 0.06, 3)
                if sp["lay"] == "flat":  # sprays held out level, tilted this way and that
                    hint = unit(UP + rng.normal(0, sp.get("tilt", 0.45), 3)) if rng.random() < 0.6 else unit(rng.normal(0, 1, 3))
                else:
                    a = roll0 + k * math.pi / n + rng.normal(0, 0.25)
                    e1 = unit(np.cross(axis, UP if abs(axis[1]) < 0.9 else np.array([1.0, 0, 0])))
                    hint = e1 * math.cos(a) + np.cross(axis, e1) * math.sin(a)
                bend = rng.uniform(0.25, 0.6) if rng.random() < sp.get("bent", 0.0) else 0.0
                self.leaf_card(base, axis, hint, s, cells[int(rng.integers(len(cells)))], bend)

    def build(self):
        self.trunk()
        self.limbs()
        self.foliage()
        return self.mb


class Birch(Tree):
    """Silver birch: a white leader to the top, dark fine limbs that climb steeply and weep at the tips."""

    def trunk_tube(self, pts, radii):
        sp = self.sp
        foot, vper, top = sp["foot"], sp.get("vper", 1.3), pts[-1][1]  # the fissured base reaches `foot` high
        # rings where the path bends, at the top of the foot and at each turn of the white strip's ping-pong
        ys = [0.0, foot]
        for y in [p[1] for p in pts[1:]] + [foot + k * vper for k in range(1, 8) if foot + k * vper < top - 0.1]:
            if all(abs(y - o) > 0.12 for o in ys):
                ys.append(y)
        ys.sort()
        pp, rr, segs = [], [], []
        for y in ys:
            c, r = self.at(y)
            pp.append(c)
            rr.append(r * (1.3 if y == 0 else 1.0))
        dark_from = top * 0.82  # the leader's last stretch is young dark bark like the limbs
        for ya, yb in zip(ys, ys[1:]):
            if yb <= foot + 1e-6:
                segs.append((BIRCH_FOOT, ya / foot, yb / foot))
            else:
                k = int((ya - foot) / vper + 1e-6)  # which pass of the ping-pong: up the strip, then back down
                fa, fb = (ya - foot) / vper - k, min((yb - foot) / vper - k, 1.0)
                segs.append((BIRCH_TWIG if ya >= dark_from else BIRCH_WHITE, 1 - fa if k % 2 else fa, 1 - fb if k % 2 else fb))
        tube_seg(self.mb, pp, rr, 3 if self.far else sp.get("tsides", 6), segs)

    def limb_bark(self):
        return BIRCH_TWIG

    def foliage(self):
        sp, rng = self.sp, self.rng
        for p, tan, f in self.spots:
            ax, _ = self.at(p[1])
            out = np.array([p[0] - ax[0], 0.0, p[2] - ax[2]])
            out = unit(out) if np.linalg.norm(out) > 0.05 else unit(np.array([rng.normal(), 0, rng.normal()]))
            high = (p[1] - self.cb) / (self.H - self.cb)
            # upright sprays clothe the limb; curtains of hanging twigs fall from its outer half
            for k in range(1 if high < 0.8 else 2):
                axis = unit(tan * 0.5 + out * 0.5 + UP * (0.5 if high > 0.6 else 0.15) + rng.normal(0, 0.35, 3))
                s = rng.uniform(*sp["card"])
                self.leaf_card(p - axis * s * 0.1, axis, unit(rng.normal(0, 1, 3)), s, BIRCH_UP[int(rng.integers(2))])
            if f >= 0.6 and high < 0.93:
                roll = rng.uniform(0, math.pi)
                n = int(rng.integers(sp["cards"][0], sp["cards"][1] + 1))
                for k in range(n):
                    axis = unit(-UP + out * rng.uniform(0.0, 0.25) + rng.normal(0, 0.1, 3))
                    s = min(rng.uniform(*sp["hang"]), p[1] - sp.get("floor", 1.55) - 0.05)
                    if s < 0.45:
                        continue
                    a = roll + k * math.pi / n + rng.normal(0, 0.3)
                    hint = np.array([math.cos(a), 0.0, math.sin(a)])
                    base = p + out * rng.normal(0, 0.1) + np.array([rng.normal(0, 0.07), rng.uniform(-0.05, 0.12), rng.normal(0, 0.07)])
                    self.leaf_card(base, axis, hint, s, BIRCH_HANG[int(rng.integers(3))])


TREES = {
    # Sycamore maple: a short stout bole forking low into heavy ascending limbs, a broad dense dome.
    "tree_0": ("broadleaf", Tree, dict(
        seed=201, height=4.05, crown_base=1.75, radius=1.0, widest=0.38, skirt=0.72, top=2.0, lump=0.16, trunk_r=0.17, leader=0.8,
        fork=0.42, kink=0.05, bark=BL_BARK["sycamore"], cells=BL_CELLS["sycamore"], limbs=8, limb_from=(0.36, 0.56), reach_t=(0.12, 0.9),
        gamma=1.0, arch=0.35, leaf_t=(0.55, 0.8, 1.0), twigs=2, cards=(2, 3), card=(0.9, 1.25), aim=(0.5, 0.5, 0.45, 0.35), lay="clump",
        bent=0.15), 1200),
    # Beech: a smooth grey leader right up through an ovoid crown, limbs rising then levelling into flat layered sprays.
    "tree_1": ("broadleaf", Tree, dict(
        seed=212, height=5.15, crown_base=1.7, radius=0.72, widest=0.4, skirt=0.6, top=1.6, lump=0.14, trunk_r=0.15, leader=0.9,
        kink=0.03, bark=BL_BARK["beech"], cells=BL_CELLS["beech"], limbs=11, limb_from=(0.3, 0.85), reach_t=(0.05, 0.93), gamma=0.9,
        arch=0.75, over=0.1, leaf_t=(0.5, 0.75, 1.0), twigs=2, cards=(2, 3), card=(0.68, 1.0), aim=(0.6, 0.6, 0.0, 0.3), lay="flat",
        tilt=0.75, bent=0.2, taper=0.9, twig_up=0.05), 1200),
    # Rowan: slender, forking low into a few upswept stems, an open irregular head hung with berries.
    "tree_2": ("broadleaf", Tree, dict(
        seed=223, height=3.95, crown_base=1.8, radius=1.1, widest=0.5, skirt=0.5, top=2.2, lump=0.24, trunk_r=0.11, leader=0.85,
        fork=0.3, kink=0.06, bark=BL_BARK["rowan"], cells=BL_CELLS["rowan"], limbs=7, limb_from=(0.26, 0.5), reach_t=(0.25, 0.92),
        gamma=0.8, arch=0.2, leaf_t=(0.6, 0.85, 1.0), twigs=2, cards=(2, 2), card=(0.8, 1.05), aim=(0.6, 0.4, 0.3, 0.4), lay="clump",
        bent=0.1, lean=(0.03, -0.02)), 1200),
    "birch_0": ("birch", Birch, dict(
        seed=234, height=4.95, crown_base=2.0, radius=0.5, widest=0.35, skirt=0.7, top=1.5, lump=0.15, trunk_r=0.1, leader=0.95,
        kink=0.035, bark=BIRCH_WHITE, foot=0.9, limbs=10, limb_from=(0.42, 0.9), reach_t=(0.1, 0.95), gamma=1.0, arch=0.9, over=0.35,
        min_rise=0.25, leaf_t=(0.6, 1.0), twigs=1, cards=(1, 2), card=(0.45, 0.7), hang=(0.6, 1.0), taper=0.8, lean=(0.02, 0.01)), 1200),
    "birch_1": ("birch", Birch, dict(
        seed=245, height=5.7, crown_base=2.5, radius=0.5, widest=0.4, skirt=0.65, top=1.5, lump=0.18, trunk_r=0.11, leader=0.95,
        kink=0.04, bark=BIRCH_WHITE, foot=1.0, limbs=11, limb_from=(0.44, 0.9), reach_t=(0.1, 0.95), gamma=1.0, arch=0.9, over=0.35,
        min_rise=0.25, leaf_t=(0.6, 1.0), twigs=1, cards=(1, 2), card=(0.45, 0.7), hang=(0.65, 1.1), taper=0.8, lean=(-0.03, 0.02)), 1200),
    # The Fjords' birches in summer leaf: a shorter, broader one from open ground and a tall slim one.
    "birch_2": ("birchgreen", Birch, dict(
        seed=256, height=4.5, crown_base=1.85, radius=0.58, widest=0.42, skirt=0.7, top=1.6, lump=0.2, trunk_r=0.1, leader=0.94,
        kink=0.045, bark=BIRCH_WHITE, foot=0.75, limbs=10, limb_from=(0.4, 0.9), reach_t=(0.1, 0.95), gamma=1.0, arch=0.9, over=0.35,
        min_rise=0.25, leaf_t=(0.6, 1.0), twigs=1, cards=(1, 2), card=(0.45, 0.72), hang=(0.6, 1.0), taper=0.8, lean=(-0.02, -0.03)), 1200),
    "birch_3": ("birchgreen", Birch, dict(
        seed=267, height=6.1, crown_base=2.7, radius=0.52, widest=0.38, skirt=0.62, top=1.45, lump=0.16, trunk_r=0.115, leader=0.95,
        kink=0.035, bark=BIRCH_WHITE, foot=1.1, limbs=11, limb_from=(0.45, 0.9), reach_t=(0.1, 0.95), gamma=1.0, arch=0.9, over=0.35,
        min_rise=0.25, leaf_t=(0.6, 1.0), twigs=1, cards=(1, 2), card=(0.45, 0.7), hang=(0.7, 1.15), taper=0.8, lean=(0.03, -0.01)), 1200),
}
ATLASES = {"broadleaf": build_broadleaf_textures, "birch": build_birch_textures, "birchgreen": build_birchgreen_textures}
# For bu.check() and bu.load_model(): name -> (atlas, builder, triangle limit).
PLANTS = {name: (atlas, (lambda cls=cls, sp=sp: cls(sp).build()), limit) for name, (atlas, cls, sp, limit) in TREES.items()}


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        return bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved


# ----------------------------------------------------------------------------------------------
# previews: a mountain meadow instead of build_utah's red sand
# ----------------------------------------------------------------------------------------------
def meadow(sc):
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.11, 0.17, 0.06, 1)
    return sc


def render_one(name, az=-58, el=7, suffix=""):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    sc = meadow(bu.stage((640, 800)))
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, az, el, fill=0.66)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_close(name, out):
    """What a rider sees from the trail: eye height, four metres off, looking up into the crown."""
    import bpy
    from mathutils import Vector
    bp.reset_scene()
    obs = bu.load_model(name)
    sc = meadow(bu.stage((800, 800)))
    lo, hi = bu.bounds(obs)
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 28
    cam.location = Vector((-2.2, -3.6, 1.6))
    cam.rotation_euler = (Vector((0.0, 0.0, hi[2] * 0.6)) - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


def render_lineup(names, out, gap=0.5, res=(2400, 900)):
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
    sc = meadow(bu.stage(res, samples=40))
    lo, hi = bu.bounds(all_obs)
    bu.aim(sc, [-0.6, -1.0, 0.0], [x + 0.3, 1.0, hi[2]], -90, 4.0, lens=85, fill=1.0)
    sc.render.filepath = os.path.join(PREV, out)
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in TREES]
    atl = [a for a in args if a in ATLASES] or list(ATLASES)
    what = {a for a in args if a not in names and a not in ATLASES and a not in ("lineup", "close")}
    what = what or ({"previews"} if "lineup" in args or "close" in args else {"textures", "models", "far", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names
    if "textures" in what:
        for a in atl:
            ATLASES[a]()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name):
                mb = finish_plant(fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget")
                bp.export_model(name, atlas, mb)
    if "far" in what:
        # textured_far.py thins and grows the cards of a lean build of each tree (Tree.far), written
        # beside the models for it to read and removed after.
        srcs = []
        for name, (atlas, cls, sp, limit) in TREES.items():
            if sel(name):
                bp.export_model(name + "_farsrc", atlas, finish_plant(cls(dict(sp, far=True)).build()))
                srcs.append(os.path.join(MODEL_DIR, name + "_farsrc.glb"))
        try:
            subprocess.check_call([sys.executable, "-I", os.path.join(HERE, "textured_far.py")] + [n for n in TREES if sel(n)])
        finally:
            for f in srcs:
                os.remove(f)
    if "check" in what and not check():
        sys.exit(1)
    if "previews" in what:
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        for name in TREES:
            if sel(name) and "close" in args:  # (a look for the modeller, not kept with the previews)
                render_close(name, "/tmp/close_%s.png" % name)
            elif sel(name) and not (names == [] and "lineup" in args):
                render_one(name)
        if (not names and "close" not in args) or "lineup" in args:
            render_lineup(list(TREES), "broadleaf_lineup.png")
        bu.PLANTS = saved


if __name__ == "__main__":
    main()
