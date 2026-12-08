# build_japan.py - the Cherry blossom valley's other plants, textured: bamboo (Phyllostachys bambusoides,
# madake, bamboo_0/1: a stand of jointed green culms, bare below, their tops nodding under sprays of
# narrow leaves), Japanese azalea (Rhododendron, the Kurume and Satsuki kinds, azalea_0/1: a clipped
# mound of small dark leaves all but hidden under magenta or rose-pink flowers) and Japanese cedar
# (Cryptomeria japonica, sugi, cedar_0/1: a tall straight trunk of red-brown bark in long strips, a
# narrow cone of dark boughs whose rope-like shoots sweep out and up).
#
# The valley is the heaviest stage on the Xbox, so these stay about as light as the plain models they
# replace: a bamboo is seven three-sided culms and some forty cards, a cedar a five-sided trunk, the
# whole crown on two crossed cards and some eighty boughs round them, an azalea some forty-five cards;
# the far twins are a few cards of the whole plant, painted for them in the atlas. All three share one
# atlas, "japan".
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_japan.py              # textures + models + check + previews
#     python3 -I tools/plants/build_japan.py textures     # only the atlas
#     python3 -I tools/plants/build_japan.py models       # only the .glb files, far twins too (needs the atlas)
#     python3 -I tools/plants/build_japan.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_japan.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_japan.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_japan.py models previews cedar_1     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{bamboo_0,bamboo_1,azalea_0,azalea_1,cedar_0,cedar_1}.glb and their _far.glb twins
#     game/assets/plants/textures/japan_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, japan_lineup.png
#
# Conventions as build_more.py (whose helpers, and its siblings', this imports): Y up, metres, origin at
# the base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:japan", no images
# embedded, baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs
# inside [0,1]. The models keep about the height and footprint of the plain ones they replace; the cedars
# and bamboos have nothing but their stems below 2.4 m (core/scenery.cpp's girth() and the trail's
# clearance go by that). Fixed seeds: deterministic.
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
from build_utah import UP, _blob_points, _dir, _inside, _mix, _twig, card, finish_plant, paint_bark, quad_out, tube  # noqa: E402
from build_broadleaf import draw_twigs, grow_spray, layered, leaf2  # noqa: E402
from build_more import dot  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "japan"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
BB_CULM = (0, 0, 40, 1024)  # a bamboo's culm: eight joints to the strip
CD_BARK = (40, 0, 104, 1024)  # the cedar's bark
BB_SPRAYS = [(104, 0, 384, 340), (384, 0, 664, 340)]  # a bamboo's leafy branch (its foot at the bottom centre)
CD_BOUGHS = [(664, 0, 844, 300), (844, 0, 1024, 300), (304, 760, 504, 1024)]  # a cedar's bough, its foot at the bottom centre
CD_WHOLE = (104, 340, 304, 1024)  # the cedar's whole crown from the side (the far twin, and the heart of the near one)
BB_WHOLE = (304, 340, 504, 760)  # a whole stand of bamboo from the side (far twin)
AZ_TOP = [(504, 340, 764, 590), (764, 340, 1024, 590)]  # azalea looked down on: magenta, pink
AZ_SIDE = [(504, 590, 764, 830), (764, 590, 1024, 830)]  # a tuft of its shoots from the side
AZ_FAR = [(504, 830, 764, 1024), (764, 830, 1024, 1024)]  # the whole mound from the side (far twin)
CULM_VPER = 2.56  # metres of culm to the strip: a joint every 32 cm
BB_FOOT = 0.41  # the share of the whole stand's cell, from its foot, that is bare culms (in its middle BB_WAIST)
BB_WAIST = 0.36


# ----------------------------------------------------------------------------------------------
# painting: bamboo
# ----------------------------------------------------------------------------------------------
def paint_culm(cv, rng, rect, joints=8):
    """A bamboo's culm: smooth green, faintly streaked, each joint a ridge with a dark scar and the white bloom under it."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    streak = bp.fbm(rng, h, w, 1.8, 2, sx=1.0, sy=30.0)
    big = bp.fbm(rng, h, w, 2.4, 1)
    y = (np.arange(h) + 0.5) / h * joints
    d = (y - np.floor(y) - 0.5) * (h / SS / joints)  # final pixels from the joint (in the middle of its cell: the strip mirrors)
    tint = 1 + 0.07 * rng.normal(0, 1, joints + 1)[np.floor(y + 0.5).astype(int)]  # each internode its own green
    dark, mid, light = rgb(58, 88, 38), rgb(90, 122, 52), rgb(126, 150, 72)
    t = np.clip(0.7 * streak + 0.3 * big, -1.5, 1.5)
    col = mid + (light - mid) * np.clip(t, 0, 1)[..., None] + (dark - mid) * np.clip(-t, 0, 1)[..., None]
    col = col * tint[:, None, None]
    yellow = smoothstep(0.6, 1.6, big)  # an older culm going yellow in patches
    col = col + (rgb(150, 150, 76) - col) * (0.5 * yellow)[..., None]
    bloom = (smoothstep(1.5, 3.0, d) * (1 - smoothstep(5.0, 16.0, d)))[:, None] * (0.55 + 0.12 * streak)
    col = col + (rgb(176, 188, 158) - col) * np.clip(bloom, 0, 0.75)[..., None]
    scar = np.exp(-(d / 1.3) ** 2)[:, None] * np.ones((1, w), np.float32)
    col = col + (rgb(64, 58, 34) - col) * (0.8 * scar)[..., None]
    ridge = (np.exp(-((d + 2.2) / 2.0) ** 2) + 0.7 * np.exp(-((d - 2.4) / 2.2) ** 2))[:, None] * np.ones((1, w), np.float32)
    sub = np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]
    cv.rgb[sub] = col
    cv.a[sub] = 1.0
    cv.hgt[sub] = 0.25 * streak + 2.4 * ridge
    cv.rough[sub] = np.clip(0.4 + 0.25 * bloom + 0.03 * streak, 0, 1)


def bamboo_col(rng, shaded):
    c = _mix(rgb(66, 104, 36), rgb(126, 158, 60), rng.random())
    if rng.random() < 0.06:  # a leaf gone yellow
        c = _mix(rgb(168, 166, 82), rgb(196, 186, 108), rng.random())
    return c * (0.64 if shaded else 1.0) * rng.uniform(0.93, 1.07)


def _droop(a, k):
    """Heading a (0 = up, clockwise) pulled towards the ground by k."""
    d = _dir(a) + np.array([0.0, k])
    return math.atan2(d[0], -d[1])


def paint_bamboo_spray(cv, rng, rect):
    """A culm's leafy branch: wiry green twigs arching up and over, narrow leaves in fans at their ends, hanging."""
    segs, nodes = grow_spray(rng, rect, 4, 0.5, 0.92, 12.0, 0.09, (0.4, 0.22), 3.0, margin=8, lump=0.3, turn=(0.45, 0.9), spread=6.0,
                             pull=-0.03)
    leaves = []
    for q, a, depth, i, f in nodes:
        if i == -1:
            for da in np.linspace(-0.9, 0.9, int(rng.integers(3, 6))):
                leaves.append((q, _droop(a + da + rng.normal(0, 0.12), 0.4), rng.uniform(30, 42)))
        elif (f > 0.3 or depth) and rng.random() < 0.6:
            leaves.append((q, _droop(a + (1 if i % 2 else -1) * rng.uniform(0.4, 1.0), 0.5), rng.uniform(26, 38)))
    back, front = layered(rng, leaves, None, 0.42)

    def draw(items):
        for (q, a, ln), shaded in items:
            if bm.bb._fits(q, a, ln, rect, 3):
                leaf2(cv, q, a, ln, ln * 0.15, bamboo_col(rng, shaded), peak=0.62, pw=0.85, hamp=0.9, rough=rng.uniform(0.4, 0.55), shade=0.14,
                      rib=0.25, hbase=0.0 if shaded else 1.0)
    draw(back)
    draw_twigs(cv, rng, segs, rgb(92, 112, 48), rgb(132, 146, 70))
    draw(front)


def paint_bamboo_whole(cv, rng, rect):
    """A whole stand at a distance: bare culms close together at the foot, leaning apart, their tops lost in hanging leaf."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 2
    hw, hc = (rect[2] - rect[0]) * 0.5 - 5, rect[3] - rect[1] - 8
    culms, tufts = [], []
    for i in range(8):
        xn = (i - 3.5) / 3.5
        hh = hc * rng.uniform(0.74, 1.0)
        x0 = cx + xn * hw * BB_WAIST * 0.62 + rng.normal(0, 2)
        lean = xn * 0.42 + rng.normal(0, 0.08)
        path = bu.bezier((x0, by), (x0 + lean * hh * 0.12, by - hh * 0.6), (float(np.clip(x0 + lean * hh * 0.85, cx - hw * 0.8, cx + hw * 0.8)), by - hh), 14)
        culms.append(path)
        for j, p in enumerate(path):
            f = j / (len(path) - 1)
            if f < 0.44 or by - p[1] < (BB_FOOT + 0.07) * hc:
                continue
            for _ in range(3):
                sg = 1 if rng.random() < 0.5 + 0.35 * xn else -1
                reach = hw * rng.uniform(0.08, 0.42) * math.sin(math.pi * min(1.0, (f - 0.36) / 0.6) ** 0.8 * 0.9 + 0.2)
                tufts.append((np.array([p[0] + sg * reach, p[1] + rng.normal(0, 7) + reach * 0.25]), sg))
    back, front = layered(rng, tufts, None, 0.45)

    def draw(items, k):
        for (c, sg), _ in items:
            for _ in range(11):
                p = c + rng.normal(0, 6.0, 2)
                a = _droop(sg * rng.uniform(0.2, 1.5) + rng.normal(0, 0.3), 0.8)
                ln = rng.uniform(8, 12)
                e = math.hypot((p[0] - cx) / hw, (p[1] - (by - 0.69 * hc)) / (0.34 * hc))  # a rounded head, ragged at its edge
                if bm.bb._fits(p, a, ln, rect, 2) and e < rng.uniform(0.8, 1.02):
                    cv.leaf(p, a, ln, 2.7, bamboo_col(rng, False) * k, hamp=0.8, rough=0.5)
    draw(back, 0.62)
    for path in culms:
        g = rng.uniform(0.85, 1.1)
        for j in range(len(path) - 1):
            f = j / (len(path) - 1)
            r = 1.7 * (1 - 0.6 * f)
            c = _mix(rgb(84, 116, 50), rgb(118, 142, 66), rng.random()) * g
            cv.capsule(path[j], path[j + 1], r, r, c * 0.92, c, hamp=1.4, rough=0.45, shade=0.25, hbase=0.5)
    draw(front, 1.0)


# ----------------------------------------------------------------------------------------------
# painting: cedar
# ----------------------------------------------------------------------------------------------
SUGI = (rgb(20, 40, 26), rgb(42, 72, 40), rgb(72, 102, 50), rgb(102, 128, 62))  # in the shade, the old needles, the lit ones, this year's


def sugi_col(rng, lit):
    dark, mid, light, sun = SUGI
    c = _mix(dark, mid, lit * 2) if lit < 0.5 else _mix(mid, sun if rng.random() < 0.2 else light, lit * 2 - 1)
    return c * rng.uniform(0.92, 1.08)


def sugi_shoot(cv, rng, p, a, ln, rect, col, r=1.5, up=0.07, needles=True, hbase=0.5, step=3.2):
    """A shoot of sugi: a cord of short awl needles all pointing along it, sweeping up towards its tip (lighter there)."""
    p = np.array(p, float)
    n = max(2, int(ln / step))
    for i in range(n):
        f = i / n
        a += -up * a + rng.normal(0, 0.05)
        q = p + _dir(a) * step
        if not _inside(q, rect, 3):
            return
        c = col * (0.86 + 0.3 * f)
        rr = r * (1 - 0.4 * f)
        cv.capsule(p, q, rr, rr * 0.92, c * 0.94, c, hamp=1.0, rough=0.6, shade=0.2, hbase=hbase)
        if needles:
            for sg in (-1, 1):
                e = q + _dir(a + sg * rng.uniform(0.4, 0.8)) * rng.uniform(2.8, 4.4) * (1 - 0.3 * f)
                cv.capsule(q, e, 0.85, 0.5, c * 0.95, c * 1.1, hamp=0.8, rough=0.55, shade=0.1, hbase=hbase)
        p = q


def paint_sugi_bough(cv, rng, rect):
    """A cedar's bough from its foot at the trunk: red-brown wood, branchlets either side sweeping forward, each a
    bunch of rope-like shoots; the old inner ones dark, the odd one dead and brown, a few round cones."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    hw, hc = (rect[2] - rect[0]) * 0.5 - 7, rect[3] - rect[1] - 10
    stem, twigs, shoots = [], [], []
    p, a = np.array([cx, by]), rng.normal(0, 0.05)
    n = int(hc * 0.8 / 8)
    for i in range(n):
        a += rng.normal(0, 0.04) - 0.08 * a
        q = p + _dir(a) * 8
        stem.append((p, q, a, i / n))
        p = q
    side = 1 if rng.random() < 0.5 else -1
    for p, q, a, f in stem:
        if f < 0.07:
            continue
        shoots.append((q, a + rng.normal(0, 0.45), rng.uniform(14, 22)))  # (and along the bough itself, hiding it)
        for _ in range(2 if f < 0.75 else 1):
            side = -side
            aa = a + side * rng.uniform(0.6, 1.25)
            bl = hw * (1.1 - 0.7 * f) * rng.uniform(0.6, 1.05) / max(abs(math.sin(aa)), 0.6)
            pts, sg = [q], side
            for j in range(max(2, int(bl / 7))):
                aa += -0.1 * (aa - a) + rng.normal(0, 0.07)
                pt = pts[-1] + _dir(aa) * 7
                if not _inside(pt, rect, 7):
                    break
                pts.append(pt)
                if j >= 1:
                    sg = -sg
                    shoots.append((pt, aa + sg * rng.uniform(0.3, 1.0), rng.uniform(14, 24)))
                    shoots.append((pt, aa - sg * rng.uniform(0.3, 1.0), rng.uniform(12, 21)))
            twigs.append(pts)
            for da in (-0.55, 0.0, 0.55):
                shoots.append((pts[-1], aa + da + rng.normal(0, 0.12), rng.uniform(16, 27)))
    tip = stem[-1]
    for da in np.linspace(-0.9, 0.9, 5):
        shoots.append((tip[1], tip[2] + da + rng.normal(0, 0.1), rng.uniform(18, 28)))
    back, front = layered(rng, shoots, None, 0.42)
    for (q, a, ln), _ in back:
        dead = rng.random() < 0.05
        sugi_shoot(cv, rng, q, a, ln * 1.05, rect, rgb(112, 80, 48) * rng.uniform(0.8, 1.05) if dead else sugi_col(rng, rng.uniform(0.0, 0.3)), r=2.0,
                   hbase=0.0)
    for pts in twigs:
        for j in range(len(pts) - 1):
            w = _mix(3.0, 1.4, j / max(len(pts) - 1, 1))
            cv.capsule(pts[j], pts[j + 1], w * 0.5, w * 0.5, rgb(82, 52, 38), rgb(118, 80, 56), hamp=1.2, rough=0.85, shade=0.25, hbase=0.3)
    for p, q, a, f in stem:
        w = _mix(5.0, 1.8, f)
        cv.capsule(p, q, w * 0.5, w * 0.5, rgb(74, 46, 34), rgb(112, 74, 52), hamp=1.4, rough=0.85, shade=0.25, hbase=0.4)
    for (q, a, ln), _ in front:
        sugi_shoot(cv, rng, q, a, ln, rect, sugi_col(rng, float(np.clip(rng.normal(0.6, 0.2), 0.3, 1.0))), r=1.8, up=0.09, hbase=1.0)
    for _ in range(int(rng.integers(4, 9))):  # cones: small, round, brown, near the shoots' ends
        q, a, ln = shoots[int(rng.integers(len(shoots)))]
        c = np.array(q) + _dir(a) * ln * 0.6
        if _inside(c, rect, 6):
            dot(cv, c, 2.6, rgb(118, 92, 60) * rng.uniform(0.85, 1.1), hamp=2.0, rough=0.7, hbase=1.6, shade=0.25)


def cedar_profile(t):
    """Half the crown's width (of its greatest) at fraction t up it: soon full, then a long straight taper to a point."""
    return (0.45 + 0.55 * min(1.0, t / 0.16)) * max(0.0, 1 - t ** 1.15) ** 0.8 / 0.9


def paint_sugi_whole(cv, rng, rect):
    """The whole crown from the side: a narrow dark cone, tier on tier of boughs standing out and up, ragged at its edge."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    hw, hc = (rect[2] - rect[0]) * 0.5 - 5, rect[3] - rect[1] - 8
    _twig(cv, rng, (cx, by), (cx, by - hc * 0.9), 7.0, 2.0, rgb(84, 52, 38), rgb(126, 82, 58), wig=0.004)
    ph = rng.uniform(0, 6.28, 2)
    pts = []
    while len(pts) < int(hw * hc * 0.05):
        t, xn = rng.random(), rng.uniform(-1, 1)
        pr = min(1.0, cedar_profile(t))
        edge = pr * (0.8 + 0.2 * math.sin(t * 46 + ph[0] + (1.5 if xn > 0 else 0)) ** 2)  # the tiers' ends stand out of the cone
        if abs(xn) <= edge and t < 0.985:
            pts.append((cx + xn * hw, by - t * hc, xn / max(pr, 0.25), t))
    order = rng.permutation(len(pts))
    for layer in range(3):
        for i in order[:int(len(pts) * (1.0, 0.7, 0.42)[layer])]:
            x, y, xr, t = pts[i]
            p = np.array([x, y]) + rng.normal(0, 2, 2)
            a = float(np.clip(xr * 1.25 + rng.normal(0, 0.3), -1.6, 1.6))  # out from the stem, and up
            under = 0.5 + 0.5 * math.sin(t * 46 + ph[0] + 2.0)  # the shade under each tier
            lit = float(np.clip(0.45 + 0.3 * xr + 0.25 * (under - 0.5) + rng.normal(0, 0.2), 0, 1))
            if layer == 0:
                c, r, ln = _mix(SUGI[0], SUGI[1], 0.1 + 0.4 * abs(xr)) * rng.uniform(0.9, 1.1), 3.0, rng.uniform(12, 18)
            elif layer == 1:
                c, r, ln = _mix(SUGI[0], SUGI[1], 0.3 + 0.7 * lit) * rng.uniform(0.9, 1.1), 1.7, rng.uniform(10, 16)
            else:
                c, r, ln = sugi_col(rng, 0.35 + 0.65 * lit), 1.25, rng.uniform(9, 14)
            for da in (-0.5, 0.0, 0.5) if layer else (0.0,):
                sugi_shoot(cv, rng, p, a + da + rng.normal(0, 0.12), ln, rect, c, r=r, up=0.1, needles=False, hbase=0.5 * layer, step=3.0)


# ----------------------------------------------------------------------------------------------
# painting: azalea
# ----------------------------------------------------------------------------------------------
AZ = [  # magenta (the Kurume 'Hinode-giri' kind); rose pink
    dict(pet=(rgb(198, 44, 118), rgb(230, 82, 154)), shade=(rgb(132, 26, 82), rgb(168, 42, 106)), throat=rgb(128, 16, 70), stamen=rgb(244, 176, 208)),
    dict(pet=(rgb(232, 118, 148), rgb(246, 164, 186)), shade=(rgb(178, 76, 108), rgb(206, 104, 134)), throat=rgb(196, 56, 98), stamen=rgb(252, 220, 228)),
]


def azalea_leaf_col(rng, shaded):
    c = _mix(rgb(32, 58, 30), rgb(70, 102, 46), rng.random())
    if rng.random() < 0.08:  # this spring's leaf
        c = _mix(rgb(96, 128, 54), rgb(122, 146, 66), rng.random())
    return c * (0.62 if shaded else 1.0) * rng.uniform(0.93, 1.07)


def azalea_flower(cv, rng, c, r, cols, shaded):
    """One flower face on: a funnel of five rounded lobes, the upper one freckled darker, stamens curving out of the throat."""
    hb = 0.3 if shaded else 1.2
    col = _mix(*(cols["shade"] if shaded else cols["pet"]), rng.random())
    a0 = rng.uniform(0, 2 * math.pi)
    sq = rng.uniform(0.65, 1.0)  # turned a little away
    for i in range(5):
        a = a0 + i * 2 * math.pi / 5 + rng.normal(0, 0.1)
        ln = r * (sq + (1 - sq) * abs(math.sin(a - a0)))
        leaf2(cv, c, a, ln, r * 0.82, col * rng.uniform(0.95, 1.04), peak=1.5, pw=0.55, hamp=0.8, rough=0.6, shade=0.1, rib=0.0, hbase=hb)
    k = 0.8 if shaded else 1.0
    if r > 5:
        for _ in range(4):
            dot(cv, c + _dir(a0) * r * rng.uniform(0.3, 0.62) + rng.normal(0, r * 0.08, 2), r * 0.075, cols["throat"] * k, hamp=0.2, hbase=hb + 0.3, shade=0.0)
    dot(cv, c, r * 0.2, cols["throat"] * k, hamp=0.4, rough=0.5, hbase=hb + 0.2, shade=0.0)
    if not shaded and r > 5:
        for _ in range(4):
            e = c + _dir(a0 + math.pi + rng.normal(0, 0.55)) * r * rng.uniform(0.4, 0.7)
            cv.capsule(c, e, 0.6, 0.5, cols["stamen"], cols["stamen"], hamp=0.5, rough=0.5, hbase=hb + 0.6, shade=0.0)
            dot(cv, e, 0.9, rgb(92, 38, 58), hamp=0.4, hbase=hb + 0.8, shade=0.0)


def azalea_whorl(cv, rng, p, a, rect, shaded, n=5, ln=(8.0, 12.0)):
    """The leaves at a shoot's end: a rosette of small, blunt, glossy ones."""
    for k in range(n):
        la, ll = a + k * 2 * math.pi / n + rng.normal(0, 0.2), rng.uniform(*ln)
        if bm.bb._fits(p, la, ll, rect, 3):
            leaf2(cv, p, la, ll, ll * 0.42, azalea_leaf_col(rng, shaded), peak=0.85, pw=0.8, hamp=0.9, rough=rng.uniform(0.35, 0.5), shade=0.16, rib=0.25,
                  hbase=0.0 if shaded else 0.7)


def paint_azalea_top(cv, rng, rect, cols):
    """A patch of the mound looked down on: flower beside flower, the dark leaves showing between them."""
    (cx, cy), blobs, pts = _blob_points(rng, rect, 9, 13, 1.0, 0.26, 0.44, 0.0125)
    for bx, by, r in blobs:  # the shade inside the bush
        for _ in range(int(r * r * 0.025)):
            a, d = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random()) * r * 0.95
            q = np.array([bx + math.cos(a) * d, by + math.sin(a) * d])
            if _inside(q, rect, 8):
                dot(cv, q, rng.uniform(4, 7), _mix(rgb(22, 38, 22), rgb(42, 58, 32), rng.random()), hamp=0.4, rough=0.7)
    order = rng.permutation(len(pts))
    for j, i in enumerate(order):
        p = np.array(pts[i]) + rng.normal(0, 3, 2)
        if _inside(p, rect, 6):
            azalea_whorl(cv, rng, p, rng.uniform(0, 6.28), rect, j < len(order) * 0.4)
    flowers = [np.array(pts[i]) + rng.normal(0, 3, 2) for i in rng.permutation(len(pts))[:int(len(pts) * 0.6)]]
    for j, p in enumerate(flowers):
        r = rng.uniform(7.0, 9.5)
        if _inside(p, rect, r + 2):
            azalea_flower(cv, rng, p, r, cols, j < len(flowers) * 0.3)


def paint_azalea_side(cv, rng, rect, cols):
    """A tuft of the bush from the side: twiggy brown shoots, a rosette of leaves and a cluster of flowers at each end."""
    segs, nodes = grow_spray(rng, rect, 11, 0.85, 0.88, 9.0, 0.14, (0.42, 0.26), 3.4, margin=8, lump=0.18, turn=(0.4, 0.9), spread=150.0)
    whorls, flowers = [], []
    for q, a, depth, i, f in nodes:
        if i == -1:
            whorls.append((q, a, 5))
            for _ in range(int(rng.integers(2, 4))):
                flowers.append(q + _dir(a) * 4 + rng.normal(0, 5.5, 2))
        elif f > 0.1 or depth:
            whorls.append((q, a, 3))
            if (f > 0.4 or depth) and rng.random() < 0.4 and q[1] < rect[3] - 0.3 * (rect[3] - rect[1]):
                flowers.append(q + rng.normal(0, 5.0, 2))
    back, front = layered(rng, whorls, None, 0.42)
    for (q, a, n), _ in back:
        azalea_whorl(cv, rng, q, a + rng.normal(0, 0.5), rect, True, n)
    draw_twigs(cv, rng, segs, rgb(62, 44, 34), rgb(104, 80, 60))
    for (q, a, n), _ in front:
        azalea_whorl(cv, rng, q, a + rng.normal(0, 0.5), rect, False, n)
    order = rng.permutation(len(flowers))
    for j, i in enumerate(order):
        r = rng.uniform(6.2, 8.2)
        if _inside(flowers[i], rect, r + 2):
            azalea_flower(cv, rng, flowers[i], r, cols, j < len(order) * 0.3)


def paint_azalea_far(cv, rng, rect, cols):
    """The whole mound from the side, at a distance: a low dome, more flower than leaf."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    hw, hc = (rect[2] - rect[0]) * 0.5 - 6, rect[3] - rect[1] - 9
    pts = []
    while len(pts) < int(hw * hc * 0.085):
        xn, yn = rng.uniform(-1, 1), rng.random()
        if yn <= max(0.0, 1 - abs(xn) ** 2.4) ** 0.5:
            pts.append(np.array([cx + xn * hw, by - yn * hc]))
    for p in pts:
        if _inside(p, rect, 7):
            dot(cv, p, rng.uniform(3.5, 6), _mix(rgb(22, 38, 22), rgb(44, 60, 32), rng.random()), hamp=0.4, rough=0.7)
    for j, p in enumerate(pts):
        for _ in range(2):
            a, ln = rng.uniform(0, 6.28), rng.uniform(5, 7.5)
            if bm.bb._fits(p, a, ln, rect, 3):
                cv.leaf(p + rng.normal(0, 2, 2), a, ln, 2.8, azalea_leaf_col(rng, j % 3 == 0), hamp=0.8, rough=0.45)
    order = rng.permutation(len(pts))[:int(len(pts) * 0.62)]
    for j, i in enumerate(order):
        p, r = pts[i] + rng.normal(0, 2, 2), rng.uniform(3.4, 4.6)
        if _inside(p, rect, r + 2):
            azalea_flower(cv, rng, p, r, cols, j < len(order) * 0.3)


def build_textures():
    rng = np.random.default_rng(9404)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_culm(cv, rng, BB_CULM)
    # sugi bark: red-brown, soft and fibrous, peeling in long narrow strips
    paint_bark(cv, rng, CD_BARK, rgb(50, 28, 22), rgb(116, 68, 48), rgb(158, 104, 76), 18.0, 0, 0.5, warm=rgb(140, 80, 54))
    bu.scan_bark(cv, CD_BARK, "japanese_cedar_bark", 2.0, 2 * math.pi * 0.15)  # (photo-scanned, Poly Haven CC0)
    for rect in BB_SPRAYS:
        paint_bamboo_spray(cv, rng, rect)
    paint_bamboo_whole(cv, rng, BB_WHOLE)
    for rect in CD_BOUGHS:
        paint_sugi_bough(cv, rng, rect)
    paint_sugi_whole(cv, rng, CD_WHOLE)
    for k in range(2):
        paint_azalea_top(cv, rng, AZ_TOP[k], AZ[k])
        paint_azalea_side(cv, rng, AZ_SIDE[k], AZ[k])
        paint_azalea_far(cv, rng, AZ_FAR[k], AZ[k])
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def _spread(rng, n, radius, tries=24):
    """n places in a disc, each the candidate farthest from those there are."""
    out = []
    for _ in range(n):
        best, bd = None, -1.0
        for _ in range(tries):
            a, r = rng.uniform(0, 2 * math.pi), radius * math.sqrt(rng.random())
            p = np.array([r * math.cos(a), 0.0, r * math.sin(a)])
            d = min((float(np.linalg.norm(p - q)) for q in out), default=9.0)
            if d > bd:
                best, bd = p, d
        out.append(best)
    return out


def build_bamboo(seed, height, ncul, per, reach, foot=0.42, floor=2.4):
    """A stand of madake: `ncul` culms close together at the foot, leaning a little apart and nodding at the top,
    bare for the lower two fifths, then `per` leafy branches each, standing out and up from the joints."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    heart = UP * height * 0.62
    cn = lambda p: unit(unit((np.asarray(p) - heart) * np.array([1, 0.5, 1])) * 0.7 + UP * 0.55)
    for k, b in enumerate(_spread(rng, ncul, foot)):
        h = height * (1.0 if k == 0 else rng.uniform(0.74, 0.97))
        out = unit(b + rng.normal(0, 0.25, 3) * np.array([1, 0, 1]) + 1e-3)
        lean = rng.uniform(0.02, 0.06)
        mid = b + UP * h * 0.6 + out * h * 0.6 * lean
        top = b + UP * h * 0.96 + out * h * (lean + rng.uniform(0.07, 0.13))  # the tip nods outward under its leaves
        r0 = rng.uniform(0.034, 0.044)
        tube(mb, [b, mid, top], [r0, r0 * 0.72, 0.008], 3, BB_CULM, CULM_VPER, ground=True, v0=rng.uniform(0, 2))
        az = rng.uniform(0, 2 * math.pi)
        for j in range(per):
            f = 0.46 + 0.5 * (j + rng.uniform(0.2, 0.8)) / per
            p = _mix(b, mid, f / 0.6) if f < 0.6 else _mix(mid, top, (f - 0.6) / 0.4)
            az += 2.39996 + rng.normal(0, 0.3)
            d = unit(np.array([math.cos(az), 0.0, math.sin(az)]) + out * 0.55)  # more of them on the stand's outside
            el = math.radians(rng.uniform(22, 55) + (20 if j == per - 1 else 0))
            axis = unit(d * math.cos(el) + UP * math.sin(el))
            tang = unit(np.cross(UP, axis))
            b2 = rng.uniform(0.25, 0.75) * math.pi if rng.random() < 0.7 else rng.uniform(0, math.pi)  # most hang edge up: seen from the side
            side = unit(tang * math.cos(b2) + np.cross(axis, tang) * math.sin(b2))
            rect = BB_SPRAYS[int(rng.integers(2))]
            s = reach * rng.uniform(0.85, 1.12) * (1.0 - 0.25 * max(0.0, f - 0.8) / 0.2)
            w = s * (rect[2] - rect[0]) / (rect[3] - rect[1])
            base = p - axis * s * 0.04
            lo = min(base[1], base[1] + axis[1] * s) - abs(side[1]) * w * 0.5
            if lo < floor:
                base = base + UP * (floor - lo)
            card(mb, rng, base, axis, side, s, w, rect, cn)
    return mb


def _strip(mb, rows, rect, cn):
    """A card through rows = [(centre, side vector (full width), fy, the share of the cell's width it shows)]."""
    for (ca, sa, fa, ka), (cb, sb, fb, kb) in zip(rows, rows[1:]):
        pts = [ca - sa / 2, ca + sa / 2, cb + sb / 2, cb - sb / 2]
        uv = [cell_uv(rect, 0.5 - ka / 2, fa), cell_uv(rect, 0.5 + ka / 2, fa), cell_uv(rect, 0.5 + kb / 2, fb), cell_uv(rect, 0.5 - kb / 2, fb)]
        quad_out(mb, pts, uv, cn)


def build_bamboo_far(seed, height, width):
    """The far twin: the whole stand on three crossed cards, narrow where it is only bare culms."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    heart = UP * height * 0.62
    cn = lambda p: unit(unit((np.asarray(p) - heart) * np.array([1, 0.5, 1]) + 1e-6) * 0.7 + UP * 0.55)
    a0 = math.radians(15) + rng.normal(0, 0.05)  # (as wide one way as the other)
    for i in range(3):
        az = a0 + i * math.pi / 3
        side = np.array([math.cos(az), 0, math.sin(az)]) * width
        off = np.array([math.cos(az + 1.57), 0, math.sin(az + 1.57)]) * rng.normal(0, 0.12)
        _strip(mb, [(off, side * BB_WAIST, 0.0, BB_WAIST), (off + UP * height * BB_FOOT, side * BB_WAIST, BB_FOOT, BB_WAIST)], BB_WHOLE, cn)
        _strip(mb, [(off + UP * height * BB_FOOT, side, BB_FOOT, 1.0), (off + UP * height, side, 1.0, 1.0)], BB_WHOLE, cn)
    return mb


def build_cedar(seed, height, radius, cb, tiers, per, far=False, floor=2.5):
    """A sugi: a straight trunk, flared at the foot and bare to `cb`; from there a narrow cone, the whole crown on
    crossed cards at its heart and round them tier over tier of boughs, standing out and up, steeper towards the
    top. The far twin is the stem and the crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    cn = lambda p: unit(unit(np.array([p[0], 0.0, p[2]]) + 1e-6) * 0.85 + UP * 0.4)
    lean = rng.normal(0, 0.008, 3) * np.array([1, 0, 1])
    at = lambda y: lean * y + UP * y
    r0 = 0.014 * height + 0.02
    if far:
        tube(mb, [np.zeros(3), at(cb + 1.2)], [r0 * 1.25, r0 * 0.7], 3, CD_BARK, 2.0, ground=True)
    else:
        tube(mb, [np.zeros(3), at(0.07 * height), at(0.5 * height), at(0.9 * height)], [r0 * 1.5, r0, r0 * 0.6, 0.03], 5, CD_BARK, 2.0,
             twist=0.1, ground=True, v0=rng.uniform(0, 1))
    R = lambda y: radius * min(1.0, cedar_profile(float(np.clip((y - cb) / (height - cb), 0, 1))))
    a0 = rng.uniform(0, math.pi)
    for i in range(3 if far else 2):
        az = a0 + i * math.pi / (3 if far else 2) + rng.normal(0, 0.08)
        side = np.array([math.cos(az), 0, math.sin(az)]) * 2 * radius * (0.92 if far else 0.78)
        card_strip(mb, rng, [(at(cb - (0.0 if far else 0.15)), side, 0.0), (at(height * (1.0 if far else 0.985)), side, 1.0)], CD_WHOLE, cn)
    if far:
        return mb
    for k in range(tiers):
        t = (k / (tiers - 1)) ** 0.95
        y = cb + 0.25 + (height - cb - 1.0) * t  # where the tier's boughs end
        n = max(3, int(round(per * (0.4 + 0.6 * R(y) / radius))))
        az0 = rng.uniform(0, 2 * math.pi)
        for j in range(n):
            az = az0 + 2 * math.pi * (j + rng.uniform(-0.25, 0.25)) / n
            out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
            el = math.radians(-6 + 62 * t ** 0.7 + rng.normal(0, 7))
            axis = unit(out * math.cos(el) + UP * math.sin(el))
            yt = min(y + rng.uniform(-0.3, 0.3), height - 0.05)
            rt = R(yt) * rng.uniform(0.92, 1.06) + 0.1
            s = float(np.clip((rt + 0.1) / max(math.cos(el), 0.35), 1.15, 2.5))
            tip = at(yt) + out * rt
            b = rng.normal(0, 0.65)
            side = unit(tang * math.cos(b) + np.cross(axis, tang) * math.sin(b))
            rect = CD_BOUGHS[int(rng.integers(len(CD_BOUGHS)))]
            w = s * (rect[2] - rect[0]) / (rect[3] - rect[1]) * 1.1
            base = tip - axis * s
            lo = min(base[1], tip[1]) - abs(side[1]) * w * 0.5
            hi = max(base[1], tip[1]) + abs(side[1]) * w * 0.5
            base = base + UP * (max(0.0, floor - lo) - max(0.0, hi - height))
            card(mb, rng, base, axis, side, s, w, rect, cn)
    return mb


def azalea_normal(p):
    return unit(np.array([0.0, 0.8, 0.0]) + unit([p[0], 0.0, p[2]]) * 0.6)


def build_azalea(seed, size, kind, ncap, nside):
    """A clipped mound: `ncap` cards of the flowering top laid over a dome like tiles, steep at its sides, and
    `nside` upright tufts standing through them and round the rim."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    ex, H, ez = size[0] * 0.5, size[1], size[2] * 0.5
    dome = lambda r: H * 0.9 * max(0.0, 1 - r * r) ** 0.5
    a0 = rng.uniform(0, 6.28)
    for k in range(ncap):
        r = 0.86 * math.sqrt((k + 0.4) / ncap)
        az = a0 + k * 2.39996 + rng.normal(0, 0.15)
        out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        th = math.radians(6 + 78 * r ** 1.5 + rng.normal(0, 4))  # how steeply the dome falls away here
        u = out * math.cos(th) - UP * math.sin(th)
        rect = AZ_TOP[kind]
        h = 0.7 * (ex + ez) * 0.5 * rng.uniform(0.9, 1.08)
        w = h * (rect[2] - rect[0]) / (rect[3] - rect[1])
        c = np.array([r * math.cos(az) * ex, dome(r) * rng.uniform(0.9, 1.0), r * math.sin(az) * ez])
        roll = rng.normal(0, 0.12)
        side = unit(tang * math.cos(roll) + np.cross(u, tang) * math.sin(roll))
        base = c - u * h * 0.5
        base[1] += max(0.0, 0.03 - min(base[1], base[1] + u[1] * h) + abs(side[1]) * w * 0.5)
        card(mb, rng, base, u, side, h, w, rect, azalea_normal)
    for k in range(nside):  # the skirt
        r = rng.uniform(0.9, 1.0)
        az = a0 + 1.3 + 2 * math.pi * (k + rng.uniform(-0.25, 0.25)) / nside
        out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        rect = AZ_SIDE[kind]
        h = 0.66 * H * rng.uniform(0.9, 1.08)
        w = h * (rect[2] - rect[0]) / (rect[3] - rect[1]) * 0.95
        axis = unit(UP - out * rng.uniform(0.15, 0.4) + rng.normal(0, 0.05, 3))  # leaning in, up the dome
        b = rng.normal(0, 0.3)  # broadside to whoever looks at the mound from outside
        side = unit(tang * math.cos(b) + out * math.sin(b))
        base = np.array([r * math.cos(az) * ex, 0.0, r * math.sin(az) * ez])
        card(mb, rng, base, axis, side, h, w, rect, azalea_normal)
    return fit(mb, size)


def build_azalea_far(seed, size, kind):
    """The far twin: the whole mound painted on two crossed cards, a patch of its top laid flat in them."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, math.pi)
    for i in range(2):
        az = a0 + i * math.pi / 2 + rng.normal(0, 0.1)
        side = np.array([math.cos(az), 0, math.sin(az)])
        card_strip(mb, rng, [(np.zeros(3), side * size[0], 0.0), (UP * size[1], side * size[0], 1.0)], AZ_FAR[kind], azalea_normal)
    side, fwd = np.array([math.cos(a0 + 0.6), 0, math.sin(a0 + 0.6)]), np.array([-math.sin(a0 + 0.6), 0, math.cos(a0 + 0.6)])
    c, d = UP * size[1] * 0.62, size[0] * 0.7
    card(mb, rng, c - fwd * d * 0.5, fwd, side, d, d, AZ_TOP[kind], azalea_normal)
    return fit(mb, size)


# Extents (x, y, z) of the plain models these replace: the new ones stay within 15%.
OLD_SIZE = {"bamboo_0": (3.41, 6.66, 3.70), "bamboo_1": (3.29, 6.27, 3.64), "azalea_0": (1.77, 0.88, 1.34), "azalea_1": (1.70, 0.87, 1.38),
            "cedar_0": (4.01, 14.26, 3.80), "cedar_1": (3.61, 11.41, 3.42)}
PLANTS = {
    # name: (atlas, builder, triangle limit)
    "bamboo_0": (ATLAS, lambda: build_bamboo(1101, 6.3, 7, 6, 1.36), 180),
    "bamboo_1": (ATLAS, lambda: build_bamboo(1112, 5.9, 6, 6, 1.36), 160),
    "azalea_0": (ATLAS, lambda: build_azalea(1201, OLD_SIZE["azalea_0"], 0, 28, 14), 100),
    "azalea_1": (ATLAS, lambda: build_azalea(1212, OLD_SIZE["azalea_1"], 1, 28, 14), 100),
    "cedar_0": (ATLAS, lambda: build_cedar(1301, 14.2, 1.8, 3.7, 13, 9), 240),
    "cedar_1": (ATLAS, lambda: build_cedar(1312, 11.4, 1.6, 3.1, 11, 9), 240),
    "bamboo_0_far": (ATLAS, lambda: build_bamboo_far(1121, 6.5, 3.5), 12),
    "bamboo_1_far": (ATLAS, lambda: build_bamboo_far(1122, 6.1, 3.4), 12),
    "azalea_0_far": (ATLAS, lambda: build_azalea_far(1221, (1.5, 0.8, 1.25), 0), 8),
    "azalea_1_far": (ATLAS, lambda: build_azalea_far(1222, (1.48, 0.8, 1.28), 1), 8),
    "cedar_0_far": (ATLAS, lambda: build_cedar(1301, 14.2, 1.8, 3.7, 0, 0, far=True), 12),
    "cedar_1_far": (ATLAS, lambda: build_cedar(1312, 11.4, 1.6, 3.1, 0, 0, far=True), 12),
}
LEAVES = {"bamboo_": BB_SPRAYS, "cedar_": CD_BOUGHS, "azalea_0": [AZ_TOP[0]], "azalea_1": [AZ_TOP[1]]}  # model prefix: the cells of its leaves, for colours()


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = [ATLAS], PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:  # sizes; nothing but the stems below 2.4 m; a far twin a third of the near model at most
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"])
        tris = j["accessors"][pr["indices"]]["count"] // 3
        size = pos.max(0) - pos.min(0)
        near = name[:-4] if name.endswith("_far") else name
        ratio = size / np.array(OLD_SIZE[near])
        tol = 0.25 if name.endswith("_far") else 0.15
        low = pos[pos[:, 1] < 2.39]
        reach = float(np.hypot(low[:, 0], low[:, 2]).max())
        bad = []
        if np.abs(ratio - 1).max() > tol:
            bad.append("size %s of the old model's" % ratio.round(2).tolist())
        if not near.startswith("azalea") and reach > 0.65:
            bad.append("reaches %.2f m below 2.4 m" % reach)
        if name.endswith("_far"):
            nj, _ = bu.load_glb(os.path.join(MODEL_DIR, near + ".glb"))
            nt = nj["accessors"][nj["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
        print("%-16s size %s (x%s)  reach below 2.4 m %.2f%s" % (name, size.round(2).tolist(), ratio.round(2).tolist(), reach,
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
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in s)))
    for name, rects in (("bamboo", BB_SPRAYS + [BB_WHOLE]), ("cedar", CD_BOUGHS + [CD_WHOLE]), ("azalea", AZ_TOP + AZ_SIDE + AZ_FAR)):
        print("%-7s cut-out cover %.0f%%" % (name, 100 * np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in rects])))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
bm.GROUND[ATLAS] = (0.14, 0.18, 0.07, 1)
ROWS = [  # (the models, the picture's height, the gap between them, the camera's elevation)
    (["bamboo_0", "bamboo_1", "cedar_0", "cedar_1", "bamboo_0_far", "bamboo_1_far", "cedar_0_far", "cedar_1_far"], 1100, 0.7, 3.0),
    (["azalea_0", "azalea_1", "azalea_0_far", "azalea_1_far"], 620, 0.5, 12.0),
]


def render_one(name):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = name.startswith("azalea")
    sc = bm.ground(bu.stage((640, 640) if small else (640, 900)), ATLAS)
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, -58, 14 if small else 6, fill=0.8 if small else 0.62)
    sc.render.filepath = os.path.join(PREV, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(out):
    """A row for each group beside a 1.8 m figure: the models, then their far twins."""
    from PIL import Image
    rows = []
    for i, (names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/japan_row_%d.png" % i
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
                mb = finish_plant(fn())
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
                render_lineup(os.path.join(PREV, "japan_lineup.png"))
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
