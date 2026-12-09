# build_woodfloor.py - what lies on the floor of an English oak and beech wood (the Autumn woods and the Spring
# woods: tools/plants/build_autumn.py, build_spring.py), after photographs of Lustleigh Cleave and of beech and oak
# woods in November and in May:
#   litter_0/1/2    AUTUMN: a drift of freshly fallen leaves lying on the ground: beech (copper), oak (russet and
#                   tan), field maple (yellow), a few still green; twigs, beech mast, acorns. A flat patch, its
#                   ragged edge cut out by the atlas, its rim dipping under the ground so that no edge floats.
#   litter_3/4      SPRING: what is left of them by May: bleached, grey-brown, matted and full of holes over dark
#                   leaf mould; more twigs, cushions of moss, bud scales, a beech seedling or two.
#   branch_0/1/2    fallen dead branches, 1.6 to 3.8 m, lying along X: forked, the bark grey-brown with lichen and
#                   a little moss, snapped at the thick end, bare twigs at the thin ones.
#   deadlog_0       a fallen trunk, snapped off and splintered at the butt, forking at the top into two broken
#                   limbs, stubs of snapped boughs along it; moss thick along its top, lichen, bark fallen away.
#   deadlog_1       a windthrown tree: its root plate torn up and standing on edge (soil, stones, broken roots)
#                   holding that end of the trunk off the ground; the top snapped off.
#   malefern_0/1    male fern (Dryopteris filix-mas): a shuttlecock of fresh green fronds, each tapering to both ends.
#   fungi_0         a tuft of sulphur tuft (Hypholoma fasciculare) for the foot of a stump or a log: crowded
#                   yellow caps, orange at the middle, on thin curved stems.
#   stump, log      the trailside stump (sawn, its foot spreading into roots that go under the soil) and a sawn length
#                   of a felled trunk: bark from Poly Haven scans (the game draws them full size close by:
#                   tools/plants/bark_strips.py), end grain, a little moss.
#   obst_roots      the trail's "Roots" obstacle: an old stump beside the trail, its roots across it.
#   obst_logs       the trail's "Log pile": a built log ride, logs laid across the trail in a low stepped pyramid.
# One atlas, "woodfloor", holds them all.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_woodfloor.py              # textures + models + far + check + previews
#     python3 -I tools/plants/build_woodfloor.py textures     # only the atlas
#     python3 -I tools/plants/build_woodfloor.py models       # only the .glb files (needs the atlas)
#     python3 -I tools/plants/build_woodfloor.py far          # the _far twins
#     python3 -I tools/plants/build_woodfloor.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_woodfloor.py previews     # Cycles previews + the line-up + the woodland floor
#     python3 -I tools/plants/build_woodfloor.py colours      # their mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_woodfloor.py models previews deadlog_0   # a name narrows models/far/previews
#
# Output (relative to the repo root):
#     game/assets/models/{litter_0..4,branch_0..2,deadlog_0/1,malefern_0/1,fungi_0,stump,log}.glb and their _far.glb
#     twins; obst_roots.glb, obst_logs.glb
#     game/assets/plants/textures/woodfloor_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, woodfloor_lineup.png, woodfloor_floor.png
#
# Conventions as build_spring.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL,
# TEXCOORD_0, material "plant:woodfloor", no images embedded, baseColorFactor = mean linear colour of the atlas's
# opaque texels, DirectX normal maps, UVs inside [0,1]. What lies on the ground (litter, branches, logs) goes a few
# centimetres under y = 0, so that it sits in uneven ground instead of floating over it. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_autumn as ba  # noqa: E402
from build_plants import Canvas, MeshBuilder, cell_uv, finish_cards, fbm, fit, ground_normal, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, _twig, finish_plant, paint_bark, tube  # noqa: E402
from build_broadleaf import leaf2, maple_leaf  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "woodfloor"
ZAX = np.array([0.0, 0.0, 1.0])
XAX = np.array([1.0, 0.0, 0.0])

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# The litter, looked straight down on: three drifts of autumn leaves, two of what is left of them in spring.
LITTER = [(0, 0, 320, 320), (320, 0, 640, 320), (640, 0, 960, 320), (0, 320, 320, 640), (320, 320, 640, 640)]
# How wide a patch each is painted for, in metres (the models' own size: its leaves are life size, and a little over).
SPAN = [2.3, 2.0, 1.7, 2.1, 1.8]
BRANCH_BARK = (960, 0, 1024, 640)  # a dead branch's bark: once round the strip, V along the branch
ROOTS = (640, 320, 960, 640)  # a windthrown tree's root plate, end on
# A fallen trunk's bark, lying along the strip: U along the trunk (torn wood at the left end, where it snapped),
# V once round it: the strip's middle is its top (moss), its top and bottom edges its underside.
LOG_BARK = (0, 640, 1024, 800)
FRONDS = [(0, 800, 384, 912), (0, 912, 384, 1024)]  # a male fern's frond, its foot at the left
TWIGS = [(384, 800, 640, 928), (480, 928, 736, 1024)]  # bare dead twigs, their foot at the left
FUNGI_SIDE = [(640, 800, 768, 928), (768, 800, 896, 928)]  # a tuft of sulphur tuft from the side
CAPS = [(896, 800, 960, 864), (960, 800, 1024, 864), (896, 864, 960, 928), (960, 864, 1024, 928)]  # its caps, from above
LOG_END = (384, 928, 480, 1024)  # where wood snapped: torn heartwood, end on
# The stumps, the sawn logs and the roots (the trail's "Roots" and "Log pile", the woods' stump and log). The two bark
# strips are Poly Haven scans (build_utah.scan_bark), which the game draws full size close by (tools/plants/bark_strips.py):
STUMP_BARK = (736, 928, 800, 1024)  # a stump's or a big log's bark: once round the strip, V along it
POLE_BARK = (800, 928, 848, 1024)  # a sawn log's, a forearm to a thigh through: likewise
END_RINGS = (848, 928, 960, 1024)  # sawn end grain unrolled: U once round the pith, V from the pith (the top row) out to the bark
MOSS = (960, 928, 1024, 1024)  # a fleece of moss, ragged at its edge (cut out), to lie on bark
STUMP_R, STUMP_VPER, STUMP_SCAN = 0.3, 1.1, "tree_bark_03"  # (the radius the strip is in proportion round, the metres its height is)
POLE_R, POLE_VPER, POLE_SCAN = 0.2, 0.8, "jolcham_oak_bark_01"
ROOT_VPER = 1.7  # BRANCH_BARK's, as bark_strips.py has it


def dot(cv, p, r, c, hamp=0.6, rough=0.6, hbase=0.0, shade=0.0):
    cv.capsule(p, p, r, r, c, c, hamp=hamp, rough=rough, shade=shade, hbase=hbase)


def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def chain(cv, rng, p, a, length, w0, w1, ca, cb, wig, rect, hbase=0.0, step=4.0, rough=0.85, margin=3):
    """A wandering line of capsules from p, heading a (0 = up, clockwise), tapering from w0 to w1 wide. Returns its end."""
    n = max(2, int(length / step))
    p = np.array(p, float)
    for i in range(n):
        a += rng.normal(0, wig)
        q = p + _dir(a) * step
        if not _inside(q, rect, margin):
            break
        f0, f1 = i / n, (i + 1) / n
        cv.capsule(p, q, _mix(w0, w1, f0) * 0.5, _mix(w0, w1, f1) * 0.5, _mix(ca, cb, f0), _mix(ca, cb, f1), hamp=1.3, rough=rough, shade=0.25,
                   hbase=hbase)
        p = q
    return p, a


# ----------------------------------------------------------------------------------------------
# painting: leaf litter
# ----------------------------------------------------------------------------------------------
# Freshly fallen (November): beech copper, oak russet to tan, field maple yellow; some came down green.
AUTUMN_COLS = {
    "beech": ([rgb(132, 66, 26), rgb(176, 96, 34), rgb(204, 128, 44), rgb(222, 160, 62)], [(0.08, rgb(150, 150, 60)), (0.07, rgb(96, 52, 28))]),
    "oak": ([rgb(112, 72, 36), rgb(150, 100, 46), rgb(180, 130, 62), rgb(198, 158, 84)], [(0.12, rgb(118, 122, 52)), (0.08, rgb(88, 58, 36))]),
    "maple": ([rgb(206, 150, 44), rgb(228, 184, 58), rgb(236, 204, 84)], [(0.15, rgb(214, 120, 44)), (0.06, rgb(170, 170, 66)), (0.05, rgb(180, 80, 40))]),
}
# The same leaves in May: bleached and grey, the oak's the paler; the beech's keep a little of their copper.
SPRING_COLS = {
    "beech": ([rgb(88, 60, 40), rgb(122, 88, 60), rgb(148, 112, 78), rgb(166, 134, 100)], [(0.14, rgb(58, 44, 34))]),
    "oak": ([rgb(76, 60, 46), rgb(106, 88, 68), rgb(134, 116, 92), rgb(156, 142, 118)], [(0.16, rgb(52, 42, 34))]),
}
LEAF_LEN = {"beech": (0.07, 0.1), "oak": (0.09, 0.13), "maple": (0.045, 0.062)}  # metres (the maple's: its middle lobe)
OVERSIZE = 1.12  # the leaves are painted this much over life size: they are a dozen texels long as it is


def litter_leaf(cv, rng, kind, c, a, ln, col, hb, rough):
    """One fallen leaf lying flat, its middle at c, pointing a."""
    if kind == "oak":
        ba.oak_leaf(cv, rng, c - _dir(a) * ln * 0.5, a, ln, col, hb)
    elif kind == "beech":
        leaf2(cv, c - _dir(a) * ln * 0.5, a, ln, ln * 0.62, col, peak=0.8, pw=0.7, hamp=1.0, rough=rough, shade=rng.uniform(-0.25, 0.25), rib=0.24,
              veins=0.13, nv=7, hbase=hb)
    else:
        maple_leaf(cv, rng, c - _dir(a) * ln * 0.42, a, ln, col, hb)


def litter_twig(cv, rng, c, a, ln, w, rect, hb, lichen):
    """A fallen twig: a crooked stick with a side shoot or two, grey-brown; in spring some are crusted with lichen."""
    ca, cb = rgb(62, 52, 44) * rng.uniform(0.85, 1.15), rgb(104, 92, 78) * rng.uniform(0.85, 1.15)
    if lichen:
        ca, cb = _mix(ca, rgb(150, 160, 136), 0.45), _mix(cb, rgb(168, 176, 150), 0.5)
    p0 = np.array(c) - _dir(a) * ln * 0.5
    if not (_inside(p0, rect, 5) and _inside(p0 + _dir(a) * ln, rect, 5)):
        return
    n = max(3, int(ln / 7))
    p, aa = p0, a
    for i in range(n):
        aa += rng.normal(0, 0.1)
        q = p + _dir(aa) * ln / n
        if not _inside(q, rect, 4):
            return
        cv.capsule(p, q, w * (1 - 0.5 * i / n) * 0.5, w * (1 - 0.5 * (i + 1) / n) * 0.5, ca, cb, hamp=1.6, rough=0.85, shade=0.3, hbase=hb)
        if 0 < i < n - 1 and rng.random() < 0.3:
            chain(cv, rng, q, aa + rng.choice((-1, 1)) * rng.uniform(0.5, 1.0), ln * rng.uniform(0.15, 0.35), w * 0.6, w * 0.4, ca, cb, 0.12, rect,
                  hbase=hb, step=3.5)
        p = q


def beech_mast(cv, rng, c, s, hb):
    """A beech nut's husk, open: four woody valves, bristly outside, paler within."""
    a0 = rng.uniform(0, 6.28)
    for i in range(4):
        a = a0 + i * math.pi / 2 + rng.normal(0, 0.12)
        leaf2(cv, c, a, s, s * 0.62, rgb(100, 66, 38) * rng.uniform(0.85, 1.1), peak=0.9, pw=0.7, hamp=1.4, rough=0.85, shade=0.25, rib=0.0, hbase=hb)
        leaf2(cv, c, a, s * 0.7, s * 0.3, rgb(160, 122, 80), peak=0.9, pw=0.8, hamp=0.6, rough=0.8, shade=0.0, rib=0.0, hbase=hb + 0.3)
    dot(cv, c, s * 0.16, rgb(60, 40, 26), hamp=0.3, rough=0.85, hbase=hb)


def acorn(cv, rng, c, s, hb):
    a = rng.uniform(0, 6.28)
    col = _mix(rgb(132, 96, 50), rgb(170, 132, 70), rng.random())
    cv.capsule(c, c + _dir(a) * s, s * 0.42, s * 0.36, col, col * 1.1, hamp=2.0, rough=0.45, shade=0.3, hbase=hb)
    if rng.random() < 0.5:  # still in its cup
        dot(cv, c - _dir(a) * s * 0.1, s * 0.5, rgb(112, 92, 64), hamp=1.6, rough=0.9, hbase=hb, shade=0.2)


def paint_litter(cv, rng, rect, span, spring, mix):
    """A drift of fallen leaves, looked down on: a lobed patch solid with leaves lying every way over one another
    (each with the dark of the gap under its edge), thinning to single leaves at its rim. `mix`: the share of
    each kind. In spring: fewer, bleached, holed, the dark mould showing between; moss, twigs, bud scales."""
    ppm = (rect[2] - rect[0]) / span
    c = np.array([(rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5])
    H = (rect[2] - rect[0]) * 0.5 - 3
    ph = rng.uniform(0, 6.28, 3)
    core = lambda th: 0.72 * (1 + 0.10 * np.sin(2 * th + ph[0]) + 0.07 * np.sin(3 * th + ph[1]) + 0.04 * np.sin(5 * th + ph[2]))

    def dist(p):  # 1 at the edge of the solid part
        d = np.asarray(p) - c
        return math.hypot(d[0], d[1]) / H / float(core(math.atan2(d[1], d[0])))

    # under it all: wet leaf mould, darker than any leaf
    sub, x, y = cv.window(rect[0] + 1, rect[1] + 1, rect[2] - 1, rect[3] - 1)
    shape = np.broadcast(x, y).shape
    n1, n2 = fbm(rng, shape[0], shape[1], 2.0, 3), fbm(rng, shape[0], shape[1], 1.2, 12)
    D = np.hypot(x - c[0], y - c[1]) / H / core(np.arctan2(y - c[1], x - c[0]))
    cov = np.clip(0.5 + (0.66 + 0.1 * n1 - D) * H * 0.72 * cv.pxs, 0, 1)
    lo, hi = (rgb(30, 23, 17), rgb(62, 48, 36)) if spring else (rgb(44, 28, 16), rgb(86, 54, 28))
    mould = lo + (hi - lo) * np.clip(0.5 + 0.3 * n1 + 0.25 * n2, 0, 1)[..., None]
    cv.put(sub, cov, mould, -0.6 + 0.4 * n2, 0.92)

    cols = SPRING_COLS if spring else AUTUMN_COLS
    kinds, shares = list(mix), np.array(list(mix.values()), float)
    shares /= shares.sum()
    items = []  # (height, kind of thing, ...)
    nleaf = int((2.6 if spring else 3.6) * math.pi * (0.72 * H) ** 2 / (0.6 * (0.1 * OVERSIZE * ppm) ** 2))
    while len(items) < nleaf:
        p = c + rng.uniform(-H, H, 2)
        d = dist(p)
        if d > 1.16 or rng.random() > (1.0 if d < 0.66 else 0.3 + 0.7 * (1.0 - d) / 0.34 if d < 1.0 else max(0.04, 0.3 * (1.16 - d) / 0.16)):
            continue
        kind = kinds[int(rng.choice(len(kinds), p=shares))]
        ln = rng.uniform(*LEAF_LEN[kind]) * OVERSIZE * ppm
        if not _inside(p, rect, ln * 0.62 + 2):
            continue
        items.append((rng.uniform(0, 2), "leaf", p, d, kind, ln))
    for _ in range(int(span * span * (5 if spring else 3))):
        p = c + rng.uniform(-H, H, 2)
        if dist(p) < 0.95:
            items.append((rng.uniform(0.6, 2.6), "twig", p, rng.uniform(0.15, 0.6) * ppm, rng.uniform(0.008, 0.02) * ppm))
    for _ in range(int(span * span * 5 * (mix.get("beech", 0) + 0.2))):
        p = c + rng.uniform(-H, H, 2)
        if dist(p) < 0.95:
            items.append((rng.uniform(0.8, 2.4), "mast", p))
    for _ in range(int(span * span * 4 * mix.get("oak", 0)) if not spring else 0):
        p = c + rng.uniform(-H, H, 2)
        if dist(p) < 0.9:
            items.append((rng.uniform(0.8, 2.4), "acorn", p))
    for item in sorted(items, key=lambda t: t[0]):
        hb, what, p = item[:3]
        if what == "leaf":
            d, kind, ln = item[3:]
            a = rng.uniform(0, 6.28)
            col = ba.palette(rng, False, *cols[kind])
            u = rng.random()
            if u < 0.22:  # lying face down: paler and duller underneath
                col = _mix(col, rgb(176, 150, 116) if not spring else rgb(150, 138, 120), 0.4)
            elif u < 0.34:  # sodden
                col = col * 0.62
            if spring:
                col = _mix(col, rgb(112, 104, 94), rng.uniform(0.0, 0.35))
            if d < 0.78:  # the gap under its edge
                leaf2(cv, p - _dir(a) * ln * 0.5 + np.array([0.5, 0.9]), a, ln, ln * (0.6 if kind != "oak" else 0.66), mould_dark(spring), peak=0.9,
                      pw=0.6, hamp=0.1, rough=0.92, shade=0.0, rib=0.0, hbase=hb * 0.5 - 0.4)
            litter_leaf(cv, rng, kind, p, a, ln, col, hb, rng.uniform(0.5, 0.75))
            if spring and rng.random() < 0.3:  # eaten away at the edge
                for _ in range(int(rng.integers(1, 3))):
                    e = rng.uniform(0, 6.28)
                    dot(cv, p + np.array([math.cos(e), math.sin(e)]) * ln * rng.uniform(0.22, 0.36), rng.uniform(0.9, 0.11 * ln + 0.6), rgb(44, 34, 26), hamp=0.1,
                        rough=0.92, hbase=hb * 0.5 - 0.4)
        elif what == "twig":
            litter_twig(cv, rng, p, rng.uniform(0, 6.28), item[3], max(item[4], 1.7), rect, hb + 0.6, spring and rng.random() < 0.4)
        elif what == "mast":
            beech_mast(cv, rng, p, 0.024 * OVERSIZE * ppm * rng.uniform(0.85, 1.15), hb + 0.5)
        else:
            acorn(cv, rng, p, 0.022 * OVERSIZE * ppm, hb + 0.5)
    if not spring:
        return
    for _ in range(int(span * span * 60)):  # the beech's bud scales, shed as it came into leaf
        p = c + rng.uniform(-H, H, 2)
        if dist(p) < 1.0:
            a = rng.uniform(0, 6.28)
            col = _mix(rgb(150, 98, 56), rgb(196, 146, 88), rng.random())
            cv.capsule(p, p + _dir(a) * 2.6, 0.8, 0.5, col, col, hamp=0.5, rough=0.6, hbase=2.2)
    for _ in range(int(rng.integers(3, 5))):  # cushions of moss
        while True:
            m = c + rng.uniform(-H, H, 2)
            if dist(m) < 0.8:
                break
        r = rng.uniform(0.05, 0.1) * ppm
        ax = rng.uniform(0.5, 1.0)
        for _ in range(int(r * r * 1.1)):
            q = m + rng.normal(0, r * 0.5, 2) * np.array([1.0, ax])
            if dist(q) < 1.0 and _inside(q, rect, 4):
                g = rng.random()
                dot(cv, q, rng.uniform(0.9, 1.8), _mix(rgb(38, 68, 24), rgb(98, 126, 46), g ** 1.5), hamp=1.2, rough=0.95, hbase=2.4 + g)
    for _ in range(int(rng.integers(3, 6))):  # beech seedlings: a pair of round seed leaves on a thread of a stem
        p = c + rng.uniform(-H, H, 2)
        if dist(p) < 0.85:
            a, s = rng.uniform(0, 6.28), 0.02 * OVERSIZE * ppm
            col = _mix(rgb(70, 132, 44), rgb(112, 168, 60), rng.random())
            for sg in (-1, 1):
                leaf2(cv, p, a + sg * math.pi / 2, s * 1.3, s * 1.5, col, peak=0.7, pw=0.5, hamp=1.0, rough=0.45, shade=0.15, rib=0.1, hbase=3.4)


def mould_dark(spring):
    return rgb(36, 28, 21) if spring else rgb(58, 34, 17)


# ----------------------------------------------------------------------------------------------
# painting: dead wood
# ----------------------------------------------------------------------------------------------
def paint_log_bark(cv, rng, rect):
    """A long-fallen oak's bark, lying along the strip: grey-brown, furrowed along the trunk; fallen away in places
    from pale weathered wood; a thick fleece of moss along the top (the strip's middle), grey-green lichen on the
    flanks, dark and wet underneath (its edges). At the left end the bark stops, ragged, at torn splintered wood."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    iso = h / w  # (fbm's sx for round features in this long strip)
    Y = ((np.arange(h) + 0.5) / h)[:, None]
    xpx = ((np.arange(w) + 0.5) / SS)[None, :]
    furrow = 0.55 * fbm(rng, h, w, 1.6, 6, sx=5 * iso) + 0.7 * fbm(rng, h, w, 0.8, 22, sx=7 * iso)
    cross = fbm(rng, h, w, 1.6, 8, sx=0.6 * iso)
    ridge = furrow - 0.5 * smoothstep(0.9, 1.5, np.abs(cross)) * 1.6  # broken across into plates
    big = fbm(rng, h, w, 2.4, 1, sx=iso)
    fine = fbm(rng, h, w, 1.0, 30, sx=iso)
    t = np.clip(ridge, -1.6, 1.6)
    dark, mid, light = rgb(42, 36, 30), rgb(96, 84, 68), rgb(142, 130, 110)
    col = mid + (light - mid) * np.clip(t, 0, 1)[..., None] + (dark - mid) * np.clip(-t, 0, 1)[..., None]
    col = col + (rgb(104, 98, 70) - col) * (smoothstep(0.2, 1.4, big) * 0.5)[..., None]  # green with algae here and there
    col *= (1 - 0.55 * smoothstep(0.7, 1.5, -ridge))[..., None]
    hgt = 1.6 * ridge
    rough = np.clip(0.86 + 0.05 * fine, 0, 1)
    # where the bark has come away: smooth grey-tan wood, cracked along the grain, a step down from the bark
    bare = smoothstep(0.95, 1.2, fbm(rng, h, w, 2.4, 2, sx=2.5 * iso) + 0.15 * fine)
    grain = fbm(rng, h, w, 1.2, 18, sx=40 * iso)
    wood = rgb(150, 134, 108) * (1 + 0.1 * grain)[..., None] * (1 - 0.5 * smoothstep(1.3, 1.9, -fbm(rng, h, w, 0.8, 26, sx=50 * iso)))[..., None]
    col = col + (wood - col) * bare[..., None]
    hgt = hgt * (1 - bare) + (-2.4 + 0.5 * grain) * bare
    rough = rough * (1 - bare) + 0.7 * bare
    # lichen on the flanks
    lich = smoothstep(1.1, 1.6, fbm(rng, h, w, 2.2, 5, sx=1.5 * iso)) * 0.85
    col = col + (rgb(158, 166, 140) * (1 + 0.08 * fine)[..., None] - col) * lich[..., None]
    # the underside: dark, wet, stained with soil
    top = 0.5 + 0.5 * np.cos(2 * np.pi * (Y - 0.5))  # 1 along the top, 0 underneath
    under = 1 - smoothstep(0.0, 0.2, top + 0.04 * big)
    col = col * (1 - 0.5 * under)[..., None]
    col = col + (rgb(54, 40, 28) - col) * (0.5 * under)[..., None]
    # the moss
    mn = fbm(rng, h, w, 2.3, 2, sx=2 * iso)
    m = smoothstep(0.68, 0.88, top + 0.2 * mn + 0.04 * fine) * (0.88 + 0.12 * smoothstep(-0.5, 0.5, fine))
    tuft = fbm(rng, h, w, 1.3, 14, sx=iso)
    moss = rgb(40, 72, 24) + (rgb(112, 144, 46) - rgb(40, 72, 24)) * np.clip(0.5 + 0.3 * tuft + 0.22 * mn, 0, 1)[..., None]
    moss = moss + (rgb(150, 160, 62) - moss) * smoothstep(1.0, 1.8, tuft)[..., None] * 0.6  # the tips catching the light
    col = col + (moss - col) * m[..., None]
    hgt = hgt * (1 - 0.6 * m) + m * (2.6 + 1.3 * tuft)
    rough = np.clip(rough + 0.06 * m, 0, 1)
    # the torn end: long splinters of bright wood; the bark ends in a ragged line
    teeth = fbm(rng, h, 8, 0.7, 5)[:, :1]
    edge = 40 + 24 * np.abs(teeth) + 6 * fine
    torn = np.clip((edge - xpx) * 0.6 + 0.5, 0, 1)
    fibre = fbm(rng, h, w, 1.0, 20, sx=60 * iso)
    tw = rgb(128, 90, 52) + (rgb(196, 160, 106) - rgb(128, 90, 52)) * np.clip(0.5 + 0.32 * fibre, 0, 1)[..., None]
    tw = tw * (1 - 0.55 * smoothstep(1.2, 1.9, -fibre))[..., None] * (1 - 0.25 * under)[..., None]
    lip = np.clip(1 - np.abs(xpx - edge) / 3.0, 0, 1) * (1 - torn)
    col = col * (1 - 0.5 * lip)[..., None]
    col = col + (tw - col) * torn[..., None]
    hgt = hgt * (1 - torn) + (-2.0 + 1.6 * fibre) * torn
    rough = rough * (1 - torn) + 0.72 * torn
    s = _sub(rect)
    cv.rgb[s], cv.a[s], cv.hgt[s], cv.rough[s] = col, 1.0, hgt, rough


def blotch(cv, rng, rect, col, lo, hi, strength, beta=2.2, fmin=4, sx=1.0, sy=1.0, lift=0.0):
    """Blotches of `col` over an opaque cell, where a noise is over `lo` (full at `hi`)."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    m = smoothstep(lo, hi, fbm(rng, h, w, beta, fmin, sx=sx, sy=sy)) * strength
    s = _sub(rect)
    cv.rgb[s] = cv.rgb[s] + (col - cv.rgb[s]) * m[..., None]
    cv.hgt[s] = cv.hgt[s] + lift * m
    return m


def paint_branch_bark(cv, rng, rect):
    """A dead branch's: grey-brown, finely ridged, crusted with pale lichen, a little moss, bare wood where it peeled."""
    paint_bark(cv, rng, rect, rgb(44, 38, 33), rgb(96, 84, 70), rgb(140, 128, 110), 8.0, 1, 0.5, warm=rgb(110, 104, 82), plates=0.25)
    k = (rect[2] - rect[0]) / (rect[3] - rect[1])
    blotch(cv, rng, rect, rgb(156, 142, 116), 1.0, 1.3, 0.9, beta=2.4, fmin=2, sx=1.0, sy=4 * k, lift=-2.0)
    blotch(cv, rng, rect, rgb(162, 170, 144), 0.9, 1.4, 0.85, beta=2.0, fmin=4, sx=1.0, sy=k)
    blotch(cv, rng, rect, rgb(70, 104, 36), 1.2, 1.6, 0.9, beta=2.3, fmin=3, sx=1.0, sy=2 * k, lift=1.5)


def paint_log_end(cv, rng, rect):
    """Where wood snapped, end on: torn heartwood, tan going brown, its rings and the cracks out from the pith;
    rotten and dark at the middle, a rind of bark round it."""
    c = np.array([(rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5])
    R = min(rect[2] - rect[0], rect[3] - rect[1]) * 0.5 - 4
    sub, x, y = cv.window(rect[0] + 2, rect[1] + 2, rect[2] - 2, rect[3] - 2)
    shape = np.broadcast(x, y).shape
    n, fine = fbm(rng, shape[0], shape[1], 2.0, 2), fbm(rng, shape[0], shape[1], 1.0, 10)
    r = np.hypot(x - c[0], y - c[1]) / R
    th = np.arctan2(y - c[1], x - c[0])
    ph = rng.uniform(0, 6.28, 3)
    rim = 1 + 0.05 * np.sin(th * 7 + ph[0]) + 0.035 * np.sin(th * 15 + ph[1])
    cov = np.clip(0.5 - (r - rim) * R * cv.pxs, 0, 1)
    col = rgb(138, 100, 60) + (rgb(198, 164, 114) - rgb(138, 100, 60)) * np.clip(0.5 + 0.3 * n + 0.25 * fine, 0, 1)[..., None]
    rings = 0.5 + 0.5 * np.cos(r * 34 + 1.5 * np.sin(3 * th + ph[2]) + n)
    col = col * (0.8 + 0.2 * rings)[..., None]
    crack = np.abs(np.sin(th * 4.5 + ph[0] + 0.6 * n)) ** 24 * smoothstep(0.1, 0.5, r)
    col = col * (1 - 0.7 * crack)[..., None]
    rot = 1 - smoothstep(0.1, 0.5, r + 0.12 * n)
    col = col + (rgb(34, 24, 16) - col) * rot[..., None]
    bark = smoothstep(0.86, 0.93, r / rim)
    col = col + (rgb(66, 56, 46) * (1 + 0.15 * fine)[..., None] - col) * bark[..., None]
    cv.put(sub, cov, col, 1.5 * fine + 1.2 * rings - 2.5 * crack - 3 * rot + 2 * bark, 0.84)


def paint_end_rings(cv, rng, rect):
    """Sawn end grain, weathered, unrolled round the pith (U the angle, V the radius: the rings run along the cell, so
    a hand's width of them is as sharp as the cell is tall): pale sapwood round darker heartwood, the rings wavering,
    checks opened from the pith outwards, the saw's faint marks, greened with algae near the rim; a rind of bark."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    U, V = ((np.arange(w) + 0.5) / w)[None, :], ((np.arange(h) + 0.5) / h)[:, None]
    th = 2 * np.pi * U
    ph = rng.uniform(0, 6.28, 6)
    n, fine = fbm(rng, h, w, 2.0, 2, sx=1.0, sy=0.6), fbm(rng, h, w, 1.0, 10)
    r = V * (1 + 0.035 * np.sin(2 * th + ph[0]) + 0.025 * np.sin(3 * th + ph[1]) + 0.012 * np.sin(7 * th + ph[2])) + 0.012 * n
    rings = (0.5 + 0.5 * np.cos(2 * np.pi * r * 15 + 1.3 * np.sin(4 * np.pi * r + ph[3]))) ** 0.6  # (the late wood: thin dark lines)
    heart = 1 - smoothstep(0.5, 0.64, r + 0.03 * n)
    col = rgb(196, 166, 122) + (rgb(150, 110, 70) - rgb(196, 166, 122)) * heart[..., None]
    col = col * (0.62 + 0.38 * rings + 0.04 * fine)[..., None]
    grey = np.clip(0.3 + 0.2 * n, 0, 1)  # weathered
    col = col + (rgb(150, 142, 128) * (0.7 + 0.3 * rings)[..., None] - col) * grey[..., None]
    x, y = V * np.cos(th), V * np.sin(th)
    saw = np.sin((x * math.cos(ph[4]) + y * math.sin(ph[4])) * 150 + 2 * n)
    col = col * (1 + 0.035 * saw)[..., None]
    algae = smoothstep(0.5, 1.5, fbm(rng, h, w, 2.2, 2, sx=1.0, sy=0.6) + 1.2 * (V - 0.6)) * 0.4
    col = col + (rgb(96, 108, 62) - col) * algae[..., None]
    hgt = 1.1 * rings + 0.5 * fine + 0.3 * saw
    crack = np.zeros((h, w), np.float32)
    for k in range(9):  # the checks: a constant width on the wood, so the wider on the cell the nearer the pith
        a, r0, r1 = rng.uniform(0, 1), rng.uniform(0.0, 0.25), rng.uniform(0.45, 0.97)
        du = np.abs((U - a - 0.012 * np.sin(V * 7 + k) * V + 0.5) % 1.0 - 0.5)
        wid = rng.uniform(0.006, 0.014) * (1 - 0.6 * smoothstep(r0, r1, V))
        crack = np.maximum(crack, np.clip(1.5 - du * V * 2 * np.pi / wid, 0, 1) * smoothstep(r0 - 0.03, r0 + 0.03, V) * (1 - smoothstep(r1 - 0.06, r1, V)))
    col = col * (1 - 0.8 * crack)[..., None]
    hgt = hgt - 3.0 * crack
    rot = 1 - smoothstep(0.02, 0.07, V + 0.01 * n)
    col = col + (rgb(52, 38, 26) - col) * (0.8 * rot)[..., None]
    bark = smoothstep(0.925, 0.955, V + 0.006 * fine)
    col = col + (rgb(62, 52, 43) * (1 + 0.15 * fine)[..., None] - col) * bark[..., None]
    hgt = hgt + 2.0 * bark
    s = _sub(rect)
    cv.rgb[s], cv.a[s], cv.hgt[s], cv.rough[s] = col, 1.0, hgt, np.clip(0.8 + 0.1 * bark + 0.03 * fine, 0, 1)


def paint_moss(cv, rng, rect):
    """A fleece of moss as the fallen trunk's (paint_log_bark), on its own: thick at the middle, ragged and thin at its
    edge, and cut out there."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    X, Y = (((np.arange(w) + 0.5) / w) * 2 - 1)[None, :], (((np.arange(h) + 0.5) / h) * 2 - 1)[:, None]
    mn, tuft, fine = fbm(rng, h, w, 2.3, 2), fbm(rng, h, w, 1.3, 9), fbm(rng, h, w, 1.0, 24)
    edge = 0.8 + 0.2 * mn + 0.07 * tuft - np.hypot(X, Y) / 0.94
    cov = smoothstep(0.0, 0.07, edge) * (1 - smoothstep(0.86, 0.97, np.maximum(np.abs(X), np.abs(Y))))
    moss = rgb(44, 60, 22) + (rgb(104, 120, 46) - rgb(44, 60, 22)) * np.clip(0.5 + 0.3 * tuft + 0.22 * mn, 0, 1)[..., None]
    moss = moss + (rgb(142, 148, 62) - moss) * smoothstep(1.0, 1.8, tuft)[..., None] * 0.6
    moss = moss * (0.7 + 0.25 * smoothstep(0.0, 0.3, edge))[..., None] * (1 + 0.05 * fine)[..., None]  # thin and dark at the edge
    s = _sub(rect)
    cv.rgb[s], cv.a[s], cv.hgt[s], cv.rough[s] = moss * cov[..., None], cov, cov * (2.6 + 1.3 * tuft), 0.92


def paint_sawn_bark(cv, rng):
    """The stumps' and the sawn logs' bark: painted (a dark grey-brown; an oak's, greyer), then the scans laid over."""
    paint_bark(cv, rng, STUMP_BARK, rgb(46, 38, 31), rgb(100, 84, 68), rgb(146, 128, 108), 6.0, 0, 0.5, warm=rgb(104, 100, 72), plates=0.25)
    paint_bark(cv, rng, POLE_BARK, rgb(44, 38, 32), rgb(94, 82, 68), rgb(136, 122, 104), 6.0, 0, 0.5, warm=rgb(100, 96, 72))
    bu.scan_bark(cv, STUMP_BARK, STUMP_SCAN, STUMP_VPER, 2 * math.pi * STUMP_R)
    bu.scan_bark(cv, POLE_BARK, POLE_SCAN, POLE_VPER, 2 * math.pi * POLE_R)


def paint_roots(cv, rng, rect):
    """A windthrown tree's root plate, end on: a disc of brown earth held in its roots, stones in it; the thick roots
    out from the middle, snapped short and pale at the break; a fringe of thin roots hanging out of the soil all round."""
    c = np.array([(rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5])
    R = (rect[2] - rect[0]) * 0.5 - 5
    ph = rng.uniform(0, 6.28, 3)
    soil_r = lambda a: R * 0.74 * (1 + 0.1 * math.sin(3 * a + ph[0]) + 0.07 * math.sin(5 * a + ph[1]))
    for _ in range(170):  # the thin roots, behind
        a = rng.uniform(0, 6.28)
        p = c + np.array([math.cos(a), math.sin(a)]) * soil_r(a) * rng.uniform(0.55, 0.98)
        tone = rng.uniform(0.75, 1.1)
        chain(cv, rng, p, math.atan2(math.cos(a), -math.sin(a)) + rng.normal(0, 0.5), R * rng.uniform(0.12, 0.34), 2.3, 1.4, rgb(84, 62, 42) * tone,
              rgb(132, 102, 70) * tone, 0.25, rect, hbase=0.2, step=3.5)
    for _ in range(3200):  # the earth: crumbs and clods
        a = rng.uniform(0, 6.28)
        r = soil_r(a) * math.sqrt(rng.random())
        p = c + np.array([math.cos(a), math.sin(a)]) * r
        if not _inside(p, rect, 9):
            continue
        k = rng.random()
        col = _mix(rgb(44, 32, 22), rgb(110, 82, 56), k ** 1.3)
        u = rng.random()
        if u < 0.05:
            col = _mix(rgb(132, 126, 114), rgb(188, 182, 166), rng.random())  # a stone
        elif u < 0.09 and p[1] < c[1]:
            col = _mix(rgb(54, 84, 30), rgb(96, 124, 44), rng.random())  # moss and grass from the old surface
        dot(cv, p, rng.uniform(1.6, 5.0), col, hamp=2.2, rough=0.95, hbase=rng.uniform(0, 1.8), shade=0.3)
    for i in range(22):  # the roots
        a = 2 * math.pi * (i + rng.uniform(-0.35, 0.35)) / 22
        p = c + np.array([math.cos(a), math.sin(a)]) * R * rng.uniform(0.04, 0.2)
        L = R * rng.uniform(0.5, 1.0)
        tone = rng.uniform(0.8, 1.12)
        w = rng.uniform(3.5, 8.5)
        q, aa = chain(cv, rng, p, math.atan2(math.cos(a), -math.sin(a)), L, w, w * 0.4, rgb(60, 46, 34) * tone, rgb(108, 86, 62) * tone, 0.2, rect,
                      hbase=2.2, step=5.0)
        if _inside(q, rect, 5):  # the break: pale wood
            dot(cv, q, w * 0.17, rgb(190, 160, 116), hamp=0.6, rough=0.7, hbase=3.4)
        if rng.random() < 0.7:  # it forks
            m = p + (q - p) * rng.uniform(0.3, 0.6)
            chain(cv, rng, m, aa + rng.choice((-1, 1)) * rng.uniform(0.5, 0.9), L * rng.uniform(0.3, 0.5), w * 0.45, 1.8, rgb(84, 64, 46) * tone,
                  rgb(132, 106, 78) * tone, 0.15, rect, hbase=2.0, step=4.0)
    for _ in range(9):  # the root crown's own wood at the middle
        a = rng.uniform(0, 6.28)
        dot(cv, c + np.array([math.cos(a), math.sin(a)]) * rng.uniform(0, 0.13) * R, rng.uniform(7, 12), _mix(rgb(70, 54, 40), rgb(116, 94, 70), rng.random()),
            hamp=2.6, rough=0.9, hbase=2.6, shade=0.3)


def paint_twigs(cv, rng, rect, n):
    """Bare dead twigs from the cell's left edge: grey-brown, lichened, forking finer and finer."""
    bu.paint_dead_spray(cv, rng, rect, (rgb(72, 62, 52), rgb(122, 112, 96)), horizontal=True, w0=5.5, n=n)


# ----------------------------------------------------------------------------------------------
# painting: male fern
# ----------------------------------------------------------------------------------------------
def paint_frond(cv, rng, rect, dark, light):
    """One frond, its foot at the left: a short stalk shaggy with brown scales, then some thirty pairs of pinnae,
    short at the foot, longest before the middle, tapering to a point; each pinna cut into blunt lobes."""
    x0, L = rect[0] + 5.0, rect[2] - rect[0] - 11.0
    cy, hw = (rect[1] + rect[3]) * 0.5, (rect[3] - rect[1]) * 0.5 - 5.0
    amp, ph = rng.uniform(-3.5, 3.5), rng.uniform(0, 3)
    centre = lambda f: np.array([x0 + L * f, cy + amp * math.sin(f * 2.6 + ph) * f])
    stalk = 0.09
    prev = centre(0.0)
    for k in range(1, 49):  # the stalk and midrib
        f = k / 48
        q = centre(f)
        r = 2.4 * (1 - 0.78 * f)
        col = _mix(rgb(120, 104, 52), rgb(118, 150, 60), min(1.0, f / 0.2))
        cv.capsule(prev, q, r, r, col * 0.9, col, hamp=1.5, rough=0.6, shade=0.25, hbase=0.6)
        prev = q
    for _ in range(46):  # its scales
        f = rng.random() ** 1.6 * 0.3
        p = centre(f) + np.array([0.0, rng.normal(0, 1.6)])
        a = math.pi / 2 + rng.normal(0, 0.9)
        cv.capsule(p, p + _dir(a) * rng.uniform(2.0, 4.5), 1.0, 0.5, rgb(128, 84, 40), rgb(170, 122, 62), hamp=0.8, rough=0.8, hbase=1.2)
    npair = 30

    def profile(g):  # a pinna's length along the blade
        return (0.34 + 0.66 * smoothstep(0.0, 0.34, g)) * (1 - smoothstep(0.42, 1.0, g) ** 0.9) ** 0.85

    for k in range(npair):
        g = k / (npair - 1)
        f = stalk + (0.985 - stalk) * g ** 0.96
        p = centre(f)
        d = centre(min(f + 0.02, 1.0)) - centre(f - 0.02)
        ta = math.atan2(d[0], -d[1])
        pl = hw * profile(g) + 2.5
        for sg in (-1, 1):
            a = ta + sg * (1.42 - 0.42 * g + rng.normal(0, 0.04))
            l = pl * rng.uniform(0.93, 1.04)
            sweep = -sg * rng.uniform(0.1, 0.32)  # the pinnae curve towards the tip
            c0 = _mix(dark, light, rng.random() ** 1.1) * (0.92 + 0.16 * g)
            s, q, aa, step = 0.0, p.copy(), a, 3.0
            while s < l:
                h = s / l
                q2 = q + _dir(aa) * step
                if not _inside(q2, rect, 2):
                    break
                cv.capsule(q, q2, 0.9, 0.7, c0 * 1.12, c0 * 1.12, hamp=1.2, rough=0.55, hbase=0.4)
                pn = 1.6 + 4.6 * (1 - h) ** 0.8 * min(1.0, l / (0.5 * hw))
                for s2 in (-1, 1):
                    if _inside(q2 + _dir(aa + s2 * 1.2) * pn, rect, 2):
                        cv.leaf(q2, aa + s2 * (1.2 + rng.normal(0, 0.06)), pn, max(2.5, pn * 0.62), c0 * (1 + rng.normal(0, 0.07)) * (1.0 if s2 == sg else 0.93),
                                hamp=1.0, rough=0.5, shade=0.2, rib=0.1)
                q, aa, s = q2, aa + sweep * step / max(l, 1), s + step
            if _inside(q, rect, 4):
                cv.leaf(q - _dir(aa) * 1.5, aa, 5, 3.0, c0, hamp=1.0, rough=0.5)


# ----------------------------------------------------------------------------------------------
# painting: sulphur tuft
# ----------------------------------------------------------------------------------------------
YELLOW, ORANGE = rgb(232, 198, 74), rgb(204, 122, 44)


def paint_cap(cv, rng, rect, age):
    """A cap from above: sulphur yellow, tawny orange at the middle, the margin paler; older (`age` 0..1): flatter,
    more of it orange-brown, the edge stained dark by its own spores."""
    c = np.array([(rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5])
    R = (rect[2] - rect[0]) * 0.5 - 4
    sub, x, y = cv.window(rect[0] + 2, rect[1] + 2, rect[2] - 2, rect[3] - 2)
    shape = np.broadcast(x, y).shape
    n = fbm(rng, shape[0], shape[1], 2.0, 2)
    r = np.hypot(x - c[0], y - c[1]) / R
    th = np.arctan2(y - c[1], x - c[0])
    ph = rng.uniform(0, 6.28, 2)
    rim = 1 + 0.035 * np.sin(th * 5 + ph[0]) + 0.02 * np.sin(th * 11 + ph[1])
    cov = np.clip(0.5 - (r - rim) * R * cv.pxs, 0, 1)
    col = ORANGE + (YELLOW - ORANGE) * smoothstep(0.12 + 0.2 * age, 0.6 + 0.25 * age, r + 0.05 * n)[..., None]
    col = col + (rgb(240, 224, 140) - col) * (smoothstep(0.84, 1.0, r) * (1 - 0.7 * age))[..., None]
    col = col + (rgb(120, 96, 50) - col) * (smoothstep(0.8, 1.0, r) * 0.6 * age)[..., None]
    col = col * (1 + 0.04 * np.sin(th * 40 + 3 * n) * smoothstep(0.4, 0.9, r))[..., None] * (1 + 0.05 * n)[..., None]
    cv.put(sub, cov, col, 4.0 * np.sqrt(np.clip(1 - (r / rim) ** 2, 0, 1)), 0.42)


def paint_tuft(cv, rng, rect):
    """A tuft from the side: thin curved stems out of one foot, yellow going rusty brown downward, a cap on each:
    olive gills under a yellow dome, orange on top; the back ones dimmer."""
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 4.0])
    H = rect[3] - rect[1] - 10.0
    stems = []
    for i in range(17):
        u = (i + rng.uniform(0.1, 0.9)) / 17 * 2 - 1
        stems.append((abs(u) + rng.uniform(0, 0.5), u))
    for depth, u in sorted(stems, reverse=True):  # the outer and lower ones first
        k = 0.72 + 0.28 * rng.random() if depth > 0.8 else 1.0
        a0 = u * 0.5 + rng.normal(0, 0.06)
        ln = H * (0.9 - 0.5 * abs(u) ** 1.2) * rng.uniform(0.7, 1.0)
        p, a = foot + np.array([u * 16.0, 0.0]), a0
        n = 12
        for j in range(n):
            f = j / n
            q = p + _dir(a) * ln / n
            ca, cb = (_mix(rgb(142, 92, 44), rgb(222, 200, 112), min(1.0, (f + d) * 1.4)) * k for d in (0.0, 1 / n))
            cv.capsule(p, q, 1.5 - 0.3 * f, 1.5 - 0.3 * (f + 1 / n), ca, cb, hamp=1.4, rough=0.6, shade=0.3, hbase=0.5)
            a += u * 0.04 + rng.normal(0, 0.03)  # bending out and up from the crowd
            p = q
        w = rng.uniform(8.0, 13.0) * (1 - 0.2 * abs(u))
        if not _inside(p, rect, w + 5):
            continue
        side = _dir(a + math.pi / 2)
        gill = rgb(132, 128, 72) * k
        cv.capsule(p - side * w * 0.8, p + side * w * 0.8, 2.2, 2.2, gill, gill, hamp=0.8, rough=0.7, hbase=0.8)
        top = p + _dir(a) * 3.2
        cv.capsule(top - side * w * 0.72, top + side * w * 0.72, 4.6, 4.6, YELLOW * k, YELLOW * k * 0.94, hamp=2.4, rough=0.42, shade=0.12, hbase=1.2)
        cv.capsule(top + _dir(a) * 1.8 - side * w * 0.3, top + _dir(a) * 1.8 + side * w * 0.3, 3.2, 3.2, ORANGE * k, ORANGE * k, hamp=1.6, rough=0.42,
                   shade=0.1, hbase=2.6)


def build_textures():
    rng = np.random.default_rng(9301)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_litter(cv, rng, LITTER[0], SPAN[0], False, {"beech": 0.5, "oak": 0.32, "maple": 0.18})
    paint_litter(cv, rng, LITTER[1], SPAN[1], False, {"beech": 0.2, "oak": 0.62, "maple": 0.18})
    paint_litter(cv, rng, LITTER[2], SPAN[2], False, {"beech": 0.8, "oak": 0.12, "maple": 0.08})
    paint_litter(cv, rng, LITTER[3], SPAN[3], True, {"beech": 0.6, "oak": 0.4})
    paint_litter(cv, rng, LITTER[4], SPAN[4], True, {"beech": 0.35, "oak": 0.65})
    paint_branch_bark(cv, rng, BRANCH_BARK)
    paint_roots(cv, rng, ROOTS)
    paint_log_bark(cv, rng, LOG_BARK)
    paint_frond(cv, rng, FRONDS[0], rgb(52, 108, 34), rgb(122, 172, 60))
    paint_frond(cv, rng, FRONDS[1], rgb(66, 120, 36), rgb(144, 186, 66))
    paint_twigs(cv, rng, TWIGS[0], 3)
    paint_twigs(cv, rng, TWIGS[1], 2)
    for rect in FUNGI_SIDE:
        paint_tuft(cv, rng, rect)
    for i, rect in enumerate(CAPS):
        paint_cap(cv, rng, rect, (0.0, 0.25, 0.55, 0.9)[i])
    paint_log_end(cv, rng, LOG_END)
    # (Last, and with a generator of their own, so that every cell above stays as it was painted.)
    rng = np.random.default_rng(9302)
    paint_sawn_bark(cv, rng)
    paint_end_rings(cv, rng, END_RINGS)
    paint_moss(cv, rng, MOSS)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def huv(rect, fl, fa, inset=2.0):
    """UV in a cell that lies along X: `fl` along it from its left edge, `fa` across it from its top."""
    x0, y0, x1, y1 = rect[0] + inset, rect[1] + inset, rect[2] - inset, rect[3] - inset
    return ((x0 + (x1 - x0) * fl) / SIZE, (y0 + (y1 - y0) * fa) / SIZE)


def weld(mb):
    """One vertex where quads and strips share a point; no flat triangles; every face towards its shading normals."""
    seen, remap, verts = {}, [], []
    for v in mb.verts:
        k = tuple(round(c, 5) for c in v)
        if k not in seen:
            seen[k] = len(verts)
            verts.append(v)
        remap.append(seen[k])
    mb.verts = verts
    tris = [tuple(remap[i] for i in t) for t in mb.tris]
    keep = []
    for i, t in enumerate(tris):
        if len(set(t)) == 3:
            a, b, c = (np.array(verts[j]) for j in t)
            if np.linalg.norm(np.cross(b - a, c - a)) > 1e-9:
                keep.append(i)
    mb.tris, mb.uvs, mb.nrm = [tris[i] for i in keep], [mb.uvs[i] for i in keep], [mb.nrm[i] for i in keep]
    for i, t in enumerate(mb.tris):
        a, b, c = (np.array(mb.verts[j]) for j in t)
        if np.dot(np.cross(b - a, c - a), np.sum(mb.nrm[i], axis=0)) < 0:
            mb.tris[i], mb.uvs[i], mb.nrm[i] = t[::-1], mb.uvs[i][::-1], mb.nrm[i][::-1]
    return mb


def build_litter(seed, k, far=False):
    """The drift LITTER[k], flat on the ground: an inner octagon a centimetre or two up, an outer one out at the
    cell's edge and under the ground, so that the leaves at the rim run into the ground whatever its lie. The far
    twin: the cell on one quad."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    rect, span = LITTER[k], SPAN[k]
    half = span * 0.5
    uv = lambda p: cell_uv(rect, 0.5 + p[0] / span, 0.5 + p[2] / span, inset=1.0)
    if far:
        pts = [np.array([sx * half, 0.012, sz * half]) for sx, sz in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
        mb.quad(pts, [uv(p) for p in pts], [UP] * 4)
        return mb
    a0 = rng.uniform(0, 6.28)
    inner, outer = [], []
    for i in range(8):
        a = a0 + 2 * math.pi * (i + rng.uniform(-0.15, 0.15)) / 8
        r = half * rng.uniform(0.8, 0.86)
        inner.append(np.array([r * math.cos(a), rng.uniform(0.012, 0.02), r * math.sin(a)]))
        a = a0 + 2 * math.pi * (i + 0.5) / 8
        outer.append(np.array([half * 0.99 * math.cos(a), -rng.uniform(0.028, 0.04), half * 0.99 * math.sin(a)]))
    ni = [unit(UP + rng.normal(0, 0.05, 3) * np.array([1, 0, 1])) for _ in inner]
    no = [unit(UP + unit(p * np.array([1, 0, 1])) * 0.22) for p in outer]
    ii, io = [mb.vert(p) for p in inner], [mb.vert(p) for p in outer]
    for i in range(1, 7):  # the middle
        t = (0, i + 1, i)
        mb.tri([ii[j] for j in t], [uv(inner[j]) for j in t], [ni[j] for j in t])
    for i in range(8):  # the rim
        j = (i + 1) % 8
        mb.tri((ii[i], ii[j], io[i]), (uv(inner[i]), uv(inner[j]), uv(outer[i])), (ni[i], ni[j], no[i]))
        mb.tri((ii[j], io[j], io[i]), (uv(inner[j]), uv(outer[j]), uv(outer[i])), (ni[j], no[j], no[i]))
    return mb


def end_cap(mb, ids, axis, deep, floor=None):
    """Close a tube's end ring with LOG_END: a fan to a point `deep` back inside it (the break is hollowed)."""
    pts = [np.array(mb.verts[i]) for i in ids]
    c = np.mean(pts, axis=0)
    axis = unit(axis)
    cc = c - axis * deep
    if floor is not None:
        cc[1] = max(cc[1], floor + 0.02)
    e1 = unit(np.cross(axis, UP if abs(axis[1]) < 0.9 else XAX))
    e2 = np.cross(axis, e1)
    rmax = max(np.linalg.norm(p - c) for p in pts) + 1e-9
    uvs = [cell_uv(LOG_END, 0.5 + 0.46 * np.dot(p - c, e1) / rmax, 0.5 + 0.46 * np.dot(p - c, e2) / rmax) for p in pts]
    n = len(ids)
    for j in range(n):
        k = (j + 1) % n
        i3 = [mb.vert(pts[j]), mb.vert(pts[k]), mb.vert(cc)]
        mb.tri(i3, (uvs[j], uvs[k], cell_uv(LOG_END, 0.5, 0.5)), (unit(axis + unit(pts[j] - c) * 0.5), unit(axis + unit(pts[k] - c) * 0.5), axis))


def stub(mb, rng, base, d, r, ln, sides=5, cap=True):
    """A snapped bough: a short thick tube from `base` along `d`, swelling into what it grew from, its end jagged
    and capped with torn wood."""
    d = unit(d)
    bend = unit(np.cross(d, UP if abs(d[1]) < 0.9 else XAX)) * rng.normal(0, 0.06) * ln
    pts = [np.asarray(base, float), base + d * ln * 0.45 + bend * 0.5, base + d * ln + bend]
    if cap:
        tube(mb, pts, [r * 1.3, r, r * 0.86], sides, BRANCH_BARK, 1.8, twist=0.6, v0=rng.uniform(0, 2))
    else:  # (a far twin's: one length of it)
        tube(mb, [pts[0], pts[2]], [r * 1.3, r * 0.86], sides, BRANCH_BARK, 1.8, v0=rng.uniform(0, 2))
    ids = list(range(len(mb.verts) - sides, len(mb.verts)))
    for i in ids:  # the break: splinters left standing
        mb.verts[i] = tuple(np.array(mb.verts[i]) + d * rng.uniform(-0.02, 0.5) * r * 2)
    if cap:
        end_cap(mb, ids, d, r * 0.9)
    return pts[-1]


def trunk(mb, rng, ts, ctr, rad, sides, u0, u1, sink, jag0=0.0, jag1=0.0, lump=0.05):
    """A fallen trunk along X through ctr(t), t = 0..1, in LOG_BARK: U from u0 to u1 along it, V once round, the
    seam underneath (and the moss on top). Nothing goes below -sink: its underside lies flat in the ground. `jag0`,
    `jag1`: that end is snapped: every other vertex of its ring is left standing as much as that further out."""
    ph = rng.uniform(0, 6.28, 3)
    rings = []
    for i, t in enumerate(ts):
        c, rr = ctr(t), rad(t)
        ids, nr, us = [], [], []
        for j in range(sides):
            a = 2 * math.pi * j / sides
            d = -UP * math.cos(a) + ZAX * math.sin(a)  # (j = 0: underneath)
            k = 1 + lump * math.sin(2 * a + t * 5 + ph[0]) + 0.6 * lump * math.sin(3 * a + t * 11 + ph[1])
            p = c + d * rr * k
            u = u0 + (u1 - u0) * t
            if i == 0 and jag0:
                out = rng.uniform(0.0, 1.0) * (1.0 if j % 2 else 0.25) * jag0
                p[0] -= out
                u -= 0.5 * out / (ts[1] - ts[0]) * abs(u1 - u0) / abs(ctr(1)[0] - ctr(0)[0]) * (ts[1] - ts[0])
            if i == len(ts) - 1 and jag1:
                out = rng.uniform(0.0, 1.0) * (1.0 if j % 2 else 0.25) * jag1
                p[0] += out
            p[1] = max(p[1], -sink)
            ids.append(mb.vert(p))
            nr.append(d)
            us.append(float(np.clip(u, 0.0, 1.0)))
        rings.append((ids, nr, us))
    for (ia, na, ua), (ib, nb, ub) in zip(rings, rings[1:]):
        for j in range(sides):
            k = (j + 1) % sides
            va, vb = j / sides, (j + 1) / sides
            mb.tri((ia[j], ia[k], ib[k]), (huv(LOG_BARK, ua[j], va), huv(LOG_BARK, ua[k], vb), huv(LOG_BARK, ub[k], vb)), (na[j], na[k], nb[k]))
            mb.tri((ia[j], ib[k], ib[j]), (huv(LOG_BARK, ua[j], va), huv(LOG_BARK, ub[k], vb), huv(LOG_BARK, ub[j], va)), (na[j], nb[k], nb[j]))
    return rings


def root_plate(mb, rng, c, R, sink, far=False):
    """The root plate of a tree that fell towards +X: ROOTS on a dished disc standing on edge at `c`, bulging away
    from the trunk, its foot cut off at the ground; and on two flat cards turned a little either way, for its depth."""
    up = unit(UP - XAX * 0.12)  # leaning back a little past upright
    out = unit(-XAX - UP * 0.12)

    def grounded(p):  # slide a point up the plate until it is out of the ground
        return p + up * ((-sink - p[1]) / up[1]) if p[1] < -sink else p

    def card(side, off):
        pts = [grounded(c + out * off + side * sx * R + up * sy * R) for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        uv = [cell_uv(ROOTS, 0.5 + np.dot(p - c, side) / (2 * R), 0.5 + np.dot(p - c, up) / (2 * R)) for p in pts]
        mb.quad(pts, uv, [unit(out * 0.8 + unit(p - c) * 0.4 + UP * 0.3) for p in pts])

    if far:
        card(ZAX, 0.1)
        return
    n = 10
    a0 = rng.uniform(0, 6.28)
    cc = c + out * 0.3 * R
    rim = []
    for i in range(n):
        a = a0 + 2 * math.pi * i / n
        r = R * rng.uniform(0.9, 1.0)
        rim.append(grounded(c + (ZAX * math.cos(a) + up * math.sin(a)) * r + out * rng.uniform(-0.1, 0.08) * R))
    uv = lambda p: cell_uv(ROOTS, 0.5 + np.dot(p - c, ZAX) / (2 * R), 0.5 + np.dot(p - c, up) / (2 * R))
    nr = lambda p: unit(out * 0.7 + unit(p - c + 1e-6) * 0.45 + UP * 0.3)
    ic, ir = mb.vert(cc), [mb.vert(p) for p in rim]
    for i in range(n):
        j = (i + 1) % n
        mb.tri((ic, ir[i], ir[j]), (uv(cc), uv(rim[i]), uv(rim[j])), (nr(cc), nr(rim[i]), nr(rim[j])))
    for yaw in (0.55, -0.5):
        card(unit(ZAX * math.cos(yaw) + XAX * math.sin(yaw)), 0.04)


def build_deadlog(seed, kind, far=False):
    """kind 0: a trunk that snapped off: 7.4 m of it and its fork, the butt (-X) splintered, two broken limbs at the
    top, stubs of boughs. kind 1: a windthrown tree, 6.4 m: its root plate (-X) on edge, holding that end up; the
    top snapped off. The far twin: the trunk in five sides and three lengths, the plate on a card."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    ph = rng.uniform(0, 6.28, 3)
    sink = 0.07
    if kind == 0:
        L, r0, r1, lift = 7.4, 0.34, 0.23, 0.0
        flare = lambda t: 1.0
    else:
        L, r0, r1, lift = 6.4, 0.3, 0.2, 0.52
        flare = lambda t: 1 + 0.6 * (1 - smoothstep(0.0, 0.15, t)) ** 1.5
    plain = lambda t: (r0 + (r1 - r0) * t) * (1 + 0.04 * math.sin(t * 9 + ph[0]))
    rad = lambda t: plain(t) * flare(t)
    ctr = lambda t: np.array([-L / 2 + L * t, plain(t) * 0.86 - 0.03 + lift * max(0.0, 1 - t / 0.6) ** 1.7 + 0.03 * math.sin(t * 7 + ph[1]),
                              0.2 * math.sin(t * 2.2 + ph[2]) * (1 - t) - 0.1 * math.sin(ph[2])])
    if far:
        ts, sides = [0.0, 0.33, 0.66, 1.0], 5
    else:
        ts, sides = ([0.0, 0.07, 0.17, 0.3, 0.44, 0.58, 0.72, 0.85, 0.94, 1.0] if kind == 0 else [0.0, 0.06, 0.14, 0.26, 0.4, 0.55, 0.7, 0.83, 0.93, 1.0]), 12
    if kind == 0:
        rings = trunk(mb, rng, ts, ctr, rad, sides, 0.0, 1.0, sink, jag0=0.0 if far else 0.5)
    else:
        rings = trunk(mb, rng, ts, ctr, rad, sides, 0.9, 0.0, sink, jag1=0.0 if far else 0.45)
    surf = lambda t, d: ctr(t) + unit(d * np.array([0, 1, 1])) * rad(t) * 0.55
    if kind == 0:
        if not far:
            end_cap(mb, rings[0][0], -XAX, 0.4, floor=-sink)
        # the fork: two limbs, snapped a little way out
        for d, r, ln in (((1.0, 0.1, 0.5), 0.155, 1.15), ((1.0, 0.34, -0.42), 0.13, 0.8)):
            stub(mb, rng, ctr(0.97) + unit(np.array(d) * np.array([0, 1, 1])) * rad(1.0) * 0.4, d, r, ln, sides=3 if far else 6, cap=not far)
        if far:
            stub(mb, rng, surf(0.3, np.array((0.25, 0.8, 0.55))), (0.25, 0.8, 0.55), 0.1, 0.6, sides=3, cap=False)
            return mb
        end_cap(mb, rings[-1][0], XAX, 0.05)
        for t, d, r, ln in ((0.3, (0.25, 0.8, 0.55), 0.1, 0.6), (0.58, (0.2, 0.45, -0.85), 0.09, 0.8), (0.8, (0.3, 0.9, 0.25), 0.07, 0.4)):
            stub(mb, rng, surf(t, np.array(d)), d, r, ln)
    else:
        root_plate(mb, rng, ctr(0.0) - XAX * 0.02, 1.15, sink, far)
        if far:
            return mb
        end_cap(mb, rings[-1][0], XAX, 0.35, floor=-sink)
        for t, d, r, ln in ((0.5, (0.3, 0.7, -0.6), 0.095, 0.7), (0.74, (0.3, 0.6, 0.75), 0.075, 0.5)):
            stub(mb, rng, surf(t, np.array(d)), d, r, ln)
    return mb


def twig_cards(mb, rng, base, d, ln):
    """A spray of bare twigs at a branch's end: two cards crossed along `d`, one lying nearly flat, one standing."""
    rect = TWIGS[int(rng.integers(2))]
    d = unit(np.asarray(d, float) * np.array([1, 0.35, 1]) + UP * 0.08)
    flat = unit(np.cross(UP, d))
    w = ln * (rect[3] - rect[1]) / (rect[2] - rect[0])
    for roll in (rng.uniform(-0.3, 0.3), rng.choice((-1, 1)) * rng.uniform(0.55, 0.85)):
        side = unit(flat * math.cos(roll) + np.cross(d, flat) * math.sin(roll))
        pts = [base - side * w / 2, base + side * w / 2, base + d * ln + side * w / 2, base + d * ln - side * w / 2]
        pts = [np.array([p[0], max(p[1], 0.006), p[2]]) for p in pts]
        f = (0.0, 1.0) if rng.random() < 0.5 else (1.0, 0.0)
        nn = unit(np.cross(d, side))
        nn = nn if nn[1] > 0 else -nn
        mb.quad(pts, [huv(rect, 0, f[0]), huv(rect, 0, f[1]), huv(rect, 1, f[1]), huv(rect, 1, f[0])], [unit(nn + UP * 0.6)] * 4)


def build_branch(seed, L, r0, nfork, far=False):
    """A dead branch lying along X, the thick snapped end at -X: crooked, tapering, its forks spread on the ground
    or held a little off it, bare twigs at their ends. The far twin: three-sided, without the twigs."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    ph = rng.uniform(0, 6.28, 3)
    n = 3 if far else 6
    rad = lambda t: r0 * (1 - 0.62 * t)
    arch = rng.uniform(0.02, 0.06)  # it does not lie flat: a bow in it holds part of it off the ground
    P = lambda t: np.array([-L / 2 + L * 0.9 * t, rad(t) * 0.8 + arch * math.sin(math.pi * min(1.0, t * 1.25)) ** 2,
                            L * 0.04 * (math.sin(2.3 * t + ph[0]) + 0.5 * math.sin(5.1 * t + ph[1]))])
    pts = [P(i / n) for i in range(n + 1)]
    if not far:
        pts = [pts[0]] + [p + np.array([0, 0, rng.normal(0, 0.012 * L)]) for p in pts[1:-1]] + [pts[-1]]
    sides = 3 if far else 5
    tube(mb, pts, [rad(i / n) for i in range(n + 1)], sides, BRANCH_BARK, 1.6, twist=0.5, v0=rng.uniform(0, 2))
    if not far:
        ids = list(range(sides))
        for i in ids:
            mb.verts[i] = tuple(np.array(mb.verts[i]) - XAX * rng.uniform(0.0, 1.6) * r0)
        end_cap(mb, ids, -XAX, r0 * 0.8)
        twig_cards(mb, rng, pts[-1], pts[-1] - pts[-2], min(L * 0.2, 0.6))
    for k in range(min(nfork, 2) if far else nfork):
        t0 = (0.22 + 0.55 * (k + rng.uniform(0.2, 0.8)) / nfork)
        i = min(int(t0 * n), n - 1)
        base = _mix(pts[i], pts[i + 1], t0 * n - i)
        along = unit(pts[i + 1] - pts[i])
        yaw = (1 if k % 2 else -1) * rng.uniform(0.35, 0.7)
        d = np.array([along[0] * math.cos(yaw) - along[2] * math.sin(yaw), rng.uniform(0.0, 0.16), along[0] * math.sin(yaw) + along[2] * math.cos(yaw)])
        ln = L * (1 - t0) * rng.uniform(0.45, 0.75)
        r = rad(t0) * 0.62
        mid = base + unit(d) * ln * 0.5 + np.array([0, 0, rng.normal(0, 0.03 * ln)])
        tip = base + unit(d * np.array([1, 0.4, 1])) * ln
        tip[1] = max(r * 0.5, min(tip[1], 0.12))
        if far:
            tube(mb, [base, tip], [r, r * 0.45], 3, BRANCH_BARK, 1.6)
        else:
            tube(mb, [base, mid, tip], [r, r * 0.72, r * 0.42], 4, BRANCH_BARK, 1.6, twist=0.5, v0=rng.uniform(0, 2))
            twig_cards(mb, rng, tip, tip - mid, min(ln * 0.45, 0.6))
    lo = min(v[1] for v in mb.verts)
    mb.verts = [(x, y - lo - 0.012, z) for x, y, z in mb.verts]  # pressed a centimetre into the ground
    return mb


def build_malefern(seed, size, nin, nout, far=False):
    """A shuttlecock: fronds rising steeply from one crown and arching out and over at their tips, the inner ones
    the more upright; each a strip of four quads along the frond. The far twin: six fronds, a quad each, wider."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, 6.28)
    nseg = 1 if far else 4
    for i in range(nin + nout):
        inner = i < nin
        az = a0 + 2 * math.pi * ((i + rng.uniform(-0.2, 0.2)) / nin if inner else (i + 0.5 + rng.uniform(-0.2, 0.2)) / nout)
        out = np.array([math.cos(az), 0, math.sin(az)])
        tang = np.array([-math.sin(az), 0, math.cos(az)])
        ln = rng.uniform(0.86, 1.0) * (0.84 if inner else 1.0)
        e0 = math.radians(rng.uniform(78, 87) if inner else rng.uniform(64, 76))  # at the crown
        e1 = math.radians(rng.uniform(22, 45) if inner else rng.uniform(-24, 8))  # at the tip
        if far:
            e0 = e1 = math.radians(rng.uniform(52, 66))
        rect = FRONDS[int(rng.integers(2))]
        w = ln * (rect[3] - rect[1]) / (rect[2] - rect[0]) * (1.6 if far else 1.05)
        roll = rng.normal(0, 0.25)
        p = out * rng.uniform(0.01, 0.04 if inner else 0.07)
        flip = rng.random() < 0.5
        rows = [(p.copy(), tang * w, 0.0)]
        for s in range(nseg):
            f = (s + 1) / nseg
            e = e0 + (e1 - e0) * ((s + 0.5) / nseg) ** 1.7
            p = p + (out * math.cos(e) + UP * math.sin(e)) * ln / nseg
            side = unit(tang * math.cos(roll * f) + np.cross(out, tang) * math.sin(roll * f)) * w
            rows.append((p.copy(), side, f))
        for (ca, sa, fa), (cb, sb, fb) in zip(rows, rows[1:]):
            pts = [ca - sa / 2, ca + sa / 2, cb + sb / 2, cb - sb / 2]
            v = (0.0, 1.0) if flip else (1.0, 0.0)
            mb.quad(pts, [huv(rect, fa, v[0]), huv(rect, fa, v[1]), huv(rect, fb, v[1]), huv(rect, fb, v[0])], [ground_normal(q) for q in pts])
    return fit(mb, size)


def build_fungi(seed, size, ncap, far=False):
    """A tuft of sulphur tuft: its stems and outer caps on two crossed cards, and over them a crowd of caps, each a
    shallow cone, the middle ones highest, tilted outward. The far twin: the cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    W, H = size[0], size[1]
    a0 = rng.uniform(0, math.pi)
    for i in range(2):
        az = a0 + i * math.pi / 2 + rng.normal(0, 0.15)
        side = np.array([math.cos(az), 0, math.sin(az)]) * W
        rect = FUNGI_SIDE[i]
        pts = [-side / 2, side / 2, side / 2 + UP * H * 0.96, -side / 2 + UP * H * 0.96]
        mb.quad(pts, [cell_uv(rect, 0, 0), cell_uv(rect, 1, 0), cell_uv(rect, 1, 1), cell_uv(rect, 0, 1)], [ground_normal(p) for p in pts])
    if far:
        return fit(mb, size)
    for k in range(ncap):
        rr = math.sqrt((k + 0.5) / ncap)
        th = a0 + k * 2.39996 + rng.normal(0, 0.2)
        out = np.array([math.cos(th), 0, math.sin(th)])
        r = rng.uniform(0.02, 0.031) * (1 - 0.2 * rr)
        c = out * rr * (W * 0.5 - 0.035) + UP * H * (0.95 - 0.6 * rr ** 1.5) * rng.uniform(0.88, 1.0)
        axis = unit(UP + out * rr * rng.uniform(0.25, 0.6) + rng.normal(0, 0.08, 3))
        e1 = unit(np.cross(axis, XAX if abs(axis[0]) < 0.9 else ZAX))
        e2 = np.cross(axis, e1)
        rect = CAPS[int(rng.integers(4))]
        apex = c + axis * r * 0.5
        ia = mb.vert(apex)
        rim, ruv, rn = [], [], []
        b0 = rng.uniform(0, 6.28)
        for j in range(6):
            b = b0 + j * math.pi / 3
            dd = e1 * math.cos(b) + e2 * math.sin(b)
            rim.append(mb.vert(c + dd * r - axis * r * 0.15))
            ruv.append(cell_uv(rect, 0.5 + 0.47 * math.cos(b), 0.5 + 0.47 * math.sin(b)))
            rn.append(unit(axis * 0.55 + dd * 0.8))
        for j in range(6):
            j2 = (j + 1) % 6
            mb.tri((ia, rim[j], rim[j2]), (cell_uv(rect, 0.5, 0.5), ruv[j], ruv[j2]), (axis, rn[j], rn[j2]))
    lo = min(v[1] for v in mb.verts)
    mb.verts = [(x, y - lo, z) for x, y, z in mb.verts]
    return mb


# ----------------------------------------------------------------------------------------------
# geometry: stumps, sawn logs and roots (the woods' stump and log; the trail's "Roots" and "Log pile")
# ----------------------------------------------------------------------------------------------
# The game narrows a trail obstacle's model (its Z) to the gap in the trees: core/scenery.h kObstacleHalf over the
# 1.1 m the models are made to. The two obstacles here are built as they will stand in the game (a round stump, the
# bark's furrows in proportion) and then widened by as much, so that narrowed again they come out true.
NARROW = 0.7 / 1.1
PROFILES = {"roots": [0, 0.06, 0.03, 0.08, 0.03, 0.06, 0], "logs": [0, 0.14, 0.32, 0.46, 0.32, 0.14, 0]}  # core/obstacle.cpp: the riding line, each metre


def line_y(profile, x):
    """The riding line's height x metres in (as game/blender/biomes.py line_z)."""
    if x <= 0 or x >= len(profile) - 1:
        return 0.0
    i = int(x)
    return profile[i] + (profile[i + 1] - profile[i]) * (x - i)


def hdir(a):
    return XAX * math.cos(a) + ZAX * math.sin(a)


def strip_uv(rect, fu, s, vper):
    """UV in a bark strip, as build_utah.tube's: `fu` round it, `s` metres along it (V turns back every `vper`)."""
    x0, y0, x1, y1 = rect[0] + 1.0, rect[1] + 2.0, rect[2] - 1.0, rect[3] - 2.0
    m = (s / vper) % 2.0
    return ((x0 + (x1 - x0) * fu) / SIZE, (y1 - (y1 - y0) * (m if m <= 1 else 2 - m)) / SIZE)


def loft(mb, rings, ss, rect, vper):
    """A skin over closed rings of points (each as many, in step) in a bark strip: U once round, V `ss[i]` metres along
    at ring i (a ring wherever V turns back). Smooth normals from the surface itself. Returns the rings' vertices."""
    P = np.array(rings, float)
    n, sides = P.shape[:2]
    N = np.cross(np.roll(P, -1, 1) - np.roll(P, 1, 1), np.gradient(P, axis=0))
    out = P - P.mean(1, keepdims=True)
    if np.sum(N * out) < 0:
        N = -N
    ln = np.linalg.norm(N, axis=2, keepdims=True)
    N = np.where(ln > 1e-9, N / np.maximum(ln, 1e-12), out / (np.linalg.norm(out, axis=2, keepdims=True) + 1e-12))
    ids = [[mb.vert(p) for p in ring] for ring in P]
    for i in range(n - 1):
        for j in range(sides):
            k = (j + 1) % sides
            q = [(ids[i][j], strip_uv(rect, j / sides, ss[i], vper), N[i][j]), (ids[i][k], strip_uv(rect, (j + 1) / sides, ss[i], vper), N[i][k]),
                 (ids[i + 1][k], strip_uv(rect, (j + 1) / sides, ss[i + 1], vper), N[i + 1][k]),
                 (ids[i + 1][j], strip_uv(rect, j / sides, ss[i + 1], vper), N[i + 1][j])]
            for t in ((0, 1, 2), (0, 2, 3)):
                mb.tri(*zip(*[q[x] for x in t]))
    return ids


def sawn_cap(mb, rim, axis, fracs=(0.55,), dish=0.0):
    """Close a ring of points with sawn end grain (END_RINGS, unrolled: U round the pith, V out from it): rings of
    quads in from the rim at `fracs` of its radius, then a fan to the pith, `dish` metres out along `axis`."""
    rim = np.array(rim, float)
    c, axis, sides = rim.mean(0), unit(axis), len(rim)
    layers = [(1.0, rim)] + [(f, c + (rim - c) * f + axis * dish * (1 - f)) for f in fracs]
    uv = lambda fu, f: cell_uv(END_RINGS, fu, 1.0 - f)
    lay = [(f, [mb.vert(p) for p in pts]) for f, pts in layers]
    for (fa, ia), (fb, ib) in zip(lay, lay[1:]):
        for j in range(sides):
            k = (j + 1) % sides
            ua, ub = j / sides, (j + 1) / sides
            mb.tri((ia[j], ia[k], ib[k]), (uv(ua, fa), uv(ub, fa), uv(ub, fb)), (axis, axis, axis))
            mb.tri((ia[j], ib[k], ib[j]), (uv(ua, fa), uv(ub, fb), uv(ua, fb)), (axis, axis, axis))
    f, ia = lay[-1]
    ic = mb.vert(c + axis * dish)
    for j in range(sides):
        k = (j + 1) % sides
        mb.tri((ia[j], ia[k], ic), (uv(j / sides, f), uv((j + 1) / sides, f), uv((j + 0.5) / sides, 0.0)), (axis, axis, axis))


def spline(pts, per):
    """A smooth line through `pts` (Catmull-Rom; rows of any width: a root's are x, y, z and its radius), `per` to a
    span (or a list: so many to each)."""
    P = [np.asarray(p, float) for p in pts]
    out = []
    for i in range(len(P) - 1):
        p0, p1, p2, p3 = P[max(i - 1, 0)], P[i], P[i + 1], P[min(i + 2, len(P) - 1)]
        n = per if isinstance(per, int) else per[i]
        for k in range(n):
            t = k / n
            out.append(0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t + (3 * p1 - p0 - 3 * p2 + p3) * t ** 3))
    out.append(P[-1])
    return out


def root(mb, rng, pts, sides, per=2, floor=-0.08, segs=0):
    """A root through `pts` (x, y, z, radius), in BRANCH_BARK, its grain winding round it as a root's does. It starts
    inside what it grows from and ends under the ground, so neither end is closed; nothing goes below `floor`."""
    q = spline(pts, per)
    if segs:  # (that many lengths of it, evenly along the curve)
        q = [q[int(round(i * (len(q) - 1) / segs))] for i in range(segs + 1)]
    n0 = len(mb.verts)
    tube(mb, [p[:3] for p in q], [max(p[3], 0.006) for p in q], sides, BRANCH_BARK, ROOT_VPER, twist=rng.uniform(1.5, 4.0) * rng.choice((-1, 1)),
         v0=rng.uniform(0, 3))
    for i in range(n0, len(mb.verts)):
        x, y, z = mb.verts[i]
        mb.verts[i] = (x, max(y, floor), z)


def drape(mb, grid, lift=0.007):
    """A fleece of moss (MOSS, cut out by the atlas) lying on a skin: `grid`, rows of (point, normal) taken at the
    skin's own vertices, so that it lies on its facets; the moss stands `lift` off it."""
    nu, nv = len(grid) - 1, len(grid[0]) - 1
    ids = [[mb.vert(np.asarray(p, float) + unit(n) * lift) for p, n in row] for row in grid]
    uv = lambda i, j: cell_uv(MOSS, i / nu, j / nv)
    for i in range(nu):
        for j in range(nv):
            c = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            for t in ((0, 1, 2), (0, 2, 3)):
                mb.tri([ids[c[x][0]][c[x][1]] for x in t], [uv(*c[x]) for x in t], [grid[c[x][0]][c[x][1]][1] for x in t])


def stump(mb, rng, c, r, h, lobes, sides=12, far=False, moss=None):
    """A felled tree's stump at `c`: the bole in STUMP_BARK, spreading at its foot and drawn out into buttresses towards
    its roots (`lobes`: each the way it runs, how strongly, how wide, radians); the foot goes under the ground. The top
    was sawn: not quite level, end grain (END_RINGS), and across it, off the middle, the hinge the tree tore from as it
    went over: a low ragged ridge of splintered wood. `moss`: the side (which of its `sides`) a fleece of moss hangs
    down from the rim."""
    c = np.asarray(c, float)
    ph = rng.uniform(0, 6.28, 4)
    lean = rng.uniform(0, 6.28)  # the way the cut slopes

    def swell(a):
        return min(1.3, sum(w * math.exp(-((((a - al + math.pi) % (2 * math.pi)) - math.pi) / wd) ** 2) for al, w, wd in lobes))

    def rad(a, t):
        foot = 1 + 0.5 * (1 - smoothstep(0.0, 0.6, t)) ** 2 + 0.55 * swell(a) * (1 - smoothstep(0.0, 0.8, t)) ** 1.6
        return r * foot * (1 + 0.05 * math.sin(2 * a + ph[0]) + 0.035 * math.sin(3 * a + 4 * t + ph[1]) + 0.02 * math.sin(5 * a + ph[2]))

    def top(a, rho=1.0):  # the cut's height, rho of the way out from the pith
        return h * (1 + rho * (0.05 * math.cos(a - lean) + 0.015 * math.sin(3 * a + ph[3])))

    def surf(a, y):  # a point of the bole's side and the way it faces
        d = hdir(a)
        return c + d * rad(a, y / h) + UP * y, unit(d + UP * 0.25)

    ts = (-1.0, 0.33, 1.0) if far else (-1.0, 0.0, 0.14, 0.33, 0.62, 1.0)
    rings, ss = [], []
    for t in ts:
        ring = []
        for j in range(sides):
            a = 2 * math.pi * j / sides
            if t < 0:  # under the ground, spreading still
                ring.append(c + hdir(a) * rad(a, 0.0) * 1.1 - UP * 0.07)
            else:
                ring.append(c + hdir(a) * rad(a, t) + UP * (top(a) if t == 1.0 else t * h))
        rings.append(ring)
        ss.append(0.03 if t < 0 else 0.1 + t * h)
    loft(mb, rings, ss, STUMP_BARK, STUMP_VPER)
    sawn_cap(mb, rings[-1], UP, fracs=() if far else (0.55,))
    if far:
        return surf
    # the hinge: a ridge square to the way the tree fell, a third of the way out from the pith
    fell = lean + rng.uniform(-0.4, 0.4)
    d, side = hdir(fell), hdir(fell + math.pi / 2)
    n, half = 4, 0.6 * r
    foot = lambda p: np.array([p[0], c[1] + top(math.atan2(p[2] - c[2], p[0] - c[0]), math.hypot(p[0] - c[0], p[2] - c[2]) / r) - 0.004, p[2]])
    row = []
    for i in range(n + 1):
        q = c + d * 0.36 * r + side * half * (2 * i / n - 1)
        hi = 0.0 if i in (0, n) else rng.uniform(0.012, 0.035)
        row.append((foot(q + d * 0.016), foot(q - d * 0.016), foot(q) + UP * hi + d * rng.normal(0, 0.004), rng.uniform(0.25, 0.75)))
    for (fa, ba, ta, va), (fb, bb, tb, vb) in zip(row, row[1:]):
        for (pa, pb), nn in (((fa, fb), unit(d + UP * 0.6)), ((ba, bb), unit(UP * 0.6 - d))):
            # (LOG_BARK's left end is torn wood, its fibres along U: here they stand)
            mb.quad([pa, pb, tb, ta], [huv(LOG_BARK, 0.03, va), huv(LOG_BARK, 0.03, vb), huv(LOG_BARK, 0.003, vb), huv(LOG_BARK, 0.003, va)], [nn] * 4)
    if moss is not None:
        cm = np.mean(rings[-1], axis=0)
        grid = []
        for j in (moss - 1, moss, moss + 1):
            j %= sides
            d = hdir(2 * math.pi * j / sides)
            rim = np.asarray(rings[-1][j])
            grid.append([(rings[-3][j], unit(d + UP * 0.25)), (rings[-2][j], unit(d + UP * 0.2)), (rim, unit(d + UP)), (cm + (rim - cm) * 0.62, UP)])
        drape(mb, grid)
    return surf


def stump_root(mb, rng, c, a, r, rr, reach, sides=5):
    """A root out from a stump's foot the way `a`: swelling where it leaves the bole, tapering, wandering a little,
    and down into the ground `reach` from the stump's middle."""
    d, side = hdir(a), hdir(a + math.pi / 2)
    w = rng.normal(0, 0.05)
    pts = [(*(c + d * 0.4 * r + UP * (0.08 + 1.6 * rr)), rr * 2.5), (*(c + d * 1.5 * r + UP * (0.02 + 0.9 * rr)), rr * 1.6),
           (*(c + d * (1.5 * r + 0.45 * (reach - 1.5 * r)) + side * w + UP * (0.25 * rr - 0.01)), rr * 1.1),
           (*(c + d * reach + side * w * 2.2 - UP * (0.06 + rr)), rr * 0.7)]
    root(mb, rng, pts, sides, per=4, segs=4)


def build_stump(seed, far=False):
    """The woods' stump (scattered along the trails): knee high, a forearm and a half through, four or five roots
    running out and under. The far twin: six sides, without the roots."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    r, h, n = 0.23, 0.43, 5
    az = [0.5 + 2 * math.pi * k / n + rng.uniform(-0.3, 0.3) for k in range(n)]
    rr = [rng.uniform(0.038, 0.058) for _ in range(n)]
    c = np.zeros(3)
    stump(mb, rng, c, r, h, [(a, q / 0.05, 0.3) for a, q in zip(az, rr)], sides=6 if far else 12, far=far, moss=4)
    if far:  # (within the 30 triangles of a far twin, game/tests/models_test.cpp: the bole and its spreading foot)
        return mb
    for k in range(n):
        stump_root(mb, rng, c, az[k], r, rr[k], r + rng.uniform(0.34, 0.46))
    return mb


def bark_log(mb, rng, ctr, rad, L, sides, rect, vper, sink=None, lump=0.04, jag=0.0, every=0.5):
    """A length of trunk through ctr(t), t = 0..1, `L` metres long, in a bark strip: U once round it (the seam
    underneath), V along. Nothing goes below -sink. `jag`: its far end is snapped, the ring's points left standing as
    much as that further out. Returns its rings' points (ring 0 the near end; point 0 underneath, point sides / 2 on
    top), their vertices, and surf(t, a): a point of its skin and the way it faces (a = 0 on top)."""
    ph = rng.uniform(0, 6.28, 3)
    cuts = sorted(set([0.0, L] + [k * vper for k in range(1, int(L / vper) + 1) if 0.12 < L - k * vper]))
    ss = []
    for a, b in zip(cuts, cuts[1:]):  # a ring wherever V turns back, and between them every so often
        n = max(1, int(round((b - a) / (vper * every))))
        ss += [a + (b - a) * i / n for i in range(n)]
    ss.append(L)
    ax = unit(ctr(1.0) - ctr(0.0))
    e2 = unit(np.cross(ax, -UP))

    def surf(t, a):
        d = UP * math.cos(a) + e2 * math.sin(a)
        k = 1 + lump * math.sin(2 * a + t * 5 + ph[0]) + 0.6 * lump * math.sin(3 * a + t * 11 + ph[1])
        return ctr(t) + d * rad(t) * k, d

    rings = []
    for i, s in enumerate(ss):
        ring = []
        for j in range(sides):
            p = surf(s / L, math.pi + 2 * math.pi * j / sides)[0]
            if jag and i == len(ss) - 1:
                p = p + ax * rng.uniform(0.0, 1.0) * (1.0 if j % 2 else 0.25) * jag
            if sink is not None:
                p[1] = max(p[1], -sink)
            ring.append(p)
        rings.append(ring)
    ids = loft(mb, rings, ss, rect, vper)
    return rings, ids, surf


def moss_on(mb, rings, i0, i1, j0, j1):
    """A fleece of moss on a log (bark_log's rings): over rings i0..i1 of it, points j0..j1 round it."""
    drape(mb, [[(rings[i][j], np.asarray(rings[i][j]) - np.mean(rings[i], axis=0)) for j in range(j0, j1 + 1)] for i in range(i0, i1 + 1)])


def build_log(seed, far=False):
    """The woods' log, 4 m along X: a length of a felled trunk left where it was cut up: sawn square at one end,
    snapped at the other where the tree broke as it fell; the stubs of two boughs; moss along its top. The far twin:
    four sides and two lengths (the bark once along it), one stub."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    L, r0, r1, sink = 4.0, 0.33, 0.27, 0.06
    ph = rng.uniform(0, 6.28, 2)
    rad = lambda t: (r0 + (r1 - r0) * t) * (1 + 0.03 * math.sin(t * 8 + ph[0]))
    ctr = lambda t: np.array([-L / 2 + L * t, rad(t) * 0.88 - 0.02, 0.05 * math.sin(t * 3.0 + ph[1]) - 0.02])
    rings, ids, surf = bark_log(mb, rng, ctr, rad, L, 4 if far else 12, STUMP_BARK, L if far else STUMP_VPER, sink=sink, jag=0.0 if far else 0.25)
    sawn_cap(mb, rings[0], -XAX, fracs=() if far else (0.55,))
    at = lambda t, d: surf(t, math.atan2(-d[2], d[1]))[0] - unit(np.array(d) * np.array([0, 1, 1])) * rad(t) * 0.45
    if far:
        sawn_cap(mb, rings[-1], XAX, fracs=())
        stub(mb, rng, at(0.66, (0.2, 0.75, -0.6)), (0.2, 0.75, -0.6), 0.085, 0.6, sides=3, cap=False)
        return mb
    end_cap(mb, ids[-1], XAX, 0.3, floor=-sink)
    for t, d, r, ln in ((0.66, (0.2, 0.75, -0.6), 0.085, 0.6), (0.3, (-0.15, 0.55, 0.8), 0.06, 0.34)):
        stub(mb, rng, at(t, d), d, r, ln)
    for i0, i1, j0, j1 in ((0, 1, 5, 7), (2, 3, 4, 6), (4, 5, 6, 8), (6, 7, 5, 7)):
        moss_on(mb, rings, i0, i1, j0, j1)
    return mb


def widen(mb):
    """From the game's proportions to the obstacle models' (see NARROW): Z wider, the normals such that, narrowed and
    turned as the game turns them (core/meshes.cpp Soup::append: by the same matrix), they come out square to the skin."""
    mb.verts = [(x, y, z / NARROW) for x, y, z in mb.verts]
    mb.nrm = [[tuple(unit((n[0], n[1], n[2] / NARROW))) for n in t] for t in mb.nrm]
    return mb


def build_obst_roots(seed):
    """The trail's "Roots": an old stump beside the trail (to the rider's left, -Z) and its roots across it, a rattle
    more than a climb. Each root crosses the middle of the trail at a metre mark with its top on the riding line there
    (PROFILES; game/tests/obstacle_test.cpp): it leaves the stump as a buttress, swelling where it does, tapers,
    wanders, lies half in the soil, and beyond the trail goes under it. The thin ones fork off the thick. X runs down
    the trail from 0 to 6 m."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    prof = PROFILES["roots"]
    R, H = 0.3, 0.5
    c = np.array([3.0, 0.0, -1.75 * NARROW])
    # (where it crosses, its radius there, how it bends)
    # (Thick enough to lie half in the soil with their tops up on the line: the model is set 4 cm over the trail's bed.)
    thick = [(1.0, 0.07, -0.5), (2.0, 0.045, 0.25), (3.0, 0.085, 0.2), (4.0, 0.045, -0.3), (5.0, 0.07, 0.45)]
    # (..., the root it forks from. Between the metre marks: no higher than half out of the soil, the line or no.)
    thin = [(0.45, 0.03, -0.2, 0), (5.6, 0.03, 0.2, 4), (2.55, 0.028, -0.1, 1), (3.6, 0.032, 0.3, 3)]
    back = [(-1.9, 0.05, 0.3), (-1.05, 0.04, 0.26), (-2.75, 0.045, 0.28)]  # away from the trail: (which way, radius, reach beyond the bole)
    ang = lambda x: math.atan2(-c[2], x - c[0])
    lobes = [(ang(x), r / 0.07, 0.26) for x, r, _ in thick] + [(a, r / 0.05, 0.3) for a, r, _ in back]
    stump(mb, rng, c, R, H, lobes, sides=14, moss=11)
    for a, r, reach in back:
        stump_root(mb, rng, c, a, R, r, 1.5 * R + reach)

    def beyond(x, r, bend, cy):  # across the line, and then down under the ground, steeply, while it is still thick
        k, z = 0.75 * bend, NARROW * rng.uniform(0.75, 1.1)
        return [(x, cy, 0.0, r), (x - k * 0.5, cy - 0.25 * r, 0.5 * z, r * rng.uniform(0.95, 1.15)), (x - k * 0.95, cy - 0.5 * r, 0.95 * z, r),
                (x - k * 1.1, -0.04 - 1.5 * r, 1.12 * z, r * 0.9), (x - k * 1.25, -0.1 - 1.5 * r, 1.28 * z, r * 0.8)]

    forks = {}
    for i, (x, r, bend) in enumerate(thick):
        cy = line_y(prof, x) - r
        X = np.array([x, cy, 0.0])
        d = hdir(ang(x))
        side = hdir(ang(x) + math.pi / 2)
        A, B = c + d * 0.35 * R + UP * (0.08 + 1.2 * r), c + d * 1.5 * R + UP * (0.01 + 0.6 * r)
        M1 = B + (X - B) * 0.4 + side * bend * 0.1
        M1[1] = cy + 0.35 * r  # arching a little out of the soil
        M2 = B + (X - B) * 0.75 - side * bend * 0.07
        M2[1] = cy - 0.45 * r  # dipping into the soil before it comes up to cross the line
        forks[i] = (M1, r * 1.2)
        root(mb, rng, [(*A, r * 2.1), (*B, r * 1.55), (*M1, r * 1.2 * rng.uniform(0.95, 1.1)), (*M2, r * 1.05)] + beyond(x, r, bend, cy), 6,
             per=[1, 2, 2, 2, 2, 2, 1, 1])
    for x, r, bend, parent in thin:
        cy = min(line_y(prof, x) - r, 0.0)
        X = np.array([x, cy, 0.0])
        M, pr = forks[parent]
        side = unit(np.cross(UP, X - M))
        m1 = M + (X - M) * 0.5 + side * bend * 0.25
        m1[1] = cy + 0.2 * r
        root(mb, rng, [(*(M - UP * 0.2 * pr), min(r * 1.5, pr * 0.8)), (*(M + (X - M) * 0.2 + UP * 0.1 * r), r * 1.3), (*m1, r * 1.1)] + beyond(x, r, bend, cy), 4,
             per=[1, 2, 2, 2, 1, 1, 1])
    return widen(mb)


def lay_logs(prof, g=0.97):
    """Where the "Log pile"'s logs lie, side on, from its near end to its crest: (x, radius, the height of its top) each.
    A pile as trail builders stack one: a bed of thigh-thick logs side by side over the middle two metres, dug in a
    little, and one more laid in the cradle between the middle two: the crest, its top the riding line's (PROFILES).
    Up to the bed, a ramp of thinner and thinner logs, each against the last, their tops on the line; a log's top is on
    it at every metre (game/tests/obstacle_test.cpp). `g`: how close they lie, of touching (they bite a little)."""
    mid = (len(prof) - 1) / 2
    top = lambda x: line_y(prof, x)

    def ramp(a, ra, b, bed_b, n):
        """From the log at `a` (radius ra) out to one at `b` (dug in bed_b), n - 1 between: each against the last and
        dug in alike, by as much as brings the last to `b`."""
        def chain(bed):
            out, xp, rp = [], a, ra
            for k in range(n):
                be = bed_b if k == n - 1 else bed
                R = lambda x: (top(x) + be) / 2
                lo, hi = xp - 1.0, xp
                for _ in range(50):
                    m = (lo + hi) / 2
                    if math.hypot(m - xp, (top(m) - R(m)) - (top(xp) - rp)) > g * (R(m) + rp):
                        lo = m
                    else:
                        hi = m
                xp, rp = lo, R(lo)
                out.append((xp, rp, top(xp)))
            return out
        lo, hi = -0.05, 0.3
        for _ in range(40):
            bed = (lo + hi) / 2
            if chain(bed)[-1][0] > b:
                lo = bed
            else:
                hi = bed
        assert 0.0 < bed < 0.13, bed
        return chain(bed)[:-1] + [(b, (top(b) + bed_b) / 2, top(b))]

    # the bed: from the log two metres short of the crest in to the pair that cradle it
    bed = [(mid - 1.0, (top(mid - 1.0) + 0.05) / 2, top(mid - 1.0))]
    for r, dug in ((0.19, 0.045), (0.195, 0.045)):
        x0, r0, t0 = bed[-1]
        cy = r - dug
        bed.append((x0 + math.sqrt((g * (r + r0)) ** 2 - (cy - (t0 - r0)) ** 2), r, cy + r))
    x0, r0, t0 = bed[-1]
    lo, hi = 0.05, 0.3  # the crest's radius: in the cradle, its top on the line
    for _ in range(50):
        r = (lo + hi) / 2
        if math.hypot(mid - x0, (top(mid) - r) - (t0 - r0)) > g * (r + r0):
            lo = r
        else:
            hi = r
    crest = (mid, r, top(mid))
    up = ramp(bed[0][0], bed[0][1], 1.0, 0.05, 4)
    up += ramp(1.0, up[-1][1], 0.47, 0.04, 3)
    return up[::-1], bed, crest


def build_obst_logs(seed):
    """The trail's "Log pile", a built log ride: logs laid square across the trail, sawn to length, a low stepped
    pyramid of them (lay_logs): thin poles first, each thicker than the last and against it, up to a bed of big
    logs with one more in the cradle on top, and down again the same. All bedded a few centimetres into the ground
    (the game sets the model 4 cm up and lays scuffed soil under it); the big logs longer than the ramps', and a
    stake driven in against each end of the bed's outermost, as holds a pile from rolling apart. A little moss
    towards the logs' ends, old leaves in two of the grooves: off the wheels' line. X runs down the trail."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    prof = PROFILES["logs"]
    length = len(prof) - 1
    up, bed, crest = lay_logs(prof)
    flip = lambda logs: [(length - x, r, t) for x, r, t in logs[::-1]]
    sink = 0.06
    made = {}

    def log(x, r, top, half, sides, caps=()):
        cy = top - r
        skew = rng.uniform(-0.012, 0.012)
        a, b = half + rng.uniform(0, 0.14), half + rng.uniform(0, 0.14)
        p0, p1 = np.array([x - skew, cy, -a]), np.array([x + skew, cy, b])
        taper = rng.uniform(-0.03, 0.03)
        rad = lambda t: r * (1 + taper * (t - 0.5))
        rect, vper = (POLE_BARK, POLE_VPER) if r >= 0.08 else (BRANCH_BARK, ROOT_VPER)  # (the strip nearest its girth)
        rings, ids, surf = bark_log(mb, rng, lambda t: p0 + (p1 - p0) * t, rad, a + b, sides, rect, vper, sink=sink, lump=0.02, every=1.0)
        sawn_cap(mb, rings[0], -ZAX, fracs=caps)
        sawn_cap(mb, rings[-1], ZAX, fracs=caps)
        made[x] = (rings, a, b)
        return rings

    def moss(rings, end, f, j0, j1):
        """A fleece of moss at one end of a log (0 the near, 1 the far), `f` of the way along its end length."""
        i, k = (0, 1) if end == 0 else (len(rings) - 1, len(rings) - 2)
        at = lambda j, q: np.asarray(rings[i][j]) + (np.asarray(rings[k][j]) - np.asarray(rings[i][j])) * q
        drape(mb, [[(at(j, q), at(j, q) - np.mean([at(n, q) for n in range(len(rings[i]))], axis=0)) for j in range(j0, j1 + 1)]
                   for q in ((0.04, f) if end == 0 else (f, 0.04))])

    for logs in (up, flip(up)):  # the ramps: poles, then logs a forearm through
        for x, r, top in logs:
            log(x, r, top, 0.68 if r >= 0.1 else 0.64, 8 if r >= 0.09 else 6)
    for x, r, top in bed + flip(bed):
        rings = log(x, r, top, 0.88, 10)
        if rng.random() < 0.7:
            moss(rings, int(rng.integers(2)), rng.uniform(0.45, 0.7), 4, 6)
    rings = log(*crest, 0.8, 10, caps=(0.55,))
    moss(rings, 1, 0.5, 5, 7)

    # the stakes: against the outer face of the bed's first and last logs, at each end of them, beyond the ramps' ends
    for x, r, top in (bed[0], flip(bed)[-1]):
        out = -1.0 if x < length / 2 else 1.0
        _, a, b = made[x]
        for z in (-a + rng.uniform(0.07, 0.11), b - rng.uniform(0.07, 0.11)):
            sr = rng.uniform(0.03, 0.036)
            foot = np.array([x + out * (r + sr * 0.8 + 0.03), -sink, z])
            head = np.array([x + out * (r * 0.8 + sr), top + rng.uniform(0.02, 0.07), z + rng.normal(0, 0.012)])
            tube(mb, [foot, head], [sr * 1.05, sr], 5, BRANCH_BARK, ROOT_VPER, v0=rng.uniform(0, 2))
            rim = [np.array(v) for v in mb.verts[-5:]]
            c = np.mean(rim, axis=0)
            if np.dot(sum(np.cross(p - c, q - c) for p, q in zip(rim, rim[1:] + rim[:1])), UP) > 0:
                rim = rim[::-1]
            sawn_cap(mb, rim, UP, fracs=())

    # old leaves blown into the grooves between the bed's logs: a strip of a spring drift, its sides inside the logs
    for (xa, ra, ta), (xb, rb, tb), k, z0, z1 in ((bed[0], bed[1], 3, 0.2, 0.86), (flip(bed)[1], flip(bed)[2], 4, -0.84, -0.22)):
        xm = xa + (xb - xa) * ra / (ra + rb)
        y, hw = min(ta, tb) - 0.05, 0.1
        rect, span = LITTER[k], z1 - z0
        pts = [np.array([xm + sx * hw, y, z]) for sx, z in ((-1, z0), (-1, z1), (1, z1), (1, z0))]
        mb.quad(pts, [cell_uv(rect, 0.5 + (p[0] - xm) / span, (p[2] - z0) / span, inset=1.0) for p in pts], [UP] * 4)
    return widen(mb)


S = {"malefern_0": (1.3, 1.0, 1.25), "malefern_1": (1.05, 0.78, 1.1), "fungi_0": (0.3, 0.14, 0.3)}
FAR_S = {"malefern_0": (1.2, 0.95, 1.15), "malefern_1": (1.0, 0.75, 1.02), "fungi_0": (0.3, 0.14, 0.3)}
NEAR = {
    # name: (atlas, builder, triangle limit)
    "litter_0": (ATLAS, lambda: build_litter(6101, 0), 24),
    "litter_1": (ATLAS, lambda: build_litter(6112, 1), 24),
    "litter_2": (ATLAS, lambda: build_litter(6123, 2), 24),
    "litter_3": (ATLAS, lambda: build_litter(6134, 3), 24),
    "litter_4": (ATLAS, lambda: build_litter(6145, 4), 24),
    "branch_0": (ATLAS, lambda: build_branch(6201, 2.6, 0.035, 2), 180),
    "branch_1": (ATLAS, lambda: build_branch(6212, 1.6, 0.022, 2), 180),
    "branch_2": (ATLAS, lambda: build_branch(6223, 3.5, 0.04, 3), 180),
    "deadlog_0": (ATLAS, lambda: build_deadlog(6301, 0), 480),
    "deadlog_1": (ATLAS, lambda: build_deadlog(6312, 1), 480),
    "malefern_0": (ATLAS, lambda: build_malefern(6401, S["malefern_0"], 8, 11), 200),
    "malefern_1": (ATLAS, lambda: build_malefern(6412, S["malefern_1"], 6, 9), 200),
    "fungi_0": (ATLAS, lambda: build_fungi(6501, S["fungi_0"], 15), 100),
    "stump": (ATLAS, lambda: build_stump(6601), 400),
    "log": (ATLAS, lambda: build_log(6701), 500),
    "obst_roots": (ATLAS, lambda: build_obst_roots(6801), 1500),
    "obst_logs": (ATLAS, lambda: build_obst_logs(6901), 1500),
}
FAR = {
    "litter_0_far": (ATLAS, lambda: build_litter(6101, 0, far=True), 2),
    "litter_1_far": (ATLAS, lambda: build_litter(6112, 1, far=True), 2),
    "litter_2_far": (ATLAS, lambda: build_litter(6123, 2, far=True), 2),
    "litter_3_far": (ATLAS, lambda: build_litter(6134, 3, far=True), 2),
    "litter_4_far": (ATLAS, lambda: build_litter(6145, 4, far=True), 2),
    "branch_0_far": (ATLAS, lambda: build_branch(6201, 2.6, 0.035, 2, far=True), 30),
    "branch_1_far": (ATLAS, lambda: build_branch(6212, 1.6, 0.022, 2, far=True), 30),
    "branch_2_far": (ATLAS, lambda: build_branch(6223, 3.5, 0.04, 3, far=True), 30),
    "deadlog_0_far": (ATLAS, lambda: build_deadlog(6301, 0, far=True), 60),
    "deadlog_1_far": (ATLAS, lambda: build_deadlog(6312, 1, far=True), 60),
    "malefern_0_far": (ATLAS, lambda: build_malefern(6421, FAR_S["malefern_0"], 3, 3, far=True), 12),
    "malefern_1_far": (ATLAS, lambda: build_malefern(6422, FAR_S["malefern_1"], 3, 3, far=True), 12),
    "fungi_0_far": (ATLAS, lambda: build_fungi(6501, FAR_S["fungi_0"], 0, far=True), 4),
    "stump_far": (ATLAS, lambda: build_stump(6601, far=True), 30),
    "log_far": (ATLAS, lambda: build_log(6701, far=True), 30),
}
ATLASES = {ATLAS: build_textures}
PLANTS = dict(NEAR, **FAR)  # for bu.check() and bu.load_model(): name -> (atlas, builder, triangle limit)
STANDS = ("malefern_", "fungi_")  # these stand on the ground (the rest lie in it, a little under y = 0)
# model prefix: (the most vertices, the least and greatest length along X, the least and greatest height) of the near model
LIMITS = {"litter_": (16, 1.6, 2.4, 0.04, 0.08), "branch_": (150, 1.5, 4.0, 0.05, 0.6), "deadlog_": (500, 6.0, 9.0, 0.5, 2.2),
          "malefern_": (350, 0.9, 1.4, 0.7, 1.1), "fungi_": (120, 0.25, 0.36, 0.1, 0.18),
          "stump": (300, 0.9, 1.6, 0.4, 0.6), "log": (400, 3.9, 4.7, 0.6, 1.2), "obst_roots": (1100, 5.0, 5.7, 0.45, 0.65),
          "obst_logs": (1700, 4.9, 5.4, 0.48, 0.56)}
# Whose colour is whose, for colours(): the cells each is mostly made of.
LEAVES = {"litter_0": [LITTER[0]], "litter_1": [LITTER[1]], "litter_2": [LITTER[2]], "litter_3": [LITTER[3]], "litter_4": [LITTER[4]],
          "branch_": [BRANCH_BARK], "deadlog_": [LOG_BARK], "malefern_": FRONDS, "fungi_": CAPS,
          "stump": [STUMP_BARK], "log": [STUMP_BARK], "obst_roots": [BRANCH_BARK], "obst_logs": [POLE_BARK]}


def finish(name, mb):
    """What stands is clamped to the ground as every plant is; what lies keeps its underside under it."""
    return weld(finish_plant(mb) if name.startswith(STANDS) else mb)


def check_pile():
    """The "Log pile" is the shape the rider is lifted along (as game/tests/obstacle_test.cpp has it): from the line's
    start to its end, its crest the line's top, and at each metre along the middle of the trail a log's top on the line."""
    name, prof = "obst_logs", PROFILES["logs"]
    j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
    pr = j["meshes"][0]["primitives"][0]
    pos = bu.accessor(j, b, pr["attributes"]["POSITION"])
    tri = pos[bu.accessor(j, b, pr["indices"]).reshape(-1, 3).astype(int)]
    bad = []
    length = len(prof) - 1
    if not (-0.5 < pos[:, 0].min() < 0.6 and length - 0.6 < pos[:, 0].max() < length + 0.5):
        bad.append("from %.2f to %.2f m, the line 0 to %d" % (pos[:, 0].min(), pos[:, 0].max(), length))
    if abs(pos[:, 1].max() - max(prof)) > 0.03:
        bad.append("its top at %.3f m, the riding line's %.2f" % (pos[:, 1].max(), max(prof)))
    if pos[:, 2].min() > -1.1 or pos[:, 2].max() < 1.1:
        bad.append("not across the trail (%.2f to %.2f m)" % (pos[:, 2].min(), pos[:, 2].max()))
    A, B, C = tri[:, 0], tri[:, 1], tri[:, 2]
    d = (B[:, 2] - C[:, 2]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 2] - C[:, 2])
    ok = np.abs(d) > 1e-9
    d = np.where(ok, d, 1.0)
    tops = []
    for x in range(1, length):
        top = -1.0
        for sx in (x - 0.12, x, x + 0.12):  # (the surface over (sx, 0): the highest triangle covering it)
            u = ((B[:, 2] - C[:, 2]) * (sx - C[:, 0]) + (C[:, 0] - B[:, 0]) * (0 - C[:, 2])) / d
            v = ((C[:, 2] - A[:, 2]) * (sx - C[:, 0]) + (A[:, 0] - C[:, 0]) * (0 - C[:, 2])) / d
            over = ok & (u > -1e-4) & (v > -1e-4) & (u + v < 1.0001)
            if over.any():
                top = max(top, float((u * A[:, 1] + v * B[:, 1] + (1 - u - v) * C[:, 1])[over].max()))
        tops.append(top)
        if abs(top - prof[x]) > 0.03:
            bad.append("the surface at %d m is %.3f, the riding line %.2f" % (x, top, prof[x]))
    print("%-16s its surface each metre %s%s" % (name, " ".join("%.3f" % t for t in tops), "".join("   FAIL: " + s for s in bad)))
    return not bad


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved

    def read(name):
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        return bu.accessor(j, b, pr["attributes"]["POSITION"]), j["accessors"][pr["indices"]]["count"] // 3

    for name in PLANTS:
        pos, tris = read(name)
        size = pos.max(0) - pos.min(0)
        near = name[:-4] if name.endswith("_far") else name
        nv, xlo, xhi, hlo, hhi = next(v for k, v in LIMITS.items() if near.startswith(k))
        bad = []
        low = pos[:, 1].min()
        if near.startswith(STANDS):
            if abs(low) > 1e-4:
                bad.append("its foot at %.3f m" % low)
        elif not (-0.085 < low < -0.005 or name.endswith("_far")):
            bad.append("its underside at %.3f m, not a little under the ground" % low)
        if name.endswith("_far"):
            npos, nt = read(near)
            nsize = npos.max(0) - npos.min(0)
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
            if abs(size[1] - nsize[1]) > 0.25 * nsize[1] + 0.1 or abs(size[0] - nsize[0]) > 0.4 * nsize[0] + 0.1:
                bad.append("size %s, the near model %s" % ([round(float(v), 2) for v in size], [round(float(v), 2) for v in nsize]))
        else:
            if len(pos) > nv:
                bad.append("%d vertices, over %d" % (len(pos), nv))
            if not xlo <= size[0] <= xhi:
                bad.append("%.2f m long, not %.1f to %.1f" % (size[0], xlo, xhi))
            if not hlo <= size[1] <= hhi:
                bad.append("%.2f m high, not %.2f to %.2f" % (size[1], hlo, hhi))
        print("%-16s %3d triangles %4d vertices  size %s  lowest %.3f%s" % (name, tris, len(pos), [round(float(v), 2) for v in size], low,
                                                                           "".join("   FAIL: " + s for s in bad)))
        ok = ok and not bad
    # What they are for: the autumn drifts are copper and russet, the spring ones what is left of them (duller, darker);
    # the fern is green; the fungi yellow; the log is mossy on top and bark at the sides.
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128

    def px(rects):
        return np.concatenate([alb[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects])

    def sat(m):
        return (m.max() - m.min()) / m.max()

    def want(cond, what):
        if not cond:
            print("   FAIL:", what)
        return cond
    au, sp = px(LITTER[:3]).mean(0), px(LITTER[3:]).mean(0)
    print("litter: autumn mean sRGB %s (cover %.0f%%), spring %s (cover %.0f%%)" % (
        au.round().astype(int), 100 * np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in LITTER[:3]]), sp.round().astype(int),
        100 * np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in LITTER[3:]])))
    ok &= want(au[0] > au[1] * 1.3 and au[1] > au[2] * 1.5 and au[0] > 120, "the autumn litter is not copper and russet")
    ok &= want(sat(sp) < sat(au) - 0.15 and sp.mean() < au.mean() and sp[0] >= sp[1] >= sp[2], "the spring litter is not duller and darker than the autumn's")
    fr, cp = px(FRONDS).mean(0), px(CAPS).mean(0)
    print("frond mean sRGB %s, caps %s" % (fr.round().astype(int), cp.round().astype(int)))
    ok &= want(fr[1] > fr[0] * 1.25 and fr[1] > fr[2] * 1.8, "the fern is not fresh green")
    ok &= want(cp[0] > 190 and cp[1] > 140 and cp[2] < 110 and cp[0] > cp[1], "the fungi are not sulphur yellow")
    r = LOG_BARK
    mid = (r[1] + r[3]) // 2
    top, flank = alb[mid - 12:mid + 12, r[0] + 120:r[2]].reshape(-1, 3).mean(0), alb[r[1] + 24:r[1] + 44, r[0] + 120:r[2]].reshape(-1, 3).mean(0)
    print("log: top mean sRGB %s, flank %s" % (top.round().astype(int), flank.round().astype(int)))
    ok &= want(top[1] > top[0] * 1.2 and top[1] > top[2] * 1.6, "the log's top is not mossy")
    ok &= want(abs(flank[0] - flank[1]) < 20 and flank[1] < flank[0] * 1.1, "the log's flank is not bark")
    ok &= check_pile()
    return bool(ok)


def colours():
    """The mean colour (sRGB, averaged in linear light) of each model's own cells, for core/meshes.cpp's leafColour."""
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64) / 255
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
    for name, rects in LEAVES.items():
        px = np.concatenate([lin[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects])
        m = px.mean(0)
        s = np.where(m <= 0.0031308, m * 12.92, 1.055 * m ** (1 / 2.4) - 0.055)
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in s)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def woodland(sc, col=(0.075, 0.058, 0.034)):
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (*col, 1)
    return sc


def render_one(name):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    sc = woodland(bu.stage((640, 640)))
    lo, hi = bu.bounds(obs)
    flat = name.startswith(("litter_", "branch_"))
    bu.aim(sc, lo, hi, -58, 38 if flat else 20, fill=0.62 if flat else 1.1 if name.startswith("deadlog_") else 0.8)
    sc.render.filepath = os.path.join(PREV, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_row(names, out, res, gap, el, lens=85):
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
    sc = woodland(bu.stage(res, samples=40))
    lo, hi = bu.bounds(all_obs)
    bu.aim(sc, [-0.6, -1.0, 0.0], [x + 0.3, 1.0, max(hi[2], 1.9)], -90, el, lens=lens, fill=1.0)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


def render_lineup(out):
    """Four rows beside a 1.8 m figure: the logs and their far twins; the branches, ferns and fungi; the litter,
    looked down on more steeply: autumn's, then spring's and all five far twins."""
    from PIL import Image
    saved = bu.PLANTS
    bu.PLANTS = PLANTS
    try:
        render_row(["deadlog_0", "deadlog_1", "deadlog_0_far", "deadlog_1_far"], "/tmp/woodfloor_row_a.png", (2400, 420), 0.5, 9.0)
        render_row(["branch_0", "branch_1", "branch_2", "malefern_0", "malefern_1", "fungi_0", "branch_0_far", "branch_1_far", "branch_2_far", "malefern_0_far",
                    "malefern_1_far", "fungi_0_far"], "/tmp/woodfloor_row_b.png", (2400, 420), 0.35, 14.0)
        render_row(["litter_0", "litter_1", "litter_2", "litter_3", "litter_4"], "/tmp/woodfloor_row_c.png", (2400, 640), 0.3, 32.0)
        render_row(["litter_%d_far" % i for i in range(5)], "/tmp/woodfloor_row_d.png", (2400, 640), 0.3, 32.0)
    finally:
        bu.PLANTS = saved
    rows = [Image.open("/tmp/woodfloor_row_%s.png" % c).convert("RGB") for c in "abcd"]
    im = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)
    print("wrote", out)


def floor_scene(spring, out, samples=32):
    """The woodland floor as a rider sees it (the eye 1.5 m up) along a trail: drifts of litter everywhere under
    the trees, a fallen trunk either side, branches, male ferns, sulphur tuft at a trunk's foot. The trees are the
    Autumn woods' or the Spring woods', at twice their size, as the woods stand them."""
    import bpy
    bp.reset_scene()
    rng = np.random.default_rng(91 if spring else 90)
    tree = "spring_%d" if spring else "autumn_%d"
    saved = bu.PLANTS
    bu.PLANTS = dict(PLANTS, **{tree % i: ("spring" if spring else "autumn", None, 0) for i in range(4)}, bluebell_0=("spring", None, 0), bluebell_1=("spring", None, 0))
    lift = 0.0

    def put(name, x, y, rot, s=1.0):
        nonlocal lift
        for ob in bu.load_model(name, x=x, y=y, rot=rot):
            ob.scale = (s, s, s)
            if name.startswith("litter_"):  # (so that the drifts lie over one another in a fixed order)
                lift += 0.0004
                ob.location.z += lift
    try:
        for i in range(230 if not spring else 170):
            x, y = rng.uniform(-11, 11), rng.uniform(0.2, 26)
            if abs(x) < 0.8 and rng.random() < 0.8:  # the trail is mostly swept clear by tyres
                continue
            put("litter_%d" % (int(rng.integers(3, 5)) if spring else int(rng.integers(0, 3))), x, y, rng.uniform(0, 6.28))
        trees = ((-3.4, 7.5, 1), (3.6, 10.0, 0), (-6.5, 14.0, 3), (6.8, 16.0, 1), (-2.2, 20.0, 2), (2.0, 24.0, 1), (-9.5, 23.0, 0), (10.0, 25.0, 3))
        for x, y, k in trees:
            put(tree % k, x, y, rng.uniform(0, 6.28), 2.2)
        put("deadlog_0", -5.0, 5.6, 0.5)
        put("deadlog_1", 5.4, 7.2, 2.5)
        for name, x, y, rot in (("branch_0", 2.2, 2.9, 1.0), ("branch_2", -2.6, 3.4, -0.5), ("branch_1", 1.5, 5.3, 2.4), ("branch_0", -1.9, 9.5, 2.0),
                                ("branch_1", -1.3, 2.3, 0.3), ("branch_2", 3.2, 13.0, 0.2)):
            put(name, x, y, rot)
        for x, y in ((-3.3, 4.3), (-6.3, 6.6), (4.3, 5.7), (2.7, 9.3), (-4.5, 8.3), (6.6, 9.0), (-1.9, 12.0), (1.6, 15.0), (-7.0, 11.0), (4.0, 3.6)):
            put("malefern_%d" % int(rng.integers(2)), x, y, rng.uniform(0, 6.28))
        for x, y in ((-3.4 + 0.52, 7.5 - 0.45), (3.6 - 0.5, 10.0 - 0.5), (-4.2, 5.0), (1.25, 3.3)):
            put("fungi_0", x, y, rng.uniform(0, 6.28))
        if spring:
            for i in range(60):
                x, y = rng.uniform(-10, 10), rng.uniform(6, 24)
                if abs(x) > 1.2:
                    put("bluebell_%d" % int(rng.integers(2)), x, y, rng.uniform(0, 6.28))
    finally:
        bu.PLANTS = saved
    sc = woodland(bu.stage((1280, 720), samples=samples))
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens = 24
    cam.location = (0.0, -1.5, 1.5)
    cam.rotation_euler = (math.radians(80), 0, 0)
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


def render_floor(out):
    """Autumn above, spring below."""
    from PIL import Image
    floor_scene(False, "/tmp/woodfloor_floor_a.png")
    floor_scene(True, "/tmp/woodfloor_floor_b.png")
    a, b = (Image.open("/tmp/woodfloor_floor_%s.png" % c).convert("RGB") for c in "ab")
    im = Image.new("RGB", (a.width, a.height + b.height))
    im.paste(a, (0, 0))
    im.paste(b, (0, a.height))
    im.save(out)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS]
    what = {a for a in args if a not in names and a not in ATLASES and a not in ("lineup", "floor")}
    what = what or ({"previews"} if ("lineup" in args or "floor" in args) else {"textures", "models", "far", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names
    if "textures" in what:
        build_textures()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in NEAR.items():
            if sel(name):
                mb = finish(name, fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget")
                bp.export_model(name, atlas, mb)
    if "far" in what:
        for name, (atlas, fn, limit) in FAR.items():
            if sel(name) or sel(name[:-4]):
                mb = finish(name, fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget")
                bp.export_model(name, atlas, mb)
    if "check" in what and not check():
        sys.exit(1)
    if "colours" in what:
        colours()
    if "previews" in what:
        only = [a for a in ("lineup", "floor") if a in args]
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        for name in NEAR:
            if sel(name) and not (names == [] and only):
                render_one(name)
        bu.PLANTS = saved
        if not names and (not only or "lineup" in only):
            render_lineup(os.path.join(PREV, "woodfloor_lineup.png"))
        if not names and (not only or "floor" in only):
            render_floor(os.path.join(PREV, "woodfloor_floor.png"))


if __name__ == "__main__":
    main()
