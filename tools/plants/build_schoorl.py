# build_schoorl.py - the Dunes stage as the Schoorlse Duinen, North Holland: the Netherlands' highest coastal dunes,
# lime-poor sand planted with black pine a century ago, heath and crowberry in the open, white blowouts, textured:
#
#   atlas "schoorl":
#       blackpine_0..2  Corsican/Austrian black pine (Pinus nigra) as planted on the dunes, 15, 19 and 23 m: a
#                       near-straight trunk in dark grey plated bark, clear of live branches for its lower half to
#                       two thirds but for dead grey limbs and their twigs; above, heavy limbs standing out nearly
#                       level and turning up, clouds of long dark needles at their ends: a high, broad, uneven
#                       crown, flat on top. blackpine_1 leans.
#       scotspine_0/1   Scots pine (Pinus sylvestris), 12 and 16 m: a crooked wind-shaped trunk, grey-brown and
#                       fissured below, flaking orange above; a few heavy crooked limbs carrying an open flat crown
#                       of blue-green tufts.
#       deadpine_0/1    a dead pine standing, 10 and 14 m: bleached grey, the stubs of its limbs and a few bare
#                       twigs left; deadpine_0's top broken off.
#       youngpine_0/1   a self-sown young pine on the sand, 1.6 and 3.2 m: whorls of dense dark green shoots down
#                       to the ground.
#       seabuckthorn_0/1  sea buckthorn (Hippophae rhamnoides), 1.4 and 2.5 m: a dense rounded thicket of grey
#                       thorny stems, narrow silvery grey-green leaves, orange berries crowded along the twigs.
#       creepwillow_0   creeping willow (Salix repens): a mat 0.45 m high and 2.2 m across, small silver-grey-green
#                       leaves on thin red-brown shoots.
#       crowberry_0/1   crowberry (Empetrum nigrum): mats 0.2 and 0.3 m high, 1.5 and 2.5 m across, very dark green
#                       needle-like leaves, the edge ragged, a few dead brown patches.
#       rootplate_0/1   a pine's roots laid bare at the edge of a blowout, 3 and 2 m across, 1 m high: grey
#                       weathered roots coming out of the bank on the model's -Z side at about their full height
#                       (the old surface roots running along it there), arching out and down to the sand on +Z,
#                       thin roots hanging between them. Origin at the foot of the bank, on the sand.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_schoorl.py              # textures + models + check + previews
#     python3 -I tools/plants/build_schoorl.py textures     # only the atlas
#     python3 -I tools/plants/build_schoorl.py models       # only the .glb files, far twins too (needs the atlas)
#     python3 -I tools/plants/build_schoorl.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_schoorl.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_schoorl.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_schoorl.py models previews blackpine_1     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{blackpine_0..2,scotspine_0/1,deadpine_0/1,youngpine_0/1,seabuckthorn_0/1,creepwillow_0,
#         crowberry_0/1,rootplate_0/1}.glb and youngpine_0/1_far.glb, seabuckthorn_0/1_far.glb,
#         creepwillow_0_far.glb, crowberry_0/1_far.glb, rootplate_0/1_far.glb (the trees are baked into impostors
#         far off: tools/impostors.py takes every textured model of 2 m and over that is not a far twin)
#     game/assets/plants/textures/schoorl_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, schoorl_lineup.png
#
# The pines' bark is photo-scanned (Poly Haven "pine_bark", CC0: build_utah.scan_bark, over the painted strips;
# game/assets/materials/CREDITS.md).
#
# Conventions as build_rotorua.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL,
# TEXCOORD_0, material "plant:schoorl", no images embedded, baseColorFactor = mean linear colour of the atlas's
# opaque texels, DirectX normal maps, UVs inside [0,1]. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_more as bm  # noqa: E402
import build_last as bl  # noqa: E402
import build_rotorua as br  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, cell_uv, finish_cards, fit, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, _twig, bezier, card, finish_plant, gnarl, paint_bark, tube  # noqa: E402
from build_rotorua import _crooked, _grow, _hz, _noise, _sub, _tri  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "schoorl"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
BP_BARK = (0, 0, 96, 1024)  # black pine bark (opaque, as all of these strips): once round the trunk
SP_BARK = (96, 0, 152, 512)  # Scots pine, low on the trunk: grey-brown, fissured
SP_TRANS = (152, 0, 208, 512)  # where it turns: the same at the strip's foot, orange at its top (laid once, not repeated)
SP_ORANGE = (208, 0, 256, 512)  # high on the trunk and on the limbs: thin, flaking, orange
DEAD = (96, 512, 152, 1024)  # a dead pine's wood, bleached grey
ROOT = (152, 512, 208, 1024)  # weathered roots: grey, darker
STEM = (208, 512, 256, 1024)  # sea buckthorn's stems
BP_TUFTS = [(256, 0, 512, 192), (512, 0, 768, 192)]  # a black pine's branch end, its foot at the bottom (cut out, as all below)
SP_TUFTS = [(768, 0, 1024, 176), (768, 176, 1024, 352)]  # a Scots pine's: smaller brushes, blue-green, more open
YP_SIDE = [(256, 192, 400, 384), (400, 192, 576, 472)]  # a young pine from the side: 1.6 m, 3.2 m
SB_SPRAY = [(576, 192, 768, 352), (576, 352, 768, 512)]  # a sea buckthorn's branch end: leaves and berries
ROOT_FINE = (256, 384, 400, 512)  # thin roots forking, their foot at the bottom (hung foot up)
SB_SIDE = [(768, 352, 1024, 528), (768, 528, 1024, 768)]  # sea buckthorn from the side: the low thicket, the tall one
CW_TOP = (256, 512, 432, 688)  # creeping willow looked down on
CB_TOP = (432, 512, 640, 720)  # crowberry looked down on: its edge ragged, dead patches in it
DEAD_TWIG = (640, 512, 768, 720)  # a dead limb's bare twigs, its foot at the bottom
CW_SIDE = (256, 720, 512, 776)  # creeping willow from the side
CB_SIDE = (512, 720, 768, 760)  # crowberry from the side
ROOT_SIDE = [(256, 776, 640, 904), (640, 776, 896, 904)]  # the bared roots from the side (far twins): 3 m, 2 m
BP_VPER, SP_VPER = 2.4, 2.0  # metres of trunk one bark strip's height stands for

BLK = (rgb(13, 26, 18), rgb(31, 52, 32), rgb(66, 90, 54))  # black pine needles: in shade, in the sky's light, in the sun
SCO = (rgb(22, 40, 32), rgb(52, 80, 64), rgb(102, 132, 102))  # Scots pine: blue-green, greyer
YNG = (rgb(14, 28, 18), rgb(33, 56, 32), rgb(72, 98, 56))  # a young pine: a little fresher
SBK = (rgb(58, 72, 54), rgb(108, 124, 96), rgb(170, 180, 152))  # sea buckthorn: silvery grey-green
CWL = (rgb(54, 72, 48), rgb(100, 118, 82), rgb(158, 170, 136))  # creeping willow: silver-grey-green
CRW = (rgb(11, 20, 11), rgb(23, 38, 19), rgb(46, 66, 31))  # crowberry: very dark green
GREY = (rgb(92, 88, 84), rgb(168, 164, 158))  # dead wood
ROOTC = (rgb(66, 58, 52), rgb(146, 138, 128))  # weathered roots


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def brush(cv, rng, rect, p, a, ln, nl, cols, lit, hb, dens=1.0, r=0.75):
    """A pine's shoot: a bottle brush of needles `nl` long along `ln` from p (bearing a), leaning forward, those at
    its end fanning out round the bud."""
    d = _dir(a)
    n = int((ln * 1.6 + 8) * dens)
    for i in range(n):
        f = rng.random() ** 0.75
        q = p + d * ln * f + rng.normal(0, 0.6, 2)
        b = a + (1 if rng.random() < 0.5 else -1) * rng.uniform(0.1, 1.05) * (1.2 - 0.55 * f)
        e = q + _dir(b) * nl * rng.uniform(0.65, 1.1)
        if not (_inside(q, rect, 2) and _inside(e, rect, 2)):
            continue
        c = _tri(cols, lit * rng.uniform(0.4, 1.3)) * rng.uniform(0.9, 1.1)
        cv.capsule(q, e, r, r * 0.5, c * 0.82, c * 1.1, hamp=0.9, rough=0.5, shade=0.12, hbase=hb + 0.6 * f)


def paint_pine_tuft(cv, rng, rect, cols, nfan, shoot, nl, twig, dens=1.0, side=4, cone=0.25, r=0.75, tw=1.0):
    """A pine's branch end: stout twigs fanning up and out from the cell's foot, forking, every end a cluster of
    shoots (brushes of needles) turning up to the light; the low ones in shade, drawn first."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    shoots = []
    for k in range(nfan):
        a = (k - (nfan - 1) / 2) / ((nfan - 1) / 2) * 1.38 + rng.normal(0, 0.07)
        ln = min(h * rng.uniform(0.5, 0.74) / max(math.cos(a), 0.45), (w * 0.5 - shoot - nl) / max(abs(math.sin(a)), 0.2))
        end, mid = foot + _dir(a * 0.86) * ln, foot + _dir(a * 1.08) * ln * 0.5
        _twig(cv, rng, foot, mid, 4.2 * tw, 2.8 * tw, twig[0], twig[1], wig=0.03)
        _twig(cv, rng, mid, end, 2.8 * tw, 1.5 * tw, twig[1], twig[2], wig=0.04)
        shoots.append((end, a * 0.5, 1.0))
        for _ in range(side):
            f = rng.uniform(0.3, 1.0)
            p = _mix(mid, end, f) if rng.random() < 0.7 else _mix(foot, mid, 0.5 + 0.5 * f)
            q = p + _dir(a * 0.6 + rng.normal(0, 0.8)) * rng.uniform(0.5, 1.2) * shoot
            if _inside(q, rect, 4):
                cv.capsule(p, q, 1.0, 0.7, twig[1], twig[2], hamp=1.0, rough=0.85, hbase=0.4)
                shoots.append((q, a * 0.4 + rng.normal(0, 0.5), rng.uniform(0.75, 1.0)))
    shoots.sort(key=lambda s: -s[0][1])  # the lowest first: the upper ones stand before them
    for i, (p, a, k) in enumerate(shoots):
        lit = float(np.clip(0.18 + 0.7 * (foot[1] - p[1]) / h + rng.normal(0, 0.14), 0.05, 1))
        for j, da in enumerate((-0.75, 0.7, 0.0)):  # a whorl of three: the middle one last, the leader
            b = a + da + rng.normal(0, 0.15)
            ln = shoot * k * (1.0 if j == 2 else rng.uniform(0.6, 0.85))
            brush(cv, rng, rect, p, b, ln, nl, cols, lit * (0.6 if j < 2 else 1.0), i / len(shoots) + 0.3 * j, dens, r)
        if rng.random() < cone:  # a cone under the shoot
            q = p + _dir(a + 2.5) * 3
            cv.capsule(p, q, 2.0, 1.4, rgb(96, 76, 54), rgb(126, 102, 72), hamp=1.5, rough=0.8, hbase=1.4)


def paint_young_pine(cv, rng, rect, nwhorl, shoot, nl):
    """A young pine from the side: a leader, whorls of branches rising from it and turning up at their ends, dense
    with shoots down to the ground; the widest of them a fifth of the way up."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3.0
    H, hw = h - 10 - shoot, w * 0.5 - 6
    lead = lambda f: np.array([cx + 2.0 * math.sin(2.6 * f + 1.0) * f, by - H * f])
    for k in range(24):
        cv.capsule(lead(k / 24), lead((k + 1) / 24), 3.0 * (1 - 0.75 * k / 24), 3.0 * (1 - 0.75 * (k + 1) / 24), rgb(60, 48, 38), rgb(96, 78, 58), hamp=1.6,
                   rough=0.85, shade=0.25, hbase=0.5)
    jobs = []  # (foot, bearing, length, depth: 0 behind .. 1 in front)
    for i in range(nwhorl):
        f = 0.03 + 0.85 * (i + rng.uniform(-0.15, 0.15)) / (nwhorl - 1)
        f = float(np.clip(f, 0.02, 0.9))
        reach = hw * (0.45 + 0.55 * min(1.0, f / 0.14)) * (1 - f) ** 0.6
        for sg, depth, kf in ((-1, 0.5, 1.0), (1, 0.5, 1.0), (-1, 0.0, 0.55), (1, 0.0, 0.5), (-1, 1.0, 0.45), (1, 1.0, 0.5), (1, 1.0, 0.12), (-1, 0.0, 0.15)):
            a0 = sg * (1.32 - 0.5 * f + rng.normal(0, 0.1))
            jobs.append((lead(f), a0, max(reach * kf * rng.uniform(0.6, 1.1), shoot * 0.6), depth, f))
    jobs.sort(key=lambda j: (j[3], -j[4]))
    for p, a0, ln, depth, f in jobs:
        n = max(2, int(ln / (shoot * 0.7)))
        q, a = p.copy(), a0
        lit0 = (0.12, 0.5, 0.8)[int(depth * 2)]
        for s in range(n):
            a = a * (0.94 if s < n - 2 else 0.6)  # turning up towards its end
            e = q + _dir(a) * ln / n
            if not _inside(e, rect, 3):
                break
            cv.capsule(q, e, 1.3, 1.0, rgb(70, 54, 40), rgb(100, 80, 58), hamp=1.0, rough=0.85, hbase=depth)
            lit = float(np.clip(lit0 + 0.35 * f + rng.normal(0, 0.12), 0.05, 1))
            for da in (-0.8, 0.8, 0.0):
                brush(cv, rng, rect, e, a * 0.45 + da + rng.normal(0, 0.2), shoot * rng.uniform(0.7, 1.0), nl, YNG, lit * (0.7 if da else 1.0), depth * 2 + 0.2, 0.8)
            q = e
    top = lead(1.0)
    for da in (-0.9, -0.45, 0.45, 0.9, 0.0):
        brush(cv, rng, rect, top - (0, shoot * 0.2), da + rng.normal(0, 0.08), shoot * (1.25 if da == 0 else 0.8), nl, YNG, 0.95, 3.0)


SB_TWIG = dict(step=7.0, wig=0.2, droop=0.0, margin=6, inset=10, wmin=1.0, branch=(0.62, 0.5, 0.3), first=1, fork=(0.45, 1.0), extra=9.0, oval=True)
SB_DOME = dict(SB_TWIG, step=6.0, oval=False, dome=True, branch=(0.66, 0.55, 0.36))
FINE = dict(step=7.0, wig=0.24, droop=0.0, margin=4, wmin=0.8, branch=(0.6, 0.5, 0.36), first=1, fork=(0.3, 0.9), extra=10.0, oval=False)


def sb_leaves(cv, rng, rect, p, a, n, ll, lit, spread=1.5, hb=1.0):
    """Sea buckthorn's leaves about p on a twig heading a: narrow, standing off it and forward, silvery."""
    for _ in range(n):
        q = p + rng.normal(0, spread, 2)
        b = a + (1 if rng.random() < 0.5 else -1) * rng.uniform(0.3, 1.15)
        ln = ll * rng.uniform(0.75, 1.2)
        if _inside(q + _dir(b) * ln, rect, 2) and _inside(q, rect, 2):
            c = _tri(SBK, lit * rng.uniform(0.45, 1.35)) * rng.uniform(0.93, 1.07)
            cv.leaf(q, b, ln, max(1.9, ll * 0.24), c, hamp=0.9, rough=0.45, shade=0.2, rib=0.2)


def paint_buckthorn(cv, rng, rect, starts, st, ll, berry=0.5, br_r=1.5, dead=()):
    """Sea buckthorn: grey forking twigs from `starts` (point, bearing, length, width), thorny; narrow silvery leaves
    along the finer ones and in a spray at every end; orange berries crowded on the older twigs under them. Those
    numbered in `dead` bare."""
    live = []
    for k, (p, a, ln, w) in enumerate(starts):
        segs, tips = [], []
        _grow(rng, rect, np.array(p, float), a, ln, w, 0, st, segs, tips)
        for p0, q, w0, w1, depth in segs:
            c = _mix(rgb(78, 72, 66), rgb(142, 136, 126), rng.random())
            cv.capsule(p0, q, w0 * 0.5, w1 * 0.5, c * 0.88, c, hamp=1.2, rough=0.8, shade=0.25, hbase=1 - 0.3 * depth)
            if rng.random() < 0.3:  # a thorn
                m = (p0 + q) / 2
                cv.capsule(m, m + _dir(rng.uniform(-3.1, 3.1)) * rng.uniform(2.5, 4.5), 0.6, 0.3, c * 0.9, c, hamp=0.6, rough=0.8)
        if k not in dead:
            live.append((segs, tips))
    hgt = rect[3] - rect[1]
    lit_at = lambda p: float(np.clip(0.3 + 0.6 * (rect[3] - p[1]) / hgt + rng.normal(0, 0.14), 0.1, 1))
    bear = lambda p0, q: math.atan2(q[0] - p0[0], -(q[1] - p0[1]))
    for segs, tips in live:  # the leaves behind, in the thicket's shade
        for p0, q, w0, w1, depth in segs:
            if depth >= 1:
                sb_leaves(cv, rng, rect, (p0 + q) / 2, bear(p0, q), 3, ll, 0.12 + 0.2 * rng.random(), 2.0, 0.6)
    for segs, tips in live:  # the sprays at the shoots' ends
        for p0, a0, depth in tips:
            lit = lit_at(p0)
            for s in range(3):
                sb_leaves(cv, rng, rect, p0 - _dir(a0) * ll * 0.5 * (2 - s), a0, 3, ll, lit, 1.2, 1.4)
    for segs, tips in live:  # the berries, hard against the older twigs under them
        for p0, q, w0, w1, depth in segs:
            if depth >= 1 and rng.random() < berry:
                for _ in range(int(rng.integers(4, 9))):
                    c = _mix(p0, q, rng.random()) + rng.normal(0, br_r * 1.1, 2)
                    if _inside(c, rect, 3):
                        col = _mix(rgb(206, 98, 16), rgb(246, 158, 36), rng.random())
                        cv.capsule(c, c, br_r, br_r, col, col, hamp=1.6, rough=0.3, shade=0.0, hbase=1.8)
                        cv.capsule(c - (br_r * 0.3, br_r * 0.3), c - (br_r * 0.3, br_r * 0.3), br_r * 0.4, br_r * 0.4, col * 1.15 + 0.08, col * 1.15 + 0.08, hamp=0.4,
                                   rough=0.2, shade=0.0, hbase=2.6)
    for segs, tips in live:  # a few leaves before them
        for p0, q, w0, w1, depth in segs:
            if depth >= 1 and rng.random() < 0.3:
                sb_leaves(cv, rng, rect, (p0 + q) / 2, bear(p0, q), 2, ll, lit_at(q), 2.0, 2.4)


def sprig(cv, rng, rect, p, a, ln, cols, lit, ll, lw, twig, hb=0.0, step=2.4, wig=0.1):
    """A shoot in small oval leaves, set singly to either side of it: from p along a."""
    q, sg = np.array(p, float), 1
    n = max(2, int(ln / step))
    for i in range(n):
        a += rng.normal(0, wig)
        e = q + _dir(a) * step
        if not _inside(e, rect, 3):
            break
        cv.capsule(q, e, 0.42, 0.36, twig, twig, hamp=0.8, rough=0.75, hbase=hb)
        c = _tri(cols, lit * rng.uniform(0.45, 1.3)) * rng.uniform(0.93, 1.07)
        b = a + sg * rng.uniform(0.5, 1.0)
        if _inside(e + _dir(b) * ll, rect, 2):
            cv.leaf(e, b, ll * rng.uniform(0.8, 1.15), lw, c, hamp=0.9, rough=0.45, shade=0.2, rib=0.15)
        q, sg = e, -sg
    if _inside(q + _dir(a) * ll, rect, 2):
        cv.leaf(q, a, ll, lw, _tri(cols, min(1.0, lit * 1.2)), hamp=0.9, rough=0.45, shade=0.2, rib=0.15)


def _blob_edge(rng, n=5):
    """A ragged round outline: the radius (about 1) by bearing."""
    ph, am = rng.uniform(0, 6.28, n), rng.uniform(0.03, 0.09, n)
    return lambda th: 1 + sum(am[k] * math.sin((k + 2) * th + ph[k]) for k in range(n))


def paint_willow_top(cv, rng, rect):
    """Creeping willow looked down on: thin red-brown shoots lying every way over one another, small oval leaves
    either side of them, silver where they turn their backs."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    c0 = np.array([rect[0] + w / 2, rect[1] + h / 2])
    edge = _blob_edge(rng)
    for layer in range(3):
        for _ in range(190):
            th, rr = rng.uniform(0, 6.28), math.sqrt(rng.random())
            p = c0 + np.array([math.cos(th), math.sin(th)]) * rr * edge(th) * (w / 2 - 12) * 0.92
            lit = (0.15, 0.5, 0.85)[layer] + rng.normal(0, 0.1)
            sprig(cv, rng, rect, p, rng.uniform(0, 6.28), rng.uniform(12, 26), CWL, lit, 5.0, 3.0, _mix(rgb(66, 44, 32), rgb(104, 72, 48), rng.random()), float(layer))


def paint_willow_side(cv, rng, rect):
    """The mat from the side: shoots rising out of the sand and leaning every way, a low uneven dome."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    for layer in range(3):
        for _ in range(110):
            xn = rng.uniform(-0.95, 0.95)
            top = (h - 10) * (1 - abs(xn) ** 2.6) ** 0.55 * rng.uniform(0.35, 1.0)
            p = np.array([rect[0] + w / 2 + xn * (w / 2 - 8), rect[3] - 3.0])
            a = rng.normal(0, 0.45) + 0.5 * xn
            sprig(cv, rng, rect, p, a, max(8.0, top / max(math.cos(a), 0.5)), CWL, (0.15, 0.5, 0.85)[layer] + rng.normal(0, 0.1), 4.6, 2.8,
                  _mix(rgb(66, 44, 32), rgb(104, 72, 48), rng.random()), float(layer), wig=0.16)


def crow_shoot(cv, rng, rect, p, a, ln, lit, dead, hb):
    """A crowberry shoot: a little bottle brush of needle leaves, 2 px long, close along it."""
    if dead:
        col = lambda r: _mix(rgb(84, 56, 36), rgb(142, 102, 66), r.random()) * r.uniform(0.9, 1.08)
    else:
        col = lambda r: _tri(CRW, lit * r.uniform(0.4, 1.35)) * r.uniform(0.92, 1.08)
    br.feather(cv, rng, rect, p, a, ln, col, hb, nl=2.7, twig=rgb(64, 44, 32) if dead else rgb(30, 34, 20), r=0.85)


def paint_crow_top(cv, rng, rect):
    """Crowberry looked down on: shoots crowded every way, very dark; two or three patches dead and brown; the mat's
    edge ragged, shoots straggling out of it over the sand."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    c0 = np.array([rect[0] + w / 2, rect[1] + h / 2])
    R = w / 2 - 10
    edge = _blob_edge(rng, 7)
    deadc = [c0 + np.array([math.cos(t), math.sin(t)]) * R * f for t, f in ((0.8, 0.5), (3.6, 0.62), (5.3, 0.3))]
    deadr = (R * 0.2, R * 0.16, R * 0.12)
    isdead = lambda p: any(np.linalg.norm(p - c) < r * rng.uniform(0.7, 1.3) for c, r in zip(deadc, deadr))
    for _ in range(420):  # the dark of the mat under the shoots
        th, rr = rng.uniform(0, 6.28), math.sqrt(rng.random())
        p = c0 + np.array([math.cos(th), math.sin(th)]) * rr * edge(th) * R * 0.8
        c = rgb(52, 36, 26) if isdead(p) else rgb(12, 20, 12) * rng.uniform(0.8, 1.3)
        cv.capsule(p, p + rng.normal(0, 3, 2), 4.5, 3.5, c, c, hamp=0.3, rough=0.8, shade=0.0, hbase=-0.5)
    for layer in range(3):
        for _ in range(520):
            th, rr = rng.uniform(0, 6.28), math.sqrt(rng.random())
            p = c0 + np.array([math.cos(th), math.sin(th)]) * rr * edge(th) * R * 0.86
            a = rng.uniform(0, 6.28) if rr < 0.8 else math.atan2(math.cos(th), -math.sin(th)) + rng.normal(0, 0.7)  # the outer ones straggling out
            crow_shoot(cv, rng, rect, p, a, rng.uniform(9, 22), (0.12, 0.45, 0.85)[layer] + rng.normal(0, 0.12), isdead(p), float(layer))


def paint_crow_side(cv, rng, rect):
    """The mat from the side: short shoots standing close, their ends turned up; lower and thinner at its ends."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    for layer in range(3):
        for _ in range(260):
            xn = rng.uniform(-0.97, 0.97)
            top = (h - 8) * (1 - abs(xn) ** 3.0) ** 0.5 * rng.uniform(0.3, 1.0)
            p = np.array([rect[0] + w / 2 + xn * (w / 2 - 6), rect[3] - 2.5 - rng.uniform(0, 0.25) * top])
            a = rng.normal(0, 0.6) + 0.5 * xn
            crow_shoot(cv, rng, rect, p, a, max(6.0, top * 0.8), (0.12, 0.45, 0.85)[layer] + rng.normal(0, 0.12), abs(xn - 0.35) < 0.08 and rng.random() < 0.8, float(layer))


def _root(cv, rng, rect, pts, w0, w1, hb=0.0):
    """A root along `pts`, tapering."""
    n = len(pts) - 1
    k = rng.uniform(0.0, 1.0)
    for i in range(n):
        if not (_inside(pts[i], rect, 2) and _inside(pts[i + 1], rect, 2)):
            continue
        c = _mix(ROOTC[0], ROOTC[1], float(np.clip(k + rng.normal(0, 0.1), 0, 1)))
        cv.capsule(pts[i], pts[i + 1], _mix(w0, w1, i / n) * 0.5, _mix(w0, w1, (i + 1) / n) * 0.5, c * 0.85, c, hamp=1.5, rough=0.85, shade=0.3, hbase=hb)


def _wander(rng, p, q, n, amp):
    """A path from p to q, wandering off the straight line (most in its middle) through n bends, rounded."""
    p, q = np.array(p, float), np.array(q, float)
    side = np.array([-(q - p)[1], (q - p)[0]])
    off = [0.0]
    for i in range(n):
        off.append(off[-1] * 0.7 + rng.normal(0, amp))
    out = []
    for j in range(n * 4 + 1):
        t = j / (n * 4)
        i, f = min(int(t * n), n - 1), t * n - min(int(t * n), n - 1)
        f = f * f * (3 - 2 * f)
        out.append(p + (q - p) * t + side * (off[i] + (off[i + 1] - off[i]) * f) * math.sin(math.pi * t) ** 0.6)
    return out


def paint_roots_side(cv, rng, rect):
    """The bared roots from the side: the old surface roots running level along the top, the others coming down
    from them to the sand, crossing, forking; thin ones hanging between."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    x0, x1, top, by = rect[0] + 5.0, rect[2] - 5.0, rect[1] + 8.0, rect[3] - 3.0
    for _ in range(46):  # thin roots, behind
        x = rng.uniform(x0 + 6, x1 - 6)
        ya = top + rng.uniform(0, 0.25) * h
        _root(cv, rng, rect, _wander(rng, (x, ya), (x + rng.normal(0, 0.1 * h), ya + rng.uniform(0.25, 0.7) * (by - ya)), 6, 0.03), 1.5, 0.8, 0.0)
    for _ in range(int(w / 22)):  # the roots coming down
        x = rng.uniform(x0 + 4, x1 - 4)
        ya = top + rng.uniform(0.02, 0.2) * h
        xe = float(np.clip(x + rng.normal(0, 0.3 * h), x0, x1))
        pts = _wander(rng, (x, ya), (xe, by), 8, 0.05)
        wd = rng.uniform(3.0, 7.0)
        _root(cv, rng, rect, pts, wd, wd * 0.45, 1.0)
        if rng.random() < 0.6:  # a fork
            i = int(rng.integers(2, 6))
            _root(cv, rng, rect, _wander(rng, pts[i * 4], (float(np.clip(pts[i * 4][0] + rng.normal(0, 0.35 * h), x0, x1)), by), 4, 0.05), wd * 0.6, wd * 0.3, 1.2)
    for k in range(3):  # the old surface roots
        ya = top + (2 + 9 * k) * rng.uniform(0.8, 1.2)
        _root(cv, rng, rect, _wander(rng, (x0, ya), (x1, ya + rng.normal(0, 5)), 14, 0.02), rng.uniform(6.0, 9.0), rng.uniform(4.0, 6.0), 2.0)


def build_textures():
    rng = np.random.default_rng(12101)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    # the barks: painted, the pines' then overlaid with the scan (its relief and detail, the painted strip's colour)
    paint_bark(cv, rng, BP_BARK, rgb(24, 22, 21), rgb(76, 71, 67), rgb(128, 123, 116), 2.0, 0, 0.66, warm=rgb(98, 84, 72), plates=0.5)
    bu.scan_bark(cv, BP_BARK, "pine_bark", BP_VPER, 2 * math.pi * 0.2)
    paint_bark(cv, rng, SP_ORANGE, rgb(112, 66, 42), rgb(176, 116, 76), rgb(214, 164, 120), 1.2, 0.1, 0.3, warm=rgb(190, 132, 86), plates=0.3)
    paint_bark(cv, rng, SP_TRANS, rgb(112, 66, 42), rgb(176, 116, 76), rgb(214, 164, 120), 1.2, 0.1, 0.3, warm=rgb(190, 132, 86), plates=0.3)
    s = _sub(SP_TRANS)
    orange = cv.rgb[s].copy(), cv.hgt[s].copy(), cv.rough[s].copy()
    for rect in (SP_BARK, SP_TRANS):
        paint_bark(cv, rng, rect, rgb(40, 33, 29), rgb(104, 89, 76), rgb(150, 133, 116), 2.0, 0, 0.6, warm=rgb(126, 98, 74), plates=0.4)
        bu.scan_bark(cv, rect, "pine_bark", SP_VPER, 2 * math.pi * 0.17)
    rows = (np.arange(orange[1].shape[0]) + 0.5) / orange[1].shape[0]  # 0 at the strip's top
    t = smoothstep(0.8, 0.15, rows[:, None] + 0.12 * _noise(rng, SP_TRANS, 2.0, 2) + 0.1 * np.clip(cv.hgt[s], -1.5, 1.5))  # the plates' faces flake to orange first
    cv.rgb[s] = cv.rgb[s] + (orange[0] - cv.rgb[s]) * t[..., None]
    cv.hgt[s] = cv.hgt[s] + (orange[1] - cv.hgt[s]) * t
    cv.rough[s] = cv.rough[s] + (orange[2] - cv.rough[s]) * t
    paint_bark(cv, rng, DEAD, rgb(92, 88, 84), rgb(156, 152, 146), rgb(202, 198, 192), 3.0, 0.3, 0.45, warm=rgb(150, 138, 122))
    s = _sub(DEAD)  # shreds of dark bark still on it
    g = (smoothstep(1.0, 1.7, _noise(rng, DEAD, 2.0, 2, sy=0.4)) * 0.7)[..., None]
    cv.rgb[s] = cv.rgb[s] + (rgb(58, 52, 48) - cv.rgb[s]) * g
    paint_bark(cv, rng, ROOT, rgb(50, 44, 40), rgb(110, 102, 94), rgb(160, 152, 142), 3.0, 0.2, 0.5, warm=rgb(122, 102, 84))
    paint_bark(cv, rng, STEM, rgb(58, 52, 46), rgb(118, 110, 100), rgb(160, 152, 140), 1.5, 0.1, 0.35, warm=rgb(112, 94, 74))
    # the cards
    for rect in BP_TUFTS:
        paint_pine_tuft(cv, rng, rect, BLK, 11, 20.0, 11.0, (rgb(40, 34, 30), rgb(70, 58, 48), rgb(98, 80, 60)), dens=1.1, side=7)
    for rect in SP_TUFTS:
        paint_pine_tuft(cv, rng, rect, SCO, 9, 14.0, 8.0, (rgb(104, 72, 50), rgb(138, 98, 66), rgb(150, 110, 76)), dens=1.5, side=11, cone=0.2, r=0.75, tw=0.55)
    paint_young_pine(cv, rng, YP_SIDE[0], 6, 19.0, 11.5)
    paint_young_pine(cv, rng, YP_SIDE[1], 9, 17.0, 9.5)
    for rect in SB_SPRAY:
        foot = ((rect[0] + rect[2]) * 0.5, rect[3] - 3.0)
        h = rect[3] - rect[1]
        paint_buckthorn(cv, rng, rect, [(foot, a + rng.normal(0, 0.08), h * rng.uniform(0.7, 0.95), 3.8) for a in (-0.8, -0.3, 0.25, 0.75)], SB_TWIG, 11.0, berry=0.2,
                        br_r=1.7)
    for rect, ll, rr in zip(SB_SIDE, (7.0, 5.6), (1.3, 1.1)):  # the thickets: stems fanning from the foot, uneven, some reaching out of the mass
        foot = ((rect[0] + rect[2]) * 0.5, rect[3] - 3.0)
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        starts = []
        for a in list(np.linspace(-1.35, 1.35, 15)) + [-0.8, 0.2, 1.0]:
            a = a + rng.normal(0, 0.06)
            ln = min((h - 20) / max(math.cos(a), 0.3), (w * 0.5 - 16) / max(abs(math.sin(a)), 0.2)) * rng.uniform(0.6, 0.98)
            ln *= (0.8 + 0.2 * abs(math.sin(a)) ** 1.5) * (0.78, 0.9, 1.0, 1.0)[int(rng.integers(4))]  # a round head, not a pointed one; some stems short
            starts.append(((foot[0] + rng.normal(0, 7), foot[1]), a, ln * 1.5, 4.4))
        paint_buckthorn(cv, rng, rect, starts, dict(SB_DOME, extra=6.0, wig=0.13), ll, berry=0.06, br_r=rr, dead=(15,))
    paint_willow_top(cv, rng, CW_TOP)
    paint_willow_side(cv, rng, CW_SIDE)
    paint_crow_top(cv, rng, CB_TOP)
    paint_crow_side(cv, rng, CB_SIDE)
    bu.paint_dead_spray(cv, rng, DEAD_TWIG, GREY, horizontal=False, w0=6.0, n=3)
    foot = ((ROOT_FINE[0] + ROOT_FINE[2]) * 0.5, ROOT_FINE[3] - 3.0)
    for a in (-0.7, -0.35, 0.0, 0.3, 0.65):
        segs, tips = [], []
        _grow(rng, ROOT_FINE, np.array([foot[0] + 40 * a, foot[1]]), a * 0.5 + rng.normal(0, 0.1), (ROOT_FINE[3] - ROOT_FINE[1]) * rng.uniform(0.6, 0.95), 3.0, 0, FINE, segs, tips)
        for p0, q, w0, w1, depth in segs:
            c = _mix(ROOTC[0], ROOTC[1], rng.random())
            cv.capsule(p0, q, w0 * 0.5, w1 * 0.5, c * 0.88, c, hamp=1.2, rough=0.85, shade=0.25, hbase=1 - 0.3 * depth)
    for rect in ROOT_SIDE:
        paint_roots_side(cv, rng, rect)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def trunk(mb, at, ys, rad, sides, rect, vper, v0=0.0, ground=True):
    """An upright trunk through at(y) at the heights `ys`, rad(y) thick; the strip goes once round it and once up
    every `vper` metres, there and back. `ground`: its lowest ring lies on the ground."""
    x0, y0, x1, y1 = rect[0] + 1.0, rect[1] + 2.0, rect[2] - 1.0, rect[3] - 2.0
    rings = []
    for i, y in enumerate(ys):
        m = ((v0 + y) / vper) % 2.0
        v = (y1 - (y1 - y0) * (m if m <= 1 else 2 - m)) / SIZE
        ids, nr = [], []
        for j in range(sides):
            a = 2 * math.pi * j / sides
            d = np.array([math.cos(a), 0.0, -math.sin(a)])
            p = at(y) + d * rad(y)
            if ground and i == 0:
                p[1] = 0.0
            ids.append(mb.vert(p))
            nr.append(d)
        rings.append((ids, nr, v))
    for (ia, na, va), (ib, nb, vb) in zip(rings, rings[1:]):
        for j in range(sides):
            k = (j + 1) % sides
            ua, ub = (x0 + (x1 - x0) * j / sides) / SIZE, (x0 + (x1 - x0) * (j + 1) / sides) / SIZE
            mb.tri((ia[j], ia[k], ib[k]), ((ua, va), (ub, va), (ub, vb)), (na[j], na[k], nb[k]))
            mb.tri((ia[j], ib[k], ib[j]), ((ua, va), (ub, vb), (ua, vb)), (na[j], nb[k], nb[j]))


def _tuft(mb, rng, c, s, cn, cells, level=True, squat=1.0):
    """A pine's needle tufts about c: two upright cards crossing and one lying nearly level, for whoever looks up
    into the crown. `squat`: the upright cards' height over the cell's own (a black pine's flat plates)."""
    rect = cells[int(rng.integers(len(cells)))]
    w = s * (rect[2] - rect[0]) / (rect[3] - rect[1])
    a = rng.uniform(0, math.pi)
    for k in range(2):
        card(mb, rng, c - UP * s * squat * 0.42, unit(UP + rng.normal(0, 0.1, 3)), _hz(a + k * math.pi / 2 + rng.normal(0, 0.2)), s * squat, w, rect, cn)
    if level:
        az = rng.uniform(0, 6.28)
        tl = math.radians(rng.uniform(8, 24))
        u = _hz(az) * math.cos(tl) + UP * math.sin(tl)
        card(mb, rng, c - u * s * 0.5 + UP * s * 0.05, u, _hz(az + math.pi / 2), s, w, cells[int(rng.integers(len(cells)))], cn)


def _dead_limb(mb, rng, a, out, L, r, twigs=True, droop=(0.0, 0.3)):
    """A dead limb from a: a grey stub, and (twigs) its bare twigs on a card beyond it."""
    dr = rng.uniform(*droop)
    e = a + out * L * 0.4 - UP * L * 0.4 * dr * 0.5
    tube(mb, [a, e], [r, r * 0.6], 3, DEAD, 1.6, v0=rng.uniform(0, 1))
    if twigs:
        ax = unit(out - UP * dr)
        roll = rng.normal(0, 0.5)
        side = unit(np.cross(ax, UP) * math.cos(roll) + np.cross(ax, np.cross(ax, UP)) * math.sin(roll))
        cn = lambda p: unit(out * 0.6 + UP * 0.6)
        card(mb, rng, a + ax * L * 0.3, ax, side, L * 0.7, L * 0.7 * (DEAD_TWIG[2] - DEAD_TWIG[0]) / (DEAD_TWIG[3] - DEAD_TWIG[1]) * 1.1, DEAD_TWIG, cn)


def build_blackpine(seed, size, nlimb, cbf, lean=0.0, ndead=9):
    """A black pine of the dune plantation: a near-straight trunk, clear to `cbf` of its height but for dead limbs;
    above, heavy limbs standing out nearly level and turning up, forking, clouds of needles at their ends and
    along them; no leader: the topmost limbs spread level, the crown flat on top and widest high up."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    lv = _hz(rng.uniform(0, 6.28)) * math.tan(math.radians(lean))
    sway = [rng.normal(0, 0.005 * height, 3) * np.array([1, 0, 1]) for _ in range(2)]
    at = lambda y: UP * y + lv * y * (1 - 0.35 * y / height) + sway[0] * math.sin(math.pi * y / height) + sway[1] * (y / height) ** 2
    r0 = 0.0085 * height + 0.07
    rad = lambda y: r0 * (0.84 + 0.16 * math.exp(-y / 0.6)) * (1 - 0.8 * (y / height) ** 1.3) + 0.02
    trunk(mb, at, [f * height for f in (0.0, 0.025, 0.2, 0.4, 0.58, 0.74, 0.86, 0.94)], rad, 6, BP_BARK, BP_VPER, rng.uniform(0, 9))
    cb = cbf * height
    centre = at(0.8 * height)
    cn = lambda p: unit(unit(np.asarray(p) - centre) * 0.75 + UP * 0.55)
    s0 = 0.14 * R + 0.8
    ytop = height - s0 * 0.45  # the highest a tuft's middle goes
    nw = max(3, round(nlimb / 3.4))  # the limbs in whorls, sky between them: the crown in plates
    az = rng.uniform(0, 6.28)
    for k in range(nlimb):
        wh = min(nw - 1, k * nw // nlimb)
        u = (wh + 0.5 + rng.uniform(-0.34, 0.34)) / nw
        y = cb + (0.95 * height - cb) * u
        az += 2.39996 + rng.normal(0, 0.3)
        L = (R * (0.62 + 0.38 * math.sin(math.pi * (0.2 + 0.62 * u))) - s0 * 0.6) * rng.uniform(0.5, 1.0)
        out, tang = _hz(az), _hz(az + math.pi / 2)
        a = at(y)
        e = a + out * L + UP * min(L * rng.uniform(0.04, 0.26) * (0.5 + u), ytop - y)
        m = _mix(a, e, 0.55) - UP * L * rng.uniform(0.05, 0.13) * (1.3 - u) + rng.normal(0, 0.04 * L, 3)
        r = rad(y) * 0.45 + 0.022
        tube(mb, [a, m, e], [r, r * 0.7, r * 0.32], 4, BP_BARK, BP_VPER, v0=rng.uniform(0, 3))
        _tuft(mb, rng, e + UP * s0 * 0.05, s0 * rng.uniform(0.9, 1.15), cn, BP_TUFTS, squat=0.85)
        for sg in ((1, -1) if rng.random() < 0.6 else (1 if rng.random() < 0.5 else -1,)):  # its forks, in the plate
            f = m + tang * sg * L * rng.uniform(0.28, 0.5) + out * L * rng.uniform(0.05, 0.35) + UP * L * rng.uniform(0.04, 0.16)
            f[1] = min(f[1], ytop)
            tube(mb, [m, f], [r * 0.5, r * 0.22], 3, BP_BARK, BP_VPER, v0=rng.uniform(0, 3))
            _tuft(mb, rng, f + UP * s0 * 0.05, s0 * rng.uniform(0.8, 1.05), cn, BP_TUFTS, squat=0.85)
        if rng.random() < 0.5:
            _tuft(mb, rng, _mix(a, m, 0.75) + UP * s0 * 0.2 + tang * rng.normal(0, 0.12) * L, s0 * rng.uniform(0.7, 0.9), cn, BP_TUFTS, level=False, squat=0.85)
    a0 = rng.uniform(0, 6.28)
    for k in range(5):  # the top: no leader, tufts spread level
        _tuft(mb, rng, at(0.93 * height) * np.array([1, 0, 1]) + UP * ytop * rng.uniform(0.975, 1.0) + _hz(a0 + k * 1.7) * R * (0.06 if k == 0 else rng.uniform(0.18, 0.42)),
              s0 * rng.uniform(0.9, 1.1), cn, BP_TUFTS, squat=0.85)
    for k in range(ndead):  # dead limbs under the crown, their bare twigs still on them
        y = height * (0.24 + (cbf + 0.04 - 0.24) * (k + rng.uniform(0, 1)) / ndead)
        out = _hz(az + 2.1 * k + rng.normal(0, 0.4))
        _dead_limb(mb, rng, at(y) + out * rad(y) * 0.6, out, R * rng.uniform(0.3, 0.75) * (0.5 + 0.5 * y / cb), 0.045, twigs=k % 4 != 3)
    return fit(mb, size)


def build_scotspine(seed, size, nlimb, wind=0.08):
    """A Scots pine in the dunes' wind: a crooked trunk leaning off it, grey-brown below, orange above; a few heavy
    crooked limbs, most of them to leeward, carrying an open flat crown of tufts."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    lee = _hz(rng.uniform(0, 6.28))
    kd = [_hz(rng.uniform(0, 6.28)) * rng.uniform(0.012, 0.022) * height for _ in range(2)]
    ph = rng.uniform(0, 6.28, 2)
    at = lambda y: (UP * y + lee * wind * height * (y / height) ** 1.7 + kd[0] * math.sin(2.2 * math.pi * y / height + ph[0]) * min(1.0, y / 1.5)
                    + kd[1] * math.sin(3.7 * math.pi * y / height + ph[1]) * min(1.0, y / 1.5))
    r0 = 0.0105 * height + 0.05
    rad = lambda y: r0 * (0.82 + 0.18 * math.exp(-y / 0.5)) * (1 - 0.78 * (y / height) ** 1.25) + 0.02
    h1, h2 = 0.3 * height, 0.47 * height
    trunk(mb, at, [0.0, 0.03 * height, 0.15 * height, h1], rad, 6, SP_BARK, SP_VPER, rng.uniform(0, 9))
    trunk(mb, at, [h1, (h1 + h2) / 2, h2], rad, 6, SP_TRANS, h2 - h1, -h1, ground=False)  # (the strip once, foot to top)
    trunk(mb, at, [f * height for f in (0.47, 0.58, 0.69, 0.8, 0.88)], rad, 6, SP_ORANGE, SP_VPER, rng.uniform(0, 9), ground=False)
    centre = at(0.82 * height)
    cn = lambda p: unit(unit(np.asarray(p) - centre) * 0.75 + UP * 0.55)
    s0 = 0.24 * R + 0.95
    ytop = height - s0 * 0.56
    az = rng.uniform(0, 6.28)
    for k in range(nlimb + 1):
        top = k == nlimb  # the trunk's own end, bent over to leeward
        u = (k + rng.uniform(0.2, 0.8)) / nlimb
        y = 0.88 * height if top else height * (0.56 + 0.32 * u)
        az += 2.39996 + rng.normal(0, 0.4)
        out = unit(_hz(az) + lee * 0.75) if not top else unit(lee + _hz(az) * 0.4)
        L = (R * rng.uniform(0.55, 1.0) - s0 * 0.35) * (0.55 if top else 1.0)
        a = at(y)
        r = rad(y) * (0.9 if top else 0.55) + 0.015
        pts, d = _crooked(rng, a, unit(out + UP * (0.9 if top else rng.uniform(0.25, 0.6))), L * 1.1, 3, 0.3, 0.05)
        for q in pts[1:]:
            q[1] = min(q[1], ytop + 0.1 * s0)
        tube(mb, pts, [r, r * 0.75, r * 0.5, r * 0.25], 4, SP_ORANGE, SP_VPER, v0=rng.uniform(0, 3))
        _tuft(mb, rng, np.minimum(pts[3] + UP * s0 * 0.1, [9e9, ytop, 9e9]), s0 * rng.uniform(0.9, 1.15), cn, SP_TUFTS)
        _tuft(mb, rng, np.minimum(pts[2] + UP * s0 * 0.3 + rng.normal(0, 0.15, 3), [9e9, ytop, 9e9]), s0 * rng.uniform(0.75, 1.0), cn, SP_TUFTS, level=top)
        tang = unit(np.cross(d, UP))
        for sg in ((1, -1) if not top else (1,)):  # forks
            if rng.random() < 0.8:
                i = 1 if sg > 0 else 2
                f = pts[i] + tang * sg * L * rng.uniform(0.3, 0.55) + out * L * rng.uniform(0.1, 0.3) + UP * L * rng.uniform(0.15, 0.35)
                f[1] = min(f[1], ytop)
                tube(mb, [pts[i], _mix(pts[i], f, 0.5) + rng.normal(0, 0.06 * L, 3), f], [r * 0.45, r * 0.3, r * 0.15], 3, SP_ORANGE, SP_VPER, v0=rng.uniform(0, 3))
                _tuft(mb, rng, f + UP * s0 * 0.1, s0 * rng.uniform(0.8, 1.05), cn, SP_TUFTS)
    for k in range(4):  # dead limbs below
        y = height * rng.uniform(0.3, 0.56)
        out = _hz(az + 1.9 * k + rng.normal(0, 0.3))
        _dead_limb(mb, rng, at(y) + out * rad(y) * 0.6, out, R * rng.uniform(0.25, 0.6), 0.04, twigs=k < 2, droop=(0.0, 0.4))
    return fit(mb, size)


def build_deadpine(seed, size, nstub, broken):
    """A dead pine standing: its bleached trunk, a little crooked; the stubs of its limbs up the upper two thirds,
    a few of them longer with bare twigs; its top broken off in a splinter (`broken`), or thin, forked and bare."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    full = height / (0.72 if broken else 1.0)  # as tall as it stood
    lv = _hz(rng.uniform(0, 6.28)) * rng.uniform(0.01, 0.035)
    kd = _hz(rng.uniform(0, 6.28)) * 0.012 * height
    at = lambda y: UP * y + lv * y + kd * math.sin(2.4 * math.pi * y / full) * min(1.0, y / 1.5)
    r0 = 0.0085 * full + 0.06
    rad = lambda y: r0 * (0.84 + 0.16 * math.exp(-y / 0.6)) * (1 - 0.86 * (y / full) ** 1.2) + 0.012
    fr = (0.0, 0.03, 0.22, 0.45, 0.68, 0.85, 0.955) if broken else (0.0, 0.03, 0.2, 0.42, 0.62, 0.8, 0.93)
    trunk(mb, at, [f * height for f in fr], rad, 6, DEAD, 2.0, rng.uniform(0, 9))
    yt = fr[-1] * height
    if broken:  # the break: a splinter standing on one side of it
        sd = _hz(rng.uniform(0, 6.28))
        tube(mb, [at(yt), at(yt) + UP * (height - yt) * 0.45 + sd * rad(yt) * 0.3, at(yt) + UP * (height - yt) + sd * rad(yt) * 0.8], [rad(yt), rad(yt) * 0.55, 0.012], 5, DEAD, 2.0)
    else:  # a forked top
        a0 = rng.uniform(0, 6.28)
        for k, (el, ln) in enumerate(((1.45, 1.0), (0.9, 0.7))):
            d = _hz(a0 + k * 2.6) * math.cos(el) + UP * math.sin(el)
            ln *= (height - yt) / math.sin(el) * (1.0 if k == 0 else 0.8)
            tube(mb, [at(yt), at(yt) + d * ln * 0.5 + rng.normal(0, 0.04, 3), at(yt) + d * ln], [rad(yt), rad(yt) * 0.5, 0.01], 4, DEAD, 2.0)
    az = rng.uniform(0, 6.28)
    for k in range(nstub):
        y = height * (0.3 + 0.62 * (k + rng.uniform(0, 0.8)) / nstub)
        az += 2.39996 + rng.normal(0, 0.4)
        out = _hz(az)
        long = k % 3 == 1
        L = R * (rng.uniform(0.7, 1.0) if long else rng.uniform(0.2, 0.45)) * (1 - 0.35 * y / height)
        a = at(y) + out * rad(y) * 0.5
        r = rad(y) * 0.42 + 0.008
        if long:
            pts, _ = _crooked(rng, a, unit(out + UP * rng.uniform(0.0, 0.35)), L * 0.75, 3, 0.25, 0.04)
            tube(mb, pts, [r, r * 0.7, r * 0.45, r * 0.2], 3, DEAD, 1.6, v0=rng.uniform(0, 1))
            ax = unit(pts[3] - pts[1])
            card(mb, rng, pts[2], ax, unit(np.cross(ax, UP) + UP * rng.normal(0, 0.5)), L * 0.55, L * 0.36, DEAD_TWIG, lambda p: unit(out * 0.6 + UP * 0.6))
        else:
            tube(mb, [a, a + out * L * 0.6 + UP * L * 0.08, a + out * L + UP * L * rng.uniform(-0.15, 0.3)], [r, r * 0.75, r * 0.4], 3, DEAD, 1.6, v0=rng.uniform(0, 1))
    return fit(mb, size)


def build_youngpine(seed, size, side, nwhorl, per):
    """A young pine: the whole of it from the side on three crossed cards round a little stem, and whorls of branch
    ends (the black pine's tufts, small) rising out of it, for whoever looks down on it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    tube(mb, [np.zeros(3), UP * height * 0.45, UP * height * 0.8], [0.018 * height + 0.01, 0.012 * height, 0.004 * height], 3, BP_BARK, BP_VPER, ground=True)
    cn = lambda p: unit(unit(np.array([p[0], 0.0, p[2]]) + 1e-6) * 0.6 + UP * 0.7)
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        sd = _hz(a0 + i * math.pi / 3 + rng.normal(0, 0.1)) * 2 * R * 0.97
        card_strip(mb, rng, [(np.zeros(3), sd, 0.0), (UP * height, sd, 1.0)], side, cn)
    az = rng.uniform(0, 6.28)
    for i in range(nwhorl):
        f = 0.08 + 0.72 * i / max(1, nwhorl - 1)
        reach = R * (0.3 + 0.7 * min(1.0, f / 0.14)) * (1 - f) ** 0.72
        el = math.radians(_mix(18, 58, f))
        for k in range(per):
            az += 2 * math.pi / per + rng.normal(0, 0.15)
            out = _hz(az)
            ax = out * math.cos(el) + UP * math.sin(el)
            L = reach / math.cos(el) * rng.uniform(0.85, 1.0)
            rect = BP_TUFTS[int(rng.integers(2))]
            card(mb, rng, UP * height * f + out * 0.02, ax, _hz(az + math.pi / 2), L, L * 1.25, rect, cn, bend=rng.uniform(0.2, 0.45), bend_dir=UP)
        az += 0.6
    return fit(mb, size)


def build_seabuckthorn(seed, size, side, nstem, nspray, ndead, s):
    """Sea buckthorn: the whole thicket from the side on three crossed cards; grey stems leaning out of its middle;
    sprays of leaves and berries on cards leaning out all over its dome; a few dead thorny twigs."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        sd = _hz(a0 + i * math.pi / 3 + rng.normal(0, 0.1)) * 2 * R * 0.9
        card_strip(mb, rng, [(np.zeros(3), sd, 0.0), (UP * height * 0.9, sd, 1.0)], side, bl.mound_normal)
    for k in range(nstem):
        az = a0 + 2 * math.pi * (k + rng.uniform(-0.25, 0.25)) / nstem
        out = _hz(az)
        L, lift = R * rng.uniform(0.35, 0.65), height * rng.uniform(0.45, 0.7)
        pts = [out * 0.05, out * L * 0.4 + UP * lift * 0.45 + rng.normal(0, 0.05, 3), out * L + UP * lift]
        tube(mb, pts, [0.012 * height + 0.012, 0.008 * height + 0.008, 0.006], 3, STEM, 0.8, ground=True, v0=rng.uniform(0, 1))
    heart = UP * height * 0.3
    cn = lambda p: unit(unit(np.asarray(p) - heart) * 0.7 + UP * 0.5)
    for k in range(nspray):
        t = (k + 0.5) / nspray
        el = math.asin(_mix(0.12, 0.98, t))  # over the dome, from its skirt to its top
        az = a0 + 2.39996 * k + rng.normal(0, 0.2)
        dn = _hz(az) * math.cos(el) + UP * math.sin(el)  # the dome's outward at this card
        ss = s * rng.uniform(0.85, 1.15)
        rect = SB_SPRAY[int(rng.integers(2))]
        c = np.array([dn[0] * R, dn[1] * height, dn[2] * R]) * rng.uniform(0.66, 0.88)
        up = UP - dn * dn[1] if el < 1.2 else _hz(rng.uniform(0, 6.28))  # lying on the dome like a shingle, its foot low, its end leaning out
        ax = unit(unit(up) * 0.8 + dn * 0.45 + rng.normal(0, 0.12, 3))
        card(mb, rng, c - ax * ss * 0.45, ax, unit(np.cross(ax, dn) + rng.normal(0, 0.2, 3) + 1e-6), ss, ss * (rect[2] - rect[0]) / (rect[3] - rect[1]), rect, cn,
             bend=rng.uniform(0.1, 0.35), bend_dir=unit(dn * 0.3 + _hz(az) * 0.5 - UP * 0.3))
    for k in range(ndead):
        out = _hz(a0 + 1.0 + 2.2 * k + rng.normal(0, 0.3))
        a = out * R * rng.uniform(0.2, 0.5) + UP * height * rng.uniform(0.3, 0.6)
        L = R * rng.uniform(0.4, 0.6)
        ax = unit(out + UP * rng.uniform(0.2, 0.9))
        card(mb, rng, a, ax, unit(np.cross(ax, UP)), L, L * 0.6, DEAD_TWIG, cn)
    return fit(mb, size)


def build_mat(seed, size, side, top, ninner, nouter, tile, lift=0.0):
    """A low mat (creeping willow, crowberry): its side on three crossed cards; cards of its top lying over its
    middle like tiles; more round them, each reaching out from the mat and bending down to the sand at its
    ragged end (the mat's edge is theirs)."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        sd = _hz(a0 + i * math.pi / 3 + rng.normal(0, 0.1)) * 2 * R * 0.8
        card_strip(mb, rng, [(np.zeros(3), sd, 0.0), (UP * height * 0.97, sd, 1.0)], side, bl.mound_normal)
    for k in range(ninner):
        rr = R * 0.5 * math.sqrt((k + 0.5) / ninner)
        az = a0 + 2.39996 * k
        s = tile * rng.uniform(0.85, 1.05)
        c = _hz(az) * rr + UP * height * (0.92 - 0.3 * (rr / R) ** 2) * rng.uniform(0.85, 1.0)
        ax = unit(_hz(rng.uniform(0, 6.28)) + UP * rng.normal(0, 0.06))
        card(mb, rng, c - ax * s * 0.5, ax, unit(np.cross(ax, UP)), s, s, top, bl.mound_normal, bend=rng.uniform(0.05, 0.2), bend_dir=-UP)
    for k in range(nouter):
        az = a0 + 2 * math.pi * (k + rng.uniform(-0.25, 0.25)) / nouter
        out, tang = _hz(az), _hz(az + math.pi / 2)
        s = tile * rng.uniform(0.9, 1.1)
        foot = out * max(R - s * 0.93, 0.0) + UP * height * rng.uniform(0.6, 0.85) + tang * rng.normal(0, 0.05)
        drop = math.atan2(foot[1] - lift, s * 0.5)
        card(mb, rng, foot, unit(out + UP * 0.04), tang, s, s, top, bl.mound_normal, bend=drop, bend_dir=-UP)
    return fit(mb, size)


def build_rootplate(seed, size, nmain, nsec, nfine):
    """A pine's roots laid bare where the sand has blown out from under them. The bank stands on -Z: the old
    surface roots run along it at the model's full height; the rest come out of it there, arch out over the
    hollow and go down into the sand on +Z; thin ones hang between them (cards)."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    W, H, D = size
    zb = -D / 2  # the bank's face
    X = lambda f: (f - 0.5) * W
    for k in range(2):  # the old surface roots, level along the bank's lip
        z = zb + D * (0.1 + 0.2 * k)
        y = H * (0.97 - 0.12 * k)
        pts = [np.array([X(f), y + rng.normal(0, 0.03 * H) + (0.0 if 0 < i < 5 else -0.1 * H), z + rng.normal(0, 0.05 * D)]) for i, f in enumerate(np.linspace(0, 1, 6))]
        r = rng.uniform(0.04, 0.055)
        tube(mb, pts, [r * 0.6, r, r * 1.05, r, r * 0.8, r * 0.5], 4, ROOT, 1.2, twist=0.4, v0=rng.uniform(0, 1))
    for k in range(nmain):  # the heavy roots: out of the bank, over, and down into the sand
        f = (k + rng.uniform(0.15, 0.85)) / nmain
        x = X(0.06 + 0.88 * f)
        y0 = H * rng.uniform(0.6, 0.92)
        dx = rng.normal(0, 0.14 * W)
        reach = D * rng.uniform(0.6, 0.97)
        p0 = np.array([x, y0 - 0.12 * H, zb - 0.02])
        p1 = np.array([x + dx * 0.2, y0, zb + reach * 0.3])
        p2 = np.array([x + dx * 0.7, y0 * rng.uniform(0.55, 0.85), zb + reach * 0.75])
        p3 = np.array([x + dx, 0.0, zb + reach])
        pts = gnarl(rng, [p0, p1] + bezier(p1, p2, p3, 3)[1:], 0.04 * H)
        pts[-1][1] = 0.0
        r = rng.uniform(0.03, 0.05)
        tube(mb, pts, [r, r * 0.95, r * 0.8, r * 0.62, r * 0.45], 4, ROOT, 1.2, twist=0.5, v0=rng.uniform(0, 1))
    for k in range(nsec):  # thinner ones: down from the lip, slanting across the others
        x = X(rng.uniform(0.05, 0.95))
        z = zb + D * rng.uniform(0.1, 0.35)
        p0 = np.array([x, H * rng.uniform(0.8, 0.95), z])
        p2 = np.array([float(np.clip(x + rng.normal(0, 0.22 * W), X(0.02), X(0.98))), 0.0, z + D * rng.uniform(0.0, 0.4)])
        p1 = _mix(p0, p2, 0.5) + np.array([rng.normal(0, 0.06 * W), 0.0, rng.uniform(0.05, 0.2) * D])
        r = rng.uniform(0.012, 0.022)
        tube(mb, [p0, p1, p2], [r, r * 0.8, r * 0.5], 3, ROOT, 1.2, v0=rng.uniform(0, 1))
    cn = lambda p: unit(np.array([0.0, 0.6, 0.6]))
    for k in range(nfine):  # thin roots hanging from the lip
        x = X((k + rng.uniform(0.2, 0.8)) / nfine)
        h = H * rng.uniform(0.6, 0.9)
        b = rng.normal(0, 0.35)
        card(mb, rng, np.array([x, H * 0.93, zb + D * rng.uniform(0.12, 0.4)]), unit(-UP + np.array([0, 0, 1.0]) * rng.uniform(0.0, 0.3)),
             np.array([math.cos(b), 0.0, math.sin(b)]), h, h * (ROOT_FINE[2] - ROOT_FINE[0]) / (ROOT_FINE[3] - ROOT_FINE[1]) * 1.15, ROOT_FINE, cn)
    return fit(mb, size)


def build_root_far(seed, size, cell):
    """A root plate's far twin: its side on a card across it and two more slanting through it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    W, H, D = size
    for a, z in ((0.0, -0.15), (0.5, 0.05), (-0.5, 0.05)):
        sd = np.array([math.cos(a), 0.0, math.sin(a)]) * W / max(math.cos(a), 0.5)
        sd *= min(1.0, D / max(abs(sd[2]), 1e-6))
        c = np.array([0.0, 0.0, z * D])
        card_strip(mb, rng, [(c, sd, 0.0), (c + UP * H, sd, 1.0)], cell, bl.mound_normal)
    return fit(mb, size)


SIZES = {"blackpine_0": (8.2, 15.0, 7.6), "blackpine_1": (9.6, 19.0, 9.0), "blackpine_2": (10.8, 23.0, 10.0),
         "scotspine_0": (6.4, 12.0, 5.6), "scotspine_1": (7.8, 16.0, 7.0), "deadpine_0": (2.6, 10.0, 2.4), "deadpine_1": (3.6, 14.0, 3.2),
         "youngpine_0": (1.3, 1.6, 1.25), "youngpine_1": (2.2, 3.2, 2.1), "seabuckthorn_0": (2.0, 1.4, 1.9), "seabuckthorn_1": (2.7, 2.5, 2.6),
         "creepwillow_0": (2.2, 0.45, 2.1), "crowberry_0": (1.5, 0.2, 1.4), "crowberry_1": (2.5, 0.3, 2.35),
         "rootplate_0": (3.0, 1.0, 1.7), "rootplate_1": (2.0, 0.9, 1.4)}
FAR = {"youngpine_0": (1.2, 1.56, 1.2), "youngpine_1": (2.05, 3.12, 2.05), "seabuckthorn_0": (1.9, 1.36, 1.9), "seabuckthorn_1": (2.55, 2.42, 2.55),
       "creepwillow_0": (2.05, 0.43, 2.05), "crowberry_0": (1.4, 0.19, 1.4), "crowberry_1": (2.3, 0.28, 2.3),
       "rootplate_0": (2.9, 0.97, 1.5), "rootplate_1": (1.95, 0.87, 1.25)}
TREES = ("blackpine_", "scotspine_", "deadpine_")
S = SIZES
PLANTS = {
    # name: (atlas, builder, triangle limit)
    "blackpine_0": (ATLAS, lambda: build_blackpine(12201, S["blackpine_0"], 15, 0.52), 1400),
    "blackpine_1": (ATLAS, lambda: build_blackpine(12212, S["blackpine_1"], 18, 0.58, lean=5.0), 1400),
    "blackpine_2": (ATLAS, lambda: build_blackpine(12223, S["blackpine_2"], 21, 0.62), 1400),
    "scotspine_0": (ATLAS, lambda: build_scotspine(12301, S["scotspine_0"], 5), 900),
    "scotspine_1": (ATLAS, lambda: build_scotspine(12312, S["scotspine_1"], 6), 900),
    "deadpine_0": (ATLAS, lambda: build_deadpine(12401, S["deadpine_0"], 11, True), 420),
    "deadpine_1": (ATLAS, lambda: build_deadpine(12412, S["deadpine_1"], 14, False), 420),
    "youngpine_0": (ATLAS, lambda: build_youngpine(12501, S["youngpine_0"], YP_SIDE[0], 3, 5), 160),
    "youngpine_1": (ATLAS, lambda: build_youngpine(12512, S["youngpine_1"], YP_SIDE[1], 5, 5), 160),
    "seabuckthorn_0": (ATLAS, lambda: build_seabuckthorn(12601, S["seabuckthorn_0"], SB_SIDE[0], 5, 18, 2, 0.8), 300),
    "seabuckthorn_1": (ATLAS, lambda: build_seabuckthorn(12612, S["seabuckthorn_1"], SB_SIDE[1], 6, 26, 3, 1.0), 300),
    "creepwillow_0": (ATLAS, lambda: build_mat(12701, S["creepwillow_0"], CW_SIDE, CW_TOP, 7, 9, 1.0), 140),
    "crowberry_0": (ATLAS, lambda: build_mat(12801, S["crowberry_0"], CB_SIDE, CB_TOP, 4, 7, 0.75), 140),
    "crowberry_1": (ATLAS, lambda: build_mat(12812, S["crowberry_1"], CB_SIDE, CB_TOP, 9, 10, 1.05), 140),
    "rootplate_0": (ATLAS, lambda: build_rootplate(12901, S["rootplate_0"], 7, 9, 5), 450),
    "rootplate_1": (ATLAS, lambda: build_rootplate(12912, S["rootplate_1"], 5, 7, 4), 450),
    "youngpine_0_far": (ATLAS, lambda: bl.build_far(12502, FAR["youngpine_0"], [YP_SIDE[0]]), 6),
    "youngpine_1_far": (ATLAS, lambda: bl.build_far(12513, FAR["youngpine_1"], [YP_SIDE[1]]), 6),
    "seabuckthorn_0_far": (ATLAS, lambda: bl.build_far(12602, FAR["seabuckthorn_0"], [SB_SIDE[0]]), 6),
    "seabuckthorn_1_far": (ATLAS, lambda: bl.build_far(12613, FAR["seabuckthorn_1"], [SB_SIDE[1]]), 6),
    "creepwillow_0_far": (ATLAS, lambda: bl.build_far(12702, FAR["creepwillow_0"], [CW_SIDE]), 6),
    "crowberry_0_far": (ATLAS, lambda: bl.build_far(12802, FAR["crowberry_0"], [CB_SIDE]), 6),
    "crowberry_1_far": (ATLAS, lambda: bl.build_far(12813, FAR["crowberry_1"], [CB_SIDE]), 6),
    "rootplate_0_far": (ATLAS, lambda: build_root_far(12902, FAR["rootplate_0"], ROOT_SIDE[0]), 6),
    "rootplate_1_far": (ATLAS, lambda: build_root_far(12913, FAR["rootplate_1"], ROOT_SIDE[1]), 6),
}
ATLASES = {ATLAS: build_textures}
# model prefix: the cells of its leaves, for colours()
LEAVES = {"blackpine_": BP_TUFTS, "scotspine_": SP_TUFTS, "deadpine_": [DEAD], "youngpine_": YP_SIDE, "seabuckthorn_": SB_SIDE + SB_SPRAY,
          "creepwillow_": [CW_TOP, CW_SIDE], "crowberry_": [CB_TOP, CB_SIDE], "rootplate_": [ROOT]}


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = [ATLAS], PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:  # sizes; a far twin a third of the near model at most, and about its size; the roots' bank side
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"]).astype(np.float64)
        tris = j["accessors"][pr["indices"]]["count"] // 3
        size = pos.max(0) - pos.min(0)
        far = name.endswith("_far")
        near = name[:-4] if far else name
        want = np.array(FAR[near] if far else SIZES[near])
        bad = []
        if np.abs(size / want - 1).max() > 0.02:
            bad.append("size, not %s" % want.tolist())
        if abs(pos[:, 1].min()) > 1e-4:
            bad.append("base at %g" % pos[:, 1].min())
        if near.startswith("rootplate_") and not far:  # high on the bank's side (-Z), down on the sand on the other
            back, front = pos[pos[:, 2] < pos[:, 2].min() + 0.15 * size[2]], pos[pos[:, 2] > pos[:, 2].max() - 0.15 * size[2]]
            if back[:, 1].mean() < 0.5 * size[1] or front[:, 1].mean() > 0.3 * size[1]:
                bad.append("the roots do not come out of the bank on -Z (%.2f) and down to the sand on +Z (%.2f)" % (back[:, 1].mean(), front[:, 1].mean()))
        if not far and near in FAR and not os.path.exists(os.path.join(MODEL_DIR, name + "_far.glb")):
            bad.append("no far twin")
        if far:
            nj, _ = bu.load_glb(os.path.join(MODEL_DIR, near + ".glb"))
            nt = nj["accessors"][nj["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            ns = np.array(SIZES[near])
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
            if abs(size[1] - ns[1]) > 0.2 * ns[1] or abs(size[0] - ns[0]) > 0.35 * ns[0]:
                bad.append("not the near model's size %s" % ns.tolist())
        print("%-20s %4d triangles %4d vertices  size %s%s" % (name, tris, len(pos), size.round(2).tolist(), "".join("   FAIL: " + s for s in bad)))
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
bm.GROUND[ATLAS] = (0.52, 0.47, 0.37, 1)  # the dunes' pale sand
ROWS = [  # (the models, the picture's height, the gap between them, the camera's elevation)
    (["blackpine_0", "blackpine_1", "blackpine_2", "scotspine_0", "scotspine_1", "deadpine_0", "deadpine_1", "youngpine_1", "seabuckthorn_1"], 1300, 1.2, 1.5),
    (["youngpine_0", "youngpine_1", "seabuckthorn_0", "seabuckthorn_1", "creepwillow_0", "crowberry_0", "crowberry_1", "rootplate_0", "rootplate_1"], 620, 0.5, 9.0),
    (["youngpine_0_far", "youngpine_1_far", "seabuckthorn_0_far", "seabuckthorn_1_far", "creepwillow_0_far", "crowberry_0_far", "crowberry_1_far", "rootplate_0_far",
      "rootplate_1_far"], 620, 0.5, 9.0),
]


def render_one(name, az=-58, el=None, suffix=""):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = not name.startswith(TREES)
    sc = bm.ground(bu.stage((640, 640) if small else (640, 800)), ATLAS)
    lo, hi = bu.bounds(obs)
    low = name.startswith(("creepwillow_", "crowberry_"))
    bu.aim(sc, lo, hi, az, ((28 if low else 18) if small else 5) if el is None else el, fill=0.8 if small else 0.74)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(out):
    """Three rows beside a 1.8 m figure: the pines; the dunes' small plants and the bared roots; their far twins."""
    from PIL import Image
    rows = []
    for i, (names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/schoorl_row_%d.png" % i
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
    what = {a for a in args if a not in PLANTS and a not in ATLASES and a != "lineup"}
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
                render_lineup(os.path.join(PREV, "schoorl_lineup.png"))
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
