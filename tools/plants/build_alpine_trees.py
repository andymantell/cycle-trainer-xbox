# build_alpine_trees.py - the Alpine stage's trees at their real size, grown as build_rotorua_trees.py grows Rotorua's:
# Norway spruce (Picea abies: spruce_0..2), European larch in summer leaf (Larix decidua: larch_0..2) and Swiss stone
# pine, the arolla (Pinus cembra: arolla_0..2). Three habits of each, each with two lighter twins of the same
# skeleton, NAME_mid and NAME_far, as the oaks have; drawn instanced near the trail (Scenery::treeLayer), the far twin
# standing in away from it and the impostors (baked from the full model) beyond.
#
# The skeletons are grown by build_oak.py's grow(), a Python port of EZ-Tree's branching model
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js), and meshed by build_woodtrees.py's WoodTree through
# build_rotorua_trees.py's RotoruaTree (the budget fit, the big cards of the lighter twins). EZ-Tree's evergreen
# presets (src/lib/presets/pine_small/medium/large.json) are one level of 82-100 limbs leaving the trunk at 110-129
# degrees (out and down) from 16-29% of its height, the limbs shortening up the trunk into a cone. Where each habit
# here starts from them, and what was changed from reference photographs and why, is said at the habit. EZ-Tree is MIT
# licensed (Copyright (c) 2024 Daniel Greenheck; the full notice is in build_oak.py's and build_woodtrees.py's
# headers). Only the algorithm and the parameters' ideas are taken: none of EZ-Tree's images is used.
#
# The references (iNaturalist, Swiss and Austrian observations, CC BY / CC0) are listed in
# game/assets/plants/CREDITS.md. What they show:
#   spruce    a narrow dark cone, 30-40 m, pointed, clothed down most of the trunk where it stands in the open (in a
#             closed wood the lower third bare but for dead grey stubs); the limbs in tiers, leaving level, sagging
#             along their length and turning up at their ends, the branchlets hanging from them in curtains ("comb"
#             spruce); the high-altitude tree a slim spire of short drooping limbs (the "Spitzfichte"). Dense dark
#             green needles all round the shoots; thin scaly bark, reddish to grey-brown.
#   larch     a light open crown you see the sky through, 25-35 m, broad below; the bole often a little crooked,
#             clothed low at a pasture's edge; limbs near level, irregular, with gaps, their ends lifting, the leaf
#             a sleeve along each with a short fringe of strings under it; soft yellow-green needles in tufts on
#             short spurs. Thick red-brown bark in deep fissured plates. The old
#             pasture larch: short, stout, crooked, with heavy low limbs and a broken, spreading top.
#   arolla    the tree-line pine, 12-22 m: a dense blue-green column or egg with a rounded top, clothed low;
#             limbs upswept (candelabra); long needles in fives in dense brushes at the branch ends; grey-brown
#             scaly bark. The veteran: a thick short trunk, the top broken and replaced by two or three upturned
#             limbs, the crown blown to one side.
#
# The leaves and barks are our own, painted from the references in the style of build_rotorua.py's brushes (each
# species an atlas in build_oak.py's layout: the bark strip at x 0-96, the leaf cells), the barks then given Poly
# Haven scans (CC0) the repo already uses: pine_bark (spruce: scaly, a little greyed), metasequoia_bark (larch: deep
# red-brown furrows), chinese_cedar_bark (arolla: greyed), drawn full size close up (bark_strips.py).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_alpine_trees.py              # textures + models + check
#     python3 -I tools/plants/build_alpine_trees.py textures     # only the atlases
#     python3 -I tools/plants/build_alpine_trees.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_alpine_trees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_alpine_trees.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_alpine_trees.py previews     # the Cycles lineup and each species' weights
#     python3 -I tools/plants/build_alpine_trees.py models spruce_1 larch   # a model's or a species' name narrows it
#
# Output (relative to the repo root):
#     game/assets/models/{spruce,larch,arolla}_{0,1,2}{,_mid,_far}.glb
#     game/assets/plants/textures/{spruce,larch,arolla}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/alpine_trees_lineup.png, <species>_lods.png
#
# Conventions as build_oak.py: Y up, metres, origin at the base, one mesh / one primitive, material "plant:<atlas>",
# nothing but the trunk below 2.2 m (CLEAR), no card or branch below a habit's floor. Fixed seeds: deterministic.
# Real height: the game must not stretch them.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_oak as bo  # noqa: E402
import build_woodtrees as bw  # noqa: E402
import build_rotorua as brt  # noqa: E402  (_tri, _noise)
import build_rotorua_trees as brtt  # noqa: E402  (RotoruaTree: the budget fit, the lighter twins' big cards)
from build_plants import Canvas, finish_cards, rgb  # noqa: E402
from build_utah import _mix, finish_plant, paint_bark  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
CLEAR, LOD, UP = bo.CLEAR, bo.LOD, bo.UP
SPECIES = ["spruce", "larch", "arolla"]
BARK, BOUGHS, SPRAYS, TIPS, CANOPY = bo.BARK, bo.BOUGHS, bo.SPRAYS, bo.TIPS, bo.CANOPY
LEAF_CELLS = BOUGHS + SPRAYS + TIPS + [CANOPY]
# The bark strip stands for VPER metres up a 0.36 m trunk (build_oak.Oak.wood scales it by each limb's own girth).
VPER = {"spruce": 4.0, "larch": 4.0, "arolla": 4.0}
SCAN = {"spruce": "pine_bark", "larch": "metasequoia_bark", "arolla": "chinese_cedar_bark"}
LIMITS = {"": 4500, "_mid": 1200, "_far": 150}
# What the cells hold. Spruce and larch ("comb" trees: the leaf hangs from the limbs): BOUGHS[0] and the SPRAYS a
# hank of hanging branchlets (its foot at the cell's foot), TIPS[0] one branchlet; BOUGHS[1] (SIDE) a length of limb
# seen from the side, the limb up the cell's left edge and its curtain hanging to the right, for the lighter twins;
# CANOPY and TIPS[1] (MASS) a whole limb from above or below. The arolla as build_rotorua_trees.py's radiata: branch
# ends with their needle brushes, CANOPY and TIPS[1] a whole bough of them.
SIDE = BOUGHS[1]
MASS = [CANOPY, TIPS[1]]

# Needles: in shade, in the sky's light, in the sun.
SPR = (rgb(16, 33, 18), rgb(39, 68, 32), rgb(84, 116, 54))     # spruce: dense dark green
SPR_NEW = (rgb(22, 44, 22), rgb(52, 86, 38), rgb(100, 136, 60))  # (the year's shoots at the ends: a little lighter)
LAR = (rgb(46, 72, 26), rgb(92, 128, 44), rgb(150, 178, 78))  # larch: fresh, light, yellow-green
ARO = (rgb(36, 60, 32), rgb(88, 122, 58), rgb(158, 182, 104))  # arolla: a full green in the sun, the needles' inner faces glaucous
SPR_TWIG = rgb(104, 70, 44)    # spruce shoots: orange-brown
LAR_TWIG = rgb(150, 126, 82)   # larch shoots: straw
ARO_TWIG = (rgb(74, 66, 58), rgb(108, 98, 84))


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def _tone(cv, rect, grey, want):
    """Take `grey` of a scan's own tint out of a strip, then bring its mean (linear, as bark_strips.py measures it)
    to `want`: the game draws the full-size scan scaled to the strip's mean, so this is the trunk's colour there."""
    bw._grey(cv, rect, grey)
    s = _sub(rect)
    lin = lambda c: np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    srgb = lambda c: np.where(c <= 0.0031308, c * 12.92, 1.055 * np.clip(c, 0, None) ** (1 / 2.4) - 0.055)
    for _ in range(4):
        k = lin(want) / np.maximum(lin(bp.down(cv.rgb[s])).reshape(-1, 3).mean(0), 1e-4)
        cv.rgb[s] = np.clip(srgb(np.clip(lin(cv.rgb[s]) * k, 0, 1)), 0, 1).astype(np.float32)


def bark_spruce(cv, rng):
    # Thin, in small round scales, dull reddish brown where they have newly flaked and grey-brown on the old tree
    # (ref_spruce_32): the pine scan (scaly plates), its orange taken down to a grey-brown.
    paint_bark(cv, rng, BARK, rgb(50, 38, 32), rgb(116, 90, 74), rgb(158, 134, 116), 1.6, 0, 0.5, warm=rgb(142, 90, 64), plates=0.5)
    bu.scan_bark(cv, BARK, SCAN["spruce"], VPER["spruce"], 2 * math.pi * 0.36)
    _tone(cv, BARK, 0.35, rgb(92, 84, 77))


def bark_larch(cv, rng):
    # Thick, in deep fissures between long plates: red-brown within, the plates' faces weathered pinkish grey.
    paint_bark(cv, rng, BARK, rgb(44, 30, 26), rgb(108, 76, 62), rgb(160, 128, 112), 1.8, 0, 0.7, warm=rgb(134, 80, 58), plates=0.35)
    bu.scan_bark(cv, BARK, SCAN["larch"], VPER["larch"], 2 * math.pi * 0.36)
    s = _sub(BARK)
    g = bp.smoothstep(0.5, 1.7, brt._noise(rng, BARK, 2.2, 1, sy=0.3))[..., None] * bp.smoothstep(0.0, 1.0, cv.hgt[s])[..., None] * 0.4
    cv.rgb[s] = cv.rgb[s] + (rgb(140, 128, 122) - cv.rgb[s]) * g
    _tone(cv, BARK, 0.25, rgb(104, 85, 74))  # (ref_larch_13: red-brown in the fissures, but the trunk as a whole a dull pinkish brown)


def bark_arolla(cv, rng):
    # Grey-brown, finely fissured into long scaly ridges (silver grey on the young wood): the stringy cedar scan, greyed.
    paint_bark(cv, rng, BARK, rgb(54, 48, 44), rgb(118, 108, 98), rgb(166, 156, 144), 1.6, 0, 0.55, warm=rgb(128, 102, 82), plates=0.4)
    bu.scan_bark(cv, BARK, SCAN["arolla"], VPER["arolla"], 2 * math.pi * 0.36)
    bw._grey(cv, BARK, 0.5)


def _col(cols, lit, rng):
    return brt._tri(cols, lit * rng.uniform(0.5, 1.25)) * rng.uniform(0.92, 1.08)


def spruce_shoot(cv, rng, rect, p, a, ln, lit, hb, nl=3.3, cols=SPR):
    """A spruce shoot from p along a: needles all round it and swept forward (a bottle brush: two ranks seen either
    side and one along the shoot between them)."""
    d = bu._dir(a)
    cv.capsule(p, p + d * ln, 0.7, 0.45, SPR_TWIG * 0.8, SPR_TWIG, hamp=0.8, rough=0.8, hbase=hb)
    n = max(3, int(ln / 1.25))
    for i in range(n):
        f = (i + rng.random()) / n
        q = p + d * ln * f
        for sg in (-1, 1, 0):
            ang = a + (sg * rng.uniform(0.5, 1.05) if sg else rng.normal(0, 0.3))
            L = nl * (0.75 + 0.35 * math.sin(math.pi * min(1.0, 0.15 + 0.8 * f))) * (1.0 if sg else 0.7)
            e = q + bu._dir(ang) * L
            if bu._inside(e, rect, 2) and bu._inside(q, rect, 2):
                c = _col(cols, lit * (0.85 + 0.3 * f) * (1.0 if sg else 0.75), rng)
                cv.capsule(q, e, 0.7, 0.4, c * 0.9, c * 1.1, hamp=0.7, rough=0.5, shade=0.1, hbase=hb + 0.3)


def larch_shoot(cv, rng, rect, p, a, ln, lit, hb, nl=7.0, cols=LAR):
    """A larch twig from p along a: thin and straw-coloured, a tuft of twenty-odd soft needles on a short spur every
    few centimetres along it, the sky between them."""
    d = bu._dir(a)
    cv.capsule(p, p + d * ln, 0.6, 0.4, LAR_TWIG * 0.8, LAR_TWIG, hamp=0.8, rough=0.8, hbase=hb)
    n = max(1, int(ln / 7.5))
    for i in range(n):
        q = p + d * ln * (i + 0.7) / n + rng.normal(0, 0.9, 2)
        if not bu._inside(q, rect, 2):
            continue
        for _ in range(14):
            e = q + bu._dir(a + rng.normal(0, 1.25)) * nl * rng.uniform(0.6, 1.1)
            if bu._inside(e, rect, 2):
                c = _col(cols, lit, rng)
                cv.capsule(q, e, 0.6, 0.3, c * 0.9, c * 1.1, hamp=0.7, rough=0.5, shade=0.1, hbase=hb + 0.3)


def strand(cv, rng, rect, p, a, ln, lit, hb, shoot, gap=8.0, side=(11.0, 0.11), wig=0.06, twig=SPR_TWIG, both=0.6, turn=0.0):
    """A pendulous branchlet from p along a, `ln` long, wavering: shoots standing off it either side in turn, swept
    forward, the longer near its foot, and one at its end. turn: how much it bends (to the cell's top) as it goes."""
    steps = max(2, int(ln / gap))
    sg = 1 if rng.random() < 0.5 else -1
    p = np.array(p, float)
    for j in range(steps):
        a += rng.normal(0, wig) - turn * a / steps
        q = p + bu._dir(a) * ln / steps
        if not bu._inside(q, rect, 4):
            break
        cv.capsule(p, q, 1.0, 0.8, twig * 0.8, twig, hamp=1.0, rough=0.8, hbase=hb)
        sl = (side[0] + side[1] * ln * (1 - j / steps)) * rng.uniform(0.7, 1.1)
        shoot(cv, rng, rect, q, a + sg * rng.uniform(0.45, 0.8), sl, lit, hb)
        if rng.random() < both:
            shoot(cv, rng, rect, q, a - sg * rng.uniform(0.45, 0.8), sl * rng.uniform(0.6, 1.0), lit, hb)
        sg, p = -sg, q
    shoot(cv, rng, rect, p, a, side[0] * 1.3, min(1.0, lit + 0.15), hb + 0.2)


def paint_hank(cv, rng, rect, n, shoot, shade=0.4, fan=0.7, **kw):
    """A hank of n branchlets from the cell's foot, fanned a little (a card hung by its foot shows them as a
    curtain; laid along its twig, as a plume): the first `shade` of them behind and dark."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    cx, fy = (rect[0] + rect[2]) * 0.5, rect[3] - 4.0
    jobs = []
    for k in range(n):
        u = 0.0 if n == 1 else k / (n - 1) - 0.5
        a = u * fan + rng.normal(0, 0.07)
        ln = h * rng.uniform(0.66, 0.95) * (1 - 0.35 * abs(u))
        x = cx + u * w * 0.5 + rng.normal(0, 3)
        ln = min(ln, (w * 0.5 - 12 - abs(x - cx)) / max(abs(math.sin(a)), 0.05))
        jobs.append((np.array([x, fy]), a, ln))
    if n > 1:
        cv.capsule((cx - w * 0.27, fy), (cx + w * 0.27, fy), 2.0, 2.0, kw.get("twig", SPR_TWIG) * 0.7, kw.get("twig", SPR_TWIG) * 0.9, hamp=1.2, rough=0.85, hbase=0.3)
    order = rng.permutation(n)
    for m, i in enumerate(order):
        p, a, ln = jobs[i]
        dark = m < n * shade
        strand(cv, rng, rect, p, a, ln, 0.2 if dark else rng.uniform(0.45, 1.0), 0.0 if dark else 1.0, shoot, turn=0.5, **kw)


def paint_side(cv, rng, rect, n, shoot, wood, shade=0.4, reach=(0.5, 1.0), **kw):
    """A length of limb from the side: the limb up the cell's left edge (out along the limb is up the cell, so the
    two ends meet and the card can be laid twice along a limb), its branchlets hanging from it to the right in a
    curtain of n strings, ragged at the hem; short shoots standing on its upper side."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    x0 = rect[0] + 0.1 * w
    jobs = [(rect[1] + h * (k + rng.random()) / n, math.pi / 2 + rng.normal(0, 0.16), (w * 0.86) * rng.uniform(*reach)) for k in range(n)]
    order = rng.permutation(n)
    for m, i in enumerate(order):
        y, a, ln = jobs[i]
        dark = m < n * shade
        strand(cv, rng, rect, (x0, y), a, ln, 0.18 if dark else rng.uniform(0.4, 1.0), 0.0 if dark else 1.0, shoot, **kw)
    for k in range(n):  # the limb's upper side
        y = rect[1] + h * (k + rng.random()) / n
        shoot(cv, rng, rect, (x0, y), -math.pi / 2 + rng.uniform(0.2, 0.9), rng.uniform(10, 20), rng.uniform(0.6, 1.0), 1.2)
    for k in range(24):
        ya, yb = rect[3] - h * k / 24, rect[3] - h * (k + 1) / 24
        cv.capsule((x0, ya), (x0, yb), 2.6, 2.6, wood[0], wood[1], hamp=1.6, rough=0.85, shade=0.25, hbase=1.6)


def paint_limb(cv, rng, rect, n, shoot, wood, gaps=0.15, shade=0.35, lean=(1.05, 0.45), **kw):
    """A whole limb from above (or below), for the lighter twins' big cards: the limb up the cell, its branchlets
    leaving it either side and forward, the longest a third of the way out."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    cx, hw = (rect[0] + rect[2]) * 0.5, w * 0.5 - 6
    centre = lambda f: np.array([cx, rect[3] - 3 - (h - 8) * f])
    for k in range(32):
        fa, fb = k / 32, (k + 1) / 32
        cv.capsule(centre(fa), centre(fb), 2.4 * (1 - 0.7 * fa), 2.4 * (1 - 0.7 * fb), wood[0], wood[1], hamp=1.4, rough=0.85, shade=0.25, hbase=0.3)
    jobs = []
    for k in range(n):
        f = 0.05 + 0.88 * k / (n - 1)
        for sg in (-1, 1):
            if rng.random() < gaps:
                continue
            a0 = lean[0] - lean[1] * f + rng.normal(0, 0.1)
            ln = hw * (min(1.0, 0.5 + 1.5 * f) * (1 - f) ** 0.55 + 0.12) / max(math.sin(a0), 0.45) * rng.uniform(0.6, 1.05)
            jobs.append((f + rng.uniform(-0.02, 0.02), sg * a0, ln))
    order = rng.permutation(len(jobs))
    for m, i in enumerate(order):
        f, a, ln = jobs[i]
        dark = m < len(jobs) * shade
        strand(cv, rng, rect, centre(f), a, ln, 0.18 if dark else rng.uniform(0.4, 1.0), 0.0 if dark else 1.0, shoot, **kw)
    strand(cv, rng, rect, centre(0.86), 0.0, h * 0.1, 0.9, 1.3, shoot, **kw)


SPR_WOOD = (rgb(66, 50, 40), rgb(96, 74, 56))
LAR_WOOD = (rgb(78, 58, 46), rgb(112, 86, 66))


def paint_spruce(cv, rng):
    new = lambda *a, **k: spruce_shoot(*a, cols=SPR_NEW, **k)
    kw = dict(side=(13.0, 0.13))
    paint_hank(cv, rng, BOUGHS[0], 16, spruce_shoot, fan=0.8, **kw)
    for k, rect in enumerate(SPRAYS):
        paint_hank(cv, rng, rect, 10, spruce_shoot if k else new, fan=0.7, **kw)
    paint_hank(cv, rng, TIPS[0], 4, new, shade=0.0, fan=0.5, **kw)
    paint_side(cv, rng, SIDE, 26, spruce_shoot, SPR_WOOD, **kw)
    for rect in MASS:
        paint_limb(cv, rng, rect, 15, spruce_shoot, SPR_WOOD, gaps=0.05, **kw)


def paint_larch(cv, rng):
    # Sparse: fewer strings, further apart, none in shade behind (the sky shows through a larch).
    kw = dict(twig=LAR_TWIG, gap=11.0, side=(12.0, 0.1), both=0.25, wig=0.1)
    paint_hank(cv, rng, BOUGHS[0], 9, larch_shoot, shade=0.2, fan=0.8, **kw)
    for rect in SPRAYS:
        paint_hank(cv, rng, rect, 5, larch_shoot, shade=0.1, fan=0.7, **kw)
    paint_hank(cv, rng, TIPS[0], 3, larch_shoot, shade=0.0, fan=0.4, **kw)
    paint_side(cv, rng, SIDE, 13, larch_shoot, LAR_WOOD, shade=0.2, reach=(0.3, 1.0), **kw)
    for rect in MASS:  # (the sleeve along a limb: its branchlets close set, or a limb is a bare stick with a few threads)
        paint_limb(cv, rng, rect, 16, larch_shoot, LAR_WOOD, gaps=0.1, shade=0.25, **dict(kw, both=0.6, gap=9.0))


def brush(cv, rng, rect, p, a, ln, lit, hb, r=17.0):
    """One arolla shoot's end, seen from the side (after build_rotorua_trees.py's radiata brush): a stout shoot from
    p along a, its last two thirds clothed in needles in fives, 6-9 cm, swept forward round it: a dense brush."""
    d = bu._dir(a)
    e = p + d * ln
    bu._twig(cv, rng, p, e, 3.0, 1.8, ARO_TWIG[0], ARO_TWIG[1], nseg=4, wig=0.03)
    n = int(ln * 2.6)
    for layer in range(2):
        for k in range(n):
            f = 0.3 + 0.7 * (k + rng.random()) / n
            q = p + d * ln * f + rng.normal(0, 1.0, 2)
            ang = a + rng.normal(0, 1.05 - 0.6 * f)  # (forward at the tip, splaying further back)
            t = q + bu._dir(ang) * r * rng.uniform(0.6, 1.25) * (0.85 + 0.25 * math.sin(math.pi * f))
            if not (bu._inside(t, rect, 3) and bu._inside(q, rect, 3)):
                continue
            c = brt._tri(ARO, lit * (0.5 if layer == 0 else 1.0) * rng.uniform(0.4, 1.3)) * rng.uniform(0.9, 1.1)
            if layer and rng.random() < 0.22:  # (a needle's glaucous inner face turned to the eye)
                c = _mix(c, rgb(132, 158, 140), 0.45 * lit)
            cv.capsule(q, t, 0.75, 0.3, c * 0.8, c * 1.15, hamp=0.9, rough=0.5, shade=0.12, hbase=hb + layer)
    cv.capsule(e, e + d * 3, 1.8, 1.0, rgb(126, 104, 70), rgb(146, 124, 84), hamp=1.2, rough=0.7, hbase=hb + 2.2)  # (the bud)


def _aro_mass(cv, rng, rect):
    """A whole arolla bough from far off, for the lighter twins' big cards: a stout branch forking into two ranks of
    upturned shoots, each clothed along its length in brushes that point up and out, the hinder rank longer and in
    shade: a dense fan with a spiky edge of shoot ends (candles), not a round clump (round clumps on the cards made
    the mid twin a tree of balls)."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    mid = foot + bu._dir(rng.normal(0, 0.08)) * h * 0.16
    bu._twig(cv, rng, foot, mid, 5.0, 4.0, ARO_TWIG[0], ARO_TWIG[1], wig=0.03)
    r = h * 0.055
    for rank, (n, reach, fan, shade) in enumerate([(11, 0.74, 1.25, 0.5), (9, 0.56, 1.05, 0.85), (5, 0.36, 0.7, 1.0)]):  # (the hinder rank first)
        shoots = []
        for k in range(n):
            a = (k / (n - 1) - 0.5) * 2 * fan + rng.normal(0, 0.06)
            ln = h * reach * rng.uniform(0.8, 1.05) * (1 - 0.3 * (abs(a) / fan) ** 2)
            ln = min(ln, (w * 0.5 - r - 5) / max(abs(math.sin(a * 0.8)), 0.2), (h * 0.8 - r) / max(math.cos(a * 0.8), 0.2))
            shoots.append((abs(a), a, ln))
        shoots.sort(key=lambda t: -t[0])
        for i, (_, a, ln) in enumerate(shoots):
            lit = shade * float(np.clip(0.4 + 0.6 * (1 - abs(a) / 1.3) + rng.normal(0, 0.1), 0.2, 1.0))
            d = a * 0.8
            end = mid + bu._dir(d) * ln
            bu._twig(cv, rng, mid, end, 3.0, 2.0, ARO_TWIG[0] * 0.9, ARO_TWIG[1] * 0.9, wig=0.04)
            hb = 0.6 * rank + 0.4 * i / n
            for f in (0.38, 0.52, 0.66, 0.8):  # the brushes back along the shoot, turned up towards the cell's top
                da = (-1 if (i + int(f * 50)) % 2 else 1) * rng.uniform(0.3, 0.6) - 0.35 * d
                brush(cv, rng, rect, mid + bu._dir(d) * ln * (f - 0.1), d + da, ln * 0.2, lit * (0.55 + 0.4 * f), hb, r * 0.9)
            brush(cv, rng, rect, mid + bu._dir(d) * ln * 0.78, d * 0.7, ln * 0.26, min(1.0, lit * 1.15), hb + 0.3, r)


def paint_arolla(cv, rng):
    """An arolla branch end: a stout branch up the cell forking into shoots that turn up, each ending in a dense
    brush, more brushes crowding the shoots behind them (an arolla keeps its needles for years: no bare wood shows)."""
    for rect in MASS:
        _aro_mass(cv, rng, rect)
    for rect in BOUGHS + SPRAYS + [TIPS[0]]:
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
        big, tip = w > 400, rect in TIPS
        nshoot = 2 if tip else 9 if big else 6
        r = 28.0 if tip else 23.0
        mid = foot + bu._dir(rng.normal(0, 0.1)) * h * (0.06 if tip else 0.22)
        bu._twig(cv, rng, foot, mid, 5.0, 3.8, ARO_TWIG[0], ARO_TWIG[1], wig=0.03)
        shoots = []
        for k in range(nshoot):
            a = (k / (nshoot - 1) - 0.5) * (0.7 if tip else 1.7) + rng.normal(0, 0.1)
            ln = min(h * rng.uniform(0.42, 0.68) * (1.25 if tip else 1.0), (w * 0.5 - r - 6) / max(abs(math.sin(a)), 0.25))
            shoots.append((abs(a), a, ln))
        shoots.sort(key=lambda t: -t[0])  # (the outer, lower ones first: the upright middle ones stand before them)
        for i, (_, a, ln) in enumerate(shoots):
            lit = float(np.clip(0.3 + 0.65 * (1 - abs(a) / 1.2) + rng.normal(0, 0.12), 0.15, 1.0))
            end = mid + bu._dir(a * 0.75) * ln
            bu._twig(cv, rng, mid, end, 3.6, 2.6, ARO_TWIG[0], ARO_TWIG[1], wig=0.03)
            hb = 0.4 * i / len(shoots)
            for f, da in ((0.45, -0.6), (0.62, 0.55), (0.8, -0.35)):  # the older brushes back along the shoot
                brush(cv, rng, rect, mid + bu._dir(a * 0.75) * ln * (f - 0.15), a * 0.75 + da + rng.normal(0, 0.15), ln * 0.3, lit * 0.6, hb, r * 0.9)
            brush(cv, rng, rect, mid + bu._dir(a * 0.75) * ln * 0.7, a * 0.6, ln * 0.36, lit, hb + 0.3, r)
        if not tip and rng.random() < 0.5:  # a cone: squat, violet-brown, upright on the old wood
            c = mid + bu._dir(rng.normal(0, 0.5)) * h * 0.2
            cv.capsule(c, c + bu._dir(rng.normal(0, 0.3)) * 9, 6.5, 5.0, rgb(92, 72, 78), rgb(126, 100, 96), hamp=2.0, rough=0.8, hbase=2.5)


PAINT = {"spruce": (bark_spruce, paint_spruce, 9601), "larch": (bark_larch, paint_larch, 9702), "arolla": (bark_arolla, paint_arolla, 9803)}


def build_textures(name):
    bark, leaves, seed = PAINT[name]
    rng = np.random.default_rng(seed)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    bark(cv, rng)
    leaves(cv, rng)
    finish_cards(cv, name, 1.1)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def habit(**kw):
    P = dict(bo.BASE)
    P.update(kw)
    return P


def limbs(seed, n, lo, hi, ang, length, whorl=0, gaps=0.0, jitter=0.02, krad=1.0, lop=None, vary=(0.78, 1.2)):
    """Limbs given by hand to grow(): n of them between `lo` and `hi` up the trunk, their angle off the trunk
    (degrees) and length factor functions of the way up the crown (0..1). whorl: so many to a tier (a spruce's and
    a pine's whorls), else singly round the trunk by the golden angle. gaps: the share missing (died). lop: the
    length of the limbs on the crown's windward side (x the others': a crown blown to one side)."""
    rng = np.random.default_rng(seed)
    out = []
    nw = math.ceil(n / whorl) if whorl else 0
    for i in range(n):
        if whorl:
            w = i // whorl
            u = (w + 0.5 + rng.uniform(-0.22, 0.22)) / nw
            az = (i % whorl) * 360.0 / whorl + w * 47.0 + rng.normal(0, 12)
        else:
            u = (i + rng.uniform(0.2, 0.8)) / n
            az = i * 137.5 + rng.normal(0, 18)
        kv, kr, da = rng.uniform(*vary), rng.uniform(0.85, 1.15), rng.normal(0, 6)
        if rng.random() < gaps:
            continue
        k = length(u) * kv
        if lop is not None:
            k *= _mix(lop, 1.0, 0.5 + 0.5 * math.cos(math.radians(az)))
        out.append((min(0.99, lo + (hi - lo) * u + rng.normal(0, jitter)), ang(u) + da, az, k, (krad(u) if callable(krad) else krad) * kr))
    return out


# ---- Norway spruce: from EZ-Tree's pine_large (one level of ~100 limbs at 129 degrees, out and down, shortening
# up the trunk into a cone: a spruce already). Changed: a real 31-39 m trunk (EZ-Tree's 65 units are 15.7 m); the
# limbs in tiers of four (56-64 in all), leaving level low down and rising near the top, each given the spruce's
# sweep after it is grown (sagging along its length, its end turned up: `sweep`); a second level of branchlets that
# leave the limb and hang, carrying the leaf in curtains (hang 0.7: most cards hung by their feet); the cards
# smaller towards the top so that the crown ends in a point (card_fit). `dead`: below this share of the height the
# limbs are dead stubs (a tree grown in a closed wood).
def spruce(seed, h, r, lo, n, reach, taper=0.85, dead=0.0, sweep=(0.1, 0.1), floor=3.0, gaps=0.05, top=58.0, fine=1.0):
    return habit(
        seed=seed, levels=2, length=[h - 1.2, reach, 1.4 * fine], radius=[r, 0.2, 0.5], sections=[16, 3, 2], segments=[10, 3, 3],
        children=[0, 4], leader=0.2, angle=[0, 90, 75], start=[0, lo, 0.22], taper=[0.94, 0.8, 0.8], gnarl=[0.006, 0.05, 0.12], twist=[0.0, 0.0, 0.0],
        limbs=limbs(seed, n, lo, 0.995, lambda u: _mix(102.0, top, u ** 1.3), lambda u: max(0.08, (1 - u) ** taper), whorl=3, gaps=gaps, jitter=0.012),
        fscale=[-1.0, 0.0, 8.0], up_bias=[0, 0.0, -0.5], flare=0.3, vary=0.15, floor=floor, sweep=sweep, dead_below=dead,
        leaves=dict(count=3, start=0.1, angle=50, size=(1.2 * fine, 1.7 * fine), tips=0.1, boughs=0.45, bent=0.0), flat=0.6, hang=0.5, card_lift=(0.3, 0.35),
        card_fit=(0.45, 0.16), kid_min=0.25, curtain=(0.42, 2.4 * fine), mid_card=1.0 * fine, mid_tube=1.0, far_tiers=8, far_pct=84, kind="comb")


# ---- European larch: the same one level of limbs, made a larch: 25-34 m, a little crooked (gnarl .03 on the trunk),
# clothed from a sixth of its height where it stands at a pasture's edge (ref_larch_02, _05); far fewer limbs
# (26-34), singly, a seventh of them missing (the sky through the crown), irregular in length, long below and short
# above: a broad open cone; near level, sagging a little and lifting at the ends; the leaf carried along each limb
# as a sleeve (two cards crossed along it, the whole limb's tufted branchlets) with only a short fringe of strings
# hanging under it (the atlas is mostly sky). The pasture larch: 25 m, stout, crooked and leaning, heavy long limbs
# low down, the top broken out.
def larch(seed, h, r, lo, n, reach, taper=0.7, gnarl=0.03, lean=(0.0, 0.0), krad=1.0, broken=None, gaps=0.14, low=92.0, tops=(), floor=3.0):
    return habit(
        seed=seed, levels=2, length=[h - 1.5, reach, 0.9], radius=[r, 0.24, 0.5], sections=[14, 4, 2], segments=[10, 4, 3],
        children=[0, 4], leader=0.4, angle=[0, 90, 70], start=[0, lo, 0.25], taper=[0.92, 0.8, 0.8], gnarl=[gnarl, 0.1, 0.16], twist=[0.0, 0.0, 0.0],
        limbs=limbs(seed, n, lo, 0.97, lambda u: _mix(low, 58.0, u ** 1.2), lambda u: max(0.14, (1 - u) ** taper), gaps=gaps, krad=krad, vary=(0.62, 1.18))
        + list(tops),
        fscale=[-1.0, -0.6, 7.0], up_bias=[0, 0.0, -0.2], flare=0.4, vary=0.2, lean=lean, floor=floor, sweep=(0.05, 0.1), broken=broken,
        leaves=dict(count=4, start=0.1, angle=50, size=(1.0, 1.4), tips=0.15, boughs=0.45, bent=0.0), flat=0.6, hang=0.3, card_lift=(0.1, 0.15),
        card_fit=(0.7, 0.2), curtain=(0.2, 1.2), sleeve=(0.3, 0.5), mid_wide=(0.32, 0.55), mid_card=1.0, mid_tube=0.07, core=0.0, far_core=1.0,
        far_tiers=6, far_pct=80, kind="comb")


# ---- Swiss stone pine (arolla): from EZ-Tree's pine_medium by way of build_rotorua_trees.py's radiata (heavy limbs
# in whorls angled UP, three levels, the needles in brushes at the twigs' ends), made the tree-line pine: 13-21 m,
# stout, clothed from a fifth of its height; the limbs short (2-3 m) and steeply upswept, the longest a third of the
# way up and those at the top still half as long, so that the crown is a dense column or egg with a rounded top, not
# a cone. The veteran: a thick trunk broken at two thirds, three limbs below the break turned up as new tops
# (candelabra), the crown short on its windward side (lop).
def arolla(seed, h, r, lo, n, reach, egg=0.45, broken=None, lop=None, lean=(0.0, 0.0), tops=(), gnarl=0.015):
    named = limbs(seed, n, lo, 0.97, lambda u: _mix(90.0, 22.0, u ** 0.8), lambda u: 1 - egg + egg * math.sin(math.pi * (0.42 + 0.52 * u)), whorl=4, gaps=0.04,
                  jitter=0.012, lop=lop)
    return habit(
        seed=seed, levels=3, length=[h * (0.8 if not broken else 1.0), reach, reach * 0.5, reach * 0.27], radius=[r, 0.3, 0.5, 0.5], sections=[11, 3, 1, 1],
        segments=[9, 3, 3, 3], children=[0, 2, 2], leader=0.5, angle=[0, 55, 46, 40], start=[0, lo, 0.3, 0.3], taper=[0.86, 0.75, 0.7, 0.8],
        gnarl=[gnarl, 0.12, 0.18, 0.15], twist=[0.0, 0.1, 0.0, 0.0], limbs=named + list(tops),
        fscale=[-2.0, -2.5, -1.0, 0.4], up_bias=[0, 0.0, 0.4, 0.3], flare=0.45, vary=0.18, lean=lean, floor=2.4, broken=broken,
        leaves=dict(count=4, start=0.3, angle=42, size=(1.25, 1.65), tips=0.08, boughs=0.7, bent=0.0), flat=0.4, hang=0.05, card_lift=(0.5, 0.3),
        core=0.6, mid_card=1.2, mid_second=0.7, far_tiers=4, far_pct=80, far_over=(0.1, 0.3), kind="pine")


HABITS = {
    # Grown in the wood: 36 m, the live crown from a quarter of its height (its curtains hanging to 5 m), a few dead
    # grey stubs below it.
    "spruce_0": spruce(9611, 36.0, 0.36, 0.15, 63, 5.6, dead=0.25, floor=3.4, sweep=(0.1, 0.16)),
    # The Spitzfichte of the high forest: 31 m, a slim spire of short drooping limbs, clothed nearly to the ground.
    "spruce_1": spruce(9622, 31.0, 0.3, 0.088, 66, 2.3, taper=0.55, sweep=(0.24, 0.08), top=72.0, fine=0.72, floor=2.4),
    # The big open-grown tree: 39 m, a full broad cone on long sweeping limbs, the lowest the longest, to 2.4 m of the ground.
    "spruce_2": spruce(9633, 38.5, 0.46, 0.072, 66, 5.4, taper=0.95, sweep=(0.12, 0.18), floor=2.4),
    # The wood's-edge larch: 33 m, slender, straight but for a kink or two, a light crown from a sixth of its height.
    "larch_0": larch(9711, 32.0, 0.3, 0.17, 40, 5.6),
    # A taller, a little crooked one, 34 m, its crown wider and lower.
    "larch_1": larch(9722, 33.4, 0.36, 0.15, 44, 6.3, gnarl=0.045, lean=(0.03, 2.0)),
    # The old pasture larch: 25 m, stout, crooked, leaning, heavy long limbs low down, its top broken out and two
    # limbs turned up in its place.
    "larch_2": larch(9733, 27.2, 0.8, 0.13, 34, 6.0, taper=0.3, gnarl=0.085, lean=(0.07, 0.8), krad=lambda u: 2.0 - 1.0 * u, broken=0.86, gaps=0.16, low=82.0,
                     tops=[(0.8, 28.0, 60.0, 0.75, 2.0), (0.84, 36.0, 230.0, 0.6, 1.7)]),
    # The arolla as a dense column, 16 m; as a broader egg, 20 m.
    "arolla_0": arolla(9811, 16.5, 0.3, 0.09, 32, 1.8, egg=0.6),
    "arolla_1": arolla(9822, 20.5, 0.4, 0.08, 36, 2.3, egg=0.65),
    # The tree-line veteran: 13 m, a thick trunk broken at two thirds, three upturned tops, the crown blown to one side.
    "arolla_2": arolla(9833, 11.5, 0.6, 0.24, 20, 2.6, broken=0.7, lop=0.45, lean=(0.06, 0.4), gnarl=0.04,
                       tops=[(0.6, 30.0, 20.0, 1.25, 2.0), (0.66, 24.0, 150.0, 1.5, 2.2), (0.69, 34.0, 280.0, 1.0, 1.8)]),
}

# Sizes the check holds them to: (height, crown width) ranges.
SIZE_OK = {"spruce": ((30, 40.5), (4.5, 16.5)), "larch": ((25, 35.5), (6, 17)), "arolla": ((12, 22.5), (4, 13.5))}


class AlpineTree(brtt.RotoruaTree):
    """RotoruaTree, with what these need: limbs that sag and turn up at their ends (P["sweep"]); dead stubs below a
    live crown (P["dead_below"]); a top broken out at any height (P["broken"]); the branchlets and the cards of a
    short limb as short (so that a cone ends in a point); and the comb trees' lighter twins: the leaf hung from each
    limb as a curtain, the far twin's crown as tiers of such curtains crossed through the trunk."""

    def skeleton(self, P):
        sk = bw.WoodTree.skeleton(self, P)
        for b in sk:  # (as RotoruaTree: the root flare's rings merged into one section)
            if b["level"] == 0 and len(b["secs"]) > 3:
                s0 = b["secs"][0][0]
                k = 1
                while k < len(b["secs"]) - 2 and float(np.linalg.norm(b["secs"][k][0] - s0)) < 1.6:
                    k += 1
                b["secs"] = [b["secs"][0]] + b["secs"][k:]
        if P.get("broken"):  # the leader broke: no trunk above, and none of its limbs
            trunk = sk[0]
            cut = int(len(trunk["secs"]) * P["broken"])
            top_y = trunk["secs"][cut][0][1]
            trunk["secs"] = trunk["secs"][:cut + 1]
            sk = brtt._prune(sk, [i for i, b in enumerate(sk) if not (b["level"] == 1 and b["secs"][0][0][1] > top_y)])
        top = sk[0]["secs"][-1][0][1]
        if P.get("dead_below"):  # a closed wood's tree: the limbs below its live crown are dead stubs, a metre or so
            gone = set()
            for i, b in enumerate(sk):
                if b["level"] == 1 and b["parent"] == 0 and b["secs"][0][0][1] < P["dead_below"] * top:
                    gone |= set(self._under(sk, i)) - {i}
                    o = b["secs"][0][0]
                    n = 1
                    while n < len(b["secs"]) - 1 and float(np.linalg.norm(b["secs"][n][0] - o)) < 0.8 + 1.6 * ((i * 0.618) % 1.0):
                        n += 1
                    b["secs"], b["dead"], b["kids"] = b["secs"][:n + 1], True, []
            sk = brtt._prune(sk, [i for i in range(len(sk)) if i not in gone])
        floor = P.get("floor", bo.FLOOR)
        for i, b in enumerate(sk):
            if b["level"] != 1 or b.get("dead"):
                continue
            # A short limb's branchlets are as short (grow() gives every limb's the same length).
            s = float(np.clip(b["length"] / P["length"][1], P.get("kid_min", 0.4), 1.0))
            if s < 0.97:
                for k in b["kids"]:
                    o = sk[k]["secs"][0][0]
                    for j in self._under(sk, k):
                        c = sk[j]
                        c["secs"] = [(o + (p - o) * s, R, r) for p, R, r in c["secs"]]
                        c["leaves"] = [(o + (p - o) * s, R, e) for p, R, e in c["leaves"]]
                        c["length"] *= s
            # The sweep: the limb sags along its length and turns up at its end, and all it bears goes with it.
            if not P.get("sweep"):
                continue
            o, e = b["secs"][0][0], b["secs"][-1][0]
            reach = math.hypot(e[0] - o[0], e[2] - o[2])
            if reach < 0.6:
                continue
            sag, lift = P["sweep"]

            def moved(p, low=None):
                t = min(math.hypot(p[0] - o[0], p[2] - o[2]) / reach, 1.25)
                q = p + UP * reach * (-sag * math.sin(math.pi * min(t, 1.0)) + lift * t ** 3)
                if low is not None:
                    q[1] = max(q[1], low)
                return q
            for j in self._under(sk, i):
                c = sk[j]
                c["secs"] = [(moved(p, floor + 0.12), R, r) for p, R, r in c["secs"]]
                c["leaves"] = [(moved(p), R, e2) for p, R, e2 in c["leaves"]]
        return sk

    @staticmethod
    def _under(sk, i):
        out, todo = [], [i]
        while todo:
            j = todo.pop()
            out.append(j)
            todo += sk[j]["kids"]
        return out

    def leaf_card(self, base, axis, side, h, rect, bend=0.0, flat=0.6, hang=0.0):
        fit = self.P.get("card_fit")  # the cards no bigger than the crown is wide at their height: it ends in a point
        if fit:
            h = min(h, fit[0] + fit[1] * max(0.0, self.span[1][1] - base[1]))
        bo.Oak.leaf_card(self, base, axis, side, h, rect, bend, flat, hang)

    def build_once(self):
        if self.lod == "full":
            if self.P["kind"] == "comb":  # each limb's curtain first (the body of the comb), then the tree as the oak's is built
                if self.P.get("core", 0.55):
                    self.core(self.P.get("far_tiers", 8) + 3, k_rad=self.P.get("core", 0.55), cards=2, droop=True)
                for i, b in enumerate(self.sk):
                    if b["level"] == 1 and not b.get("dead"):
                        self.curtain(i)
                        if self.P.get("sleeve"):  # (a larch: the limb's leaf along it, seen from any side)
                            self.bough_card(i, self.K["mass"], grow=0.4, start=0.06, wide=self.P["sleeve"])
            elif self.P.get("core"):  # (an arolla's dense heart: no trunk shows through its crown)
                self.core(5, k_rad=self.P["core"])
            return bw.WoodTree.build(self)
        if self.P["kind"] == "pine":
            if self.lod == "mid" and self.P.get("core"):  # (the heart of the mid twin too: its boughs alone left the trunk in sight)
                self.core(4, k_rad=self.P["core"])
            return self.mid_conifer() if self.lod == "mid" else self.far_conifer()
        return self.mid_comb() if self.lod == "mid" else self.far_sleeves() if self.P.get("sleeve") else self.far_comb()

    def upright_card(self, i, rects, grow=0.5, start=0.08, wide=(0.5, 0.7)):
        """Limb i's leaf as one card on edge along it (bough_card's second card alone): the sleeve seen from the side."""
        rng, b = self.rng, self.sk[i]
        spots = self.spots_of(i)
        o, e = b["secs"][0][0], b["secs"][-1][0]
        if len(spots) == 0:
            return
        ax = bo.unit(e - o)
        h = float(((spots - o) @ ax).max()) + grow - start * float(np.linalg.norm(e - o))
        lev = np.cross(ax, UP)
        if h < 0.8 or np.linalg.norm(lev) < 0.2:
            return
        up = bo.unit(np.cross(bo.unit(lev), ax))
        up = up if up[1] > 0 else -up
        w = h * rng.uniform(*wide)
        base = o + ax * start * float(np.linalg.norm(e - o))
        low = min(base[1], base[1] + ax[1] * h) - up[1] * w * 0.5
        base = base + UP * max(0.0, self.P.get("floor", bo.FLOOR) - low)
        bu.card(self.mb, rng, base, ax, up, h, w, rects[int(rng.integers(len(rects)))], self.cn, 0.0, bo.unit(np.cross(up, ax)))

    def far_sleeves(self):
        """The far twin of a larch: the trunk as a few rings and every limb's leaf as a card on edge along it, the
        longest limbs given a second laid level (seen from above and below): level limbs with the sky between them,
        as the full tree, where far_comb's tiers of crossed cards alone made it a dense dark cone."""
        P, sk, K = self.P, self.sk, self.K
        trunk = sk[0]
        n = len(trunk["secs"]) - 1
        self.wood(trunk, 5, keep=sorted({0, n // 3, (2 * n) // 3, n}))
        self.core(4, k_rad=0.6, cards=2, droop=True)  # (a little body about the trunk: the limbs that point at the eye)
        live = sorted((i for i, b in enumerate(sk) if b["level"] == 1 and not b.get("dead")), key=lambda i: -len(self.spots_of(i)))
        for i in live:
            if len(self.mb.tris) + 2 > self.limit:
                break
            self.upright_card(i, K["mass"])
        for i in live:
            if len(self.mb.tris) + 2 > self.limit:
                break
            self.bough_card(i, K["mass"], grow=0.5, start=0.08, cross=False, wide=P.get("mid_wide", (0.55, 0.9)))
        return self.mb

    def curtain(self, i, pieces=2, start=0.1):
        """The leaf that hangs from limb i as `pieces` cards on end under it, following its sweep: the SIDE cell,
        the limb along each card's upper edge, the curtain's hem ragged below; shorter towards the limb's end."""
        b = self.sk[i]
        pts = [s[0] for s in b["secs"]]
        acc = [0.0]
        for p, q in zip(pts, pts[1:]):
            acc.append(acc[-1] + float(np.linalg.norm(q - p)))
        L = acc[-1]
        if L < 1.0:
            return

        def at(s):
            if s >= L:
                return pts[-1] + bo.unit(pts[-1] - pts[-2]) * (s - L)
            k = max(1, min(len(pts) - 1, int(np.searchsorted(acc, s))))
            return _mix(pts[k - 1], pts[k], (s - acc[k - 1]) / max(acc[k] - acc[k - 1], 1e-6))
        out = np.array([pts[-1][0] - pts[0][0], 0.0, pts[-1][2] - pts[0][2]])
        down = bo.unit(-UP + bo.unit(out) * 0.12 + self.rng.normal(0, 0.06, 3))
        depth = self.P.get("curtain", (0.45, 2.6))
        W = float(np.clip(depth[0] * L, 0.7, depth[1])) * self.rng.uniform(0.85, 1.1)
        floor = self.P.get("floor", bo.FLOOR)
        s0, s1 = start * L, L + 0.25 * W
        rect = self.K["side"]
        for k in range(pieces):
            if len(self.mb.tris) + 2 > self.limit:
                return
            A, B = at(s0 + (s1 - s0) * k / pieces), at(s0 + (s1 - s0) * (k + 1) / pieces)
            wa = W * (1.0 if k < pieces - 1 or pieces == 1 else 0.85)
            wb = W * (1.0 if k < pieces - 1 else 0.6)
            wa, wb = min(wa, (A[1] - floor) / 0.9), min(wb, (B[1] - floor) / 0.9)
            if min(wa, wb) < 0.3:
                continue
            quad = [A - down * 0.1 * wa, B - down * 0.1 * wb, B + down * 0.9 * wb, A + down * 0.9 * wa]
            bu.quad_out(self.mb, quad, [bp.cell_uv(rect, 0, 0), bp.cell_uv(rect, 0, 1), bp.cell_uv(rect, 1, 1), bp.cell_uv(rect, 1, 0)], self.cn)

    def mid_comb(self):
        """The mid twin of a spruce or a larch (40-130 m off): the trunk, the stout limbs as light tubes and the rest
        as ribbons; each limb's leaf as a curtain under it (two cards on end) and one card laid along it (what shows
        from below and above); then, while the budget lasts, the branchlets' own hanging cards for a ragged outline."""
        P, rng, sk, K = self.P, self.rng, self.sk, self.K
        for b in sk:
            lv, n = b["level"], len(b["secs"]) - 1
            if lv == 0:
                self.wood(b, 6, keep=sorted(set(range(0, n + 1, 2)) | {n}))
            elif lv == 1:
                if b.get("dead") or (n >= 2 and b["secs"][0][2] >= P.get("mid_tube", 0.05)):
                    self.wood(b, 3, keep=sorted({0, n // 2, n}))
                else:
                    self.ribbon(b)
        live = [i for i, b in enumerate(sk) if b["level"] == 1 and not b.get("dead")]
        if P.get("core", 0.55):
            self.core(P.get("far_tiers", 8), k_rad=P.get("core", 0.55) * 1.2, droop=True)
        for i in live:
            self.curtain(i)
        for i in live:
            self.bough_card(i, K["mass"], grow=0.5, start=0.08, cross=bool(P.get("sleeve")), wide=P.get("mid_wide", (0.55, 0.9)))
        ends = [b for b in sk if b["level"] == 2]
        for k in rng.permutation(len(ends)):
            if len(self.mb.tris) + 2 > self.limit:
                break
            b = ends[k]
            o, R = b["secs"][len(b["secs"]) // 2][0], b["secs"][0][1]
            h = (b["length"] + P.get("mid_card", 1.0)) * rng.uniform(1.0, 1.3)
            self.leaf_card(o + UP * 0.2, R[:, 1], R[:, 0], h, K["boughs"][0] if rng.random() < 0.6 else K["sprays"][int(rng.integers(len(K["sprays"])))],
                           flat=0.5, hang=P.get("hang", 0.7))
        return self.mb

    def core(self, tiers, k_rad=1.0, cards=3, droop=False):
        """The crown's body as tiers of upright cards crossed through the trunk (build_rotorua_trees.py's far twin):
        each a whole limb's leaf (MASS), as wide as the crown is there, each tier standing into the next: full and
        dark from any side, never a card edge on, and it hides the trunk as a spruce's inner limbs do."""
        P, rng, sk, K = self.P, self.rng, self.sk, self.K
        ty = np.array([s[0] for s in sk[0]["secs"]])
        spots = np.array([lf[0] for b in sk for lf in b["leaves"]])
        lo, hi = float(spots[:, 1].min()), float(spots[:, 1].max())
        step = (hi - lo) / tiers
        over = P.get("far_over", (0.2, 0.7))
        for t in range(tiers):
            y0, y1 = lo + (t - over[0]) * step, min(lo + (t + 1 + over[1]) * step, hi + 0.4)
            band = spots[(spots[:, 1] >= y0) & (spots[:, 1] <= y0 + (1 + over[0] + 0.3) * step)]
            if len(band) < 3:
                continue
            y0 = max(y0, P.get("floor", bo.FLOOR))
            c = np.array([np.interp(y0, ty[:, 1], ty[:, 0]), y0, np.interp(y0, ty[:, 1], ty[:, 2])])
            rad = (float(np.percentile(np.hypot(band[:, 0] - c[0], band[:, 2] - c[2]), P.get("far_pct", 80))) + 0.5) * k_rad
            az = rng.uniform(0, math.pi)
            for k in range(cards):
                a = az + k * math.pi / cards
                side = np.array([math.cos(a), 0.0, math.sin(a)])
                rect = K["mass"][int(rng.integers(len(K["mass"])))]
                h = (y1 - y0) * rng.uniform(0.95, 1.08)
                base = c + side * rng.normal(0, 0.12 * rad)
                if droop and t < tiers - 1:  # foot up: the limb's branchlets then sweep out and down, a spruce's drooping boughs
                    bu.card(self.mb, rng, base + UP * (y1 - y0), -UP, side, min(h, y1 - P.get("floor", bo.FLOOR)), 2 * rad * rng.uniform(0.92, 1.08), rect,
                            self.cn, 0.0, bo.unit(np.cross(side, UP)))
                else:
                    bu.card(self.mb, rng, base, UP, side, h, 2 * rad * rng.uniform(0.92, 1.08), rect, self.cn, 0.0, bo.unit(np.cross(side, UP)))

    def far_comb(self):
        """The far twin of a spruce or a larch: the trunk as a few rings; the crown's body as tiers of upright cards
        (core); then the longest limbs while the budget lasts, a curtain under one and a card laid along the next,
        for the outline: limbs that sag and lift at their ends, the sky between them."""
        P, sk, K = self.P, self.sk, self.K
        trunk = sk[0]
        n = len(trunk["secs"]) - 1
        self.wood(trunk, 5, keep=sorted({0, n // 3, (2 * n) // 3, n}))
        self.core(P.get("far_tiers", 8), k_rad=P.get("far_core", 1.0), droop=True)
        live = sorted((i for i, b in enumerate(sk) if b["level"] == 1 and not b.get("dead")), key=lambda i: -len(self.spots_of(i)))
        for n, i in enumerate(live):
            if len(self.mb.tris) + 2 > self.limit:
                break
            if n % 2 == 0:
                self.curtain(i, pieces=1)
            else:
                self.bough_card(i, K["mass"], grow=0.6, start=0.1, cross=False, wide=P.get("mid_wide", (0.55, 0.9)))
        return self.mb


def species(name):
    return name.rsplit("_", 1)[0]


def kit(sp):
    if sp == "arolla":
        return dict(atlas=sp, bark=BARK, boughs=BOUGHS, sprays=SPRAYS, tips=[TIPS[0]], canopy=CANOPY, mass=MASS, vper=VPER[sp], limits=LIMITS)
    return dict(atlas=sp, bark=BARK, boughs=[BOUGHS[0]], sprays=SPRAYS, tips=[TIPS[0]], canopy=CANOPY, mass=MASS, side=SIDE, vper=VPER[sp], limits=LIMITS)


def tree(name, suf=""):
    return AlpineTree(HABITS[name], LOD[suf], kit(species(name)))


PLANTS = {name + suf: (species(name), (lambda name=name, suf=suf: tree(name, suf).build()), LIMITS[suf]) for name in HABITS for suf in LOD}


def measure(name):
    mb = tree(name).build()
    v = np.array(mb.verts)
    return float(v[:, 1].max()), float(np.ptp(v[:, 0])), float(np.ptp(v[:, 2]))


def check(names=None):
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    sel = {k: v for k, v in PLANTS.items() if not names or k.rsplit("_", 1)[0] in names or species(k.replace("_mid", "").replace("_far", "")) in names}
    bu.ATLASES, bu.PLANTS, bu.PROPS = sorted({v[0] for v in sel.values()}), sel, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in HABITS:
        if names and name not in names and species(name) not in names:
            continue
        (h0, h1), (w0, w1) = SIZE_OK[species(name)]
        for suf in LOD:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + suf + ".glb"))
            pos = bu.accessor(j, b, j["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
            low = pos[pos[:, 1] < CLEAR]
            reach = float(np.hypot(low[:, 0], low[:, 2]).max())
            h, sx, sz = float(pos[:, 1].max()), float(np.ptp(pos[:, 0])), float(np.ptp(pos[:, 2]))
            good = reach < 2.2 and h0 <= h <= h1 and w0 <= max(sx, sz) <= w1
            print("%-14s height %.1f m  crown %.1f x %.1f m  below %.1f m nothing beyond %.2f m of the foot%s" % (
                name + suf, h, sx, sz, CLEAR, reach, "" if good else "   FAIL: size or clear bole"))
            ok = ok and good
    print("alpine trees checks passed" if ok else "alpine trees checks FAILED")
    return ok


def colours():
    for name in HABITS:
        c = bo.model_colour(name, species(name), LEAF_CELLS)[0]
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in c)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def render_row(names, out, res=(2400, 1300), gap=2.0, samples=24, az=-90, el=3.0, lens=85, fill=1.0):
    import bpy
    bp.reset_scene()
    saved = bu.PLANTS
    bu.PLANTS = dict(saved, **PLANTS)
    try:
        x, obs = 0.0, []
        bu.human(x, -1.0)
        x += 1.5
        for name in names:
            lo, hi = brtt._extent(name)
            x += -lo[0] + gap
            obs += bu.load_model(name, x=x)
            x += hi[0]
        bpy.context.view_layer.update()
        sc = bu.stage(res, samples=samples)
        bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.10, 0.13, 0.05, 1)  # (alpine turf)
        lo, hi = bu.bounds(obs)
        bu.aim(sc, [-1.5, -1.0, 0.0], [x + 0.5, 1.0, hi[2]], az, el, lens=lens, fill=fill)
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    finally:
        bu.PLANTS = saved


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in HABITS or a in SPECIES]
    what = {a for a in args if a not in names} or {"textures", "models", "check"}
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names or species(n) in names
    if "textures" in what:
        for sp in SPECIES:
            if not names or any(species(n) == sp or n == sp for n in names):
                build_textures(sp)
                print("wrote", sp, "atlas")
    if "models" in what:
        for name in HABITS:
            if not sel(name):
                continue
            for suf in LOD:
                mb = finish_plant(tree(name, suf).build())
                assert len(mb.tris) <= LIMITS[suf] or os.environ.get("NOBUDGET"), (name + suf, len(mb.tris), "over the triangle budget")
                bp.export_model(name + suf, species(name), mb)
                print("  %s%s: %d triangles" % (name, suf, len(mb.tris)))
            print("%s: height %.1f m, crown %.1f x %.1f m" % ((name,) + measure(name)))
    if "check" in what and not check(names):
        sys.exit(1)
    if "colours" in what:
        colours()
    if "previews" in what:
        row = [n for n in HABITS if sel(n)]
        render_row(row, os.path.join(PREV, "alpine_trees_lineup.png"), res=(3000, 1150))
        for sp in SPECIES:
            if not names or sp in names:
                render_row(["%s_1%s" % (sp, s) for s in LOD], os.path.join(PREV, sp + "_lods.png"), res=(1800, 1100),
                           fill={"spruce": 1.4, "larch": 1.2}.get(sp, 1.0))  # (a row taller than it is wide: stand further off)


if __name__ == "__main__":
    main()
