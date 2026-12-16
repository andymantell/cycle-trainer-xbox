# build_lapland_trees.py - the Lapland (Winter) stage's trees at their real size, grown as build_fjord_trees.py grows
# the Fjords' and build_alpine_trees.py the Alps': the northern Norway spruce under its snow (Picea abies subsp.
# obovata: snowspruce_0..2), Scots pine in winter (Pinus sylvestris: snowscots_0..2) and the leafless mountain birch
# (Betula pubescens subsp. czerepanovii: mtnbirch_0..1), as they stand in Finnish Lapland in late winter (Yllas,
# Pallas, Riisitunturi) in deep snow under a low sun. Each with two lighter twins of the same skeleton, NAME_mid and
# NAME_far, as the oaks have; drawn instanced near the trail (Scenery::treeLayer), the far twin standing in away from
# it and the impostors beyond. They take the place of build_lapland.py's lapspruce_, lappine_ and fellbirch_.
#
# The skeletons are grown by build_oak.py's grow(), a Python port of EZ-Tree's branching model
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js), and meshed by build_woodtrees.py's WoodTree through
# build_rotorua_trees.py's RotoruaTree (the budget fit), build_alpine_trees.py's AlpineTree (the spruce's curtains
# and tiers, dead stubs, the pines' lighter twins of big cards) and build_fjord_trees.py's FjordTree (the Scots
# pine's bark in three stretches, the downy birch's in its parts). The spruce starts from EZ-Tree's pine_large by way
# of build_alpine_trees.py's Norway spruce (src/lib/presets/pine_large.json: one level of limbs, out and down), the
# pine from pine_medium by way of build_fjord_trees.py's nordpine (its habit function and its painting are used as
# they are, imported), the birch from aspen_medium by way of build_woodtrees.py's silver birch and
# build_fjord_trees.py's downy birch. What was changed from reference photographs, and why, is said at each habit.
# EZ-Tree is MIT licensed (Copyright (c) 2024 Daniel Greenheck; the full notice is in build_oak.py's and
# build_woodtrees.py's headers). Only the algorithm and the parameters' ideas are taken: none of EZ-Tree's images is
# used.
#
# The references (Wikimedia Commons: the Winter stage's sheet; iNaturalist, winter observations from northern
# Fennoscandia, CC BY / CC0) are listed in game/assets/plants/CREDITS.md. What they show:
#   spruce       10-20 m, a very narrow "candle" or column (the northern form: short limbs that shed their load),
#                the limbs short, drooping under the snow and clothed right to the snow's surface. Every bough under
#                a thick white cap, the dark green showing only beneath it and between the boughs; lumps of snow
#                lodged in the crown and on the leader. From a little way off: a white-iced column with dark
#                undersides (Pallastunturi, Riisitunturi).
#   Scots pine   12-20 m, slimmer than further south: a straight pole, the limbs short, the crown narrow and often
#                only the top third or half (the open bog's pines: thin, a few short limbs); on the fell side
#                crooked and leaning. Snow lying on the upper side of every plate of needle tufts and along the
#                limbs, the needles greyed with rime; the bark's orange upper trunk showing through it all.
#   mountain     3-7 m, two to five crooked stems from one foot, leaning apart and spreading; leafless: a fine dark
#   birch        network of twigs, purple-brown, hoar frost and snow on their upper sides (in the low sun it shows
#                white over dark, the sky through it everywhere); the bark a greyed white with many dark rough
#                patches, pinkish where newly peeled.
#
# The cards are our own, painted from the references: the spruce's hanging branchlets (build_alpine_trees.py's
# strands) each under its snow, a pillow along every limb, a cell of lodged snow for the lumps in the crown; the
# pine's plates of tufts (build_fjord_trees.py's) each under its cap; the birch's bare forking twigs with frost
# along their upper sides. The snow is painted into the cards (albedo about 0.8-0.85 in the light, bluer in its own
# shade): the game lights them as it lights every plant. One cell of the pine's and the birch's atlases is a snow
# ridge seen from the side: it stands as a low fin along the top of every limb that is level enough to hold snow.
# Each species an atlas in build_oak.py's layout (the bark strip at x 0-96, the leaf cells). The spruce's bark is
# the Poly Haven scan pine_bark (CC0), as the Alpine spruce's; the pine's is the same scan in the nordpine's three
# stretches; the birch's is painted (no birch scan), the downy birch's with a mountain birch's dark patches.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_lapland_trees.py              # textures + models + check
#     python3 -I tools/plants/build_lapland_trees.py textures     # only the atlases
#     python3 -I tools/plants/build_lapland_trees.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_lapland_trees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_lapland_trees.py colours      # the cards' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_lapland_trees.py previews     # the Cycles lineup and each species' weights
#     python3 -I tools/plants/build_lapland_trees.py models mtnbirch_1 snowscots   # a model's or a species' name narrows it
#
# Output (relative to the repo root):
#     game/assets/models/{snowspruce,snowscots}_{0,1,2}{,_mid,_far}.glb, mtnbirch_{0,1}{,_mid,_far}.glb
#     game/assets/plants/textures/{snowspruce,snowscots,mtnbirch}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/lapland_trees_lineup.png, <species>_lods.png
#
# Conventions as build_oak.py: Y up, metres, origin at the base (the snow's surface), one mesh / one primitive,
# material "plant:<atlas>", below 2.2 m (CLEAR) nothing further than 2.2 m from the foot. Unlike the other stages'
# trees these are clothed low: the spruces to the snow (a habit's `floor`: 0.35 m), the birches from under a metre
# (they are 3-7 m trees), the pines from 2.4 m. Fixed seeds: deterministic. Real height: the game must not stretch
# them.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_oak as bo  # noqa: E402
import build_woodtrees as bw  # noqa: E402  (the silver birch's bark strip)
import build_rotorua as brt  # noqa: E402  (_noise)
import build_rotorua_trees as brtt  # noqa: E402  (_extent)
import build_alpine_trees as bat  # noqa: E402  (the spruce's strands, hanks, curtains and limbs; limbs())
import build_fjord_trees as bft  # noqa: E402  (FjordTree; the Scots pine's habit, bark and tufts; the downy birch's habit and bark)
from build_plants import Canvas, finish_cards, rgb, smoothstep  # noqa: E402
from build_utah import _mix, finish_plant  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
CLEAR, LOD, UP = bo.CLEAR, bo.LOD, bo.UP
SPECIES = ["snowspruce", "snowscots", "mtnbirch"]
BARK, BOUGHS, SPRAYS, TIPS, CANOPY = bo.BARK, bo.BOUGHS, bo.SPRAYS, bo.TIPS, bo.CANOPY
LEAF_CELLS = BOUGHS + SPRAYS + TIPS + [CANOPY]
LIMITS = {"": 4500, "_mid": 1200, "_far": 150}
SCAN = {"snowspruce": "pine_bark", "snowscots": "pine_bark"}
# What the cells hold.
#   snowspruce   as build_alpine_trees.py's spruce: BOUGHS[0], SPRAYS[0..1] and TIPS[0] a hank of hanging branchlets
#                (its foot at the cell's foot); BOUGHS[1] (SIDE) a length of limb from the side, the limb up the
#                cell's left edge under its pillow of snow, its curtain hanging to the right; CANOPY and TIPS[1]
#                (MASS) a whole limb from above. SPRAYS[2] (LUMP): a load of snow lodged on a bough, dark shoots
#                hanging out from under it.
#   snowscots    as build_fjord_trees.py's nordpine: boughs of needle tufts in plates, each plate under its cap;
#                CANOPY a whole bough small. TIPS[1] (RIDGE): the snow along a limb's top, seen from the side (the
#                limb at the cell's left edge, along the limb up the cell).
#   mtnbirch     bare forking twigs, frost on their upper sides: a bough's end, a spray, a shoot seen close, a whole
#                bough small. TIPS[1] (RIDGE) as the pine's.
SIDE = BOUGHS[1]
MASS = [CANOPY, TIPS[1]]
LUMP = SPRAYS[2]
RIDGE = TIPS[1]
RIDGE_M = 1.3  # (m) of limb the ridge cell's height stands for

# Snow: in the sun, in the sky's light, in its own shade (albedo 0.83, 0.72 and 0.5: bright, not blown out).
SNOW = (rgb(236, 240, 245), rgb(210, 221, 238), rgb(168, 187, 220))
# Scots pine needles in winter: duller and greyer than in July, rime on them (build_fjord_trees.PIN, frosted).
PIN_FROST = (rgb(40, 56, 42), rgb(92, 112, 84), rgb(170, 186, 164))
# Birch twigs: the old wood dark purple-brown, the year's shoots red-brown.
BIRCH_TW = (rgb(58, 40, 38), rgb(96, 62, 52))


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def snow(cv, rng, a, b, ra, rb, lit=1.0, under=0.4, hb=2.0, down=(0.0, 1.0), skip=0.1, rect=None):
    """Snow lying from a to b, in lumps (after build_lapland.py's): each lump's underside (towards `down` in the
    cell) in blue shade, its top in the light. rect: no lump may leave this cell."""
    a, b, down = np.array(a, float), np.array(b, float), np.array(down, float)
    r = max(ra, rb)
    for u in np.linspace(0, 1, max(1, int(np.linalg.norm(b - a) / (r * 0.9))) + 1):
        c = a + (b - a) * u + rng.normal(0, 0.2 * r, 2)
        rr = (ra + (rb - ra) * u) * rng.uniform(0.7, 1.25)
        e = c + np.array([rr * rng.uniform(-0.5, 0.5), rr * rng.normal(0, 0.15)])
        sh = _mix(SNOW[2], SNOW[1], rng.random() * 0.6)
        col = _mix(SNOW[1], SNOW[0], float(np.clip(lit + rng.normal(0, 0.12), 0, 1))) * rng.uniform(0.97, 1.0)
        if rng.random() < skip or (rect is not None and not (bu._inside(c, rect, rr * 1.5 + 3) and bu._inside(e, rect, rr * 1.5 + 3))):
            continue
        off = down * under * rr
        cv.capsule(c + off, e + off, rr, rr, sh, sh, hamp=1.4, rough=0.9, shade=0.0, hbase=hb)
        cv.capsule(c, e, rr * 0.9, rr * 0.9, col, col, hamp=2.4, rough=0.85, shade=0.05, hbase=hb + 0.4)


def snowy(shoot, chance, down=(0.0, 1.0), under=0.3, size=1.15):
    """A shoot painter for build_alpine_trees.strand() that lays snow on the shoot it has just painted: chance(p,
    rect) is how likely, by where the shoot is in its cell. The strands behind are painted first, so the needles of
    those before lie over the snow of those behind: snow among the leaf, not a sheet over it."""
    def paint(cv, rng, rect, p, a, ln, lit, hb, **kw):
        shoot(cv, rng, rect, p, a, ln, lit, hb, **kw)
        p = np.asarray(p, float)
        if rng.random() < chance(p, rect):
            d, r = bu._dir(a), float(np.clip(ln * 0.24, 3.4, 9.0)) * size
            snow(cv, rng, p + d * ln * 0.15, p + d * ln * 0.85, r, r * 0.75, lit=0.2 if hb < 0.5 else rng.uniform(0.6, 1.0), under=under, hb=hb + 1.5,
                 down=down, skip=0.0, rect=rect)
    return paint


def paint_lump(cv, rng, rect):
    """A load of snow lodged on a bough: a lumpy pillow, broader than it is high, a few dark branchlets hanging out
    from under it (the card stands upright: the cell's top is up)."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    cx, cy = (rect[0] + rect[2]) * 0.5, rect[1] + h * 0.42
    for k in range(9):  # what hangs under it
        x = cx + (k / 8 - 0.5) * w * 0.62 + rng.normal(0, 3)
        bat.strand(cv, rng, rect, (x, cy + h * 0.1), math.pi + (k / 8 - 0.5) * 0.9 + rng.normal(0, 0.1), h * rng.uniform(0.22, 0.4), rng.uniform(0.15, 0.6), 0.0,
                   bat.spruce_shoot, side=(11.0, 0.1))
    blobs = []
    for mx, my, rx, ry in ((-0.17, 0.05, 0.16, 0.12), (0.15, 0.03, 0.18, 0.13), (-0.01, -0.1, 0.2, 0.14)):  # three heaps run together
        for _ in range(15):
            a, d = rng.uniform(0, 2 * math.pi), math.sqrt(rng.random())
            blobs.append((cy + (my + math.sin(a) * d * ry) * h, cx + (mx + math.cos(a) * d * rx) * w))
    for y, x in sorted(blobs, reverse=True):  # the lowest first
        r = rng.uniform(11, 21)
        lit = float(np.clip(0.9 - 1.8 * (y - (cy - h * 0.24)) / h + rng.normal(0, 0.15), 0.05, 1.0))
        snow(cv, rng, (x - r * 0.3, y), (x + r * 0.3, y), r, r, lit=lit, under=0.4, hb=2.0 + 4.0 * (cy + h * 0.2 - y) / h, skip=0.0, rect=rect)


def point(cv, rect, share=0.24):
    """Draw a cell's top in to a ragged point (a whole limb's cell stands upright as the top of the lighter twins
    and of the crown's core: cut square by the cell's edge, it gave the tree a flat top)."""
    s = _sub(rect)
    H, W = cv.a[s].shape
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    half = (y / (share * H)) * W * 0.5 * (1 + 0.25 * np.sin(y / H * 60.0)) + 4 * SS
    keep = smoothstep(0.0, 2.0 * SS, half - np.abs(x - W * 0.5))
    cv.a[s] *= keep
    cv.rgb[s] *= keep[..., None]
    cv.rough[s] *= keep


def paint_snowspruce(cv, rng):
    new = lambda *a, **k: bat.spruce_shoot(*a, cols=bat.SPR_NEW, **k)
    kw = dict(side=(13.0, 0.13))
    # The hanks: hung by their feet (the foot is then the top), or laid along their twigs as plumes: the snow
    # thickest towards the foot, the hem dark.
    foot = lambda p, rect: float(np.clip(1.15 - (rect[3] - p[1]) / (0.9 * (rect[3] - rect[1])), 0.25, 0.95))
    up = (0.0, -1.0)
    bat.paint_hank(cv, rng, BOUGHS[0], 16, snowy(bat.spruce_shoot, foot, up), fan=0.8, **kw)
    for k, rect in enumerate(SPRAYS[:2]):
        bat.paint_hank(cv, rng, rect, 10, snowy(bat.spruce_shoot if k else new, foot, up), fan=0.7, **kw)
    bat.paint_hank(cv, rng, TIPS[0], 4, snowy(new, foot, up), shade=0.0, fan=0.5, **kw)
    for rect in (BOUGHS[0], SPRAYS[0], SPRAYS[1]):  # a load lodged where the branchlets leave the limb
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        for _ in range(5 if rect == BOUGHS[0] else 3):
            c = np.array([(rect[0] + rect[2]) * 0.5 + rng.normal(0, w * 0.17), rect[3] - h * rng.uniform(0.07, 0.3)])
            r = rng.uniform(0.035, 0.05) * w
            snow(cv, rng, c - (r, 0), c + (r, 0), r, r, lit=rng.uniform(0.7, 1.0), under=0.3, hb=4.0, down=up, skip=0.0, rect=rect)
    # The limb from the side: its upper side (the cell's left) a pillow of snow, the shoots just under it still
    # carrying some, the curtain's hem (the right) bare and dark. Down is to the right.
    w, h = SIDE[2] - SIDE[0], SIDE[3] - SIDE[1]
    x0 = SIDE[0] + 0.1 * w
    near = lambda p, rect: float(np.clip(1.5 - (p[0] - x0) / (0.45 * w), 0.0, 0.95))
    bat.paint_side(cv, rng, SIDE, 26, snowy(bat.spruce_shoot, near, (1.0, 0.0)), bat.SPR_WOOD, **kw)
    y = SIDE[1] + 8.0
    while y < SIDE[3] - 8:
        ln = rng.uniform(40, 110)
        if rng.random() < 0.9:  # (here and there it has slid off)
            r = rng.uniform(13, 19)
            snow(cv, rng, (x0 + rng.uniform(-3, 7), y), (x0 + rng.uniform(-3, 7), min(y + ln, SIDE[3] - 8)), r, r * rng.uniform(0.8, 1.1), lit=rng.uniform(0.75, 1.0),
                 under=0.5, hb=4.0, down=(1.0, 0.0), skip=0.0, rect=SIDE)
        y += ln
    # A whole limb from above: all but buried, the shoots' ends dark round its edge.
    for rect in MASS:
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        cx = (rect[0] + rect[2]) * 0.5
        mid = lambda p, rect, cx=cx, w=w: float(np.clip(1.2 - abs(p[0] - cx) / (0.52 * w), 0.4, 0.95))
        bat.paint_limb(cv, rng, rect, 15, snowy(bat.spruce_shoot, mid, under=0.2), bat.SPR_WOOD, gaps=0.05, **kw)
        for k in range(7):
            f = 0.04 + 0.11 * k
            c = np.array([cx + rng.normal(0, 4), rect[3] - 3 - (h - 8) * f])
            r = 12.0 * (1 - 0.6 * f) * rng.uniform(0.8, 1.2)
            snow(cv, rng, c, c - (0, 0.1 * h), r, r, lit=rng.uniform(0.75, 1.0), under=0.2, hb=4.0, skip=0.1, rect=rect)
        point(cv, rect)
    paint_lump(cv, rng, LUMP)


def paint_ridge(cv, rng, rect):
    """The snow along the top of a limb, seen from the side: the limb at the cell's left edge (the card's foot is
    sunk in the limb), along the limb up the cell; the snow's top (to the right) a low uneven line of lumps, gone
    where it has slid off. The cell is laid ten times as long as it is high, so its lumps are drawn tall."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    n = 150
    t = np.linspace(0, 1, n)
    f = 0.62 + 0.2 * np.sin(t * 17 + rng.uniform(0, 6)) * np.sin(t * 5.3 + rng.uniform(0, 6)) + 0.05 * np.sin(t * 61 + rng.uniform(0, 6))
    for g in (rng.uniform(0.15, 0.35), rng.uniform(0.6, 0.85)):  # two places where it is thin
        f -= 0.42 * np.exp(-((t - g) / 0.035) ** 2)
    f = np.clip(f, 0.16, 0.9)
    for k in range(n):
        y = rect[1] + 6 + (h - 12) * t[k]
        lit = rng.uniform(0.8, 1.0)
        cv.capsule((rect[0] + 7, y), (rect[0] + w * f[k] - 6, y), 4.0, 4.0, _mix(SNOW[2], SNOW[1], 0.3), _mix(SNOW[1], SNOW[0], lit), hamp=2.0, rough=0.88, shade=0.0,
                   hbase=1.0)


def cap(cv, rng, rect, c, R, lit, hb):
    """The snow lying on a plate of pine tufts about c (R across): an arched cap of lumps on its upper side, the
    needles standing out round it and through it at its edges."""
    r = R * rng.uniform(0.2, 0.27)
    top = c + np.array([rng.normal(0, 0.1 * R), -0.62 * R])
    for sg in (-1, 1):
        snow(cv, rng, c + np.array([sg * 0.8 * R, -0.36 * R]), top, r * 0.75, r, lit=float(np.clip(lit + 0.25, 0, 1)), under=0.45, hb=hb, skip=0.06, rect=rect)


def snow_bough(cv, rng, rect, ranks, R, r, stem=0.22, cover=0.95):
    """build_fjord_trees.py's _bough (a bare tawny branch from the cell's foot that forks and forks again, each end
    a plate of tufts, the ranks one behind and above another), each plate under its cap of snow as it is painted:
    the plates before stand dark-footed against the white of those behind."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    mid = foot + bu._dir(rng.normal(0, 0.1)) * h * stem
    bu._twig(cv, rng, foot, mid, 4.6, 3.6, bft.PIN_TWIG[0], bft.PIN_TWIG[1], wig=0.05)
    ends = []
    for rank, (n, reach, fan) in enumerate(ranks):
        for k in range(n):
            a = ((k / (n - 1) - 0.5) * 2 * fan if n > 1 else 0.0) + rng.normal(0, 0.09)
            d = h * reach * rng.uniform(0.85, 1.05) * (1 - 0.2 * abs(a) / max(fan, 0.3))
            d = min(d, (w * 0.5 - R * 1.15) / max(abs(math.sin(a)), 0.3))
            ends.append((rank, a, mid + bu._dir(a) * d))
    for rank, a, c in ends:
        bu._twig(cv, rng, mid, c, 3.0, 1.8, bft.PIN_TWIG[0], bft.PIN_TWIG[1], wig=0.09)
    for rank, a, c in ends:
        lit = 0.42 + 0.56 * rank / max(len(ranks) - 1, 1)
        bft._clump(cv, rng, rect, c, a, R, lit, 0.6 * rank, r)
        if rng.random() < cover:
            cap(cv, rng, rect, c, R, lit, 0.6 * rank + 2.6)
    snow(cv, rng, mid + (0, -4), mid + (rng.normal(0, 5), -5), 5.0, 5.0, lit=0.8, hb=3.0, rect=rect)  # (in the fork)


def paint_snowscots(cv, rng):
    """The nordpine's cells in winter: a bough's end in the big cells, a branch's in the middle ones, a single
    shoot and its side shoots seen close, a whole bough small for the lighter twins' big cards; snow on every
    plate, the needles greyed with rime."""
    saved = bft.PIN
    bft.PIN = PIN_FROST
    try:
        rect = CANOPY
        h = rect[3] - rect[1]
        snow_bough(cv, rng, rect, [(6, 0.68, 1.1), (5, 0.48, 0.95), (3, 0.26, 0.6)], h * 0.115, h * 0.04)
        for rect in BOUGHS:
            h = rect[3] - rect[1]
            snow_bough(cv, rng, rect, [(5, 0.66, 1.15), (4, 0.42, 0.9), (2, 0.2, 0.4)], h * 0.15, 15.0, stem=0.18)
        for rect in SPRAYS:
            h = rect[3] - rect[1]
            snow_bough(cv, rng, rect, [(3, 0.6, 0.8), (2, 0.34, 0.5)], h * 0.2, 17.0, stem=0.18)
        rect = TIPS[0]
        h = rect[3] - rect[1]
        foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
        for a in (-0.75, 0.7, -0.3, 0.25, 0.0):
            p, ln = foot + bu._dir(0.0) * h * 0.1, h * (0.72 - 0.25 * abs(a))
            bft.tuft(cv, rng, rect, p, a + rng.normal(0, 0.06), ln, 1.0 - 0.6 * abs(a), 0.5, r=30.0)
            if abs(a) < 0.5:  # snow in the brush's heart
                q = p + bu._dir(a) * ln * 0.62
                snow(cv, rng, q - (9, 0), q + (9, 0), 11.0, 11.0, lit=0.9, hb=3.5, rect=rect)
    finally:
        bft.PIN = saved
    paint_ridge(cv, rng, RIDGE)


def twig(cv, rng, rect, p, a, ln, w, depth, frost, hb=0.0, fork=(0.38, 0.75), step=9.0):
    """A bare birch shoot from p along a, `ln` long and `w` wide at its foot, zigzagging a little from bud to bud,
    a side shoot at most of them, left and right in turn, and those forking again (`depth` times): the fine
    purple-brown network a birch is in winter. frost: the share of its upper side (the cell's top) under hoar
    frost; a bead of snow in a fork now and then."""
    nseg = max(3, int(ln / step))
    sg = 1 if rng.random() < 0.5 else -1
    p = np.array(p, float)
    kids = []
    for i in range(nseg):
        a += rng.normal(0, 0.1) + sg * 0.08 - 0.07 * a  # (from bud to bud, and turning up to the light)
        q = p + bu._dir(a) * ln / nseg
        if not bu._inside(q, rect, 4):
            break
        f0, f1 = i / nseg, (i + 1) / nseg
        w0, w1 = max(w * (1 - 0.72 * f0), 1.3), max(w * (1 - 0.72 * f1), 1.3)
        c = _mix(BIRCH_TW[0], BIRCH_TW[1], min(1.0, 0.25 + 1.1 * f1 + (0.3 if depth == 0 else 0.0))) * rng.uniform(0.85, 1.1)
        cv.capsule(p, q, w0 * 0.5, w1 * 0.5, c * 0.85, c, hamp=1.0, rough=0.75, shade=0.15, hbase=hb)
        if rng.random() < frost:  # the rime along its upper side: the thicker the thinner the twig
            off = np.array([0.0, -0.5 * w0 - 0.25])
            fc = _mix(SNOW[1], SNOW[0], rng.uniform(0.5, 1.0))
            cv.capsule(p + off, q + off, 0.34 * w0 + 0.42, 0.34 * w1 + 0.42, fc, fc, hamp=0.8, rough=0.9, shade=0.0, hbase=hb + 0.5)
        if depth > 0 and i >= 1 and rng.random() < 0.88:
            kids.append((q.copy(), a + sg * rng.uniform(*fork), ln * (1 - 0.8 * f1) * rng.uniform(0.5, 0.8) + step, w1 * 0.72))
            sg = -sg
        p = q
    for q, ka, kl, kw in kids:
        twig(cv, rng, rect, q, ka, kl, kw, depth - 1, frost, hb + 0.2, fork, step)
        if rng.random() < 0.12:
            snow(cv, rng, q - (1.5, 2.5), q + (1.5, -2.5), 2.6, 2.6, lit=rng.uniform(0.7, 1.0), hb=hb + 2, skip=0.0, rect=rect)


def paint_mtnbirch(cv, rng):
    """The birch's cells: nothing but twigs. A bough's end (three long shoots from the foot, fanned, forking three
    times), a spray (forking twice), one shoot seen close, and a whole bough small for the lighter twins."""
    def fan(rect, n, spread, depth, w, frost, reach=(0.6, 0.86), step=9.0):
        h = rect[3] - rect[1]
        foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 4.0])
        for k in rng.permutation(n):
            a = ((k / (n - 1) - 0.5) * 2 * spread if n > 1 else 0.0) + rng.normal(0, 0.06)
            twig(cv, rng, rect, foot, a, h * rng.uniform(*reach) * (1 - 0.22 * abs(a)), w, depth, frost, step=step)
    for rect in BOUGHS:
        fan(rect, 3, 0.62, 2, 3.4, 0.75, step=15.0)
    for rect in SPRAYS:
        fan(rect, 2, 0.4, 2, 3.0, 0.75, step=14.0)
    fan(TIPS[0], 1, 0.0, 2, 3.8, 0.65, reach=(0.8, 0.9), step=22.0)
    fan(CANOPY, 4, 0.8, 2, 2.6, 0.7, step=10.0)
    paint_ridge(cv, rng, RIDGE)


def bark_snowspruce(cv, rng):
    bat.bark_spruce(cv, rng)  # (the Alpine spruce's strip: the pine scan, greyed)


def bark_snowscots(cv, rng):
    bft.bark_nordpine(cv, rng)  # (the nordpine's three stretches: plates, tawny, orange)


def bark_mtnbirch(cv, rng):
    """build_fjord_trees.py's downy birch strip made a mountain birch's (ref_mtnbirch_04, _17, _22): the white
    greyer and flushed pink-buff where the papery bark has newly peeled, and broken by many dark, rough,
    grey-black patches; rime in the thin wood's bark."""
    bft.bark_downybirch(cv, rng)
    rect = bw.BIRCH_WHITE
    s = _sub(rect)
    flush = smoothstep(0.2, 1.5, brt._noise(rng, rect, 2.0, 2))[..., None] * 0.4
    cv.rgb[s] = cv.rgb[s] + (rgb(198, 164, 146) - cv.rgb[s]) * flush * (cv.rgb[s].mean(-1, keepdims=True) > 0.5)
    m = smoothstep(0.75, 1.15, brt._noise(rng, rect, 1.7, 4, sy=0.6) + 0.35 * brt._noise(rng, rect, 1.2, 14))
    grain = (1 + 0.2 * brt._noise(rng, rect, 1.0, 30))[..., None]
    cv.rgb[s] = np.clip(cv.rgb[s] * (1 - m[..., None]) + rgb(50, 46, 44) * grain * m[..., None], 0, 1)
    cv.hgt[s] = cv.hgt[s] + 1.3 * m * (0.6 + 0.4 * brt._noise(rng, rect, 1.2, 20))
    cv.rough[s] = np.clip(cv.rough[s] * (1 - m) + 0.92 * m, 0.3, 1.0)
    s = _sub(bw.BIRCH_TWIG)
    g = smoothstep(0.6, 1.4, brt._noise(rng, bw.BIRCH_TWIG, 1.4, 6))[..., None] * 0.55
    cv.rgb[s] = np.clip(cv.rgb[s] + (SNOW[1] - cv.rgb[s]) * g, 0, 1)


PAINT = {"snowspruce": (bark_snowspruce, paint_snowspruce, 10101),
         "snowscots": (bark_snowscots, paint_snowscots, 10202),
         "mtnbirch": (bark_mtnbirch, paint_mtnbirch, 10303)}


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
# ---- the northern spruce: build_alpine_trees.py's Norway spruce (EZ-Tree's pine_large: one level of limbs in
# whorls, a second of branchlets that hang, the leaf in curtains under each limb) made the candle spruce of Lapland.
# Changed: 10-18 m, not 31-39; the limbs very short (1.1-2 m, where the Alpine tree's are 5), nearly as long at two
# thirds of the height as at the foot and only then drawing in to a long point (`shape`: a column, not a cone);
# they leave the trunk pointing down (118 degrees low on the tree, still 78 near the top: bowed under years of
# snow) and sag more (sweep); clothed to the snow (start .03, floor .35 m: the lowest boughs lie on it); the cards
# and curtains smaller, to the scale of a tree half the size (fine); lumps of snow lodged on a share of the limbs
# and up the leader (`lumps`: LaplandTree.lumps).
def candle(u, point=0.8, waist=0.28):
    """A limb's length (of the longest) at u up the crown: all but straight sides, a long point (after
    build_lapland.py's candle_profile)."""
    return max(0.1, min(1.0, 2.2 * max(0.0, 1 - u) ** point) * (1 - waist + waist * (1 - u)))


def spruce(seed, h, r, lo, n, reach, shape=candle, sweep=(0.2, 0.04), gaps=0.05, fine=0.6, ang=(118.0, 78.0), floor=0.35, lumps=0.8, **kw):
    P = dict(bo.BASE)
    P.update(
        seed=seed, levels=2, length=[h - 0.6, reach, 1.4 * fine], radius=[r, 0.22, 0.5], sections=[16, 3, 2], segments=[8, 3, 3],
        children=[0, 4], leader=0.2, angle=[0, 90, 75], start=[0, lo, 0.2], taper=[0.94, 0.8, 0.8], gnarl=[0.008, 0.06, 0.12], twist=[0.0, 0.0, 0.0],
        limbs=bat.limbs(seed, n, lo, 0.99, lambda u: _mix(ang[0], ang[1], u ** 1.3), shape, whorl=3, gaps=gaps, jitter=0.012),
        fscale=[-1.0, 0.0, 8.0], up_bias=[0, 0.0, -0.5], flare=0.3, vary=0.15, floor=floor, sweep=sweep, dead_below=0.0,
        leaves=dict(count=3, start=0.1, angle=50, size=(1.2 * fine, 1.7 * fine), tips=0.1, boughs=0.45, bent=0.0), flat=0.6, hang=0.5, card_lift=(0.3, 0.35),
        card_fit=(0.4, 0.2), kid_min=0.25, curtain=(0.55, 2.4 * fine), mid_card=1.0 * fine, mid_tube=1.0, far_tiers=10, far_pct=95, far_core=1.25, grow_k=0.35, lumps=lumps, kind="comb")
    P.update(kw)
    return P


# (the pines' cards: smaller than the fjord's 1.2-1.6 m, to the scale of their short limbs)
NEEDLES = dict(count=3, start=0.5, angle=42, size=(0.7, 0.95), tips=0.08, boughs=0.7, bent=0.0)
# ... and stood upright, their width level, leaning out of the crown: the snow is painted on the plates' upper sides,
# and must lie level on the tree (cards rolled any way, as the fjord's are, made it stripes).
UPRIGHT = dict(flat=1.0, card_lift=(1.7, 0.35), hang=0.0)

HABITS = {
    # The slim candle: 17 m, a column hardly 2.5 m through, its limbs bowed down, clothed to the snow (Pallastunturi).
    "snowspruce_0": spruce(10111, 17.0, 0.15, 0.03, 60, 0.8, sweep=(0.22, 0.03), fine=0.44),
    # A fuller tree from lower on the slope: 14 m, a narrow cone on longer limbs, their ends lifting a little.
    "snowspruce_1": spruce(10122, 14.0, 0.17, 0.035, 54, 1.2, shape=lambda u: candle(u, 0.9, 0.5), sweep=(0.2, 0.07), fine=0.5, ang=(112.0, 72.0)),
    # A younger one: 10 m, slim, its leader long and bare of limbs under a spike of snow.
    "snowspruce_2": spruce(10133, 10.0, 0.1, 0.045, 45, 0.8, shape=lambda u: candle(u, 0.7, 0.4), sweep=(0.2, 0.03), fine=0.45),
    # ---- Scots pine: build_fjord_trees.py's pine(), made the northern tree: slimmer (the stems 15-21 cm in the
    # radius, where the fjord's are 18-46), the limbs less than half as long (1.15-1.9 m for 2.7-5.2), so that the
    # crown is a narrow head; fewer cards, smaller, and stood upright (UPRIGHT). The forest pole: 18 m, the crown on
    # its top third, dead snags under it.
    "snowscots_0": bft.pine(10241, 19.0, 0.2, 0.64, 14, 1.5, dead=0.68, plate=0.42, gaps=0.05, gnarl=0.012, lean=(0.02, 0.5), leaves=NEEDLES, **UPRIGHT),
    # The bog's pine (Pallas-Yllastunturi, the misty mire): 15 m, thin, a narrow open crown down half its height on
    # short level limbs, a few of them gone.
    "snowscots_1": bft.pine(10252, 15.0, 0.15, 0.44, 18, 1.15, ang=(88, 46), shape=lambda u: 0.75 + 0.25 * math.sin(math.pi * (0.1 + 0.7 * u)), gaps=0.14,
                            gnarl=0.018, lgnarl=0.22, plate=0.3, dead=0.5, lean=(0.015, 3.0), leaves=NEEDLES, **UPRIGHT),
    # The fell side's pine (Lommoltunturi): 12.5 m, crooked, leaning, its heavier limbs to one side and its top bent
    # over; clothed from 2.4 m.
    "snowscots_2": bft.pine(10263, 12.5, 0.21, 0.24, 16, 1.9, ang=(86, 48), shape=lambda u: 0.7 + 0.3 * math.sin(math.pi * (0.25 + 0.6 * u)), lgnarl=0.32,
                            gnarl=0.06, lean=(0.07, 1.2), lop=0.55, plate=0.3, gaps=0.08, krad=1.2, leaves=dict(NEEDLES, start=0.42), **UPRIGHT),
}


# ---- mountain birch: build_fjord_trees.py's downy birch (EZ-Tree's aspen_medium by way of the silver birch) and
# its low gnarled tree from up the slope, made the fell birch in winter: 4-7 m, three or four stems from one foot,
# each crooked (gnarl .2 and more) and leaning well out (20-30 degrees), so that the tree is as broad as it is
# high; the limbs from under a metre up (floor .9: a 5 m tree clothed from 2.4 m is a mop); more and shorter twigs,
# and more cards to each: the crown is nothing but its twigs, so there must be enough of them to read as a birch,
# and small enough to read as twigs. Snow along every limb that is level enough to hold it (LaplandTree.ridges).
def birch(seed, h, r, lo, stems, n=7, reach=1.7, twigs=5, **kw):
    kw = dict(dict(floor=1.1, foot=0.45, wide=0.5, gnarl=0.2, up=0.8, flare=0.2, vary=0.35, limb_ang=(66, 26), levels=3, children=[n, twigs, 2],
                   sections=[9, 5, 3, 1], segments=[6, 4, 3, 3], angle=[0, 45, 50, 44], start=[0, lo, 0.3, 0.2], taper=[0.55, 0.75, 0.8, 0.8],
                   leaves=dict(count=2, start=0.15, angle=46, size=(0.5, 0.78), tips=0.15, boughs=0.25, bent=0.0), flat=0.8, hang=0.0, card_lift=(0.8, 0.3),
                   mid_card=0.6, mid_second=0.3, far_card=0.9, far_every=2), **kw)
    lens = lambda h, reach: [h, reach, reach * 0.5, reach * 0.3]
    P = bft.downy(seed, h, r, lo, n=n, reach=reach, twigs=twigs,
                  stems=[dict(bft.stem(at, seed + k, lean, h * kh, r * kr, reach * kl, gnarl=[kw["gnarl"] * g, 0.26, 0.26, 0.15]), length=lens(h * kh, reach * kl))
                         for k, (at, lean, kh, kr, kl, g) in enumerate(stems)], **kw)
    P["length"] = lens(h, reach)
    return P


HABITS.update({
    # The taller clump: 6.5 m, three stems leaning apart, the middle one the stoutest.
    "mtnbirch_0": birch(10311, 3.9, 0.11, 0.42, [((0.07, 0.0), 0.2, 1.0, 1.0, 1.0, 1.0), ((-0.1, 0.09), 0.42, 0.86, 0.8, 0.95, 1.3),
                                                 ((-0.02, -0.13), 0.5, 0.7, 0.68, 0.9, 1.2)], n=5, reach=2.0, twigs=3),
    # The low one from near the tree line: 4.5 m, four thin stems splayed wide and bent, broader than it is high.
    "mtnbirch_1": birch(10322, 2.7, 0.095, 0.42, [((0.08, 0.02), 0.36, 1.0, 1.0, 1.0, 1.2), ((-0.09, 0.08), 0.6, 0.9, 0.85, 1.0, 1.5),
                                                 ((0.0, -0.12), 0.66, 0.8, 0.75, 0.95, 1.3), ((-0.1, -0.05), 0.3, 0.72, 0.7, 0.85, 1.0)], n=4, reach=1.7, twigs=3),
})

# Sizes the check holds them to: (height, crown width) ranges.
SIZE_OK = {"snowspruce": ((9.5, 20.5), (1.6, 6.5)), "snowscots": ((11.5, 20.5), (3.0, 9.0)), "mtnbirch": ((3.0, 7.5), (2.5, 8.5))}
# How far from the foot anything may reach below CLEAR (2.2 m): the other stages' trees keep a clear bole there, the
# pines here too; the spruces are skirted to the snow and the birches spread from under a metre (the planting must
# stand them that much further back from the trail).
SKIRT = {"snowspruce": 3.3, "snowscots": 2.2, "mtnbirch": 4.2}
# The fjord species whose bark a species here is laid as (FjordTree.bark knows them by their atlases' names).
BARK_AS = {"snowscots": "nordpine", "mtnbirch": "downybirch"}


class LaplandTree(bft.FjordTree):
    """FjordTree, with what these need: the spruce built as build_alpine_trees.py's comb trees at every weight, with
    lumps of snow lodged on its limbs and up its leader; the pine's and the birch's bark laid as the nordpine's and
    the downy birch's; a ridge of snow along the top of their limbs."""

    def bark(self, b, pts, rad, sides, vper, v0, vs=None, e1=None, a0=0.0):
        K = self.K
        if K["atlas"] not in BARK_AS:
            return super().bark(b, pts, rad, sides, vper, v0, vs=vs, e1=e1, a0=a0)
        self.K = dict(K, atlas=BARK_AS[K["atlas"]])
        try:
            return super().bark(b, pts, rad, sides, vper, v0, vs=vs, e1=e1, a0=a0)
        finally:
            self.K = K

    def bough_card(self, i, rects, grow=0.8, **kw):
        # (how far a limb's big card runs on past its last leaf: less on a spruce whose limbs are a metre long)
        return super().bough_card(i, rects, grow=grow * self.P.get("grow_k", 1.0), **kw)

    def build_once(self):
        P, limit = self.P, self.limit
        self.srng = np.random.default_rng(P["seed"] * 11 + 3)  # (the snow's own numbers: the tree under it is as it was)
        try:
            if P["kind"] == "comb":
                self.limit = limit - {"full": 0, "mid": 76, "far": 8}[self.lod]  # (room kept for the lumps)
                bat.AlpineTree.build_once(self)
                self.limit = limit
                self.lumps()
            else:
                self.limit = limit - (40 if self.lod == "mid" else 0)
                super().build_once()
                self.limit = limit
                if self.lod != "far":
                    self.ridges()
        finally:
            self.limit = limit
        return self.mb

    def lumps(self):
        """Snow lodged in the crown: on a share of the limbs (P["lumps"]; half as many on the mid twin) a pillow, two
        upright cards crossed, sitting on the limb two thirds of the way out; and three up the leader, the topmost
        its cap. The far twin keeps the leader's alone."""
        P, rng, sk = self.P, self.srng, self.sk
        floor = P.get("floor", bo.FLOOR)

        def lump(c, s, cross=True):
            az = rng.uniform(0, math.pi)
            for k in range(2 if cross else 1):
                if len(self.mb.tris) + 2 > self.limit:
                    return
                a = az + k * math.pi / 2 + rng.normal(0, 0.15)
                side = np.array([math.cos(a), 0.0, math.sin(a)])
                h = s * rng.uniform(0.9, 1.1)
                base = np.array([c[0], max(c[1] - 0.5 * h, floor), c[2]])
                bu.card(self.mb, rng, base, UP, side, h, h * bo._aspect(LUMP), LUMP, self.cn, 0.0, bo.unit(np.cross(side, UP)))
        trunk = sk[0]["secs"]
        top = trunk[-1][0]
        n = len(trunk)
        for k, (f, s) in enumerate(((1.0, 0.55), (0.93, 0.75), (0.86, 0.9))):
            if self.lod == "far" and k:
                break
            p = trunk[min(n - 1, int(round(f * (n - 1))))][0]
            lump(p + (top - p) * 0.0 + UP * (0.12 if k == 0 else 0.0) + rng.normal(0, 0.05, 3) * (k > 0), s * P["leaves"]["size"][1], cross=self.lod != "far")
        if self.lod == "far":
            return
        share = P.get("lumps", 0.4) * (1.0 if self.lod == "full" else 0.5)
        for b in sk:
            if b["level"] != 1 or b.get("dead"):
                continue
            pts = [s[0] for s in b["secs"]]
            reach = float(np.hypot(pts[-1][0] - pts[0][0], pts[-1][2] - pts[0][2]))
            u = rng.random()  # (drawn always)
            f = rng.uniform(0.5, 0.85)
            if u > share or reach < 0.35:
                continue
            c = _mix(pts[0], pts[-1], f) + UP * 0.05
            lump(c, float(np.clip(0.45 * reach + 0.3, 0.45, 1.05)) * rng.uniform(0.85, 1.15))

    def ridges(self):
        """Snow along the top of every limb level enough to hold it (within 50 degrees of level): a low fin standing
        on the limb, the RIDGE cell along it (its foot sunk in the wood), leaning a little to one side or the other
        so that it is never quite edge on from below. The mid twin: on its stoutest limbs only."""
        P, rng, sk = self.P, self.srng, self.sk
        birch = P["kind"] != "pine"
        levels = (0, 1) if birch else (1, 2)
        for b in sk:
            lean = rng.normal(0, 0.3)
            v = rng.uniform(0.0, 0.5)
            if b["level"] not in levels or (self.lod == "mid" and (b["level"] != 1 or b["secs"][0][2] < 0.03)):
                continue
            secs = b["secs"]
            if self.lod == "mid":
                n = len(secs) - 1
                secs = [secs[i] for i in (sorted({0, n // 2, n}) if not birch else sorted({0, n // 3, (2 * n) // 3, n}))]
            for (p, _, rp), (q, _, rq) in zip(secs, secs[1:]):
                ax = q - p
                ln = float(np.linalg.norm(ax))
                if ln < 0.12 or abs(ax[1]) / ln > 0.77 or max(rp, rq) < 0.008 or (b["level"] == 0 and p[1] < 0.6):
                    continue
                if len(self.mb.tris) + 2 > self.limit:
                    return
                ax = ax / ln
                up = bo.unit(UP - ax * ax[1])
                up = bo.unit(up * math.cos(lean) + np.cross(ax, up) * math.sin(lean))
                d = (0.045 + 0.5 * min(max(rp, rq), 0.08)) * rng.uniform(0.8, 1.3)  # (the snow's depth on it)
                dv = min(0.92 - v, ln / RIDGE_M)
                if dv < 0.05:
                    v, dv = 0.02, min(0.9, ln / RIDGE_M)
                quad = [p + up * 0.5 * rp, q + up * 0.5 * rq, q + up * (rq + d), p + up * (rp + d)]
                uv = [bp.cell_uv(RIDGE, 0, v), bp.cell_uv(RIDGE, 0, v + dv), bp.cell_uv(RIDGE, 1, v + dv), bp.cell_uv(RIDGE, 1, v)]
                side = np.cross(ax, up)
                bu.quad_out(self.mb, quad, uv, lambda x: bo.unit(UP * 0.8 + side * 0.25 * (1 if side @ (np.asarray(x) - self.heart) > 0 else -1)))
                v += dv


def species(name):
    return name.rsplit("_", 1)[0]


def kit(sp):
    if sp == "snowspruce":
        return dict(atlas=sp, bark=BARK, boughs=[BOUGHS[0]], sprays=SPRAYS[:2], tips=[TIPS[0]], canopy=CANOPY, mass=MASS, side=SIDE, vper=4.0, limits=LIMITS)
    if sp == "snowscots":
        return dict(bft.kit("nordpine"), atlas=sp, mass=[CANOPY])
    return dict(bft.kit("downybirch"), atlas=sp, tips=[TIPS[0]])


def tree(name, suf=""):
    return LaplandTree(HABITS[name], LOD[suf], kit(species(name)))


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
            good = reach < SKIRT[species(name)] and h0 <= h <= h1 and w0 <= max(sx, sz) <= w1
            print("%-18s height %.1f m  crown %.1f x %.1f m  below %.1f m nothing beyond %.2f m of the foot%s" % (
                name + suf, h, sx, sz, CLEAR, reach, "" if good else "   FAIL: size or clear bole"))
            ok = ok and good
    print("lapland trees checks passed" if ok else "lapland trees checks FAILED")
    return ok


def colours():
    for name in HABITS:
        c = bo.model_colour(name, species(name), LEAF_CELLS)[0]
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in c)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def render_row(names, out, res=(2400, 1300), gap=2.0, samples=24, az=-90, el=3.0, lens=85, fill=1.0):
    """The models in a row on the snow, under the stage's low sun (12 degrees up, warm, from the left and a
    little before them) and a pale blue sky."""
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
        bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.82, 0.84, 0.87, 1)  # (snow)
        sc.world.node_tree.nodes["Background"].inputs[0].default_value = (0.56, 0.7, 0.93, 1)
        sun = bpy.data.objects["sun"]
        sun.rotation_euler = (math.radians(78), 0, math.radians(-35))
        sun.data.color = (1.0, 0.86, 0.7)
        sun.data.energy = 6.0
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
        render_row(row, os.path.join(PREV, "lapland_trees_lineup.png"), res=(3000, 1000))
        for sp in SPECIES:
            if not names or sp in names:
                render_row(["%s_1%s" % (sp, s) for s in LOD], os.path.join(PREV, sp + "_lods.png"), res=(1800, 1100))


if __name__ == "__main__":
    main()
