# build_fjord_trees.py - the Fjords stage's trees at their real size, grown as build_alpine_trees.py grows the Alps'
# and build_rotorua_trees.py Rotorua's: downy birch (Betula pubescens: downybirch_0..2), Scots pine as it grows in
# Norway (Pinus sylvestris: nordpine_0..2) and rowan (Sorbus aucuparia: rowan_0..2), in summer leaf. Three habits of
# each, each with two lighter twins of the same skeleton, NAME_mid and NAME_far, as the oaks have; drawn instanced
# near the trail (Scenery::treeLayer), the far twin standing in away from it and the impostors beyond. The pine is
# kept a plain Scots pine: Lapland and the Dutch dunes are to use it too.
#
# The skeletons are grown by build_oak.py's grow(), a Python port of EZ-Tree's branching model
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js), and meshed by build_woodtrees.py's WoodTree (several stems
# from one stool; the birch's bark in its parts) through build_rotorua_trees.py's RotoruaTree (the budget fit) and
# build_alpine_trees.py's AlpineTree (a broken top, dead stubs, the pines' lighter twins of big cards). EZ-Tree has
# no birch, rowan or Scots pine: the birch and the rowan start from its aspen_medium preset by way of
# build_woodtrees.py's silver birch (src/lib/presets/aspen_medium.json: a long slender trunk, two levels of
# branches), the pine from pine_medium by way of build_rotorua_trees.py's radiata and build_alpine_trees.py's arolla
# (heavy limbs in whorls, three levels, the needles in brushes at the twigs' ends). What was changed from reference
# photographs, and why, is said at each habit. EZ-Tree is MIT licensed (Copyright (c) 2024 Daniel Greenheck; the
# full notice is in build_oak.py's and build_woodtrees.py's headers). Only the algorithm and the parameters' ideas
# are taken: none of EZ-Tree's images is used.
#
# The references (iNaturalist, Norwegian observations, CC BY / CC0) are listed in game/assets/plants/CREDITS.md.
# What they show:
#   downy birch  the fjord sides' commonest tree, 10-18 m (the mountain birch above them 4-8 m): very often two to
#                four stems from one foot, leaning apart and a little crooked; white bark with dark level lenticels
#                (long lens-shaped dashes), grey-black and fissured only at the very foot; a fairly open, irregular
#                crown clothed low, of small rounded-oval, toothed, matt mid-green leaves on dark twigs that spread
#                and stand up (NOT a silver birch's hanging streamers). Up the slope: a low, gnarled, leaning tree,
#                its crown blown to one side.
#   Scots pine   15-25 m. Bark grey-brown in thick plates on the lower trunk, a distinctive orange-red and flaking
#                thin on the upper trunk and the limbs. In the forest a long clear pole with a small rounded crown on
#                its top third (a few dead snags under it); in the open, old: a stout trunk, a few heavy, crooked,
#                near-level limbs and a broad flat-topped or rounded crown, the blue-green needles in dense tufts at
#                the ends of long bare limbs, the sky and the orange wood between the plates of leaf; young: a cone
#                of whorled limbs, clothed nearly to the ground.
#   rowan        6-12 m, slender, often several pale stems from one foot; smooth grey bark, a little shiny, with
#                level lenticels; an open rounded crown of ascending branches; pinnate leaves (six or seven pairs
#                of toothed oblong leaflets and one at the end) in loose rosettes at the shoots' ends; from August
#                flat bunches of orange-red berries.
#
# The leaves and barks are our own, painted from the references with build_woodtrees.py's blade and spray planner
# and brushes in the style of build_rotorua.py's (each species an atlas in build_oak.py's layout: the bark strip at
# x 0-96, the leaf cells). The downy birch's bark is painted (Poly Haven has no birch scan), on build_woodtrees.py's
# silver birch strip. The pine's strip is in three parts, each the Poly Haven scan pine_bark (CC0): the lower
# trunk's grey-brown plates, a tawny stretch above them, the orange of the upper trunk and limbs. The rowan's is the
# scan sakura_bark (CC0: smooth, with level lenticels), greyed. Both are drawn full size close up (bark_strips.py).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_fjord_trees.py              # textures + models + check
#     python3 -I tools/plants/build_fjord_trees.py textures     # only the atlases
#     python3 -I tools/plants/build_fjord_trees.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_fjord_trees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_fjord_trees.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_fjord_trees.py previews     # the Cycles lineup and each species' weights
#     python3 -I tools/plants/build_fjord_trees.py models rowan_1 nordpine   # a model's or a species' name narrows it
#
# Output (relative to the repo root):
#     game/assets/models/{downybirch,nordpine,rowan}_{0,1,2}{,_mid,_far}.glb
#     game/assets/plants/textures/{downybirch,nordpine,rowan}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/fjord_trees_lineup.png, <species>_lods.png
#
# Conventions as build_oak.py: Y up, metres, origin at the base, one mesh / one primitive, material "plant:<atlas>",
# nothing but the trunk (or the stems) below 2.2 m (CLEAR), no card or branch below a habit's floor (2.4 m here: at
# the trail the chase camera sits low, and a tree bare to 4 m is all trunk). Fixed seeds: deterministic. Real height:
# the game must not stretch them.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_oak as bo  # noqa: E402
import build_woodtrees as bw  # noqa: E402  (blade, the spray planner's dress(), the silver birch's bark)
import build_rotorua as brt  # noqa: E402  (_tri, _noise)
import build_rotorua_trees as brtt  # noqa: E402  (_extent, _prune)
import build_alpine_trees as bat  # noqa: E402  (AlpineTree, limbs(), _tone)
from build_plants import Canvas, finish_cards, rgb  # noqa: E402
from build_utah import _mix, finish_plant, paint_bark  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
CLEAR, LOD, UP = bo.CLEAR, bo.LOD, bo.UP
SPECIES = ["downybirch", "nordpine", "rowan"]
BARK, BOUGHS, SPRAYS, TIPS, CANOPY = bo.BARK, bo.BOUGHS, bo.SPRAYS, bo.TIPS, bo.CANOPY
LEAF_CELLS = BOUGHS + SPRAYS + TIPS + [CANOPY]
LIMITS = {"": 4500, "_mid": 1200, "_far": 150}
FLOOR = 2.4  # no card or branch lower than this
# The pine's strip in three parts, each tiling up its own stretch of the tree (FjordTree.bark) and each standing for
# PINE_VPER metres up a 0.36 m trunk (a third of a whole strip's 4 m: the scan at the scale of the other trees').
PINE_ORANGE = (0, 0, 96, 340)     # the upper trunk and the limbs: orange-red, flaking thin
PINE_TAWNY = (0, 342, 96, 682)    # between them, and the thin wood
PINE_PLATE = (0, 684, 96, 1024)   # the lower trunk: thick grey-brown plates
PINE_VPER = 4.0 * 340 / 1024
SCAN = {"nordpine": "pine_bark", "rowan": "sakura_bark"}
# The pine's cells, as build_alpine_trees.py's arolla: branch ends with their needle tufts; CANOPY and TIPS[1] a
# whole bough of them, for the lighter twins' big cards.
MASS = [CANOPY, TIPS[1]]

# Leaves: in shade, in the sky's light, in the sun.
PIN = (rgb(42, 62, 40), rgb(96, 122, 76), rgb(162, 180, 120))  # Scots pine: blue-green (glaucous)
PIN_TWIG = (rgb(104, 76, 52), rgb(160, 112, 70))               # its shoots and thin limbs: tawny to orange


# ----------------------------------------------------------------------------------------------
# painting: the barks
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def bark_downybirch(cv, rng):
    """build_woodtrees.py's silver birch strip (white, black and rugged at the foot, dark thin wood), made a downy
    birch's: a duller, greyer white, without the silver birch's black diamonds standing out so, and with the long
    dark level lenticels that band a downy birch's stem (ref_downybirch_32): lens-shaped dashes with pale lips."""
    bw.bark_birch(cv, rng)
    for rect in (bw.BIRCH_WHITE, bw.BIRCH_FOOT):
        s = _sub(rect)
        cv.rgb[s] = _mix(cv.rgb[s], rgb(200, 196, 186) * np.ones(3, np.float32), 0.22 * (cv.rgb[s].mean(-1, keepdims=True) > 0.5))
    s = _sub(bw.BIRCH_WHITE)
    h, w = cv.a[s].shape
    y, x = np.mgrid[0:h, 0:w].astype(np.float32) / SS
    col, hgt, rough = cv.rgb[s].copy(), cv.hgt[s].copy(), cv.rough[s].copy()
    W = bw.BIRCH_WHITE[2] - bw.BIRCH_WHITE[0]
    for _ in range(64):
        ln, th = rng.uniform(5, 17), rng.uniform(1.1, 2.4)
        cx, cy = rng.uniform(ln + 2, W - ln - 2), rng.uniform(4, h / SS - 4)
        d = np.sqrt(((x - cx) / ln) ** 2 + ((y - cy) / th) ** 2)
        lip = np.clip(1.6 - d, 0, 1) * np.clip(d - 0.9, 0, 1) * 2.0     # a pale raised lip round it
        m = bp.smoothstep(1.05, 0.75, d) * rng.uniform(0.65, 0.95)       # the dark lens
        col = col + (rgb(226, 220, 206) - col) * (lip * 0.5)[..., None]
        col = col * (1 - m[..., None]) + rgb(58, 50, 44) * m[..., None]
        hgt = hgt + 0.5 * lip - 0.9 * m
        rough = rough * (1 - m) + 0.85 * m
    cv.rgb[s], cv.hgt[s], cv.rough[s] = np.clip(col, 0, 1), hgt, np.clip(rough, 0.3, 1.0)


def bark_nordpine(cv, rng):
    # Three stretches of the pine scan. The plates of the lower trunk: thick, grey-brown with a purplish cast in the
    # furrows (ref_scotspine_22). The orange above: thin papery flakes, orange-red to a pale tawny where newly shed
    # (ref_scotspine_10): the scan with half its relief. Between them a tawny brown.
    for rect, cols, relief, grey, want in (
            (PINE_PLATE, (rgb(46, 38, 36), rgb(108, 92, 82), rgb(150, 134, 122)), 1.0, 0.45, rgb(120, 104, 92)),
            (PINE_TAWNY, (rgb(60, 42, 32), rgb(132, 96, 70), rgb(176, 136, 100)), 0.75, 0.15, rgb(136, 100, 74)),
            (PINE_ORANGE, (rgb(92, 50, 30), rgb(172, 108, 62), rgb(214, 158, 104)), 0.5, 0.0, rgb(170, 112, 70))):
        paint_bark(cv, rng, rect, cols[0], cols[1], cols[2], 1.8, 0, 0.6, warm=rgb(150, 96, 60), plates=0.5)
        bu.scan_bark(cv, rect, SCAN["nordpine"], PINE_VPER, 2 * math.pi * 0.36, relief=relief)
        bat._tone(cv, rect, grey, want)
    s = _sub(PINE_ORANGE)  # paler where a flake has newly gone
    g = bp.smoothstep(0.5, 1.6, brt._noise(rng, PINE_ORANGE, 2.0, 3))[..., None] * 0.3
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(212, 164, 112) - cv.rgb[s]) * g, 0, 1)


def bark_rowan(cv, rng):
    # Smooth, a little shiny, silver-grey with a tan or greenish cast, banded by level lenticels, pale lichen
    # in patches (ref_rowan_34): the cherry scan (smooth, level lenticels), nearly all its red taken out.
    paint_bark(cv, rng, BARK, rgb(96, 94, 86), rgb(134, 130, 118), rgb(166, 162, 148), 4.0, 0, 0.12, warm=rgb(150, 146, 118))
    bu.scan_bark(cv, BARK, SCAN["rowan"], bo.VPER, 2 * math.pi * 0.36, relief=0.5)
    s = _sub(BARK)
    g = bp.smoothstep(0.7, 1.7, brt._noise(rng, BARK, 2.2, 2))[..., None] * 0.35  # lichen
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(176, 180, 160) - cv.rgb[s]) * g, 0, 1)
    bat._tone(cv, BARK, 0.75, rgb(130, 126, 113))
    cv.rough[s] = np.clip(cv.rough[s], 0.5, 0.85)


# ----------------------------------------------------------------------------------------------
# painting: the leaves
# ----------------------------------------------------------------------------------------------
def downy_col(rng, tier):
    """A downy birch in July: a full mid green, matt; a yellower or a darker leaf now and then."""
    return bw.bs.ba.palette(rng, False, [rgb(78, 122, 44), rgb(96, 142, 52), rgb(118, 160, 62)], [(0.07, rgb(136, 160, 64)), (0.06, rgb(58, 94, 38))]) * tier


def downy_leaf(cv, rng, p, ang, ln, tier, young, hb, au=None):
    """A downy birch's leaf: rounded-oval, widest below the middle, with a short point and a single row of coarse
    teeth, on a short stalk (a silver birch's is a long-pointed, double-toothed triangle on a long one)."""
    b = bw._stalk(cv, p, ang + rng.normal(0, 0.12), 0.2 * ln, rgb(112, 126, 58) * tier, w=0.6, hbase=hb)
    bw.blade(cv, rng, b, ang, 0.8 * ln, downy_col(rng, tier), hw=rng.uniform(0.38, 0.45), peak=0.62, full=0.72, tip=0.3, nv=int(rng.integers(5, 7)),
             shear=0.8, tooth=0.16, vein=0.05, pleat=0.02, curl=rng.normal(0, 0.05), rough=rng.uniform(0.58, 0.68), hbase=hb)


def rowan_col(rng, tier):
    return bw.bs.ba.palette(rng, False, [rgb(78, 126, 46), rgb(98, 146, 52), rgb(124, 164, 62)], [(0.05, rgb(150, 160, 62)), (0.06, rgb(52, 90, 40))]) * tier


def rowan_leaf(cv, rng, p, ang, ln, tier, young, hb, au=None):
    """A rowan's leaf: a slender stalk and midrib, six or seven pairs of narrow oblong, sharply toothed leaflets
    standing off it in two rows, a little forward, and one at its end; the lowest pairs and the last the shorter."""
    n = int(rng.choice([5, 6, 6, 7]))
    bow = rng.normal(0, 0.12)
    col = rowan_col(rng, tier)
    rib = _mix(rgb(118, 132, 60), rgb(150, 96, 62), 0.6 * (rng.random() < 0.25)) * tier
    pts = [np.asarray(p, float)]
    for k in range(1, 9):
        pts.append(pts[-1] + bu._dir(ang + bow * (k / 8 - 0.3)) * ln * 0.76 / 8)
    for a, b in zip(pts, pts[1:]):
        cv.capsule(a, b, 0.65, 0.5, rib, rib, hamp=0.5, rough=0.7, shade=0.1, hbase=hb + 0.3)
    at = lambda f: _mix(pts[int(f * 8)], pts[min(int(f * 8) + 1, 8)], f * 8 - int(f * 8)) if f < 1 else pts[-1]
    for k in range(n):
        f = 0.2 + 0.8 * k / n
        head = ang + bow * (f - 0.3)
        L = ln * 0.27 * (0.78 + 0.3 * math.sin(math.pi * min(1.0, 0.2 + 0.75 * f)))
        for sg in (-1, 1):
            if rng.random() < 0.03:
                continue  # (one lost)
            c = col * rng.uniform(0.9, 1.1)
            bw.blade(cv, rng, at(f), head + sg * rng.uniform(0.95, 1.2), L * rng.uniform(0.9, 1.08), c, hw=rng.uniform(0.17, 0.2), peak=0.8, full=0.6,
                     tip=0.2, nv=8, shear=1.0, tooth=0.2, vein=0.06, curl=sg * rng.normal(0.04, 0.04), rough=rng.uniform(0.48, 0.58), hbase=hb)
    bw.blade(cv, rng, pts[-1], ang + bow * 0.7, ln * 0.25, col, hw=0.2, peak=0.8, full=0.6, tip=0.2, nv=8, shear=1.0, tooth=0.2, vein=0.06,
             rough=0.52, hbase=hb + 0.1)


def rowan_berries(cv, rng, node, head, L, tier):
    """A flat bunch of berries at a shoot's end, as they stand in late summer: forty-odd, orange-red, on a spray of
    short stalks; the bunch nodding a little under its weight."""
    c = np.asarray(node, float) + bu._dir(head + rng.normal(0, 0.5)) * 0.1 * L + np.array([0.0, 0.08 * L])
    r = 0.04 * L
    spots = []
    for _ in range(int(rng.integers(26, 44))):
        a, d = rng.uniform(0, 2 * math.pi), 0.25 * L * math.sqrt(rng.random())
        spots.append(c + np.array([math.cos(a) * d, math.sin(a) * d * 0.75]))
    for q in spots[::3]:
        cv.capsule(node, q, 0.45, 0.4, rgb(120, 104, 60) * tier, rgb(140, 110, 60) * tier, hamp=0.3, rough=0.7, shade=0.0, hbase=1.3)
    for q in spots:
        col = _mix(rgb(206, 62, 24), rgb(232, 104, 30), rng.random()) * (0.75 + 0.25 * tier)
        cv.capsule(q, q, r, r, col * 0.8, col, hamp=1.4, rough=0.3, shade=0.25, hbase=1.6)
        cv.capsule(q + np.array([-0.3 * r, -0.3 * r]), q + np.array([-0.3 * r, -0.3 * r]), 0.3 * r, 0.3 * r, rgb(250, 190, 150), rgb(250, 190, 150),
                   hamp=0.2, rough=0.2, shade=0.0, hbase=3.0)


NOTHING = lambda *a, **k: None
# For build_woodtrees.dress(): the leaf, how the leaves stand on the shoot, the wood's colours, the extras.
SPRAY = {
    "downybirch": dict(leaf=downy_leaf, arr="alt", pitch=0.62, off=(0.6, 1.05), weep=0.0, twig=(rgb(58, 42, 38), rgb(82, 58, 48)), shoot=rgb(100, 80, 54),
                       extra=NOTHING, extra_at=0.0, young=0.0),
    "rowan": dict(leaf=rowan_leaf, arr="alt", pitch=0.34, off=(0.55, 1.15), weep=0.0, twig=(rgb(88, 82, 72), rgb(122, 112, 96)), shoot=rgb(118, 108, 70),
                  extra=rowan_berries, extra_at=0.2, young=0.0),
}


def paint_broadleaf(cv, rng, name):
    """The cells as build_woodtrees.py lays its beech's: sprays on forking twigs (the shoot tips scattered in a lumpy
    outline and joined back to the foot), a single shoot seen close in the tip cells, a whole bough small in the
    canopy cell. The birch's small leaves on long fine twigs, open, the sky through them; the rowan's leaves each a
    feather a hand and a half long, a few to a shoot."""
    sp = SPRAY[name]
    L, sep, wt, shade = {"downybirch": ((23.0, 28.0, 0.23, 12.5), 1.25, 1.0, 0.36), "rowan": ((60.0, 72.0, 0.42, 33.0), 0.62, 1.2, 0.4)}[name]
    for rect in BOUGHS:
        bw.paint_spray(cv, rng, rect, sp, L[0], L[0] * sep, w_tip=wt, lump=0.32, shade_share=shade)
    for rect in SPRAYS:
        bw.paint_spray(cv, rng, rect, sp, L[1], L[1] * sep, w_tip=wt * 1.2, lump=0.28, nholes=1, shade_share=shade)
    for rect in TIPS:
        Lt = (rect[3] - rect[1]) * L[2]
        nodes = bw.plan_shoot(rng, rect, 5, side_at=(2, 4)) if name == "downybirch" else bw.plan_shoot(rng, rect, 2, side_at=())
        bw.dress(cv, rng, nodes, sp, Lt, w_tip=2.0, shade_share=0.2)
    bw.paint_spray(cv, rng, CANOPY, sp, L[3], L[3] * sep * 0.95, w_tip=0.6, lump=0.34, shade_share=0.45)


def tuft(cv, rng, rect, p, a, ln, lit, hb, r=13.0):
    """One Scots pine shoot's end, seen from the side: a tawny shoot from p along a, its last two thirds clothed in
    short stiff needles in pairs (4-6 cm), standing well off it all round and swept a little forward: a bottle brush,
    blue-green, the needles' inner faces glaucous."""
    d = bu._dir(a)
    e = p + d * ln
    bu._twig(cv, rng, p, e, 2.6, 1.6, PIN_TWIG[0], PIN_TWIG[1], nseg=4, wig=0.04)
    n = int(ln * 2.4)
    for layer in range(2):
        for k in range(n):
            f = 0.34 + 0.66 * (k + rng.random()) / n
            q = p + d * ln * f + rng.normal(0, 0.9, 2)
            ang = a + rng.normal(0, 1.2 - 0.6 * f)
            t = q + bu._dir(ang) * r * rng.uniform(0.6, 1.2) * (0.85 + 0.25 * math.sin(math.pi * f))
            if not (bu._inside(t, rect, 3) and bu._inside(q, rect, 3)):
                continue
            c = brt._tri(PIN, lit * (0.5 if layer == 0 else 1.0) * rng.uniform(0.4, 1.3)) * rng.uniform(0.9, 1.1)
            if layer and rng.random() < 0.3:
                c = _mix(c, rgb(140, 166, 142), 0.4 * lit)
            cv.capsule(q, t, 0.8, 0.32, c * 0.8, c * 1.15, hamp=0.9, rough=0.5, shade=0.12, hbase=hb + layer)
    cv.capsule(e, e + d * 2.5, 1.5, 0.9, rgb(150, 112, 78), rgb(170, 130, 90), hamp=1.2, rough=0.7, hbase=hb + 2.2)  # (the bud)


def _clump(cv, rng, rect, c, a, R, lit, hb, r):
    """A branch end's plate of leaf: a dozen and more short tufts standing side by side on the forking shoots about
    c, all turned up to the light (up the cell) and splaying at the plate's edges: a bristly dome, flat beneath,
    those behind and below in shade."""
    n = max(7, int(2.2 * R / r))
    jobs = []
    for k in range(n):
        x = (k + rng.uniform(0.1, 0.9)) / n * 2 - 1
        y = rng.uniform(-0.25, 0.45) * (1 - 0.6 * x * x)
        jobs.append((y, x))
    jobs.sort()
    for i, (y, x) in enumerate(jobs):
        t = a * 0.35 + 0.75 * x + rng.normal(0, 0.15)
        q = c + np.array([x * R, -y * R]) - bu._dir(t) * R * 0.3
        l2 = float(np.clip(lit * (0.5 + 0.5 * i / n) * (1 - 0.25 * abs(x)) + rng.normal(0, 0.08), 0.1, 1.0))
        tuft(cv, rng, rect, q, t, R * rng.uniform(0.5, 0.8), l2, hb + 0.4 * i / n, r)


def _bough(cv, rng, rect, ranks, R, r, stem=0.22):
    """A Scots pine bough: a bare tawny branch from the cell's foot that forks and forks again, each end a rounded
    plate of tufts (R across, the needles r long), the ranks one behind and above another so that the cell is filled
    but for the sky and the wood showing between the plates (a Scots pine's crown is clouds of leaf on bare limbs,
    not a solid mass). ranks: (how many ends, how far up the cell, how wide the fan), the hindmost first."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    mid = foot + bu._dir(rng.normal(0, 0.1)) * h * stem
    bu._twig(cv, rng, foot, mid, 4.6, 3.6, PIN_TWIG[0], PIN_TWIG[1], wig=0.05)
    ends = []
    for rank, (n, reach, fan) in enumerate(ranks):
        for k in range(n):
            a = ((k / (n - 1) - 0.5) * 2 * fan if n > 1 else 0.0) + rng.normal(0, 0.09)
            d = h * reach * rng.uniform(0.85, 1.05) * (1 - 0.2 * abs(a) / max(fan, 0.3))
            d = min(d, (w * 0.5 - R * 1.15) / max(abs(math.sin(a)), 0.3))
            ends.append((rank, a, mid + bu._dir(a) * d))
    for rank, a, c in ends:
        bu._twig(cv, rng, mid, c, 3.0, 1.8, PIN_TWIG[0], PIN_TWIG[1], wig=0.09)
    for rank, a, c in ends:
        _clump(cv, rng, rect, c, a, R, 0.42 + 0.56 * rank / max(len(ranks) - 1, 1), 0.6 * rank, r)
    if rng.random() < 0.6:  # a cone: small, grey-brown, pointing back down the branch
        c = mid + rng.normal(0, 5, 2)
        cv.capsule(c, c + bu._dir(rng.uniform(2.3, 3.9)) * 9, 5.0, 3.0, rgb(96, 84, 68), rgb(132, 116, 92), hamp=2.0, rough=0.8, hbase=1.5)


def paint_nordpine(cv, rng):
    """The pine's cells: a bough's end in the big cells, a branch's in the middle ones, a single shoot and its side
    shoots seen close, and a whole bough small for the lighter twins' big cards."""
    for rect in MASS:
        h = rect[3] - rect[1]
        _bough(cv, rng, rect, [(6, 0.68, 1.1), (5, 0.48, 0.95), (3, 0.26, 0.6)], h * 0.115, h * 0.04)
    for rect in BOUGHS:
        h = rect[3] - rect[1]
        _bough(cv, rng, rect, [(5, 0.66, 1.15), (4, 0.42, 0.9), (2, 0.2, 0.4)], h * 0.15, 15.0, stem=0.18)
    for rect in SPRAYS:
        h = rect[3] - rect[1]
        _bough(cv, rng, rect, [(3, 0.6, 0.8), (2, 0.34, 0.5)], h * 0.2, 17.0, stem=0.18)
    rect = TIPS[0]
    h = rect[3] - rect[1]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    for a in (-0.75, 0.7, -0.3, 0.25, 0.0):
        tuft(cv, rng, rect, foot + bu._dir(0.0) * h * 0.1, a + rng.normal(0, 0.06), h * (0.72 - 0.25 * abs(a)), 1.0 - 0.6 * abs(a), 0.5, r=30.0)


PAINT = {"downybirch": (bark_downybirch, lambda cv, rng: paint_broadleaf(cv, rng, "downybirch"), 9901),
         "nordpine": (bark_nordpine, paint_nordpine, 9902),
         "rowan": (bark_rowan, lambda cv, rng: paint_broadleaf(cv, rng, "rowan"), 9903)}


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
    P.setdefault("floor", FLOOR)
    P.setdefault("kid_min", 1.0)
    return P


# ---- downy birch: from EZ-Tree's aspen_medium by way of build_woodtrees.py's silver birch (BIRCH: a long slender
# trunk, thirteen limbs, twigs longer than the limbs' spacing). Changed: nothing hangs (the silver birch turns the
# aspen's lifting force downward on the thin wood, so that its twigs weep; here every level is lifted a little, the
# twigs leave at 48 degrees and stand, and only a tenth of the cards hang); the stem crooked (gnarl .035 -> .08 and
# more) and leaning at the foot, growing back upright (the force on the trunk); clothed from 2.4 m, not from 4.7
# (start .36 -> about .2: a birch on an open fjord side keeps its low limbs, and at the trail the camera sits low);
# the lower limbs long and near level, the upper short and steep, unevenly (vary .3): a fairly open, irregular
# egg, broader than a silver birch's spire. The stem white to within a metre of the ground (`foot`).
def downy(seed, h, r, lo, n=14, reach=3.4, twigs=5, gnarl=0.08, lean=(0.05, 1.0), up=2.0, **kw):
    P = habit(
        seed=seed, levels=2, length=[h, reach, 1.7, 1.0], radius=[r, 0.5, 0.55, 0.55], sections=[9, 6, 3, 1], segments=[7, 4, 3, 3],
        children=[n, twigs, 3], angle=[0, 45, 48, 40], start=[0, lo, 0.25, 0.1], taper=[0.55, 0.75, 0.8, 0.8], gnarl=[gnarl, 0.2, 0.2, 0.1],
        twist=[0.0, 0.0, 0.0, 0.0], limb_ang=(74, 24), limb_len=(1.15, 0.45), force=dict(direction=(0.0, 1.0, 0.0), strength=0.0148),
        fscale=[up, 0.5, 0.35, 0.0], up_bias=[0, 0.0, 0.25, 0.0], flare=0.3, vary=0.3, leader=1.0, lean=lean, foot=1.0,
        leaves=dict(count=8, start=0.12, angle=44, size=(1.1, 1.55), tips=0.12, boughs=0.34, bent=0.0), flat=0.5, hang=0.1, mid_hang=0.0,
        card_lift=(0.35, 0.3), mid_card=0.9, far_card=1.5, far_every=2, kind="birch")
    P.update(kw)
    return P


def stem(at, seed, lean, h, r, reach, **kw):
    return dict(dict(at=at, seed=seed, lean=lean, length=[h, reach, 1.7, 1.0], radius=[r, 0.5, 0.55, 0.55]), **kw)


# ---- Scots pine: from EZ-Tree's pine_medium by way of build_rotorua_trees.py's radiata and build_alpine_trees.py's
# arolla (limbs in whorls given by hand, three levels, the needles in tufts only at the twigs' ends: leaves start
# .5, so the limbs are bare within). Changed: 13-24 m; few limbs (9-16 on the grown trees), long, crooked (gnarl
# .26), leaving near level and lifting only at their ends, the twigs turned up (up_bias): plates of leaf on bare
# limbs, the sky between them; the crown rounded or flat-topped, widest high up, not a cone (`shape`); the bark in
# three stretches up the trunk (`plate`: the share of the height in grey-brown plates; orange above and on every
# limb). The forest pine: a clear pole, the crown on its top third, a few dead snags under it. The old open-grown
# pine: a stout trunk forking low, its top long gone, heavy crooked limbs. The young pine: still a cone of whorled
# limbs, clothed from 2.4 m, its bark orange nearly to the ground.
def pine(seed, h, r, lo, n, reach, ang=(84, 38), shape=None, whorl=0, gaps=0.08, gnarl=0.02, lgnarl=0.26, lean=(0.0, 0.0), krad=1.0, broken=None, tops=(),
         lop=None, plate=0.38, dead=0.0, core=0.0, trunk=0.82, hi=0.97, lvary=(0.7, 1.2), **kw):
    shape = shape or (lambda u: 0.62 + 0.38 * math.sin(math.pi * (0.2 + 0.62 * u)))
    named = bat.limbs(seed, n, lo, hi, lambda u: _mix(ang[0], ang[1], u ** 0.9), shape, whorl=whorl, gaps=gaps, jitter=0.02, lop=lop, krad=krad,
                      vary=lvary)
    P = habit(
        seed=seed, levels=3, length=[h * trunk, reach, reach * 0.52, reach * 0.3], radius=[r, 0.34, 0.5, 0.5], sections=[11, 5, 2, 1],
        segments=[9, 5, 3, 3], children=[0, 3, 2], leader=0.5, angle=[0, 55, 52, 42], start=[0, lo, 0.42, 0.3], taper=[0.8, 0.72, 0.7, 0.8],
        gnarl=[gnarl, lgnarl, 0.24, 0.16], twist=[0.0, 0.1, 0.0, 0.0], limbs=named + list(tops),
        fscale=[-2.0, -1.2, -1.0, 0.4], up_bias=[0, 0.0, 0.45, 0.35], flare=0.35, vary=0.2, lean=lean, broken=broken, dead_below=dead, plate=plate,
        leaves=dict(count=4, start=0.5, angle=42, size=(1.2, 1.6), tips=0.08, boughs=0.7, bent=0.0), flat=0.5, hang=0.03, card_lift=(0.55, 0.25),
        core=core, mid_card=1.2, mid_second=0.7, far_tiers=3, far_pct=72, far_over=(0.1, 0.3), kid_min=0.45, kind="pine")
    P.update(kw)
    return P


# ---- rowan: from the same aspen_medium by way of the silver birch, made a rowan: 10-12 m, slender (the stems
# 8-13 cm through), the limbs ascending steeply (48 to 20 degrees) and forking little, a few long shoots to each
# (three or four twigs): an open, rounded head, clothed from 2.4 m; few, big cards (a card is a shoot's end with its
# rosette of feather leaves), most of them bent once along their length, so that none shows as a line edge on. Often
# a clump of thin stems leaning apart.
def rowan(seed, h, r, lo, n=10, reach=2.8, twigs=4, gnarl=0.06, lean=(0.04, 2.0), **kw):
    P = habit(
        seed=seed, levels=2, length=[h, reach, 1.25, 1.0], radius=[r, 0.55, 0.55, 0.55], sections=[8, 5, 3, 1], segments=[7, 4, 3, 3],
        children=[n, twigs, 3], angle=[0, 45, 46, 40], start=[0, lo, 0.3, 0.1], taper=[0.55, 0.7, 0.8, 0.8], gnarl=[gnarl, 0.16, 0.18, 0.1],
        twist=[0.0, 0.0, 0.0, 0.0], limb_ang=(72, 22), limb_len=(1.1, 0.6), force=dict(direction=(0.0, 1.0, 0.0), strength=0.0148),
        fscale=[0.8, 0.6, 0.2, 0.0], up_bias=[0, 0.0, 0.2, 0.0], flare=0.25, vary=0.25, leader=1.0, lean=lean,
        leaves=dict(count=3, start=0.25, angle=50, size=(1.3, 1.75), tips=0.1, boughs=0.3, bent=0.6), flat=0.15, hang=0.25, mid_hang=0.0,
        card_lift=(0.5, 0.3), mid_card=1.0, far_card=1.5, far_every=2, kind="rowan")
    P.update(kw)
    return P


def rstem(at, seed, lean, h, r, reach):
    return dict(at=at, seed=seed, lean=lean, length=[h, reach, 1.25, 1.0], radius=[r, 0.55, 0.55, 0.55])


HABITS = {
    # A single-stemmed downy birch of the fjord side: 16 m, the stem a little crooked, an open irregular crown from 2.5 m.
    "downybirch_0": downy(9911, 10.4, 0.16, 0.24, n=15, reach=3.3),
    # The clump: three stems from one foot, leaning apart, 13 m, their crowns one broad head (ref_downybirch_11).
    "downybirch_1": downy(9922, 8.4, 0.13, 0.3, n=9, reach=2.9, twigs=4, wide=0.8, flare=0.25, up=3.0,
                          stems=[stem((0.16, 0.02), 9922, 0.2, 8.4, 0.13, 2.9), stem((-0.12, 0.14), 9923, 0.26, 7.4, 0.11, 2.7),
                                 stem((-0.06, -0.17), 9924, 0.3, 6.4, 0.1, 2.5)]),
    # The mountain birch from higher up the slope: 8 m, gnarled, two stems leaning with the wind and bent, the
    # crown blown to one side (ref_downybirch_08, _14).
    "downybirch_2": downy(9933, 4.3, 0.12, 0.5, n=8, reach=2.1, twigs=4, wide=0.4, gnarl=0.2, up=0.6, flare=0.25, vary=0.35,
                          leaves=dict(count=7, start=0.1, angle=44, size=(0.95, 1.35), tips=0.12, boughs=0.34, bent=0.0),
                          stems=[stem((0.05, 0.0), 9933, 0.42, 4.3, 0.12, 2.1), stem((-0.14, 0.1), 9934, 0.3, 3.5, 0.085, 1.8, limb_len=(1.0, 0.5))]),
    # The forest pine: 24 m, a clear pole, the rounded crown on its top third, dead snags under it; plated to 45%.
    "nordpine_0": pine(9941, 23.4, 0.27, 0.64, 15, 2.7, dead=0.71, plate=0.45, gaps=0.05, gnarl=0.012, lean=(0.02, 0.5)),
    # The old open-grown pine: 18 m, a stout trunk, its top long broken out, heavy crooked limbs near level and two
    # turned up in the leader's place, a broad flat-topped crown (ref_scotspine_05, _33).
    "nordpine_1": pine(9952, 12.0, 0.46, 0.36, 11, 5.2, ang=(92, 50), shape=lambda u: 1.0 - 0.3 * u, lgnarl=0.34, gnarl=0.05, lean=(0.05, 2.2),
                       krad=lambda u: 1.5 - 0.4 * u, broken=0.84, trunk=1.0, hi=0.8, plate=0.42, gaps=0.0,
                       tops=[(0.74, 34.0, 80.0, 0.6, 1.9), (0.8, 26.0, 250.0, 0.7, 2.1)], far_tiers=2),
    # The young pine: 14 m, a cone of whorled limbs clothed from 2.4 m (ref_scotspine_34, _26).
    "nordpine_2": pine(9963, 13.0, 0.18, 0.19, 30, 3.0, ang=(82, 42), shape=lambda u: max(0.2, (1 - u) ** 0.75), whorl=4, lgnarl=0.16, plate=0.14, lvary=(0.85, 1.12),
                       core=0.45, gaps=0.04, far_tiers=4, far_pct=78,
                       leaves=dict(count=4, start=0.4, angle=42, size=(1.05, 1.4), tips=0.08, boughs=0.7, bent=0.0)),
    # A single-stemmed rowan: 11 m, slender, an open rounded head from 2.5 m.
    "rowan_0": rowan(9971, 5.8, 0.11, 0.4, n=9, reach=2.3),
    # The clump: four thin stems from one foot, leaning well apart, 10 m (ref_rowan_15, _26).
    "rowan_1": rowan(9982, 4.6, 0.07, 0.52, n=4, reach=1.9, twigs=3, wide=0.8, flare=0.2,
                     stems=[rstem((0.12, 0.0), 9982, 0.3, 4.8, 0.075, 1.9), rstem((-0.1, 0.1), 9983, 0.42, 4.3, 0.065, 1.8),
                            rstem((0.0, -0.14), 9984, 0.46, 4.0, 0.06, 1.7), rstem((-0.03, 0.2), 9985, 0.34, 3.5, 0.05, 1.5)]),
    # A taller tree of two stems, 12 m, the crown a broad round head.
    "rowan_2": rowan(9993, 7.2, 0.13, 0.33, n=7, reach=2.2, wide=0.85,
                     stems=[rstem((0.1, 0.0), 9993, 0.12, 7.2, 0.13, 2.2), rstem((-0.12, 0.05), 9994, 0.28, 6.0, 0.1, 2.0)]),
}

# Sizes the check holds them to: (height, crown width) ranges.
SIZE_OK = {"downybirch": ((5.5, 18.5), (3.5, 12.5)), "nordpine": ((12, 25.5), (5, 17.5)), "rowan": ((5.5, 12.5), (3, 10.5))}


class FjordTree(bat.AlpineTree):
    """AlpineTree, with what these need: the two broadleaves built as build_woodtrees.py's (at every weight); the
    downy birch's bark laid as the silver birch's, in its parts, with a shorter dark foot; the pine's in three
    stretches up the trunk, orange on the limbs."""

    def __init__(self, P, lod="full", kit=None):
        super().__init__(P, lod, kit)
        self.top = max(float(b["secs"][-1][0][1]) for b in self.sk if b["level"] == 0)

    def build_once(self):
        if self.P["kind"] != "pine":
            return bw.WoodTree.build(self)
        return super().build_once()

    def bark(self, b, pts, rad, sides, vper, v0, vs=None, e1=None, a0=0.0):
        K, P = self.K, self.P
        if K["atlas"] == "downybirch":
            saved = bw.BIRCH_VFOOT
            self.K, bw.BIRCH_VFOOT = dict(K, atlas="silverbirch"), P.get("foot", saved)
            try:
                return bw.WoodTree.bark(self, b, pts, rad, sides, vper, v0, vs=vs, e1=e1, a0=a0)
            finally:
                self.K, bw.BIRCH_VFOOT = K, saved
        if K["atlas"] != "nordpine":
            return super().bark(b, pts, rad, sides, vper, v0, vs=vs, e1=e1, a0=a0)
        pts = [np.asarray(p, float) for p in pts]
        if b["level"]:  # (a dead snag: grey)
            return bu.tube(self.mb, pts, rad, sides, PINE_PLATE if b.get("dead") else PINE_ORANGE, vper, v0=v0, vs=vs, e1=e1, a0=a0)
        # The trunk: plates below, orange above, a tawny stretch between; the tube cut at the rings nearest.
        y0 = P["plate"] * self.top
        y1 = y0 + max(1.2, 0.1 * self.top)
        pick = [PINE_PLATE if 0.5 * (p[1] + q[1]) < y0 else PINE_TAWNY if 0.5 * (p[1] + q[1]) < y1 else PINE_ORANGE for p, q in zip(pts, pts[1:])]
        i, end = 0, None
        while i < len(pick):
            j = i
            while j + 1 < len(pick) and pick[j + 1] == pick[i]:
                j += 1
            end = bu.tube(self.mb, pts[i:j + 2], rad[i:j + 2], sides, pick[i], vper, twist=0.15, ground=i == 0, v0=v0,
                          vs=vs[i:j + 2] if vs is not None else None, e1=e1, a0=a0,
                          before=pts[i - 1] if i else None, after=pts[j + 2] if j + 2 < len(pts) else None)
            e1, a0 = end
            i = j + 1
        return end


def species(name):
    return name.rsplit("_", 1)[0]


def kit(sp):
    if sp == "nordpine":
        return dict(atlas=sp, bark=PINE_PLATE, twig=PINE_TAWNY, boughs=BOUGHS, sprays=SPRAYS, tips=[TIPS[0]], canopy=CANOPY, mass=MASS, vper=PINE_VPER,
                    limits=LIMITS)
    if sp == "downybirch":
        return dict(atlas=sp, bark=bw.BIRCH_WHITE, twig=bw.BIRCH_TWIG, boughs=BOUGHS, sprays=SPRAYS, tips=TIPS, canopy=CANOPY, mass=[CANOPY],
                    vper=bw.BIRCH_VWHITE * 0.36 / 0.17, limits=LIMITS)
    return dict(atlas=sp, bark=BARK, boughs=BOUGHS, sprays=SPRAYS, tips=TIPS, canopy=CANOPY, mass=[CANOPY], vper=bo.VPER, limits=LIMITS)


def tree(name, suf=""):
    return FjordTree(HABITS[name], LOD[suf], kit(species(name)))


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
            print("%-18s height %.1f m  crown %.1f x %.1f m  below %.1f m nothing beyond %.2f m of the foot%s" % (
                name + suf, h, sx, sz, CLEAR, reach, "" if good else "   FAIL: size or clear bole"))
            ok = ok and good
    print("fjord trees checks passed" if ok else "fjord trees checks FAILED")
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
        bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.09, 0.12, 0.05, 1)  # (heath and bilberry)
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
        render_row(row, os.path.join(PREV, "fjord_trees_lineup.png"), res=(3000, 1000))
        for sp in SPECIES:
            if not names or sp in names:
                render_row(["%s_1%s" % (sp, s) for s in LOD], os.path.join(PREV, sp + "_lods.png"), res=(1800, 1100))


if __name__ == "__main__":
    main()
