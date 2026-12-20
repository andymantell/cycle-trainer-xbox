# build_canyon_trees.py - the Red rock canyon stage's two trees at their real size (the Colorado Plateau's pygmy
# woodland: Moab, Arches, Canyonlands, Capitol Reef), grown as build_savanna_trees.py grows the Savanna's and
# build_med_trees.py Tuscany's: the Utah juniper (Juniperus osteosperma: osteo_0..2, 4.3, 5.7 and 4.7 m, the third
# an old wind-twisted tree, half of it dead) and the two-needle pinyon (Pinus edulis: edulis_0..2, 4.5, 6.7 and
# 8.5 m). Three habits of each, each with two lighter twins of the same skeleton, NAME_mid and NAME_far, as the oaks
# have; drawn instanced near the trail (Scenery::treeLayer), the far twin standing in away from it and the
# impostors beyond. They are to take the place of build_utah.py's juniper_0..2 and pinyon_0..1 (3-5.7 m, their
# crowns of a few big flat cards: leafy oaks, not conifers), which stay, for an A/B.
#
# The skeletons are grown by build_oak.py's grow(), a Python port of EZ-Tree's branching model
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js), and meshed through build_woodtrees.py's WoodTree
# (several stems from one stool), build_rotorua_trees.py's RotoruaTree (the budget fit, a bough's leaf as one big
# card), build_alpine_trees.py's AlpineTree, build_fjord_trees.py's FjordTree, build_med_trees.py's MedTree (the
# olive's short ribbed, wrung bole) and build_savanna_trees.py's SavannaTree (the fork: the bole's tube runs on
# into the leader, every other limb comes out of the trunk through a flared collar, the bark laid ring by ring by
# each ring's own girth). EZ-Tree has neither tree. Both start from its oak_medium preset by way of build_oak.py's
# forked oak, build_sakura_trees.py's cherry and build_med_trees.py's olive (a short bole dividing into a few limbs
# given by hand, the leader tilted to be one of them, three levels); what was changed is said at "geometry".
# EZ-Tree is MIT licensed (Copyright (c) 2024 Daniel Greenheck; the full notice is in build_oak.py's and
# build_woodtrees.py's headers). Only the algorithm and the parameters' ideas are taken: none of EZ-Tree's images
# is used.
#
# The references (iNaturalist, observations from Utah, CC BY / CC0) are listed in game/assets/plants/CREDITS.md.
# What they show, and what was taken from each:
#   Utah juniper
#     ref_juniper_05, _36  the common tree of the flats: 3-4.5 m and as wide or wider, several stems from the
#                        ground hidden in the leaf, clothed to the ground; the outline a row of blunt upright
#                        plumes, lumpy, dense, with dark clefts between and a few grey dead twigs standing out; a
#                        dull yellow-green to olive (osteo_0; the leaf's colour; the cards standing up and out).
#     ref_juniper_09     a tree in the open: 4 m, three or four bare crooked limbs from one short foot fanning up
#                        and out, the leaf in separate dense rounded clumps at their ends, flat-topped as a whole,
#                        much wider than high (the clumps; osteo_1's limbs).
#     ref_juniper_14, _15, _40  bigger trees, 5-6.5 m: a short thick trunk forking at a metre or less into stout
#                        contorted limbs, grey; the crown rounded to lopsided, in heavy separate masses with the
#                        limbs and the sky between them, bare dead branches low down (osteo_1).
#     ref_juniper_00     the old tree of the rim: 4 m, a trunk half a metre through, leaning, wrung like a rope,
#                        its wood bared and silver, forking into a dead spike and one live limb that carries the
#                        whole crown out to one side in a few dense tufts (osteo_2).
#     ref_juniper_19, _21, _29  veterans: more dead wood than live, stout silver limbs and snags standing out of
#                        and over a low dense skirt of leaf (osteo_2's dead limbs; a snag or two on the others).
#     ref_juniper_16     the bole from 2 m: 35 cm through, straight-sided, clad in long narrow fibrous strips that
#                        run up it, silver-grey, pale tan between, shredding (the strip; the bole's ribs).
#     ref_juniper_10     the same close: strips a centimetre or two wide twisting up the stem, orange-tan in low
#                        sun, their ends lifting (the spiral: the bole's and the stout limbs' ribs turn as they
#                        rise; the strip's tan).
#     ref_juniper_01     from inside: limbs as thick as a thigh, twisted, grey, the leaf in fans at the twigs' ends.
#     ref_juniper_06, _31, _35  the leaf: scale leaves on stout cord-like branchlets that fork and fork in
#                        dense rounded tufts, a dull yellowish olive green, grey twigs within; the berries 6-8 mm,
#                        pale blue-white with bloom, scattered (the cells: tufts of forking cords; a few berries).
#   two-needle pinyon
#     ref_pinyon_34      the common tree: 4.5 m, clothed to the ground, a broad rounded cone as wide as high, its
#                        surface all upturned bottle-brush shoots, a full mid green, the trunk hidden (edulis_0).
#     ref_pinyon_15      a young one: a true cone with a leader, limbs in whorls sweeping out and up at the ends.
#     ref_pinyon_08, _24 trees of a slope, 5-7 m: a short stout trunk, leaning, forking low into a few heavy limbs
#                        that spread nearly level; the crown broad, rounded, flat-bottomed, wider than high, dense
#                        and dark, the limbs showing under it (edulis_1).
#     ref_pinyon_03      an old tree on a trail, 9 m: a trunk 35 cm through, crooked, dark, clear for 2 m, heavy
#                        limbs leaving at all heights, the crown irregular, in big separate rounded masses, open
#                        within (edulis_2).
#     ref_pinyon_21, _37 old trees from below: the crown thin and tufted on long bare dark limbs, a dead limb.
#     ref_pinyon_39      a low tree on slickrock: grey bare limbs zig-zag under tufts of needles at their ends.
#     ref_pinyon_32, _22 the bark: dark grey-brown, red-brown within, in small irregular scaly plates between
#                        furrows; the limbs dark and rough to quite thin wood (the strip).
#     ref_pinyon_02, _09, _18, _29  the leaf: needles in pairs, 3-5 cm, stout, curved, a full green with a
#                        greyish cast, standing forward all round the last 10-15 cm of pale grey twigs: every shoot
#                        a short bottle-brush, the sky between them (the cells: brushes, not round heads).
#
# The cards and barks are our own, painted from the references. An atlas each ("osteo", "edulis") in build_oak.py's
# layout: the bark strip at x 0-96 (the juniper's the Poly Haven scan chinese_cedar_bark, fibrous and stringy,
# greyed to silver-tan; the pinyon's pine_bark, scaly, darkened to grey-brown; both CC0), two branch ends, three
# sprays, a shoot seen close, and two cells of a whole bough small for the lighter twins' big cards. The juniper's
# are plumes: a branch's end as it stands in the crown's face, a blunt rounded flame of sprays' ends over a dark
# heart (build_med_trees.py's cypress plume in a juniper's colours and proportions), with grey twigs and a few
# berries; the pinyon's are crooked branches whose every shoot ends in a short bottle-brush of needles
# (build_dunes_trees.py's branch ends with a brush for the black pine's round head).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_canyon_trees.py              # textures + models + check
#     python3 -I tools/plants/build_canyon_trees.py textures     # only the atlases
#     python3 -I tools/plants/build_canyon_trees.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_canyon_trees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_canyon_trees.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_canyon_trees.py previews     # the Cycles lineup (with the old models) and each species' weights
#     python3 -I tools/plants/build_canyon_trees.py forks OUT.png  # each trunk and fork from eye height, 5 m off
#     python3 -I tools/plants/build_canyon_trees.py models osteo_1 edulis   # a model's or a species' name narrows it
#
# Output (relative to the repo root):
#     game/assets/models/{osteo,edulis}_{0,1,2}{,_mid,_far}.glb
#     game/assets/plants/textures/{osteo,edulis}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/canyon_trees_lineup.png, <species>_lods.png
#
# Conventions as build_oak.py: Y up, metres, origin at the base, one mesh / one primitive, material "plant:<atlas>".
# Fixed seeds: deterministic. Real height: the game must not stretch them. These are not cleared for the trail as
# the woods' trees are: a juniper and a young pinyon are clothed to within 0.3 m of the ground (FLOOR) and are as
# wide as they are high: they stand back from the trail by their crown's radius. Triangles as the oaks': 4500 /
# 1200 / 150.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_oak as bo  # noqa: E402
import build_woodtrees as bw  # noqa: E402  (WoodTree's build, tube_fluted())
import build_rotorua as brt  # noqa: E402  (_tri, _noise)
import build_rotorua_trees as brtt  # noqa: E402  (_extent, _prune)
import build_alpine_trees as bat  # noqa: E402  (_tone)
import build_fjord_trees as bft  # noqa: E402  (habit(), FjordTree's skeleton)
import build_dunes_trees as bdt  # noqa: E402  (a branch's end: _heads)
import build_med_trees as bmt  # noqa: E402  (olive_flute)
import build_savanna_trees as bst  # noqa: E402  (SavannaTree: the fork)
from build_plants import Canvas, finish_cards, rgb  # noqa: E402
from build_utah import _mix, finish_plant, paint_bark  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
LOD, UP = bo.LOD, bo.UP
SPECIES = ["osteo", "edulis"]
BARK, BOUGHS, SPRAYS, TIPS, CANOPY = bo.BARK, bo.BOUGHS, bo.SPRAYS, bo.TIPS, bo.CANOPY
MASS = [CANOPY, TIPS[1]]  # a whole bough small, for the lighter twins' big cards and the crown's heart
LEAF_CELLS = BOUGHS + SPRAYS + TIPS + [CANOPY]
LIMITS = {"": 4500, "_mid": 1200, "_far": 150}
SCAN = {"osteo": "chinese_cedar_bark", "edulis": "pine_bark"}
FLOOR = 0.3  # no card or branch lower than this

# The juniper's leaf: in shade, in the sky's light, in the sun: a dull yellowish olive; the cords' ends yellower.
JUN = (rgb(28, 34, 17), rgb(90, 98, 47), rgb(160, 162, 84))
JUN_NEW = (rgb(46, 52, 23), rgb(116, 120, 54), rgb(184, 182, 98))
JUN_TWIG = (rgb(78, 68, 58), rgb(146, 138, 124))   # grey shreddy wood, silver where it is dead
BERRY = (rgb(120, 134, 150), rgb(196, 206, 214))
# The pinyon's needles: a full green with a greyish cast; its shoots pale grey-brown.
PIN = (rgb(16, 26, 14), rgb(54, 74, 37), rgb(114, 134, 70))
PIN_TWIG = (rgb(66, 56, 48), rgb(124, 112, 96))
PIN_BUD = (rgb(132, 106, 76), rgb(176, 148, 108))


# ----------------------------------------------------------------------------------------------
# painting: the barks
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def bark_osteo(cv, rng):
    # Long narrow fibrous strips running up the stem, silver-grey where they have weathered, pale orange-tan
    # between and beneath (ref_juniper_16, _10): the Chinese cedar scan (stringy, in long shreds), most of its
    # red-brown taken out, the strips' faces silvered, the furrows left tan.
    paint_bark(cv, rng, BARK, rgb(74, 60, 46), rgb(142, 128, 108), rgb(186, 178, 164), 7.0, 0, 0.45, warm=rgb(164, 128, 90))
    bu.scan_bark(cv, BARK, SCAN["osteo"], bo.VPER, 2 * math.pi * 0.36)
    bat._tone(cv, BARK, 0.55, rgb(140, 126, 108))
    s = _sub(BARK)
    g = (bp.smoothstep(-0.3, 1.1, brt._noise(rng, BARK, 2.0, 2, sy=0.25)) * bp.smoothstep(-0.1, 0.9, cv.hgt[s]))[..., None] * 0.5
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(172, 168, 158) - cv.rgb[s]) * g, 0, 1)
    bat._tone(cv, BARK, 0.0, rgb(140, 128, 112))


def bark_edulis(cv, rng):
    # Dark grey-brown, in small irregular scaly plates between furrows, red-brown within (ref_pinyon_32, _22): the
    # pine scan, darkened and greyed, its plates' faces weathered grey.
    paint_bark(cv, rng, BARK, rgb(34, 26, 22), rgb(86, 68, 56), rgb(128, 112, 98), 1.8, 0, 0.8, warm=rgb(118, 78, 54), plates=0.6)
    bu.scan_bark(cv, BARK, SCAN["edulis"], bo.VPER, 2 * math.pi * 0.36)
    s = _sub(BARK)
    g = (bp.smoothstep(0.0, 1.4, brt._noise(rng, BARK, 2.0, 2)) * bp.smoothstep(0.0, 0.9, cv.hgt[s]))[..., None] * 0.4
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(120, 114, 108) - cv.rgb[s]) * g, 0, 1)
    bat._tone(cv, BARK, 0.35, rgb(84, 70, 60))


# ----------------------------------------------------------------------------------------------
# painting: the leaf
# ----------------------------------------------------------------------------------------------
def jtuft(cv, rng, rect, c, a, R, lit, hb, n=None, fine=1.0, bud=True):
    """One tuft of juniper about c, heading along a (build_dunes_trees.py's pom()'s place): stout cords of scale
    leaves that leave a grey twig at its foot and fork twice or three times, forward and to either side, their
    ends blunt: a dense rounded fan. Three coats: in shade, the body, a few in the light; the cords that stand up
    the cell the lighter, their ends yellower."""
    d = bu._dir(a)
    foot = c - d * R * 0.55
    if bu._inside(foot, rect, 3):
        bu._twig(cv, rng, foot - d * R * 0.2, c - d * R * 0.1, 2.6 * fine, 1.6 * fine, JUN_TWIG[0], JUN_TWIG[1], nseg=2, wig=0.04)
    n = n or max(6, int(R * 0.5))
    w = max(1.15 * fine, 0.7)
    for _ in range(3):  # (the shade within the tuft: no sky through its middle)
        q = c + rng.normal(0, 0.16 * R, 2)
        if bu._inside(q, rect, 0.4 * R + 3):
            col = JUN[0] * rng.uniform(0.7, 0.95)
            cv.capsule(q, q + d * R * 0.25, 0.36 * R, 0.3 * R, col, col * 1.1, hamp=0.5, rough=0.7, shade=0.1, hbase=hb - 0.3)

    def cord(p, ang, ln, depth, tone, layer):
        q = p + bu._dir(ang) * ln
        if not (bu._inside(q, rect, 3) and bu._inside(p, rect, 3)):
            return
        sky = 0.62 + 0.38 * float(-bu._dir(ang)[1])
        col = brt._tri(JUN, tone * sky * rng.uniform(0.7, 1.2)) * rng.uniform(0.92, 1.08)
        end = brt._tri(JUN_NEW, tone * sky * rng.uniform(0.9, 1.3))
        cv.capsule(p, q, w * (1.15 - 0.15 * depth), w * 0.85, col * 0.85, end if depth else col, hamp=0.9, rough=0.62, shade=0.16, hbase=hb + layer + 0.1 * depth)
        if depth < 2:
            sg = 1 if rng.random() < 0.5 else -1
            for f in (0.35, 0.62, 0.86) if depth == 0 else (0.5, 0.85):
                sg = -sg
                cord(p + (q - p) * (f + rng.uniform(-0.08, 0.08)), ang + sg * rng.uniform(0.4, 0.8), ln * (1.08 - f) * rng.uniform(0.42, 0.62), depth + 1, tone, layer)
            cord(q, ang + rng.normal(0, 0.2), ln * rng.uniform(0.2, 0.32), depth + 1, tone * 1.05, layer)

    for layer, share, k_lit in ((0, 0.8, 0.26), (1, 1.0, 0.7), (2, 0.3, 1.08)):
        for _ in range(max(2, int(n * share))):
            cord(foot + rng.normal(0, 0.14 * R, 2), a + rng.normal(0, 0.8), R * rng.uniform(0.75, 1.3), 0, lit * k_lit, layer)


def berries(cv, rng, rect, n, r):
    """A juniper's berries, scattered over a cell's leaf in twos and threes: pale blue-white with bloom."""
    x0, y0, x1, y1 = rect
    done = 0
    for _ in range(n * 40):
        if done >= n:
            break
        q = np.array([rng.uniform(x0 + 8, x1 - 8), rng.uniform(y0 + 8, y1 - 8)])
        if cv.a[int(q[1] * SS), int(q[0] * SS)] < 0.5:
            continue
        for _ in range(int(rng.integers(1, 4))):
            p = q + rng.normal(0, 1.6 * r, 2)
            if bu._inside(p, rect, r + 3):
                k = rng.uniform(0.8, 1.05)
                cv.capsule(p, p + np.array([0.3 * r, -0.3 * r]), r, r * 0.6, BERRY[0] * k, BERRY[1] * k, hamp=1.6, rough=0.75, shade=0.3, hbase=4.0)
        done += 1


def brush(cv, rng, rect, c, a, R, lit, hb, n=None, fine=1.0, bud=True):
    """One pinyon shoot about c, heading along a (pom()'s place): the last 10-15 cm of a stout pale twig and its
    needles: short (R), stout, in pairs, standing forward all round it at 25-60 degrees, those at its end closing
    over the bud: a bottle-brush twice as long as it is wide, not a round head. Three coats as pom()'s."""
    d = bu._dir(a)
    p, e = c - d * R * 0.9, c + d * R * 0.45
    if bu._inside(p, rect, 3) and bu._inside(e, rect, 3):
        bu._twig(cv, rng, p, e, 2.8 * fine, 2.0 * fine, PIN_TWIG[0], PIN_TWIG[1], nseg=3, wig=0.03)
    n = n or int(R * 6.0)
    w = max(1.0 * fine, 0.55)
    q = c - d * R * 0.2
    if bu._inside(q, rect, 0.5 * R + 3):  # (the shade within the brush)
        col = PIN[0] * rng.uniform(0.7, 0.95)
        cv.capsule(q - d * R * 0.4, q + d * R * 0.4, 0.34 * R, 0.3 * R, col, col * 1.1, hamp=0.5, rough=0.7, shade=0.1, hbase=hb - 0.3)
    for layer, share, k_lit in ((0, 0.9, 0.28), (1, 1.0, 0.7), (2, 0.25, 1.1)):
        for _ in range(int(n * share)):
            f = rng.random()
            q = p + (e - p) * f + rng.normal(0, 0.04 * R, 2)
            sg = 1 if rng.random() < 0.5 else -1
            ang = a + sg * abs(rng.normal(0.8, 0.36)) * (1 - 0.6 * f ** 2)
            dn = bu._dir(ang)
            t = q + dn * R * rng.uniform(0.7, 1.2) * (1.0 - 0.15 * f)
            if not (bu._inside(t, rect, 3) and bu._inside(q, rect, 3)):
                continue
            sky = 0.6 + 0.4 * float(-dn[1])
            col = brt._tri(PIN, lit * k_lit * sky * rng.uniform(0.55, 1.25)) * rng.uniform(0.9, 1.1)
            cv.capsule(q, t, w, 0.45 * w, col * 0.8, col * 1.15, hamp=0.9, rough=0.55, shade=0.12, hbase=hb + layer)
            if rng.random() < 0.6:  # (its pair, from the same sheath)
                t2 = q + bu._dir(ang + rng.normal(0, 0.1)) * float(np.linalg.norm(t - q)) * rng.uniform(0.9, 1.0)
                if bu._inside(t2, rect, 3):
                    cv.capsule(q, t2, w, 0.45 * w, col * 0.75, col * 1.1, hamp=0.9, rough=0.55, shade=0.12, hbase=hb + layer)
    if bud and R > 12:
        cv.capsule(e, e + d * R * 0.16, 1.4, 0.8, PIN_BUD[0], PIN_BUD[1], hamp=1.2, rough=0.6, hbase=hb + 2.4)


def _ends(cv, rng, name, rect, n, R, **kw):
    """build_dunes_trees.py's _heads() (a crooked branch from the cell's foot, forking and forking again, a head at
    every shoot's end, no two cells alike) with this tree's shoot for its head and this tree's wood."""
    saved = bdt.pom, bdt.COR_TWIG
    bdt.pom, bdt.COR_TWIG = (jtuft, JUN_TWIG) if name == "osteo" else (brush, PIN_TWIG)
    try:
        bdt._heads(cv, rng, rect, n, R, cone=0.0, **kw)
    finally:
        bdt.pom, bdt.COR_TWIG = saved


def plume(cv, rng, rect, n, R, fat=0.4, blunt=0.6, lean=0.0, twigs=1):
    """One plume of juniper filling `rect`: a branch's end as it stands in the crown's face, a blunt rounded flame
    of sprays' ends, all standing up and a little out, over a dark heart (build_med_trees.py's cyp_mass(), the
    cypress's plume, with a juniper's colours: both are scale-leaved cypresses, the juniper's cords the stouter, its
    plume the shorter and blunter), on a grey twig, a dead twig or two standing out of it."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    ph = rng.uniform(0, 2 * math.pi, 2)
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    bu._twig(cv, rng, foot, foot + np.array([lean * 0.1 * w, -0.2 * h]), 3.6, 2.6, JUN_TWIG[0], JUN_TWIG[1], nseg=3, wig=0.05)

    def half(v):
        body = fat * (min(1.0, (v + 0.02) / 0.3) ** 0.7) * (1 - bp.smoothstep(blunt, 1.0, v) ** 1.6) * (1 + 0.16 * math.sin(8 * v + ph[0]) + 0.1 * math.sin(19 * v + ph[1]))
        return max(0.0, body) if v > 0.1 else 0.0
    saved = bmt.CYP, bmt.CYP_NEW
    bmt.CYP, bmt.CYP_NEW = (JUN[0] * 1.25, JUN[1], JUN[2]), JUN_NEW
    try:
        bmt.cyp_mass(cv, rng, rect, half, n, R=R, clefts=1 if n > 500 else 0, heart=0.34)
    finally:
        bmt.CYP, bmt.CYP_NEW = saved
    for _ in range(twigs):  # (a dead twig standing out: silver)
        v = rng.uniform(0.25, 0.7)
        sg = 1 if rng.random() < 0.5 else -1
        a = np.array([foot[0] + sg * half(v) * w * 0.3, rect[3] - 2 - v * (h - 4)])
        e = a + bu._dir(sg * rng.uniform(0.5, 1.1)) * min(0.3 * w, 0.2 * h) * rng.uniform(0.7, 1.2)
        if bu._inside(e, rect, 4):
            bu._twig(cv, rng, a, e, 1.9, 1.0, JUN_TWIG[1] * 0.85, JUN_TWIG[1], nseg=3, wig=0.08)


def plumes(cv, rng, rect, count, n, R, wide=0.52, dome=0.22, lift=0.0, **kw):
    """`count` plumes side by side in a cell, overlapping, no two as high, the ones behind painted first."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    pw = w * wide if count > 1 else w
    order = sorted(range(count), key=lambda k: abs(k - (count - 1) / 2), reverse=True)
    for k in order:
        u = 0.5 if count == 1 else k / (count - 1)
        cx = x0 + pw / 2 + (w - pw) * u + (rng.normal(0, 0.02 * w) if count > 1 else 0.0)
        cx = float(np.clip(cx, x0 + pw / 2, x1 - pw / 2))
        drop = h * (rng.uniform(0.0, 0.08) + dome * abs(u - 0.5) * (count > 1) + (rng.uniform(0.0, 0.14) if count > 1 else 0.0))
        up = int(h * lift * abs(u - 0.5) * 2)  # (a dome's outer plumes stand higher off the cell's foot: it is round beneath too)
        plume(cv, rng, (int(cx - pw / 2), int(y0 + drop), int(cx + pw / 2), y1 - up), n, R, lean=2 * (u - 0.5), **kw)


def paint_osteo(cv, rng):
    """The juniper's cells: a branch's end of three plumes (the cards 0.6-0.9 m high: a plume a hand's breadth
    over 0.3 m wide, a spray's end 4-5 cm); one plume, each its own shape (0.5-0.7 m); a spray seen close, with its
    berries; a whole bough small, a dome of plumes, for the lighter twins' big cards."""
    for rect in MASS:
        plumes(cv, rng, rect, 5, 300, 9.0, wide=0.4, fat=0.44, blunt=0.5, twigs=0, dome=0.5, lift=0.3)
        plume(cv, rng, (rect[0] + 40, rect[1] + 70, rect[2] - 40, rect[3]), 520, 9.0, fat=0.46, blunt=0.5, twigs=2)
    for rect in BOUGHS:
        plumes(cv, rng, rect, 3, 520, 17.0, fat=0.42)
        berries(cv, rng, rect, 5, 1.6)
    for k, rect in enumerate(SPRAYS):
        plume(cv, rng, rect, 760, 19.0, fat=(0.4, 0.44, 0.36)[k], blunt=(0.6, 0.5, 0.66)[k], twigs=2)
        if k == 1:
            berries(cv, rng, rect, 7, 1.8)
    _ends(cv, rng, "osteo", TIPS[0], 7, 42.0, lobes=2, sep=1.15, holes=0, stem=0.08, fine=1.3)
    berries(cv, rng, TIPS[0], 6, 2.6)


def paint_edulis(cv, rng):
    """The pinyon's cells: a needle is 4 cm: 15, 17, 26 and 5.5 px; a shoot's brush twice that across and four
    times as long."""
    for rect in MASS:
        _ends(cv, rng, "edulis", rect, 330, 7.5, lobes=8, sep=1.05, holes=1, stem=0.06, fine=0.7)
    for rect in BOUGHS:
        _ends(cv, rng, "edulis", rect, 95, 16.0, lobes=5, sep=1.12, holes=1, stem=0.07)
    for rect in SPRAYS:
        _ends(cv, rng, "edulis", rect, 44, 18.0, lobes=3, sep=1.12, holes=0, stem=0.07)
    _ends(cv, rng, "edulis", TIPS[0], 9, 30.0, lobes=2, sep=1.5, holes=0, stem=0.08, fine=1.2)


PAINT = {"osteo": (bark_osteo, paint_osteo, 11301), "edulis": (bark_edulis, paint_edulis, 11402)}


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
# Both trees: EZ-Tree's oak_medium by way of build_oak.py's forked oak, build_sakura_trees.py's cherry and
# build_med_trees.py's olive (a short bole dividing into a few limbs given by hand, the leader tilted to be one of
# them, three levels: limbs, boughs, twigs; the grown crown then drawn to its size, `crown`). What is changed, from
# the reference photographs:
#
# Utah juniper. The bole 0.5-1.3 m, as thick as an olive's (0.1-0.3 m in radius under a tree of 4-6 m), ribbed
# and wrung (`flute`, `spiral`: the ribs turn 1.3-2 radians a metre, an olive's 0.9: ref_juniper_10), and so are
# its stout limbs (`limb_flute`: ours; an olive's limbs are round), which are crooked (gnarl .24 -> .3, .36 on the
# old tree) and leave at any angle from 34 to 78 degrees; four or five of them, bare for their first third or
# half. Five or six boughs to a limb and four twigs to a bough, short (the twigs a fifth of the limb's length),
# turned up (up_bias .5): the leaf is in dense rounded clumps at the limbs' ends. The leaf is not laid as an oak's
# (a first version's cards, held out flat along their twigs, stood as the lobed leaves of a broadleaf): at every
# leaf spot a card stands up and a little out of the crown, its face any way round (CanyonTree.stand(); `stand`:
# how far it follows its twig, stands plumb, leans out), 0.5-0.7 m, a plume; three in ten a branch's end of three
# plumes, and a crossed pair of those at each twig's end: the crown's face is blunt upright plumes one behind
# another, as in ref_juniper_05. `dead`: these limbs (counted as grow() makes them: a stem's leader is its first)
# carry no leaf: half their twigs and a third of their boughs are gone, the rest bare; the bark strip on them is
# the same silver-grey. `stems`: several from one foot (build_woodtrees.py).
#
# Pinyon. A bole of 0.9-2.3 m, round (flute .05), hardly wrung, less swollen at the foot, forking into five or six
# limbs: the low ones leave at 76-84 degrees and are the longest (they spread near level and turn up at their
# ends: the force on the limbs lifts them, -2), the upper ones steep, and the leader goes on up nearly plumb
# (tilt 6-16 degrees): a broad rounded cone or dome, flat-bottomed. Boughs from a quarter of the way along a
# limb, six to a limb, four twigs each: denser within than the juniper (a pinyon keeps its needles for years along
# the branch). Its cards follow their twigs more than they stand (stand .8, .7): the shoots sweep out and up.
# The old tree: taller, the bole clear for 2 m, the limbs longer and more crooked, one dead.
#
# The lighter twins (CanyonTree.mass()): each bough's leaf (mid) or each limb's and then each bough's (far) as a
# crossed pair of upright cards of the dense cell, as wide and as high as that leaf stands: the same clumps where
# the full tree has them; the mid twin has the full tree's own plumes over them while its budget lasts. (A first
# version laid one big card along each bough, as build_rotorua_trees.py's pines do: stretched and level, they
# stood as plates.) The far twin keeps its limbs as three-sided tubes, the dead ones first.
# `limbs`: (place up the bole, angle, azimuth, length x, radius x).
def osteo(seed, h, width, bole, r, reach, limbs, tilt=(28, 0), lean=(0.0, 0.0), **kw):
    P = bft.habit(
        seed=seed, levels=3, length=[bole, reach, reach * 0.42, reach * 0.2], radius=[r, 0.66, 0.56, 0.5], sections=[4, 7, 3, 1], segments=[12, 7, 3, 3],
        children=[len(limbs), 6, 4], angle=[0, 50, 54, 48], start=[0, 0.5, 0.34, 0.1], taper=[0.2, 0.74, 0.65, 0.8], gnarl=[0.12, 0.3, 0.3, 0.2],
        twist=[0.3, 0.2, 0.0, 0.0], limbs=limbs, leader=1.0, leader_tilt=tilt, fscale=[-1.0, -1.2, -0.6, 0.0], up_bias=[0, 0.0, 0.5, 0.4],
        flare=0.45, vary=0.3, lean=lean, floor=FLOOR, flute=0.2, spiral=1.6, limb_flute=0.16,
        leaves=dict(count=5, start=0.1, angle=50, size=(0.5, 0.72), tips=0.05, boughs=0.3), stand=(0.35, 1.0, 0.35), seat=0.3, mass_v0=0.08, crown=(width, h), tiers="tree", kind="olive")
    P.update(kw)
    return P


def jstem(at, seed, lean, bole, r, reach, limbs, tilt, **kw):
    """One stem of a juniper of several (build_woodtrees.py's `stems`)."""
    return dict(dict(at=at, seed=seed, lean=lean, length=[bole, reach, reach * 0.42, reach * 0.2], radius=[r, 0.66, 0.56, 0.5], limbs=limbs,
                     children=[len(limbs), 6, 4], leader_tilt=tilt), **kw)


def edulis(seed, h, width, bole, r, reach, limbs, tilt=(10, 0), lean=(0.0, 0.0), **kw):
    P = bft.habit(
        seed=seed, levels=3, length=[bole, reach, reach * 0.4, reach * 0.2], radius=[r, 0.7, 0.5, 0.5], sections=[4, 7, 3, 1], segments=[10, 6, 3, 3],
        children=[len(limbs), 6, 4], angle=[0, 55, 56, 48], start=[0, 0.4, 0.26, 0.1], taper=[0.2, 0.76, 0.65, 0.8], gnarl=[0.06, 0.2, 0.26, 0.2],
        twist=[0.1, 0.1, 0.0, 0.0], limbs=limbs, leader=1.0, leader_tilt=tilt, fscale=[-1.5, -2.0, -0.8, 0.0], up_bias=[0, 0.0, 0.4, 0.4],
        flare=0.3, vary=0.25, lean=lean, floor=FLOOR, flute=0.05, spiral=0.3, limb_flute=0.0,
        leaves=dict(count=5, start=0.1, angle=48, size=(0.5, 0.75), tips=0.05, boughs=0.4), stand=(0.8, 0.7, 0.35), seat=0.25, mass_v0=0.17, crown=(width, h), tiers="tree", kind="olive")
    P.update(kw)
    return P


HABITS = {
    # The common juniper of the flats (ref_juniper_05, _36): 4.3 m and 4.8 m across, four stems from one foot leaning
    # apart, clothed to the ground, the top a row of blunt plumes; one dead limb standing out.
    "osteo_0": osteo(11311, 4.2, 5.4, 0.6, 0.12, 1.9, [], flare=0.3, dead=[6],
                     stems=[jstem((0.16, 0.0), 11311, 0.2, 0.7, 0.12, 1.9, [(0.5, 62, 20, 0.85, 0.85), (0.92, 36, 250, 1.0, 1.0)], (22, 120)),
                            jstem((-0.1, 0.14), 11312, 0.3, 0.5, 0.11, 1.8, [(0.6, 66, 110, 0.9, 0.85), (0.94, 34, 330, 1.0, 1.0)], (24, 220)),
                            jstem((-0.12, -0.12), 11313, 0.34, 0.6, 0.1, 1.7, [(0.6, 70, 230, 0.9, 0.9), (0.95, 36, 80, 0.95, 1.0)], (26, 320)),
                            jstem((0.08, -0.18), 11314, 0.42, 0.45, 0.09, 1.5, [(0.9, 40, 300, 1.0, 1.0)], (24, 30))]),
    # A big open-grown tree (ref_juniper_14, _15, _09): 5.7 m and 6.8 m across, a short thick trunk forking at
    # 0.9 m into five stout contorted limbs; the crown rounded, lopsided, in heavy separate masses, a low limb dead.
    "osteo_1": osteo(11322, 5.7, 7.0, 0.95, 0.24, 2.7, [(0.5, 78, 200, 0.75, 0.6), (0.68, 60, 80, 1.0, 0.8), (0.8, 52, 320, 1.0, 0.85), (0.9, 44, 150, 0.95, 0.9),
                                                       (0.97, 34, 250, 0.9, 0.95)],
                     tilt=(24, 20), lean=(0.1, 0.8), dead=[1], spiral=1.3, start=[0, 0.5, 0.46, 0.1], children=[5, 5, 4]),
    # The old tree of the rim (ref_juniper_00, _19, _21): 4.7 m, a trunk 0.6 m through, leaning and wrung
    # like a rope; its leader and two limbs dead and silver, the live crown carried out to one side on two limbs.
    "osteo_2": osteo(11333, 4.4, 4.2, 1.3, 0.3, 2.4, [(0.55, 74, 170, 0.7, 0.55), (0.75, 58, 20, 1.0, 0.8), (0.9, 50, 300, 0.75, 0.7), (0.97, 44, 60, 1.0, 0.9)],
                     tilt=(26, 200), lean=(0.24, 3.4), dead=[0, 1, 3], gnarl=[0.2, 0.36, 0.3, 0.2], flute=0.22, spiral=2.0, limb_flute=0.2, flare=0.4,
                     fscale=[1.0, -1.2, -0.6, 0.0], twist=[0.5, 0.3, 0.0, 0.0]),
    # The common pinyon (ref_pinyon_34, _15): 4.5 m and 4.7 m across, clothed nearly to the ground, a broad rounded cone.
    "edulis_0": edulis(11411, 4.5, 4.8, 0.9, 0.11, 1.7, [(0.34, 84, 200, 1.05, 0.7), (0.46, 80, 60, 1.0, 0.7), (0.58, 76, 310, 1.0, 0.7), (0.7, 70, 130, 0.9, 0.7),
                                                        (0.82, 62, 250, 0.8, 0.7), (0.94, 50, 20, 0.7, 0.7)],
                       tilt=(6, 100), lean=(0.04, 1.0), leader=1.35, fscale=[-1.5, -0.8, -0.8, 0.0]),
    # A tree of a slope (ref_pinyon_08, _24): 6.7 m and 7.6 m across, a short stout trunk leaning, forked at 1.3 m
    # into heavy limbs that spread nearly level; a broad, dense, flat-bottomed dome.
    "edulis_1": edulis(11422, 6.6, 7.2, 1.3, 0.2, 3.0, [(0.5, 82, 190, 1.0, 0.7), (0.66, 76, 40, 1.0, 0.75), (0.8, 68, 290, 1.0, 0.8), (0.9, 56, 110, 0.9, 0.85),
                                                       (0.97, 40, 230, 0.85, 0.9)],
                       tilt=(16, 340), lean=(0.16, 2.2), gnarl=[0.08, 0.24, 0.26, 0.2]),
    # An old tree (ref_pinyon_03, _21): 8.5 m and 7.5 m across, a crooked dark trunk 0.6 m through and clear for
    # 2 m, heavy limbs at all heights, the crown irregular, in big separate masses; one low limb dead.
    "edulis_2": edulis(11433, 8.5, 7.4, 2.3, 0.28, 3.3, [(0.6, 80, 140, 0.8, 0.5), (0.72, 72, 300, 1.0, 0.65), (0.82, 64, 60, 0.95, 0.7), (0.9, 54, 200, 0.9, 0.75),
                                                        (0.97, 40, 350, 0.8, 0.8)],
                       tilt=(8, 80), lean=(0.07, 5.0), leader=1.1, gnarl=[0.09, 0.24, 0.28, 0.2], dead=[1], flare=0.4, flute=0.08,
                       leaves=dict(count=5, start=0.1, angle=48, size=(0.55, 0.8), tips=0.05, boughs=0.4)),
}

# Sizes the check holds them to: (height, crown width) ranges.
SIZE_OK = {"osteo": ((3.0, 6.5), (3.0, 7.5)), "edulis": ((4.0, 9.0), (3.5, 8.5))}


class CanyonTree(bst.SavannaTree):
    """SavannaTree for its fork (bole(), limb(): the collars, the leader grown on, the bark by each ring's girth)
    on MedTree's ribbed bole, without the thorn trees' flat layers: the crown is drawn to its size as an olive's is,
    some limbs are dead, the stout limbs are ribbed and wrung as the bole is, and the leaf is a conifer's: the
    cards stand as plumes at the leaf spots (stand()), the lighter twins' are whole clumps (mass())."""

    def __init__(self, P, lod="full", kit=None):
        super().__init__(P, lod, kit)
        heart = self.heart  # (build_oak.py's shading normals: out from the crown's middle and up)
        self.cn = lambda p: bo.unit(bo.unit(np.asarray(p, float) - heart) * 0.8 + UP * 0.5)

    # ---- the skeleton
    def skeleton(self, P):
        sk = bft.FjordTree.skeleton(self, P)
        dead = set(P.get("dead", ()))
        if dead:  # these limbs' leaf is gone, most of their twigs, and the ends of their boughs
            rng = np.random.default_rng(P["seed"] + 91)
            limbs = [i for i, b in enumerate(sk) if b["level"] == 1]
            gone = set()
            for k in dead:
                i = limbs[k]
                cut = P.get("dead_len", 1.0)
                if cut < 1.0:  # (broken short)
                    n = max(2, int(round(cut * (len(sk[i]["secs"]) - 1))))
                    reach = float(np.linalg.norm(sk[i]["secs"][n][0] - sk[i]["secs"][0][0]))
                    gone |= {j for j in self._under(sk, i) if j != i and sk[j]["level"] == 2 and
                             float(np.linalg.norm(sk[j]["secs"][0][0] - sk[i]["secs"][0][0])) > reach}
                    sk[i]["secs"] = sk[i]["secs"][:n + 1]
                for j in self._under(sk, i):
                    b = sk[j]
                    b["dead"], b["leaves"] = True, []
                    if b["level"] == 3 and rng.random() < 0.55:
                        gone.add(j)
                    elif b["level"] == 2 and rng.random() < 0.3:
                        gone.add(j)
            sk = brtt._prune(sk, [i for i in range(len(sk)) if i not in gone])
        # the crown drawn to its size, (width, height), from the fork up (build_med_trees.py's olive; here by the
        # live leaf alone: a dead limb goes with it and may stand out of it)
        spots = np.array([lf[0] for b in sk for lf in b["leaves"]])
        fork = min(float(b["secs"][-1][0][1]) for b in sk if b["level"] == 0)
        mid = 0.5 * (spots.min(0) + spots.max(0))
        card = 0.75 * P["leaves"]["size"][1]
        kx = (P["crown"][0] * 0.5 - card) / (0.5 * max(float(np.ptp(spots[:, 0])), float(np.ptp(spots[:, 2]))))
        ky = (P["crown"][1] - card - fork) / (float(spots[:, 1].max()) - fork)

        def moved(p):
            t = float(bp.smoothstep(fork - 0.3, fork + 0.8, p[1]))
            q = np.array(p, float)
            q[0], q[2] = mid[0] * t + (p[0] - mid[0] * t) * _mix(1.0, kx, t), mid[2] * t + (p[2] - mid[2] * t) * _mix(1.0, kx, t)
            if p[1] > fork:
                q[1] = fork + (p[1] - fork) * ky
            return q
        for b in sk:
            b["secs"] = [(moved(p), R, r) for p, R, r in b["secs"]]
            b["leaves"] = [(moved(p), R, e) for p, R, e in b["leaves"]]
        return sk

    # ---- the wood
    def bark(self, b, pts, rad, sides, vper, v0, vs=None, e1=None, a0=0.0):
        P = self.P
        amp = P.get("limb_flute", 0.0)
        if b["level"] == 1 and self.lod == "full" and amp and rad[0] >= 0.07 and sides >= 6:  # a stout limb: ribbed and wrung as the bole
            saved = bw.flute_shape
            bw.flute_shape = bmt.olive_flute(P["seed"] + 17 * len(b["secs"]))
            try:
                pts = [np.asarray(p, float) for p in pts]
                ln = sum(float(np.linalg.norm(q - p)) for p, q in zip(pts, pts[1:]))
                return bw.tube_fluted(self.mb, pts, rad, sides, self.K["bark"], vper,
                                      lambda s: amp * float(bp.smoothstep(0.0, 0.35, s)) * (1 - 0.8 * float(bp.smoothstep(0.45 * ln, ln, s))),
                                      twist=P.get("spiral", 0.0) * 0.8, v0=v0, vs=vs, e1=e1, a0=a0)
            finally:
                bw.flute_shape = saved
        return super().bark(b, pts, rad, sides, vper, v0, vs=vs, e1=e1, a0=a0)

    # ---- the leaf
    def build_once(self):
        return {"full": self.full, "mid": self.mid, "far": self.far}[self.lod]()

    def live(self, level):
        return [i for i, b in enumerate(self.sk) if b["level"] == level and len(self.spots_of(i))]

    def stand(self, o, tw, h, rect, n=1):
        """The leaf at a spot: a card (or n, crossed) standing up and out of the crown from a little under it,
        its face any way round: a plume. P["stand"]: how far it follows its twig, stands plumb, leans out."""
        P, rng = self.P, self.rng
        out = np.array([o[0] - self.heart[0], 0.0, o[2] - self.heart[2]])
        out = bo.unit(out) if np.linalg.norm(out) > 0.2 else np.zeros(3)
        kt, ku, ko = P["stand"]
        axis = bo.unit(bo.unit(tw) * kt + UP * ku + out * ko + rng.normal(0, 0.16, 3))
        az = rng.uniform(0, math.pi)
        w = h * bo._aspect(rect)
        for k in range(n):
            a = az + k * math.pi / 2 + rng.normal(0, 0.2)
            side = np.array([math.cos(a), 0.0, math.sin(a)])
            side = bo.unit(side - axis * float(side @ axis))
            base = np.asarray(o, float) - axis * h * P.get("seat", 0.3)
            low = min(base[1], base[1] + axis[1] * h) - abs(side[1]) * w * 0.5
            base = base + UP * max(0.0, P["floor"] - low)
            bu.card(self.mb, rng, base, axis, side, h * (1.0 if k == 0 else rng.uniform(0.85, 1.0)), w, rect, self.cn, 0.0, None)

    def full(self):
        """Tubes, the twigs as ribbons, and at every leaf spot a card standing (stand()): one plume, or a branch's
        end of several; a crossed pair at each twig's end."""
        P, rng, sk = self.P, self.rng, self.sk
        for b in sk:
            if b["level"] == P["levels"]:
                self.ribbon(b)
            else:
                self.wood(b, P["segments"][b["level"]])
        lf = P["leaves"]
        pick = lambda rects: rects[int(rng.integers(len(rects)))]
        for b in sk:
            for o, R, end in b["leaves"]:
                s, u = rng.uniform(*lf["size"]), rng.random()
                if end:
                    self.stand(o, R[:, 1], s * 1.25, pick(BOUGHS), 2)
                elif u < lf["tips"]:
                    self.stand(o, R[:, 1], s * 0.6, TIPS[0])
                elif u < lf["tips"] + lf["boughs"]:
                    self.stand(o, R[:, 1], s * 1.15, pick(BOUGHS))
                else:
                    self.stand(o, R[:, 1], s, pick(SPRAYS))
        return self.mb

    def mass(self, pts, n=2, pad=0.45):
        """The leaf over the spots `pts` as n upright cards of the dense cell crossed through their middle, as wide
        and as high as they stand (a clump of plumes: full from any side, never a card edge on)."""
        P, rng = self.P, self.rng
        if len(self.mb.tris) + 2 * n > self.limit:
            n = (self.limit - len(self.mb.tris)) // 2
        c = 0.5 * (np.percentile(pts, 5, axis=0) + np.percentile(pts, 95, axis=0))
        rad = float(np.percentile(np.hypot(pts[:, 0] - c[0], pts[:, 2] - c[2]), 90))
        y0, y1 = max(float(np.percentile(pts[:, 1], 4)) - 0.7 * pad, P["floor"]), float(pts[:, 1].max()) + pad
        h = max(y1 - y0, 1.2 * pad + 0.5)
        w = float(np.clip(2 * rad + 1.4 * pad, 0.85 * h, 1.7 * h))
        out = np.array([c[0] - self.heart[0], 0.0, c[2] - self.heart[2]])
        out = bo.unit(out) if np.linalg.norm(out) > 0.3 else np.zeros(3)
        axis = bo.unit(UP + out * 0.18 + rng.normal(0, 0.05, 3))
        az = rng.uniform(0, math.pi)
        for k in range(max(n, 0)):
            a = az + k * math.pi / n + rng.normal(0, 0.15)
            side = np.array([math.cos(a), 0.0, math.sin(a)])
            side = bo.unit(side - axis * float(side @ axis))
            self.slab(np.array([c[0], y0, c[2]]) + side * rng.normal(0, 0.06 * w), axis, side, h * rng.uniform(0.95, 1.08), w * rng.uniform(0.92, 1.05),
                      MASS[int(rng.integers(len(MASS)))], v0=P.get("mass_v0", 0.1))  # (without the cell's bare foot)

    def mid(self):
        """The mid twin: the bole, the limbs as light tubes with their collars, the boughs as strips of bark; each
        bough's leaf as a crossed pair of the dense cell standing where it stands (mass()), then, while the budget
        lasts, the full tree's own plumes at the twigs' ends for its lumpy outline."""
        P, rng, sk = self.P, self.rng, self.sk
        for b in sk:
            lv, n = b["level"], len(b["secs"]) - 1
            if lv == 0:
                self.wood(b, 6)
            elif lv == 1:
                self.wood(b, 3 if b["secs"][0][2] < 0.1 else 4, keep=sorted({0, n // 3, (2 * n) // 3, n}))
            elif lv == 2:
                self.ribbon(b)
        for i in self.live(2):
            self.mass(self.spots_of(i))
        ends = [b for b in sk if b["level"] == 3 and b["leaves"]]
        for k in rng.permutation(len(ends)):
            if len(self.mb.tris) + 2 > self.limit:
                break
            o, R, _ = ends[k]["leaves"][0]
            self.stand(o, R[:, 1], rng.uniform(*P["leaves"]["size"]) * 1.3, BOUGHS[int(rng.integers(2))])
        rest = [lf for b in ends for lf in b["leaves"][1:]]
        for k in rng.permutation(len(rest)):  # (and more of them along the twigs)
            if len(self.mb.tris) + 2 > self.limit:
                break
            o, R, _ = rest[k]
            self.stand(o, R[:, 1], rng.uniform(*P["leaves"]["size"]) * 1.15, BOUGHS[int(rng.integers(2))])
        return self.mb

    def far(self):
        """The far twin: the stems as a ring or two and the stoutest limbs as three-sided tubes (a juniper's limbs
        show; a dead one is the tree's mark); each limb's leaf as a crossed pair of the dense cell where it
        stands (the crown's separate masses), then one for each bough with the most leaf while the budget lasts:
        its lumps."""
        P, rng, sk = self.P, self.rng, self.sk
        for b in sk:
            if b["level"] == 0:
                self.wood(b, 4)
        limbs = sorted((i for i, b in enumerate(sk) if b["level"] == 1), key=lambda i: (not sk[i].get("dead"), -sk[i]["secs"][0][2]))
        for k, i in enumerate(limbs):  # (the dead ones first: nothing hides them)
            n = len(sk[i]["secs"]) - 1
            if len(self.mb.tris) + 12 <= 0.4 * self.limit:
                self.wood(sk[i], 3, keep=sorted({0, n // 2, n}))
            elif sk[i].get("dead"):
                self.ribbon(sk[i])
        for b in sk:  # (a dead limb's boughs: its antlers)
            if b["level"] == 2 and b.get("dead") and len(self.mb.tris) + 2 <= 0.5 * self.limit:
                self.ribbon(b)
        for i in sorted(self.live(1), key=lambda i: -len(self.spots_of(i))):
            self.mass(self.spots_of(i), pad=0.5)
        boughs = sorted(self.live(2), key=lambda i: -len(self.spots_of(i)))
        for i in boughs:
            if len(self.mb.tris) + 4 > self.limit:
                break
            self.mass(self.spots_of(i), n=2 if len(self.mb.tris) + 4 * len(boughs) <= self.limit else 1)
        return self.mb


def species(name):
    return name.rsplit("_", 1)[0]


def kit(sp):
    return dict(atlas=sp, bark=BARK, boughs=BOUGHS, sprays=SPRAYS, tips=[TIPS[0]], canopy=CANOPY, mass=MASS, vper=bo.VPER, limits=LIMITS)


def tree(name, suf=""):
    return CanyonTree(HABITS[name], LOD[suf], kit(species(name)))


PLANTS = {name + suf: (species(name), (lambda name=name, suf=suf: tree(name, suf).build()), LIMITS[suf]) for name in HABITS for suf in LOD}
# The models these replace (build_utah.py's, which wear its atlases), for the lineup.
OLD = ["juniper_0", "juniper_1", "juniper_2", "pinyon_0", "pinyon_1"]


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
        full = None
        for suf in LOD:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + suf + ".glb"))
            pos = bu.accessor(j, b, j["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
            h, sx, sz = float(pos[:, 1].max()), float(np.ptp(pos[:, 0])), float(np.ptp(pos[:, 2]))
            reach = float(np.hypot(pos[:, 0], pos[:, 2]).max())
            full = full or (h, max(sx, sz))
            same = abs(h - full[0]) < 0.12 * full[0] and abs(max(sx, sz) - full[1]) < 0.25 * full[1]  # (a twin is its tree's size)
            good = h0 <= h <= h1 and w0 <= max(sx, sz) <= w1 and same
            print("%-18s height %.1f m  crown %.1f x %.1f m  nothing beyond %.2f m of the foot%s" % (
                name + suf, h, sx, sz, reach, "" if good else "   FAIL: size"))
            ok = ok and good
    print("canyon trees checks passed" if ok else "canyon trees checks FAILED")
    return ok


def colours():
    for name in HABITS:
        c = bo.model_colour(name, species(name), LEAF_CELLS)[0]
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in c)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def render_row(names, out, res=(2400, 1300), gap=1.2, samples=24, az=-90, el=3.0, lens=85, fill=1.0, turns=None):
    """A row of models side by side with a 1.8 m figure and its ranging pole (2 m with its top), on red sand. The
    models these replace (OLD) are drawn with their own atlases."""
    import bpy
    bp.reset_scene()
    saved = bu.PLANTS
    bu.PLANTS = dict(saved, **PLANTS)
    try:
        x, obs = 0.0, []
        bu.human(x, -1.0)
        x += 1.5
        for k, name in enumerate(names):
            lo, hi = brtt._extent(name)
            r = max(-lo[0], hi[0], -lo[2], hi[2]) if turns else 0.0  # (turned: room for it any way round)
            x += (r or -lo[0]) + gap
            obs += bu.load_model(name, x=x, rot=math.radians(turns[k]) if turns else 0.0)
            x += r or hi[0]
        bpy.context.view_layer.update()
        sc = bu.stage(res, samples=samples)
        lo, hi = bu.bounds(obs)
        bu.aim(sc, [-1.5, -1.0, 0.0], [x + 0.5, 1.0, hi[2]], az, el, lens=lens, fill=fill)
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    finally:
        bu.PLANTS = saved


def render_eye(name, out, dist=5.0, eye=1.6, look=1.5, az=-90.0, res=(900, 1100), lens=30, samples=32):
    """One model from eye height, `dist` metres from its foot: the trunk and its fork as a rider passes them."""
    import bpy
    from mathutils import Vector
    bp.reset_scene()
    saved = bu.PLANTS
    bu.PLANTS = dict(saved, **PLANTS)
    try:
        bu.load_model(name)
        bu.human(1.6, 0.6)
        sc = bu.stage(res, samples=samples)
        a = math.radians(az)
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.data.lens = lens
        cam.location = Vector((math.cos(a) * dist, math.sin(a) * dist, eye))
        cam.rotation_euler = (Vector((0.0, 0.0, look)) - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(cam)
        sc.camera = cam
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    finally:
        bu.PLANTS = saved


def forks(out, names=None, tmp="/tmp/canyon_forks"):
    """Every tree's trunk and fork from eye height at 5 m, side by side."""
    from PIL import Image
    os.makedirs(tmp, exist_ok=True)
    names = names or list(HABITS)
    tiles = []
    for name in names:
        p = os.path.join(tmp, name + ".png")
        render_eye(name, p)
        tiles.append(Image.open(p).convert("RGB"))
    w, h = tiles[0].size
    cols = 3 if len(tiles) > 3 else len(tiles)
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, rows * h))
    for k, t in enumerate(tiles):
        sheet.paste(t, ((k % cols) * w, (k // cols) * h))
    sheet.save(out)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    outs = [a for a in args if a.endswith(".png")]
    args = [a for a in args if a not in outs]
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
        if not names:
            row = OLD[:3] + row[:3] + OLD[3:] + row[3:]
        render_row(row, os.path.join(PREV, "canyon_trees_lineup.png"), res=(3600, 1000))
        for sp in SPECIES:
            if not names or sp in names:
                render_row(["%s_1%s" % (sp, s) for s in LOD], os.path.join(PREV, sp + "_lods.png"), res=(2200, 1000))
    if "forks" in what:
        forks(outs[0] if outs else "/tmp/canyon_forks.png", [n for n in HABITS if sel(n)])


if __name__ == "__main__":
    main()
