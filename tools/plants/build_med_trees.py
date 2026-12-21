# build_med_trees.py - the trees of the Tuscan hills (the Val d'Orcia) and of the Provence lavender stage at their
# real size, grown as build_sakura_trees.py grows the cherry valley's and build_dunes_trees.py the Dunes': the
# cultivated olive of the groves (Olea europaea: olivetree_0..2, the third an ancient tree), the Italian cypress of
# the avenues and the crests (Cupressus sempervirens, the fastigiate form: ccypress_0..2) and the stone or umbrella
# pine (Pinus pinea: umbrella_0..2). Three habits of each, each with two lighter twins of the same skeleton,
# NAME_mid and NAME_far, as the oaks have; drawn instanced near the trail (Scenery::treeLayer), the far twin
# standing in away from it and the impostors beyond. They are to take the place of build_more.py's olive_ (3 m
# balls), cypress_ (8-9.5 m) and stonepine_ (8-10 m), which stay, for an A/B.
#
# The skeletons are grown by build_oak.py's grow(), a Python port of EZ-Tree's branching model
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js), and meshed by build_woodtrees.py's WoodTree (several
# stems from one stool, a fluted bole) through build_rotorua_trees.py's RotoruaTree (the budget fit, the conifers'
# lighter twins of big cards), build_alpine_trees.py's AlpineTree (a top broken out, limbs given by hand) and
# build_fjord_trees.py's FjordTree. EZ-Tree has none of the three. The olive starts from its oak_medium preset by
# way of build_oak.py's forked oak and build_sakura_trees.py's cherry (a short bole dividing into a few limbs given
# by hand, three levels); the cypress from pine_large by way of build_alpine_trees.py's spruce (one level of many
# limbs given by hand), turned from a cone of level limbs into a column of limbs that stand up along the trunk; the
# stone pine from pine_medium by way of build_fjord_trees.py's pine() and build_dunes_trees.py's heath Scots pine
# (limbs given by hand, three levels, the needles only at the twigs' ends). What was changed from reference
# photographs, and why, is said at each habit. EZ-Tree is MIT licensed (Copyright (c) 2024 Daniel Greenheck; the
# full notice is in build_oak.py's and build_woodtrees.py's headers). Only the algorithm and the parameters' ideas
# are taken: none of EZ-Tree's images is used.
#
# The references (iNaturalist, Italian and French observations, CC BY / CC0) are listed in
# game/assets/plants/CREDITS.md. What they show:
#   olive        the grove's tree 4.5-6 m and as wide (ref_olive_30, _27, _33), the ancient one 7 m and more
#                (_05). A short thick trunk, a metre or so to the fork, grey, gnarled, ribbed and twisted as if
#                wrung, swollen at the foot, on an old tree split into two or three standing shells (_37, _33,
#                _05); pruned open-centred into three or four limbs that rise steeply and fork. A rounded crown,
#                broader than a ball on old trees, never solid: long slender shoots that stand, arch and hang at the
#                crown's edge, the sky through it everywhere (_30, _07, _34). The leaf narrow, 5-7 cm, in pairs
#                close along the shoot: dark grey-green and dull above, silver-white beneath, and enough of the
#                undersides show that the tree is a pale grey-green, silvery in wind (_19, _31, _36, _05).
#   cypress      the planted column (ref_cypress_01, _02, _05): 14-22 m and only 2-3.5 m through, clothed to within
#                half a metre of the ground, its sides nearly parallel for most of its height, drawn in to a
#                pointed flame at the top, often with a second point beside the first. No limb shows: every branch
#                stands up along the trunk, and the surface is their ends, upright plumes of fine sprays one above
#                another like feathers, so that the outline is lumpy and here and there a dark cleft opens where a
#                branch has leaned out. An old one is wider, less regular, split at the top (_13, _14). The leaf:
#                scale leaves on fine branchlets in dense irregular sprays, a dark, dull green without blue, the
#                shoots' ends a little lighter (_00, _09, _16). Bark grey-brown, fibrous, in shallow long ridges
#                (_12); it shows only at the foot.
#   stone pine   12-18 m (ref_stonepine_00, _01, _06, _14, _19, _30). A tall trunk, straight or more often
#                leaning and curved, clear for half its height or more, that divides into several long heavy limbs
#                (_06, _19): they rise at 30-50 degrees, bare, fork and fork again, and carry the leaf only at
#                their ends, in one dense layer: a broad parasol, flat or gently domed on top, 10-16 m across and
#                only 3-4 m deep, its rim rounded, lumpy with the heads of needles; from below and within it is
#                all dark limbs under a dark ceiling (_01, _19, _33). The needles in pairs, 10-18 cm, stiff, a
#                bright full green, in brushes round stout shoots (_12, _21). Bark in big long plates, grey to
#                orange-brown, red-orange where one has just flaked, between deep black furrows (_37).
#
# The cards and barks are our own, painted from the references. The olive's sprays: slender forking shoots with
# the narrow leaves in pairs along them, three in ten showing their silver undersides, no two shoots as long, so
# that a card's edge is the shoots' own ends (an atlas "olivetree" in build_oak.py's layout: the bark strip at
# x 0-96, the leaf cells); its bark the Poly Haven scan bark_willow_02 (CC0: grey, in interlaced flaking ridges),
# greyed. The cypress's: upright plumes of fine sprays, a length of the column and its pointed top (an atlas
# "ccypress" in a layout of its own, CYP_* below: the cells are tall); its bark the Poly Haven scan
# japanese_cedar_bark (CC0), greyed. The stone pine's: build_dunes_trees.py's branch ends, every shoot a round head
# of needles, with a stone pine's bright green (an atlas "umbrella" in build_oak.py's layout); its bark the Poly
# Haven scan pine_bark (CC0), which has the orange under its plates already. One strip each, drawn full size close
# up (bark_strips.py).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_med_trees.py              # textures + models + check
#     python3 -I tools/plants/build_med_trees.py textures     # only the atlases
#     python3 -I tools/plants/build_med_trees.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_med_trees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_med_trees.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_med_trees.py previews     # the Cycles lineup (with the old models) and each species' weights
#     python3 -I tools/plants/build_med_trees.py models olivetree_1 umbrella   # a model's or a species' name narrows it
#
# Output (relative to the repo root):
#     game/assets/models/{olivetree,ccypress,umbrella}_{0,1,2}{,_mid,_far}.glb
#     game/assets/plants/textures/{olivetree,ccypress,umbrella}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/med_trees_lineup.png, <species>_lods.png
#
# Conventions as build_oak.py: Y up, metres, origin at the base, one mesh / one primitive, material "plant:<atlas>".
# Fixed seeds: deterministic. Real height: the game must not stretch them. Unlike the woods' trees these are not
# cleared to 2.2 m, for neither an olive nor a cypress is: an olive's crown comes down to 1.5 m (OLIVE_FLOOR; below
# 1.4 m there is only its trunk), a cypress is clothed from 0.35 m (but is nowhere more than 2.3 m from its foot);
# they are for the groves, the avenues and the crests, not for the trail's edge. The stone pine keeps the oaks'
# rule (nothing but the trunk below 2.2 m). The olives stand by the thousand in rows: 3000 / 800 / 100 triangles,
# where the others have the oaks' 4500 / 1200 / 150.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_oak as bo  # noqa: E402
import build_woodtrees as bw  # noqa: E402  (WoodTree's build, blade(), tube_fluted())
import build_rotorua as brt  # noqa: E402  (_tri, _noise)
import build_rotorua_trees as brtt  # noqa: E402  (_extent)
import build_alpine_trees as bat  # noqa: E402  (limbs(), _tone)
import build_fjord_trees as bft  # noqa: E402  (FjordTree, pine())
import build_dunes_trees as bdt  # noqa: E402  (the black pine's branch ends: _heads)
from build_plants import Canvas, finish_cards, rgb  # noqa: E402
from build_utah import _mix, finish_plant, paint_bark  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
LOD, UP = bo.LOD, bo.UP
SPECIES = ["olivetree", "ccypress", "umbrella"]
BARK, BOUGHS, SPRAYS, TIPS, CANOPY = bo.BARK, bo.BOUGHS, bo.SPRAYS, bo.TIPS, bo.CANOPY
MASS = [CANOPY, TIPS[1]]  # (the stone pine's: a whole bough small, for the lighter twins' big cards)
# The cypress's own cells (its cards are tall): four plumes, a branch's end standing up, 1.5-2.5 m; two lengths of
# the whole column, for the crown's heart and the lighter twins' tiers; the pointed top.
CYP_PLUMES = [(96 + 232 * k, 0, 96 + 232 * (k + 1), 470) for k in range(4)]
CYP_MASS = [(96, 470, 396, 1024), (396, 470, 696, 1024)]
CYP_TOP = (696, 470, 1024, 1024)
LEAF_CELLS = {"olivetree": BOUGHS + SPRAYS + TIPS + [CANOPY], "umbrella": BOUGHS + SPRAYS + TIPS + [CANOPY], "ccypress": CYP_PLUMES + CYP_MASS + [CYP_TOP]}
LIMITS = {"olivetree": {"": 3000, "_mid": 800, "_far": 100}, "ccypress": {"": 4500, "_mid": 1200, "_far": 150}, "umbrella": {"": 4500, "_mid": 1200, "_far": 150}}
OLIVE_FLOOR = 1.5  # no card or branch of an olive lower than this
CYP_FLOOR = 0.35   # ... of a cypress
SCAN = {"olivetree": "bark_willow_02", "ccypress": "japanese_cedar_bark", "umbrella": "pine_bark"}

# The olive's leaf: in shade, in the sky's light, in the sun. Above a dark, dull grey-green; beneath silvery (kept
# well short of white: the cherries' pale blossom stood overexposed in the game).
OLV = (rgb(36, 46, 31), rgb(72, 88, 58), rgb(120, 134, 90))
OLV_SILVER = (rgb(76, 84, 70), rgb(126, 136, 116), rgb(168, 176, 152))
OLV_TWIG = (rgb(74, 70, 60), rgb(118, 116, 98))    # grey wood, the year's shoots a pale grey-green
# The cypress's: a dark, dull green with no blue in it, the sprays' ends a little lighter and yellower.
CYP = (rgb(13, 22, 13), rgb(34, 50, 27), rgb(74, 94, 46))
CYP_NEW = (rgb(17, 28, 14), rgb(41, 60, 28), rgb(82, 104, 46))
CYP_WOOD = (rgb(46, 38, 30), rgb(84, 70, 56))
# The stone pine's needles: a bright full green, yellower in the sun (between the black pine's near black and the
# Scots pine's glaucous green, which stood too bright in the game).
UMB = (rgb(24, 38, 15), rgb(62, 88, 32), rgb(124, 148, 58))
UMB_TWIG = (rgb(72, 58, 44), rgb(128, 104, 72))
UMB_BUD = (rgb(150, 124, 92), rgb(196, 168, 128))


# ----------------------------------------------------------------------------------------------
# painting: the barks
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def bark_olive(cv, rng):
    # Grey, in short interlaced ridges that flake, with pale lichen in patches (ref_olive_37, _33): the willow scan
    # with most of its brown taken out; the ridges' faces weathered paler.
    paint_bark(cv, rng, BARK, rgb(44, 40, 36), rgb(102, 96, 86), rgb(150, 146, 136), 3.0, 0.3, 0.6, warm=rgb(112, 100, 84))
    bu.scan_bark(cv, BARK, SCAN["olivetree"], bo.VPER, 2 * math.pi * 0.36)
    s = _sub(BARK)
    g = (bp.smoothstep(0.5, 1.7, brt._noise(rng, BARK, 2.2, 2)) * bp.smoothstep(-0.2, 0.8, cv.hgt[s]))[..., None] * 0.25
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(158, 158, 146) - cv.rgb[s]) * g, 0, 1)
    bat._tone(cv, BARK, 0.7, rgb(120, 114, 104))


def bark_cypress(cv, rng):
    # Grey-brown and fibrous, in shallow long ridges (ref_cypress_12): the Japanese cedar scan, greyed.
    paint_bark(cv, rng, BARK, rgb(50, 42, 34), rgb(110, 96, 80), rgb(150, 138, 122), 6.0, 0, 0.5, warm=rgb(124, 104, 82))
    bu.scan_bark(cv, BARK, SCAN["ccypress"], bo.VPER, 2 * math.pi * 0.36)
    bat._tone(cv, BARK, 0.55, rgb(102, 91, 80))


def bark_umbrella(cv, rng):
    # Big long plates, grey to orange-brown, red-orange where one has flaked, between deep dark furrows
    # (ref_stonepine_37): the pine scan as it is, its plates' faces greyed a little where they have weathered.
    paint_bark(cv, rng, BARK, rgb(48, 34, 26), rgb(128, 96, 72), rgb(172, 148, 124), 1.8, 0, 0.8, warm=rgb(160, 104, 66), plates=0.55)
    bu.scan_bark(cv, BARK, SCAN["umbrella"], bo.VPER, 2 * math.pi * 0.36)
    s = _sub(BARK)
    g = (bp.smoothstep(0.2, 1.5, brt._noise(rng, BARK, 2.0, 2)) * bp.smoothstep(0.0, 0.9, cv.hgt[s]))[..., None] * 0.3
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(150, 142, 134) - cv.rgb[s]) * g, 0, 1)
    bat._tone(cv, BARK, 0.15, rgb(116, 94, 78))


# ----------------------------------------------------------------------------------------------
# painting: the olive's sprays
# ----------------------------------------------------------------------------------------------
def olive_leaf(cv, rng, p, a, L, lit, hb, silver):
    """One olive leaf from p along a: narrow, widest at its middle, pointed; its upper face a dull dark grey-green
    with a pale midrib, its underside silvery and matt. Under 9 px it is two strokes."""
    col = brt._tri(OLV_SILVER if silver else OLV, lit * rng.uniform(0.75, 1.2)) * rng.uniform(0.94, 1.06)
    if L < 9.0:
        d = bu._dir(a + rng.normal(0, 0.08))
        m, w = p + d * L * 0.5, max(0.085 * L, 0.5)
        cv.capsule(p, m, 0.4 * w, w, col * 0.9, col, hamp=0.6, rough=0.6 if silver else 0.45, shade=0.1, hbase=hb)
        cv.capsule(m, p + d * L, w, 0.3 * w, col, col * 1.06, hamp=0.6, rough=0.6 if silver else 0.45, shade=0.1, hbase=hb)
        return
    bw.blade(cv, rng, p, a, L, col, hw=rng.uniform(0.085, 0.115), peak=0.95, full=0.9, tip=0.3, nv=1, shear=0.0, vein=0.0, curl=rng.normal(0, 0.05),
             rough=0.62 if silver else 0.42, hbase=hb)


def olive_spray(cv, rng, rect, L, mains, fan=1.0, lump=0.3, dens=1.0, w0=2.6, fork=0.1, shade=0.4, silver=0.36, bare=0.12, droop=0.0, reach=(0.55, 0.97), tone=1.0):
    """A cell of olive: `mains` slender crooked shoots from the cell's foot, fanned, each forking as it goes and no
    two as long, the leaves (L px) in pairs every third of a leaf's length along them from `bare` of the way out, a
    pair standing forward off the shoot, the next seen end on (shorter), a few at the shoot's end heading on. The
    first `shade` of the leaves are painted behind the wood and in shade; of the rest, the lighter the higher they
    stand in the cell; `silver` of them show their undersides. The edge of the cell is the shoots' own ends.
    droop: the shoots' ends turn over and hang (the crown's edge)."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    step = 0.36 * L
    inside = bo.outline(rect, 1.1 * L + 3, lump, rng.uniform(0, 2 * math.pi, 2))
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    segs, sites = [], []

    def run(p, a, ln, wd, depth, f0):
        n = max(3, int(ln / step))
        sg = 1 if rng.random() < 0.5 else -1
        been = depth > 0
        turn = rng.normal(0, 0.012) + sg * droop * 0.03
        for j in range(n):
            f = (j + 1) / n
            a += rng.normal(0, 0.07) + turn * (1 + 2 * f) - 0.02 * a * (1 - droop)
            q = p + bu._dir(a) * ln / n
            if not bu._inside(q, rect, 2.0) or (been and not bu._inside(q, rect, 1.05 * L + 2)):
                break
            if inside(q):
                been = True
            elif been:
                break
            segs.append((p, q, wd * (1 - 0.6 * j / n), wd * (1 - 0.6 * f), f > 0.6))
            out = f0 + (1 - f0) * f
            if out > bare and rng.random() < dens:
                k = 1.0 if j % 2 else 0.62  # (the pairs stand crosswise in turn: every other one is seen end on)
                off = rng.uniform(0.5, 0.95) if j % 2 else rng.uniform(0.15, 0.5)
                for s2 in (-1, 1):
                    if rng.random() < 0.9:
                        sites.append((q + rng.normal(0, 0.04 * L, 2), a + s2 * off + rng.normal(0, 0.12), k * rng.uniform(0.82, 1.12)))
            if depth < 3 and 0.1 < f < 0.85 and rng.random() < fork:
                run(q, a + sg * rng.uniform(0.35, 0.8), (ln * (1 - f) + 6 * step) * rng.uniform(0.5, 1.0), wd * (1 - 0.6 * f) * 0.8, depth + 1, out)
                sg = -sg
            p = q
        for s2 in (-0.3, 0.0, 0.3):  # the shoot's end
            sites.append((p, a + s2 + rng.normal(0, 0.1), rng.uniform(0.7, 1.0)))

    for k in range(mains):
        u = 0.0 if mains == 1 else k / (mains - 1) - 0.5
        a = 2 * u * fan + rng.normal(0, 0.07)
        ln = min(h * rng.uniform(*reach), (w * 0.5 - 1.1 * L - 4) / max(abs(math.sin(a)), 0.05)) * (1 - 0.1 * abs(u))
        run(foot.copy(), a, ln, w0 * (1 - 0.3 * abs(u)), 0, 0.0)
    sites = [s for s in sites if bu._inside(s[0], rect, 1.05 * L + 2)]
    order = rng.permutation(len(sites))
    back = int(len(sites) * shade)
    ys = [s[0][1] for s in sites]
    y0, y1 = min(ys), max(ys)
    for i in order[:back]:
        c, a, k = sites[i]
        olive_leaf(cv, rng, c, a, L * k, rng.uniform(0.0, 0.3), 0.0, rng.random() < silver * 0.6)
    for p, q, wa, wb, young in segs:
        cv.capsule(p, q, max(wa, 1.0) * 0.5, max(wb, 0.9) * 0.5, OLV_TWIG[0], OLV_TWIG[1] if young else OLV_TWIG[0] * 1.2, hamp=1.2, rough=0.8, shade=0.25, hbase=0.6)
    front = sorted(order[back:], key=lambda i: -sites[i][0][1] + rng.normal(0, 0.15 * h))  # (the low ones first)
    for n, i in enumerate(front):
        c, a, k = sites[i]
        lit = float(np.clip(0.45 + 0.55 * (y1 - c[1]) / max(y1 - y0, 1.0) + rng.normal(0, 0.14), 0.3, 1.0))
        olive_leaf(cv, rng, c, a, L * k, lit * tone, 1.2 + 1.5 * n / max(len(front), 1), rng.random() < silver)


def paint_olive(cv, rng):
    """The olive's cells. A leaf is 6 cm: on the cards these cells are laid on (a bough's end 1.2-1.6 m, a spray
    0.85-1.15 m, a shoot 0.6 m, the lighter twins' boughs 2-3.5 m) that is about 19, 21, 30 and 7 px."""
    for k, rect in enumerate(BOUGHS):
        olive_spray(cv, rng, rect, 19.0, 9, fan=1.0, lump=0.3, fork=0.09, droop=0.5 * k)
    for k, rect in enumerate(SPRAYS):
        olive_spray(cv, rng, rect, 21.0, 6, fan=0.9, lump=0.26, fork=0.08, w0=2.4, droop=0.5 * (k == 2))
    for rect in TIPS:
        olive_spray(cv, rng, rect, 30.0, 3, fan=0.5, lump=0.2, fork=0.05, w0=2.8, shade=0.25, bare=0.2)
    olive_spray(cv, rng, CANOPY, 7.5, 19, fan=1.05, lump=0.12, fork=0.11, w0=1.8, shade=0.45, dens=0.9, bare=0.1, reach=(0.4, 0.97), tone=0.9, silver=0.3)


# ----------------------------------------------------------------------------------------------
# painting: the cypress's plumes
# ----------------------------------------------------------------------------------------------
def cyp_tuft(cv, rng, c, a, R, lit, hb, n=8):
    """A spray's end from c, heading along a: a fan of fine branchlets, each a thin cord of scale leaves with short
    side branchlets off it to either side, forward, the outer ends the lighter."""
    for i in range(n):
        d = a + rng.normal(0, 0.4)
        ln = R * rng.uniform(0.55, 1.15)
        e = c + bu._dir(d) * ln
        col = bat._col(CYP, lit, rng)
        end = bat._col(CYP_NEW, lit * 1.15, rng)
        cv.capsule(c, e, 0.8, 0.55, col * 0.85, end, hamp=0.9, rough=0.6, shade=0.15, hbase=hb + 0.1 * i)
        sg = 1 if rng.random() < 0.5 else -1
        for f in (0.3, 0.5, 0.7, 0.86):
            sg = -sg
            q = c + (e - c) * (f + rng.uniform(-0.06, 0.06))
            cv.capsule(q, q + bu._dir(d + sg * rng.uniform(0.45, 0.85)) * ln * (1.05 - f) * rng.uniform(0.3, 0.5), 0.7, 0.45, col, end, hamp=0.7, rough=0.6,
                       shade=0.1, hbase=hb + 0.1 * i)


def cyp_mass(cv, rng, rect, half, n, R=22.0, clefts=0, heart=0.4):
    """A cell of cypress leaf: sprays' ends (cyp_tuft) by the hundred, all standing up and a little out from the
    cell's middle line, filling the outline half(v) (the half width, of the cell's, at v up it: 0 the foot, 1 the
    top). Behind them a dark heart (the shade within the column; `heart` of the outline's width), so that the middle
    is closed and only the edge is ragged, the sprays' own ends; then three coats: in shade, the body, the ones in
    the light, which are those higher on each lump. clefts: dark gaps where a branch leans away from the next."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    cx = (rect[0] + rect[2]) * 0.5
    m = R + 3
    y_of = lambda v: rect[3] - 2 - v * (h - 4)
    for k in range(26):  # the heart
        v0, v1 = k / 26, (k + 1.6) / 26
        r0, r1 = half(v0) * w * heart, half(min(v1, 1.0)) * w * heart
        if min(r0, r1) < 2.0:
            continue
        a, b = np.array([cx + rng.normal(0, 2), y_of(v0)]), np.array([cx + rng.normal(0, 2), y_of(min(v1, 1.0))])
        a[1], b[1] = float(np.clip(a[1], rect[1] + r0 + m, rect[3] - r0 - 3)), float(np.clip(b[1], rect[1] + r1 + m, rect[3] - r1 - 3))
        col = CYP[0] * rng.uniform(0.75, 1.0)
        cv.capsule(a, b, r0, r1, col, col * 1.1, hamp=0.5, rough=0.7, shade=0.1, hbase=0.0)
    gaps = [(rng.uniform(-0.6, 0.6), rng.uniform(0.15, 0.85), rng.uniform(0.035, 0.06), rng.uniform(0.1, 0.2), rng.normal(0, 0.12)) for _ in range(clefts)]
    lumps = [(rng.uniform(-0.8, 0.8), rng.uniform(0.0, 1.0)) for _ in range(9)]  # (where a branch's end stands out: lit at its top)
    pts = []
    for _ in range(n * 30):
        if len(pts) >= n:
            break
        v = rng.random()
        hv = half(v) * w
        if hv < 3:
            continue
        u = rng.uniform(-1, 1)
        q = np.array([cx + u * hv, y_of(v)])
        if not bu._inside(q, rect, m) or abs(u) > 1 - (m * 0.25) / hv:
            continue
        if any(abs(u - gu - gs * (v - gv)) < gw and abs(v - gv) < gl for gu, gv, gw, gl, gs in gaps):
            continue
        pts.append((q, u, v))
    for layer, share, k_lit in ((0, 0.34, 0.3), (1, 0.44, 0.7), (2, 0.22, 1.05)):
        pick = [pts[i] for i in rng.permutation(len(pts))[:int(len(pts) * share)]]
        for q, u, v in sorted(pick, key=lambda t: t[0][1], reverse=True):  # (from the foot up: each overlaps the one below)
            near = min((abs(u - lu) * 2.5 + max(0.0, lv - v) * 6 + max(0.0, v - lv) * 14) for lu, lv in lumps)
            lit = float(np.clip(k_lit * (0.55 + 0.45 * math.exp(-near)) * (0.85 + 0.25 * abs(u)) + rng.normal(0, 0.08), 0.05, 1.0))
            cyp_tuft(cv, rng, q, 0.45 * u + rng.normal(0, 0.18), R * rng.uniform(0.85, 1.2), lit, 0.5 + layer)


def paint_cypress(cv, rng):
    """The cypress's cells: four plumes (a branch's end as it stands in the column's face: a narrow flame, each its
    own shape, one forked); two lengths of the column, full from foot to top so that one tier stands into the next,
    their sides lumpy and a dark cleft or two in each; the top, drawn in to a point with a lower one beside it."""
    ph = rng.uniform(0, 2 * math.pi, 16)
    for k, rect in enumerate(CYP_PLUMES):
        lean, fat, fork = rng.normal(0, 0.05), rng.uniform(0.36, 0.44), k == 2

        def half(v, k=k, lean=lean, fat=fat, fork=fork):
            body = fat * (min(1.0, (v + 0.08) / 0.3) ** 0.7) * (1 - bp.smoothstep(0.45, 1.0, v) ** 1.3) * (1 + 0.18 * math.sin(9 * v + ph[k]) + 0.1 * math.sin(21 * v + ph[k + 4]))
            return max(0.0, body if not fork or v < 0.72 else body * 0.75)
        cyp_mass(cv, rng, rect, half, 620, R=22.0, heart=0.3)
    for k, rect in enumerate(CYP_MASS):
        cyp_mass(cv, rng, rect, lambda v, k=k: 0.4 * (1 + 0.1 * math.sin(7 * v + ph[8 + k]) + 0.07 * math.sin(17 * v + ph[10 + k])), 1500, R=15.0, clefts=3, heart=0.5)

    def top(v):
        one = 0.42 * (1 - bp.smoothstep(0.0, 1.0, v) ** 0.8) ** 0.85
        return max(0.0, one * (1 + 0.1 * math.sin(11 * v + ph[12])))
    cyp_mass(cv, rng, CYP_TOP, top, 1000, R=15.0, clefts=1, heart=0.4)


# ----------------------------------------------------------------------------------------------
# painting: the stone pine's needles
# ----------------------------------------------------------------------------------------------
def paint_umbrella(cv, rng):
    """The stone pine's cells: build_dunes_trees.py's black pine's (a crooked branch forking and forking again, every
    shoot's end a round head of long fine needles in pairs, the sky between the heads), in a stone pine's bright
    green on orange-brown shoots, the heads closer set: the parasol's top is dense. A needle is 30 px, 13 cm."""
    saved = bdt.COR, bdt.COR_TWIG, bdt.COR_BUD
    bdt.COR, bdt.COR_TWIG, bdt.COR_BUD = UMB, UMB_TWIG, UMB_BUD
    try:
        for rect in MASS:
            h = rect[3] - rect[1]
            bdt._heads(cv, rng, rect, 135, h * 0.04, lobes=7, sep=1.1, holes=3, stem=0.1, fine=0.75, cone=0.0)
        for rect in BOUGHS:
            bdt._heads(cv, rng, rect, 38, 28.0, lobes=4, holes=1, sep=0.95)
        for rect in SPRAYS:
            bdt._heads(cv, rng, rect, 17, 28.0, lobes=3, holes=1, stem=0.12, sep=0.95)
        bdt._heads(cv, rng, TIPS[0], 3, 46.0, lobes=2, holes=0, sep=1.5, stem=0.08, cone=1.0)
    finally:
        bdt.COR, bdt.COR_TWIG, bdt.COR_BUD = saved


PAINT = {"olivetree": (bark_olive, paint_olive, 10801), "ccypress": (bark_cypress, paint_cypress, 10902), "umbrella": (bark_umbrella, paint_umbrella, 11003)}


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
# ---- olive: from EZ-Tree's oak_medium by way of build_oak.py's forked oak and build_sakura_trees.py's cherry (a
# short bole dividing into a few limbs given by hand, the leader tilted to be one of them, three levels). Changed:
# the bole a metre or so, not 2-2.5, and stouter for its height (0.2-0.3 m in radius under a 5 m tree; the ancient
# tree's two shells 0.4 and 0.5 m), ribbed and wrung (`flute`: its section swells and sinks round it in two, three
# and five ribs, most at the foot; `spiral`: the ribs turn round the bole as they rise, radians a metre; MedTree.bark)
# and crooked (gnarl .05 -> .12); three or four limbs that leave steeply (28-46 degrees: the cherry's go out at
# 34-64) and are lifted, not let sink (the force on the limbs +5 -> -1.5): a goblet, open in the middle, as it is
# pruned; the branches from a third of the way along a limb, crooked (gnarl .28), five to a limb; the cards small
# (0.85-1.15 m: a tree of 5 m) and four to a twig, a third of them hung and hardly any laid level: the crown is a
# rounded open shell of fine sprays with the limbs and the sky showing through it, not a ball. Several stems from
# one stool (`stems`, build_woodtrees.py), or the two shells of a split ancient trunk standing so close that they
# are one foot. `crown`: the (width, height) the tree is pruned to: the grown skeleton is drawn to it from the fork
# up (MedTree.skeleton; a first version's crowns were 7-10 m across). The far twin is not build_oak.py's (a card
# along each branch: at this size each stood as a paddle) but MedTree.olive_far.
# `limbs`: (place up the bole, angle, azimuth, length x, radius x).
def olive(seed, bole, r, reach, limbs, tilt=(30, 0), lean=(0.0, 0.0), **kw):
    P = bft.habit(
        seed=seed, levels=3, length=[bole, reach, reach * 0.5, reach * 0.28], radius=[r, 0.62, 0.6, 0.55], sections=[4, 6, 3, 1], segments=[12, 5, 3, 3],
        children=[len(limbs), 5, 3], angle=[0, 48, 46, 44], start=[0, 0.55, 0.34, 0.15], taper=[0.3, 0.7, 0.65, 0.8], gnarl=[0.12, 0.2, 0.26, 0.2],
        twist=[0.2, 0.12, 0.0, 0.0], limbs=limbs, leader=1.0, leader_tilt=tilt, fscale=[-1.0, -2.5, -0.6, 1.0], up_bias=[0, 0.0, 0.5, 0.25],
        flare=0.5, vary=0.2, lean=lean, floor=OLIVE_FLOOR, flute=0.2, spiral=0.9,
        leaves=dict(count=4, start=0.2, angle=46, size=(0.65, 0.9), tips=0.15, boughs=0.3, bent=0.15), flat=0.12, hang=0.32, mid_hang=0.15,
        card_lift=(0.35, 0.3), mid_card=0.95, mid_second=0.7, far_card=0.8, kind="olive")
    P.update(kw)
    return P


def ostem(at, seed, lean, bole, r, reach, limbs, tilt, **kw):
    return dict(dict(at=at, seed=seed, lean=lean, length=[bole, reach, reach * 0.5, reach * 0.28], radius=[r, 0.62, 0.6, 0.55], limbs=limbs, children=[len(limbs), 5, 3],
                     leader_tilt=tilt), **kw)


# ---- Italian cypress: from EZ-Tree's pine_large by way of build_alpine_trees.py's Norway spruce (one level of many
# limbs given by hand round a straight trunk, shortening upwards). Changed, to make a column of a cone: the limbs
# leave at 24 degrees off the trunk at the foot and 13 at the top (a spruce's at 102 to 58) and are lifted hard (the
# force on them 0 -> -3): they stand up along the trunk, as a fastigiate cypress's do, and it is their ends, not
# their sides, that make the surface; 60-70 of them singly round the trunk from 0.5 m to the top (it is clothed to
# the ground), 2.6-3.6 m long, as long from a sixth of the height to two thirds of it and shorter above (`flame`:
# parallel sides, then a pointed top), unevenly (one in six leans out further and stands a lump on the outline, one
# in twenty-five is missing: a dark cleft). No second level: the leaf is eight upright plumes along each limb's
# outer three quarters, each a crossed pair of tall cards (never one card edge on), tilted a little out, smaller
# towards the top so that it ends in a point; within them a heart of crossed cards, a length of the column each, so
# that no light comes through the middle (MedTree.cypress). The lighter twins are the same heart, wider, with fewer
# and bigger plumes over it: the same outline at any distance. The old tree: stouter, wider (the limbs leave at 30
# degrees and are longer), less even, two limbs near the top turned up as tops of their own.
def flame(u, foot=0.82, shoulder=0.62, top=0.2):
    """A limb's length (of the longest) at u up the tree: a little shorter at the foot, full to the shoulder, drawing in above."""
    return _mix(foot, 1.0, bp.smoothstep(0.0, 0.15, u)) if u < shoulder else _mix(1.0, top, ((u - shoulder) / (1 - shoulder)) ** 1.35)


def cypress(seed, h, r, n, reach, ang=(22.0, 12.0), shape=flame, lean=(0.0, 0.0), gaps=0.04, vary=(0.8, 1.15), tops=(), gnarl=0.006, **kw):
    named = bat.limbs(seed, n, 0.03, 0.975, lambda u: _mix(ang[0], ang[1], u), shape, gaps=gaps, jitter=0.006, vary=vary)
    rng = np.random.default_rng(seed + 5)
    named = [(s, a + (4.0 if rng.random() < 0.16 else 0.0), az, k, kr) for s, a, az, k, kr in named]  # (one in six leans out)
    P = bat.habit(
        seed=seed, levels=1, length=[h, reach], radius=[r, 0.24], sections=[12, 4], segments=[7, 3], children=[0], leader=0.3, angle=[0, 20],
        start=[0, 0.03], taper=[0.9, 0.8], gnarl=[gnarl, 0.05], twist=[0.0, 0.0], limbs=named + list(tops), fscale=[-1.5, -3.0], up_bias=[0, 0.0],
        flare=0.35, vary=0.15, lean=lean, floor=CYP_FLOOR, kid_min=1.0,
        leaves=dict(count=8, start=0.22, angle=20, size=(1.6, 2.2)), tip=3.0, heart=0.78, tiers=7, kind="cypress")
    P.update(kw)
    return P


# ---- stone pine: build_fjord_trees.py's pine() (EZ-Tree's pine_medium by way of the radiata and the arolla) as
# build_dunes_trees.py's heath Scots pine has it (scots(): a stout leaning trunk, its leader gone, a few heavy
# limbs that leave steeply and level off, the lowest the longest so that their ends come to one height, the leaf in
# one flat layer). Changed: the trunk 8-11 m to the fork, not 4-5, 0.3-0.4 m in radius, leaning and curved back
# (lean, the force on the trunk) or straight, the limbs only on its top third (`lo`); the limbs long (6-7.5 m, the
# Scots pine's 4-5) and straighter (gnarl .3 -> .2), leaving at 54-30 degrees, eight to ten of them: the spokes of
# a parasol 11-15 m across; four branches on a limb's outer half and three twigs to a branch (three and two), the
# branches turned up less (up_bias .3 -> .2) and short, so that the leaf lies in one dense layer 3 m deep at the
# limbs' ends and nothing hangs under it: from below, bare limbs under a dark ceiling. Half the cards are laid
# level (the ceiling, seen from the trail) and half stand as they grew (the rim, seen from far off: a level card
# edge on is a line). No card stands lower than 2.6 m under the top of the leaf (`depth`), and the branches that grew
# down out of that layer are lifted back into it (MedTree.skeleton): a first version's crown was 5-6 m deep, a
# broadleaf's dome on a pole. The far twin is the same slab (MedTree.parasol_far), over the same limbs.
def umbrella(seed, h, r, lo, n, reach, **kw):
    kw = dict(dict(ang=(50, 44), shape=lambda u: 1.0 - 0.42 * u, floor=lo * h - 0.3, lgnarl=0.2, gnarl=0.03, krad=lambda u: 1.45 - 0.4 * u, trunk=1.0, hi=0.88, gaps=0.0,
                   broken=0.84, lvary=(0.9, 1.08), start=[0, lo, 0.64, 0.25], fscale=[-2.0, 0.15, -0.4, 0.4], up_bias=[0, 0.0, 0.2, 0.3],
                   length=[h, reach, reach * 0.3, reach * 0.18], children=[0, 4, 3], flat=0.5, card_lift=(0.35, 0.25),
                   leaves=dict(count=4, start=0.3, angle=42, size=(1.1, 1.5), tips=0.06, boughs=0.7, bent=0.0), far_tiers=2, far_pct=80, far_over=(0.2, 0.5)), **kw)
    return bft.pine(seed, h, r, lo, n, reach, **kw)


HABITS = {
    # The grove's olive (ref_olive_30, _27): 5 m, a twisted trunk forking at a metre into three limbs and the leader.
    "olivetree_0": olive(10811, 1.15, 0.22, 1.9, [(0.7, 38, 200, 0.9, 0.85), (0.86, 30, 85, 0.9, 0.95), (0.96, 28, 320, 1.0, 1.0)], tilt=(22, 150), lean=(0.08, 0.5), crown=(4.7, 5.1)),
    # Three stems from one old stool, leaning apart (the tree cut back or frosted long ago and grown again): 5.5 m.
    "olivetree_1": olive(10822, 1.3, 0.16, 2.0, [], flare=0.3, flute=0.14, crown=(5.2, 5.1),
                         stems=[ostem((0.2, 0.0), 10822, 0.16, 1.3, 0.17, 1.95, [(0.8, 36, 20, 0.9, 0.9), (0.95, 28, 250, 1.0, 1.0)], (22, 130)),
                                ostem((-0.14, 0.17), 10823, 0.22, 1.2, 0.15, 1.8, [(0.82, 38, 100, 0.9, 0.9), (0.96, 30, 330, 1.0, 1.0)], (24, 210)),
                                ostem((-0.08, -0.2), 10824, 0.26, 1.0, 0.13, 1.6, [(0.9, 34, 200, 1.0, 1.0)], (26, 60))]),
    # The ancient tree (ref_olive_05, _37): 7 m, a huge ribbed trunk split long ago into two shells that lean apart
    # from one swollen foot, each wrung and each with its own limbs; a broad crown.
    "olivetree_2": olive(10833, 1.5, 0.5, 2.6, [], flare=0.55, flute=0.26, spiral=0.7, gnarl=[0.1, 0.24, 0.28, 0.2], crown=(5.5, 6.5),
                         stems=[ostem((0.3, 0.0), 10833, 0.04, 1.7, 0.5, 2.1, [(0.75, 30, 30, 0.9, 0.6), (0.9, 26, 270, 1.0, 0.7), (0.97, 22, 150, 0.95, 0.7)], (8, 60),
                                      radius=[0.5, 0.45, 0.6, 0.55]),
                                ostem((-0.36, 0.1), 10835, 0.08, 1.4, 0.4, 2.0, [(0.8, 30, 150, 0.9, 0.65), (0.95, 24, 250, 1.0, 0.75)], (9, 20),
                                      radius=[0.4, 0.5, 0.6, 0.55])]),
    # The avenue's cypress (ref_cypress_01, _02): 17 m and 2.6 m through, even, a single point.
    "ccypress_0": cypress(10911, 15.6, 0.2, 62, 2.3),
    # A tall one, 21 m, leaning a little from the foot and grown back upright, a second lower point beside the first.
    "ccypress_1": cypress(10922, 19.4, 0.24, 70, 2.5, lean=(0.05, 1.2), gnarl=0.01, tops=[(0.86, 16.0, 40.0, 0.62, 1.4)]),
    # The old one (ref_cypress_13, _14): 15 m, wider (3.4 m) and less regular, lumps standing out, split at the top.
    "ccypress_2": cypress(10933, 13.4, 0.28, 60, 2.4, ang=(27.0, 15.0), gaps=0.08, vary=(0.6, 1.25), shape=lambda u: flame(u, 0.8, 0.5, 0.3),
                          tops=[(0.8, 20.0, 110.0, 0.75, 1.5), (0.86, 18.0, 290.0, 0.6, 1.4)], leaves=dict(count=8, start=0.22, angle=20, size=(1.7, 2.4))),
    # The parasol (ref_stonepine_01, _19): 14 m, the trunk leaning and curved back, forking at 8 m, 13 m across.
    "umbrella_0": umbrella(11011, 10.0, 0.33, 0.7, 9, 5.6, lean=(0.14, 2.4), tops=[(0.82, 30.0, 70.0, 0.62, 1.8), (0.84, 26.0, 250.0, 0.6, 1.9)]),
    # A tall straight one of a pinewood's edge (ref_stonepine_00, _14): 17 m, clear to 11 m, the crown 12 m across.
    "umbrella_1": umbrella(11022, 13.4, 0.36, 0.74, 9, 5.2, lean=(0.04, 0.6), gnarl=0.02, tops=[(0.83, 26.0, 160.0, 0.6, 1.9)]),
    # The old broad one (ref_stonepine_06, _30): 13 m and 15 m across, a stout trunk leaning well over, forking low
    # into heavy limbs, the crown low and wide.
    "umbrella_2": umbrella(11033, 8.6, 0.42, 0.62, 10, 6.4, lean=(0.2, 4.4), gnarl=0.04, ang=(56, 48), fscale=[-3.0, 0.15, -0.4, 0.4],
                           tops=[(0.8, 34.0, 20.0, 0.6, 1.8), (0.83, 28.0, 200.0, 0.62, 2.0)]),
}

# Sizes the check holds them to: (height, crown width) ranges.
SIZE_OK = {"olivetree": ((4.5, 7.3), (4.0, 6.6)), "ccypress": ((14, 22.5), (2.0, 3.8)), "umbrella": ((12, 18.5), (10, 16.5))}
# Below the first height nothing is further than the second from the foot (see the conventions above).
CLEAR_OK = {"olivetree": (1.4, 1.5), "ccypress": (30.0, 2.3), "umbrella": (bo.CLEAR, 2.2)}


def olive_flute(seed):
    """An olive bole's section: its radius round the trunk, about -1..1 (bw.flute_shape's place): two, three and
    five ribs, each tree's set its own way round."""
    ph = np.random.default_rng(seed).uniform(0, 2 * math.pi, 3)
    return lambda th: 0.5 * np.cos(2 * th + ph[0]) + 0.34 * np.cos(3 * th + ph[1]) + 0.26 * np.cos(5 * th + ph[2])


class MedTree(bft.FjordTree):
    """FjordTree, with the olive built as build_woodtrees.py's broadleaves on a ribbed, wrung bole, the stone pine
    as build_fjord_trees.py's pines, and the cypress in a way of its own (cypress())."""

    def __init__(self, P, lod="full", kit=None):
        super().__init__(P, lod, kit)
        if P["kind"] == "cypress":  # a column's shading normals stand out from its trunk, not from one middle point
            ty = np.array([s[0] for s in self.sk[0]["secs"]])
            self.centre = lambda y: np.array([np.interp(y, ty[:, 1], ty[:, 0]), y, np.interp(y, ty[:, 1], ty[:, 2])])

            def cn(p):
                p = np.asarray(p, float)
                d = p - self.centre(p[1])
                d[1] = 0.0
                n = float(np.linalg.norm(d))
                return bo.unit((d / n if n > 1e-4 else np.zeros(3)) + UP * 0.4)
            self.cn = cn
        if P["kind"] == "pine":  # the parasol: no card lower than `depth` under the top of the leaf (a flat dark ceiling over bare limbs)
            ys = np.array([lf[0][1] for b in self.sk for lf in b["leaves"]])
            self.P = dict(P, floor=max(P["floor"], float(np.percentile(ys, 97)) - P.get("depth", 2.6)))

    def wood(self, b, sides, keep=None, v0=None):
        P = self.P
        if P["kind"] != "olive" or b["level"]:
            return super().wood(b, sides, keep, v0)
        # An olive's bole is shorter than build_oak.py's root flare is high (its rings would overrun the fork): its
        # own rings, one between each two sections, swollen towards the ground.
        pts, rad = [s[0] for s in b["secs"]], [s[2] for s in b["secs"]]
        if self.lod == "far":
            pts, rad = [pts[0], pts[-1]], [rad[0], rad[-1]]
        elif self.lod == "full":
            pp, rr = [pts[0]], [rad[0]]
            for i in range(1, len(pts)):
                pp += [_mix(pts[i - 1], pts[i], 0.5), pts[i]]
                rr += [_mix(rad[i - 1], rad[i], 0.5), rad[i]]
            pts, rad = pp, rr
        rad = [r * (1 + P["flare"] * math.exp(-max(float(q[1]), 0.0) / 0.35) + 0.12 * math.exp(-max(float(q[1]), 0.0) / 1.0)) for q, r in zip(pts, rad)]
        if self.lod != "far":  # a shoulder over the fork (the limbs leave within the bole's rim, which stood open as a cut stump)
            pts, rad = pts + [pts[-1] + bo.unit(pts[-1] - pts[-2]) * 0.4 * rad[-1]], rad + [0.45 * rad[-1]]
        start = self.rng.uniform(0, 1)
        self.bark(b, pts, rad, sides, max(self.K["vper"] * rad[len(rad) // 2] / 0.36, 0.5), start)
    def skeleton(self, P):
        sk = super().skeleton(P)
        if P["kind"] == "pine":  # the parasol: what grew down out of the layer of leaf is lifted back into it
            ys = np.array([lf[0][1] for b in sk for lf in b["leaves"]])
            low = float(np.percentile(ys, 97)) - P.get("depth", 2.6)
            o = sk[0]["secs"][-1][0]
            for b in sk:
                if b["level"] == 0:
                    continue
                secs = []
                for p, R, r in b["secs"]:
                    k = 1.0 if b["level"] > 1 else float(bp.smoothstep(0.35, 0.7, math.hypot(p[0] - o[0], p[2] - o[2]) / P["length"][1]))
                    q = np.array(p, float)
                    q[1] = max(q[1], _mix(q[1], low - (0.7 if b["level"] == 1 else 0.25), k))
                    secs.append((q, R, r))
                b["secs"] = secs
                b["leaves"] = [(np.array([p[0], max(p[1], low + 0.1), p[2]]), R, e) for p, R, e in b["leaves"]]
        crown = P.get("crown")
        if crown:  # a pruned tree: the crown drawn to the size it is kept at, (width, height), from the fork up
            spots = np.array([lf[0] for b in sk for lf in b["leaves"]])
            fork = min(float(b["secs"][-1][0][1]) for b in sk if b["level"] == 0)
            mid = 0.5 * (spots.min(0) + spots.max(0))
            card = 0.9 * P["leaves"]["size"][1]  # (how far the cards stand beyond their spots)
            kx = (crown[0] * 0.5 - card) / (0.5 * max(float(np.ptp(spots[:, 0])), float(np.ptp(spots[:, 2]))))
            ky = (crown[1] - card - fork) / (float(spots[:, 1].max()) - fork)

            def moved(p):
                t = float(bp.smoothstep(fork - 0.3, fork + 1.0, p[1]))
                q = np.array(p, float)
                q[0], q[2] = mid[0] * t + (p[0] - mid[0] * t) * _mix(1.0, kx, t), mid[2] * t + (p[2] - mid[2] * t) * _mix(1.0, kx, t)
                if p[1] > fork:
                    q[1] = fork + (p[1] - fork) * ky
                return q
            for b in sk:
                b["secs"] = [(moved(p), R, r) for p, R, r in b["secs"]]
                b["leaves"] = [(moved(p), R, e) for p, R, e in b["leaves"]]
        return sk

    def bark(self, b, pts, rad, sides, vper, v0, vs=None, e1=None, a0=0.0):
        P = self.P
        if P["kind"] == "olive" and b["level"] == 0 and self.lod == "full" and P.get("flute"):
            saved = bw.flute_shape
            bw.flute_shape = olive_flute(P["seed"] + int(1000 * abs(float(pts[0][0]))))
            try:
                pts = [np.asarray(p, float) for p in pts]
                ln = sum(float(np.linalg.norm(q - p)) for p, q in zip(pts, pts[1:]))  # (the ribs die away into the fork)
                return bw.tube_fluted(self.mb, pts, rad, sides, self.K["bark"], vper,
                                      lambda s: P["flute"] * (0.5 + 0.5 * math.exp(-max(s, 0.0) / 1.5)) * (1 - 0.85 * float(bp.smoothstep(0.6 * ln, ln, s))),
                                      twist=P.get("spiral", 0.0), v0=v0, vs=vs, e1=e1, a0=a0)
            finally:
                bw.flute_shape = saved
        return super().bark(b, pts, rad, sides, vper, v0, vs=vs, e1=e1, a0=a0)

    def build_once(self):
        kind = self.P["kind"]
        if kind == "cypress":
            return self.cypress()
        if kind == "pine":
            return self.parasol_far() if self.lod == "far" else bat.AlpineTree.build_once(self)
        if self.lod == "far":
            return self.olive_far()
        if self.lod == "mid":  # (its cards from the cells of whole sprays: the small-leaved one, stretched over a twig, stood as a paddle)
            K = self.K
            self.K = dict(K, canopy=BOUGHS[1])
            try:
                return bw.WoodTree.build(self)
            finally:
                self.K = K
        return bw.WoodTree.build(self)

    def slab(self, base, ax, side, h, w, rect, v0=0.2):
        """A card showing a cell from v0 up (without the bare stalk at its foot, which hung under the crown as a leg)."""
        f = (0, 1) if self.rng.random() < 0.5 else (1, 0)
        pts = [base - side * w / 2, base + side * w / 2, base + ax * h + side * w / 2, base + ax * h - side * w / 2]
        bu.quad_out(self.mb, pts, [bp.cell_uv(rect, f[0], v0), bp.cell_uv(rect, f[1], v0), bp.cell_uv(rect, f[1], 1.0), bp.cell_uv(rect, f[0], 1.0)], self.cn)

    def parasol_far(self):
        """The stone pine's far twin: the trunk as a few rings, the stoutest limbs as light tubes and the rest as
        strips of bark (the spokes: they are what shows under the crown); the leaf as one shallow slab: four upright
        walls crossed through its middle from the leaf's floor to its top, each of two cards side by side (one, 13 m
        by 4, drew the heads out sideways), two rings of upright cards round them facing out (the rim's lumps, and
        no wall is ever seen alone), and a card laid over each limb's leaf, sinking a little to the rim (the
        ceiling, from below)."""
        P, sk, rng = self.P, self.sk, self.rng
        trunk = sk[0]
        n = len(trunk["secs"]) - 1
        self.wood(trunk, 5, keep=sorted({0, n // 3, (2 * n) // 3, n}))
        limbs = sorted((i for i, b in enumerate(sk) if b["level"] == 1 and len(self.spots_of(i))), key=lambda i: -sk[i]["secs"][0][2])
        for k, i in enumerate(limbs):
            if k < 3:
                self.wood(sk[i], 3, keep=[0, len(sk[i]["secs"]) // 2, len(sk[i]["secs"]) - 1])
            else:
                self.ribbon(sk[i])
        spots = np.array([lf[0] for b in sk for lf in b["leaves"]])
        c = 0.5 * (np.percentile(spots, 3, axis=0) + np.percentile(spots, 97, axis=0))
        lo, hi = P["floor"], float(np.percentile(spots[:, 1], 97)) + 2.0
        rad = float(np.percentile(np.hypot(spots[:, 0] - c[0], spots[:, 2] - c[2]), 90)) + 1.6
        az = rng.uniform(0, math.pi)
        mass = lambda: MASS[int(rng.integers(len(MASS)))]
        for k in range(4):
            side = np.array([math.cos(az + k * math.pi / 4), 0.0, math.sin(az + k * math.pi / 4)])
            for sg in (-0.5, 0.5):
                self.slab(np.array([c[0], lo, c[2]]) + side * sg * rad * 0.96, UP, side, (hi - lo) * rng.uniform(0.9, 1.0), rad * 1.12, mass())
        for ring, count, kh in ((0.72, 9, 0.8), (0.38, 5, 1.0)):  # (the rim's a little lower than the middle: a dome)
            for k in range(count):
                a = az + (k + rng.uniform(0.2, 0.8)) * 2 * math.pi / count
                out = np.array([math.cos(a), 0.0, math.sin(a)])
                w = 2 * math.pi * ring * rad / count * 1.5
                self.slab(np.array([c[0], lo, c[2]]) + out * ring * rad * rng.uniform(0.9, 1.08), bo.unit(UP + out * 0.15), np.cross(UP, out),
                          (hi - lo) * kh * rng.uniform(0.85, 1.0), w, mass())
        for i in sorted(limbs, key=lambda i: -len(self.spots_of(i))):
            pts = self.spots_of(i)
            if len(pts) < 3 or len(self.mb.tris) + 2 > self.limit:
                continue
            m = pts.mean(0)
            out = np.array([m[0] - c[0], 0.0, m[2] - c[2]])
            out = bo.unit(out) if np.linalg.norm(out) > 0.5 else np.array([1.0, 0.0, 0.0])
            tan = np.cross(UP, out)
            h, w = float(np.ptp((pts - m) @ out)) + 1.4, float(np.ptp((pts - m) @ tan)) + 1.6
            ax = bo.unit(out - UP * 0.12)
            m = c + (m - c) * min(1.0, (rad - 0.5 * h) / max(float(np.linalg.norm(m - c)), 1e-3))  # (within the walls)
            self.slab(np.array([m[0], lo + rng.uniform(0.7, 0.6 * (hi - lo)), m[2]]) - ax * 0.5 * h, ax, tan, h, w, mass())
        return self.mb

    def olive_far(self):
        """The olive's far twin in a hundred triangles: the stems to their forks, each limb as a strip of bark; the
        crown's body as three upright cards crossed through its middle, as wide and as high as the leaf stands (a
        whole crown small, CANOPY: full from any side, never a card edge on); then for each branch one card standing
        where its leaf is, the branches with the most leaf first: the full tree's lumpy outline."""
        sk, rng = self.sk, self.rng
        for b in sk:
            if b["level"] == 0:
                self.wood(b, 4, keep=[0, len(b["secs"]) - 1])
        for b in sk:
            if b["level"] == 1:
                if b["secs"][0][2] >= 0.14:  # (an old tree's great limbs: a strip would leave its bole a stump)
                    self.wood(b, 3, keep=[0, len(b["secs"]) - 1])
                else:
                    self.ribbon(b)
        spots = np.array([lf[0] for b in sk for lf in b["leaves"]])
        c = 0.5 * (np.percentile(spots, 4, axis=0) + np.percentile(spots, 96, axis=0))
        lo, hi = max(float(spots[:, 1].min()) - 0.5, self.P["floor"]), float(spots[:, 1].max()) + 0.75
        rad = float(np.percentile(np.hypot(spots[:, 0] - c[0], spots[:, 2] - c[2]), 88)) + 0.75
        az = rng.uniform(0, math.pi)
        for k in range(3):
            side = np.array([math.cos(az + k * math.pi / 3), 0.0, math.sin(az + k * math.pi / 3)])
            bu.card(self.mb, rng, np.array([c[0], lo, c[2]]) + side * rng.normal(0, 0.1 * rad), UP, side, hi - lo, 2 * rad * rng.uniform(0.95, 1.05), CANOPY, self.cn, 0.0, None)
        boughs = sorted((i for i, b in enumerate(sk) if b["level"] == 2), key=lambda i: -len(self.spots_of(i)))
        for i in boughs:
            if len(self.mb.tris) + 2 > self.limit:
                break
            pts = self.spots_of(i)  # (standing, not along the branch: a slanted card that size stood as a blade)
            if len(pts) < 2:
                continue
            m = pts.mean(0)
            out = np.array([m[0] - c[0], 0.0, m[2] - c[2]])
            out = bo.unit(out) if np.linalg.norm(out) > 0.3 else np.array([1.0, 0.0, 0.0])
            ax = bo.unit(UP + out * 0.35 + rng.normal(0, 0.12, 3))
            h = float(np.clip(np.ptp(pts[:, 1]) + 1.3, 1.4, 2.2))
            a = rng.uniform(0, math.pi)
            side = np.cross(UP, out) * math.cos(a) + out * math.sin(a)
            side, w = bo.unit(side - ax * float(side @ ax)), h * rng.uniform(0.85, 1.05)
            base = m - ax * 0.5 * h
            base[1] = max(base[1], self.P["floor"] + 0.5 * w * abs(float(side[1])))
            bu.card(self.mb, rng, base, ax, side, h, w, CANOPY, self.cn, 0.0, None)
        return self.mb

    # ---- the cypress
    def column(self, tiers, k_rad, cards):
        """The column's body as tiers of upright cards crossed through the trunk, each a length of the whole column
        (CYP_MASS) as wide as the plumes stand there and standing well into the next; the pointed top (CYP_TOP)
        above them."""
        P, rng = self.P, self.rng
        spots = np.array([lf[0] for b in self.sk for lf in b["leaves"]])
        floor = P["floor"]
        apex = float(spots[:, 1].max()) + 0.9
        tip = P["tip"] * (1.0 if self.lod == "full" else 1.15)
        hi = apex - 0.6 * tip
        step = (hi - floor) / tiers
        rad_top = 0.0
        for t in range(tiers):
            y0, y1 = floor + t * step, min(floor + (t + 1.35) * step, hi + 0.15 * tip)
            band = spots[(spots[:, 1] >= y0 - 0.3 * step) & (spots[:, 1] <= y1)]
            if len(band) < 3:
                continue
            c0, c1 = self.centre(y0), self.centre(y1)
            mid = self.centre(0.5 * (y0 + y1))
            rad = (float(np.percentile(np.hypot(band[:, 0] - mid[0], band[:, 2] - mid[2]), 80)) + 0.45) * k_rad
            rad_top = rad
            ax = bo.unit(c1 - c0)
            az = rng.uniform(0, math.pi)
            for k in range(cards):
                a = az + k * math.pi / cards
                side = np.array([math.cos(a), 0.0, math.sin(a)])
                rect = CYP_MASS[int(rng.integers(len(CYP_MASS)))]
                bu.card(self.mb, rng, c0, ax, side, float(np.linalg.norm(c1 - c0)), 2 * rad * rng.uniform(0.95, 1.08) / 0.8, rect, self.cn, 0.0, None)
        c0 = self.centre(apex - tip)
        c0[1] = apex - tip
        az = rng.uniform(0, math.pi)
        for k in range(cards):
            a = az + k * math.pi / cards
            side = np.array([math.cos(a), 0.0, math.sin(a)])
            bu.card(self.mb, rng, c0, UP, side, tip, max(2 * rad_top / 0.84, 1.2) * rng.uniform(0.95, 1.05), CYP_TOP, self.cn, 0.0, None)
        return apex

    def plume(self, p, R, apex, k=1.0, cross=True):
        """A branch's end at p as a tall card standing up, a little out of the column and along its branch, and a
        second across it; no taller than the column's top allows, so that it ends in a point."""
        P, rng = self.P, self.rng
        d = np.asarray(p, float) - self.centre(p[1])
        d[1] = 0.0
        n = float(np.linalg.norm(d))
        out = d / n if n > 1e-3 else np.array([1.0, 0.0, 0.0])
        ax = bo.unit(UP + out * 0.05 + R[:, 1] * 0.3 + rng.normal(0, 0.05, 3))
        h = rng.uniform(*P["leaves"]["size"]) * k
        h = min(h, 0.8 + 0.5 * max(0.0, apex - 0.4 - p[1]))
        rect = CYP_PLUMES[int(rng.integers(len(CYP_PLUMES)))]
        w = h * bo._aspect(rect)
        base = np.asarray(p, float) - ax * 0.38 * h
        base[1] = max(base[1], P["floor"])
        a = rng.uniform(0, math.pi)
        tan = np.cross(UP, out)
        s0 = tan * math.cos(a) + out * math.sin(a)
        s0 = bo.unit(s0 - ax * float(s0 @ ax))
        for side in ([s0, np.cross(ax, s0)] if cross else [s0]):
            if len(self.mb.tris) + 2 > self.limit:
                return
            bu.card(self.mb, rng, base, ax, side, h, w, rect, self.cn, 0.0, None)

    def cypress(self):
        P, rng, sk, lod = self.P, self.rng, self.sk, self.lod
        trunk = sk[0]
        n = len(trunk["secs"]) - 1
        if lod == "full":
            self.wood(trunk, P["segments"][0])
        elif lod == "mid":
            self.wood(trunk, 5, keep=[0, 1, 2])
        else:  # (only its foot shows)
            self.wood(trunk, 4, keep=[0, 1])
        spots = [(lf[0], lf[1]) for b in sk if b["level"] == 1 for lf in b["leaves"]]
        dist = lambda s: float(np.hypot(*(s[0] - self.centre(s[0][1]))[[0, 2]]))
        if lod == "full":
            apex = self.column(P["tiers"], P["heart"], 2)
            for i in rng.permutation(len(spots)):
                self.plume(spots[i][0], spots[i][1], apex)
        elif lod == "mid":
            apex = self.column(P["tiers"], P["heart"] * 1.12, 3)
            for i in rng.permutation(len(spots)):
                self.plume(spots[i][0], spots[i][1], apex, k=1.2, cross=False)
        else:
            apex = self.column(P["tiers"], P["heart"] * 1.3, 4)
            # the plumes that stand furthest out, a few from each stretch of the height: the outline's lumps
            room = (self.limit - len(self.mb.tris)) // 2
            bands = 8
            ys = np.array([s[0][1] for s in spots])
            edges = np.linspace(ys.min(), ys.max() + 1e-3, bands + 1)
            pick = []
            for lo, hi in zip(edges, edges[1:]):
                band = sorted((s for s in spots if lo <= s[0][1] < hi), key=dist, reverse=True)
                pick.append(band)
            k = 0
            while room > 0 and any(pick):
                band = pick[k % bands]
                k += 1
                if band:
                    s = band.pop(0)
                    self.plume(s[0], s[1], apex, k=1.3, cross=False)
                    room -= 1
        return self.mb


def species(name):
    return name.rsplit("_", 1)[0]


def kit(sp):
    if sp == "ccypress":
        return dict(atlas=sp, bark=BARK, boughs=CYP_PLUMES, sprays=CYP_PLUMES, tips=CYP_PLUMES, canopy=CYP_MASS[0], mass=CYP_MASS, vper=bo.VPER, limits=LIMITS[sp])
    if sp == "umbrella":
        return dict(atlas=sp, bark=BARK, boughs=BOUGHS, sprays=SPRAYS, tips=[TIPS[0]], canopy=CANOPY, mass=MASS, vper=bo.VPER, limits=LIMITS[sp])
    return dict(atlas=sp, bark=BARK, boughs=BOUGHS, sprays=SPRAYS, tips=TIPS, canopy=CANOPY, mass=[CANOPY], vper=bo.VPER, limits=LIMITS[sp])


def tree(name, suf=""):
    return MedTree(HABITS[name], LOD[suf], kit(species(name)))


PLANTS = {name + suf: (species(name), (lambda name=name, suf=suf: tree(name, suf).build()), LIMITS[species(name)][suf]) for name in HABITS for suf in LOD}
# The models these replace (build_more.py's, in its atlas "med"), for the lineup.
OLD = ["olive_0", "olive_1", "cypress_0", "cypress_1", "stonepine_0", "stonepine_1"]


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
        clear, most = CLEAR_OK[species(name)]
        full = None
        for suf in LOD:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + suf + ".glb"))
            pos = bu.accessor(j, b, j["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
            low = pos[pos[:, 1] < clear]
            reach = float(np.hypot(low[:, 0], low[:, 2]).max())
            h, sx, sz = float(pos[:, 1].max()), float(np.ptp(pos[:, 0])), float(np.ptp(pos[:, 2]))
            full = full or (h, max(sx, sz))
            same = abs(h - full[0]) < 0.12 * full[0] and abs(max(sx, sz) - full[1]) < 0.25 * full[1]  # (a twin is its tree's size)
            good = reach < most and h0 <= h <= h1 and w0 <= max(sx, sz) <= w1 and same
            print("%-18s height %.1f m  crown %.1f x %.1f m  below %.1f m nothing beyond %.2f m of the foot%s" % (
                name + suf, h, sx, sz, min(clear, h), reach, "" if good else "   FAIL: size or clear bole"))
            ok = ok and good
    print("med trees checks passed" if ok else "med trees checks FAILED")
    return ok


def colours():
    for name in HABITS:
        c = bo.model_colour(name, species(name), LEAF_CELLS[species(name)])[0]
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in c)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def render_row(names, out, res=(2400, 1300), gap=2.0, samples=24, az=-90, el=3.0, lens=85, fill=1.0, old=()):
    """A row of models side by side with a 1.8 m figure. old: names of the models these replace (build_more.py's
    olive_, cypress_, stonepine_), drawn with their own atlas."""
    import bpy
    bp.reset_scene()
    saved = bu.PLANTS
    bu.PLANTS = dict(saved, **PLANTS, **{n: ("med", None, 0) for n in old})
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
        bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.26, 0.22, 0.12, 1)  # (dry grass and clay)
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
            lim = LIMITS[species(name)]
            for suf in LOD:
                mb = finish_plant(tree(name, suf).build())
                assert len(mb.tris) <= lim[suf] or os.environ.get("NOBUDGET"), (name + suf, len(mb.tris), "over the triangle budget")
                bp.export_model(name + suf, species(name), mb)
                print("  %s%s: %d triangles" % (name, suf, len(mb.tris)))
            print("%s: height %.1f m, crown %.1f x %.1f m" % ((name,) + measure(name)))
    if "check" in what and not check(names):
        sys.exit(1)
    if "colours" in what:
        colours()
    if "previews" in what:
        row = [n for n in HABITS if sel(n)]
        render_row(row + (OLD[::2] if not names else []), os.path.join(PREV, "med_trees_lineup.png"), res=(3400, 1000), old=OLD)
        for sp in SPECIES:
            if not names or sp in names:
                render_row(["%s_1%s" % (sp, s) for s in LOD], os.path.join(PREV, sp + "_lods.png"), res=(1800, 1100))


if __name__ == "__main__":
    main()
