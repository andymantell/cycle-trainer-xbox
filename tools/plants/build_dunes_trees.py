# build_dunes_trees.py - the Dunes stage's pines at their real size (the Schoorlse Duinen, North Holland), grown as
# build_fjord_trees.py grows the Fjords' and build_lapland_trees.py Lapland's: the Corsican/Austrian black pine
# planted on the dunes a century ago (Pinus nigra: corsican_0..2) and the Scots pine as it grows out on the open
# Dutch dunes and heath (Pinus sylvestris: dunescots_0..2). Three habits of each, each with two lighter twins of the
# same skeleton, NAME_mid and NAME_far, as the oaks have; drawn instanced near the trail (Scenery::treeLayer), the
# far twin standing in away from it and the impostors beyond. They are to take the place of build_schoorl.py's
# blackpine_ and scotspine_ (which stay, for an A/B).
#
# The skeletons are grown by build_oak.py's grow(), a Python port of EZ-Tree's branching model
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js), and meshed by build_woodtrees.py's WoodTree (several
# stems from one stool) through build_rotorua_trees.py's RotoruaTree (the budget fit), build_alpine_trees.py's
# AlpineTree (a broken top, dead stubs, the pines' lighter twins of big cards) and build_fjord_trees.py's FjordTree
# (a pine's bark in three stretches up the trunk). EZ-Tree has neither pine: both start from its pine_medium preset
# (src/lib/presets/pine_medium.json) by way of build_rotorua_trees.py's radiata, build_alpine_trees.py's arolla and
# build_fjord_trees.py's Scots pine, whose habit function pine() is used as it is, imported (limbs given by hand,
# three levels, the needles only at the twigs' ends). What was changed from reference photographs, and why, is said
# at each habit. EZ-Tree is MIT licensed (Copyright (c) 2024 Daniel Greenheck; the full notice is in build_oak.py's
# and build_woodtrees.py's headers). Only the algorithm and the parameters' ideas are taken: none of EZ-Tree's
# images is used.
#
# The references (iNaturalist, Dutch observations, CC BY / CC0; Wikimedia Commons photographs of the Schoorl dunes
# themselves) are listed in game/assets/plants/CREDITS.md. What they show:
#   black pine   16-24 m in the plantations (Schoorlse Duinen (03), (08), (09)): a near-straight trunk, slim for its
#                height, nearly black against the sky (dark grey plates between black furrows; no orange anywhere),
#                bare for its lower half to two thirds but for dead grey limbs, thin and broken short; then a high,
#                dark, fairly dense crown, as broad at its top as at its foot or broader, rounded to flat on top and
#                uneven: heavy limbs standing out level and turning up, each carrying its leaf at its end as a
#                thick dark mass, the limbs' wood and the sky showing between them. One in three leans. Open grown
#                (ref_blackpine_00, _09) the same crown comes half way down. The needles in pairs, 8-15 cm (twice a
#                Scots pine's), stiff, dark green without blue, crowded forward round stout pale-budded shoots:
#                heavy bottle brushes that stand up at the limbs' ends (ref_blackpine_09, _12).
#   Scots pine   9-15 m out on the dunes and the heath (ref_dunescots_00, _12, _13, _15, _21): never a pole. A
#                stout crooked trunk that leans, or forks low into two or three; a few heavy crooked limbs rising
#                and levelling out, bare for most of their length; the leaf in flat plates at their ends, which
#                together make a broad flat-topped umbrella (_12), a crown blown to one side on a leaning stem
#                (_15, _00) or a low broad dome as wide as it is high on several stems (_21). Bark orange-red and
#                flaking on the upper trunk and the limbs, grey-brown plates low; blue-green short needles.
#
# The black pine's cards are our own, painted from the references in the style of build_alpine_trees.py's arolla
# (stout upturned shoots, each ending in a brush), an atlas "corsican" in build_oak.py's layout (the bark strip at
# x 0-96, the leaf cells). Its strip is in three parts as build_fjord_trees.py's Scots pine's, each the Poly Haven
# scan pine_bark (CC0) with nearly all its colour taken out and darkened: the lower trunk's deep grey plates, a
# darker stretch above them, the thin dark grey-brown bark of the upper trunk and limbs. It is drawn full size close
# up (bark_strips.py). The Scots pines are new skeletons only: they wear build_fjord_trees.py's "nordpine" atlas.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_dunes_trees.py              # textures + models + check
#     python3 -I tools/plants/build_dunes_trees.py textures     # only the atlas
#     python3 -I tools/plants/build_dunes_trees.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_dunes_trees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_dunes_trees.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_dunes_trees.py previews     # the Cycles lineup and each species' weights
#     python3 -I tools/plants/build_dunes_trees.py models corsican_1 dunescots   # a model's or a species' name narrows it
#
# Output (relative to the repo root):
#     game/assets/models/{corsican,dunescots}_{0,1,2}{,_mid,_far}.glb
#     game/assets/plants/textures/corsican_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/dunes_trees_lineup.png, <species>_lods.png
#
# Conventions as build_oak.py: Y up, metres, origin at the base, one mesh / one primitive, material "plant:<atlas>"
# (corsican_: "plant:corsican"; dunescots_: "plant:nordpine"), nothing but the trunk (or the stems) below 2.2 m
# (CLEAR), no card or branch below a habit's floor (2.4 m, as the Fjords'). Fixed seeds: deterministic. Real height:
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
import build_rotorua as brt  # noqa: E402  (_tri, _noise)
import build_rotorua_trees as brtt  # noqa: E402  (_extent)
import build_alpine_trees as bat  # noqa: E402  (_tone)
import build_fjord_trees as bft  # noqa: E402  (FjordTree; the Scots pine's habit, kit and strip layout)
from build_plants import Canvas, finish_cards, rgb  # noqa: E402
from build_utah import _mix, finish_plant, paint_bark  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
CLEAR, LOD, UP = bo.CLEAR, bo.LOD, bo.UP
SPECIES = ["corsican", "dunescots"]
ATLAS = {"corsican": "corsican", "dunescots": "nordpine"}  # (the Scots pine wears the Fjords' atlas)
PAINTED = ["corsican"]  # the atlases this script paints
BARK, BOUGHS, SPRAYS, TIPS, CANOPY = bo.BARK, bo.BOUGHS, bo.SPRAYS, bo.TIPS, bo.CANOPY
LEAF_CELLS = BOUGHS + SPRAYS + TIPS + [CANOPY]
LIMITS = {"": 4500, "_mid": 1200, "_far": 150}
FLOOR = bft.FLOOR  # no card or branch lower than this (2.4 m)
# The black pine's strip in the nordpine's three parts (FjordTree.bark lays them: the lower trunk, a stretch above
# it, the upper trunk and every limb; a dead snag wears the lowest), each PINE_VPER metres up a 0.36 m trunk.
COR_LIMB, COR_MID, COR_PLATE, COR_VPER = bft.PINE_ORANGE, bft.PINE_TAWNY, bft.PINE_PLATE, bft.PINE_VPER
SCAN = {"corsican": "pine_bark"}
# The cells, as the nordpine's: branch ends with their brushes; CANOPY and TIPS[1] a whole bough of them, for the
# lighter twins' big cards.
MASS = [CANOPY, TIPS[1]]

# Black pine needles: in shade, in the sky's light, in the sun. A dark, full green with no blue in it (a Scots
# pine's are glaucous), the year's shoots a little yellower in the sun.
COR = (rgb(15, 27, 17), rgb(38, 60, 31), rgb(92, 116, 58))
COR_TWIG = (rgb(62, 54, 46), rgb(112, 98, 72))  # its shoots: stout, grey-brown, yellow-brown where young
COR_BUD = (rgb(150, 138, 112), rgb(196, 186, 160))  # the buds: big, pale and resinous


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def bark_corsican(cv, rng):
    # Three stretches of the pine scan, as the nordpine's, but a black pine's: thick grey plates, their faces paler
    # where the weather has silvered them, between deep black furrows on the lower trunk (ref_blackpine_15, _11);
    # darker and closer above; the upper trunk and the limbs in thin dark grey-brown scales (the scan with less of
    # its relief). No orange: nearly all the scan's own tint is taken out, a trace of brown left on the thin bark.
    for rect, cols, relief, grey, want in (
            (COR_PLATE, (rgb(26, 24, 23), rgb(84, 80, 76), rgb(140, 136, 130)), 1.0, 0.88, rgb(82, 78, 75)),
            (COR_MID, (rgb(26, 24, 22), rgb(74, 69, 65), rgb(122, 116, 110)), 0.9, 0.82, rgb(70, 65, 62)),
            (COR_LIMB, (rgb(30, 26, 23), rgb(72, 64, 58), rgb(116, 106, 96)), 0.65, 0.7, rgb(66, 59, 54))):
        paint_bark(cv, rng, rect, cols[0], cols[1], cols[2], 1.8, 0, 0.8, warm=rgb(86, 76, 68), plates=0.55)
        bu.scan_bark(cv, rect, SCAN["corsican"], COR_VPER, 2 * math.pi * 0.36, relief=relief)
        bat._tone(cv, rect, grey, want)
    s = _sub(COR_PLATE)  # the plates' faces silvered, the furrows left black
    g = (bp.smoothstep(0.3, 1.5, brt._noise(rng, COR_PLATE, 2.0, 3)) * bp.smoothstep(-0.2, 0.8, cv.hgt[s]))[..., None] * 0.3
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(146, 144, 140) - cv.rgb[s]) * g, 0, 1)
    bat._tone(cv, COR_PLATE, 0.0, rgb(82, 78, 75))


def brush(cv, rng, rect, p, a, ln, lit, hb, r=30.0, cols=COR, bud=True):
    """One black pine shoot's end, seen from the side (after build_alpine_trees.py's arolla brush): a stout shoot
    from p along a, its last three quarters clothed in long stiff needles in pairs (r: their length, twice a Scots
    pine's), standing forward round it and splaying further back: a heavy bottle brush, a pale bud at its end."""
    d = bu._dir(a)
    e = p + d * ln
    bu._twig(cv, rng, p, e, 3.6, 2.4, COR_TWIG[0], COR_TWIG[1], nseg=4, wig=0.03)
    n = int(ln * 2.3)
    for layer in range(2):
        for k in range(n):
            f = 0.24 + 0.76 * (k + rng.random()) / n
            q = p + d * ln * f + rng.normal(0, 1.1, 2)
            ang = a + rng.normal(0, 0.95 - 0.5 * f)  # (forward at the tip, splaying further back)
            t = q + bu._dir(ang) * r * rng.uniform(0.65, 1.2) * (0.8 + 0.3 * math.sin(math.pi * f))
            if not (bu._inside(t, rect, 3) and bu._inside(q, rect, 3)):
                continue
            c = brt._tri(cols, lit * (0.45 if layer == 0 else 1.0) * rng.uniform(0.4, 1.3)) * rng.uniform(0.9, 1.1)
            cv.capsule(q, t, 0.95, 0.38, c * 0.8, c * 1.15, hamp=0.9, rough=0.55, shade=0.12, hbase=hb + layer)
    if bud:  # (the year's shoot ends in a bud: big, pale)
        cv.capsule(e, e + d * 3.5, 1.7, 1.0, COR_BUD[0], COR_BUD[1], hamp=1.2, rough=0.6, hbase=hb + 2.2)


def _fan(cv, rng, rect, ranks, r, stem=0.16, older=(0.42, 0.58, 0.74), tip=0.3, turn=0.8):
    """A black pine bough: a stout branch from the cell's foot forking into ranks of shoots that turn up, the hinder
    rank the longer and in shade; each shoot ends in a big brush and carries the older years' brushes back along it,
    standing out to left and right in turn (a black pine keeps its needles four years: the shoots are clothed for
    half their length, bare grey-brown wood only below). The outline is a spiky row of shoot ends, never a round
    clump. ranks: (how many shoots, how far up the cell, how wide the fan, how much light), the hindmost first."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    mid = foot + bu._dir(rng.normal(0, 0.08)) * h * stem
    bu._twig(cv, rng, foot, mid, 5.6, 4.4, COR_TWIG[0], COR_TWIG[1], wig=0.03)
    for rank, (n, reach, fan, shade) in enumerate(ranks):
        shoots = []
        for k in range(n):
            a = ((k / (n - 1) - 0.5) * 2 * fan if n > 1 else 0.0) + rng.normal(0, 0.07)
            ln = h * reach * rng.uniform(0.82, 1.05) * (1 - 0.28 * (abs(a) / max(fan, 0.3)) ** 2)
            ln = min(ln, (w * 0.5 - r - 6) / max(abs(math.sin(a * turn)), 0.2), (h * (1 - stem) - r - 8) / max(math.cos(a * turn), 0.2))
            shoots.append((abs(a), a, ln))
        shoots.sort(key=lambda t: -t[0])  # (the outer, lower ones first: the upright middle ones stand before them)
        for i, (_, a, ln) in enumerate(shoots):
            lit = shade * float(np.clip(0.4 + 0.6 * (1 - abs(a) / 1.3) + rng.normal(0, 0.1), 0.2, 1.0))
            d = a * turn
            bu._twig(cv, rng, mid, mid + bu._dir(d) * ln, 3.8, 2.6, COR_TWIG[0] * 0.9, COR_TWIG[1] * 0.9, wig=0.04)
            hb = 0.6 * rank + 0.4 * i / n
            for j, f in enumerate(older):
                da = (-1 if (i + j) % 2 else 1) * rng.uniform(0.35, 0.65) - 0.3 * d
                brush(cv, rng, rect, mid + bu._dir(d) * ln * (f - 0.12), d + da, ln * 0.24, lit * (0.5 + 0.4 * f), hb, r * 0.9, bud=False)
            brush(cv, rng, rect, mid + bu._dir(d) * ln * (1 - tip), d * 0.75, ln * tip, min(1.0, lit * 1.15), hb + 0.3, r, bud=rank > 0 or len(ranks) == 1)
    if rng.random() < 0.6:  # a cone: egg-shaped, yellow-brown, standing out from the old wood
        c = mid + bu._dir(rng.normal(0, 0.6)) * h * 0.14
        cv.capsule(c, c + bu._dir(rng.uniform(1.2, 2.2) * (1 if rng.random() < 0.5 else -1)) * 12, 6.5, 4.0, rgb(112, 92, 60), rgb(160, 134, 88), hamp=2.0,
                   rough=0.8, hbase=2.5)


def paint_corsican(cv, rng):
    """The black pine's cells: a whole bough small and dense in the two MASS cells (the lighter twins' big cards), a
    bough's end in the big cells, a branch's in the middle ones, and one shoot with two side shoots seen close."""
    for rect in MASS:
        h = rect[3] - rect[1]
        _fan(cv, rng, rect, [(14, 0.78, 1.25, 0.5), (10, 0.6, 1.05, 0.85), (5, 0.4, 0.7, 1.0)], h * 0.062, older=(0.4, 0.54, 0.68, 0.8), tip=0.24)
    for rect in BOUGHS:
        _fan(cv, rng, rect, [(11, 0.76, 1.2, 0.55), (8, 0.57, 1.0, 0.9), (4, 0.36, 0.6, 1.0)], 27.0)
    for rect in SPRAYS:
        _fan(cv, rng, rect, [(7, 0.74, 1.0, 0.6), (4, 0.5, 0.65, 1.0)], 29.0, stem=0.14)
    _fan(cv, rng, TIPS[0], [(3, 0.78, 0.5, 0.95)], 38.0, stem=0.08, older=(0.5, 0.7), tip=0.36)


PAINT = {"corsican": (bark_corsican, paint_corsican, 10401)}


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
# ---- black pine: build_fjord_trees.py's pine() (EZ-Tree's pine_medium by way of the radiata and the arolla: limbs
# given by hand, three levels, the leaf at the twigs' ends), made the plantation tree of the Schoorl dunes. Changed
# from the fjord's forest pine (nordpine_0): the trunk slimmer for its height and straighter (gnarl .012 -> .008;
# one habit leans from the foot and grows back upright); twice as many limbs set on it, from a quarter of its
# height, of which all below the live crown (`dead`: 62-68% of the trunk) are dead stubs, where the Scots pine has
# two or three snags; the live limbs stouter (krad 1.25 below, 1 at the top), straighter (gnarl .26 -> .17), leaving
# level (92 degrees, 50 at the top) and lifted more at their ends (the force on the limbs -1.2 -> -2.0), and as long
# at three quarters of the crown's height as at its foot (`shape`), so that the crown is broad-shouldered and flat
# or rounded on top, not an egg; set singly round the trunk, unevenly long (lvary), one in seven missing: the old
# model's crown was level tiers of cards, which read as a stylised stack of plates. The leaf: two branches to a
# limb, not three, and only on its outer half (start .42 -> .5), so that each limb carries one heavy mass at its
# end and the wood and the sky show between the limbs (a first try, with more and bigger cards and a body of leaf
# about the trunk, made the crown one solid ball); the cards a little smaller (1.05-1.4 m) and laid flatter (flat
# .5 -> .75): plates of upturned brushes. The far twin's tiers are drawn in (far_pct) so that the limbs' own cards
# make its outline. The bark all grey-black: `plate` is the share of the height in deep plates.
def crown(u, shoulder=0.72, top=0.55):
    """A limb's length (of the longest) at u up the live crown: growing to the shoulder, drawing in to `top` above."""
    return _mix(0.72, 1.0, bp.smoothstep(0.0, shoulder, u)) if u < shoulder else _mix(1.0, top, ((u - shoulder) / (1 - shoulder)) ** 1.6)


def corsican(seed, h, r, n, reach, dead, lo=0.26, shape=crown, lean=(0.0, 0.0), gnarl=0.008, lop=None, **kw):
    live = lambda u: shape(float(np.clip((lo + (0.97 - lo) * u - dead) / (0.97 - dead), 0.0, 1.0)))  # (the stubs below take the foot's)
    kw = dict(dict(ang=(92, 50), shape=live, gaps=0.14, gnarl=gnarl, lgnarl=0.17, lean=lean, lop=lop, krad=lambda u: 1.25 - 0.25 * u, plate=0.5, dead=dead,
                   core=0.0, trunk=0.86, lvary=(0.7, 1.2), fscale=[-2.0, -2.0, -0.6, 0.4], up_bias=[0, 0.0, 0.3, 0.3], children=[0, 2, 2],
                   start=[0, lo, 0.5, 0.3], flat=0.75, card_lift=(0.4, 0.25),
                   leaves=dict(count=4, start=0.4, angle=42, size=(1.05, 1.4), tips=0.08, boughs=0.7, bent=0.0), far_tiers=3, far_pct=60, far_over=(0.0, 0.15)), **kw)
    return bft.pine(seed, h, r, lo, n, reach, **kw)


# ---- the dunes' Scots pine: the same pine(), and build_fjord_trees.py's old open-grown tree (nordpine_1: a stout
# trunk, its leader long gone, heavy crooked limbs and two turned up in the leader's place), made the wind-shaped
# tree of the Dutch dunes and heath. Changed: 9-13 m, not 18; the trunk more crooked (gnarl .05 -> .09 and more)
# and leaning (6-12 degrees at the foot), or two stems from the foot; fewer limbs (5-8), leaving steeply (56-40
# degrees, not 92-50: they rise out of the fork) and then let go (the force on the limbs -1.2 -> +0.5: they level
# off towards their ends), the lowest the longest (`shape`), so that their ends come to one height; the branches
# only on a limb's outer half (start .42 -> .58) and shorter, the cards smaller (0.95-1.3 m): the leaf is one
# broad flat-topped layer of plates, an umbrella, with the bare orange limbs under it. One habit's crown is blown
# to one side (`wide`), on a stem that leans the same way.
def scots(seed, h, r, lo, n, reach, **kw):
    kw = dict(dict(ang=(56, 40), shape=lambda u: 1.0 - 0.4 * u, lgnarl=0.3, gnarl=0.09, krad=lambda u: 1.5 - 0.4 * u, trunk=1.0, hi=0.82, plate=0.4, gaps=0.0,
                   broken=0.84, far_tiers=2, lvary=(0.85, 1.12), start=[0, lo, 0.58, 0.3], fscale=[-2.0, 0.5, -0.6, 0.4], up_bias=[0, 0.0, 0.3, 0.3],
                   length=[h, reach, reach * 0.4, reach * 0.24], leaves=dict(count=4, start=0.45, angle=42, size=(0.95, 1.3), tips=0.08, boughs=0.7, bent=0.0)), **kw)
    return bft.pine(seed, h, r, lo, n, reach, **kw)


HABITS = {
    # The plantation's tree: 16 m, straight, bare to 10 m but for dead stubs, a rounded head above.
    "corsican_0": corsican(10415, 12.6, 0.17, 24, 3.0, 0.68, shape=lambda u: crown(u, 0.6, 0.6)),
    # 20 m, leaning from the foot and growing back upright, the crown flat on top.
    "corsican_1": corsican(10422, 17.8, 0.21, 26, 3.2, 0.66, lean=(0.075, 0.6), gnarl=0.014, shape=lambda u: crown(u, 0.8, 0.75)),
    # The tall one: 24 m, bare to 14 m, a broad-shouldered crown on heavy limbs.
    "corsican_2": corsican(10433, 22.4, 0.26, 28, 3.7, 0.62, shape=lambda u: crown(u, 0.66, 0.5)),
    # The heath's umbrella (ref_dunescots_12): 12 m, a stout crooked leaning trunk forking at 4-5 m into heavy limbs
    # that rise and spread, the leaf in one broad flat-topped layer.
    "dunescots_0": scots(10541, 8.4, 0.3, 0.5, 7, 5.2, lean=(0.11, 2.4), tops=[(0.78, 40.0, 70.0, 0.55, 1.9), (0.82, 34.0, 240.0, 0.6, 2.1)]),
    # The wind's tree (ref_dunescots_15, _00): 10 m, the stem leaning well over, the crown blown out to leeward.
    "dunescots_1": scots(10552, 7.2, 0.25, 0.42, 6, 4.4, lean=(0.26, 0.0), gnarl=0.1, wide=0.25, broken=0.86, tops=[(0.8, 46.0, 200.0, 0.6, 1.8)],
                         fscale=[-0.4, 0.5, -0.6, 0.4]),
    # The low broad dome (ref_dunescots_21): 9 m, two stout crooked stems from one foot leaning apart, as wide as it
    # is high.
    "dunescots_2": scots(10563, 5.8, 0.24, 0.45, 6, 3.8, gnarl=0.14, plate=0.3, flare=0.3, tops=[(0.8, 34.0, 100.0, 0.6, 1.8)],
                         stems=[dict(at=(0.14, 0.02), seed=10563, lean=0.14),
                                dict(at=(-0.15, -0.03), seed=10567, lean=0.4, length=[5.0, 3.6, 3.6 * 0.4, 3.6 * 0.24], radius=[0.2, 0.34, 0.5, 0.5])]),
}

# Sizes the check holds them to: (height, crown width) ranges.
SIZE_OK = {"corsican": ((15, 25.5), (4, 13)), "dunescots": ((8, 15.5), (5.5, 15))}
# The fjord species whose bark a species here is laid as (FjordTree.bark knows them by their atlases' names).
BARK_AS = {"corsican": "nordpine"}


class DunesTree(bft.FjordTree):
    """FjordTree, with the black pine's bark laid as the nordpine's: three stretches up the trunk, the limbs in the
    third, the dead stubs in the first."""

    def bark(self, b, pts, rad, sides, vper, v0, vs=None, e1=None, a0=0.0):
        K = self.K
        if K["atlas"] not in BARK_AS:
            return super().bark(b, pts, rad, sides, vper, v0, vs=vs, e1=e1, a0=a0)
        self.K = dict(K, atlas=BARK_AS[K["atlas"]])
        try:
            return super().bark(b, pts, rad, sides, vper, v0, vs=vs, e1=e1, a0=a0)
        finally:
            self.K = K


def species(name):
    return name.rsplit("_", 1)[0]


def kit(sp):
    return dict(bft.kit("nordpine"), atlas=ATLAS[sp])


def tree(name, suf=""):
    return DunesTree(HABITS[name], LOD[suf], kit(species(name)))


PLANTS = {name + suf: (ATLAS[species(name)], (lambda name=name, suf=suf: tree(name, suf).build()), LIMITS[suf]) for name in HABITS for suf in LOD}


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
    print("dunes trees checks passed" if ok else "dunes trees checks FAILED")
    return ok


def colours():
    for name in HABITS:
        c = bo.model_colour(name, ATLAS[species(name)], LEAF_CELLS)[0]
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
        bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.2, 0.19, 0.11, 1)  # (dune grass and moss on sand)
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
        for sp in PAINTED:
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
                bp.export_model(name + suf, ATLAS[species(name)], mb)
                print("  %s%s: %d triangles" % (name, suf, len(mb.tris)))
            print("%s: height %.1f m, crown %.1f x %.1f m" % ((name,) + measure(name)))
    if "check" in what and not check(names):
        sys.exit(1)
    if "colours" in what:
        colours()
    if "previews" in what:
        row = [n for n in HABITS if sel(n)]
        render_row(row, os.path.join(PREV, "dunes_trees_lineup.png"), res=(3000, 1000))
        for sp in SPECIES:
            if not names or sp in names:
                render_row(["%s_1%s" % (sp, s) for s in LOD], os.path.join(PREV, sp + "_lods.png"), res=(1800, 1100))


if __name__ == "__main__":
    main()
