# build_savanna_trees.py - the Savanna stage's two thorn trees at their real size (Kenya's bushed grassland: the
# Mara, Laikipia, Nairobi National Park), grown as build_med_trees.py grows Tuscany's and build_sakura_trees.py the
# cherry valley's: the umbrella thorn (Vachellia tortilis: tortilis_0..2, 7, 9 and 11.5 m, each wider than it is
# high) and the fever tree (Vachellia xanthophloea: yfever_0..2, 14, 18 and 22 m). Three habits of each, each with
# two lighter twins of the same skeleton, NAME_mid and NAME_far, as the oaks have; drawn instanced near the trail
# (Scenery::treeLayer), the far twin standing in away from it and the impostors beyond. They are to take the place
# of build_wild.py's acacia_0..2 (5-6.6 m, round) and build_savanna.py's fevertree_0 (a pale single stalk under
# stacked plates), which stay, for an A/B.
#
# The skeletons are grown by build_oak.py's grow(), a Python port of EZ-Tree's branching model
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js), and meshed through build_woodtrees.py's WoodTree
# (several stems from one stool), build_rotorua_trees.py's RotoruaTree (the budget fit), build_alpine_trees.py's
# AlpineTree, build_fjord_trees.py's FjordTree and build_med_trees.py's MedTree (the olive's short ribbed bole: its
# own rings from the ground to the fork). EZ-Tree has neither tree. Both start from its oak_medium preset by way of
# build_oak.py's forked oak, build_sakura_trees.py's cherry and build_med_trees.py's olive (a short bole dividing
# into a few limbs given by hand, the leader tilted to be one of them, three levels). What a thorn tree needs
# besides is its flat top, and that is ours (SavannaTree.skeleton): the grown skeleton is drawn out to the crown's
# width and then pressed into layers, see "geometry" below. EZ-Tree is MIT licensed (Copyright (c) 2024 Daniel
# Greenheck; the full notice is in build_oak.py's and build_woodtrees.py's headers). Only the algorithm and the
# parameters' ideas are taken: none of EZ-Tree's images is used.
#
# The references (iNaturalist, observations from Kenya and elsewhere in Africa, CC BY / CC0) are listed in
# game/assets/plants/CREDITS.md. What they show, and what was taken from each:
#   umbrella thorn
#     ref_tortilisb_34   the type: 6-7 m, a single dark trunk that forks at 1.5-2 m into five or six straight limbs
#                        fanning up and out at 30-60 degrees like an umbrella's ribs, forking as they go; the leaf
#                        one thin, perfectly flat plate at their ends, 1.7x as wide as the tree is high, its upper
#                        side bristling with twig ends, the sky through it everywhere (tortilis_0).
#     ref_tortilis_03    Kenya, a roadside: 8-9 m, the trunk leaning and forking low, the limbs long and bare,
#                        black against the sky; a thin parasol, gently domed, in two or three overlapping flat
#                        plates, each limb's own (tortilis_1: the plates' steps).
#     ref_tortilisb_07, _08  two or three stems from one foot leaning apart (07), or a short stout trunk forking
#                        at a metre (08); the crown a low dome, flat on top, 1.3-1.6x as wide as high, denser
#                        than 34's, its underside level, the limbs within it dark (the dome's rise, the density).
#     ref_tortilis_00    Amboseli, an old giant: 11-12 m and half as wide again, a massive dark trunk forking low
#                        into heavy crooked limbs, the crown a broad flattened dome made of many separate flat
#                        pads at slightly different heights, olive green above, deep shade beneath (tortilis_2).
#     ref_tortilisb_37   a young tree: zig-zag branchlets, the leaf only in small tufts along them (the cards'
#                        twigs: every node a turn, a tuft at each).
#     ref_tortilisb_20, _29, _31  the bark: grey-brown, in long narrow interlacing ridges with dark fissures
#                        between, on an old trunk stringy and twisted (20); dark in the crown's shade (the strip:
#                        the Poly Haven scan bark_willow_02, darkened and browned; the bole's ribs and twist).
#     ref_tortilisb_26, _35, _36  the leaf: bipinnate and tiny (2-3 cm, the leaflets a millimetre or two), in
#                        tufts at the nodes of slender zig-zag twigs with white paired thorns; grey-green to
#                        olive, fine as mist, the twigs showing through (the cells: a tuft is three or four
#                        feathers a few pixels long; white thorns at the nodes; a ragged, wispy edge).
#   fever tree
#     ref_fever_00, _01  Nairobi NP, the type: 15-20 m and as wide or wider, a stout trunk forking low (2-4 m)
#                        into several thick limbs, or two or three stems from one foot, that spread in a vase
#                        (25-40 degrees off the plumb), yellow against the sky, fork again and again into a fine
#                        tracery and end in many small wispy pads of leaf that sweep up along their branches
#                        and run together into a broad, broken, flat-topped canopy, more sky than leaf, every
#                        limb showing through it (yfever_1; the vase, the loose pads).
#     ref_fever_04, _11  the pads from the side, close: each a few metres across and under a metre deep, level,
#                        feathery, the twigs' ends standing a little above; tier over tier with clear air
#                        between (the pads' depth, the side cells' outline).
#     ref_fever_12, _15  a younger tree, 13-15 m: one trunk, the limbs' vase already as wide as high, the pads
#                        small and many (yfever_0).
#     ref_fever_19, _20, _21  old trees, 20 m and more: a stout trunk, leaning, forking at 3-5 m into heavy
#                        spreading limbs; the crown broader than high, flat, in bold separate tiers (yfever_2).
#     ref_fever_05       a grove from within: tall bare yellow limbs, the leaf all at the top.
#     ref_fever_06, _13, _14, _16  the bark: smooth, powdery, sulphur yellow to yellow-green, on the trunk and on
#                        every limb to the twigs (16: the limbs are yellow against a blue sky to their ends),
#                        with fine horizontal lines, small brown flecks and scars (the strip: the Poly Haven
#                        scan fever_tree_bark, which is a darker green, brought to that yellow-green and dusted).
#     ref_fever_09       an old trunk: flaking to dark brown and black in patches low down (a few brown flakes
#                        in the strip; the dark lower trunk itself is not modelled: one strip, see below).
#     ref_fever_18       the leaf: bipinnate, 4-7 cm, of a fresher green than the umbrella thorn's, in tufts on
#                        slender twigs with long straight white thorns (the cells: longer feathers, fewer).
#
# The cards and barks are our own, painted from the references. An atlas each ("tortilis", "yfever"): the bark
# strip at x 0-96, as build_oak.py's; two fans of zig-zag twigs seen from above or below (PADS: the cards laid
# level, 1.1-1.8 m), four slices of a flat layer of leaf seen from the side (SIDES: level and bristling on top,
# wispy beneath, drawn in at the ends: the cards that stand in a pad, 1.6-3 m wide; a level card alone is a line
# from the trail), two single twigs (TIPS) and a dense fan for the lighter twins' big cards (CANOPY).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_savanna_trees.py              # textures + models + check
#     python3 -I tools/plants/build_savanna_trees.py textures     # only the atlases
#     python3 -I tools/plants/build_savanna_trees.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_savanna_trees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_savanna_trees.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_savanna_trees.py previews     # the Cycles lineup (with the old models) and each species' weights
#     python3 -I tools/plants/build_savanna_trees.py models tortilis_1 yfever   # a model's or a species' name narrows it
#
# Output (relative to the repo root):
#     game/assets/models/{tortilis,yfever}_{0,1,2}{,_mid,_far}.glb
#     game/assets/plants/textures/{tortilis,yfever}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/savanna_trees_lineup.png, <species>_lods.png
#
# Conventions as build_oak.py: Y up, metres, origin at the base, one mesh / one primitive, material "plant:<atlas>".
# Fixed seeds: deterministic. Real height: the game must not stretch them. Unlike the woods' trees these are not
# cleared to 2.2 m: an umbrella thorn forks at 1-2.5 m and its limbs are a little out by head height (below 1.6 m
# nothing is further than 1.6 m from the foot, and no leaf is lower than 3 m); a fever tree's limbs leave above
# 2 m. Triangles as the oaks': 4500 / 1200 / 150.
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
import build_fjord_trees as bft  # noqa: E402  (habit())
import build_med_trees as bmt  # noqa: E402  (MedTree: the short ribbed bole)
from build_plants import Canvas, finish_cards, rgb  # noqa: E402
from build_utah import _mix, finish_plant, paint_bark  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
LOD, UP = bo.LOD, bo.UP
SPECIES = ["tortilis", "yfever"]
BARK = bo.BARK
PADS = [(96, 0, 560, 400), (560, 0, 1024, 400)]  # a fan of twigs from above (a card laid level, 1.1-1.8 m)
SIDES = [(96, 400, 560, 560), (560, 400, 1024, 560), (96, 560, 560, 720), (560, 560, 1024, 720)]  # a flat layer from the side
TIPS = [(96, 720, 400, 1024), (400, 720, 704, 1024)]  # a twig or two
CANOPY = (704, 720, 1024, 1024)  # a dense fan, for the lighter twins' big level cards
LEAF_CELLS = PADS + SIDES + TIPS + [CANOPY]
LIMITS = {"": 4500, "_mid": 1200, "_far": 150}
SCAN = {"tortilis": "bark_willow_02", "yfever": "fever_tree_bark"}
SIDE_TOP = 0.86  # how far up a side cell its level top stands

# The umbrella thorn's leaf: in shade, in the sky's light, in the sun: grey-green to olive.
TOR = (rgb(28, 36, 23), rgb(68, 80, 48), rgb(116, 126, 76))
TOR_TWIG = (rgb(52, 42, 34), rgb(104, 88, 70))     # dark grey-brown wood, the young twigs red-brown
# The fever tree's: a fresher, yellower green; its twigs the bark's own yellow-green.
FEV = (rgb(44, 62, 26), rgb(104, 128, 50), rgb(158, 174, 82))
FEV_TWIG = (rgb(124, 122, 54), rgb(178, 172, 84))
THORN = rgb(226, 222, 204)


# ----------------------------------------------------------------------------------------------
# painting: the barks
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def bark_tortilis(cv, rng):
    # Grey-brown, in long narrow interlacing ridges, the fissures dark (ref_tortilisb_20, _29, _31): the willow scan
    # (grey, in interlaced ridges), browned and darkened: a trunk under its own crown stands in shade.
    paint_bark(cv, rng, BARK, rgb(40, 32, 26), rgb(96, 82, 66), rgb(140, 124, 104), 4.0, 0.25, 0.7, warm=rgb(110, 88, 64))
    bu.scan_bark(cv, BARK, SCAN["tortilis"], bo.VPER, 2 * math.pi * 0.36)
    s = _sub(BARK)
    cv.rgb[s] = np.clip(cv.rgb[s] * (1 - 0.3 * bp.smoothstep(0.2, 1.4, -cv.hgt[s]))[..., None], 0, 1)  # (the fissures darker)
    bat._tone(cv, BARK, 0.35, rgb(98, 84, 68))


def bark_yfever(cv, rng):
    # Smooth and powdery, sulphur yellow to yellow-green, with fine level lines and small brown flecks
    # (ref_fever_06, _13): the fever tree scan, which is a dull dark green, brought to that colour (most of its
    # own tint taken out first: scaled as it is, its patches stood olive), then dusted paler in drifts (the powder)
    # and a little greener in others, and flaked brown here and there (ref_fever_09).
    paint_bark(cv, rng, BARK, rgb(150, 150, 62), rgb(186, 180, 82), rgb(208, 202, 110), 2.0, 0, 0.06, warm=rgb(204, 190, 92))
    bu.scan_bark(cv, BARK, SCAN["yfever"], bo.VPER, 2 * math.pi * 0.36, relief=0.5)
    bat._tone(cv, BARK, 0.75, rgb(198, 188, 92))
    s = _sub(BARK)
    powder = bp.smoothstep(0.1, 1.5, brt._noise(rng, BARK, 2.0, 3))[..., None] * 0.4
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(214, 206, 126) - cv.rgb[s]) * powder, 0, 1)
    green = bp.smoothstep(0.5, 1.7, brt._noise(rng, BARK, 2.3, 2))[..., None] * 0.4
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(150, 160, 70) - cv.rgb[s]) * green, 0, 1)
    flake = bp.smoothstep(1.55, 2.0, brt._noise(rng, BARK, 1.7, 7, sy=0.5))[..., None] * 0.7
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(112, 88, 50) - cv.rgb[s]) * flake, 0, 1)
    bat._tone(cv, BARK, 0.0, rgb(198, 188, 92))
    cv.rough[s] = np.clip(cv.rough[s] + 0.05, 0, 1)


# ----------------------------------------------------------------------------------------------
# painting: the leaf
# ----------------------------------------------------------------------------------------------
def feather(cv, rng, p, a, L, lit, hb, cols, pairs):
    """One bipinnate leaf from p along a: a hair of a stalk L px long and `pairs` pairs of pinnae off it, each a
    narrow blade of leaflets too small to draw singly, standing forward, the shorter the nearer the leaf's end."""
    d = bu._dir(a)
    col = brt._tri(cols, lit * rng.uniform(0.8, 1.15)) * rng.uniform(0.93, 1.07)
    cv.capsule(p, p + d * L, 0.4, 0.3, col * 0.8, col * 0.9, hamp=0.5, rough=0.55, shade=0.1, hbase=hb)
    for k in range(pairs):
        f = (k + 0.6) / (pairs + 0.2)
        q = p + d * L * f
        ln = L * rng.uniform(0.36, 0.5) * (1 - 0.3 * f) * (3.0 / max(pairs, 3)) ** 0.3
        for s in (-1, 1):
            b = a + s * rng.uniform(0.7, 1.1)
            w = max(0.14 * ln, 0.52)
            cv.capsule(q, q + bu._dir(b) * ln, w, w * 0.6, col, col * 1.1, hamp=0.6, rough=0.5, shade=0.12, hbase=hb)


def tuft(cv, rng, p, a, L, lit, hb, S, n=None):
    """The leaves at a node: a few feathers standing off the twig any way, mostly forward and to the light."""
    for _ in range(n or int(rng.integers(S["tuft"][0], S["tuft"][1] + 1))):
        feather(cv, rng, p + rng.normal(0, 0.06 * L, 2), a + rng.normal(0, 0.9), L * rng.uniform(0.7, 1.15), lit, hb, S["cols"], S["pairs"])


def thorns(cv, rng, p, a, S):
    """The pair of straight white thorns at a node."""
    if rng.random() > S["thorn"][0]:
        return
    for s in (-1, 1):
        ln = S["thorn"][1] * rng.uniform(0.5, 1.2)
        cv.capsule(p, p + bu._dir(a + s * rng.uniform(0.9, 1.4)) * ln, 0.42, 0.25, THORN * 0.85, THORN, hamp=0.4, rough=0.5, shade=0.05, hbase=1.0)


def _zigzag(rng, rect, start, a, ln, wd, S, margin, sites, segs, stop=None, depth=0, f0=0.0, turn=0.0):
    """A twig from `start` heading a: a node every S["step"] px, a turn at each to one side and the other, forking;
    its nodes are put on `sites` (place, heading, how far out), its lengths on `segs`. stop(q): beyond this it ends;
    turn: it bends this much a node (radians: a twig that comes level)."""
    step = S["step"]
    n = max(2, int(ln / step))
    sg = 1 if rng.random() < 0.5 else -1
    p = np.array(start, float)
    for j in range(n):
        f = (j + 1) / n
        sg = -sg
        a += turn + rng.normal(0, 0.06)
        q = p + bu._dir(a + sg * S["zig"]) * step * rng.uniform(0.8, 1.2)
        if not bu._inside(q, rect, margin) or (stop is not None and stop(q)):
            break
        segs.append((p, q, wd * (1 - 0.65 * j / n), wd * (1 - 0.65 * f), depth > 0 or f > 0.5))
        out = f0 + (1 - f0) * f
        sites.append((q, a + sg * 1.0, out))
        if depth < 3 and f < 0.9 and rng.random() < S["fork"]:
            _zigzag(rng, rect, q, a + sg * rng.uniform(0.5, 1.0), (ln * (1 - f) + 4 * step) * rng.uniform(0.45, 0.9), wd * (1 - 0.65 * f) * 0.75, S, margin,
                    sites, segs, stop, depth + 1, out, turn)
        p = q
    return p


def _draw(cv, rng, S, L, sites, segs, lit_of, shade=0.4):
    """The twigs and their tufts: `shade` of the tufts behind the wood and dark, the rest over it, the lighter the
    higher lit_of(place) says they stand."""
    order = rng.permutation(len(sites))
    back = int(len(sites) * shade)
    for i in order[:back]:
        q, a, _ = sites[i]
        tuft(cv, rng, q, a, L, rng.uniform(0.05, 0.3), 0.0, S)
    tw = S["twig"]
    for p, q, wa, wb, young in segs:
        cv.capsule(p, q, max(wa, 0.9) * 0.5, max(wb, 0.8) * 0.5, tw[0], tw[1] if young else tw[0] * 1.25, hamp=1.2, rough=0.8, shade=0.25, hbase=0.6)
    for n, i in enumerate(order[back:]):
        q, a, _ = sites[i]
        thorns(cv, rng, q, a, S)
        tuft(cv, rng, q, a, L, float(np.clip(lit_of(q) + rng.normal(0, 0.13), 0.3, 1.0)), 1.2 + 1.5 * n / max(len(sites) - back, 1), S)


def fan(cv, rng, rect, S, L, mains, spread=1.0, lump=0.3, w0=2.6, bare=0.15, reach=(0.6, 0.98), dens=1.0):
    """A cell of thorn-tree leaf looked down on (or up at): `mains` zig-zag twigs from the cell's foot, fanned, each
    forking as it goes, no two as long; a tuft of tiny feather leaves and a pair of white thorns at every node from
    `bare` of the way out. More daylight than leaf, and the cell's edge is the twigs' own ends."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    m = 1.2 * L + 3
    inside = bo.outline(rect, m, lump, rng.uniform(0, 2 * math.pi, 2))
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    sites, segs = [], []
    seen = [False]

    def stop(q):
        if inside(q):
            seen[0] = True
            return False
        return seen[0]
    for k in range(mains):
        u = 0.0 if mains == 1 else k / (mains - 1) - 0.5
        a = 2 * u * spread + rng.normal(0, 0.07)
        ln = min(h * rng.uniform(*reach), (w * 0.5 - m - 2) / max(abs(math.sin(a)), 0.05)) * (1 - 0.1 * abs(u))
        seen[0] = False
        _zigzag(rng, rect, foot, a, ln, w0 * (1 - 0.3 * abs(u)), S, 2.0, sites, segs, stop)
    sites = [s for s in sites if s[2] > bare and bu._inside(s[0], rect, m) and rng.random() < dens]
    ys = [s[0][1] for s in sites]
    y0, y1 = min(ys), max(ys)
    _draw(cv, rng, S, L, sites, segs, lambda q: 0.45 + 0.55 * (y1 - q[1]) / max(y1 - y0, 1.0))


def layer(cv, rng, rect, S, L, stems=4, depth=0.5, lumps=0.07, fill=1.0):
    """A cell of a flat layer of leaf seen from the side: level on top (a little lumpy, the twigs' ends standing a
    few pixels above it), `depth` of the cell deep in its middle and drawn in to nothing at its two ends, wispy
    beneath. Twigs come up into it from the cell's foot, lean out to either side and come level under its top; the
    tufts crowd under the top and thin out downwards."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    m = 1.2 * L + 3
    x0, x1 = rect[0] + m, rect[2] - m
    ph = rng.uniform(0, 2 * math.pi, 3)
    y_top0 = rect[3] - SIDE_TOP * h

    def end(x):  # 0 at the cell's ends .. 1 over its middle
        u = (x - x0) / (x1 - x0)
        return float(np.clip(min(u, 1 - u) / 0.2, 0.0, 1.0)) ** 0.6

    def top(x):
        u = (x - x0) / (x1 - x0)
        return y_top0 + h * (lumps * (0.6 * math.sin(7 * u + ph[0]) + 0.4 * math.sin(17 * u + ph[1])) + lumps + 0.3 * (1 - end(x)))

    thick = lambda x: h * depth * (0.25 + 0.75 * end(x)) * (1 + 0.3 * math.sin(11 * (x - x0) / (x1 - x0) + ph[2]))
    sites, segs = [], []
    for k in range(stems):
        u = (k + rng.uniform(0.2, 0.8)) / stems
        start = np.array([_mix(x0 + 0.2 * w, x1 - 0.2 * w, u), rect[3] - 3.0])
        a = (u - 0.5) * 2.2 + rng.normal(0, 0.25)
        sg = 1 if a > 0 else -1
        _zigzag(rng, rect, start, a, h * 2.2, 2.4, S, 2.0, sites, segs, stop=lambda q: q[1] < top(q[0]) + 2 or not x0 < q[0] < x1, turn=sg * 0.16)
    area = sum(thick(x) for x in np.linspace(x0, x1, 40)) / 40 * (x1 - x0)
    for _ in range(int(fill * area / (L * L * 1.3))):  # the layer's own leaf: short twigs' ends standing up under the top
        x = rng.uniform(x0, x1)
        d = rng.random() ** 1.7
        q = np.array([x, top(x) + d * thick(x)])
        if not bu._inside(q, rect, m):
            continue
        a = rng.normal(0, 0.5)
        ln = S["step"] * rng.uniform(1.0, 2.2)
        r = q + bu._dir(a + math.pi) * ln
        if bu._inside(r, rect, 3):
            segs.append((r, q, 1.3, 0.9, True))
        sites.append((q, a, 1.0))
    keep = []
    for q, a, o in sites:  # (thinner the further under the top)
        d = (q[1] - top(q[0])) / max(thick(q[0]), 1.0)
        if bu._inside(q, rect, m) and (d < 1.0 or rng.random() < 0.18):
            keep.append((q, a, o))
    lit = lambda q: 0.95 - 0.6 * float(np.clip((q[1] - top(q[0])) / max(thick(q[0]), 1.0), 0, 1))
    _draw(cv, rng, S, L, keep, segs, lit, shade=0.35)
    for _ in range(int(w / 26)):  # twig ends standing above the top
        x = rng.uniform(x0 + 0.1 * w, x1 - 0.1 * w)
        q = np.array([x, top(x) + 2])
        e = q + bu._dir(rng.normal(0, 0.5)) * rng.uniform(4, 9)
        if bu._inside(e, rect, 3):
            cv.capsule(q, e, 0.5, 0.35, S["twig"][0], S["twig"][1], hamp=0.8, rough=0.8, shade=0.1, hbase=2.0)
            tuft(cv, rng, e, 0.0, L * 0.8, 0.95, 3.0, S, n=1)


# What differs between the two trees' leaf. An umbrella thorn's is 2-3 cm, in close tufts at every node of a
# sharply zig-zag twig, grey-green; a fever tree's 4-7 cm, of fewer, longer pinnae, fresher, more thinly set.
STYLE = {
    "tortilis": dict(cols=TOR, twig=TOR_TWIG, pairs=3, tuft=(2, 4), step=11.0, zig=0.42, fork=0.3, thorn=(0.5, 6.0)),
    "yfever": dict(cols=FEV, twig=FEV_TWIG, pairs=4, tuft=(2, 3), step=13.0, zig=0.3, fork=0.24, thorn=(0.4, 9.0)),
}


def paint_leaf(cv, rng, name):
    """The cells. On the cards these are laid on a pixel of a PADS cell is 3.5-4 mm, of a SIDES cell 5-6: an
    umbrella thorn's leaf is 7 px there, a fever tree's 12."""
    S = STYLE[name]
    L = {"tortilis": 7.5, "yfever": 12.0}[name]
    thin = name == "yfever"
    for rect in PADS:
        fan(cv, rng, rect, S, L, 7 if thin else 8, spread=1.12, lump=0.12, reach=(0.72, 1.0), dens=0.85 if thin else 0.8)
    for k, rect in enumerate(SIDES):
        layer(cv, rng, rect, S, L * 0.85, stems=3 + k % 2, depth=0.42 if thin else 0.5, fill=0.75 if thin else 1.05)
    for rect in TIPS:
        fan(cv, rng, rect, S, L * 1.4, 2, spread=0.45, lump=0.2, w0=2.8, bare=0.2)
    S2 = dict(S, step=S["step"] * 0.62, thorn=(0.0, 0.0))
    fan(cv, rng, CANOPY, S2, L * 0.6, 13, spread=1.1, lump=0.1, w0=1.9, bare=0.1, reach=(0.6, 1.0), dens=0.7 if thin else 0.75)


PAINT = {"tortilis": (bark_tortilis, 11101), "yfever": (bark_yfever, 11202)}


def build_textures(name):
    bark, seed = PAINT[name]
    rng = np.random.default_rng(seed)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    bark(cv, rng)
    paint_leaf(cv, rng, name)
    finish_cards(cv, name, 1.1)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
# Both trees: EZ-Tree's oak_medium by way of build_oak.py's forked oak, build_sakura_trees.py's cherry and
# build_med_trees.py's olive (a short bole dividing into a few limbs given by hand, the leader tilted to be one of
# them, three levels: limbs, boughs, twigs). What is changed, from the reference photographs:
#
# The flat top (ours; SavannaTree.skeleton). grow() makes a rounded crown whatever its angles. After it is grown,
# the skeleton is (1) drawn out sideways from the fork up to the crown's width (`crown`: an umbrella thorn is
# 1.3-1.8x as wide as it is high) and up to its height (a fever tree as a whole, so that the upper quarter of its
# leaf stands at the top; an umbrella thorn limb by limb, each from its own foot until its leaf stands at its
# plate: the ribs of an umbrella all reach the cloth), and (2) pressed into layers. A layer is a level top and a depth under it: a
# limb that grows up through its layer's top is bent over to run level just under it (as a real one does); a
# bough is drawn into the layer over its outer half, a twig over all but its foot, and every leaf spot lies
# within it. `tiers` says what a layer belongs to: "tree" (the umbrella thorn's one parasol: its top the tree's
# height, sinking `dome` metres to the rim), "limb" (each limb's own plate, set so many metres under the top:
# `steps`), or "bough" (the fever tree: each bough's leaf is its own pad, at the height that bough grew to; the
# tiers come of themselves, and the tree's own flat top caps the highest). A bough that would have to be drawn
# further than its own length to its plate is dropped, and a fever tree's pads below half its height (`bare`): the
# limbs are bare under the leaf.
#
# The leaf. No card follows its twig, as an oak's do. At every leaf spot a card lies level (PADS; tilted a few
# degrees any way, so that none is quite edge on), and on every twig stands a slice of the layer seen from the
# side (SIDES: 1.6-2.6 m wide, a third as high, its top at the layer's top). From below the level cards are the
# canopy, the sky between their twigs; from the side the standing ones are the plate's thin edge, bristling on
# top. The lighter twins: one level card to a twig and two crossed slices to a bough (mid); the far twin's parasol
# as build_med_trees.py's stone pine's (walls crossed through the plate, a ring facing out, level cards over them),
# a fever tree's pads gathered into two or three tiers a limb, each a level card and two crossed slices, its
# limbs kept as tubes and its boughs as strips of bark: the yellow limbs are the tree.
#
# Umbrella thorn. The bole 1.3-2.3 m and stout, ribbed and a little wrung (the olive's `flute` and `spiral`,
# less); four to seven limbs that leave at 28-58 degrees and run straight (gnarl .1; the force on them nil), 6-9 m
# long: an umbrella's ribs; boughs only on a limb's outer half (start .5), crooked (gnarl .3, a turn at every
# section: the zig-zag), six to a limb; four twigs to a bough, two or three cards to a twig and one at its end.
# The leaf only in the top 0.9-1.2 m. `steps`: how far under the top each limb's plate stands (tiers "limb").
# `limbs`: (place up the bole, angle, azimuth, length x, radius x).
def tortilis(seed, h, width, bole, r, reach, limbs, tilt=(30, 0), lean=(0.0, 0.0), dome=0.8, depth=1.0, **kw):
    P = bft.habit(
        seed=seed, levels=3, length=[bole, reach, reach * 0.42, reach * 0.22], radius=[r, 0.6, 0.55, 0.5], sections=[2, 8, 3, 2], segments=[9, 5, 3, 3],
        children=[len(limbs), 6, 4], angle=[0, 48, 58, 52], start=[0, 0.55, 0.5, 0.2], taper=[0.25, 0.72, 0.65, 0.8], gnarl=[0.08, 0.1, 0.3, 0.3],
        twist=[0.2, 0.1, 0.0, 0.0], limbs=limbs, leader=1.0, leader_tilt=tilt, fscale=[-1.0, 0.0, 0.6, 1.0], up_bias=[0, 0.0, 0.15, 0.1],
        flare=0.3, vary=0.2, lean=lean, floor=0.7 * bole, leaf_floor=0.3 * h, flute=0.12, spiral=0.5,
        leaves=dict(count=3, start=0.25, angle=50, size=(1.15, 1.6)), wall=(1.7, 2.6), walls=1.0,
        top=h, crown=width, dome=dome, depth=depth, tiers="tree", clear=(1.6, 1.6), kind="olive")
    P.update(kw)
    return P


# Fever tree (ref_fever_00, _01, _04, _11: a vase). A stout trunk forking low (2.4-3.2 m; or two stems from one
# foot, `stems`), smooth (no ribs), leaning a little, into five to seven thick limbs that leave at 24-42 degrees
# and run nearly straight (no force on them; gnarl .16) to the crown's rim, 11-18 m long: the limbs are stouter for
# their order than an oak's (radius .74 of the trunk's where they leave: a fever tree divides into near equals).
# They are bare for their lower half (start .46), then bear nine boughs each (44 degrees, turned up a little,
# crooked: gnarl .28), five twigs to a bough: trunk, limb, bough and twig are all yellow and all seen. The lengths
# are such that the skeleton as it grows is near the tree's height and width (the drawing out, below, is then
# slight, and the limbs keep their angles). What SavannaTree.skeleton does to it besides (tiers "bough"):
#   each limb is drawn out on its own, to the rim or as near it as it grew of the widest (`even`), and the whole
#     then to the crown's width: the crown is as wide as the tree is high;
#   `fan`: the crown is widest at its top and narrows downwards to this share of its width at the lowest leaf: a
#     bough that reaches out of that is drawn in to its limb (the low leaf stays by the limbs, the top spreads);
#   `bare`: a bough whose leaf would stand under this share of the height is gone;
#   `loose`: a bough's leaf is not one level pad: each twig's leaf stands where it grew, up to so far under or over
#     the bough's (the bough itself is not pressed level but rises as it grew), so that a pad is a handful of small
#     wisps at different heights that run into its neighbours';
#   `pitch`: and no card is quite level (the level cards and the standing slices tilt any way by about this,
#     radians): the leaf sweeps up along its branch, as in ref_fever_01.
# The leaf's upper 30 % (top_pct 70) is pressed under the tree's own gently domed top: a broken, lacy, flat canopy.
def yfever(seed, h, width, bole, r, reach, limbs, tilt=(22, 0), lean=(0.0, 0.0), dome=1.0, depth=0.6, **kw):
    P = bft.habit(
        seed=seed, levels=3, length=[bole, reach, reach * 0.27, reach * 0.14], radius=[r, 0.74, 0.55, 0.5], sections=[3, 9, 5, 3], segments=[9, 6, 3, 3],
        children=[len(limbs), 9, 5], angle=[0, 40, 44, 55], start=[0, 0.6, 0.46, 0.15], taper=[0.2, 0.78, 0.7, 0.8], gnarl=[0.03, 0.16, 0.28, 0.34],
        twist=[0.0, 0.1, 0.0, 0.0], limbs=limbs, leader=1.0, leader_tilt=tilt, fscale=[-1.0, 0.0, 0.0, 0.6], up_bias=[0, 0.0, 0.2, 0.15],
        flare=0.35, vary=0.3, lean=lean, floor=0.8 * bole, leaf_floor=0.3 * h, flute=0.0, spiral=0.0,
        leaves=dict(count=2, start=0.25, angle=50, size=(1.3, 1.8)), wall=(1.7, 3.0), walls=0.8,
        top=h, crown=width, dome=dome, depth=depth, tiers="bough", loose=(1.1, 0.6), bare=0.58, fan=0.5, pitch=0.22, top_pct=70, clear=(2.0, 1.9), kind="olive")
    P.update(kw)
    return P


def fstem(at, seed, lean, bole, r, reach, limbs, tilt, **kw):
    """One stem of a fever tree of several (build_woodtrees.py's `stems`)."""
    return dict(dict(at=at, seed=seed, lean=lean, length=[bole, reach, reach * 0.27, reach * 0.14], radius=[r, 0.74, 0.55, 0.5], limbs=limbs,
                     children=[len(limbs), 9, 5], leader_tilt=tilt), **kw)


HABITS = {
    # The type (ref_tortilisb_34): 7 m and 11.5 m across, a single trunk forking at 1.7 m into five straight limbs,
    # one thin flat plate.
    "tortilis_0": tortilis(11111, 6.8, 11.2, 1.7, 0.17, 5.4, [(0.66, 56, 200, 1.0, 0.8), (0.8, 50, 85, 1.0, 0.9), (0.9, 44, 320, 0.95, 0.95), (0.97, 36, 150, 0.9, 1.0)],
                           tilt=(30, 30), lean=(0.05, 1.0), dome=0.35, depth=0.85, leaves=dict(count=2, start=0.25, angle=50, size=(1.15, 1.6))),
    # A roadside tree (ref_tortilis_03, ref_tortilisb_08): 9 m and 14.5 m across, the trunk leaning, forking at
    # 2 m into six limbs; gently domed, the limbs' plates stepped a little one under another.
    "tortilis_1": tortilis(11122, 8.9, 14.2, 2.0, 0.25, 7.0, [(0.6, 58, 20, 1.0, 0.75), (0.74, 52, 250, 1.0, 0.85), (0.85, 46, 130, 1.0, 0.9), (0.93, 40, 320, 0.95, 0.95),
                                                             (0.98, 34, 200, 0.9, 1.0)],
                           tilt=(28, 70), lean=(0.16, 2.6), dome=0.9, depth=1.0, tiers="limb", steps=[0.0, 0.7, 0.0, 0.5, 0.2, 0.9]),
    # The old giant (ref_tortilis_00): 11.5 m and 17.5 m across, a massive trunk forking at 1.5 m into seven heavy
    # crooked limbs; a broad flattened dome of plates at three heights.
    "tortilis_2": tortilis(11133, 11.6, 18.4, 1.6, 0.42, 8.6, [(0.55, 60, 180, 1.0, 0.7), (0.68, 56, 300, 1.0, 0.75), (0.78, 50, 60, 1.0, 0.85), (0.87, 44, 240, 1.0, 0.9),
                                                              (0.93, 38, 120, 0.95, 0.9), (0.98, 30, 0, 0.9, 0.95)],
                           tilt=(24, 210), lean=(0.08, 0.4), dome=1.6, depth=1.2, tiers="limb", steps=[0.9, 1.9, 0.4, 1.3, 0.0, 0.7, 0.2],
                           gnarl=[0.1, 0.16, 0.3, 0.3], flare=0.3, flute=0.18, leaves=dict(count=3, start=0.25, angle=50, size=(1.3, 1.8))),
    # A younger fever tree (ref_fever_12, _15): 14 m and 14 m across, one trunk forking at 2.8 m into five limbs
    # that spread in a vase.
    "yfever_0": yfever(11211, 13.8, 14.0, 2.8, 0.25, 11.0, [(0.62, 40, 200, 0.85, 0.75), (0.76, 34, 75, 0.95, 0.85), (0.88, 30, 320, 1.0, 0.9), (0.97, 24, 250, 1.0, 1.0)],
                       tilt=(20, 130), lean=(0.03, 0.5), children=[4, 8, 4], bare=0.62),
    # The type (ref_fever_00, _01): 18 m and 17.5 m across, two stems from one foot leaning apart, each forking low
    # again and again.
    "yfever_1": yfever(11222, 17.8, 17.5, 3.0, 0.26, 14.6, [],
                       stems=[fstem((0.24, 0.0), 11222, 0.2, 3.0, 0.28, 14.6, [(0.6, 38, 20, 0.85, 0.75), (0.8, 32, 250, 0.95, 0.9), (0.95, 24, 140, 1.0, 1.0)], (20, 330)),
                              fstem((-0.22, 0.06), 11224, 0.24, 2.4, 0.24, 14.0, [(0.7, 38, 160, 0.9, 0.85), (0.94, 26, 290, 0.95, 1.0)], (22, 50))]),
    # An old tree (ref_fever_19, _20, _21): 22 m and 20 m across, a stout trunk (0.75 m), leaning, forking at 3.2 m
    # into six heavy spreading limbs; broad, flat.
    "yfever_2": yfever(11233, 21.8, 18.4, 3.2, 0.37, 18.0, [(0.55, 42, 170, 0.8, 0.7), (0.68, 38, 290, 0.9, 0.8), (0.8, 34, 50, 0.95, 0.85), (0.9, 28, 230, 1.0, 0.9),
                                                            (0.97, 24, 110, 1.0, 0.95)],
                       tilt=(20, 350), lean=(0.08, 3.6), dome=1.6, depth=0.7, gnarl=[0.05, 0.19, 0.28, 0.34], flare=0.45,
                       leaves=dict(count=2, start=0.25, angle=50, size=(1.5, 2.0)), wall=(2.0, 3.4)),
}

# Sizes the check holds them to: (height, crown width) ranges.
SIZE_OK = {"tortilis": ((6.5, 12.0), (10.0, 19.5)), "yfever": ((13.0, 22.8), (12.0, 21.0))}


def _softmin(y, top, s=0.4):
    return top - s * float(np.logaddexp(0.0, (top - y) / s))


def _softmax(y, low, s=0.3):
    return low + s * float(np.logaddexp(0.0, (y - low) / s))


def _dy_at(pts, dys, o):
    """The lift given to a branch (its sections `pts` as they grew, each moved up by `dys`) at the point of it
    nearest to o: what a branch that leaves it there starts with."""
    best, out = 1e9, 0.0
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        ab = b - a
        t = float(np.clip((o - a) @ ab / max(float(ab @ ab), 1e-9), 0.0, 1.0))
        d = float(np.linalg.norm(a + ab * t - o))
        if d < best:
            best, out = d, _mix(dys[i], dys[i + 1], t)
    return out


class SavannaTree(bmt.MedTree):
    """MedTree (its olive's bole: P["kind"] is "olive" for both of these), with a thorn tree's flat layers of leaf:
    the skeleton pressed into them (skeleton()), and the leaf laid as level cards and standing slices at every
    weight (build_once())."""

    def __init__(self, P, lod="full", kit=None):
        super().__init__(P, lod, kit)
        # The cards' shading normals: up and out from the fork, not from the middle of the leaf (which is in the plate).
        fork = np.mean([b["secs"][-1][0] for b in self.sk if b["level"] == 0], axis=0)
        self.cn = lambda p: bo.unit(bo.unit(np.asarray(p, float) - fork) * 0.7 + UP * 0.6)

    # ---- the skeleton, pressed flat
    def skeleton(self, P):
        sk = bft.FjordTree.skeleton(self, P)
        forks = np.array([b["secs"][-1][0] for b in sk if b["level"] == 0])
        fork, c = float(forks[:, 1].min()), forks.mean(0)
        # (1) drawn out to the crown's width, from the fork up
        spots = np.array([lf[0] for b in sk for lf in b["leaves"]])
        card = 0.75 * P["leaves"]["size"][1]
        H = P["top"] - 0.3  # (the cards stand a little over their spots)
        ky = (H - fork) / (float(np.percentile(spots[:, 1], P.get("top_pct", 85))) - fork)
        rad_of = lambda pts: float(np.percentile(np.hypot(pts[:, 0] - c[0], pts[:, 2] - c[2]), 99))
        kx = (P["crown"] * 0.5 - card) / rad_of(spots)
        kx_of = {}
        if P["tiers"] == "bough":  # a fever tree's limbs are drawn out one by one: each to the rim, or as near it as it grew of the widest
            lows = P.get("bare", 0.5) * P["top"]
            mine = {}
            for i, b in enumerate(sk):
                if b["level"] == 1:
                    pts = np.array([lf[0] for j in self._under(sk, i) for lf in sk[j]["leaves"]])
                    pts = pts[fork + (pts[:, 1] - fork) * ky >= lows] if len(pts) else pts  # (the leaf under `bare` goes, below)
                    if len(pts) > 3:
                        mine[i] = rad_of(pts)
            most = max(mine.values())
            for i, r in mine.items():
                k = (P["crown"] * 0.5 - card) * max(r / most, 0.3) ** P.get("even", 0.4) / r
                for j in self._under(sk, i):
                    kx_of[j] = k

        def wide(p, k=None):
            k = kx if k is None else k
            t = float(bp.smoothstep(fork - 0.2, fork + 2.0, p[1]))
            q = np.array(p, float)
            q[0], q[2] = c[0] + (p[0] - c[0]) * _mix(1.0, k, t), c[2] + (p[2] - c[2]) * _mix(1.0, k, t)
            return q
        # ... and up to its height: the leaf's upper side at the tree's top (what stands higher is bent over below)
        def high(p):
            q = np.array(p, float)
            q[1] = fork + (p[1] - fork) * ky if p[1] > fork else p[1]
            return q
        for i, b in enumerate(sk):
            b["secs"] = [(wide(p, kx_of.get(i)), R, r) for p, R, r in b["secs"]]
            b["leaves"] = [(wide(p, kx_of.get(i)), R, e) for p, R, e in b["leaves"]]
        if P["tiers"] == "bough":
            for b in sk:
                b["secs"] = [(high(p), R, r) for p, R, r in b["secs"]]
                b["leaves"] = [(high(p), R, e) for p, R, e in b["leaves"]]
        else:  # an umbrella's ribs: every limb is drawn up (or down) from its foot until its own leaf stands at its plate
            st = P.get("steps", [0.0])
            for k, i in enumerate(i for i, b in enumerate(sk) if b["level"] == 1):
                o = sk[i]["secs"][0][0]
                ys = [lf[0][1] for j in self._under(sk, i) for lf in sk[j]["leaves"]]
                want = H - (st[k % len(st)] if P["tiers"] == "limb" else 0.0)
                kl = float(np.clip((want - o[1]) / max(float(np.percentile(ys, 75)) - o[1], 0.5), 0.6, 2.4))
                for j in self._under(sk, i):
                    b = sk[j]
                    b["secs"] = [(np.array([p[0], o[1] + (p[1] - o[1]) * kl, p[2]]), R, r) for p, R, r in b["secs"]]
                    b["leaves"] = [(np.array([p[0], o[1] + (p[1] - o[1]) * kl, p[2]]), R, e) for p, R, e in b["leaves"]]
        if P["tiers"] == "bough" and P.get("fan"):  # the crown a fan, widest at its top: a bough that reaches out of it is drawn in to its limb
            rim, lows, e0 = P["crown"] * 0.5 - card, P.get("bare", 0.5) * P["top"], P["fan"]
            for i, b in enumerate(sk):
                if b["level"] != 2:
                    continue
                und = self._under(sk, i)
                pts = np.array([lf[0] for j in und for lf in sk[j]["leaves"]])
                if not len(pts):
                    continue
                o = b["secs"][0][0]
                rf, rm = float(np.hypot(o[0] - c[0], o[2] - c[2])), rad_of(pts)
                room = rim * _mix(e0, 1.0, float(bp.smoothstep(lows, H - 1.0, float(np.percentile(pts[:, 1], 70)))) ** 0.8)
                if rm > room and rm > rf + 0.5:
                    k = float(np.clip((room - rf) / (rm - rf), 0.3, 1.0))
                    sq = lambda p: np.array([o[0] + (p[0] - o[0]) * k, p[1], o[2] + (p[2] - o[2]) * k])
                    for j in und:
                        sk[j]["secs"] = [(sq(p), R, r) for p, R, r in sk[j]["secs"]]
                        sk[j]["leaves"] = [(sq(p), R, e) for p, R, e in sk[j]["leaves"]]
            # ... and the whole, which the limbs' lobes and the fan have left narrower, out to its width
            pts = np.array([lf[0] for b in sk for lf in b["leaves"]])
            pts = pts[pts[:, 1] >= lows]
            k2 = 2 * rim / max(float(np.ptp(np.percentile(pts[:, 0], [1, 99]))), float(np.ptp(np.percentile(pts[:, 2], [1, 99]))))
            for b in sk:
                b["secs"] = [(wide(p, k2), R, r) for p, R, r in b["secs"]]
                b["leaves"] = [(wide(p, k2), R, e) for p, R, e in b["leaves"]]
        # (2) pressed into layers
        spots = np.array([lf[0] for b in sk for lf in b["leaves"]])
        mid = 0.5 * (spots.min(0) + spots.max(0))
        rad = 0.5 * max(float(np.ptp(spots[:, 0])), float(np.ptp(spots[:, 2])))
        ph = np.random.default_rng(P["seed"] + 77).uniform(0, 2 * math.pi, 2)

        def dome(p):
            x, z = (p[0] - mid[0]) / rad, (p[2] - mid[2]) / rad
            return H - P["dome"] * min(x * x + z * z, 1.3) + 0.12 * P["dome"] * (math.sin(2.3 * x + ph[0]) + math.sin(2.7 * z + ph[1]))
        steps = P.get("steps", [0.0])

        def family():
            limb_of, bough_of = [-1] * len(sk), [-1] * len(sk)
            for i, b in enumerate(sk):
                j = i
                while j >= 0:
                    if sk[j]["level"] == 1:
                        limb_of[i] = j
                    elif sk[j]["level"] == 2:
                        bough_of[i] = j
                    j = sk[j]["parent"]
            return limb_of, bough_of, {i: steps[k % len(steps)] for k, i in enumerate(i for i, b in enumerate(sk) if b["level"] == 1)}
        limb_of, bough_of, step_of = family()
        if P["tiers"] != "bough":  # a bough that leaves its limb far under the plate is gone (the limbs are bare below it)
            gone = [i for i, b in enumerate(sk) if b["level"] == 2 and
                    dome(b["secs"][0][0]) - step_of.get(limb_of[i], 0.0) * (P["tiers"] == "limb") - b["secs"][0][0][1] > P["depth"] + 0.8 * b["length"]]
        else:  # a fever tree's limbs are bare below: a pad that would stand under `bare` of its height is gone
            gone = []
            for i, b in enumerate(sk):
                if b["level"] == 2:
                    ys = [lf[0][1] for j in self._under(sk, i) for lf in sk[j]["leaves"]]
                    if ys and float(np.percentile(ys, 70)) < P.get("bare", 0.5) * P["top"]:
                        gone.append(i)
        if gone:
            sk = brtt._prune(sk, [i for i in range(len(sk)) if i not in set(gone)])
            limb_of, bough_of, step_of = family()
        under = {}  # a bough's pad: the height its leaf grew to
        if P["tiers"] == "bough":
            for i, b in enumerate(sk):
                if b["level"] == 2:
                    ys = [lf[0][1] for j in self._under(sk, i) for lf in sk[j]["leaves"]]
                    under[i] = float(np.percentile(ys, 70)) if ys else None
            lo, hi = P.get("loose", (0.0, 0.0))  # a twig's leaf stands this far under or over its bough's pad, where it grew
            for i, b in enumerate(sk):
                if b["level"] == 3 and b["leaves"] and under.get(bough_of[i]) is not None and lo + hi > 0:
                    under[i] = float(np.clip(np.mean([lf[0][1] for lf in b["leaves"]]), under[bough_of[i]] - lo, under[bough_of[i]] + hi))
        loose = P["tiers"] == "bough" and sum(P.get("loose", (0.0, 0.0))) > 0

        def top_of(i, p):
            """The top of the layer branch i belongs to, at p."""
            d = dome(p)
            if P["tiers"] == "limb":
                return d - step_of.get(limb_of[i], 0.0)
            if P["tiers"] == "bough" and bough_of[i] >= 0 and under.get(bough_of[i]) is not None:
                return min(d, under.get(i, under[bough_of[i]]) if sk[i]["level"] == 3 else under[bough_of[i]] + P.get("loose", (0.0, 0.0))[1] * loose)
            return d
        depth = P["depth"]
        moved = {}  # branch -> (its sections as they grew, the lift of each)
        for i, b in enumerate(sk):  # (parents come before their children)
            lv = b["level"]
            pts = [np.array(s[0], float) for s in b["secs"]]
            n = len(pts) - 1
            if lv == 0:
                moved[i] = (pts, [0.0] * len(pts))
                continue
            d0 = _dy_at(*moved[b["parent"]], pts[0])
            dys = []
            for k, p in enumerate(pts):
                t = k / n
                top = top_of(i, p)
                if lv == 1:  # a limb is bent over under its layer's top; its foot stays
                    y = _softmin(p[1] + d0, top - 0.25)
                    dys.append(_mix(d0, y - p[1], float(bp.smoothstep(0.0, 0.15, t))))
                    continue
                w = float(bp.smoothstep(0.0, 0.8 if lv == 2 else 0.7, t))
                y = _softmin(p[1] if loose and lv == 2 else _softmax(p[1], top - depth + 0.1), top - 0.12)
                dy = _mix(d0, y - p[1], w)
                if k:  # (nor does it stand over the top on its way there)
                    dy = min(dy, _softmin(p[1] + dy, top - 0.1, 0.15) - p[1] + 0.1)
                dys.append(dy)
            moved[i] = (pts, dys)
            b["secs"] = [(p + UP * dy, s[1], s[2]) for p, dy, s in zip(pts, dys, b["secs"])]
            lo = max(P.get("leaf_floor", 0.0), 0.0)
            b["leaves"] = [(np.array([p[0], max(float(np.clip(p[1], top_of(i, p) - 0.65 * depth, top_of(i, p))), lo), p[2]]), R, e) for p, R, e in b["leaves"]]
            b["layer_top"] = [top_of(i, lf[0]) for lf in b["leaves"]]
        return sk

    # ---- the fork
    # A thorn tree's trunk does not end at its fork: it swells a little and divides. So the bole's tube runs on
    # round the bend into the limb that grows on from its end (the leader), narrowing to it, and hands it its last
    # ring (drawn to the limb's own outline), its V and its turn; every other limb starts within the trunk, below
    # the place it leaves at, and comes out of it through a flared collar. The bark is laid ring by ring by each
    # ring's own girth on the bole and on every limb (build_oak.py's way for its stout limbs), so that the strip
    # is the same scan at the same proportions on both sides of the fork. (Before: the bole ended in a shoulder
    # at the fork, at one V rate, and the limbs started there as plain tubes, each at the V rate of its foot.)
    SWELL = 0.1

    def limb_sides(self, b):
        return self.P["segments"][1] if self.lod == "full" else 3 if self.lod == "far" or b["secs"][0][2] < 0.1 else 4

    def collars(self):
        """Whether the limbs get their collars: at full weight, and on the mid twin where the budget has room for
        them (an umbrella thorn's; a fever tree's mid twin is thinned to fit as it is, and a ring more to each of its
        limbs would cost it leaf)."""
        return self.lod == "full" or (self.lod == "mid" and self.P["tiers"] != "bough")

    def _rate(self, r):
        return max(self.K["vper"] * r / 0.36, 0.5)

    def _ringwise(self, pts, rad, v):
        vs = [v]
        for i in range(1, len(pts)):
            vs.append(vs[-1] + float(np.linalg.norm(pts[i] - pts[i - 1])) / self._rate(0.5 * (rad[i - 1] + rad[i])))
        return bo.fold_on_rings(vs)

    def wood(self, b, sides, keep=None, v0=None):
        if b["level"] > 1:
            return super().wood(b, sides, keep, v0)
        start = self.rng.uniform(0, 1)  # (drawn always, as build_oak.py's)
        return self.bole(b, sides, start) if b["level"] == 0 else self.limb(b, sides, keep, start)

    def bole(self, b, sides, start):
        P, lod = self.P, self.lod
        pts, rad = [np.array(s[0], float) for s in b["secs"]], [s[2] for s in b["secs"]]
        if lod == "far":
            pts, rad = [pts[0], pts[-1]], [rad[0], rad[-1]]
        elif lod == "full":  # (its own rings, one between each two sections: build_med_trees.py's olive)
            pp, rr = [pts[0]], [rad[0]]
            for i in range(1, len(pts)):
                pp += [_mix(pts[i - 1], pts[i], 0.5), pts[i]]
                rr += [_mix(rad[i - 1], rad[i], 0.5), rad[i]]
            pts, rad = pp, rr
        vrad = list(rad)  # (V by the bole's girth without its foot's flare)
        seg = [float(np.linalg.norm(q - p)) for p, q in zip(pts, pts[1:])]
        ln, at = sum(seg), np.concatenate([[0.0], np.cumsum(seg)])
        foot = lambda q: 1 + P["flare"] * math.exp(-max(float(q[1]), 0.0) / 0.35) + 0.12 * math.exp(-max(float(q[1]), 0.0) / 1.0)
        swell = lambda s: 1 + self.SWELL * float(bp.smoothstep(0.4 * ln, 0.9 * ln, s))  # the trunk swells towards its fork
        rad = [r * foot(q) * swell(s) for q, r, s in zip(pts, rad, at)]
        lead = next((self.sk[k] for k in b["kids"] if np.allclose(self.sk[k]["secs"][0][0], b["secs"][-1][0], atol=1e-4)), None)
        join = None
        if lead is not None and lod != "far":  # round the bend and on into the leader, to where it is the limb's own girth
            F, T, r1 = pts[-1], bo.unit(pts[-1] - pts[-2]), vrad[-1]
            lp, lr = [np.array(s[0], float) for s in lead["secs"][:2]], [s[2] for s in lead["secs"][:2]]
            L1 = float(np.linalg.norm(lp[1] - lp[0]))
            D = (lp[1] - lp[0]) / L1
            d = min(1.2 * r1, 0.2 * L1, 0.45 * seg[-1])
            j = min(d + 2.4 * r1, 0.6 * L1)
            A, B, J = F - T * d, F + D * d, F + D * j
            ra, rb, rj = _mix(vrad[-1], vrad[-2], d / seg[-1]), _mix(lr[0], lr[1], d / L1), _mix(lr[0], lr[1], j / L1)
            k = 1 + self.SWELL
            add = [(A, ra * k, ra), (0.25 * A + 0.5 * F + 0.25 * B, r1 * k, r1), (B, rb * (1 + 0.6 * self.SWELL), rb), (J, rj, rj)]
            if lod != "full":  # (the mid twin: fewer rings; a fever tree's, which is at its budget, no more than it had)
                add = [add[0], add[2], add[3]] if self.collars() else [(F, r1 * k, r1), add[3]]
            pts, rad, vrad = pts[:-1] + [a[0] for a in add], rad[:-1] + [a[1] for a in add], vrad[:-1] + [a[2] for a in add]
            join = (J, j, L1)
        vs = self._ringwise(pts, vrad, start)
        end = self.bark(b, pts, rad, sides, self._rate(rad[len(rad) // 2]), start, vs=vs)
        b["axis"] = (pts, rad, vs)
        if lead is None or end is None:
            return
        if join:  # the last ring, drawn to the outline of the limb's first (which has fewer sides): no ledge between them
            e1, turn = end
            t = bo.unit(pts[-1] - pts[-2])
            e1 = bo.unit(e1 - t * float(e1 @ t))
            e2, m = np.cross(t, e1), self.limb_sides(lead)
            for q in range(sides):
                phi = 2 * math.pi * q / sides
                rho = rad[-1] * math.cos(math.pi / m) / math.cos(phi % (2 * math.pi / m) - math.pi / m)
                self.mb.verts[len(self.mb.verts) - sides + q] = tuple(float(x) for x in pts[-1] + (e1 * math.cos(phi + turn) + e2 * math.sin(phi + turn)) * rho)
            lead["join"] = join
        lead["carry"] = (vs[-1], end[0], end[1])

    def limb(self, b, sides, keep, start):
        lod, par = self.lod, self.sk[b["parent"]]
        secs = b["secs"]
        pts, rad = [np.array(s[0], float) for s in secs], [s[2] for s in secs]
        L1 = float(np.linalg.norm(pts[1] - pts[0]))
        o, D = pts[0], (pts[1] - pts[0]) / L1
        girth = lambda s: _mix(rad[0], rad[1], s / L1)
        if keep is not None:
            pts, rad = [pts[i] for i in keep], [rad[i] for i in keep]
        carry = b.get("carry")
        if carry:  # the leader: the bole's tube grown on (its V and its turn too)
            if "join" in b:
                J, j, _ = b["join"]
                pts, rad = [J] + pts[1:], [girth(j)] + rad[1:]
            self.bark(b, pts, rad, sides, self._rate(rad[0]), start, vs=self._ringwise(pts, rad, carry[0]), e1=carry[1], a0=carry[2])
            return
        v = start
        if "axis" in par and self.collars():  # from within the trunk, and out of it through a collar
            ap, ar, av = par["axis"]
            best = (1e9, 0, 0.0)
            for i in range(len(ap) - 1):
                ab = ap[i + 1] - ap[i]
                t = float(np.clip((o - ap[i]) @ ab / max(float(ab @ ab), 1e-9), 0.0, 1.0))
                best = min(best, (float(np.linalg.norm(ap[i] + ab * t - o)), i, t))
            _, i, t = best
            T, Rp, v = bo.unit(ap[i + 1] - ap[i]), _mix(ar[i], ar[i + 1], t), _mix(av[i], av[i + 1], t)
            r0 = rad[0]
            e = Rp / max(float(np.linalg.norm(np.cross(T, D))), 0.4)  # (where its middle comes out of the trunk)
            k = min(1.0, 0.8 * L1 / (e + 3.5 * r0))
            A, B = o - T * min(1.2 * Rp, max(float(o[1]) - 0.2, 0.0)), o + D * e * k
            add = [(A, 0.7 * Rp), (0.25 * A + 0.5 * o + 0.25 * B, max(0.85 * Rp, r0)), (B, max(min(1.5 * girth(e * k), 0.92 * Rp), girth(e * k))),
                   (o + D * (e + 1.5 * r0) * k, 1.16 * girth((e + 1.5 * r0) * k)), (o + D * (e + 3.5 * r0) * k, girth((e + 3.5 * r0) * k))]
            if lod != "full":
                add = [add[0], add[2]]  # (the mid twin: the collar alone)
            pts, rad = [a[0] for a in add] + pts[1:], [a[1] for a in add] + rad[1:]
        self.bark(b, pts, rad, sides, self._rate(rad[0]), start, vs=self._ringwise(pts, rad, v))

    # ---- the cards
    def level_card(self, p, out, h, rect, w=None, back=0.38, pitch=None):
        """A card laid level at p, its cell's foot towards -out: tilted a few degrees any way."""
        rng = self.rng
        pitch = self.P.get("pitch", 0.17) if pitch is None else pitch
        out = np.array([out[0], 0.0, out[2]])
        out = bo.unit(out) if np.linalg.norm(out) > 1e-3 else np.array([1.0, 0.0, 0.0])
        ax = bo.unit(out + UP * rng.normal(-0.06, pitch))
        side = np.cross(UP, ax) + UP * rng.normal(0, pitch)
        side = bo.unit(side - ax * float(side @ ax))
        bu.card(self.mb, rng, np.asarray(p, float) - ax * back * h, ax, side, h, w or h * bo._aspect(rect), rect, self.cn, 0.0, None)

    def wall_card(self, c, az, w, top, h=None, slope=0.0, rect=None):
        """A slice of the layer standing at c, across azimuth az, w wide, its level top at `top`. slope: it sinks
        this much (a rise over a run) towards its +side end (a dome's rim)."""
        rng = self.rng
        rect = rect or SIDES[int(rng.integers(len(SIDES)))]
        h = h or w / bo._aspect(rect)
        side = bo.unit(np.array([math.cos(az), -slope, math.sin(az)]))
        ax = bo.unit(UP + np.array([math.cos(az), 0.0, math.sin(az)]) * slope + rng.normal(0, 0.05, 3))
        ax = bo.unit(ax - side * float(ax @ side))
        base = np.array([c[0], top + (1 - SIDE_TOP) * h - h, c[2]])
        base[1] = max(base[1], self.P.get("leaf_floor", 0.0) - 0.5)
        bu.card(self.mb, rng, base, ax, side, h, w, rect, self.cn, 0.0, None)

    def bough_pad(self, i):
        """Bough i's leaf: (its spots, the layer's top over them)."""
        spots, tops = [], []
        for j in self._under(self.sk, i):
            b = self.sk[j]
            spots += [lf[0] for lf in b["leaves"]]
            tops += b.get("layer_top", [])
        return (np.array(spots), float(np.mean(tops))) if spots else (np.zeros((0, 3)), 0.0)

    def build_once(self):
        return {"full": self.full, "mid": self.mid, "far": self.far}[self.lod]()

    def full(self):
        P, rng, sk = self.P, self.rng, self.sk
        segs = P["segments"]
        for b in sk:
            if b["level"] == P["levels"]:
                self.ribbon(b)
            else:
                self.wood(b, segs[b["level"]])
        lf = P["leaves"]
        for b in sk:
            tops = b.get("layer_top", [])
            for (o, R, end), top in zip(b["leaves"], tops):
                s = rng.uniform(*lf["size"])
                u = rng.random()
                if end:
                    rect, s = PADS[int(rng.integers(2))], s * 1.2
                elif u < 0.12:
                    rect, s = TIPS[int(rng.integers(2))], s * 0.7
                else:
                    rect = PADS[int(rng.integers(2))]
                self.level_card(o, R[:, 1] if abs(R[1, 1]) < 0.95 else R[:, 0], s, rect)
            if b["level"] == P["levels"] and tops and rng.random() < P["walls"]:
                c = np.mean([l[0] for l in b["leaves"]], axis=0) + rng.normal(0, 0.2, 3)
                self.wall_card(c, rng.uniform(0, math.pi), rng.uniform(*P["wall"]), float(np.mean(tops)) + 0.22,
                               **(dict(slope=float(rng.normal(0, P["pitch"] * 0.6))) if "pitch" in P else {}))
        return self.mb

    def mid(self):
        P, rng, sk = self.P, self.rng, self.sk
        for b in sk:
            lv, n = b["level"], len(b["secs"]) - 1
            if lv == 0:
                self.wood(b, 6)
            elif lv == 1:
                self.wood(b, 3 if b["secs"][0][2] < 0.1 else 4, keep=sorted({0, n // 3, (2 * n) // 3, n}))
            elif lv == 2:
                self.wood(b, 3, keep=[0, n])
        for i, b in enumerate(sk):
            if b["level"] == 3 and b["leaves"]:  # a twig: one level card over its leaf
                pts = np.array([l[0] for l in b["leaves"]])
                o, e = b["secs"][0][0], b["secs"][-1][0]
                m = pts.mean(0)
                h = float(np.linalg.norm((e - o)[[0, 2]])) + (0.7 if P["tiers"] == "bough" else 1.1) * P["leaves"]["size"][0]
                self.level_card(m, e - o, h, PADS[int(rng.integers(2))] if rng.random() < 0.6 else CANOPY, back=0.5)
            elif b["level"] == 2:  # a bough: two slices of its pad, crossed
                pts, top = self.bough_pad(i)
                if len(pts) < 2:
                    continue
                m = pts.mean(0)
                az = rng.uniform(0, math.pi)
                for k in range(2):
                    a = az + k * math.pi / 2 + rng.normal(0, 0.2)
                    d = np.array([math.cos(a), 0.0, math.sin(a)])
                    w = float(np.ptp(pts @ d)) + (0.8 if P["tiers"] == "bough" else 1.2) * P["leaves"]["size"][0]
                    self.wall_card(m + rng.normal(0, 0.15, 3), a, w, top + 0.22, h=min(w / bo._aspect(SIDES[0]), P["depth"] + 0.7))
        return self.mb

    def plate(self, pts, top, cards, origin=None):
        """The far twin's leaf over the spots `pts`, a layer whose top is `top`, in at most `cards` cards. A broad
        plate (an umbrella thorn's parasol or one of its steps) as build_med_trees.py's stone pine's slab: walls
        crossed through its middle, each of two slices side by side that sink to the rim, slices in a ring facing
        out, and level cards over them. A small one (a fever tree's tier): a level card and two crossed slices."""
        P, rng = self.P, self.rng
        c = 0.5 * (np.percentile(pts, 4, axis=0) + np.percentile(pts, 96, axis=0))
        r = np.hypot(pts[:, 0] - c[0], pts[:, 2] - c[2])
        rad = float(np.percentile(r, 86)) + 0.5
        h = P["depth"] + 0.8
        out = np.array([c[0] - origin[0], 0.0, c[2] - origin[2]]) if origin is not None else np.array([1.0, 0.0, 0.0])
        out = bo.unit(out) if np.linalg.norm(out) > 0.3 else np.array([1.0, 0.0, 0.0])
        if cards < 8 or rad < 3.2:
            if cards >= 3:
                d = pts - c
                tan = np.cross(UP, out)
                ln, w = float(np.ptp(d @ out)) + 1.8, float(np.ptp(d @ tan)) + 1.8
                self.level_card(np.array([c[0], top - 0.25 * P["depth"], c[2]]), out, ln, CANOPY if ln > 4 else PADS[int(rng.integers(2))], w=w, back=0.5, pitch=0.05)
            az = math.atan2(out[2], out[0]) + rng.normal(0, 0.3)
            for k in range(min(cards, 2)):  # (the slices first: a level card alone is a line from the side)
                a = az + (k + 0.5) * math.pi / 2
                dd = np.array([math.cos(a), 0.0, math.sin(a)])
                w = float(np.ptp(pts @ dd)) + 1.6
                if "pitch" in P:  # (a fever tree's: wider, deeper and none quite level, so that they run together)
                    self.wall_card(c, a, w + 0.8, top + 0.3, h=float(np.clip(0.3 * w, h, 3.0)), slope=float(rng.normal(0, 0.5 * P["pitch"])))
                    continue
                self.wall_card(c, a, w, top + 0.22, h=float(np.clip(0.3 * w, h, 2.4)))
            return
        # how far the top sinks from the middle to the rim
        inner, outer = pts[r < 0.4 * rad], pts[r > 0.75 * rad]
        slope = max(0.0, float(inner[:, 1].mean() - outer[:, 1].mean()) / (0.6 * rad)) if len(inner) and len(outer) else 0.0
        az = rng.uniform(0, math.pi)
        nd = 4 if cards >= 16 else 3 if cards >= 12 else 2
        left = cards - 2 * nd
        for k in range(nd):
            a = az + k * math.pi / nd
            d = np.array([math.cos(a), 0.0, math.sin(a)])
            for sg in (-1, 1):
                self.wall_card(c + d * sg * rad * 0.46, a if sg > 0 else a + math.pi, rad * 1.16, top + 0.22 - slope * rad * 0.46, h=h * rng.uniform(0.95, 1.1), slope=slope)
        flats = min(left // 2 + left % 2, 5)
        ring = left - flats
        for k in range(ring):
            a = az + (k + rng.uniform(0.2, 0.8)) * 2 * math.pi / max(ring, 1)
            d = np.array([math.cos(a), 0.0, math.sin(a)])
            self.wall_card(c + d * 0.68 * rad, a + math.pi / 2, 2 * math.pi * 0.68 * rad / max(ring, 1) * 1.35, top + 0.2 - slope * rad * 0.68, h=h * 0.9)
        for k in range(flats):  # level cards: a fan from the middle out, each over its share of the round
            a = az + (k + 0.5) * 2 * math.pi / flats
            d = np.array([math.cos(a), 0.0, math.sin(a)])
            self.level_card(np.array([c[0], top - 0.55 * P["depth"] - slope * rad * 0.5, c[2]]) + d * rad * 0.5, d, rad * 1.05, CANOPY,
                            w=2 * rad * math.sin(math.pi / flats) * 1.1 if flats > 2 else 2 * rad, back=0.5, pitch=0.04)

    def far(self):
        """The far twin: the stems as a few rings, the limbs as light tubes (they are what shows under an umbrella
        thorn's plate, and a fever tree's are the tree), the stoutest boughs as strips of bark while the budget
        lasts; the leaf as plates (plate())."""
        P, rng, sk = self.P, self.rng, self.sk
        for b in sk:
            if b["level"] == 0:
                self.wood(b, 4)
        limbs = sorted((i for i, b in enumerate(sk) if b["level"] == 1), key=lambda i: -sk[i]["secs"][0][2])
        for k, i in enumerate(limbs):  # (the stoutest bent, the rest straight)
            n = len(sk[i]["secs"]) - 1
            if P["tiers"] == "bough":  # (a fever tree's are seen to their ends, where they bend over under the leaf)
                self.wood(sk[i], 3, keep=sorted({0, n // 2, n - 1}) if k < 5 else [0, n - 1])
                continue
            self.wood(sk[i], 3, keep=sorted({0, n // 2, int(0.85 * n)}) if k < 4 else [0, int(0.75 * n)])  # (their ends are in the leaf)
        # the plates: an umbrella thorn's, one for the tree or one for each step; a fever tree's, two or three tiers a limb
        groups = []
        if P["tiers"] == "bough":
            room = (self.limit - len(self.mb.tris)) // 2
            padded = {}
            for i in limbs:
                pads = [self.bough_pad(k) for k in sk[i]["kids"]]
                padded[i] = sorted((p for p in pads if len(p[0])), key=lambda p: p[1])
            share = {i: 1 for i in limbs if padded[i]}  # tiers to a limb: one each, more to those with the most pads while the budget lasts
            while sum(share.values()) < room // 2:
                more = [i for i in share if share[i] < min(3, len(padded[i]))]
                if not more:
                    break
                share[max(more, key=lambda i: len(padded[i]) / share[i])] += 1
            for i in share:
                pads = padded[i]
                for part in np.array_split(np.arange(len(pads)), share[i]):
                    pts = np.concatenate([pads[k][0] for k in part])
                    groups.append((pts, float(np.mean([pads[k][1] for k in part])), sk[i]["secs"][len(sk[i]["secs"]) // 2][0]))
        else:
            steps = {}
            for k, i in enumerate(sorted(limbs)):
                st = P.get("steps", [0.0])
                steps.setdefault(round(st[k % len(st)] / 0.6) if P["tiers"] == "limb" else 0, []).append(i)
            for key in sorted(steps):
                pts, tops = [], []
                for i in steps[key]:
                    for j in self._under(sk, i):
                        pts += [lf[0] for lf in sk[j]["leaves"]]
                        tops += sk[j].get("layer_top", [])
                if pts:
                    groups.append((np.array(pts), float(np.percentile(tops, 85)), None))
        room = (self.limit - len(self.mb.tris)) // 2
        if P["tiers"] == "bough":
            spare = room - 2 * len(groups)  # two crossed slices each; a level card too for the biggest, while the budget lasts
            for pts, top, origin in sorted(groups, key=lambda g: -len(g[0])):
                self.plate(pts, top, 3 if spare > 0 else min(2, max(room, 1)), origin)
                spare -= 1
                room -= 2
        else:
            total = sum(len(g[0]) for g in groups)
            for pts, top, origin in groups:
                self.plate(pts, top, max(8, int(room * len(pts) / total)), origin)
        return self.mb


def species(name):
    return name.rsplit("_", 1)[0]


def kit(sp):
    return dict(atlas=sp, bark=BARK, boughs=PADS, sprays=PADS, tips=TIPS, canopy=CANOPY, mass=[CANOPY], vper=bo.VPER, limits=LIMITS)


def tree(name, suf=""):
    return SavannaTree(HABITS[name], LOD[suf], kit(species(name)))


PLANTS = {name + suf: (species(name), (lambda name=name, suf=suf: tree(name, suf).build()), LIMITS[suf]) for name in HABITS for suf in LOD}
# The models these replace, and the atlases they wear (build_wild.py's umbrella thorns, build_savanna.py's fever
# tree), for the lineup.
OLD = {"acacia_0": "savanna", "acacia_1": "savanna", "acacia_2": "savanna", "fevertree_0": "bushland"}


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
        clear, most = HABITS[name]["clear"]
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
    print("savanna trees checks passed" if ok else "savanna trees checks FAILED")
    return ok


def colours():
    for name in HABITS:
        c = bo.model_colour(name, species(name), LEAF_CELLS)[0]
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in c)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def render_row(names, out, res=(2400, 1300), gap=2.0, samples=24, az=-90, el=3.0, lens=85, fill=1.0, sky=False):
    """A row of models side by side with a 1.8 m figure and its ranging pole. The models these replace (OLD) are
    drawn with their own atlases. sky: a plain blue sky behind them (a thorn tree is read against the sky)."""
    import bpy
    bp.reset_scene()
    saved = bu.PLANTS
    bu.PLANTS = dict(saved, **PLANTS, **{n: (a, None, 0) for n, a in OLD.items()})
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
        bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.3, 0.24, 0.12, 1)  # (dry grass)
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
        if not names:
            row = list(OLD)[:3] + row[:3] + list(OLD)[3:] + row[3:]
        render_row(row, os.path.join(PREV, "savanna_trees_lineup.png"), res=(3600, 1000))
        for sp in SPECIES:
            if not names or sp in names:
                render_row(["%s_1%s" % (sp, s) for s in LOD], os.path.join(PREV, sp + "_lods.png"), res=(2200, 1000))


if __name__ == "__main__":
    main()
