# build_hawthorn_trees.py - the common hawthorn (Crataegus monogyna) at its real size for the three British stages:
# the Cornish seaside "Coast", the South West "Coast path" cliff-tops and the granite "Moor"; grown as
# build_canyon_trees.py grows the canyon's and build_savanna_trees.py the Savanna's. Four habits, thorn_0..3, each
# with two lighter twins of the same skeleton, NAME_mid and NAME_far, as the oaks have:
#   thorn_0  the lone thorn of the moor and the cliff-top: 2.8 m, a short trunk leaning hard and the whole crown
#            streaming 4 m to leeward of the foot;
#   thorn_1  a squat wind-clipped dome, 2.7 m and 3.5 m across, three stems from the ground, its windward side
#            low and dense, rising to leeward;
#   thorn_2  the sheltered tree of the coast's hedges and combes: 5.6 m, upright, a short clear trunk and a dense
#            rounded crown 4.8 m across;
#   thorn_3  an old gnarled veteran: 4.4 m, a fluted grey trunk split into two shells, its top partly dead and
#            twiggy.
# All lean and sweep along +X: the game turns them to the prevailing wind. They are to take the place of
# build_last.py's hawthorn_0..1 (3-3.5 m, atlas "hedge": crowns of big flat leafy plates on a stick), which stay
# (the hedges wear that atlas too).
#
# The skeletons are grown by build_oak.py's grow(), a Python port of EZ-Tree's branching model
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js), and meshed through build_canyon_trees.py's CanyonTree
# (and so build_savanna_trees.py's SavannaTree: the fork, where the bole's tube runs on into the leader and every
# other limb comes out of the trunk through a flared collar, the bark laid ring by ring by each ring's own girth;
# build_med_trees.py's MedTree: the olive's short ribbed, wrung bole; build_woodtrees.py's WoodTree: several stems
# from one foot). EZ-Tree has no hawthorn. This one starts from its oak_medium preset by way of build_oak.py's
# forked oak, build_med_trees.py's olive and build_canyon_trees.py's juniper (a short bole dividing into a few
# limbs given by hand, the leader tilted to be one of them, three levels); what was changed is said at "geometry".
# EZ-Tree is MIT licensed (Copyright (c) 2024 Daniel Greenheck; the full notice is in build_oak.py's and
# build_woodtrees.py's headers). Only the algorithm and the parameters' ideas are taken: none of EZ-Tree's images
# is used.
#
# The references (iNaturalist, observations from the United Kingdom, CC BY / CC0) are listed in
# game/assets/plants/CREDITS.md. Most are close views. What they show, and what was taken from each:
#   ref_hawthorn_03    the wind-bent thorn of the moor, in rushes: 3 m; a dark grey trunk as thick as a wrist to
#                      a forearm, leaning 25-30 degrees from the ground, kinked, forking at a metre into a few crooked
#                      limbs that all turn to leeward and run out nearly level, the longest as long as the tree is
#                      high; the leaf in small separate dense tufts along and at the ends of the limbs, more sky than
#                      leaf, the windward side a few short clipped stubs, bare thorny twigs standing out of every
#                      tuft; the crown a wedge, low to windward and highest two thirds of the way to leeward
#                      (thorn_0 and the wind's sweep altogether; thorn_1's clipped side; the bare twig cell).
#   ref_hawthorn_27 (= ref_hawb_070, _181)  a sheltered tree at a hedge, in blossom: 5-6 m, several steep limbs from a
#                      short trunk hidden in the leaf, a rounded crown as wide as high, clothed nearly to the ground,
#                      its outline not smooth: lumps, and long thin shoots standing a half metre out of the top and
#                      the sides, the sky through its edge (thorn_2's habit and outline; the blossom is not taken).
#   ref_hawb_022       a hawthorn in summer leaf in a glade: 5 m, upright, a rounded top a little pointed, dense
#                      and dark within, a bright mid green in the sun, lumpy, no trunk to see (thorn_2; the crown's
#                      colour from 30 m; the dense cells).
#   ref_hawb_130 (= _195)  a thorn in the open in haw, its leaf mostly down: a dome wider than high (3 x 4.5 m) on two
#                      or three stems that part at the ground, the wood a mass of thin crooked twigs, every bough
#                      ending in a spray of them (thorn_1: the stems, the dome; the twigs' zig-zag).
#   ref_hawb_205       an old tree from close under: a trunk 40-50 cm through, grey, fluted in deep ribs, dividing a
#                      metre up into stout limbs that lean apart, with thin dead twigs hanging among the live
#                      sprays (thorn_3: the fluted, split bole; the bark's grey).
#   ref_hawthorn_02    a shoot against the dark: a thin red-brown twig, zig-zag, a leaf or a spur of two or three at
#                      every node, each leaf 2.5-4 cm, wedge-footed, cut more than half way to the midrib into 5 (3-7)
#                      lobes that point forward, toothed only at their ends, on a slender stalk; a yellow-green,
#                      one or two leaves turned yellow (the leaf; the shoot seen close).
#   ref_hawthorn_04    the wind-bent tree's own leaf (the same observation as _03): smaller and thicker, 2-3 cm,
#                      three-lobed, dark glossy green above, crowded on short spurs along grey lichened twigs, the
#                      stalks and young twigs red (the moor trees' leaf: small, dark, in tufts on spurs).
#   ref_hawthorn_11, _12  the leaf from above in shade: deep green, glossy, the lobes' sinuses narrow, a paler
#                      midrib and a vein to each lobe (the leaf's dark tone and gloss; its veins on the close cell).
#   ref_hawthorn_21    a spray in the light: mid green leaves overlapping any way round, dark gaps between (the tufts'
#                      tones: three coats, in shade, the body, in the light).
#   ref_hawthorn_10, _18  the leaf as a mass (a hedge's face): thousands of small lobed leaves, a fine even grain of
#                      dark green and lighter flecks, small dark holes, twigs' ends standing out of it (the dense
#                      cells for the lighter twins' cards and the crown's heart).
#
# The cards and the bark are our own, painted from the references. One atlas, "thorn", in build_oak.py's layout: the
# bark strip at x 0-96 (the Poly Haven scan bark_willow_02, CC0: grey-brown, in short interlaced scaly ridges, as an
# old hawthorn's; greyed), two branch ends and three sprays (zig-zag thorny twigs, a spur of small lobed leaves at
# every node; a few dark red haws on one), a bare thorny twig with a few leaves left (the twigs that stand out of
# the crown, and the veteran's dead top), and two cells of a whole bough small for the lighter twins' big cards.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_hawthorn_trees.py              # textures + models + check
#     python3 -I tools/plants/build_hawthorn_trees.py textures     # only the atlas
#     python3 -I tools/plants/build_hawthorn_trees.py models       # only the .glb files (needs the atlas)
#     python3 -I tools/plants/build_hawthorn_trees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_hawthorn_trees.py colours      # the leaf's mean colour (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_hawthorn_trees.py previews     # the Cycles lineup (with the old models) and the weights
#     python3 -I tools/plants/build_hawthorn_trees.py close OUT.png  # each tree from eye height, 5 m off
#     python3 -I tools/plants/build_hawthorn_trees.py far OUT_far.png  # the four in a row from eye height, 45 m off
#     python3 -I tools/plants/build_hawthorn_trees.py models thorn_1   # a model's name narrows it
#
# Output (relative to the repo root):
#     game/assets/models/thorn_{0,1,2,3}{,_mid,_far}.glb
#     game/assets/plants/textures/thorn_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/hawthorn_trees_lineup.png, thorn_lods.png
#
# Conventions as build_oak.py: Y up, metres, origin at the base, one mesh / one primitive, material "plant:thorn".
# Fixed seeds: deterministic. Real height: the game must not stretch them. Leeward is +X. These are not cleared for
# the trail as the woods' trees are: a wind-clipped thorn is clothed to within half a metre of the ground and is
# wider than it is high: they stand back from the trail by their crown's reach. Triangles as the oaks': 4500 /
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
import build_rotorua as brt  # noqa: E402  (_tri, _noise)
import build_rotorua_trees as brtt  # noqa: E402  (_extent)
import build_alpine_trees as bat  # noqa: E402  (_tone)
import build_fjord_trees as bft  # noqa: E402  (habit())
import build_savanna_trees as bst  # noqa: E402  (_zigzag: the twigs)
import build_canyon_trees as bct  # noqa: E402  (CanyonTree)
from build_plants import Canvas, finish_cards, rgb  # noqa: E402
from build_utah import _mix, finish_plant, paint_bark  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
LOD, UP = bo.LOD, bo.UP
ATLAS = "thorn"
BARK, BOUGHS, SPRAYS, TIPS, CANOPY = bo.BARK, bo.BOUGHS, bo.SPRAYS, bo.TIPS, bo.CANOPY
BARE = TIPS[0]            # a bare thorny twig, a few leaves left on it
MASS = [CANOPY, TIPS[1]]  # a whole bough small, for the lighter twins' big cards and the crown's heart
LEAF_CELLS = BOUGHS + SPRAYS + [CANOPY, TIPS[1]]
LIMITS = {"": 4500, "_mid": 1200, "_far": 150}
SCAN = "bark_willow_02"
WIND = np.array([1.0, 0.0, 0.0])  # leeward

# The leaf: in shade, in the sky's light, in the sun: dark to mid green, glossy; the year's shoots yellower.
HAW = (rgb(15, 25, 11), rgb(50, 76, 28), rgb(110, 138, 54))
HAW_NEW = (rgb(26, 38, 13), rgb(76, 100, 34), rgb(142, 160, 62))
HAW_TWIG = (rgb(48, 40, 34), rgb(108, 98, 88))   # grey wood; the young twigs red-brown
HAW_SHOOT = (rgb(70, 36, 28), rgb(128, 70, 48))
HAW_DEAD = (rgb(58, 54, 50), rgb(122, 118, 110))
HAWS = (rgb(74, 12, 12), rgb(150, 30, 24))


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def bark_thorn(cv, rng):
    # Grey to grey-brown, in short narrow scaly ridges between fine fissures (ref_hawb_205, ref_hawthorn_03): the
    # willow scan with most of its brown taken out, the ridges' faces weathered paler, a little green-grey lichen.
    paint_bark(cv, rng, BARK, rgb(40, 36, 32), rgb(96, 90, 82), rgb(140, 136, 126), 3.0, 0.4, 0.65, warm=rgb(104, 90, 74))
    bu.scan_bark(cv, BARK, SCAN, bo.VPER, 2 * math.pi * 0.36)
    s = _sub(BARK)
    g = (bp.smoothstep(0.5, 1.7, brt._noise(rng, BARK, 2.2, 2)) * bp.smoothstep(-0.2, 0.8, cv.hgt[s]))[..., None] * 0.22
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(150, 154, 138) - cv.rgb[s]) * g, 0, 1)
    bat._tone(cv, BARK, 0.6, rgb(98, 92, 84))


def haw_leaf(cv, rng, p, a, L, lit, hb, new=0.0):
    """One hawthorn leaf from p along a, L px: a wedge foot and lobes that point forward, cut deep: three under
    9 px, five to 20, seven beyond (with a pale midrib and a vein to each lobe); glossy."""
    cols = HAW_NEW if rng.random() < new else HAW
    col = brt._tri(cols, lit * rng.uniform(0.72, 1.22)) * rng.uniform(0.92, 1.08)
    if rng.random() < 0.012 and lit > 0.4:  # (a yellowed leaf: ref_hawthorn_02)
        col = rgb(168, 150, 40) * rng.uniform(0.8, 1.05)
    d = bu._dir(a)
    kw = dict(hamp=0.7, rough=0.5, shade=0.14, hbase=hb)
    tip = p + d * L
    if L < 9.0:
        m = p + d * L * 0.42
        cv.capsule(p + d * 0.12 * L, m, 0.07 * L, 0.2 * L, col * 0.85, col, **kw)
        cv.capsule(m, tip, 0.17 * L, 0.07 * L, col, col * 1.1, **kw)
        for s in (-1, 1):
            cv.capsule(m, m + bu._dir(a + s * rng.uniform(0.55, 0.85)) * L * rng.uniform(0.4, 0.52), 0.15 * L, 0.07 * L, col * 0.95, col * 1.06, **kw)
        return
    pairs = ((0.34, 0.95, 0.5), (0.58, 0.62, 0.44)) if L < 20 else ((0.28, 1.05, 0.46), (0.47, 0.8, 0.48), (0.66, 0.55, 0.38))
    cv.capsule(p, p + d * 0.16 * L, 0.03 * L + 0.3, 0.03 * L + 0.3, HAW_SHOOT[0], HAW_SHOOT[1] * 0.8, hamp=0.5, rough=0.6, shade=0.1, hbase=hb - 0.1)
    cv.capsule(p + d * 0.14 * L, p + d * 0.5 * L, 0.05 * L, 0.17 * L, col * 0.85, col, **kw)  # (the wedge)
    cv.capsule(p + d * 0.5 * L, tip, 0.15 * L, 0.06 * L, col, col * 1.1, **kw)
    ends = [tip]
    for f, ang, ln in pairs:
        q = p + d * L * f
        for s in (-1, 1):
            e = q + bu._dir(a + s * ang * rng.uniform(0.85, 1.15)) * L * ln * rng.uniform(0.85, 1.12)
            cv.capsule(q, e, 0.12 * L, 0.055 * L, col * 0.94, col * rng.uniform(1.0, 1.12), **kw)
            ends.append(e)
    if L >= 20:  # (the lobes' ends toothed; the veins)
        for e in ends:
            for s in (-1, 1):
                t = bo.unit(e - p)
                cv.capsule(e - t * 0.06 * L, e + (t + s * np.array([-t[1], t[0]]) * 0.7) * 0.05 * L, 0.035 * L, 0.015 * L, col, col * 1.1, **kw)
        vein = np.clip(col * 1.35 + 0.03, 0, 1)
        cv.capsule(p + d * 0.16 * L, p + d * 0.9 * L, 0.014 * L, 0.008 * L, vein, vein, hamp=0.3, rough=0.4, shade=0.0, hbase=hb + 0.05)
        for (f, _, _), el, er in zip(pairs, ends[1::2], ends[2::2]):
            for e in (el, er):
                q = p + d * L * (f - 0.06)
                cv.capsule(q, q + (e - q) * 0.8, 0.009 * L, 0.006 * L, vein, vein, hamp=0.3, rough=0.4, shade=0.0, hbase=hb + 0.05)


def spur(cv, rng, p, a, L, lit, hb, n, new=0.0):
    """The leaves at a node: a short spur's two to five, standing off the twig any way, mostly forward."""
    for k in range(n):
        haw_leaf(cv, rng, p + rng.normal(0, 0.1 * L, 2), a + rng.normal(0, 1.0), L * rng.uniform(0.7, 1.15), lit, hb + 0.2 * k, new)


def thorn(cv, rng, p, a, L):
    """A node's thorn: single, straight, 1-1.5 cm, dark red-brown, standing nearly square off the twig."""
    e = p + bu._dir(a + rng.normal(0, 0.25)) * L
    cv.capsule(p, e, 0.5 + 0.02 * L, 0.3, HAW_SHOOT[0], HAW_SHOOT[1], hamp=0.5, rough=0.5, shade=0.05, hbase=1.0)


def haw_bunch(cv, rng, p, r):
    for _ in range(int(rng.integers(3, 7))):
        q = p + rng.normal(0, 1.5 * r, 2)
        k = rng.uniform(0.75, 1.1)
        cv.capsule(q, q + np.array([0.25 * r, -0.25 * r]), r, 0.55 * r, HAWS[0] * k, HAWS[1] * k, hamp=1.5, rough=0.3, shade=0.3, hbase=4.0)


def hspray(cv, rng, rect, L, mains, spread=1.0, lump=0.3, w0=2.6, bare=0.12, reach=(0.6, 0.98), dens=1.0, tuft=(2, 4), fork=0.34,
           thorns=0.35, shade=0.38, haws=0, dead=False, tone=1.0, step=1.25):
    """A cell of hawthorn: `mains` thin crooked twigs from the cell's foot, fanned, zig-zag from node to node
    (bst._zigzag) and forking, no two as long; at every node from `bare` of the way out a spur of small lobed
    leaves, and at some a thorn; the first `shade` of the spurs are painted behind the wood and dark, the rest over
    it, the lighter the higher they stand. The cell's edge is the twigs' own ends and single leaves. dead: the twigs
    grey and all but bare."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    m = 1.25 * L + 3
    S = dict(step=step * L, zig=0.4, fork=fork)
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
        a = 2 * u * spread + rng.normal(0, 0.08)
        ln = min(h * rng.uniform(*reach), (w * 0.5 - m - 2) / max(abs(math.sin(a)), 0.05)) * (1 - 0.1 * abs(u))
        seen[0] = False
        bst._zigzag(rng, rect, foot, a, ln, w0 * (1 - 0.3 * abs(u)), S, 2.0, sites, segs, stop)
    nodes = [s for s in sites if bu._inside(s[0], rect, 4)]
    sites = [s for s in sites if s[2] > bare and bu._inside(s[0], rect, m) and rng.random() < dens]
    ys = [s[0][1] for s in sites] or [rect[1], rect[3]]
    y0, y1 = min(ys), max(ys)
    order = rng.permutation(len(sites))
    back = int(len(sites) * shade)
    for i in order[:back]:
        q, a, _ = sites[i]
        spur(cv, rng, q, a, L, rng.uniform(0.04, 0.3) * tone, 0.0, int(rng.integers(tuft[0], tuft[1] + 1)))
    wood, young = (HAW_DEAD, HAW_DEAD) if dead else (HAW_TWIG, HAW_SHOOT)
    for p, q, wa, wb, yg in segs:
        c = young if (yg and wa < 1.6) else wood
        cv.capsule(p, q, max(wa, 0.95) * 0.5, max(wb, 0.85) * 0.5, c[0], c[1] * (0.8 if yg else 0.95), hamp=1.2, rough=0.8, shade=0.25, hbase=0.6)
    for q, a, _ in nodes:
        if rng.random() < thorns:
            thorn(cv, rng, q, a + (1.2 if rng.random() < 0.5 else -1.2), 0.42 * L if not dead else 0.3 * L)
    front = sorted(order[back:], key=lambda i: -sites[i][0][1] + rng.normal(0, 0.15 * h))  # (the low ones first)
    for n, i in enumerate(front):
        q, a, out = sites[i]
        lit = float(np.clip(0.42 + 0.58 * (y1 - q[1]) / max(y1 - y0, 1.0) + rng.normal(0, 0.14), 0.25, 1.0))
        spur(cv, rng, q, a, L, lit * tone, 1.2 + 1.6 * n / max(len(front), 1), int(rng.integers(tuft[0], tuft[1] + 1)), new=0.5 * out * out)
    for _ in range(haws):
        q, a, _ = sites[int(rng.integers(len(sites)))]
        haw_bunch(cv, rng, q + rng.normal(0, 0.3 * L, 2), 0.2 * L)


def hmass(cv, rng, rect, L, tone=0.8, lumps=5, holes=3, stems=5):
    """A whole bough small, for the lighter twins' big cards (a card 1.5-3 m): a few overlapping lumps, each a
    close mass of spurs of tiny leaves, lit on top and dark beneath and within (ref_hawthorn_10, _18, ref_hawb_022);
    a dark hole or two with the twigs showing in it; the edge broken: single spurs out beyond it and thin twigs'
    ends standing out with a leaf or two (ref_hawthorn_27); crooked grey limbs from the cell's foot, bare under
    the leaf."""
    x0, y0, x1, y1 = rect
    W, H = x1 - x0, y1 - y0
    m = 1.3 * L + 3
    cx, cy = (x0 + x1) * 0.5, y0 + 0.45 * H
    foot = np.array([cx, y1 - 3.0])
    blobs = [(cx + rng.normal(0, 0.03 * W), cy, 0.29 * W, 0.27 * H)]
    for _ in range(lumps):
        t = rng.uniform(-2.2, 2.2)
        blobs.append((cx + math.sin(t) * 0.27 * W * rng.uniform(0.7, 1.1), cy - math.cos(t) * 0.24 * H * rng.uniform(0.7, 1.1), W * rng.uniform(0.11, 0.2), H * rng.uniform(0.11, 0.2)))
    gaps = [(cx + rng.normal(0, 0.2 * W), cy + rng.normal(0.08 * H, 0.12 * H), 0.026 * W * rng.uniform(0.7, 1.3)) for _ in range(holes)]
    for k in range(stems):  # (the limbs: under and within the leaf)
        u = (k - (stems - 1) / 2) / max((stems - 1) / 2, 1) + rng.normal(0, 0.12)
        e = np.array([cx + u * 0.3 * W, y1 - H * (0.32 + 0.22 * (1 - abs(u)) + rng.uniform(0, 0.1))])
        bu._twig(cv, rng, foot, e, 4.2, 1.8, HAW_TWIG[0], HAW_TWIG[1] * 0.85, nseg=6, wig=0.09)
        for _ in range(3):
            f = rng.uniform(0.4, 1.0)
            q = foot + (e - foot) * f
            bu._twig(cv, rng, q, q + bu._dir(u * 0.8 + rng.normal(0, 0.7)) * H * rng.uniform(0.08, 0.2), 1.6, 0.9, HAW_TWIG[0], HAW_TWIG[1] * 0.8, nseg=4, wig=0.12)

    def depth(q):  # how far inside the lumps (0 at the edge .. 1 at a heart), and the top of the lump over q
        best, top = -1.0, y0
        for bx, by, rx, ry in blobs:
            dd = 1 - math.hypot((q[0] - bx) / rx, (q[1] - by) / ry)
            if dd > best:
                best, top = dd, by - ry * math.sqrt(max(1 - ((q[0] - bx) / rx) ** 2, 0.0))
        return best, top
    pts = []
    n = int(1.5 * W * H * 0.55 / (L * L))
    for _ in range(n * 4):
        if len(pts) >= n:
            break
        q = np.array([rng.uniform(x0 + m, x1 - m), rng.uniform(y0 + m, y1 - 0.12 * H)])
        dd, top = depth(q)
        if dd < 0 and rng.random() > 0.5 * math.exp(dd / 0.12):  # (beyond the edge: thinning out)
            continue
        if any(np.hypot(q[0] - gx, q[1] - gy) < gr for gx, gy, gr in gaps):
            continue
        pts.append((q, dd, top))
    order = sorted(range(len(pts)), key=lambda i: rng.random() + 0.4 * (pts[i][1] > 0.15))
    for n_, i in enumerate(order):
        q, dd, top = pts[i]
        under = float(np.clip((q[1] - top) / (0.3 * H), 0, 1))
        lit = tone * float(np.clip(1.0 - 0.7 * under + rng.normal(0, 0.16), 0.12, 1.0)) * (0.55 + 0.45 * n_ / len(pts))
        if rng.random() < 0.13:  # (a hole between the spurs: the dark within)
            lit *= 0.25
        spur(cv, rng, q, rng.normal(0, 1.2), L, lit, 0.5 + 2.0 * n_ / len(pts), int(rng.integers(2, 4)), new=0.2 * (1 - under))
    for _ in range(int(W / 9)):  # (thin shoots standing out of the edge, a leaf or two on each)
        t = rng.uniform(-2.4, 2.4)
        bx, by, rx, ry = blobs[int(rng.integers(len(blobs)))]
        q = np.array([bx + math.sin(t) * rx * 0.9, by - math.cos(t) * ry * 0.9])
        if depth(q)[0] > 0.12:
            continue
        a = t * 0.6 + rng.normal(0, 0.4)
        e = q + bu._dir(a) * L * rng.uniform(2.0, 5.5)
        if bu._inside(e, rect, m) and bu._inside(q, rect, m):
            c = HAW_SHOOT if rng.random() < 0.6 else HAW_TWIG
            cv.capsule(q, e, 0.55, 0.4, c[0], c[1], hamp=0.8, rough=0.8, shade=0.1, hbase=2.6)
            for f in rng.uniform(0.3, 1.0, int(rng.integers(1, 4))):
                haw_leaf(cv, rng, q + (e - q) * f, a + rng.normal(0, 1.0), L * rng.uniform(0.8, 1.1), tone * rng.uniform(0.6, 1.0), 3.0, new=0.5)


def paint_leaf(cv, rng):
    """The cells. A leaf is 3 cm: on the cards these cells are laid on (a branch's end 0.75-1.1 m, a spray
    0.6-0.9 m, the bare twig 0.5-0.7 m, the lighter twins' boughs 1.3-2.6 m) that is about 12, 12, 13 and 5 px,
    drawn a little bigger (14, 13, 15, 5.5) to stand at 30 m."""
    for k, rect in enumerate(BOUGHS):
        hspray(cv, rng, rect, 14.0, 8 + k, spread=1.05, lump=0.2, fork=0.36, tuft=(2, 4), dens=0.95, reach=(0.62, 1.0))
    for k, rect in enumerate(SPRAYS):
        hspray(cv, rng, rect, 13.0, (6, 7, 5)[k], spread=(0.9, 1.0, 0.75)[k], lump=0.24, fork=0.34, w0=2.4, tuft=(2, 4), dens=0.95, haws=(0, 5, 0)[k])
    hspray(cv, rng, BARE, 15.0, 3, spread=0.5, lump=0.12, fork=0.42, w0=3.6, tuft=(1, 2), dens=0.07, thorns=0.6, shade=0.2, dead=True, step=0.95, reach=(0.75, 1.0))
    for rect in MASS:
        hmass(cv, rng, rect, 5.6, tone=0.95, holes=2)


def build_textures():
    rng = np.random.default_rng(11501)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    bark_thorn(cv, rng)
    paint_leaf(cv, rng)
    finish_cards(cv, ATLAS, 1.1)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
# EZ-Tree's oak_medium by way of build_oak.py's forked oak, build_med_trees.py's olive and build_canyon_trees.py's
# Utah juniper (a short bole dividing into a few limbs given by hand, the leader tilted to be one of them, three
# levels: limbs, boughs, twigs; the grown crown then drawn to its size, `crown`). What is changed, from the
# reference photographs:
#
# The wood. The bole 0.5-1.5 m and thin (0.08-0.1 m in radius under a tree of 3-5 m; the veteran's two shells
# 0.15 and 0.19 m), leaning to leeward from the ground (`lean`), crooked (gnarl .14-.2), a little ribbed and wrung,
# the veteran's deeply (`flute` .3, `spiral`); four or five limbs, crooked (gnarl .3-.36), bare for their first
# third, round (no `limb_flute`: build_woodtrees.py's tube_fluted() sets its first ring on the ground, which is
# right for a bole and wrong for a limb); six boughs to a limb and four or five twigs to a bough, short and crooked: a hawthorn's wood is a mass
# of thin wiry twigs, here the tubes' ends, the bark ribbons and the cells' own painted twigs.
#
# The wind (ours; ThornTree.skeleton, `wind`): grow() makes a rounded crown whatever its angles. After it is grown
# and drawn to its size, every point above the fork is (1) carried to leeward, the more the higher it stands
# above the fork and the further out it is (`sweep`: the crown streams, the limbs come level), (2) drawn in
# towards the trunk if it is to windward of it (`clip`: the windward side is short dense stubs), and (3) pressed
# down, the more the further to windward (`slant`: the top is a wedge, low to windward and rising to leeward, as
# the wind and its salt clip it); then (4) what is to leeward of the fork is turned down towards level about it, the
# more the further out (`level`: the limbs run out, they do not climb), and (5) the crown is drawn in across the
# wind (`narrow`: it is longer than it is wide). A sheltered tree has a touch of (1) to (3). (A first thorn_0, a
# crown as high as wide sheared by `sweep` alone, was a sausage standing at 45 degrees.) `thin`: this share of the
# twigs is stripped: no leaf, a bare twig card at the end: the gaps in a moor thorn's leaf.
#
# The leaf. As the juniper's, a card stands at every leaf spot (CanyonTree.stand()), here following its twig more
# and leaning out and to leeward (`stand`, `blow`; never lying level: ThornTree.stand()): a spray 0.6-0.9 m of zig-zag twigs and spurs of leaves, a
# third of them a branch's end, a few a bare thorny twig standing out of the crown (`tips`); a crossed pair at
# each twig's end. Within them, at full weight too, each bough's leaf as a crossed pair of the dense cell (`heart`)
# so that the crown is a dense mass, dark within, and not a cloud of separate sprays. `dead`: these limbs carry no
# leaf: bare twig cards stand at their boughs' and twigs' ends (the veteran's twiggy top).
#
# The lighter twins (CanyonTree.mid(), far(), mass()): each bough's leaf (mid) or each limb's and then each
# bough's (far) as a crossed pair of upright cards of the dense cell, where that leaf stands.
# `limbs`: (place up the bole, angle, azimuth, length x, radius x).
def thorn_habit(seed, h, width, bole, r, reach, limbs, tilt=(28, 0), lean=(0.0, 0.0), **kw):
    P = bft.habit(
        seed=seed, levels=3, length=[bole, reach, reach * 0.46, reach * 0.24], radius=[r, 0.68, 0.56, 0.5], sections=[4, 7, 3, 1], segments=[10, 6, 3, 3],
        children=[len(limbs), 6, 5], angle=[0, 50, 56, 50], start=[0, 0.34, 0.22, 0.1], taper=[0.2, 0.74, 0.65, 0.8], gnarl=[0.14, 0.32, 0.34, 0.26],
        twist=[0.3, 0.2, 0.0, 0.0], limbs=limbs, leader=1.0, leader_tilt=tilt, fscale=[-1.0, -1.0, -0.4, 0.0], up_bias=[0, 0.0, 0.3, 0.3],
        flare=0.4, vary=0.3, lean=lean, floor=0.8, flute=0.12, spiral=1.0, limb_flute=0.0,
        leaves=dict(count=5, start=0.1, angle=52, size=(0.6, 0.9), tips=0.07, boughs=0.34), stand=(0.9, 0.55, 0.5), blow=0.3, seat=0.3, mass_v0=0.1,
        heart=True, crown=(width, h), wind=dict(sweep=0.0, clip=0.0, slant=0.0), tiers="tree", kind="olive")
    P.update(kw)
    return P


def tstem(at, seed, lean, bole, r, reach, limbs, tilt, **kw):
    """One stem of a thorn of several (build_woodtrees.py's `stems`)."""
    return dict(dict(at=at, seed=seed, lean=lean, length=[bole, reach, reach * 0.46, reach * 0.24], radius=[r, 0.68, 0.56, 0.5], limbs=limbs,
                     children=[len(limbs), 6, 5], leader_tilt=tilt), **kw)


HABITS = {
    # The lone wind-bent thorn of the moor and the cliff-top (ref_hawthorn_03): 2.8 m; a thin trunk leaning hard to
    # leeward, forking at a metre; every limb turned downwind and run out near level, the crown streaming 4 m to
    # leeward of the foot and 2.8 m across, a third of its twigs stripped, the windward side stubs.
    "thorn_0": thorn_habit(11511, 3.4, 3.5, 1.15, 0.085, 1.4, [(0.55, 70, 185, 0.6, 0.5), (0.74, 62, 20, 0.95, 0.75), (0.88, 56, 330, 1.0, 0.8), (0.97, 50, 60, 0.9, 0.8)],
                           tilt=(34, 0), lean=(0.42, math.pi), gnarl=[0.2, 0.36, 0.36, 0.26], twist=[0.5, 0.3, 0.0, 0.0], flute=0.14, spiral=1.8,
                           wind=dict(sweep=0.62, clip=0.6, slant=0.45, level=0.36, narrow=0.36), blow=0.45, floor=1.1, heart=False, thin=0.3, children=[4, 4, 3], start=[0, 0.55, 0.34, 0.1],
                           leaves=dict(count=2, start=0.4, angle=52, size=(0.42, 0.8), tips=0.14, boughs=0.3)),
    # A squat wind-clipped dome (ref_hawb_130; the clipped side of ref_hawthorn_03): 2.7 m and 3.5 m across, three
    # stems parting at the ground, clothed to the knee, dense; low to windward, rising to leeward.
    "thorn_1": thorn_habit(11522, 3.0, 3.7, 0.5, 0.08, 1.5, [], flare=0.3, floor=0.45, wind=dict(sweep=0.3, clip=0.3, slant=0.42), blow=0.5, thin=0.08,
                           leaves=dict(count=5, start=0.1, angle=52, size=(0.55, 0.8), tips=0.06, boughs=0.34),
                           stems=[tstem((0.12, 0.0), 11522, 0.3, 0.55, 0.085, 1.5, [(0.5, 84, 30, 0.9, 0.6), (0.72, 66, 300, 0.95, 0.7), (0.93, 44, 120, 1.0, 0.9)], (26, 20)),
                                  tstem((-0.1, 0.1), 11523, 0.26, 0.45, 0.075, 1.4, [(0.55, 86, 150, 0.85, 0.6), (0.75, 68, 230, 0.9, 0.7), (0.94, 46, 60, 0.95, 0.9)], (26, 200)),
                                  tstem((-0.06, -0.12), 11524, 0.3, 0.5, 0.06, 1.3, [(0.6, 84, 270, 0.9, 0.7), (0.94, 50, 340, 0.9, 0.9)], (30, 280))]),
    # The sheltered tree of the coast's hedges and combes (ref_hawthorn_27, ref_hawb_022): 5.6 m, upright, a clear
    # trunk of 1.4 m, a dense rounded crown 4.8 m across, shoots standing out of it.
    "thorn_2": thorn_habit(11533, 5.6, 4.7, 1.5, 0.1, 2.3, [(0.62, 68, 200, 0.8, 0.6), (0.74, 58, 70, 0.9, 0.7), (0.85, 50, 310, 0.95, 0.75), (0.93, 42, 140, 0.95, 0.8),
                                                            (0.98, 32, 250, 0.9, 0.85)],
                           tilt=(14, 40), lean=(0.05, math.pi), floor=1.25, flare=0.3, flute=0.06, wind=dict(sweep=0.08, clip=0.0, slant=0.06), blow=0.12, thin=0.05, gnarl=[0.1, 0.26, 0.3, 0.24],
                           leaves=dict(count=5, start=0.1, angle=52, size=(0.7, 1.0), tips=0.06, boughs=0.36), start=[0, 0.3, 0.2, 0.1]),
    # An old gnarled veteran (ref_hawb_205): 4.4 m to its dead top, a fluted grey trunk split long ago into two shells 0.3-0.4 m
    # through that lean apart from one foot, each wrung; the top partly dead: two limbs bare and twiggy.
    "thorn_3": thorn_habit(11544, 4.1, 4.3, 1.2, 0.2, 1.9, [], flare=0.5, flute=0.3, spiral=1.6, floor=1.0, gnarl=[0.18, 0.36, 0.36, 0.26],
                           wind=dict(sweep=0.3, clip=0.25, slant=0.22), blow=0.4, dead=[0, 5], thin=0.12,
                           stems=[tstem((0.17, 0.0), 11544, 0.2, 1.3, 0.19, 1.9, [(0.6, 72, 320, 0.8, 0.5), (0.8, 54, 70, 1.0, 0.65), (0.95, 40, 200, 0.9, 0.7)], (20, 10),
                                        radius=[0.19, 0.5, 0.56, 0.5]),
                                  tstem((-0.15, 0.03), 11545, 0.24, 1.05, 0.15, 1.7, [(0.7, 66, 150, 0.9, 0.6), (0.92, 46, 260, 0.9, 0.7)], (24, 170),
                                        radius=[0.15, 0.55, 0.56, 0.5])]),
}

# Sizes the check holds them to: (height, the crown's greatest width) ranges.
SIZE_OK = {"thorn_0": ((2.6, 3.4), (2.8, 4.6)), "thorn_1": ((2.4, 3.1), (3.2, 4.8)), "thorn_2": ((5.0, 6.1), (3.8, 5.6)), "thorn_3": ((3.5, 4.7), (3.4, 5.2))}  # (thorn_3: its dead top stands out of the full tree alone)


class ThornTree(bct.CanyonTree):
    """CanyonTree (the fork and its collars, the ribbed bole, the crown drawn to its size, dead limbs, the leaf as
    cards standing at the leaf spots, the lighter twins' clumps), bent by the wind (skeleton()), with a dense heart
    at full weight and bare twig cards on its dead limbs."""

    def skeleton(self, P):
        sk = super().skeleton(P)
        W = P["wind"]
        spots = np.array([lf[0] for b in sk for lf in b["leaves"]])
        tops = [b["secs"][-1][0] for b in sk if b["level"] == 0]
        fork = np.mean(tops, axis=0)
        yf = min(float(t[1]) for t in tops)
        top = float(spots[:, 1].max())
        half = max(0.5 * float(np.ptp(spots[:, 0])), 0.5)
        far = max(float(np.linalg.norm(spots - fork, axis=1).max()), 0.5)
        floor, span = P["floor"], max(top - yf, 0.5)

        def moved(p):
            q = np.array(p, float)
            if q[1] <= yf - 0.2:
                return q
            t = float(bp.smoothstep(yf - 0.2, yf + 0.5, q[1]))
            u = max(0.0, (q[1] - yf) / span)
            d = min(float(np.linalg.norm(q - fork)) / far, 1.3)  # how far along its limb
            xr = q[0] - fork[0]
            q[2] = fork[2] + (q[2] - fork[2]) * (1 - W.get("narrow", 0.0) * t)  # (drawn in across the wind)
            if xr < 0:
                xr *= 1 - W["clip"] * t
            q[0] = fork[0] + xr + t * W["sweep"] * span * (0.3 * u + 0.7 * d ** 1.3)
            ww = float(np.clip(0.5 - 0.5 * (q[0] - fork[0] - W["sweep"] * span * 0.4) / half, 0, 1))  # 1 to windward .. 0 to leeward
            y = yf + (q[1] - yf) * (1 - W["slant"] * ww * t)
            dx, dy = q[0] - fork[0], y - yf
            if W.get("level") and dx > 0 and dy > 0:  # (the leeward limbs brought down towards level, the more the further out)
                k = 1 - W["level"] * t * float(bp.smoothstep(0.1, 0.6, d))
                phi, rr = math.atan2(dy, dx) * k, math.hypot(dx, dy)
                q[0], y = fork[0] + rr * math.cos(phi), yf + rr * math.sin(phi)
            if W.get("cap"):  # (the top pressed level: the limbs run out under it)
                y = yf + bst._softmin(y - yf, W["cap"] * span, 0.12 * span)
            q[1] = max(y, min(q[1], floor + 0.1))
            return q
        rng = np.random.default_rng(P["seed"] + 57)
        for b in sk:
            if b["level"] == 3 and b["leaves"] and rng.random() < P.get("thin", 0.0):  # (a twig the wind has stripped: a gap in the leaf)
                b["leaves"], b["stripped"] = [], True
            b["secs"] = [(moved(p), R, r) for p, R, r in b["secs"]]
            b["leaves"] = [(moved(p), R, e) for p, R, e in b["leaves"]]
        return sk

    def stand(self, o, tw, h, rect, n=1):
        """The leaf at a spot: a card (or n) standing on along its twig, up, out of the crown and to leeward
        (P["stand"], P["blow"]) from a little under the spot. CanyonTree's lets a card that leans far over lie level,
        and from the side a level card is a smear: here a card's plane stands within 50 degrees of the plumb plane
        through its axis, and a second card is turned 50-70 degrees from the first, never square to it."""
        P, rng = self.P, self.rng
        if self.lod == "mid":  # (the mid twin's are asked for a third bigger: no higher than the full tree's stand)
            h = min(h, 1.05 * P["leaves"]["size"][1])
        out = np.array([o[0] - self.heart[0], 0.0, o[2] - self.heart[2]])
        out = bo.unit(out) if np.linalg.norm(out) > 0.2 else np.zeros(3)
        kt, ku, ko = P["stand"]
        axis = bo.unit(bo.unit(tw) * kt + UP * ku + out * ko + WIND * P.get("blow", 0.0) + rng.normal(0, 0.2, 3))
        if axis[1] < 0.12:  # (none hangs)
            axis = bo.unit(axis + UP * (0.12 - axis[1]))
        flat = np.cross(axis, UP)
        if np.linalg.norm(flat) < 0.35:  # (a plumb card: any way round)
            a = rng.uniform(0, 2 * math.pi)
            flat = np.cross(axis, np.array([math.cos(a), 0.0, math.sin(a)]))
        flat = bo.unit(flat)
        up = np.cross(flat, axis)
        w = h * bo._aspect(rect)
        roll = rng.uniform(-0.6, 0.6)
        for k in range(n):
            a = roll + k * (1 if roll < 0 else -1) * rng.uniform(0.7, 1.0)
            side = bo.unit(up * math.cos(a) + flat * math.sin(a))
            base = np.asarray(o, float) - axis * h * P.get("seat", 0.3)
            low = min(base[1], base[1] + axis[1] * h) - abs(side[1]) * w * 0.5
            base = base + UP * max(0.0, P["floor"] - low)
            bu.card(self.mb, rng, base, axis, side, h * (1.0 if k == 0 else rng.uniform(0.85, 1.0)), w, rect, self.cn, 0.0, None)

    def mass(self, pts, n=2, pad=0.45):
        super().mass(pts, n, 0.7 * pad)

    def bare(self, k=1.0):
        """A dead limb's twigs, and the twigs the wind has stripped: a bare twig card standing on along each one's end."""
        rng = self.rng
        for b in self.sk:
            if not (b.get("dead") or b.get("stripped")) or b["level"] < 2 or len(self.mb.tris) + 4 > self.limit:
                continue
            p, q = np.asarray(b["secs"][-1][0], float), np.asarray(b["secs"][-2][0], float)
            d = bo.unit(p - q)
            if rng.random() < k:
                self.stand(p, d * 2.0, rng.uniform(0.55, 0.85), BARE, 2 if b["level"] == 3 else 1)

    def full(self):
        P, rng, sk = self.P, self.rng, self.sk
        if P.get("heart"):  # the crown's heart: each bough's leaf as a clump of the dense cell
            keep = self.limit
            self.limit = 10 ** 9
            for i in self.live(2):
                pts = self.spots_of(i)
                if len(pts) >= 3:
                    self.mass(pts, n=2, pad=0.25)
            self.limit = keep
        super().full()
        self.bare()
        return self.mb

def kit():
    return dict(atlas=ATLAS, bark=BARK, boughs=BOUGHS, sprays=SPRAYS, tips=[BARE], canopy=CANOPY, mass=MASS, vper=bo.VPER, limits=LIMITS)


def tree(name, suf=""):
    # (CanyonTree's cells are its module's: the same layout, build_oak.py's)
    return ThornTree(HABITS[name], LOD[suf], kit())


PLANTS = {name + suf: (ATLAS, (lambda name=name, suf=suf: tree(name, suf).build()), LIMITS[suf]) for name in HABITS for suf in LOD}
# The models these replace (build_last.py's, which wear its "hedge" atlas), for the lineup.
OLD = {"hawthorn_0": "hedge", "hawthorn_1": "hedge"}


def measure(name):
    mb = tree(name).build()
    v = np.array(mb.verts)
    return float(v[:, 1].max()), float(np.ptp(v[:, 0])), float(np.ptp(v[:, 2]))


def check(names=None):
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    sel = {k: v for k, v in PLANTS.items() if not names or k.replace("_mid", "").replace("_far", "") in names}
    bu.ATLASES, bu.PLANTS, bu.PROPS = [ATLAS], sel, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in HABITS:
        if names and name not in names:
            continue
        (h0, h1), (w0, w1) = SIZE_OK[name]
        full = None
        for suf in LOD:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + suf + ".glb"))
            pos = bu.accessor(j, b, j["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
            h, sx, sz = float(pos[:, 1].max()), float(np.ptp(pos[:, 0])), float(np.ptp(pos[:, 2]))
            reach = float(np.hypot(pos[:, 0], pos[:, 2]).max())
            lee = float(pos[:, 0].max() + pos[:, 0].min())  # (over 0: it reaches further to leeward than to windward)
            full = full or (h, max(sx, sz))
            same = abs(h - full[0]) < 0.15 * full[0] and abs(max(sx, sz) - full[1]) < 0.25 * full[1]  # (a twin is its tree's size)
            good = h0 <= h <= h1 and w0 <= max(sx, sz) <= w1 and same and lee > -0.3
            print("%-14s height %.1f m  crown %.1f x %.1f m  nothing beyond %.2f m of the foot, %+.1f m to leeward%s" % (
                name + suf, h, sx, sz, reach, 0.5 * lee, "" if good else "   FAIL: size"))
            ok = ok and good
    print("hawthorn trees checks passed" if ok else "hawthorn trees checks FAILED")
    return ok


def colours():
    for name in HABITS:
        c = bo.model_colour(name, ATLAS, LEAF_CELLS)[0]
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in c)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def _stage(res, samples):
    """build_utah.py's stage, its red sand turned to a moor's grass."""
    import bpy
    sc = bu.stage(res, samples=samples)
    for m in bpy.data.materials:
        if m.name.startswith("ground"):
            m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.16, 0.2, 0.07, 1)
    return sc


def _with_plants(fn):
    saved = bu.PLANTS
    bu.PLANTS = dict(saved, **PLANTS, **{n: (a, None, 0) for n, a in OLD.items()})
    try:
        return fn()
    finally:
        bu.PLANTS = saved


def render_row(names, out, res=(2400, 1300), gap=1.2, samples=24, az=-90, el=3.0, lens=85, fill=1.0, dist=None):
    """A row of models side by side with a 1.8 m figure and its ranging pole (2 m with its top), on grass, seen
    square to the wind (leeward to the right). The models these replace (OLD) are drawn with their own atlas."""
    import bpy
    from mathutils import Vector
    bp.reset_scene()

    def go():
        x, obs = 0.0, []
        bu.human(x, -1.0)
        x += 1.5
        for name in names:
            lo, hi = brtt._extent(name)
            x += -lo[0] + gap
            obs += bu.load_model(name, x=x)
            x += hi[0]
        bpy.context.view_layer.update()
        sc = _stage(res, samples)
        lo, hi = bu.bounds(obs)
        bu.aim(sc, [-1.5, -1.0, 0.0], [x + 0.5, 1.0, hi[2]], az, el, lens=lens, fill=fill)
        if dist:  # from eye height, `dist` metres off the row's middle
            cam = sc.camera
            cam.data.lens = lens
            cam.location = Vector((0.5 * x, -dist, 1.6))
            cam.rotation_euler = (Vector((0.5 * x, 0.0, 0.42 * hi[2])) - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    _with_plants(go)


def render_eye(name, out, dist=5.0, eye=1.6, look=1.6, az=-90.0, res=(1000, 1000), lens=24, samples=32):
    """One model from eye height, `dist` metres from its foot, square to the wind: as a rider passes it."""
    import bpy
    from mathutils import Vector
    bp.reset_scene()

    def go():
        bu.load_model(name)
        bu.human(-1.2, 0.5)
        sc = _stage(res, samples)
        lo, hi = brtt._extent(name)
        mid = 0.5 * (lo[0] + hi[0]) * 0.6
        a = math.radians(az)
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.data.lens = lens
        cam.location = Vector((mid + math.cos(a) * dist, math.sin(a) * dist, eye))
        cam.rotation_euler = (Vector((mid, 0.0, min(look, 0.5 * hi[1] + 0.3))) - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(cam)
        sc.camera = cam
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    _with_plants(go)


def close(out, names=None, tmp="/tmp/hawthorn_close", **kw):
    """Every tree from eye height at 5 m, side by side."""
    from PIL import Image
    os.makedirs(tmp, exist_ok=True)
    tiles = []
    for name in names or list(HABITS):
        p = os.path.join(tmp, name + ".png")
        render_eye(name, p, **kw)
        tiles.append(Image.open(p).convert("RGB"))
    w, h = tiles[0].size
    sheet = Image.new("RGB", (len(tiles) * w, h))
    for k, t in enumerate(tiles):
        sheet.paste(t, (k * w, 0))
    sheet.save(out)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    outs = [a for a in args if a.endswith(".png")]
    args = [a for a in args if a not in outs]
    names = [a for a in args if a in HABITS]
    what = {a for a in args if a not in names} or {"textures", "models", "check"}
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names
    if "textures" in what:
        build_textures()
        print("wrote", ATLAS, "atlas")
    if "models" in what:
        for name in HABITS:
            if not sel(name):
                continue
            for suf in LOD:
                mb = finish_plant(tree(name, suf).build())
                assert len(mb.tris) <= LIMITS[suf] or os.environ.get("NOBUDGET"), (name + suf, len(mb.tris), "over the triangle budget")
                bp.export_model(name + suf, ATLAS, mb)
                print("  %s%s: %d triangles" % (name, suf, len(mb.tris)))
            print("%s: height %.1f m, crown %.1f x %.1f m" % ((name,) + measure(name)))
    if "check" in what and not check(names):
        sys.exit(1)
    if "colours" in what:
        colours()
    if "previews" in what:
        render_row(list(OLD) + [n for n in HABITS if sel(n)], os.path.join(PREV, "hawthorn_trees_lineup.png"), res=(3600, 1100))
        render_row(["thorn_0%s" % s for s in LOD] + ["thorn_2%s" % s for s in LOD], os.path.join(PREV, "thorn_lods.png"), res=(3000, 1000))
    far_out = next((o for o in outs if "far" in os.path.basename(o)), None)
    if "far" in what:  # the row from eye height at 45 m
        render_row([n for n in HABITS if sel(n)], far_out or "/tmp/hawthorn_far.png", res=(2000, 700), dist=45.0, lens=60)
    if "close" in what:
        close(next((o for o in outs if o != far_out), "/tmp/hawthorn_close.png"), [n for n in HABITS if sel(n)])


if __name__ == "__main__":
    main()
