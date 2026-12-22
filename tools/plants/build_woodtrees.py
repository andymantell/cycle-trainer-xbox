# build_woodtrees.py - the English woods' other trees at their real size, as build_oak.py made the oaks: common beech
# (Fagus sylvatica: beech_0..2), hornbeam (Carpinus betulus: hornbeam_0..2), field maple (Acer campestre: maple_0..2)
# and silver birch (Betula pendula: silverbirch_0..2), in late April / May leaf. Three habits of each (index 0..2: see
# HABITS), each with two lighter twins of the same skeleton, NAME_mid and NAME_far, as the oaks have.
#
# The skeletons are grown by build_oak.py's grow(), a Python port of EZ-Tree's branching model
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js: generateBranch, generateChildBranches, generateLeaves),
# and meshed by its Oak class, given each species' own atlas (a "kit"). EZ-Tree has no beech, hornbeam, maple or
# birch: each habit here starts from the numbers of the EZ-Tree preset nearest to it (src/lib/presets/*.json: ash_*
# for beech, hornbeam and field maple; aspen_* (its "birch" bark, two branch levels, a long trunk, small leaves) for
# silver birch) and is then changed towards the species from reference photographs; the comments at each habit say
# which preset, what was changed and why. Only the algorithm and the parameters' ideas are taken: none of EZ-Tree's
# images is used.
#
#     EZ-Tree is MIT licensed:
#
#     MIT License
#
#     Copyright (c) 2024 Daniel Greenheck
#
#     Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
#     documentation files (the "Software"), to deal in the Software without restriction, including without limitation
#     the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and
#     to permit persons to whom the Software is furnished to do so, subject to the following conditions:
#
#     The above copyright notice and this permission notice shall be included in all copies or substantial portions of
#     the Software.
#
#     THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
#     THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#     AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
#     CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
#     IN THE SOFTWARE.
#
# The leaves and barks are our own, painted an atlas to a species ("beech", "hornbeam", "maple", "silverbirch") from
# reference photographs (not shipped; listed in game/assets/plants/CREDITS.md), the leaves about twice life as the
# oak's are, so that their shape still reads at the trail's distance, in build_spring.py's spring colours:
#   beech       an oval pointed leaf with a wavy edge and straight parallel veins, lime green, alternate in flat
#               sprays, the brown bud scales still hanging at the shoots; smooth silver-grey bark (painted, with the
#               Poly Haven scan chinese_hackberry_bark, CC0, laid over it: smooth, with pale lichen blotches)
#   hornbeam    a narrower oval leaf, sharply double-toothed and pleated along its many veins, green catkins hanging;
#               smooth grey bark in sinuous pale and dark streaks over the flutes of the bole (painted)
#   maple       a small leaf of five blunt lobes on a long red stalk, in opposite pairs, the youngest bronze; corky,
#               finely fissured grey-brown bark (painted, with the Poly Haven scan tree_bark_03, CC0)
#   silverbirch a small triangular double-toothed leaf on a long stalk, along thin dark twigs that hang; white bark
#               with black lenticels and diamonds, black and rugged at the foot of the trunk (painted)
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_woodtrees.py              # textures + models + check + previews
#     python3 -I tools/plants/build_woodtrees.py textures     # only the atlases
#     python3 -I tools/plants/build_woodtrees.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_woodtrees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_woodtrees.py previews     # the Cycles lineup (slow: the trees are big)
#     python3 -I tools/plants/build_woodtrees.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_woodtrees.py models beech_1 maple   # a model's or a species' name narrows it
#     python3 -I tools/plants/build_woodtrees.py review DIR   # the review sheets (lineup, against the references,
#                                                             # the three weights, the atlases) as JPEGs into DIR
#     python3 -I tools/plants/build_woodtrees.py autumn [...] # the same steps for the autumn trees: <species>au_N with
#                                                             # the atlases "<species>au" (the same skeletons, the
#                                                             # leaves turning and some fallen: see AU and AUTUMN; the
#                                                             # oaks' are build_oak.py autumn, to be run first)
#
# Output (relative to the repo root):
#     game/assets/models/{beech,hornbeam,maple,silverbirch}_{0,1,2}{,_mid,_far}.glb
#     game/assets/plants/textures/{beech,hornbeam,maple,silverbirch}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/woodtrees_lineup.png
#     (autumn: ...au_{0,1,2}{,_mid,_far}.glb, ...au_{albedo.jpg,...}, previews/woodtrees_autumn_lineup.png)
#
# Conventions as build_oak.py: Y up, metres, origin at the base, one mesh / one primitive, material "plant:<atlas>",
# nothing but the trunk (or the stems of a tree of several) below 2.2 m (CLEAR), no card or branch below 3.4 m
# (FLOOR: the birch's hanging twigs too), no limb leaves a trunk below 3.5 m. Fixed seeds: deterministic. These models
# are at their real height: the game must not stretch them.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_spring as bs  # noqa: E402  (the Spring woods' leaf palettes and bark recipes)
import build_oak as bo  # noqa: E402  (grow(), the mesh builder, the spray planner)
from build_plants import Canvas, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import _mix, finish_plant, paint_bark  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
CLEAR, FLOOR, LIMITS, LOD = bo.CLEAR, bo.FLOOR, bo.LIMITS, bo.LOD
SPECIES = ["beech", "hornbeam", "maple", "silverbirch"]  # (the atlases' names, and the models' prefixes)

# The atlases are laid out as the oak's: the bark strip at x 0-96, then the leaf cells (the twig's foot at the bottom
# centre of each).
BARK, BOUGHS, SPRAYS, TIPS, CANOPY, VPER = bo.BARK, bo.BOUGHS, bo.SPRAYS, bo.TIPS, bo.CANOPY, bo.VPER
LEAF_CELLS = BOUGHS + SPRAYS + TIPS + [CANOPY]
# The silver birch's strip is in three parts, so that the trunk can be black and rugged at the foot and white above
# (see WoodTree.bark): the dark twigs and the fading of the white into them, the white bark, the foot of the trunk.
BIRCH_TWIG = (0, 0, 96, 64)        # thin wood: dark purple-brown (the twig ribbons take this)
BIRCH_FADE = (0, 0, 96, 160)       # ... and below it the white coming in: laid once along a limb's thin end
BIRCH_WHITE = (0, 160, 96, 736)    # the white bark: tiles up the trunk and the stout limbs (BIRCH_VWHITE metres)
BIRCH_FOOT = (0, 736, 96, 1024)    # the lowest BIRCH_VFOOT metres of the trunk: rugged black, breaking up into the white
BIRCH_VWHITE, BIRCH_VFOOT, BIRCH_THIN = 3.0, 2.2, 0.04


def kit(atlas, **more):
    return dict(dict(atlas=atlas, bark=BARK, boughs=BOUGHS, sprays=SPRAYS, tips=TIPS, canopy=CANOPY, vper=VPER, limits=LIMITS), **more)


KITS = {"beech": kit("beech"), "hornbeam": kit("hornbeam"), "maple": kit("maple"),
        "silverbirch": kit("silverbirch", bark=BIRCH_WHITE, twig=BIRCH_TWIG, vper=BIRCH_VWHITE * 0.36 / 0.17)}


# ----------------------------------------------------------------------------------------------
# painting: the leaves
# ----------------------------------------------------------------------------------------------
def blade(cv, rng, b, ang, L, col, hw=0.3, peak=0.87, full=0.85, tip=0.3, nv=7, shear=0.9, tooth=0.0, double=0.0, wave=0.0,
          vein=0.1, pleat=0.0, curl=0.0, rough=0.5, hbase=0.0):
    """A simple leaf's blade from its base b along ang (0 = up the image, clockwise positive), L long, its half width
    hw of its length: widest where `peak` puts it (under 1: below the middle), drawn out to a point by `tip`; nv
    pairs of straight veins leaving the midrib forward (`shear`), each ending in a tooth (`tooth` deep, with a smaller
    one between if `double`) or the crest of a wave (`wave`); the blade pleated along the veins by `pleat`."""
    dx, dy = math.sin(ang), -math.cos(ang)
    b = np.asarray(b, float)
    end = b + L * np.array([dx, dy])
    r = hw * L * 1.3 + abs(curl) * L * 0.3
    win = cv.window(min(b[0], end[0]) - r, min(b[1], end[1]) - r, max(b[0], end[0]) + r, max(b[1], end[1]) + r)
    if win is None:
        return
    sub, x, y = win
    u = ((x - b[0]) * dx + (y - b[1]) * dy) / L
    ac = (x - b[0]) * dy - (y - b[1]) * dx
    uc = np.clip(u, 0, 1)
    ac = ac - curl * L * uc * (1 - uc)
    v = np.abs(ac) / L
    env = np.sin(np.pi * uc ** peak) ** full * (1 - tip * smoothstep(0.55, 1.0, uc))
    saw = (nv * (u - shear * v) + rng.random() + np.where(ac > 0, 0.0, 0.5)) % 1.0  # (the veins alternate side to side)
    edge = 1 - tooth * (1 - saw) - double * (1 - (2.5 * saw) % 1.0) + wave * np.sin(2 * np.pi * saw)
    hwp = hw * env * edge
    sd = np.maximum((v - hwp) * L, np.maximum(-u, u - 1) * L)
    cov = np.clip(0.5 - sd * cv.pxs, 0, 1)
    if not cov.any():
        return
    q = np.clip(ac / L / np.maximum(hw * env, 1e-9), -1, 1)
    near = np.minimum(saw, 1 - saw)
    lum = (1 + 0.12 * q + 0.2 * (1 - np.abs(q)) ** 8 * (u < 0.95) - 0.08 * (1 - uc) + vein * np.exp(-(near / 0.1) ** 2) * (np.abs(q) > 0.08)
           + pleat * np.cos(2 * np.pi * saw))
    if callable(col):  # (an autumn leaf: its colour changes across the blade, see build_oak.Autumn)
        col = col(sub, uc, q)
    cv.put(sub, cov, col * lum[..., None], hbase + 1.0 * (1 - 0.6 * q * q) + 2.0 * pleat * np.cos(2 * np.pi * saw), rough)


def lobed(cv, rng, c, ang, R, col, rough=0.5, hbase=0.0):
    """A field maple's blade from the top of its stalk c, its middle lobe R long along ang: five blunt lobes spread
    like a hand (the lowest pair small, pointing sideways and a little back, which makes the heart-shaped base), the
    three great ones with a blunt shoulder each side, the sinuses cut about half way in."""
    c = np.asarray(c, float)
    win = cv.window(c[0] - R * 1.1, c[1] - R * 1.1, c[0] + R * 1.1, c[1] + R * 1.1)
    if win is None:
        return
    sub, x, y = win
    best, bq, bs_ = None, None, None
    spread = rng.uniform(0.86, 1.0)
    for da, ln, wc, bump in ((0.0, 1.0, 0.26, 0.075), (spread, 0.84, 0.25, 0.06), (-spread, 0.84, 0.25, 0.06),
                             (spread * 2.05, 0.5, 0.2, 0.0), (-spread * 2.05, 0.5, 0.2, 0.0)):
        a = ang + da + rng.normal(0, 0.04)
        dx, dy = math.sin(a), -math.cos(a)
        ll = R * ln * rng.uniform(0.93, 1.05)
        s = ((x - c[0]) * dx + (y - c[1]) * dy) / ll
        ac = ((x - c[0]) * dy - (y - c[1]) * dx) / ll
        sc = np.clip(s, 0, 1)
        w = wc / ln ** 0.5 * np.sqrt(np.clip(1 - sc ** 4.0, 0, 1)) * (0.75 + 0.25 * smoothstep(0.0, 0.3, sc)) + bump * np.exp(-((sc - 0.6) / 0.09) ** 2)
        sd = np.maximum(np.abs(ac) - w, np.maximum(-s - 0.04, s - 1)) * ll
        q = np.clip(ac / np.maximum(w, 1e-9), -1, 1)
        if best is None:
            best, bq, bs_ = sd, q, sc
        else:
            m = sd < best
            best, bq, bs_ = np.where(m, sd, best), np.where(m, q, bq), np.where(m, sc, bs_)
    cov = np.clip(0.5 - best * cv.pxs, 0, 1)
    if not cov.any():
        return
    lum = 1 + 0.1 * bq + 0.22 * (1 - np.abs(bq)) ** 7 * (bs_ < 0.92) - 0.07 * (1 - bs_) + 0.05 * bs_
    if callable(col):
        col = col(sub, bs_, bq)
    cv.put(sub, cov, col * lum[..., None], hbase + 1.0 * (1 - 0.5 * bq * bq), rough)


def _stalk(cv, p, ang, ln, col, w=0.8, hbase=0.0):
    e = np.asarray(p, float) + ln * np.array([math.sin(ang), -math.cos(ang)])
    cv.capsule(p, e, w, w * 0.85, col, col, hamp=0.5, rough=0.7, shade=0.1, hbase=hbase)
    return e


BRONZE = rgb(176, 138, 84)   # a field maple's youngest leaves
BUDSCALE = rgb(168, 112, 78)  # a beech's bud scales, still hanging at the foot of the new shoots


def beech_leaf(cv, rng, p, ang, ln, tier, young, hb, au=None):
    col, stalk = bs.beech_col(rng, False) * tier, rgb(120, 140, 60) * tier
    if au:  # (autumn: the canvas takes nothing if the leaf has fallen)
        cv, col, stalk = au.leaf(cv, p, tier)
    b = _stalk(cv, p, ang, 0.1 * ln, stalk, hbase=hb)
    blade(cv, rng, b, ang, 0.9 * ln, col, hw=rng.uniform(0.3, 0.34), peak=0.86, full=0.8, tip=0.3, nv=int(rng.integers(6, 8)), shear=0.85,
          wave=0.035, vein=0.1, pleat=0.035, curl=rng.normal(0, 0.06), rough=rng.uniform(0.36, 0.46), hbase=hb)


def hornbeam_leaf(cv, rng, p, ang, ln, tier, young, hb, au=None):
    col, stalk = bs.hornbeam_col(rng, False) * tier, rgb(128, 120, 70) * tier
    if au:
        cv, col, stalk = au.leaf(cv, p, tier)
    b = _stalk(cv, p, ang, 0.1 * ln, stalk, hbase=hb)
    blade(cv, rng, b, ang, 0.9 * ln, col, hw=rng.uniform(0.24, 0.275), peak=0.78, full=0.85, tip=0.42, nv=int(rng.integers(10, 13)), shear=0.75,
          tooth=0.2, double=0.09, vein=0.06, pleat=0.11, curl=rng.normal(0, 0.07), rough=rng.uniform(0.5, 0.6), hbase=hb)


def maple_leaf(cv, rng, p, ang, ln, tier, young, hb, au=None):
    col = bs.maple_col(rng, False) * tier
    if young:
        col = _mix(col, BRONZE * tier * rng.uniform(0.9, 1.08), young)
    sway = ang + rng.normal(0, 0.12)
    stalk = _mix(rgb(176, 84, 62), rgb(150, 150, 70), rng.random() ** 2) * tier
    if au:  # (the stalks stay red)
        cv, col, _ = au.leaf(cv, p, tier)
    c = _stalk(cv, p, sway, 0.42 * ln, stalk, w=0.75, hbase=hb)
    lobed(cv, rng, c, ang + rng.normal(0, 0.2), 0.58 * ln, col, rough=rng.uniform(0.42, 0.52), hbase=hb)


def birch_col(rng, tier):
    """A silver birch in May: a clear light green, a little yellow in the newest leaves."""
    return bs.ba.palette(rng, False, [rgb(110, 158, 48), rgb(136, 178, 58), rgb(162, 196, 74)], [(0.1, rgb(184, 200, 84)), (0.05, rgb(92, 136, 46))]) * tier


def birch_leaf(cv, rng, p, ang, ln, tier, young, hb, au=None):
    stalk = rgb(126, 132, 62) * tier
    if au:
        cv, col, stalk = au.leaf(cv, p, tier)
    b = _stalk(cv, p, ang + rng.normal(0, 0.15), 0.3 * ln, stalk, w=0.6, hbase=hb)
    spring = birch_col(rng, tier)
    blade(cv, rng, b, ang, 0.7 * ln, col if au else spring, hw=rng.uniform(0.36, 0.42), peak=0.52, full=0.82, tip=0.42, nv=int(rng.integers(6, 8)), shear=0.8,
          tooth=0.2, double=0.1, vein=0.05, pleat=0.02, curl=rng.normal(0, 0.05), rough=rng.uniform(0.4, 0.5), hbase=hb)


def beech_extra(cv, rng, node, head, L, tier):
    """The papery brown bud scales at the foot of a new shoot."""
    for _ in range(int(rng.integers(1, 4))):
        a = head + math.pi + rng.normal(0, 0.9)
        p = node + rng.normal(0, 0.05 * L, 2)
        cv.capsule(p, p + 0.2 * L * np.array([math.sin(a), -math.cos(a)]), 1.0, 0.5, BUDSCALE * tier, BUDSCALE * tier * 0.85, hamp=0.4, rough=0.75, shade=0.1,
                   hbase=0.4)


def chain(cv, rng, p, ln, w, col, sway=None):
    """A catkin hanging (down the cell) from p: a beaded chain."""
    sway = rng.normal(0, 0.12) if sway is None else sway
    k = max(4, int(ln / (w * 1.5)))
    for i in range(k):
        f = i / (k - 1)
        q = np.asarray(p, float) + np.array([sway * ln * f * f, ln * f])
        cv.capsule(q, q, w * (1 - 0.35 * f), w * (1 - 0.35 * f), col * rng.uniform(0.86, 1.1), col, hamp=0.6, rough=0.7, shade=0.0, hbase=0.7)


def hornbeam_extra(cv, rng, node, head, L, tier, col=rgb(178, 196, 104)):
    """Green catkins: loose chains of pale bracts, about as long as a leaf (in autumn, with `col` brown: the hanging
    clusters of seed in their three-lobed bracts)."""
    for _ in range(int(rng.integers(1, 3))):
        chain(cv, rng, node + np.array([rng.normal(0, 0.12 * L), rng.uniform(0, 0.08 * L)]), rng.uniform(0.55, 0.9) * L, 0.075 * L, col * tier)


def maple_extra(cv, rng, node, head, L, tier):
    """The flowers: a small loose bunch of yellow-green, upright among the new leaves."""
    for _ in range(int(rng.integers(5, 9))):
        q = node + np.array([math.sin(head), -math.cos(head)]) * rng.uniform(0.1, 0.3) * L + rng.normal(0, 0.09 * L, 2)
        cv.capsule(node, q, 0.4, 0.4, rgb(150, 160, 70) * tier, rgb(150, 160, 70) * tier, hamp=0.3, rough=0.7, shade=0.0, hbase=0.5)
        cv.capsule(q, q, 1.1, 1.1, rgb(196, 204, 86) * tier, rgb(196, 204, 86), hamp=0.5, rough=0.6, shade=0.0, hbase=0.7)


def birch_extra(cv, rng, node, head, L, tier):
    """A male catkin, hanging the way the twig does."""
    d = np.array([math.sin(head), -math.cos(head)])
    ln, w = rng.uniform(0.7, 1.0) * L, 0.07 * L
    k = max(4, int(ln / (w * 1.5)))
    for i in range(k):
        q = node + d * ln * i / (k - 1)
        cv.capsule(q, q, w, w, rgb(170, 150, 80) * tier * rng.uniform(0.85, 1.1), rgb(170, 150, 80), hamp=0.5, rough=0.7, shade=0.0, hbase=0.7)


# What the painter needs to know of a species: its leaf, how the leaves stand on the shoot ("alt": one at a time, to
# the left and the right in turn, in one plane; "opp": in pairs), how far apart along it (in leaf lengths) and at what
# angle off it, how far a leaf turns from that towards the way the cell hangs (`weep`), the wood's colours, extras.
PAINT = {
    "beech": dict(leaf=beech_leaf, arr="alt", pitch=0.4, off=(0.75, 1.05), weep=0.0, twig=(rgb(84, 76, 68), rgb(112, 100, 84)), shoot=rgb(132, 128, 70),
                  extra=beech_extra, extra_at=0.5, young=0.0),
    "hornbeam": dict(leaf=hornbeam_leaf, arr="alt", pitch=0.36, off=(0.7, 1.0), weep=0.0, twig=(rgb(70, 64, 58), rgb(100, 90, 76)), shoot=rgb(122, 112, 66),
                     extra=hornbeam_extra, extra_at=0.45, young=0.0, fruit=rgb(186, 146, 84)),
    "maple": dict(leaf=maple_leaf, arr="opp", pitch=0.75, off=(0.7, 1.05), weep=0.0, twig=(rgb(92, 78, 62), rgb(120, 104, 80)), shoot=rgb(150, 110, 70),
                  extra=maple_extra, extra_at=0.3, young=0.16),
    "silverbirch": dict(leaf=birch_leaf, arr="alt", pitch=0.72, off=(0.7, 1.1), weep=0.45, twig=(rgb(62, 44, 40), rgb(84, 58, 50)), shoot=rgb(96, 70, 52),
                        extra=birch_extra, extra_at=0.12, young=0.0),
}


def dress(cv, rng, nodes, sp, L, w_tip=1.5, shade_share=0.4, leafy=99, extras=True):
    """Leaves, twigs and extras for a planned spray (bo.plan_spray's nodes: node 0 the foot): the shaded shoots first
    (darker), then the wood, then the lit ones over them."""
    leaves, twigs, later = [], [], []
    side = 1
    for i, nd in enumerate(nodes[1:], 1):
        par = nodes[nd["parent"]]
        a, b = par["p"], nd["p"]
        mid = (a + b) * 0.5 + np.array([-(b - a)[1], (b - a)[0]]) * rng.normal(0, 0.07)
        wa, wb = w_tip * math.sqrt(par["tips"] if nd["parent"] else nodes[0]["tips"]), w_tip * math.sqrt(nd["tips"])
        if nd["parent"]:
            wa = min(wa, wb * 1.5)
        twigs.append((a, mid, wa, (wa + wb) * 0.5, False))
        twigs.append((mid, b, (wa + wb) * 0.5, wb, not nd["kids"]))
        head = math.atan2((b - a)[0], -(b - a)[1])
        tier = rng.uniform(0.64, 0.76) if rng.random() < shade_share else rng.uniform(0.9, 1.06)
        young = rng.uniform(0.4, 0.8) if tier > 0.85 and rng.random() < sp["young"] else 0.0
        ln = float(np.linalg.norm(b - a))
        tip = not nd["kids"]

        def add(foot, ang, size, z=0.0):
            ang = (1 - sp["weep"]) * ang + sp["weep"] * 0.3 * math.sin(ang)  # (a hanging leaf: turned towards the way the cell hangs)
            leaves.append((tier + z + rng.uniform(0, 0.05), foot, ang, L * size * rng.uniform(0.85, 1.12), tier * rng.uniform(0.92, 1.06), young))
        if nd["tips"] <= leafy:
            n = max(1, int(round(ln / (sp["pitch"] * L))))
            for k in range(n):
                f = (k + rng.uniform(0.35, 0.65)) / n
                foot = a + (b - a) * f + rng.normal(0, 0.02 * L, 2)
                if sp["arr"] == "alt":
                    side = -side
                    add(foot, head + side * rng.uniform(*sp["off"]), 0.86 + 0.14 * f)
                else:
                    for sg in (-1, 1):
                        add(foot, head + sg * rng.uniform(*sp["off"]), 0.8 + 0.15 * f)
        if tip:  # the shoot's end: the youngest leaves, the last one heading on
            if sp["arr"] == "alt":
                add(b, head + rng.normal(0, 0.2), 1.0, 0.06)
                add(b - (b - a) * 0.12, head - side * rng.uniform(0.5, 0.8), 0.9, 0.03)
            else:
                for sg in (-1, 1):
                    add(b, head + sg * rng.uniform(0.35, 0.7), 1.0, 0.06)
                    add(b, head + sg * rng.uniform(1.2, 1.7), 0.85, 0.0)
        if extras and rng.random() < sp["extra_at"] and (tip or nd["tips"] <= 2):
            later.append((b if tip else a, head, tier))
    leaves.sort(key=lambda t: t[0])
    cut = next((i for i, t in enumerate(leaves) if t[0] > 0.82), len(leaves))

    au = sp.get("au")  # (autumn: build_oak.Autumn, see build_textures)

    def draw(items):
        for z, foot, ang, size, tier, young in items:
            if au:
                sp["leaf"](cv, rng, foot, ang, size, tier, young, 0.0 if tier < 0.82 else 1.0, au=au)
            else:
                sp["leaf"](cv, rng, foot, ang, size, tier, young, 0.0 if tier < 0.82 else 1.0)
    draw(leaves[:cut])
    for a, b, wa, wb, green in twigs:
        ca, cb = sp["twig"][0] * rng.uniform(0.9, 1.1), sp["twig"][1]
        if green and not au:  # (by autumn the year's shoot is wood)
            cb = sp["shoot"]
        cv.capsule(a, b, max(wa, 1.1) * 0.5, max(wb, 1.0) * 0.5, ca, cb, hamp=1.2, rough=0.85, shade=0.25, hbase=0.5)
    for node, head, tier in later:
        if au and "fruit" in sp:
            sp["extra"](cv, rng, node, head, L, tier, col=sp["fruit"])
        else:  # (no bud scales, flowers or catkins in autumn: drawn on nothing, for the random numbers' sake)
            sp["extra"](bo.Ghost(cv) if au else cv, rng, node, head, L, tier)
    draw(leaves[cut:])


def paint_spray(cv, rng, rect, sp, L, sep, w_tip=1.5, lump=0.3, nholes=4, shade_share=0.4, leafy=99):
    """A spray on forking twigs (bo.plan_spray: shoot tips scattered in a lumpy outline and joined back to the foot)."""
    dress(cv, rng, bo.plan_spray(rng, rect, L, sep, lump, nholes), sp, L, w_tip, shade_share, leafy)


def _count(nodes):
    for nd in nodes:
        nd["tips"] = 0
    for i in range(len(nodes) - 1, 0, -1):
        if not nodes[i]["kids"]:
            nodes[i]["tips"] = 1
        nodes[nodes[i]["parent"]]["tips"] += nodes[i]["tips"]
    return nodes


def plan_shoot(rng, rect, nseg, side_at=(2,), zig=0.16):
    """One shoot seen close, for the tip cells: a main axis from the foot that zigzags a little from node to node,
    and a side shoot or two."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 2.0])
    nodes = [dict(p=foot, parent=-1, kids=[])]
    a, step, cur = rng.normal(0, 0.1), h * 0.66 / nseg, 0
    for k in range(nseg):
        a += (1 if k % 2 else -1) * zig + rng.normal(0, 0.05)
        nodes.append(dict(p=nodes[cur]["p"] + step * np.array([math.sin(a), -math.cos(a)]), parent=cur, kids=[]))
        nodes[cur]["kids"].append(len(nodes) - 1)
        cur = len(nodes) - 1
        if k + 1 in side_at:
            sa, c2 = a + (1 if rng.random() < 0.5 else -1) * rng.uniform(0.7, 0.95), cur
            for _ in range(2):
                q = nodes[c2]["p"] + step * 0.9 * np.array([math.sin(sa), -math.cos(sa)])
                if not (rect[0] + 0.14 * w < q[0] < rect[2] - 0.14 * w):
                    break
                nodes.append(dict(p=q, parent=c2, kids=[]))
                nodes[c2]["kids"].append(len(nodes) - 1)
                c2 = len(nodes) - 1
                sa *= 0.8
    return _count(nodes)


def plan_weep(rng, rect, L, n, fan=1.0, step=1.0, fork=0.12):
    """A silver birch's hanging twigs: n thin streamers from the foot that fan a little and then all run the same
    way (up the cell, which is down the card as it hangs), to different lengths, a side twig here and there."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 2.0])
    nodes = [dict(p=foot, parent=-1, kids=[])]
    m = L * 0.75

    def run(start, a, reach, depth):
        cur = start
        while True:
            a = a * 0.72 + rng.normal(0, 0.1)
            q = nodes[cur]["p"] + step * L * np.array([math.sin(a), -math.cos(a)])
            if not (rect[0] + m < q[0] < rect[2] - m and rect[1] + m < q[1]) or rect[3] - q[1] > reach:
                return
            nodes.append(dict(p=q, parent=cur, kids=[]))
            nodes[cur]["kids"].append(len(nodes) - 1)
            cur = len(nodes) - 1
            if depth < 2 and rng.random() < fork:
                run(cur, a + (1 if rng.random() < 0.5 else -1) * rng.uniform(0.5, 0.9), reach * rng.uniform(0.6, 0.95), depth + 1)
    for k in range(n):
        a0 = ((k + rng.uniform(0.2, 0.8)) / n - 0.5) * 2 * fan * math.atan2(w * 0.5, h * 0.35)
        run(0, a0 / 0.72, h * rng.uniform(0.5, 1.0) ** 0.7, 0)
    return _count(nodes)


# Autumn (the atlases "beechau", "hornbeamau", "mapleau", "silverbirchau": build_oak.Autumn, which paints the spring
# atlas again with every leaf where it was, turned in colour, some of them fallen). From photographs of October and
# November (not shipped; CREDITS.md):
#   beech       through yellow to orange and a rich copper, last a dull brown; often green yet low and within
#   hornbeam    a clear yellow, the green going last along the veins, then yellow-brown; the seed hangs in brown clusters
#   maple       butter yellow, with dark specks, at last a dull gold
#   silverbirch bright yellow to gold, and the first to thin: the white stem and the dark twigs show through
AU = {
    "beech": dict(seed=7491, fall=0.1, edge=0.45, rim=0.3, spots=0.1, patch=0.18,
                  ramp=[(0.0, rgb(78, 122, 40)), (0.22, rgb(140, 164, 46)), (0.42, rgb(226, 190, 54)), (0.62, rgb(228, 146, 38)), (0.82, rgb(196, 98, 34)),
                        (1.0, rgb(150, 82, 40))]),
    "hornbeam": dict(seed=7592, fall=0.1, edge=0.4, rim=0.35, spots=0.12, brown=(176, 124, 52),
                     ramp=[(0.0, rgb(80, 136, 50)), (0.25, rgb(140, 176, 56)), (0.5, rgb(228, 210, 60)), (0.8, rgb(234, 190, 54)), (1.0, rgb(198, 146, 52))]),
    "maple": dict(seed=7693, fall=0.13, edge=0.35, rim=0.25, spots=0.4, brown=(180, 132, 56),
                  ramp=[(0.0, rgb(84, 136, 46)), (0.28, rgb(160, 186, 54)), (0.52, rgb(238, 216, 62)), (0.8, rgb(246, 208, 56)), (1.0, rgb(216, 170, 58))]),
    "silverbirch": dict(seed=7794, fall=0.25, edge=0.3, rim=0.3, spots=0.2, brown=(170, 112, 44),
                        ramp=[(0.0, rgb(104, 146, 52)), (0.25, rgb(170, 184, 60)), (0.5, rgb(238, 208, 54)), (0.8, rgb(242, 182, 40)), (1.0, rgb(206, 140, 42))]),
}


def build_textures(name, season=""):
    sp = PAINT[name]
    rng = np.random.default_rng({"beech": 7411, "hornbeam": 7522, "maple": 7633, "silverbirch": 7744}[name])
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    BARKS[name](cv, rng)
    tone = lambda kind, i: None
    if season:
        au = bo.Autumn(**AU[name])
        sp = dict(sp, au=au)
        tone = lambda kind, i: au.tone(bo.CELL_TONES[kind][i])  # (the cells of a kind at different stages of turning)
    if name == "silverbirch":
        # Every cell a hanging spray (the foot at the bottom centre, the twigs running up the cell): the cards hang by
        # their feet, or follow the twigs, which hang themselves.
        for i, rect in enumerate(BOUGHS):
            tone("boughs", i)
            dress(cv, rng, plan_weep(rng, rect, 21.0, 11, fan=1.0), sp, 21.0, w_tip=0.9, shade_share=0.35)
        for i, rect in enumerate(SPRAYS):
            tone("sprays", i)
            dress(cv, rng, plan_weep(rng, rect, 25.0, 6, fan=0.95), sp, 25.0, w_tip=1.0, shade_share=0.3)
        for i, rect in enumerate(TIPS):
            tone("tips", i)
            dress(cv, rng, plan_weep(rng, rect, 38.0, 3, fan=0.6, fork=0.3), sp, 38.0, w_tip=1.5, shade_share=0.2)
        tone("canopy", 0)
        dress(cv, rng, plan_weep(rng, CANOPY, 11.5, 13, fan=1.05, fork=0.2), sp, 11.5, w_tip=0.55, shade_share=0.4, extras=False)
    else:
        # (leaf length in pixels, least distance between shoot tips) as the oak's cells, in proportion to the leaf
        k = {"beech": 0.86, "hornbeam": 0.84, "maple": 1.22}[name]
        sep = {"beech": 0.8, "hornbeam": 0.78, "maple": 0.8}[name]
        shade = 0.28 if name == "beech" else 0.4  # (a beech's thin leaves let the sun through: few look shaded)
        for i, rect in enumerate(BOUGHS):
            tone("boughs", i)
            paint_spray(cv, rng, rect, sp, 33.0 * k, 33.0 * k * sep, w_tip=1.2, lump=0.3, shade_share=shade)
        for i, rect in enumerate(SPRAYS):
            tone("sprays", i)
            paint_spray(cv, rng, rect, sp, 42.0 * k, 42.0 * k * sep, w_tip=1.5, lump=0.26, nholes=1, shade_share=shade)
        for i, rect in enumerate(TIPS):
            tone("tips", i)
            L = (rect[3] - rect[1]) * (0.23 if name == "maple" else 0.25)
            dress(cv, rng, plan_shoot(rng, rect, 3 if name == "maple" else 5, side_at=(1,) if name == "maple" else (2,)), sp, L, w_tip=2.2, shade_share=0.2)
        tone("canopy", 0)
        paint_spray(cv, rng, CANOPY, sp, 17.0 * k, 17.0 * k * sep * 0.95, w_tip=0.7, lump=0.34, shade_share=0.45)
    finish_cards(cv, name + season, 1.1)


# ----------------------------------------------------------------------------------------------
# painting: the barks
# ----------------------------------------------------------------------------------------------
def _strip(cv, rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def _grey(cv, rect, k):
    """Take k of the colour out of a strip (a scan's own tint), keeping its light and dark."""
    sub = _strip(cv, rect)
    c = cv.rgb[sub]
    cv.rgb[sub] = _mix(c, c.mean(-1, keepdims=True) * np.ones(3, np.float32), k)


def bark_beech(cv, rng):
    # As the Spring and Autumn woods' beech (smooth silver-grey, faint bands, greenish where algae grows), then the
    # scan of a smooth grey bark with pale lichen blotches laid over it, with most of its brown taken out.
    paint_bark(cv, rng, BARK, rgb(100, 102, 98), rgb(138, 140, 134), rgb(168, 170, 162), 4.0, 0, 0.12, warm=rgb(150, 164, 132))
    bu.scan_bark(cv, BARK, "chinese_hackberry_bark", VPER, 2 * math.pi * 0.36, relief=0.4)
    _grey(cv, BARK, 0.7)
    sub = _strip(cv, BARK)
    cv.rgb[sub] = np.clip(_mix(cv.rgb[sub], rgb(140, 143, 134) * np.ones(3, np.float32), 0.25), 0, 1)  # (the scan is contrasty for a beech)
    cv.rough[sub] = np.clip(cv.rough[sub], 0.62, 0.9)


def bark_hornbeam(cv, rng):
    # Painted: smooth grey, in long sinuous pale and dark streaks (the Spring woods' recipe), over the flutes of the
    # bole: three broad ribs and a lesser five round the strip, light on their crests and dark between, which the
    # trunk's own flutes (WoodTree.bark) follow.
    paint_bark(cv, rng, BARK, rgb(96, 98, 94), rgb(124, 126, 120), rgb(160, 162, 154), 15.0, 0, 0.1, warm=rgb(140, 150, 122))
    sub = _strip(cv, BARK)
    h, w = cv.a[sub].shape
    u = (np.arange(w) + 0.5)[None, :] / w
    v = (np.arange(h) + 0.5)[:, None] / h
    rib = flute_shape(2 * np.pi * (u + 0.035 * np.sin(2 * np.pi * v) + 0.02 * np.sin(2 * np.pi * (3 * v + 0.3))))
    cv.rgb[sub] = np.clip(cv.rgb[sub] * (1 + 0.16 * rib)[..., None], 0, 1)
    cv.hgt[sub] = cv.hgt[sub] * 0.5 + 2.2 * rib


def flute_shape(th):
    """The hornbeam's fluted bole: its radius round the trunk, about -1..1 (th in radians, once round)."""
    return 0.62 * np.cos(3 * th) + 0.38 * np.cos(5 * th + 1.3)


def bark_maple(cv, rng):
    # As the Spring woods' field maple (grey-brown), then a scan of pale, corky, finely fissured bark laid over it,
    # with its moss greyed.
    paint_bark(cv, rng, BARK, rgb(70, 58, 46), rgb(126, 108, 88), rgb(164, 148, 124), 7.0, 0, 0.45, warm=rgb(150, 122, 92), plates=0.2)
    bu.scan_bark(cv, BARK, "tree_bark_03", VPER, 2 * math.pi * 0.36)
    _grey(cv, BARK, 0.45)


def bark_birch(cv, rng):
    """Painted. The white: chalk white to cream in faint level bands (the papery sheets), fine dark lenticels in
    level dashes, here and there a black scar under where a branch was (a wide, shallow arrowhead) and a black
    diamond where the bark has split. The foot: black and deeply cracked into rugged blocks, breaking up into the
    white as it goes up. The thin wood: dark purple-brown, fading into the white."""
    x0, x1 = BARK[0] * SS, BARK[2] * SS
    w, h = x1 - x0, SIZE * SS
    u = (np.arange(w) + 0.5)[None, :] / w                       # once round the trunk
    py = (np.arange(h) + 0.5)[:, None] / SS                     # image row (pixels of the atlas)
    band = bp.fbm(rng, h, w, 1.6, 2, sx=0.15, sy=5.0)           # level bands
    fine = bp.fbm(rng, h, w, 1.0, 24, sx=0.3, sy=3.0)
    blotch = bp.fbm(rng, h, w, 2.2, 1)
    crack = bp.fbm(rng, h, w, 1.5, 3, sx=4.0, sy=1.0)           # upright fissures
    white = _mix(rgb(226, 222, 212), rgb(204, 196, 180), 0.5)[None, None, :] * (1 + 0.06 * band + 0.025 * fine)[..., None]
    white = white + (rgb(222, 198, 176) - white) * (smoothstep(0.6, 1.8, blotch) * 0.45)[..., None]  # (a pink-buff flush here and there)
    col = np.clip(white, 0, 1).astype(np.float32)
    hgt = (0.25 * band + 0.1 * fine).astype(np.float32)
    rough = np.full((h, w), 0.5, np.float32) + 0.05 * fine
    black = rgb(34, 32, 30)

    def mark(m, c=black, depth=-1.2, r=0.9):
        nonlocal col, hgt, rough
        m = np.clip(m, 0, 1)
        col = col * (1 - m[..., None]) + (c * (1 + 0.12 * fine)[..., None]) * m[..., None]
        hgt = hgt * (1 - m) + depth * m
        rough = rough * (1 - m) + r * m

    def du(c):  # distance round the trunk from u = c, in strip widths (wraps)
        return np.abs((u - c + 0.5) % 1.0 - 0.5)
    # lenticels: level dashes
    yw0, yw1 = BIRCH_WHITE[1], BIRCH_FOOT[3]
    for _ in range(230):
        c, y = rng.random(), rng.uniform(yw0 - 30, yw1)
        ln, th = rng.uniform(0.03, 0.14), rng.uniform(0.7, 1.6)
        m = np.clip(1.2 - np.maximum(du(c) / ln, np.abs(py - y) / th), 0, 1) * rng.uniform(0.35, 0.8)
        mark(m, rgb(96, 84, 72), -0.4, 0.75)
    # branch scars (arrowheads) and split diamonds
    for k in range(9):
        c, y = rng.random(), yw0 + (k + rng.uniform(0.1, 0.9)) / 9 * (BIRCH_FOOT[1] - yw0)
        wd, ht = rng.uniform(0.12, 0.26), rng.uniform(9, 22)
        if k % 3 == 0:  # a diamond
            m = 1.15 - (du(c) / (wd * 0.5) + np.abs(py - y) / ht)
        else:           # an arrowhead, its wings down
            m = 1.1 - np.abs((py - y) - 60 * du(c) ** 1.0 * (ht / 16)) / (ht * 0.32) - du(c) / wd
        mark(smoothstep(0.0, 0.35, m + 0.25 * crack))
    # the foot of the trunk: more and more black down the strip
    f = np.clip((py - BIRCH_FOOT[1]) / (BIRCH_FOOT[3] - BIRCH_FOOT[1]), 0, 1)
    blocks = bp.fbm(rng, h, w, 1.7, 2, sx=3.0, sy=1.0)
    mark(smoothstep(0.0, 0.5, blocks * 0.8 + 0.35 * crack - 2.1 + 3.9 * f ** 0.8) * (f > 0), black, -1.6, 0.95)
    ridge = smoothstep(0.2, 1.2, crack) * smoothstep(0.25, 0.8, f)  # grey crests on the black blocks
    col = col + (rgb(96, 92, 86) - col) * (ridge * 0.6 * (col.mean(-1) < 0.3))[..., None]
    hgt = hgt + 1.2 * ridge
    # the thin wood, and the white fading into it
    t = 1 - smoothstep(BIRCH_TWIG[3] - 16, BIRCH_FADE[3] - 6, py)
    mark(np.clip(t + 0.25 * t * (1 - t) * 4 * crack, 0, 1) * np.ones((1, w), np.float32), rgb(80, 54, 46), 0.0, 0.7)
    sub = np.s_[:, x0:x1]
    cv.rgb[sub], cv.a[sub], cv.hgt[sub], cv.rough[sub] = np.clip(col, 0, 1), 1.0, hgt, np.clip(rough, 0.3, 1.0)


BARKS = {"beech": bark_beech, "hornbeam": bark_hornbeam, "maple": bark_maple, "silverbirch": bark_birch}


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def tube_fluted(mb, pts, radii, sides, rect, vper, amp, twist=0.0, v0=0.0, vs=None, e1=None, a0=0.0):
    """build_utah.tube() for a fluted bole: the radius swells and sinks round the trunk by flute_shape() (the same
    ribs as the bark strip's, which wraps once round), most at the ground and less with height (amp(s)).
    `vs`, `e1`, `a0` and the return value as tube()'s."""
    pts = [np.array(p, float) for p in pts]
    n = len(pts)
    s, rings = v0, []
    x0, y0, x1, y1 = rect[0] + 1.0, rect[1] + 2.0, rect[2] - 1.0, rect[3] - 2.0
    th = 2 * np.pi * np.arange(sides) / sides
    for i in range(n):
        t = unit(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)])
        if i:
            s += float(np.linalg.norm(pts[i] - pts[i - 1]))
        if e1 is None or abs(np.dot(e1, t)) > 0.95:
            h = np.array([1.0, 0, 0]) if abs(t[0]) < 0.8 else np.array([0, 0, 1.0])
            e1 = unit(h - t * np.dot(h, t))
        e1 = unit(e1 - t * np.dot(e1, t))
        e2 = np.cross(t, e1)
        m = (s / vper if vs is None else vs[i]) % 2.0
        v = (y1 - (y1 - y0) * (m if m <= 1 else 2 - m)) / SIZE
        a_ = amp(s - v0)
        f = 1 + a_ * flute_shape(th)
        df = a_ * (flute_shape(th + 1e-3) - flute_shape(th - 1e-3)) / 2e-3
        ids, nr = [], []
        turn = twist * s if vs is None else a0 + twist * (s - v0)
        for j in range(sides):
            a = th[j] + turn
            d = e1 * math.cos(a) + e2 * math.sin(a)
            tang = -e1 * math.sin(a) + e2 * math.cos(a)
            p = pts[i] + d * radii[i] * f[j]
            if i == 0 and pts[0][1] < 0.5:  # (a bole's foot on the ground; a limb's first ring stays where it is)
                p[1] = 0.0
            ids.append(mb.vert(p))
            nr.append(unit(d * f[j] - tang * df[j]))
        rings.append((ids, nr, v))
    for (ia, na, va), (ib, nb, vb) in zip(rings, rings[1:]):
        for j in range(sides):
            k = (j + 1) % sides
            ua, ub = (x0 + (x1 - x0) * j / sides) / SIZE, (x0 + (x1 - x0) * (j + 1) / sides) / SIZE
            mb.tri((ia[j], ia[k], ib[k]), ((ua, va), (ub, va), (ub, vb)), (na[j], na[k], nb[k]))
            mb.tri((ia[j], ib[k], ib[j]), ((ua, va), (ub, vb), (ua, vb)), (na[j], nb[k], nb[j]))
    return e1, turn


def _cut(pts, rad, at):
    """Split a polyline (with radii) `at` metres along it: two polylines sharing the point there."""
    s = 0.0
    for i in range(1, len(pts)):
        d = float(np.linalg.norm(pts[i] - pts[i - 1]))
        if s + d > at + 1e-6:
            a = (at - s) / d
            if a < 0.02:
                return (pts[:i], rad[:i]), (pts[i - 1:], rad[i - 1:])
            p, r = _mix(pts[i - 1], pts[i], a), _mix(rad[i - 1], rad[i], a)
            return (pts[:i] + [p], rad[:i] + [r]), ([p] + pts[i:], [r] + rad[i:])
        s += d
    return (pts, rad), None


class WoodTree(bo.Oak):
    """build_oak's mesh builder with a species' kit, and what these species need besides: a tree of several stems
    from one stool (P["stems"]), the hornbeam's fluted bole (P["flute"]), the silver birch's bark in its parts."""

    def skeleton(self, P):
        if not P.get("stems"):
            return bo.grow(P)
        out = []
        for S in P["stems"]:  # each a tree of its own, a little out from the middle and leaning away from it
            Q = dict(P)
            del Q["stems"]
            Q.update({k: v for k, v in S.items() if k != "at"})
            Q["lean"] = (S["lean"], math.atan2(S["at"][1], S["at"][0]) + math.pi)  # (grow() leans a trunk towards azimuth + 180 degrees)
            sk, off, o = bo.grow(Q), len(out), np.array([S["at"][0], 0.0, S["at"][1]])
            for b in sk:
                b["secs"] = [(p + o, R, r) for p, R, r in b["secs"]]
                b["leaves"] = [(p + o, R, e) for p, R, e in b["leaves"]]
                b["parent"] = b["parent"] + off if b["parent"] >= 0 else -1
                b["kids"] = [k + off for k in b["kids"]]
            out += sk
        return out

    def bark(self, b, pts, rad, sides, vper, v0, vs=None, e1=None, a0=0.0):
        P, K, lv = self.P, self.K, b["level"]
        pts = [np.asarray(p, float) for p in pts]
        if K["atlas"].startswith("silverbirch"):
            if lv == 0:  # the foot of the trunk from its own part of the strip, laid once; the white above it
                low, high = _cut(pts, rad, BIRCH_VFOOT)
                bu.tube(self.mb, low[0], low[1], sides, BIRCH_FOOT, BIRCH_VFOOT + 1e-3, twist=0.0, ground=True, v0=0.0)
                if high:
                    bu.tube(self.mb, high[0], high[1], sides, BIRCH_WHITE, vper, v0=0.0)
                return
            # a limb: white while it is stout, then fading into the dark of the thin wood
            n = next((i for i, r in enumerate(rad) if r < BIRCH_THIN), len(rad))
            if n >= 2:
                bu.tube(self.mb, pts[:n], rad[:n], sides, BIRCH_WHITE, vper, v0=v0)
            if n < len(rad):
                rest_p, rest_r = pts[max(n - 1, 0):], rad[max(n - 1, 0):]
                ln = sum(float(np.linalg.norm(q - p)) for p, q in zip(rest_p, rest_p[1:]))
                skip = 0.0 if n >= 2 else min(0.75, (BIRCH_THIN - rad[0]) / BIRCH_THIN * 1.5)  # (a thin limb is dark from its foot)
                bu.tube(self.mb, rest_p, rest_r, sides, BIRCH_FADE, ln / (1 - skip) + 1e-3, v0=ln * skip / (1 - skip))
            return
        if lv == 0 and P.get("flute") and self.lod == "full":
            return tube_fluted(self.mb, pts, rad, sides, K["bark"], vper, lambda s: P["flute"] * (0.4 + 0.6 * math.exp(-max(s, 0.0) / 2.5)),
                               v0=v0, vs=vs, e1=e1, a0=a0)
        return super().bark(b, pts, rad, sides, vper, v0, vs=vs, e1=e1, a0=a0)


# One habit: build_oak's BASE (EZ-Tree's `branch` options in metres and degrees, with our additions) updated.
def habit(**kw):
    P = dict(bo.BASE)
    P.update(kw)
    return P


# EZ-Tree's presets, for comparison (its units: x 0.24 for metres, bo.EZ_UNIT; lists are levels 0-3; force strength
# > 0 turns a branch towards the force's direction, up in every preset, by strength / radius a section):
#   ash_small     levels 2  length 23.9/18/5.6     radius 0.81/.56/.76    angle 48/75      children 10/3     start .53/.33
#                 taper .7  gnarl .11/.09/.05      twist .3/-.07          force -0.02      leaves 30 a twig, size 2.05, angle 55, start 0
#   ash_medium    levels 3  length 43.5/27.1/9.5/4.6  radius 2/.63/.76/.7  angle 48/75/60   children 7/4/3    start .23/.33/0
#                 taper .7  gnarl .03/.25/.2/.09   twist .09/-.07         force -0.06      leaves 16, size 2.67, angle 55, start 0
#   ash_large     levels 3  length 45/29.4/15.3/4.6   radius 3.03/.53/.79/1.11  angle 39/39/51  children 10/4/3  start .32/.34/0
#                 taper .7/.62/.76/0  gnarl -.05/.2/.16/.05  twist .09/-.07  force -0.011   leaves 10, size 4.62, angle 30, start .01
#   aspen_medium  levels 2  length 50/6.1/11.2     radius .72/.41/.7      angle 75/32      children 10/3     start .59/.35
#                 taper .37/.13/.7  gnarl .05/.12/.12  twist 0            force +0.0148    leaves 11, size 2.5, angle 30, start .12
#   aspen_large   levels 2  length 69.6/18.6/11.2  radius 1.11/.58/.7     angle 47/63      children 10/6     start .62/.05
#                 taper .7/.13/.7   gnarl .05/-.03/.12  twist 0           force +0.0217    leaves 20, size 3.48, angle 36, start .15
# Here a habit's force is force.strength x fscale[level], > 0 towards the sky (so build_oak's BASE strength of -0.004
# with a negative fscale lifts a branch, and a positive one lets it sink).

# ---- common beech: from ash_large (the tallest ash: a long trunk, ten limbs at a steep 39 degrees, three levels).
# Changed: seven limbs, starting half way up, not a third (in a wood a beech's bole is clear for a long way), that
# lift (an ash's sink: its force is negative; a beech's ascend steeply and fan out), the lowest leaving at 50 degrees
# and the top ones at 22; the trunk much less stout (ash_large's 3.03 is 0.73 m: a beech of this height is 0.45 m)
# and hardly kinked, the limbs straighter (gnarl .2 -> .1: beech wood is smooth and sinuous, not crooked); the
# branches (level 2) leave nearly level, at 66 degrees not 39, and the twigs are not lifted, so that the sprays lie
# in tiers; the sprays themselves are laid nearly level (flat, card_lift) and few hang. Lengths 15.5/6/2.9/1.5 m
# against ash_large's 10.8/7.1/3.7/1.1 m: a longer bole under a narrower crown.
BEECH = dict(levels=3, length=[15.5, 6.0, 2.9, 1.5], radius=[0.45, 0.6, 0.6, 0.55], sections=[8, 6, 3, 1], segments=[8, 5, 3, 3],
             children=[7, 4, 3], angle=[0, 39, 66, 55], start=[0, 0.52, 0.3, 0.1], taper=[0.6, 0.62, 0.7, 0.8],
             gnarl=[0.03, 0.1, 0.14, 0.1], twist=[0.09, -0.07, 0.0, 0.0], limb_ang=(50, 22), limb_len=(1.1, 0.75),
             fscale=[-1.0, -6.0, 0.0, 1.5], up_bias=[0, 0.0, 0.0, 0.0], flare=0.5, vary=0.16,
             leaves=dict(count=6, start=0.3, angle=55, size=(1.5, 2.0), tips=0.08, boughs=0.45, bent=0.1), flat=0.92, hang=0.1, card_lift=(0.26, 0.3))
# ---- hornbeam: from ash_medium (seven limbs from low on the trunk: start .23; crooked: gnarl .25/.2; four
# branches to a limb, three twigs to a branch: all kept). Changed: a shorter, less stout bole (ash_medium's trunk of
# 43.5 is 10.5 m and its radius of 2 is 0.48 m: here 8.2 m and 0.42 m, the limbs from 3.9 m, start .47, since none
# may leave below 3.5 m) that is fluted (ours: `flute`); the limbs leave at 56 degrees below and 20 at the top (ash's
# 48 throughout) and lift (its force is turned upward), close together, to make the dense rounded dome; shorter
# limbs, branches and twigs (4.6/2.1/1.2 m against 6.5/2.3/1.1 m) for the density; more twist (.09 -> .2: the
# bole's spiral ribs).
HORNBEAM = dict(levels=3, length=[8.2, 4.6, 2.1, 1.2], radius=[0.42, 0.66, 0.6, 0.55], sections=[6, 7, 3, 1], segments=[12, 5, 3, 3],
                children=[7, 4, 3], angle=[0, 48, 58, 50], start=[0, 0.47, 0.3, 0.1], taper=[0.35, 0.66, 0.7, 0.8],
                gnarl=[0.05, 0.2, 0.2, 0.12], twist=[0.2, -0.07, 0.0, 0.0], limb_ang=(56, 20), limb_len=(0.82, 0.9),
                fscale=[-1.0, -5.0, -1.0, 1.0], up_bias=[0, 0.0, 0.35, 0.2], flare=0.55, vary=0.14, flute=0.13,
                leaves=dict(count=6, start=0.35, angle=50, size=(1.4, 1.9), tips=0.08, boughs=0.45), flat=0.6, hang=0.3)
# ---- field maple: from ash_small, nearly as it stands (two branch levels; a trunk of 23.9 = 5.8 m with ten limbs
# of 18 = 4.3 m at 48 degrees from half way up, three twigs to a limb, which makes a small round tree of 11-12 m).
# Changed: the trunk a little longer (6.6 m) and stouter (.81 = 0.2 m -> 0.29 m: corky old stems), the limbs from
# .55 of it, not .53 (none below 3.5 m), shorter (3.3 m) and four twigs to each; the lowest leave nearly level (84
# degrees) and the top ones at 30, for the round head; crooked (limb gnarl .09 -> .22: an understorey tree); the
# limbs lift a little instead of sinking, the twigs spread; 13 "leaves" to a twig, not 30 (a card here is a spray).
MAPLE = dict(levels=2, length=[6.6, 3.3, 1.5, 1.0], radius=[0.29, 0.6, 0.6, 0.55], sections=[6, 6, 3, 1], segments=[7, 4, 3, 3],
             children=[10, 4, 3], angle=[0, 48, 66, 60], start=[0, 0.55, 0.25, 0.1], taper=[0.5, 0.66, 0.75, 0.8],
             gnarl=[0.07, 0.22, 0.2, 0.1], twist=[0.3, -0.07, 0.0, 0.0], limb_ang=(84, 30), limb_len=(1.0, 0.8),
             fscale=[-1.0, -2.0, 0.5, 1.0], up_bias=[0, 0.0, 0.25, 0.0], flare=0.4, vary=0.18,
             leaves=dict(count=13, start=0.1, angle=55, size=(1.1, 1.5), tips=0.1, boughs=0.42), flat=0.6, hang=0.3, mid_card=1.4, far_card=2.0)
# ---- silver birch: from aspen_medium (two branch levels; a long slender trunk of 50 = 12 m and .72 = 0.17 m that
# hardly tapers (.37), ten short limbs of 6.1 = 1.5 m, and twigs of 11.2 = 2.7 m, longer than the limbs that carry
# them). Changed: thirteen limbs, starting lower (.59 -> .36: a birch in the open is in leaf from 4-5 m), longer
# below (4 m) than at the top (1.5 m), which makes the narrow pointed crown; they leave the trunk steeply (aspen's
# 75 degrees -> 52 below, 22 above) and keep rising; five twigs to a limb (3), shorter (1.7 m); and the force, which
# lifts all of an aspen's branches (+0.0148), is turned to pull the thin twigs downward (EZ-Tree divides it by the
# radius, so the thinner the wood the more it bends), so that they hang: Betula pendula. Half the cards hang
# too. Small cards and thin cells: a light, open crown that the sky shows through. For the far twin, a card to
# every second twig (far_every).
BIRCH = dict(levels=2, length=[13.0, 3.3, 1.7, 1.0], radius=[0.17, 0.5, 0.55, 0.55], sections=[9, 6, 4, 1], segments=[7, 4, 3, 3],
             children=[13, 5, 3], angle=[0, 45, 55, 40], start=[0, 0.36, 0.3, 0.1], taper=[0.5, 0.75, 0.8, 0.8],
             gnarl=[0.035, 0.12, 0.12, 0.05], twist=[0.0, 0.0, 0.0, 0.0], limb_ang=(52, 22), limb_len=(1.25, 0.45),
             force=dict(direction=(0.0, 1.0, 0.0), strength=0.0148), fscale=[0.3, 0.25, -1.1, 0.0], up_bias=[0, 0.0, 0.0, 0.0],
             flare=0.3, vary=0.2, leader=1.0,
             leaves=dict(count=8, start=0.15, angle=40, size=(1.1, 1.55), tips=0.12, boughs=0.3, bent=0.0), flat=0.4, hang=0.5, mid_hang=0.5,
             mid_card=0.7, far_card=1.3, far_every=2)


def hb(base, **kw):
    P = habit(**base)
    P.update(kw)
    return P


HABITS = {
    # A woodland beech: a tall straight columnar bole, clear to 8 m, the limbs ascending steeply and fanning out.
    "beech_0": hb(BEECH, seed=6101, leader=0.85, leader_tilt=(8, 60)),
    # Forked: the bole divides at 7.5 m into three great stems that rise close together and arch apart (the
    # commonest shape in the references); one lesser limb below the fork.
    "beech_1": hb(BEECH, seed=6212, length=[8.2, 11.5, 2.8, 1.5], sections=[5, 9, 3, 1], taper=[0.14, 0.72, 0.7, 0.8], radius=[0.5, 0.7, 0.56, 0.55],
                  children=[4, 8, 3], start=[0, 0.5, 0.36, 0.1], leader=1.0, leader_tilt=(15, 30),
                  limbs=[(0.8, 62, 200, 0.5, 0.45), (0.94, 24, 150, 0.95, 0.9), (0.97, 27, 275, 0.9, 0.85)],
                  fscale=[-1.0, 1.0, 0.0, 1.5], gnarl=[0.03, 0.12, 0.14, 0.1]),
    # A taller, narrower tree drawn up among others, its bole leaning and sinuous, the crown high and to one side.
    "beech_2": hb(BEECH, seed=6323, length=[17.5, 5.2, 2.7, 1.4], radius=[0.4, 0.6, 0.6, 0.55], start=[0, 0.56, 0.3, 0.1], children=[7, 4, 3],
                  limb_ang=(50, 22), limb_len=(1.15, 0.7), lean=(0.07, 1.2), wide=0.7, gnarl=[0.05, 0.12, 0.14, 0.1], leader=0.8, leader_tilt=(10, 200), vary=0.25),
    # A maiden hornbeam: a short fluted bole, limbs from 3.7 m, a dense rounded dome.
    "hornbeam_0": hb(HORNBEAM, seed=6401, leader=0.95, leader_tilt=(12, 100)),
    # Old coppice: three stems from one stool, leaning apart, a dome between them.
    "hornbeam_1": hb(HORNBEAM, seed=6512, length=[8.0, 4.8, 2.3, 1.4], children=[3, 3, 1], start=[0, 0.5, 0.3, 0.1], flute=0.1, flare=0.35,
                     limb_ang=(58, 26), wide=0.75, taper=[0.4, 0.66, 0.7, 0.8], leaves=dict(count=7, start=0.2, angle=50, size=(1.5, 2.0), tips=0.08, boughs=0.5), sections=[5, 6, 3, 1],
                     stems=[dict(at=(0.3, 0.05), seed=6512, lean=0.16, radius=[0.3, 0.66, 0.6, 0.55]),
                            dict(at=(-0.2, 0.26), seed=6513, lean=0.17, radius=[0.27, 0.66, 0.6, 0.55], length=[7.4, 4.6, 2.3, 1.2]),
                            dict(at=(-0.12, -0.3), seed=6514, lean=0.15, radius=[0.25, 0.66, 0.6, 0.55], length=[8.8, 4.4, 2.2, 1.2])]),
    # A lapsed pollard: a squat, stout, deeply fluted bole to 3.9 m and from its head six stems rising together.
    "hornbeam_2": hb(HORNBEAM, seed=6623, flare=0.4, length=[4.0, 8.5, 2.0, 1.2], radius=[0.56, 0.6, 0.56, 0.55], sections=[4, 8, 3, 1], taper=[0.08, 0.72, 0.7, 0.8],
                     children=[5, 6, 3], start=[0, 0.5, 0.36, 0.1], leader=0.95, leader_tilt=(22, 40), flute=0.17,
                     limbs=[(0.9, 34, 130, 0.9, 0.62), (0.95, 28, 215, 1.0, 0.7), (0.92, 38, 300, 0.85, 0.6), (0.98, 24, 0, 0.95, 0.66), (0.89, 50, 80, 0.7, 0.5)],
                     fscale=[-1.0, -2.5, -1.0, 1.0]),
    # A field maple with one short bole and a dense round head.
    "maple_0": hb(MAPLE, seed=6701, leader=0.9, leader_tilt=(12, 30)),
    # Twin-stemmed from the ground, the two heads making one crown.
    "maple_1": hb(MAPLE, seed=6812, children=[5, 3, 3], start=[0, 0.68, 0.25, 0.1], wide=0.7, flare=0.3,
                  stems=[dict(at=(0.2, 0.0), seed=6812, lean=0.09, radius=[0.2, 0.6, 0.6, 0.55]),
                         dict(at=(-0.2, 0.05), seed=6813, lean=0.12, radius=[0.17, 0.6, 0.6, 0.55], length=[5.6, 3.2, 1.5, 1.0])]),
    # A taller understorey tree drawn towards the light: the bole leaning, forked at 4.5 m, the crown to one side.
    "maple_2": hb(MAPLE, seed=6923, length=[4.8, 6.0, 1.6, 1.0], sections=[5, 8, 3, 1], radius=[0.26, 0.7, 0.6, 0.55], taper=[0.15, 0.7, 0.75, 0.8],
                  children=[3, 7, 3], start=[0, 0.5, 0.3, 0.1], lean=(0.1, 0.6), leader=1.0, leader_tilt=(20, 20),
                  limbs=[(0.8, 70, 250, 0.5, 0.5), (0.95, 34, 170, 0.9, 0.85), (0.9, 56, 320, 0.6, 0.55)], fscale=[-1.0, 2.0, 0.5, 1.0],
                  leaves=dict(count=14, start=0.1, angle=55, size=(1.1, 1.5), tips=0.1, boughs=0.42)),
    # A silver birch: one slender straight trunk through a narrow, open crown, the twigs hanging.
    "silverbirch_0": hb(BIRCH, seed=7001),
    # Twin-stemmed from the ground (as birches often are), the two slender stems leaning apart, one crown between them.
    "silverbirch_1": hb(BIRCH, seed=7112, children=[8, 4, 3], wide=0.75, flare=0.25,
                        stems=[dict(at=(0.14, 0.0), seed=7112, lean=0.06, radius=[0.14, 0.5, 0.55, 0.55], length=[13.2, 2.9, 1.7, 1.0]),
                               dict(at=(-0.14, 0.03), seed=7113, lean=0.08, radius=[0.12, 0.5, 0.55, 0.55], length=[11.5, 2.5, 1.6, 1.0])]),
    # A younger, slighter tree, its trunk leaning and bowed, the crown thin.
    "silverbirch_2": hb(BIRCH, seed=7223, length=[11.0, 2.4, 1.6, 1.0], radius=[0.13, 0.5, 0.55, 0.55], children=[10, 4, 3], lean=(0.1, 4.0), limb_len=(1.1, 0.5),
                        gnarl=[0.06, 0.12, 0.12, 0.05], fscale=[1.2, 0.1, -1.5, 0.0], start=[0, 0.4, 0.3, 0.1]),
}


def species(name):
    return name.rsplit("_", 1)[0]


# Autumn (beechau_0 .. silverbirchau_2: the same skeletons with the autumn atlases). A real wood in October is a mix
# of stages, so the three habits of a species have turned differently far (turn, 0..1: about 0.3 is a tree still
# largely green with its top and outside going, 0.5 half turned, 0.7 turned but for some boughs low and within; see
# build_oak.Oak.tone), and not the same habit the furthest in every species; and their crowns are thinner: `fall` is
# the share of the cards gone from a half-turned crown (a turned one has lost more), the birch's the most.
AUTUMN = {"beech": dict(fall=0.15, turn=(0.72, 0.5, 0.28)), "hornbeam": dict(fall=0.15, turn=(0.52, 0.3, 0.75)),
          "maple": dict(fall=0.18, turn=(0.32, 0.78, 0.55)), "silverbirch": dict(fall=0.24, turn=(0.8, 0.56, 0.34))}
SEASONS, au_name = bo.SEASONS, bo.au_name


def tree(name, suf="", season=""):
    """The builder of the habit `name` (beech_0 ...) at the weight `suf`; with season "au", of its autumn tree."""
    sp = species(name)
    k = KITS[sp]
    if season:
        k = dict(k, atlas=sp + season, turn=AUTUMN[sp]["turn"][int(name[-1])], fall=AUTUMN[sp]["fall"])
    return WoodTree(HABITS[name], LOD[suf], k)


ATLASES = {s + season: (lambda s=s, season=season: build_textures(s, season)) for season in SEASONS for s in SPECIES}
# For bu.check() and bu.load_model(): name -> (atlas, builder, triangle limit).
PLANTS = {au_name(name, season) + suf: (species(name) + season, (lambda name=name, suf=suf, season=season: tree(name, suf, season).build()), LIMITS[suf])
          for season in SEASONS for name in HABITS for suf in LOD}
# What each species must measure: (height, the crown's greater spread, how far from the foot anything may be below CLEAR).
SIZES = {"beech": ((22.0, 28.5), (10.0, 20.0), 1.0), "hornbeam": ((15.0, 20.5), (9.0, 17.0), 1.3), "maple": ((10.0, 15.0), (6.5, 13.0), 1.1),
         "silverbirch": ((15.0, 20.5), (5.0, 11.5), 1.0)}
FIRST_LIMB = 3.5


def measure(name):
    """(height, crown spread in x and z, height of the lowest limb's foot) of the full model."""
    t = tree(name)
    v = np.array(t.build().verts)
    first = min(b["secs"][0][0][1] for b in t.sk if b["level"] == 1 and t.sk[b["parent"]]["level"] == 0)
    return float(v[:, 1].max()), float(np.ptp(v[:, 0])), float(np.ptp(v[:, 2])), first


def leaf_mean(atlas, rects=LEAF_CELLS, linear=False):
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, atlas + "_mask.png")).convert("L")) >= 128
    if linear:
        alb = alb / 255
        alb = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
    return np.concatenate([alb[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects]).mean(0)


def check(names=None, season=""):
    from PIL import Image
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    mine = {au_name(n, season) + suf for n in HABITS for suf in LOD if not names or n in names}
    bu.ATLASES, bu.PLANTS, bu.PROPS = [s + season for s in SPECIES], {k: v for k, v in PLANTS.items() if k in mine}, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for habit in HABITS:
        if names and habit not in names:
            continue
        (h0, h1), (s0, s1), reach_max = SIZES[species(habit)]
        name = au_name(habit, season)
        for suf in LOD:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + suf + ".glb"))
            pos = bu.accessor(j, b, j["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
            dist = np.hypot(pos[:, 0], pos[:, 2])
            reach = float(dist[pos[:, 1] < CLEAR].max())
            under = float(dist[pos[:, 1] < FLOOR - 0.01].max())  # (below the floor only the stems: nothing far from the foot)
            h, sx, sz = float(pos[:, 1].max()), float(np.ptp(pos[:, 0])), float(np.ptp(pos[:, 2]))
            good = reach < reach_max and under < reach_max + 0.5 and h0 <= h <= h1 and s0 <= max(sx, sz) <= s1
            print("%-18s height %.1f m  crown %.1f x %.1f m  below %.1f m nothing beyond %.2f m of the foot, below %.1f m %.2f m%s" % (
                name + suf, h, sx, sz, CLEAR, reach, FLOOR, under, "" if good else "   FAIL: size, clear bole or floor"))
            ok = ok and good
        first = measure(habit)[3]
        print("%-18s lowest limb leaves the trunk at %.1f m%s" % (name, first, "" if first >= FIRST_LIMB else "   FAIL: a limb below %.1f m" % FIRST_LIMB))
        ok = ok and first >= FIRST_LIMB
        if season:  # (the three weights of an autumn tree are one colour)
            ok = bo.check_weights(name, species(habit) + season, LEAF_CELLS) and ok
    for s in SPECIES:
        s_ = s + season
        mask = np.asarray(Image.open(os.path.join(TEX, s_ + "_mask.png")).convert("L")) >= 128
        print("%-12s leaf mean sRGB %s " % (s_, leaf_mean(s_).round().astype(int)), end="")
        for nm, rects in (("boughs", BOUGHS), ("sprays", SPRAYS), ("tips", TIPS), ("canopy", [CANOPY])):
            share = np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in rects])
            # (the birch is meant to be thin; a tip is one shoot; an autumn spray has lost some of its leaves)
            gaps = (0.1 if s == "silverbirch" else 0.14 if nm == "tips" else 0.18) * (0.7 if season else 1.0) < share < 0.6
            print(" %s %.0f%% leaf%s" % (nm, 100 * share, "" if gaps else " FAIL: a mat, or too thin"), end="")
            ok = ok and gaps
        print()
    print("woodland tree checks passed" if ok else "woodland tree checks FAILED")
    return ok


def colours(season=""):
    """The mean colour (sRGB, averaged in linear light) of each species' leaves, for core/meshes.cpp's leafColour: in
    autumn each tree's own (its cards are of the stage it has turned to)."""
    if season:
        for name in HABITS:
            c = bo.model_colour(au_name(name, season), species(name) + season, LEAF_CELLS)[0]
            print('{"%s", 0x%02x%02x%02x},' % (au_name(name, season), *(int(round(v * 255)) for v in c)))
        return
    for s in SPECIES:
        m = leaf_mean(s, linear=True)
        c = np.where(m <= 0.0031308, m * 12.92, 1.055 * m ** (1 / 2.4) - 0.055)
        print('{"%s_", 0x%02x%02x%02x},' % (s, *(int(round(v * 255)) for v in c)))


# ----------------------------------------------------------------------------------------------
# previews (Cycles)
# ----------------------------------------------------------------------------------------------
def _extent(name):
    j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
    acc = j["accessors"][j["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    return acc["min"], acc["max"]


def render_row(names, out, res=(3000, 900), gap=1.2, samples=32, az=-90, lens=85, sun=2.8, fill=1.0):
    """The models in a row beside a 1.8 m figure, on a wood's floor."""
    import bpy
    bp.reset_scene()
    saved, bu.PLANTS = bu.PLANTS, dict(bo.PLANTS, **PLANTS)
    try:
        x, obs = 0.0, []
        bu.human(x, -1.0)
        x += 1.2
        for name in names:
            lo, hi = _extent(name)
            x += -lo[0] + gap
            obs += bu.load_model(name, x=x)
            x += hi[0]
        bpy.context.view_layer.update()
        sc = bo.woodland(bu.stage(res, samples=samples), sun)
        lo, hi = bu.bounds(obs)
        bu.aim(sc, [-1.5, -1.0, 0.0], [x + 0.5, 1.0, hi[2]], az, 3.0, lens=lens, fill=fill)
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    finally:
        bu.PLANTS = saved


def _jpeg(src, dst, width=None):
    from PIL import Image
    im = Image.open(src).convert("RGB")
    if width and im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    im.save(dst, quality=88)
    print("wrote", dst)


def review(out, refs, tmp="/tmp/woodtrees_review"):
    """The sheets for looking the trees over: the lineup, each species beside its reference photographs (from the
    folder `refs`, not shipped), the three weights, and the four atlases."""
    from PIL import Image, ImageDraw
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    _jpeg(os.path.join(PREV, "woodtrees_lineup.png"), os.path.join(out, "species-lineup.jpg"), 3600)
    # the three weights of one tree of each
    row = [n + suf for n in ("beech_0", "hornbeam_0", "maple_0", "silverbirch_0") for suf in LOD]
    render_row(row, os.path.join(tmp, "lods.png"), res=(3000, 820), samples=28)
    _jpeg(os.path.join(tmp, "lods.png"), os.path.join(out, "species-lods.jpg"))
    # the atlases: colour over black where it is cut away
    tiles = []
    for s in SPECIES:
        alb = np.asarray(Image.open(os.path.join(TEX, s + "_albedo.jpg")).convert("RGB"), np.float32)
        m = (np.asarray(Image.open(os.path.join(TEX, s + "_mask.png")).convert("L"), np.float32) / 255 >= 0.5)[..., None]
        tiles.append(Image.fromarray((alb * m + 22 * (1 - m)).astype(np.uint8)))
    sheet = Image.new("RGB", (4 * 1024 + 3 * 16, 1024 + 40), "white")
    for i, (s, t) in enumerate(zip(SPECIES, tiles)):
        sheet.paste(t, (i * 1040, 40))
        ImageDraw.Draw(sheet).text((i * 1040 + 8, 12), s, fill="black")
    sheet.save(os.path.join(out, "species-leaves.jpg"), quality=90)
    print("wrote", os.path.join(out, "species-leaves.jpg"))
    # each species' first habit beside its references
    H = 760
    rows = []
    for s in SPECIES:
        png = os.path.join(tmp, s + "_0.png")
        render_row([s + "_0"], png, res=(900, 1100), samples=40, lens=50, fill=0.62)
        ims = [Image.open(png).convert("RGB")] + [Image.open(os.path.join(refs, f)).convert("RGB") for f in REFS[s]]
        ims = [im.resize((round(im.width * H / im.height), H), Image.LANCZOS) for im in ims]
        strip = Image.new("RGB", (sum(im.width for im in ims) + 8 * (len(ims) - 1), H), "white")
        x = 0
        for im in ims:
            strip.paste(im, (x, 0))
            x += im.width + 8
        rows.append(strip)
    W = max(r.width for r in rows)
    sheet = Image.new("RGB", (W, sum(r.height for r in rows) + 8 * (len(rows) - 1)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 8
    sheet.save(os.path.join(out, "species-vs-reference.jpg"), quality=86)
    print("wrote", os.path.join(out, "species-vs-reference.jpg"))


# The reference photographs shown beside each species in the review sheet (credits: game/assets/plants/CREDITS.md).
REFS = {"beech": ["ref_beech_bees_006.jpg", "ref_beech_beet_007.jpg", "ref_beech_bees_023.jpg"],
        "hornbeam": ["ref_hornbeam_hort_023.jpg", "ref_hornbeam_hort_011.jpg", "ref_hornbeam_hort_017.jpg"],
        "maple": ["ref_maple_mapt_031.jpg", "ref_maple_mapt_022.jpg", "ref_maple_mapt_009.jpg"],
        "silverbirch": ["ref_birch_birs_033.jpg", "ref_birch_birs_018.jpg", "ref_birch_birs_029.jpg"]}


# ... and the autumn photographs, for review_autumn().
REFS_AU = {"oak": ["ref_autumn_oak_017.jpg", "ref_autumn_oak_023.jpg", "ref_autumn_oak_020.jpg"],
           "beech": ["ref_autumn_beech_003.jpg", "ref_autumn_beech_015.jpg", "ref_autumn_beech_028.jpg"],
           "hornbeam": ["ref_autumn_hornbeam_004.jpg", "ref_autumn_hornbeam_013.jpg", "ref_autumn_hornbeam_006.jpg"],
           "maple": ["ref_autumn_maple_010.jpg", "ref_autumn_maple_019.jpg", "ref_autumn_maple_002.jpg"],
           "silverbirch": ["ref_autumn_birch_012.jpg", "ref_autumn_birch_029.jpg", "ref_autumn_birch_021.jpg"]}


def autumn_names():
    """The fifteen autumn trees: the oaks (build_oak.py), then these."""
    return [au_name(n) for n in list(bo.OAKS) + list(HABITS)]


def review_autumn(out, refs, tmp="/tmp/woodtrees_review_autumn"):
    """review() for the autumn trees: the lineup, each species' three habits beside its autumn photographs, the five
    atlases, the three weights of one tree of each."""
    from PIL import Image, ImageDraw
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    _jpeg(os.path.join(PREV, "woodtrees_autumn_lineup.png"), os.path.join(out, "autumn-lineup.jpg"), 3600)
    row = [n + suf for n in ("oakau_1", "beechau_0", "hornbeamau_2", "mapleau_1", "silverbirchau_0") for suf in LOD]
    render_row(row, os.path.join(tmp, "lods.png"), res=(3600, 760), samples=28)
    _jpeg(os.path.join(tmp, "lods.png"), os.path.join(out, "autumn-lods.jpg"))
    all_sp = ["oak"] + SPECIES
    sheet = Image.new("RGB", (len(all_sp) * 1040 - 16, 1024 + 40), "white")
    for i, s in enumerate(all_sp):
        alb = np.asarray(Image.open(os.path.join(TEX, s + "au_albedo.jpg")).convert("RGB"), np.float32)
        m = (np.asarray(Image.open(os.path.join(TEX, s + "au_mask.png")).convert("L"), np.float32) / 255 >= 0.5)[..., None]
        sheet.paste(Image.fromarray((alb * m + 22 * (1 - m)).astype(np.uint8)), (i * 1040, 40))
        ImageDraw.Draw(sheet).text((i * 1040 + 8, 12), s + "au", fill="black")
    sheet = sheet.resize((sheet.width * 3 // 4, sheet.height * 3 // 4), Image.LANCZOS)
    sheet.save(os.path.join(out, "autumn-leaves.jpg"), quality=88)
    print("wrote", os.path.join(out, "autumn-leaves.jpg"))
    H, rows = 640, []
    for s in all_sp:
        png = os.path.join(tmp, s + ".png")
        wide = {"oak": 2100, "beech": 1500, "hornbeam": 1600, "maple": 1800, "silverbirch": 1200}[s]
        render_row([s + "au_%d" % i for i in range(3)], png, res=(wide, 900), samples=36, lens=60, fill=1.0)
        ims = [Image.open(png).convert("RGB")] + [Image.open(os.path.join(refs, f)).convert("RGB") for f in REFS_AU[s]]
        ims = [im.resize((round(im.width * H / im.height), H), Image.LANCZOS) for im in ims]
        strip = Image.new("RGB", (sum(im.width for im in ims) + 8 * (len(ims) - 1), H), "white")
        x = 0
        for im in ims:
            strip.paste(im, (x, 0))
            x += im.width + 8
        rows.append(strip)
    sheet = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows) + 8 * (len(rows) - 1)), "white")
    y = 0
    for r in rows:
        sheet.paste(r, (0, y))
        y += r.height + 8
    sheet.save(os.path.join(out, "autumn-vs-reference.jpg"), quality=85)
    print("wrote", os.path.join(out, "autumn-vs-reference.jpg"))


def main():
    args = sys.argv[1:]
    season = "au" if "autumn" in args else ""  # (the word "autumn" turns every step to the autumn trees, <species>au_N)
    args = [a for a in args if a != "autumn"]
    out_dir = None
    if "review" in args:
        i = args.index("review")
        out_dir = args[i + 1]
        refs = args[i + 2] if len(args) > i + 2 else os.path.join(out_dir, "refs")
        args = args[:i + 1]
    names = [n for n in HABITS if n in args or species(n) in args]
    what = {a for a in args if a not in HABITS and a not in SPECIES} or {"textures", "models", "check", "previews"}
    name_of = lambda n: au_name(n, season)
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names
    if "textures" in what:
        for s in SPECIES:
            if not names or any(species(n) == s for n in names):
                build_textures(s, season)
        print("wrote textures to", TEX)
    if "models" in what:
        for name in HABITS:
            if not sel(name):
                continue
            for suf in LOD:
                mb = finish_plant(tree(name, suf, season).build())
                assert len(mb.tris) <= LIMITS[suf], (name + suf, len(mb.tris), "over the triangle budget")
                bp.export_model(name_of(name) + suf, species(name) + season, mb)
            print("%s: height %.1f m, crown %.1f x %.1f m, lowest limb at %.1f m" % ((name_of(name),) + measure(name)))
    if "check" in what and not check(names, season):
        sys.exit(1)
    if "colours" in what:
        colours(season)
    if "previews" in what and season:  # (all fifteen: the autumn oaks are build_oak.py's, built first)
        render_row(autumn_names(), os.path.join(PREV, "woodtrees_autumn_lineup.png"), res=(4800, 760))
    elif "previews" in what:
        render_row(["oak_0"] + [n for n in HABITS if sel(n)], os.path.join(PREV, "woodtrees_lineup.png"), res=(4200, 760))
    if out_dir and season:
        review_autumn(out_dir, refs)
    elif out_dir:
        review(out_dir, refs)


if __name__ == "__main__":
    main()
