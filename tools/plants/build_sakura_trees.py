# build_sakura_trees.py - the Cherry blossom valley's trees at their real size (a Japanese valley in blossom week),
# grown as build_dunes_trees.py grows the Dunes' and build_fjord_trees.py the Fjords': the Somei-yoshino cherry of
# the avenues along the road and the rivers, in full bloom (Prunus x yedoensis: yoshino_0..2), and the Japanese
# cedar of the plantations on the hills above (Cryptomeria japonica, sugi: sugi_0..2, the third an old shrine-forest
# giant). Three habits of each, each with two lighter twins of the same skeleton, NAME_mid and NAME_far, as the oaks
# have; drawn instanced near the trail (Scenery::treeLayer), the far twin standing in away from it and the impostors
# beyond. They are to take the place of build_more.py's sakura_ (6-8 m puffs of pink) and build_japan.py's cedar_
# (11-14 m green cones), which stay, for an A/B.
#
# The skeletons are grown by build_oak.py's grow(), a Python port of EZ-Tree's branching model
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js), and meshed by build_woodtrees.py's WoodTree (a fluted
# bole) through build_rotorua_trees.py's RotoruaTree (the budget fit), build_alpine_trees.py's AlpineTree (limbs
# that sag and lift, dead stubs, the comb trees' curtains and their lighter twins) and build_fjord_trees.py's
# FjordTree. EZ-Tree has neither tree. The cherry starts from its oak_medium preset by way of build_oak.py's forked
# oak (oak_1: a short bole dividing into a few great stems that rise and arch out, three levels), the cedar from
# pine_large by way of build_alpine_trees.py's Norway spruce (one level of many limbs given by hand, a second of
# branchlets that carry the leaf). What was changed from reference photographs, and why, is said at each habit.
# EZ-Tree is MIT licensed (Copyright (c) 2024 Daniel Greenheck; the full notice is in build_oak.py's and
# build_woodtrees.py's headers). Only the algorithm and the parameters' ideas are taken: none of EZ-Tree's images
# is used.
#
# The references (iNaturalist, Japanese observations, CC BY / CC0) are listed in game/assets/plants/CREDITS.md.
# What they show:
#   yoshino      7-11 m, as wide as it is high or wider (ref_yoshino_00, _01: a street tree twice as wide as its
#                trunk is long). A short stout trunk, upright or leaning, that forks at 1.5-2.5 m into three to five
#                big limbs; these spread out and up at 40-60 degrees, fork again and again and arch over at their
#                ends, so that the crown is a broad dome, rounded to flat on top, its skirt at head height
#                (_02, _04, _06). In blossom week there is no leaf: the blossom stands in clusters of three to five
#                five-petalled flowers (3-4 cm) all along the outer twigs, densest at their ends, a shell of pale
#                cloud through whose gaps the dark limbs and the sky show; from within and below the tree is all
#                black wood (_04, _06). The flowers are nearly white with a pink flush, the calyces and the buds a
#                deeper pink-red (ref_yoshino_03, ref_yamazakura_23): the tree as a whole a pale, greyish pink,
#                not a candy pink (_01). The odd bronze leaflet (ref_yamazakura_09, _19). Bark dark grey-brown
#                with a purple cast, smooth and a little shiny between level bands of lenticels, rougher and
#                blacker low on an old trunk (ref_yamazakura_07, _08, _18).
#   sugi         in the plantations 25-32 m (ref_sugi_02, _03, _41): a dead-straight pole, slim for its height,
#                bare for its lower half or more but for a few dead stubs, thin and broken short; above, a narrow
#                crown, a cone drawn out to a column, of short limbs that leave level or drooping and turn up at
#                their ends, each end a dense tuft: the outline is lumpy with them (_30, _39). The leaf: awl-shaped
#                needles a centimetre long, curved forward, spiralling round shoots that look like green rope,
#                the shoots in drooping sprays (_04, _10, _11, _16); dark green, the tips lighter, in spring the
#                straw-brown pollen cones at some (_14, _24). Bark red-brown, weathering grey, fibrous, peeling in
#                long vertical strips (_09, _15, _19, _38). The old tree of a shrine's grove (_08, _38, _42, _43):
#                35 m and more, the trunk more than two metres through at its foot, which flares into buttresses
#                and roots; a fuller crown from a third of its height, irregular, on heavy limbs of uneven length.
#
# The cards and barks are our own, painted from the references: the cherry's blossom as forking dark twigs with the
# flowers in clusters along them (an atlas "yoshino" in build_oak.py's layout: the bark strip at x 0-96, the leaf
# cells), its bark the Poly Haven scan sakura_bark (CC0), darkened, as build_fjord_trees.py's rowan's is the same
# scan greyed; the cedar's sprays with build_alpine_trees.py's planners (hanks of branchlets, a limb from the side
# and from above) and a shoot of its own (an atlas "sugi" in the spruce's layout), its bark the Poly Haven scan
# japanese_cedar_bark (CC0: Cryptomeria itself), brought to a sugi's red-brown. Both strips are drawn full size
# close up (bark_strips.py).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_sakura_trees.py              # textures + models + check
#     python3 -I tools/plants/build_sakura_trees.py textures     # only the atlases
#     python3 -I tools/plants/build_sakura_trees.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_sakura_trees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_sakura_trees.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_sakura_trees.py previews     # the Cycles lineup and each species' weights
#     python3 -I tools/plants/build_sakura_trees.py models yoshino_1 sugi   # a model's or a species' name narrows it
#
# Output (relative to the repo root):
#     game/assets/models/{yoshino,sugi}_{0,1,2}{,_mid,_far}.glb
#     game/assets/plants/textures/{yoshino,sugi}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/sakura_trees_lineup.png, <species>_lods.png
#
# Conventions as build_oak.py: Y up, metres, origin at the base, one mesh / one primitive, material "plant:<atlas>",
# nothing but the trunk (and the limbs' first rise from the fork) within 2.2 m of the ground (CLEAR), no card or
# branch below a habit's floor (2.4 m, as the Fjords'; the cedars' far higher). Fixed seeds: deterministic. Real
# height: the game must not stretch them.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_oak as bo  # noqa: E402
import build_woodtrees as bw  # noqa: E402  (WoodTree's build)
import build_rotorua as brt  # noqa: E402  (_tri, _noise)
import build_rotorua_trees as brtt  # noqa: E402  (_extent)
import build_alpine_trees as bat  # noqa: E402  (AlpineTree's comb, limbs(), the planners, _tone)
import build_fjord_trees as bft  # noqa: E402  (FjordTree)
from build_plants import Canvas, finish_cards, rgb  # noqa: E402
from build_utah import _mix, finish_plant, paint_bark  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
CLEAR, LOD, UP = bo.CLEAR, bo.LOD, bo.UP
SPECIES = ["yoshino", "sugi"]
BARK, BOUGHS, SPRAYS, TIPS, CANOPY = bo.BARK, bo.BOUGHS, bo.SPRAYS, bo.TIPS, bo.CANOPY
LEAF_CELLS = BOUGHS + SPRAYS + TIPS + [CANOPY]
LIMITS = {"": 4500, "_mid": 1200, "_far": 150}
FLOOR = bft.FLOOR  # no card or branch of a cherry lower than this (2.4 m)
SCAN = {"yoshino": "sakura_bark", "sugi": "japanese_cedar_bark"}
# The cedar's cells, as build_alpine_trees.py's spruce: BOUGHS[0], the SPRAYS and TIPS[0] hanks of branchlets (a
# card hung by its foot shows them as a curtain; laid along its twig, as a plume); BOUGHS[1] a length of limb from
# the side, its sprays hanging from it; CANOPY and TIPS[1] a whole limb from above, for the lighter twins' big cards
# and the crown's core.
SIDE = BOUGHS[1]
MASS = [CANOPY, TIPS[1]]

# Blossom: in shade, in the sky's light, in the sun. Nearly white with a pink flush; pinker at the petals' feet.
PETAL = (rgb(222, 197, 198), rgb(244, 227, 229), rgb(254, 247, 247))
BLUSH = rgb(236, 186, 196)      # the petals' feet, and a flower going over
CALYX = (rgb(150, 64, 76), rgb(196, 104, 116))   # calyx, stalks and the eye of an older flower: pink-red
BUD = (rgb(214, 128, 152), rgb(240, 186, 202))   # the buds: the deepest pink on the tree
ANTHER = rgb(226, 196, 110)
CH_TWIG = (rgb(40, 31, 33), rgb(78, 62, 62))     # the wood: dark, purplish grey-brown
BRONZE = (rgb(132, 86, 50), rgb(150, 134, 70))   # the first leaflets: bronze to a fresh yellow-green
# Sugi's leaf: in shade, in the sky's light, in the sun. A dark, full green, a little yellow in the sun.
SUGI = (rgb(17, 31, 14), rgb(48, 74, 30), rgb(108, 130, 54))
SUGI_NEW = (rgb(22, 40, 17), rgb(60, 90, 34), rgb(126, 148, 60))  # (the shoots' ends: lighter)
SUGI_TWIG = rgb(84, 66, 44)    # the branchlets' wood where it shows: red-brown
SUGI_WOOD = (rgb(70, 48, 36), rgb(108, 78, 58))
POLLEN = (rgb(150, 122, 64), rgb(196, 170, 96))  # the pollen cones at the shoots' ends in spring: straw-brown


# ----------------------------------------------------------------------------------------------
# painting: the barks
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def bark_yoshino(cv, rng):
    # Dark grey-brown with a purple cast, smooth between level bands of lenticels (ref_yamazakura_07, _08): the
    # cherry scan as it is (build_fjord_trees.py's rowan takes nearly all its red out; here a third), brought down
    # to a cherry trunk's darkness. A little grey lichen in patches (_18).
    paint_bark(cv, rng, BARK, rgb(40, 33, 35), rgb(86, 72, 72), rgb(130, 114, 110), 4.0, 0, 0.15, warm=rgb(112, 82, 80))
    bu.scan_bark(cv, BARK, SCAN["yoshino"], bo.VPER, 2 * math.pi * 0.36, relief=0.8)
    s = _sub(BARK)
    g = bp.smoothstep(0.9, 1.9, brt._noise(rng, BARK, 2.2, 2))[..., None] * 0.22
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(140, 142, 128) - cv.rgb[s]) * g, 0, 1)
    bat._tone(cv, BARK, 0.35, rgb(80, 68, 68))
    cv.rough[s] = np.clip(cv.rough[s], 0.45, 0.85)


def bark_sugi(cv, rng):
    # Red-brown, fibrous, in long vertical strips that lift and weather grey (ref_sugi_09, _38): the Japanese cedar
    # scan, its grey warmed to a sugi's red-brown; the strips' faces paler and greyer where they have weathered.
    paint_bark(cv, rng, BARK, rgb(56, 34, 25), rgb(126, 86, 62), rgb(172, 134, 106), 6.0, 0, 0.6, warm=rgb(150, 92, 60))
    bu.scan_bark(cv, BARK, SCAN["sugi"], bo.VPER, 2 * math.pi * 0.36)
    s = _sub(BARK)
    g = (bp.smoothstep(0.4, 1.6, brt._noise(rng, BARK, 2.2, 1, sy=0.25)) * bp.smoothstep(0.0, 1.0, cv.hgt[s]))[..., None] * 0.3
    cv.rgb[s] = np.clip(cv.rgb[s] + (rgb(150, 134, 122) - cv.rgb[s]) * g, 0, 1)
    bat._tone(cv, BARK, 0.2, rgb(104, 79, 64))


# ----------------------------------------------------------------------------------------------
# painting: the blossom
# ----------------------------------------------------------------------------------------------
def flower(cv, rng, c, r, lit, hb):
    """One cherry flower, r its petals' length: five petals, each broadest near its notched end, a little apart at
    their feet, the flower seen square on or tipped (squashed one way); pinker at its eye, with a few anthers. Below
    2 px a flower is a blob."""
    col = brt._tri(PETAL, lit * rng.uniform(0.75, 1.2)) * rng.uniform(0.97, 1.03)
    if r < 2.3:  # (with the pink of its eye and the shade between its petals mixed in: or the far twins stand whiter than the tree)
        col = _mix(col, BLUSH * (0.72 + 0.28 * lit), rng.uniform(0.1, 0.4)) * 0.95
        cv.capsule(c, c + rng.normal(0, 0.3 * r, 2), 0.95 * r, 0.8 * r, col * 0.94, col, hamp=0.8, rough=0.55, shade=0.12, hbase=hb)
        return
    a0, tip, k = rng.uniform(0, 2 * math.pi), rng.uniform(0, math.pi), rng.uniform(0.5, 1.0)
    tx = np.array([math.cos(tip), math.sin(tip)])
    foot = _mix(col, BLUSH * (0.7 + 0.3 * lit), 0.55)
    for i in range(5):
        d = bu._dir(a0 + i * 2 * math.pi / 5 + rng.normal(0, 0.1))
        d = d - tx * float(d @ tx) * (1 - k)  # (tipped)
        cv.capsule(c + d * r * 0.3, c + d * r * 0.68, 0.2 * r, 0.36 * r, foot, col, hamp=0.9, rough=0.5, shade=0.14, hbase=hb + 0.1 * i)
    eye = _mix(CALYX[1], BLUSH, rng.uniform(0.2, 0.8)) * (0.75 + 0.25 * lit)
    cv.capsule(c, c, 0.2 * r, 0.2 * r, eye, eye, hamp=0.3, rough=0.6, shade=0.0, hbase=hb + 0.6)
    if r > 4.5:
        for _ in range(6):
            q = c + rng.normal(0, 0.2 * r, 2)
            cv.capsule(q, q, 0.07 * r, 0.07 * r, ANTHER, ANTHER, hamp=0.2, rough=0.6, shade=0.0, hbase=hb + 0.8)


def bud(cv, rng, c, a, r, lit, hb):
    """A bud, or a flower seen from the side: a red calyx on its stalk and the pink of the petals out of it."""
    d = bu._dir(a)
    cv.capsule(c, c + d * r * 0.5, 0.16 * r, 0.24 * r, CALYX[0] * (0.7 + 0.3 * lit), CALYX[1] * (0.7 + 0.3 * lit), hamp=0.6, rough=0.6, shade=0.1, hbase=hb)
    col = _mix(BUD[0], BUD[1], lit)
    cv.capsule(c + d * r * 0.55, c + d * r * 0.95, 0.24 * r, 0.3 * r, col * 0.92, col, hamp=0.8, rough=0.5, shade=0.12, hbase=hb + 0.2)


def cluster(cv, rng, c, a, r, lit, hb, leafy=0.0):
    """A cluster on its spur at c: three to five flowers on short stalks, a bud or two among them; now and then the
    first bronze leaflets."""
    n = int(rng.integers(3, 6))
    if leafy and rng.random() < leafy:
        for _ in range(int(rng.integers(2, 4))):
            d = bu._dir(a + rng.normal(0, 0.7))
            col = _mix(BRONZE[0], BRONZE[1], rng.random()) * (0.6 + 0.4 * lit)
            cv.capsule(c, c + d * r * rng.uniform(2.0, 3.2), 0.5 * r, 0.1 * r, col * 0.85, col, hamp=0.8, rough=0.5, shade=0.15, hbase=hb)
    spots = [c + bu._dir(a + rng.normal(0, 1.2)) * r * rng.uniform(0.5, 1.9) for _ in range(n)]
    if r >= 3.0:
        for q in spots:
            cv.capsule(c, q, 0.1 * r, 0.08 * r, CALYX[0] * 0.8, CALYX[0], hamp=0.2, rough=0.7, shade=0.0, hbase=hb)
        for _ in range(int(rng.integers(0, 3))):
            bud(cv, rng, c + rng.normal(0, 0.4 * r, 2), a + rng.normal(0, 1.4), r * rng.uniform(0.8, 1.0), lit, hb + 0.2)
    for i, q in enumerate(spots):
        flower(cv, rng, q, r * rng.uniform(0.88, 1.1), lit, hb + 0.4 + 0.3 * i)


def bloom(cv, rng, rect, r, mains, step=None, fan=1.0, lump=0.3, dens=1.0, w0=3.4, fork=0.3, shade=0.38, leafy=0.07, holes=2, bare=0.22):
    """A cell of blossom: `mains` crooked dark twigs from the cell's foot, fanned, each forking as it goes, with the
    clusters (flowers r px) on spurs along them from `bare` of the way out, closer set towards the ends: the wood
    shows at the foot and through the gaps, the edge is the flowers' own. The first `shade` of the clusters are
    painted behind the wood and in shade, the rest over it, the lighter the higher they stand in the cell."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    step = step or 2.6 * r
    inside = bo.outline(rect, 2.6 * r + 3, lump, rng.uniform(0, 2 * math.pi, 2))
    gaps = [(rect[0] + w * rng.uniform(0.2, 0.8), rect[1] + h * rng.uniform(0.15, 0.7), max(w, h) * rng.uniform(0.05, 0.09)) for _ in range(holes)]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    segs, sites = [], []

    def run(p, a, ln, wd, depth, f0):
        n = max(2, int(ln / step))
        sg = 1 if rng.random() < 0.5 else -1
        been = depth > 0  # (a twig from the foot starts outside the outline: it ends where it leaves it again)
        for j in range(n):
            a += rng.normal(0, 0.14) - 0.04 * a  # (crooked, and drawn a little back up the cell)
            q = p + bu._dir(a) * ln / n
            if not bu._inside(q, rect, 2.0) or (been and not bu._inside(q, rect, 2.4 * r + 3)):
                break
            if inside(q):
                been = True
            elif been:
                break
            f = (j + 1) / n
            segs.append((p, q, wd * (1 - 0.55 * j / n), wd * (1 - 0.55 * f)))
            out = f0 + (1 - f0) * f
            if out > bare and not any(np.hypot(q[0] - gx, q[1] - gy) < gr for gx, gy, gr in gaps) and rng.random() < dens * (0.4 + 0.6 * out):
                sites.append((q + rng.normal(0, 0.5 * r, 2), a + sg * rng.uniform(0.6, 1.5)))
                if rng.random() < 0.45 * dens:
                    sites.append((q + rng.normal(0, 0.9 * r, 2), a - sg * rng.uniform(0.6, 1.5)))
            if depth < 3 and f < 0.9 and rng.random() < fork:
                run(q, a + sg * rng.uniform(0.45, 0.95), (ln * (1 - f) + 2 * step) * rng.uniform(0.55, 0.95), wd * (1 - 0.55 * f) * 0.75, depth + 1, out)
                sg = -sg
            p = q
        sites.append((p, a))

    for k in range(mains):
        u = 0.0 if mains == 1 else k / (mains - 1) - 0.5
        a = 2 * u * fan + rng.normal(0, 0.08)
        ln = min(h * rng.uniform(0.78, 0.95), (w * 0.5 - 2.6 * r - 4) / max(abs(math.sin(a)), 0.05)) * (1 - 0.12 * abs(u))
        run(foot.copy(), a, ln, w0 * (1 - 0.3 * abs(u)), 0, 0.0)
    sites = [s for s in sites if bu._inside(s[0], rect, 2.4 * r + 2)]
    order = rng.permutation(len(sites))
    back = int(len(sites) * shade)
    ys = [s[0][1] for s in sites]
    y0, y1 = min(ys), max(ys)
    for i in order[:back]:
        c, a = sites[i]
        cluster(cv, rng, c, a, r, rng.uniform(0.0, 0.3), 0.0)
    for p, q, wa, wb in segs:
        cv.capsule(p, q, wa * 0.5, wb * 0.5, CH_TWIG[0], CH_TWIG[1], hamp=1.3, rough=0.8, shade=0.25, hbase=0.6)
    front = sorted(order[back:], key=lambda i: -sites[i][0][1] + rng.normal(0, 0.12 * h))  # (the low ones first)
    for n, i in enumerate(front):
        c, a = sites[i]
        lit = float(np.clip(0.5 + 0.5 * (y1 - c[1]) / max(y1 - y0, 1.0) + rng.normal(0, 0.12), 0.35, 1.0))
        cluster(cv, rng, c, a, r, lit, 1.2 + 1.5 * n / max(len(front), 1), leafy=leafy)


def paint_yoshino(cv, rng):
    """The cherry's cells. A flower is 3.5 cm: on the cards these cells are laid on (a bough's end 2-2.6 m, a spray
    1.3-1.8 m, a shoot under a metre, the lighter twins' boughs 3-6 m) its petals are about 4, 4.5, 6.5 and 2 px
    (a little over life size close up, so that a flower still reads as one)."""
    for rect in BOUGHS:
        bloom(cv, rng, rect, 4.0, 7, fan=1.05, lump=0.3, holes=5, dens=0.5, fork=0.24, bare=0.3)
    for rect in SPRAYS:
        bloom(cv, rng, rect, 4.6, 5, fan=0.95, lump=0.28, holes=3, w0=3.0, dens=0.6, fork=0.26, bare=0.28)
    for rect in TIPS:
        bloom(cv, rng, rect, 6.8, 3, fan=0.6, lump=0.2, holes=0, w0=3.2, fork=0.22, shade=0.25, leafy=0.2)
    bloom(cv, rng, CANOPY, 2.0, 9, step=6.5, fan=1.1, lump=0.34, holes=5, w0=2.6, fork=0.3, shade=0.45, leafy=0.0, bare=0.16, dens=0.5)


# ----------------------------------------------------------------------------------------------
# painting: the cedar's leaf
# ----------------------------------------------------------------------------------------------
def sugi_shoot(cv, rng, rect, p, a, ln, lit, hb, nl=2.3, cols=SUGI):
    """A sugi shoot from p along a: a green cord, its awl-shaped needles close set all round it and curved forward
    (two ranks seen either side, short, and the shoot's own body between them: a rope, not a bottle brush), the end
    blunt and lighter; in spring a knot of straw-brown pollen cones at some ends."""
    d = bu._dir(a)
    e = p + d * ln
    if not (bu._inside(e, rect, 3) and bu._inside(p, rect, 3)):
        return
    body = bat._col(cols, lit * 0.8, rng)
    cv.capsule(p, e, 1.5, 1.1, body * 0.8, body, hamp=1.0, rough=0.55, shade=0.2, hbase=hb)
    n = max(3, int(ln / 1.0))
    for i in range(n):
        f = (i + rng.random()) / n
        q = p + d * ln * f
        for sg in (-1, 1):
            t = q + bu._dir(a + sg * rng.uniform(0.3, 0.75)) * nl * rng.uniform(0.75, 1.15)
            if bu._inside(t, rect, 2):
                c = bat._col(SUGI_NEW if f > 0.75 else cols, lit * (0.8 + 0.4 * f), rng)
                cv.capsule(q, t, 0.75, 0.35, c * 0.88, c * 1.12, hamp=0.7, rough=0.5, shade=0.1, hbase=hb + 0.3)
    if lit > 0.45 and rng.random() < 0.1:
        for _ in range(int(rng.integers(3, 6))):
            q = e + rng.normal(0, 1.2, 2)
            if bu._inside(q, rect, 2):
                cv.capsule(q, q + d * 1.2, 0.9, 0.8, POLLEN[0], POLLEN[1], hamp=0.6, rough=0.7, shade=0.1, hbase=hb + 0.6)


def paint_sugi(cv, rng):
    """The cedar's cells, with build_alpine_trees.py's planners (its spruce's layout): the shoots longer and closer
    than a spruce's, on branchlets that fork, so that a hank is a dense drooping tassel of green cords."""
    new = lambda *a, **k: sugi_shoot(*a, cols=SUGI_NEW, **k)
    kw = dict(side=(13.0, 0.16), twig=SUGI_TWIG, gap=7.0, both=0.65, wig=0.11)
    bat.paint_hank(cv, rng, BOUGHS[0], 18, sugi_shoot, fan=0.95, shade=0.45, **kw)
    for k, rect in enumerate(SPRAYS):
        bat.paint_hank(cv, rng, rect, 11, sugi_shoot if k else new, fan=0.8, shade=0.45, **kw)
    bat.paint_hank(cv, rng, TIPS[0], 5, new, shade=0.2, fan=0.55, **kw)
    bat.paint_side(cv, rng, SIDE, 30, sugi_shoot, SUGI_WOOD, shade=0.45, **kw)
    for rect in MASS:
        bat.paint_limb(cv, rng, rect, 17, sugi_shoot, SUGI_WOOD, gaps=0.04, shade=0.4, **kw)


PAINT = {"yoshino": (bark_yoshino, paint_yoshino, 10601), "sugi": (bark_sugi, paint_sugi, 10702)}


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
# ---- Somei-yoshino: from EZ-Tree's oak_medium by way of build_oak.py's forked oak (oak_1: a 5.7 m bole dividing
# into three great stems given by hand, the leader tilted to be one of them, seven branches to a stem, three twigs
# to a branch). Changed: the bole 1.9-2.5 m, not 5.7, and 0.35-0.52 m in radius (a first version's 0.26 m stood as
# a pole under a ball); four or five stout limbs from its top third, leaving at 34-64 degrees (the oak's at 38-42: a
# cherry's lowest go out nearly level), 3.7-4.5 m long and let sink along their length (the force on the limbs +5,
# +7 on the old tree: they arch over, and the crown is as wide as it is high or wider, flat to rounded on top); the
# branches only on a limb's outer half (start .42 -> .48), turned up less (up_bias .45 -> .3) and more crooked
# (gnarl .22 -> .26), so that the fork and the limbs show black under the blossom; the cards smaller (1.05-1.45 m,
# the oak's 1.5-2) and more of them (five to a twig from a fifth of the way along it, four twigs to a branch): the
# blossom is on the outer shell, many small clouds, not a few great plates. Hardly any card is laid level (flat
# .6 -> .06: level cards of pale blossom showed edge on as long white slivers), a tenth are bent once, three in ten
# hang (the shoots' ends weep a little). `limbs`: (place up the bole, angle, azimuth, length x, radius x).
def yoshino(seed, bole, r, reach, limbs, tilt=(34, 20), lean=(0.0, 0.0), arch=5.0, **kw):
    P = bft.habit(
        seed=seed, levels=3, length=[bole, reach, reach * 0.46, reach * 0.24], radius=[r, 0.72, 0.6, 0.55], sections=[3, 8, 3, 1], segments=[8, 5, 3, 3],
        children=[len(limbs), 7, 4], angle=[0, 48, 52, 44], start=[0, 0.55, 0.48, 0.15], taper=[0.18, 0.72, 0.65, 0.8], gnarl=[0.05, 0.17, 0.26, 0.18],
        twist=[0.0, 0.12, 0.0, 0.0], limbs=limbs, leader=1.0, leader_tilt=tilt, fscale=[-1.0, arch, -0.6, 1.0], up_bias=[0, 0.0, 0.3, 0.2],
        flare=0.4, vary=0.22, lean=lean,
        leaves=dict(count=5, start=0.2, angle=46, size=(1.05, 1.45), tips=0.16, boughs=0.3, bent=0.1), flat=0.06, hang=0.3, mid_hang=0.2,
        card_lift=(0.35, 0.3), mid_card=1.1, mid_second=0.7, far_card=2.0, kind="cherry")
    P.update(kw)
    return P


# ---- sugi: from EZ-Tree's pine_large by way of build_alpine_trees.py's Norway spruce (spruce(): 56-64 limbs in
# tiers of three, level below and rising above, each sagging and turning up at its end; four hanging branchlets to a
# limb; the leaf in curtains under the limbs and in hanks at the branchlets, a core of crossed cards about the
# trunk). Changed: a plantation's pole, 26-31 m and 0.23-0.27 m in radius, the live crown only on its upper half
# (`dead`: below it a few dead stubs, `stubs`, where the spruce's dead limbs are a quarter of the crown); the limbs
# singly round the trunk, not in tiers (a sugi has no whorls), short (1.25-1.5 m, a spruce's 5: the crown is
# 6.5-7.5 m through with its sprays; at a first version's 2.4 m it was a spruce's broad cone) and as long two
# thirds of the way up as at the crown's foot before they draw in (`shape`: a cone drawn out to a column, where a
# spruce's is a straight cone); they leave at 84 degrees below and 46 at the top, sag less and turn up more at
# their ends (sweep .1/.16 -> .06/.22), and their branchlets are not pulled down as a spruce's (the force on them
# 8 -> 3, up_bias -.5 -> -.15): each limb ends in a dense upturned tuft, and the crown's outline is lumpy with
# them. The cards smaller (`fine` .72), the curtains under the limbs shorter (a third of a limb's length, 1.5 m at
# most), a third of the cards hung. The shrine's giant: 35 m, 0.9 m in radius at breast height (a girth of 5.6 m),
# its foot swollen to 1.7 m and fluted into buttresses (`butt`: rings added low on the bole, SakuraTree.skeleton;
# `flute`, build_woodtrees.py's hornbeam's), the crown from a third of its height on heavy limbs of very uneven
# length, four great ones low down, rounded on top (`shape`), three limbs turned up beside the leader. Its far
# twin's crown is five tiers of big cards, not eight (the limb cells stretched over so broad a crown stood thin).
def column(u, shoulder=0.62, top=0.1):
    """A limb's length (of the longest) at u up the live crown: full to the shoulder, drawing in to a point above."""
    return _mix(0.86, 1.0, bp.smoothstep(0.0, shoulder, u)) if u < shoulder else max(top, 1.0 - (1.0 - top) * ((u - shoulder) / (1 - shoulder)) ** 1.5)


def sugi(seed, h, r, dead, n, reach, shape=column, stubs=5, lo=0.24, ang=(84.0, 46.0), gaps=0.06, vary=(0.75, 1.2), krad=1.0, tops=(), fine=0.72, **kw):
    live = bat.limbs(seed, n, dead + 0.005, 0.995, lambda u: _mix(ang[0], ang[1], u ** 1.2), shape, gaps=gaps, jitter=0.01, krad=krad, vary=vary)
    snags = bat.limbs(seed + 1, stubs, lo, dead - 0.02, lambda u: 80.0, lambda u: 0.5, jitter=0.02) if stubs else []
    P = bat.habit(
        seed=seed, levels=2, length=[h - 1.0, reach, 1.25 * fine], radius=[r, 0.2, 0.5], sections=[16, 3, 2], segments=[10, 3, 3],
        children=[0, 4], leader=0.2, angle=[0, 90, 62], start=[0, lo, 0.25], taper=[0.93, 0.8, 0.8], gnarl=[0.004, 0.06, 0.14], twist=[0.0, 0.0, 0.0],
        limbs=snags + live + list(tops), fscale=[-1.0, 0.0, 3.0], up_bias=[0, 0.0, -0.15], flare=0.4, vary=0.15, floor=6.0, sweep=(0.06, 0.22),
        dead_below=dead,
        leaves=dict(count=3, start=0.1, angle=50, size=(1.25 * fine, 1.7 * fine), tips=0.1, boughs=0.5, bent=0.0), flat=0.6, hang=0.35,
        card_lift=(0.45, 0.35), card_fit=(0.5, 0.2), kid_min=0.3, curtain=(0.34, 1.5), mid_card=1.0 * fine, mid_tube=1.0, core=0.6, far_tiers=8,
        far_pct=84, kind="comb")
    P.update(kw)
    return P


HABITS = {
    # The avenue's tree (ref_yoshino_02, _04): 8 m and 10 m across, the bole forking at 1.8 m into four limbs.
    "yoshino_0": yoshino(10611, 1.9, 0.35, 3.7, [(0.72, 54, 200, 0.85, 0.8), (0.86, 44, 85, 1.0, 0.95), (0.96, 38, 320, 1.0, 1.0)], tilt=(30, 150)),
    # A bigger one, 9.5 m and 12 m across: the bole to 2.3 m, five limbs, the top flat.
    "yoshino_1": yoshino(10622, 2.4, 0.42, 4.1, [(0.66, 58, 20, 0.8, 0.7), (0.8, 48, 250, 0.95, 0.9), (0.9, 40, 130, 1.0, 0.95), (0.97, 34, 320, 0.95, 0.95)],
                         tilt=(26, 200)),
    # The old tree (ref_yoshino_01): the trunk stout and leaning well over, forking at 2 m, long low limbs out to
    # either side of the lean, the crown broader than the others' and no higher.
    "yoshino_2": yoshino(10633, 2.5, 0.52, 4.5, [(0.6, 64, 180, 0.9, 0.7), (0.76, 52, 300, 1.0, 0.85), (0.88, 46, 60, 1.0, 0.9), (0.97, 38, 240, 0.9, 0.9)],
                         tilt=(34, 0), lean=(0.24, math.pi), arch=7.0, gnarl=[0.09, 0.19, 0.26, 0.18], flare=0.5),
    # The plantation's sugi (ref_sugi_02, _41): 27 m, bare to 14 m, a narrow crown above.
    "sugi_0": sugi(10711, 26.6, 0.23, 0.52, 46, 1.25),
    # A taller one of an older stand, 31 m, the crown its top two fifths, a little fuller.
    "sugi_1": sugi(10722, 30.4, 0.27, 0.58, 46, 1.5, stubs=7, shape=lambda u: column(u, 0.55, 0.12)),
    # The shrine grove's giant (ref_sugi_08, _38, _42): 35 m, the trunk 2.3 m through at breast height, flared and
    # buttressed at the foot, a full irregular crown from a third of its height.
    "sugi_2": sugi(10733, 34.2, 0.9, 0.33, 60, 3.3, stubs=0, lo=0.3, shape=lambda u: column(u, 0.5, 0.34), ang=(88.0, 44.0), gaps=0.12, vary=(0.5, 1.3),
                   krad=lambda u: 2.2 - 1.0 * u, fine=0.9, flare=0.3, butt=(0.4, 1.2), flute=0.14, far_pct=90, far_tiers=5, floor=9.0, segments=[14, 4, 3], curtain=(0.36, 2.2),
                   tops=[(0.37, 58.0, 30.0, 1.7, 3.6), (0.43, 50.0, 205.0, 1.6, 3.4), (0.5, 46.0, 115.0, 1.45, 3.2), (0.58, 42.0, 300.0, 1.3, 3.0),
                         (0.9, 28.0, 40.0, 0.6, 1.8), (0.93, 24.0, 170.0, 0.5, 1.7), (0.95, 30.0, 290.0, 0.45, 1.6)],
                   taper=[0.9, 0.8, 0.8], radius=[0.9, 0.13, 0.5], sweep=(0.08, 0.2)),
}

# Sizes the check holds them to: (height, crown width) ranges.
SIZE_OK = {"yoshino": ((7, 11.5), (8, 16.5)), "sugi": ((25, 36.5), (4, 15))}
# How far from the foot anything may be below CLEAR: a cherry's limbs leave its bole under 2.2 m and are a little
# out by then; a giant sugi's foot is itself 2.3 m in radius.
REACH_OK = {"yoshino": 2.2, "sugi": 2.6}


class SakuraTree(bft.FjordTree):
    """FjordTree, with the cedar built as build_alpine_trees.py's comb trees are (at every weight) and the cherry as
    build_woodtrees.py's broadleaves."""

    def skeleton(self, P):
        sk = super().skeleton(P)
        butt = P.get("butt")
        if butt:  # the foot swollen into buttresses well up the bole: (how much at the ground, the height it dies away over)
            b = sk[0]
            (p0, R0, r0), (p1, _, r1) = b["secs"][0], b["secs"][1]
            swell = lambda y: 1 + butt[0] * math.exp(-y / butt[1])
            extra = []
            for y in (1.7, 2.8, 4.2, 6.0) if self.lod != "far" else ():  # (the far twin: the swollen foot ring alone)
                if y < p1[1] - 0.5:
                    t = (y - p0[1]) / (p1[1] - p0[1])
                    extra.append((_mix(p0, p1, t), R0.copy(), _mix(r0, r1, t) * swell(y)))
            b["secs"] = [(p0, R0, r0 * (swell(0.0) if self.lod != "far" else 1 + 0.3 * butt[0]))] + extra + [(p, R, r * swell(float(p[1]))) for p, R, r in b["secs"][1:]]
        return sk

    def bark(self, b, pts, rad, sides, vper, v0, vs=None, e1=None, a0=0.0):
        if b["level"] == 0 and self.P.get("butt") and self.lod == "far":  # (a few rings on a stout bole: no spiral, or it shows as a twist)
            return bu.tube(self.mb, pts, rad, sides, self.K["bark"], vper, twist=0.0, ground=True, v0=v0, vs=vs, e1=e1, a0=a0)
        return super().bark(b, pts, rad, sides, vper, v0, vs=vs, e1=e1, a0=a0)

    def build_once(self):
        if self.P["kind"] == "comb":
            return bat.AlpineTree.build_once(self)
        return bw.WoodTree.build(self)


def species(name):
    return name.rsplit("_", 1)[0]


def kit(sp):
    if sp == "sugi":
        return dict(atlas=sp, bark=BARK, boughs=[BOUGHS[0]], sprays=SPRAYS, tips=[TIPS[0]], canopy=CANOPY, mass=MASS, side=SIDE, vper=bo.VPER, limits=LIMITS)
    return dict(atlas=sp, bark=BARK, boughs=BOUGHS, sprays=SPRAYS, tips=TIPS, canopy=CANOPY, mass=[CANOPY], vper=bo.VPER, limits=LIMITS)


def tree(name, suf=""):
    return SakuraTree(HABITS[name], LOD[suf], kit(species(name)))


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
            good = reach < REACH_OK[species(name)] and h0 <= h <= h1 and w0 <= max(sx, sz) <= w1
            print("%-18s height %.1f m  crown %.1f x %.1f m  below %.1f m nothing beyond %.2f m of the foot%s" % (
                name + suf, h, sx, sz, CLEAR, reach, "" if good else "   FAIL: size or clear bole"))
            ok = ok and good
    print("sakura trees checks passed" if ok else "sakura trees checks FAILED")
    return ok


def colours():
    for name in HABITS:
        c = bo.model_colour(name, species(name), LEAF_CELLS)[0]
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in c)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def render_row(names, out, res=(2400, 1300), gap=2.0, samples=24, az=-90, el=3.0, lens=85, fill=1.0, old=()):
    """A row of models side by side with a 1.8 m figure. old: names of the models these replace (build_more.py's
    sakura_, build_japan.py's cedar_), drawn with their own atlases."""
    import bpy
    bp.reset_scene()
    saved = bu.PLANTS
    bu.PLANTS = dict(saved, **PLANTS, **{n: ("sakura" if n.startswith("sakura") else "japan", None, 0) for n in old})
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
        bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.1, 0.13, 0.05, 1)  # (spring grass)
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
        render_row(row, os.path.join(PREV, "sakura_trees_lineup.png"), res=(3000, 1000))
        for sp in SPECIES:
            if not names or sp in names:
                render_row(["%s_1%s" % (sp, s) for s in LOD], os.path.join(PREV, sp + "_lods.png"), res=(1800, 1100))


if __name__ == "__main__":
    main()
