# build_rotorua_trees.py - Rotorua's (the Volcano stage's) trees at their real size, grown as build_oak.py grows the
# English woods' oaks: coast redwood (Sequoia sempervirens: sequoia_0..2), radiata pine (Pinus radiata: radiata_0..2)
# and kanuka (Kunzea robusta: kunzea_0..2). Three habits of each, each with two lighter twins of the same skeleton,
# NAME_mid and NAME_far, as the oaks have; drawn instanced near the trail (Scenery::treeLayer) and baked into the far
# impostors from the far twin. They replace build_rotorua.py's redwood_, radpine_ and kanuka_ (hand-placed boughs on a
# pole: spruce-like cones far off, lumpy pine crowns, flat kanuka cards).
#
# The skeletons are grown by build_oak.py's grow(), a Python port of EZ-Tree's branching model
# (https://github.com/dgreenheck/ez-tree, src/lib/tree.js), and meshed by build_woodtrees.py's WoodTree (several stems
# from one stool for the kanuka). EZ-Tree's evergreen presets (src/lib/presets/pine_small/medium/large.json) are one
# level of 82-100 limbs leaving the trunk at 110-129 degrees (out and down) from 16-29% of its height, the limbs
# shortening up the trunk into a cone. Where each habit here starts from them, and what was changed from reference
# photographs and why, is said at the habit. EZ-Tree is MIT licensed (Copyright (c) 2024 Daniel Greenheck; the full
# notice is in build_oak.py's and build_woodtrees.py's headers). Only the algorithm and the parameters' ideas are
# taken: none of EZ-Tree's images is used.
#
# The references (iNaturalist, New Zealand observations, CC BY / CC BY-SA / CC0; the stage's own sheet
# volcano-reference-photos.jpg: Whakarewarewa's redwood grove, the radiata forest, kanuka scrub by the steaming ground)
# are listed in game/assets/plants/CREDITS.md. What they show:
#   redwood   the 1901 grove: dead-straight columns 50-70 m, a flared foot, fibrous cinnamon bark in deep furrows;
#             clear of live limbs for half the height and more (dead grey stubs), then short limbs that droop and turn
#             up at their ends under flat sprays of dark yellow-green needles. In a grove the crowns are narrow, open
#             and ragged (sky between the limbs, gaps where limbs have died, some tops flattened or broken), not cones.
#   radiata   the plantation: straight grey-brown trunks in deep fissured plates, pruned clean low and self-pruned
#             above; heavy limbs in whorls angled up; a broad, uneven, round-topped crown (an old radiata loses its
#             cone) of dark green needles held in dense brushes ("foxtails") at the branch ends.
#   kanuka    several slender leaning stems from one base, grey-brown bark peeling in long strips; an airy crown of
#             tiny grey-green leaves in soft wispy sprays, clumped at the stems' tops, often flat-topped and spreading.
#
# The leaves and barks are our own, painted from the references with build_rotorua.py's brushes (each species an atlas
# in build_oak.py's layout: the bark strip at x 0-96, the leaf cells), the barks then given the Poly Haven scans
# (CC0) the old Rotorua trees' strips stand in for: metasequoia_bark (redwood), pine_bark (radiata),
# chinese_cedar_bark (kanuka's stringy bark), drawn full size close up (bark_strips.py).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_rotorua_trees.py              # textures + models + check
#     python3 -I tools/plants/build_rotorua_trees.py textures     # only the atlases
#     python3 -I tools/plants/build_rotorua_trees.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_rotorua_trees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_rotorua_trees.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_rotorua_trees.py previews     # the Cycles lineup and each species' weights
#     python3 -I tools/plants/build_rotorua_trees.py models sequoia_1 radiata   # a model's or a species' name narrows it
#
# Output (relative to the repo root):
#     game/assets/models/{sequoia,radiata,kunzea}_{0,1,2}{,_mid,_far}.glb
#     game/assets/plants/textures/{sequoia,radiata,kunzea}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/rotorua_trees_lineup.png, <species>_lods.png
#
# Conventions as build_oak.py: Y up, metres, origin at the base, one mesh / one primitive, material "plant:<atlas>",
# nothing but the trunk (or the stems) below 2.2 m (CLEAR), no card or branch below FLOOR. Fixed seeds:
# deterministic. Real height: the game must not stretch them.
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
import build_rotorua as brt  # noqa: E402  (the brushes: redwood sprays, radiata brushes, kanuka wisps; the barks' colours)
from build_plants import Canvas, finish_cards, rgb  # noqa: E402
from build_utah import _mix, finish_plant, paint_bark  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
CLEAR, LOD = bo.CLEAR, bo.LOD
SPECIES = ["sequoia", "radiata", "kunzea"]
BARK, BOUGHS, SPRAYS, TIPS, CANOPY = bo.BARK, bo.BOUGHS, bo.SPRAYS, bo.TIPS, bo.CANOPY
LEAF_CELLS = BOUGHS + SPRAYS + TIPS + [CANOPY]
# The bark strip stands for VPER metres up a 0.36 m trunk (build_oak.Oak.wood scales it by each limb's own girth).
VPER = {"sequoia": 4.0, "radiata": 4.0, "kunzea": 4.0}
SCAN = {"sequoia": "metasequoia_bark", "radiata": "pine_bark", "kunzea": "chinese_cedar_bark"}
LIMITS = {"": 4500, "_mid": 1200, "_far": 150}


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def bark_sequoia(cv, rng):
    # As build_rotorua.py's redwood: deep fibrous furrows, cinnamon to rust, weathered grey on the ridges' faces in
    # places; then the scan laid over it.
    paint_bark(cv, rng, BARK, rgb(48, 27, 20), rgb(114, 65, 44), rgb(164, 106, 74), 1.5, 0, 0.62, warm=rgb(138, 80, 50))
    bu.scan_bark(cv, BARK, SCAN["sequoia"], VPER["sequoia"], 2 * math.pi * 0.36)
    s = _sub(BARK)
    g = bp.smoothstep(0.6, 1.8, brt._noise(rng, BARK, 2.2, 1, sy=0.3))[..., None] * bp.smoothstep(0.0, 1.0, cv.hgt[s])[..., None] * 0.3
    cv.rgb[s] = cv.rgb[s] + (rgb(150, 128, 112) - cv.rgb[s]) * g


def bark_radiata(cv, rng):
    # Dark grey-brown in long fissured plates (build_rotorua.py's radiata), then the pine scan.
    paint_bark(cv, rng, BARK, rgb(36, 29, 26), rgb(98, 82, 70), rgb(146, 128, 110), 2.0, 0, 0.66, warm=rgb(118, 88, 66), plates=0.45)
    bu.scan_bark(cv, BARK, SCAN["radiata"], VPER["radiata"], 2 * math.pi * 0.36)
    bw._grey(cv, BARK, 0.25)  # (Poly Haven's pine is redder than a radiata's grey plates)


def bark_kunzea(cv, rng):
    # Grey-brown, stringy, peeling in long strips (build_rotorua.py's kanuka), then the stringy cedar scan, greyed:
    # kanuka bark is paler and greyer than a cedar's.
    paint_bark(cv, rng, BARK, rgb(66, 54, 46), rgb(140, 122, 104), rgb(192, 176, 156), 1.1, 0.15, 0.42, warm=rgb(154, 116, 86))
    bu.scan_bark(cv, BARK, SCAN["kunzea"], VPER["kunzea"], 2 * math.pi * 0.36)
    bw._grey(cv, BARK, 0.45)
    s = _sub(BARK)
    cv.rgb[s] = np.clip(_mix(cv.rgb[s], rgb(132, 118, 102) * np.ones(3, np.float32), 0.15), 0, 1)


def _rw_branchlet(cv, rng, rect, lit_hi=1.0):
    """A single redwood shoot seen close: a twig up the cell with flat sprays standing off it."""
    centre, heading = brt.bt._spine(rect, rng, 4.0)
    h = rect[3] - rect[1]
    for k in range(5):
        f = 0.1 + 0.8 * k / 4
        brt._spray(cv, rng, rect, centre(f), heading(f) + (1 if k % 2 else -1) * rng.uniform(0.7, 1.0), h * rng.uniform(0.3, 0.42) * (1.1 - 0.5 * f),
                   rng.uniform(0.3, lit_hi), float(k % 2))
    brt._spray(cv, rng, rect, centre(0.05), heading(0.1), h * 0.85, 0.8, 1.5)


def paint_sequoia(cv, rng):
    # Boughs and sprays: flat sprays either side of a twig, seen from above (the cards are laid level, or hang).
    for rect in BOUGHS + SPRAYS:
        brt.paint_rw_flat(cv, rng, rect)
    for rect in TIPS:
        _rw_branchlet(cv, rng, rect)
    brt.paint_rw_flat(cv, rng, CANOPY)


def _brush(cv, rng, rect, p, a, ln, lit, hb, r=28.0):
    """One radiata shoot's end, seen from the side: a stout grey-brown shoot from p along a, `ln` long, its last
    ~60% clothed in long needles (10-15 cm, in threes) swept forward round it: a dense, bushy foxtail brush, its
    tip a tight bud, the needles thinning back along the shoot."""
    d = bu._dir(a)
    e = p + d * ln
    bu._twig(cv, rng, p, e, 3.2, 1.8, rgb(78, 64, 52), rgb(112, 96, 72), nseg=4, wig=0.03)
    n = int(ln * 2.6)
    for layer in range(2):
        for k in range(n):
            f = 0.35 + 0.65 * (k + rng.random()) / n
            q = p + d * ln * f + rng.normal(0, 1.0, 2)
            spread = 1.25 - 0.75 * f  # (forward at the tip, splaying out further back)
            ang = a + rng.normal(0, spread)
            L = r * rng.uniform(0.75, 1.1) * (0.85 + 0.25 * math.sin(math.pi * f))
            t = q + bu._dir(ang) * L
            if not (bu._inside(t, rect, 3) and bu._inside(q, rect, 3)):
                continue
            c = brt._tri(brt.RAD, lit * (0.45 if layer == 0 else 1.0) * rng.uniform(0.55, 1.2)) * rng.uniform(0.9, 1.1)
            cv.capsule(q, t, 0.95, 0.45, c * 0.85, c * 1.12, hamp=0.9, rough=0.5, shade=0.12, hbase=hb + layer)
    cv.capsule(e, e + d * 4, 2.2, 1.2, rgb(130, 108, 70), rgb(150, 128, 84), hamp=1.2, rough=0.7, hbase=hb + 2.2)  # (the bud)


def paint_radiata(cv, rng):
    """A radiata branch end: a stout branch up the cell forking into shoots, each ending in a foxtail brush; the
    lower, older ones darker (shaded); a cone or two on the older wood."""
    for rect in BOUGHS + SPRAYS + TIPS + [CANOPY]:
        w, h = rect[2] - rect[0], rect[3] - rect[1]
        foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
        big = w > 400
        tip = rect in TIPS
        nshoot = 1 if tip else 7 if big else 5
        r = 34.0 if tip else 26.0 if big else 24.0
        mid = foot + bu._dir(rng.normal(0, 0.1)) * h * (0.05 if tip else 0.3)
        bu._twig(cv, rng, foot, mid, 5.5, 4.0, rgb(70, 58, 48), rgb(98, 82, 64), wig=0.03)
        shoots = []
        for k in range(nshoot):
            a = 0.0 if nshoot == 1 else (k / (nshoot - 1) - 0.5) * 2.0 + rng.normal(0, 0.1)
            ln = (h * 0.9 if tip else min(h * rng.uniform(0.4, 0.62), (w * 0.5 - r - 6) / max(abs(math.sin(a)), 0.25)))
            shoots.append((abs(a), a, ln))
        shoots.sort(key=lambda t: -t[0])  # (the outer, lower ones first: the upright middle ones stand before them)
        for i, (_, a, ln) in enumerate(shoots):
            lit = float(np.clip(0.35 + 0.6 * (1 - abs(a) / 1.2) + rng.normal(0, 0.12), 0.15, 1.0))
            bu._twig(cv, rng, mid, mid + bu._dir(a * 0.6) * ln * 0.35, 3.8, 3.0, rgb(74, 62, 50), rgb(104, 88, 66), wig=0.03)
            _brush(cv, rng, rect, mid + bu._dir(a * 0.6) * ln * 0.3, a, ln * 0.7, lit, 0.4 * i / max(len(shoots), 1), r)
        if not tip and rng.random() < 0.5:  # a cone, lop-sided as a radiata's, on the old wood
            c = mid + rng.normal(0, 4, 2)
            cv.capsule(c, c + bu._dir(rng.uniform(2.2, 3.4)) * 16, 7.5, 5.0, rgb(104, 82, 58), rgb(140, 112, 78), hamp=2.0, rough=0.8, hbase=1.5)


def paint_kunzea(cv, rng):
    """Kanuka's sprays: fine forking twigs from the cell's foot, wiry and grey-brown, with tiny leaves in loose
    wisps along their outer parts and at every end: fine-grained and see-through (the references: a soft grey-green
    haze of twigs and leaves, sky through it), not a filled clump."""
    for rect in BOUGHS + SPRAYS + TIPS + [CANOPY]:
        foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
        h, w = rect[3] - rect[1], rect[2] - rect[0]
        n = 6 if w > 400 else 4 if rect not in TIPS else 3
        angs = np.linspace(-0.55, 0.55, n) * (w / h) ** 0.5 + rng.normal(0, 0.12, n)  # (upright plumes, ragged-topped)
        top = rect[1] + 0.3 * h
        for a in angs:
            segs, tips = [], []
            brt._grow(rng, rect, foot.copy(), a, h * rng.uniform(0.5, 0.95), 3.2, 0, KN_AIRY, segs, tips)
            for p0, q, w0, w1, depth in segs:
                c = _mix(rgb(72, 58, 46), rgb(120, 100, 80), rng.random())
                cv.capsule(p0, q, w0 * 0.45, w1 * 0.45, c * 0.9, c, hamp=1.2, rough=0.8, shade=0.25, hbase=1 - 0.3 * depth)
            for p0, q, w0, w1, depth in segs:
                if depth >= 2 and rng.random() < 0.5:
                    brt.kn_leaves(cv, rng, rect, (p0 + q) / 2, math.atan2(q[0] - p0[0], -(q[1] - p0[1])), 3, 2.0, 0.3 + 0.35 * rng.random())
            for p0, a0, depth in tips:
                lit = float(np.clip(0.75 - 0.5 * (p0[1] - top) / h + rng.normal(0, 0.15), 0.2, 1))
                for k in range(4):  # (a wisp: the leaves strung along the last few cm of the shoot)
                    brt.kn_leaves(cv, rng, rect, p0 - bu._dir(a0) * 4 * k, a0, 3, 2.0, lit)


# Kanuka's sprays: build_rotorua.py's twig, forking less (an airy wisp, the sky through it, as in the references),
# not filling an oval.
KN_AIRY = dict(brt.KN_TWIG, step=7.0, branch=(0.45, 0.35, 0.25), oval=False, wig=0.15, fork=(0.25, 0.6), extra=2.0)

PAINT = {"sequoia": (bark_sequoia, paint_sequoia, 9301), "radiata": (bark_radiata, paint_radiata, 9402), "kunzea": (bark_kunzea, paint_kunzea, 9503)}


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


def whorl_limbs(seed, n, lo, hi, ang, klen, krad, gaps=0.0, jitter=0.03, az0=0.0):
    """Limbs given by hand to grow(): n of them between `lo` and `hi` up the trunk, around it by the golden angle,
    their angle off the trunk (degrees) and length factor going from (bottom, top), `gaps`: the share missing (died)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        u = (i + rng.uniform(0.2, 0.8)) / n
        if rng.random() < gaps * (1 - 0.6 * u):
            continue
        start = min(0.995, lo + (hi - lo) * u + rng.normal(0, jitter))
        a = _mix(ang[0], ang[1], u) + rng.normal(0, 7)
        k = _mix(klen[0], klen[1], u) * rng.uniform(0.7, 1.25)
        out.append((start, a, math.degrees(az0) + i * 137.5 + rng.normal(0, 18), k, krad * rng.uniform(0.8, 1.15)))
    return out


# ---- coast redwood: from EZ-Tree's pine_large (one level of ~100 limbs at 129 degrees from 29% up a 65-unit
# trunk, force +0.009). Changed: a real 50-66 m trunk (EZ-Tree's 65 units are 15.7 m), as stout as a 1901 grove tree
# (0.75-1.0 m radius at the foot, flaring), hardly kinked; the limbs from 48-56% up only (a grove's redwoods are clear
# for half their height and more), fewer (28-36: a quarter die and leave gaps, sky through the crown), much shorter
# (3-5 m, so the crown is a narrow column 8-11 m across, not a cone), leaving at 95-110 degrees (out and a little
# down) and sinking further before their branchlets turn up (fscale > 0 on the limbs, up_bias on the branchlets); a
# second level of branchlets carrying the flat sprays, laid nearly level (flat, card_lift) with some hanging.
def sequoia(seed, h, r, lo, n, gaps, klen, top_k=0.6, broken=False):
    return habit(
        seed=seed, levels=2, length=[h - 2.5, 3.0, 1.3], radius=[r, 0.13, 0.55], sections=[16, 4, 1], segments=[10, 4, 3],
        children=[0, 5], leader=0.5, angle=[0, 100, 58], start=[0, lo, 0.2], taper=[0.93, 0.8, 0.8], gnarl=[0.008, 0.09, 0.14], twist=[0.0, 0.0, 0.0],
        limbs=whorl_limbs(seed, n, lo, 0.985, (106, 72), klen, 1.0, gaps=gaps),
        fscale=[-1.0, 1.6, -1.2], up_bias=[0, 0.0, 0.35], flare=0.55, vary=0.2, floor=12.0,
        leaves=dict(count=5, start=0.15, angle=50, size=(1.2, 1.7), tips=0.15, boughs=0.45, bent=0.0), flat=0.85, hang=0.3, card_lift=(0.1, 0.2),
        mid_card=1.6, mid_second=0.5, far_tiers=9, top_k=top_k, broken=broken, kind="column")


# ---- radiata pine: from EZ-Tree's pine_medium (82 limbs at 110 degrees, a 50-unit trunk, force -0.003), made a
# plantation radiata: 30-38 m, pruned and self-pruned clean to about 55% of the height; the limbs in whorls (five or
# six to a whorl as a radiata's are, here 18-24 limbs in all), heavy and angled UP (45-65 degrees, not down: radiata's
# limbs rise), the lower ones long (6-8 m) so the crown is broad and round-topped, not a cone; three levels (limbs,
# branches, twigs) with the needles in brushes only at the twigs' ends (leaves start 0.55).
def radiata(seed, h, r, lo, n, klen, lean=(0.0, 0.0)):
    return habit(
        seed=seed, levels=3, length=[h * 0.86, 4.4, 2.2, 1.1], radius=[r, 0.28, 0.5, 0.5], sections=[12, 4, 2, 1], segments=[9, 5, 3, 3],
        children=[0, 3, 3], leader=0.6, angle=[0, 55, 50, 40], start=[0, lo, 0.35, 0.3], taper=[0.88, 0.75, 0.7, 0.8], gnarl=[0.012, 0.13, 0.18, 0.15],
        twist=[0.0, 0.1, 0.0, 0.0], limbs=whorl_limbs(seed, n, lo, 0.97, (62, 30), klen, 1.0, gaps=0.1, jitter=0.015),
        fscale=[-2.0, -2.5, -0.6, 0.6], up_bias=[0, 0.0, 0.35, 0.3], flare=0.35, vary=0.18, lean=lean, floor=14.0,
        leaves=dict(count=4, start=0.45, angle=40, size=(1.5, 2.0), tips=0.1, boughs=0.7, bent=0.0), flat=0.4, hang=0.05, card_lift=(0.45, 0.3),
        mid_card=1.5, mid_second=0.7, far_tiers=5, kind="pine")


# ---- kanuka: from EZ-Tree's aspen_medium (build_woodtrees.py's silver birch: a long slender trunk, two levels of
# branches), as several stems from one stool, each leaning out and crooked (gnarl .12 on the stems against aspen's
# .05); short limbs from 55% up the stems, rising (fscale < 0) then spreading, so that the crowns meet in a broad,
# flat-topped mass; small sprays of fine leaves along the twigs' outer halves; light and airy (fewer cards, gaps).
def kunzea(seed, h, stems, spread=1.0):
    return habit(
        seed=seed, levels=3, length=[h, 2.6 * spread, 1.3, 0.8], radius=[0.12, 0.62, 0.6, 0.55], sections=[7, 4, 2, 1], segments=[6, 4, 3, 3],
        children=[4, 3, 2], angle=[0, 40, 50, 45], leader=0.5, start=[0, 0.62, 0.25, 0.2], taper=[0.7, 0.7, 0.7, 0.8], gnarl=[0.12, 0.25, 0.25, 0.18],
        twist=[0.05, 0.1, 0.0, 0.0], limb_ang=(48, 24), limb_len=(0.9, 0.6), fscale=[-2.5, -2.5, 0.6, 1.0], up_bias=[0, 0.0, 0.3, 0.2],
        flare=0.08, vary=0.25, floor=4.0, stems=stems,
        leaves=dict(count=4, start=0.3, angle=45, size=(0.55, 0.8), tips=0.35, boughs=0.2, bent=0.15), flat=0.25, hang=0.3, card_lift=(0.5, 0.3),
        mid_card=1.0, mid_second=0.5, far_card=1.4, far_every=3, kind="kanuka")


def _stem(at, seed, lean, h, r):
    return dict(at=at, seed=seed, lean=lean, length=[h * 0.82, 2.6, 1.3, 0.8], radius=[r, 0.62, 0.6, 0.55])


HABITS = {
    # The tall straight grove tree, 58 m, its crown the top 45%.
    "sequoia_0": sequoia(9311, 58.0, 0.86, 0.52, 36, 0.22, (1.15, 0.45)),
    # A slimmer, shorter one, 50 m, a higher, thinner crown with more gaps.
    "sequoia_1": sequoia(9322, 50.0, 0.72, 0.56, 30, 0.3, (1.0, 0.45)),
    # The giant, 66 m, stout, its top flattened where the leader broke long ago.
    "sequoia_2": sequoia(9333, 66.0, 1.0, 0.5, 38, 0.25, (1.25, 0.55), broken=True),
    # Plantation radiata: 34 m, round-topped; 30 m, leaning a little; 38 m, broad and flat-topped.
    "radiata_0": radiata(9411, 34.0, 0.42, 0.6, 18, (1.25, 0.5)),
    "radiata_1": radiata(9422, 30.0, 0.36, 0.58, 16, (1.15, 0.55), lean=(0.04, 1.2)),
    "radiata_2": radiata(9433, 38.0, 0.48, 0.62, 18, (1.4, 0.75)),
    # Kanuka: three stems to 7 m; four to 10 m; five to 13 m, the tallest stand's.
    "kunzea_0": kunzea(9511, 7.0, [_stem((0.15, 0.05), 9512, 0.14, 7.0, 0.09), _stem((-0.12, 0.1), 9513, 0.2, 6.2, 0.08),
                                   _stem((0.0, -0.15), 9514, 0.18, 6.6, 0.08)], spread=0.8),
    "kunzea_1": kunzea(9521, 10.0, [_stem((0.2, 0.0), 9522, 0.2, 10.0, 0.12), _stem((-0.15, 0.15), 9523, 0.18, 9.0, 0.1),
                                    _stem((-0.1, -0.2), 9524, 0.24, 9.4, 0.1), _stem((0.05, 0.22), 9525, 0.24, 8.0, 0.08)]),
    "kunzea_2": kunzea(9531, 13.0, [_stem((0.25, 0.0), 9532, 0.16, 13.0, 0.15), _stem((-0.2, 0.18), 9533, 0.22, 12.0, 0.13),
                                    _stem((-0.12, -0.25), 9534, 0.26, 11.5, 0.12), _stem((0.12, 0.3), 9535, 0.2, 10.0, 0.1),
                                    _stem((0.3, -0.2), 9536, 0.26, 9.0, 0.09)], spread=1.2),
}
for _n, _P in HABITS.items():
    if _P["kind"] == "kanuka":
        for _s in _P["stems"]:
            _s["length"] = [_s["length"][0], 2.6 * (1.2 if _n == "kunzea_2" else 0.8 if _n == "kunzea_0" else 1.0), 1.3, 0.8]

# Sizes the check holds them to: (height, crown width) ranges.
SIZE_OK = {"sequoia": ((46, 70), (6, 14)), "radiata": ((27, 41), (9, 19)), "kunzea": ((6, 15.5), (4, 13))}


class RotoruaTree(bw.WoodTree):
    """WoodTree, with what these need: a redwood whose broken top ends in a few upturned limbs; the far twin of a
    conifer as cards along its limbs (a column of layers, not a ball), the mid twin a card or two per branch."""

    def skeleton(self, P):
        sk = super().skeleton(P)
        # build_oak.Oak.wood lays the root flare's rings up to 1.5 m along the first section: a stem whose first
        # section is shorter grew a straight sleeve past its bend. Its rings up to 1.6 m are merged into one section.
        for b in sk:
            if b["level"] == 0 and len(b["secs"]) > 3:
                s0 = b["secs"][0][0]
                k = 1
                while k < len(b["secs"]) - 2 and float(np.linalg.norm(b["secs"][k][0] - s0)) < 1.6:
                    k += 1
                b["secs"] = [b["secs"][0]] + b["secs"][k:]
        if P.get("broken"):  # the leader broke at 88%: no trunk above, the top limbs turning up to make a flat crown
            trunk = sk[0]
            cut = int(len(trunk["secs"]) * 0.88)
            top_y = trunk["secs"][cut][0][1]
            trunk["secs"] = trunk["secs"][:cut + 1]
            keep = [i for i, b in enumerate(sk) if not (b["level"] == 1 and b["secs"][0][0][1] > top_y)]
            sk = _prune(sk, keep)
        return sk

    def build(self):
        P = self.P
        if self.lod != "far" or P["kind"] == "kanuka":
            return self.fit()
        # The far twin: the trunk as a few rings, then the crown as tiers of upright cards (three to a tier, 60
        # degrees apart round the trunk), each as wide as the crown is there and offset a little as its limbs are:
        # a column of ragged layers from any side, never a card edge on. Then the spare budget on the longest limbs.
        rng, sk, LIM = self.rng, self.sk, self.K["limits"]["_far"]
        for b in sk:
            if b["level"] == 0:
                n = len(b["secs"]) - 1
                self.wood(b, 5, keep=sorted({0, n // 3, (2 * n) // 3, n}))
        spots = np.array([lf[0] for b in sk for lf in b["leaves"]])
        lo, hi = float(spots[:, 1].min()), float(spots[:, 1].max())
        tiers = P.get("far_tiers", 7)
        step = (hi - lo) / tiers
        for t in range(tiers):
            y0, y1 = lo + t * step - 0.15 * step, lo + (t + 1) * step + 0.35 * step
            band = spots[(spots[:, 1] >= y0) & (spots[:, 1] <= y1)]
            if len(band) < 3:
                continue
            cx, cz = band[:, 0].mean(), band[:, 2].mean()
            rad = float(np.percentile(np.hypot(band[:, 0] - cx, band[:, 2] - cz), 85)) + 0.9
            az = rng.uniform(0, math.pi)
            for k in range(3):
                if len(self.mb.tris) + 2 > LIM:
                    break
                a = az + k * math.pi / 3
                side = np.array([math.cos(a), 0.0, math.sin(a)])
                base = np.array([cx, y0, cz]) + side * rng.normal(0, 0.12 * rad)
                h = (y1 - y0) * rng.uniform(1.0, 1.15)
                rect = CANOPY if rng.random() < 0.4 else BOUGHS[int(rng.integers(len(BOUGHS)))]
                n = bo.unit(np.cross(side, bo.UP))
                bu.card(self.mb, rng, base, bo.UP, side, h, 2 * rad, rect, self.cn, 0.0, n)
        return self.mb


def _fit(self):
    """Build; if over the budget, build again with fewer twigs (every k-th dropped, the same ones at any weight),
    until it fits: thinning the crown evenly rather than cutting a side of it off."""
    full = self.sk
    lim = self.K["limits"][{"full": "", "mid": "_mid", "far": "_far"}[self.lod]]
    L = self.P["levels"]
    lv = L if self.lod == "full" or L < 3 else L - 1  # (the mid twin of a three-level tree: whole branches go, twigs and all)
    twigs = [i for i, b in enumerate(full) if b["level"] == lv]
    order = sorted(twigs, key=lambda i: (i * 2654435761) % 1000003)  # (a fixed shuffle)
    for drop in [0.0] + [0.04 * k for k in range(1, 25)]:
        gone = set(order[:int(len(order) * drop)])
        self.sk = _prune(full, [i for i in range(len(full)) if i not in gone]) if gone else full
        self.rng = np.random.default_rng(self.P["seed"] * 7 + {"full": 0, "mid": 1, "far": 2}[self.lod])
        self.mb = bp.MeshBuilder()
        mb = bw.WoodTree.build(self)
        if len(mb.tris) <= lim:
            break
    self.sk = full
    return mb


RotoruaTree.fit = _fit


def _prune(sk, keep):
    """The skeleton with only the branches `keep` and their descendants re-indexed (a removed limb takes its own)."""
    keep = set(keep)
    for i, b in enumerate(sk):
        if i not in keep:
            continue
        p = b["parent"]
        while p >= 0 and p in keep:
            p = sk[p]["parent"]
        if p >= 0:  # an ancestor was removed
            keep.discard(i)
    order = sorted(keep)
    idx = {o: k for k, o in enumerate(order)}
    out = []
    for o in order:
        b = dict(sk[o])
        b["parent"] = idx.get(b["parent"], -1) if b["parent"] >= 0 else -1
        b["kids"] = [idx[k] for k in b["kids"] if k in idx]
        out.append(b)
    return out


def species(name):
    return name.rsplit("_", 1)[0]


def kit(sp):
    return dict(atlas=sp, bark=BARK, boughs=BOUGHS, sprays=SPRAYS, tips=TIPS, canopy=CANOPY, vper=VPER[sp], limits=LIMITS)


def tree(name, suf=""):
    return RotoruaTree(HABITS[name], LOD[suf], kit(species(name)))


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
    print("rotorua trees checks passed" if ok else "rotorua trees checks FAILED")
    return ok


def colours():
    for name in HABITS:
        c = bo.model_colour(name, species(name), LEAF_CELLS)[0]
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in c)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def _extent(name):
    j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
    acc = j["accessors"][j["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    return acc["min"], acc["max"]


def render_row(names, out, res=(2400, 1300), gap=2.0, samples=24, az=-90, el=3.0, lens=85):
    import bpy
    bp.reset_scene()
    saved = bu.PLANTS
    bu.PLANTS = dict(saved, **PLANTS, **brt.PLANTS) if hasattr(brt, "PLANTS") else dict(saved, **PLANTS)
    try:
        x, obs = 0.0, []
        bu.human(x, -1.0)
        x += 1.5
        for name in names:
            lo, hi = _extent(name)
            x += -lo[0] + gap
            obs += bu.load_model(name, x=x)
            x += hi[0]
        bpy.context.view_layer.update()
        sc = bu.stage(res, samples=samples)
        bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.16, 0.09, 0.05, 1)
        lo, hi = bu.bounds(obs)
        bu.aim(sc, [-1.5, -1.0, 0.0], [x + 0.5, 1.0, hi[2]], az, el, lens=lens, fill=1.0)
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
        render_row(row, os.path.join(PREV, "rotorua_trees_lineup.png"))
        for sp in SPECIES:
            if not names or sp in names:
                render_row(["%s_1%s" % (sp, s) for s in LOD], os.path.join(PREV, sp + "_lods.png"), res=(1800, 1100))


if __name__ == "__main__":
    main()
