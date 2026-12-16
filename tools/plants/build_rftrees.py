# build_rftrees.py - the Rainforest's trees at their real size, grown as build_oak.py grows the English woods' oaks
# (a Python port of EZ-Tree's branching: build_oak.grow, meshed by build_oak.Oak at three weights), for the
# Caribbean lowland rainforest of Costa Rica (La Selva, Sarapiqui), which the Rainforest stage stands for:
#
#   gavilan_0/1   gavilán, Pentaclethra macroloba: the commonest canopy tree of the Caribbean lowlands (15-30% of the
#                 canopy trees there; "you can't walk 50 m at La Selva without passing one"). 25-35 m, a rounded,
#                 dense crown of a feathery look (bipinnate leaves 20-40 cm, 10-20 pairs of pinnae, each of 8-20
#                 pairs of tiny leaflets), grey-brown rough bark, "well-developed, spreading" buttresses with age.
#                 _0 a straight bole clear to 14 m under a rounded crown; _1 an old tree forked at 11 m, broader.
#   virola_0      fruta dorada, Virola koschnyi: 30-45 m, the bole straight and cylindrical in its upper two thirds,
#                 "heavy buttresses of 1.0 to 3.0 m" in its lower third, branches spread horizontally in tiers from
#                 a strong single axis (monopodial), a wide flat crown; simple, alternate, obovate to lanceolate
#                 leaves, pointed; reddish-brown bark with small vertical fissures, mottled pale with lichens.
#   ceiba_0/1     kapok, Ceiba pentandra: the emergent above the canopy (to 50-60 m; here 46 and 41 m), a very
#                 tall straight smooth grey trunk, great plank buttresses running out along the ground, and a few
#                 massive near-level limbs in an open umbrella crown; palmate leaves of 5-9 leaflets up to 20 cm.
#   almendro_0    almendro, Dipteryx oleifera (D. panamensis): emergent, to 40-55 m, a trunk over 2 m through
#                 standing on massive buttresses that reach 3-5 m from it, an umbrella crown; pinnate leaves of
#                 5-9 alternate, leathery, glossy dark green leaflets 5-15 cm; grey-brown, thick, furrowed bark;
#                 moss and epiphytes (bromeliads, bird's-nest ferns) on its limbs, as on any old emergent here.
#
# Facts from: costa-rica-tree-atlas.vercel.app (trees/gavilan, trees/almendro); Flora Costaricensis (Ceiba
# pentandra: to 70 m, buttressed, leaves palmate, 5-9 leaflets to 20 cm); osa-arboretum.org (Ceiba pentandra: to
# 60 m, "buttress roots ... often large and spectacular"); USDA Forest Service, Tropical Tree Seed Manual (Virola
# koschnyi: 30-45 m, buttresses 1-3 m, "branches spread horizontally over a strong monopodial axis, forming a wide,
# flat crown"); en.wikipedia.org Dipteryx oleifera (to 55 m, emergent). Reference photographs (Wikimedia Commons;
# not shipped, listed in game/assets/plants/CREDITS.md; a contact sheet in the project's files,
# trees/refs/rainforest/contact-sheet.jpg).
#
# These replace the old jungle_0..2, kapok_0/1 (build_wild.py) and rfgiant_0 (build_rainforest.py), which the game
# stretched up 1.8-2x: the kapok's crown had a seam down it, the giant's crown was a hollow ball of cards, a jungle
# tree had shrubs floating by its foot, and their buttresses were plates stood against a tube. Here a buttressed
# bole is one surface (Rainforest.bole): each ring round the foot of the trunk is the trunk's circle with the fins
# grown out of it, filleted into it, thinning and running out along the ground, so that a buttress meets the trunk
# as wood grows, not at an edge; and the bark is laid ring by ring at the ring's own girth, so it neither smears
# along a fin nor jumps at the top of the buttresses.
#
# EZ-Tree is MIT licensed (only its algorithm is used, in build_oak.grow: see build_woodtrees.py for the notice):
#     Copyright (c) 2024 Daniel Greenheck. Permission is hereby granted, free of charge, to any person obtaining a
#     copy of this software ... THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND. (MIT License)
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_rftrees.py              # textures + models + check + previews
#     python3 -I tools/plants/build_rftrees.py textures     # only the atlases
#     python3 -I tools/plants/build_rftrees.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_rftrees.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_rftrees.py previews     # the Cycles lineup (slow: the trees are big)
#     python3 -I tools/plants/build_rftrees.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_rftrees.py review DIR   # review renders (lineup, feet, crowns from below) into DIR
#     python3 -I tools/plants/build_rftrees.py models ceiba # a model's or a species' name narrows it
#
# Output (relative to the repo root):
#     game/assets/models/{gavilan_0,gavilan_1,virola_0,ceiba_0,ceiba_1,almendro_0}{,_mid,_far}.glb
#     game/assets/plants/textures/{gavilan,virola,ceiba,almendro}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/rftrees_lineup.png
#
# Conventions as build_oak.py: Y up, metres, origin at the base, one mesh / one primitive, material "plant:<atlas>",
# nothing but the trunk (and its buttresses) below 2.2 m, no card or branch below 3.4 m. Fixed seeds: deterministic.
# These models are at their real height: the game must not stretch them.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_oak as bo  # noqa: E402
import build_woodtrees as bw  # noqa: E402  (the leaf painters, the spray dresser)
from build_plants import Canvas, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import _mix, finish_plant, paint_bark  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
CLEAR, FLOOR, LOD = bo.CLEAR, bo.FLOOR, bo.LOD
SPECIES = ["gavilan", "virola", "ceiba", "almendro"]  # (the atlases' names, and the models' prefixes)

# The atlases are laid out as the oak's (bark strip at x 0-96, the leaf cells the twig's foot at the bottom centre),
# but for the almendro's second tip cell, which holds an epiphyte: a tank bromeliad on a limb.
BARK, BOUGHS, SPRAYS, TIPS, CANOPY, VPER = bo.BARK, bo.BOUGHS, bo.SPRAYS, bo.TIPS, bo.CANOPY, bo.VPER
LEAF_CELLS = BOUGHS + SPRAYS + TIPS + [CANOPY]
EPI = TIPS[1]
CIRC = 2 * math.pi * 0.36  # the girth the strip's width stands for at VPER (as Oak.wood's vper = VPER * r / 0.36)
# The Poly Haven scan (CC0) laid over each species' painted bark, and drawn full size near the camera
# (bark_strips.py): the nearest in character there is.
SCANS = {"gavilan": "tree_bark_03", "virola": "japanese_hackberry_bark", "ceiba": "chinese_hackberry_bark",
         "almendro": "trident_maple_bark"}
LIMITS = {"gavilan": {"": 5000, "_mid": 1200, "_far": 150}, "virola": {"": 5000, "_mid": 1200, "_far": 150},
          "ceiba": {"": 6500, "_mid": 1400, "_far": 170}, "almendro": {"": 6500, "_mid": 1400, "_far": 170}}
# (the emergents a little more: they are few, one canopy tree in ten, and their buttresses are the trail's landmarks)


def kit(atlas, **more):
    k = dict(atlas=atlas, bark=BARK, boughs=BOUGHS, sprays=SPRAYS, tips=TIPS, canopy=CANOPY, vper=VPER, limits=LIMITS[atlas])
    k.update(more)
    return k


KITS = {"gavilan": kit("gavilan"), "virola": kit("virola"), "ceiba": kit("ceiba"), "almendro": kit("almendro", tips=[TIPS[0]])}


# ----------------------------------------------------------------------------------------------
# painting: the leaves (each "leaf" here a whole compound leaf, laid by build_woodtrees.dress along the shoots)
# ----------------------------------------------------------------------------------------------
def _pal(rng, cols, tier):
    c = cols[int(rng.integers(len(cols)))] * rng.uniform(0.9, 1.08)
    return np.clip(c * tier, 0, 1)


GAV = [rgb(86, 136, 40), rgb(104, 150, 46), rgb(72, 120, 38), rgb(120, 160, 54)]  # (light, feathery: refs 17-24)
GAV_YOUNG = rgb(150, 112, 84)  # the new leaves hang pink-brown at the shoots' ends
VIR = [rgb(44, 82, 34), rgb(56, 94, 38), rgb(38, 72, 32)]   # dark and glossy
CEI = [rgb(70, 112, 44), rgb(84, 124, 50), rgb(62, 102, 42)]
ALM = [rgb(40, 76, 30), rgb(50, 88, 36), rgb(34, 66, 30)]   # dark, leathery, glossy
STALK = rgb(96, 104, 50)


def _dir(ang):
    return np.array([math.sin(ang), -math.cos(ang)])


def gavilan_leaf(cv, rng, p, ang, ln, tier, young, hb, au=None):
    """A bipinnate leaf from p along ang: a rachis with 10-14 pairs of pinnae swept forward, each a comb of tiny
    leaflets (a narrow, finely toothed blade at this size), the newest leaves pink-brown and hanging limp."""
    col = _pal(rng, GAV, tier)
    if young:
        col = _mix(col, GAV_YOUNG * tier, young)
    p = np.asarray(p, float)
    a = ang + rng.normal(0, 0.08)
    end = p + _dir(a) * ln
    cv.capsule(p, end, 0.55, 0.4, STALK * tier, STALK * tier, hamp=0.4, rough=0.6, shade=0.1, hbase=hb)
    n = int(rng.integers(10, 15))
    for i in range(n):
        f = 0.12 + 0.86 * (i + 0.5) / n
        q = p + (end - p) * f
        pl = ln * 0.34 * (0.55 + 0.45 * math.sin(math.pi * min(1.0, f * 1.15)))
        for sg in (-1, 1):
            pa = a + sg * rng.uniform(1.0, 1.25)
            bw.blade(cv, rng, q, pa, pl, col * rng.uniform(0.92, 1.06), hw=0.13, peak=0.7, full=0.5, tip=0.2, nv=int(rng.integers(9, 13)), shear=0.0,
                     tooth=0.55, vein=0.0, curl=rng.normal(0, 0.05), rough=0.5, hbase=hb)


def virola_leaf(cv, rng, p, ang, ln, tier, young, hb, au=None):
    col = _pal(rng, VIR, tier)
    b = bw._stalk(cv, p, ang, 0.08 * ln, STALK * tier * 0.8, hbase=hb)
    bw.blade(cv, rng, b, ang, 0.92 * ln, col, hw=rng.uniform(0.19, 0.23), peak=1.25, full=0.8, tip=0.45, nv=int(rng.integers(10, 14)), shear=0.6,
             vein=0.08, curl=rng.normal(0, 0.06), rough=rng.uniform(0.28, 0.36), hbase=hb)


def ceiba_leaf(cv, rng, p, ang, ln, tier, young, hb, au=None):
    """Palmate: five to seven narrow leaflets spread like a hand from the end of a long stalk."""
    col = _pal(rng, CEI, tier)
    c = bw._stalk(cv, p, ang + rng.normal(0, 0.1), 0.36 * ln, STALK * tier, w=0.6, hbase=hb)
    n = int(rng.integers(5, 8))
    spread = rng.uniform(1.15, 1.45)
    for i in range(n):
        u = (i / (n - 1)) * 2 - 1
        # (each leaflet on its own short stalk, narrow, pointed, drooping a little: they don't touch)
        b = c + _dir(ang + u * spread) * 0.04 * ln
        bw.blade(cv, rng, b, ang + u * spread + rng.normal(0, 0.05), 0.66 * ln * (1 - 0.35 * u * u), col * rng.uniform(0.94, 1.05), hw=0.12, peak=1.15,
                 full=0.8, tip=0.5, nv=9, shear=0.7, vein=0.08, curl=rng.normal(0, 0.08) + 0.06 * u, rough=0.42, hbase=hb)


def almendro_leaf(cv, rng, p, ang, ln, tier, young, hb, au=None):
    """Pinnate: five to nine alternate leaflets, elliptic and leathery, on a winged rachis, one at the end."""
    col = _pal(rng, ALM, tier)
    p = np.asarray(p, float)
    end = p + _dir(ang) * ln * 0.78
    cv.capsule(p, end, 0.6, 0.45, STALK * tier * 0.85, STALK * tier * 0.85, hamp=0.4, rough=0.6, shade=0.1, hbase=hb)
    n = int(rng.integers(5, 9))
    side = 1 if rng.random() < 0.5 else -1
    for i in range(n - 1):
        side = -side
        f = 0.15 + 0.85 * (i + 0.5) / (n - 1)
        q = p + (end - p) * f
        bw.blade(cv, rng, q, ang + side * rng.uniform(0.75, 1.0), 0.36 * ln, col * rng.uniform(0.93, 1.06), hw=0.24, peak=0.95, full=0.9, tip=0.3,
                 nv=7, shear=0.7, vein=0.07, curl=rng.normal(0, 0.06), rough=0.28, hbase=hb)
    bw.blade(cv, rng, end, ang, 0.36 * ln, col, hw=0.24, peak=0.95, full=0.9, tip=0.3, nv=7, shear=0.7, vein=0.07, rough=0.28, hbase=hb)


def _none(*a, **k):
    pass


# Each species' arrangement for build_woodtrees.dress: the leaves (compound ones whole) alternate along the shoots,
# `pitch` leaf lengths apart, `off` radians out from the shoot.
PAINT = {
    "gavilan": dict(leaf=gavilan_leaf, arr="alt", pitch=0.28, off=(0.55, 0.95), weep=0.15, twig=(rgb(78, 70, 60), rgb(104, 94, 78)), shoot=rgb(110, 116, 60),
                    extra=_none, extra_at=0.0, young=0.12),
    "virola": dict(leaf=virola_leaf, arr="alt", pitch=0.3, off=(0.8, 1.2), weep=0.1, twig=(rgb(86, 62, 50), rgb(112, 84, 64)), shoot=rgb(96, 100, 56),
                   extra=_none, extra_at=0.0, young=0.0),
    "ceiba": dict(leaf=ceiba_leaf, arr="alt", pitch=0.28, off=(0.5, 1.0), weep=0.0, twig=(rgb(96, 100, 92), rgb(120, 124, 110)), shoot=rgb(104, 118, 62),
                  extra=_none, extra_at=0.0, young=0.0),
    "almendro": dict(leaf=almendro_leaf, arr="alt", pitch=0.3, off=(0.6, 1.0), weep=0.05, twig=(rgb(84, 72, 60), rgb(110, 96, 78)), shoot=rgb(90, 98, 52),
                     extra=_none, extra_at=0.0, young=0.0),
}
# (leaf length in pixels in the bough cells, as the oak's 33: the leaves about 1.5x life at these trees' card sizes)
LEAF_PX = {"gavilan": 46.0, "virola": 26.0, "ceiba": 46.0, "almendro": 40.0}


def bromeliad(cv, rng, rect):
    """A tank bromeliad (Guzmania / Aechmea, on every old limb here) seen from the side, sitting in moss: a rosette
    of stiff strap leaves arching out of a vase, a red bract spike in some."""
    x0, y0, x1, y1 = rect
    w, h = x1 - x0, y1 - y0
    foot = np.array([(x0 + x1) * 0.5, y1 - 0.18 * h])
    for k in range(160):  # a cushion of moss and caught litter it sits in
        q = foot + np.array([rng.normal(0, 0.15 * w), abs(rng.normal(0, 0.05)) * h])
        cv.capsule(q, q + rng.normal(0, 5, 2), 7, 6, rgb(70, 84, 38) * rng.uniform(0.6, 1.0), rgb(98, 100, 48) * rng.uniform(0.8, 1.1), hamp=1.0, rough=0.9,
                   shade=0.35)
    leaves = []
    for k in range(17):
        a = rng.uniform(-1.35, 1.35)
        leaves.append((abs(a), a))
    leaves.sort(reverse=True)  # the outer (lower) leaves first, the upright ones over them
    for _, a in leaves:
        L = h * rng.uniform(0.5, 0.74) * (1 - 0.25 * abs(a))
        tier = rng.uniform(0.7, 1.05)
        col = _mix(rgb(70, 112, 44), rgb(126, 148, 60), rng.random()) * tier
        bw.blade(cv, rng, foot, a, L, col, hw=0.08, peak=0.5, full=0.4, tip=0.15, nv=4, shear=0.0, vein=0.0, curl=a * 0.35, rough=0.35, hbase=1.0)
    for k in range(5):  # Guzmania's flower spike: a short head of red bracts in the middle
        q = foot + np.array([rng.normal(0, 0.02 * w), -(0.12 + 0.05 * k) * h])
        bw.blade(cv, rng, q, rng.normal(0, 0.5), 0.14 * h, rgb(196, 52, 40) * rng.uniform(0.85, 1.1), hw=0.22, peak=0.8, full=0.8, tip=0.4, nv=3,
                 shear=0.0, vein=0.0, rough=0.35, hbase=2.0)


def build_textures(name):
    sp = PAINT[name]
    rng = np.random.default_rng({"gavilan": 8111, "virola": 8222, "ceiba": 8333, "almendro": 8444}[name])
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    BARKS[name](cv, rng)
    L = LEAF_PX[name]
    sep = 0.85
    for rect in BOUGHS:
        bw.paint_spray(cv, rng, rect, sp, L, L * sep, w_tip=1.4, lump=0.3, shade_share=0.4)
    for rect in SPRAYS:
        bw.paint_spray(cv, rng, rect, sp, L * 1.25, L * 1.25 * sep, w_tip=1.7, lump=0.26, nholes=1, shade_share=0.35)
    for rect in (TIPS[:1] if name == "almendro" else TIPS):
        Lt = (rect[3] - rect[1]) * 0.3
        bw.dress(cv, rng, bw.plan_shoot(rng, rect, 4, side_at=(2,)), sp, Lt, w_tip=2.2, shade_share=0.2)
    if name == "almendro":
        bromeliad(cv, rng, EPI)
    bw.paint_spray(cv, rng, CANOPY, sp, L * 0.5, L * 0.5 * sep * 0.95, w_tip=0.7, lump=0.34, shade_share=0.45)
    finish_cards(cv, name, 1.1)


# ----------------------------------------------------------------------------------------------
# painting: the barks
# ----------------------------------------------------------------------------------------------
def _strip(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def mottle(cv, rng, rect, col, amount, scale=2.0, rough=None, hgt=0.0, sy=1.0):
    """Patches of `col` (lichen, moss) over a bark strip, about `amount` of it covered, periodic across."""
    sub = _strip(rect)
    h, w = cv.rgb[sub].shape[:2]
    n = bp.fbm(rng, h, w, scale, 1, sx=1.0, sy=sy)
    fine = bp.fbm(rng, h, w, 1.0, 12)
    thr = np.quantile(n, 1 - amount)
    m = smoothstep(thr, thr + 0.25, n + 0.15 * fine)
    cv.rgb[sub] = cv.rgb[sub] * (1 - m[..., None]) + (col * (1 + 0.12 * fine)[..., None]) * m[..., None]
    cv.hgt[sub] = cv.hgt[sub] + hgt * m
    if rough is not None:
        cv.rough[sub] = cv.rough[sub] * (1 - m) + rough * m


def bark_gavilan(cv, rng):
    paint_bark(cv, rng, BARK, rgb(64, 56, 48), rgb(108, 98, 84), rgb(146, 136, 118), 6.0, 0, 0.4, warm=rgb(130, 108, 86), plates=0.15)
    bu.scan_bark(cv, BARK, SCANS["gavilan"], VPER, CIRC)
    mottle(cv, rng, BARK, rgb(150, 150, 132), 0.2, 2.0, rough=0.8)   # pale crustose lichen
    mottle(cv, rng, BARK, rgb(66, 84, 40), 0.12, 2.4, rough=0.95, hgt=0.6, sy=2.0)  # moss in the furrows


def bark_virola(cv, rng):
    # Reddish-brown with small vertical fissures, blotched pale pink-white and grey with lichens (ref 25).
    paint_bark(cv, rng, BARK, rgb(70, 48, 38), rgb(112, 80, 62), rgb(146, 112, 90), 8.0, 0, 0.3, warm=rgb(140, 92, 70))
    bu.scan_bark(cv, BARK, SCANS["virola"], VPER, CIRC)
    mottle(cv, rng, BARK, rgb(196, 168, 158), 0.16, 1.6, rough=0.7)
    mottle(cv, rng, BARK, rgb(150, 152, 136), 0.14, 2.2, rough=0.8)
    mottle(cv, rng, BARK, rgb(62, 82, 38), 0.18, 2.6, rough=0.95, hgt=0.5, sy=1.5)


def bark_ceiba(cv, rng):
    # Smooth grey with a green cast, faint rings round it and a few vertical folds, patched pale with crustose
    # lichens and green where moss and algae hold (refs 4, 12, 14, 16): no fibrous streaks.
    paint_bark(cv, rng, BARK, rgb(92, 94, 86), rgb(130, 132, 120), rgb(166, 166, 152), 3.0, 0, 0.14, warm=rgb(140, 146, 120))
    bu.scan_bark(cv, BARK, SCANS["ceiba"], VPER, CIRC, relief=0.35)
    sub = _strip(BARK)
    h, w = cv.rgb[sub].shape[:2]
    own = np.random.default_rng(8334)  # (its own draws: the leaves painted after the bark stay as they were)
    # (the scan's streaks along the trunk taken down: what is left of each row's colour is mostly the row's mean)
    cv.rgb[sub] = _mix(cv.rgb[sub], bp.blur(cv.rgb[sub], 0.012 * h) * 0 + cv.rgb[sub].mean(1, keepdims=True), 0.45)
    ring = bp.fbm(own, h, w, 1.2, 14, sx=10.0, sy=1.0)  # faint rings: thin, level, broken
    cv.rgb[sub] = cv.rgb[sub] * (1 - 0.1 * smoothstep(0.9, 1.8, ring))[..., None]
    cv.hgt[sub] = cv.hgt[sub] - 0.5 * smoothstep(0.9, 1.8, ring)
    mottle(cv, rng, BARK, rgb(184, 182, 164), 0.2, 1.8, rough=0.75)
    mottle(cv, rng, BARK, rgb(80, 100, 52), 0.14, 2.4, rough=0.95, hgt=0.4, sy=2.0)


def bark_almendro(cv, rng):
    # Grey-brown, thick, furrowed and flaking warm brown where the plates come off (ref 1); moss and lichen.
    paint_bark(cv, rng, BARK, rgb(70, 58, 48), rgb(116, 100, 84), rgb(150, 136, 116), 7.0, 0, 0.5, warm=rgb(150, 108, 80), plates=0.3)
    bu.scan_bark(cv, BARK, SCANS["almendro"], VPER, CIRC)
    mottle(cv, rng, BARK, rgb(146, 104, 78), 0.14, 2.2, rough=0.6)
    mottle(cv, rng, BARK, rgb(70, 90, 42), 0.22, 2.4, rough=0.95, hgt=0.6, sy=1.5)
    mottle(cv, rng, BARK, rgb(160, 160, 146), 0.12, 1.8, rough=0.8)


BARKS = {"gavilan": bark_gavilan, "virola": bark_virola, "ceiba": bark_ceiba, "almendro": bark_almendro}


# ----------------------------------------------------------------------------------------------
# geometry: the buttressed bole
# ----------------------------------------------------------------------------------------------
class Rings:
    """A stack of closed rings of vertices stitched into one surface: rings with as many points are joined quad by
    quad, others zipped by their share of the way round the trunk. Each ring starts at the same azimuth (a
    buttress's tip). U is given point by point (bole_ring: once round the trunk is one strip width, and a fin runs
    out over as much bark as its own length, so the bark keeps its size over the fins and stays where it is from one
    ring to the next); V is each ring's own. The normals are the surface's own, from its faces, shared by points
    that lie together (a fin that has run out into the trunk is a knot of them)."""

    def __init__(self):
        self.rings = []  # (points [n,3], u [n], u of the first point as the ring closes, share [n], v)

    def add(self, pts, v, u, u_close, share):
        self.rings.append((np.asarray(pts, float), list(u), u_close, list(share), v))

    def build(self, mb, rect):
        x0, y0, x1, y1 = rect[0] + 1.0, rect[1] + 2.0, rect[2] - 1.0, rect[3] - 2.0

        def pp(t):
            m = t % 2.0
            return m if m <= 1 else 2 - m

        def V(v):
            return (y1 - (y1 - y0) * pp(v)) / SIZE

        def U(u):
            return (x0 + (x1 - x0) * pp(u)) / SIZE
        R = self.rings
        ids = [[mb.vert(p) for p in P] for P, *_r in R]
        # Points of a ring that lie together (within 3 cm, one after another) share a normal.
        group = {}
        for P, A in zip((r[0] for r in R), ids):
            g = 0
            for j in range(len(P)):
                if j and np.linalg.norm(P[j] - P[g]) > 0.03:
                    g = j
                group[A[j]] = A[g]
            j = len(P) - 1
            while j > 0 and np.linalg.norm(P[j] - P[0]) <= 0.03:  # (and round the ring's end to its start)
                group[A[j]] = A[0]
                j -= 1
        out = []

        def tri(t, uv):  # (faces out, as bu.tube's; none of the slivers a zip can make)
            a, b, c = (np.asarray(mb.verts[k]) for k in t)
            if np.linalg.norm(np.cross(b - a, c - a)) > 1e-6:
                out.append(((t[0], t[2], t[1]), (uv[0], uv[2], uv[1])))
        for i in range(len(R) - 1):
            (Pa, ua, ta, aa, va), (Pb, ub, tb, ab_, vb) = R[i], R[i + 1]
            A, B = ids[i], ids[i + 1]
            Va, Vb = V(va), V(vb)
            if vb > va and int(vb) > int(va) and vb != int(vb):
                raise AssertionError("a ring is wanted where V turns back")
            if va == int(va) and vb > va:  # (the turn itself: this side of it)
                Va = V(va + 1e-9)
            ma, mb_ = len(Pa), len(Pb)
            ua_, ub_ = ua + [ta], ub + [tb]  # (the closing point: the first again)
            aa_, ab2 = aa + [1.0], ab_ + [1.0]
            if ma == mb_:
                for j in range(ma):
                    k = (j + 1) % ma
                    tri((A[j], A[k], B[k]), ((U(ua_[j]), Va), (U(ua_[j + 1]), Va), (U(ub_[j + 1]), Vb)))
                    tri((A[j], B[k], B[j]), ((U(ua_[j]), Va), (U(ub_[j + 1]), Vb), (U(ub_[j]), Vb)))
                continue
            ia = ib = 0
            while ia < ma or ib < mb_:
                if ib >= mb_ or (ia < ma and aa_[ia + 1] <= ab2[ib + 1]):
                    tri((A[ia % ma], A[(ia + 1) % ma], B[ib % mb_]), ((U(ua_[ia]), Va), (U(ua_[ia + 1]), Va), (U(ub_[ib]), Vb)))
                    ia += 1
                else:
                    tri((A[ia % ma], B[(ib + 1) % mb_], B[ib % mb_]), ((U(ua_[ia]), Va), (U(ub_[ib + 1]), Vb), (U(ub_[ib]), Vb)))
                    ib += 1
        # The normals: each point's faces' (area weighted; the winding is the same all over, so they face out).
        acc = {}
        for t, _ in out:
            a, b, c = (np.asarray(mb.verts[k]) for k in t)
            fn = np.cross(b - a, c - a)
            for k in t:
                acc[group[k]] = acc.get(group[k], 0.0) + fn
        for t, uv in out:
            mb.tri(t, uv, [unit(acc[group[k]]) for k in t])


def _along(pts, rad, s):
    """The point, tangent and radius `s` metres along a polyline."""
    acc = 0.0
    for i in range(1, len(pts)):
        d = float(np.linalg.norm(pts[i] - pts[i - 1]))
        if acc + d >= s or i == len(pts) - 1:
            a = min(max((s - acc) / max(d, 1e-9), 0.0), 1.0)
            return _mix(pts[i - 1], pts[i], a), unit(pts[i] - pts[i - 1]), _mix(rad[i - 1], rad[i], a)
        acc += d
    return pts[-1], unit(pts[-1] - pts[-2]), rad[-1]


def _length(pts):
    return sum(float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:]))


def fins_of(P, seed):
    """A habit's buttresses: (azimuth, reach R at the ground, height H up the trunk, half thickness t, fillet F,
    sideways sway A, its phase and how many radians of it along the fin)."""
    B = P["butt"]
    rng = np.random.default_rng(seed)
    n = B["n"]
    off = rng.uniform(0, 2 * math.pi)
    out = []
    for i in range(n):
        az = off + 2 * math.pi * (i + rng.uniform(-0.22, 0.22)) / n
        k = rng.uniform(0.6, 1.0) if i % 2 else rng.uniform(0.85, 1.15)  # (big and lesser in turn)
        out.append(dict(az=az, R=B["reach"] * k, H=B["height"] * (0.65 + 0.35 * k) * rng.uniform(0.9, 1.1), t=B["thick"] * rng.uniform(0.8, 1.2),
                        F=B["fillet"], A=B["sway"] * rng.uniform(0.5, 1.0) * (1 if rng.random() < 0.5 else -1), ph=rng.uniform(0, 2 * math.pi),
                        w=rng.uniform(2.0, 3.4)))
    return sorted(out, key=lambda f: f["az"])


def fin_reach(f, h, prof, toe=0.0):
    """How far out from the trunk's surface fin f stands at height h: a sweep from its top against the trunk to its
    reach at the ground (prof 1 a straight edge, more a hollow one), and a low toe that runs on along the ground."""
    x = max(0.0, 1.0 - h / f["H"])
    return f["R"] * ((1 - toe) * x ** prof + toe * x ** (prof * 6))


def bole_ring(c, r, h, fins, fin_d, arc, prof, toe=0.0):
    """The outline round the trunk (counter-clockwise seen from above, from fin 0's tip) at height h about the centre
    c: the trunk's circle of radius r, the fins grown out of it, filleted into it. fin_d: the shares of a fin's reach
    where its sides have points (from the root out); arc: points on the trunk between two fins. Returns the points,
    their u (the bark's strip widths: round the trunk its share of the turn, out along a fin its root's plus (or, in
    the turn's second half, minus: so it stays within the strip) the way out over the girth), u for the first point as
    the ring closes, and their shares of the turn (for Rings' zip)."""
    pts, us, shares = [], [], []
    nf = len(fins)
    girth = 2 * math.pi * r
    a_0 = fins[0]["az"]

    def put(az, rho, u, share):
        pts.append((c[0] + rho * math.cos(az), h, c[2] + rho * math.sin(az)))
        us.append(u)
        shares.append(min(max(share, shares[-1] if shares else 0.0), 1.0))

    def sway(f, d):  # (the fin wanders sideways as it runs out: a plank buttress is sinuous)
        x = d / max(f["R"], 1e-6)
        return f["A"] * x * math.sin(f["ph"] + f["w"] * x)

    base = [((f["az"] - a_0) / (2 * math.pi)) % 1.0 for f in fins]
    base[0] = 0.0

    def fin(i, base_i):  # (-> its two sides' points root to tip, and its tip's; base_i: its share of the turn)
        f = fins[i]
        e = fin_reach(f, h, prof, toe)
        k = smoothstep(0.0, 0.25, e)  # (a fin that has run out is the trunk's circle)
        t = f["t"] * (0.6 + 0.4 * min(1.0, h / max(f["H"], 1e-6) * 2 + 0.3))  # (thinner at the ground, where it runs out)
        sg_u = 1.0 if base_i < 0.5 else -1.0
        # (its foot no wider than its share of the trunk: two fins' fillets meet between them, and don't cross)
        room = {-1: 0.46 * ((base[i] - base[i - 1]) % 1.0) * girth, 1: 0.46 * ((base[(i + 1) % nf] - base[i]) % 1.0) * girth}

        def side(s, sg):
            d = s * e
            lat = min(t * (1 - 0.35 * s) * k + f["F"] * math.exp(-s * 5.0) * k, room[sg] * (r + d) / r)
            root = min((t + f["F"]) * k, room[sg]) / girth
            return f["az"] + (sway(f, d) + lat * sg) / (r + d), r + d, base_i + sg * root + sg_u * f.get("ku", 1.0) * d / girth, base_i + sg * root
        d = e + 0.45 * t * k
        return ([side(s, -1) for s in fin_d], (f["az"] + sway(f, e) / (r + d), r + d, base_i + sg_u * f.get("ku", 1.0) * d / girth, base_i),
                [side(s, 1) for s in fin_d])
    _, tip0, plus = fin(0, 0.0)
    put(*tip0)
    for i in range(nf):
        for q in reversed(plus):
            put(*q)
        j = (i + 1) % nf
        minus, tip, plus = fin(j, base[j] if j else 1.0)
        s0, s1 = shares[-1], minus[0][3]
        for m in range(arc):
            sh = s0 + (s1 - s0) * (m + 1) / (arc + 1)
            put(a_0 + 2 * math.pi * sh, r, sh, sh)
        for q in minus:
            put(*q)
        if j:
            put(*tip)
    return pts, us, tip[2], shares


def bole(mb, P, pts, rad, lod, rect, vper0, sides):
    """The trunk from the ground with its buttresses grown out of it, then on up as plain rings (Rings)."""
    fins = fins_of(P, P["seed"] * 3 + 1)
    B = P["butt"]
    prof, toe = B.get("prof", 2.0), B.get("toe", 0.0)
    top = max(f["H"] for f in fins) * 1.02
    fl = P.get("flare", 0.2)
    if lod == "full":
        # (low buttresses want fewer rings than tall ones)
        hs = [0.0, 0.1, 0.28, 0.55, 0.95, 1.5, 2.25, 3.25, 4.6, 6.2, 7.5] if top > 4 else [0.0, 0.25, 0.8, 1.7, 3.0, 4.9, 7.5]
        fin_d, arc = B.get("fin_d", [0.0, 0.15, 0.5, 1.0]), B.get("arc", 2)
    else:
        hs = [0.0, 0.4, 1.3, 3.0, 5.6, 7.5] if top > 4 else [0.0, 0.7, 2.4, 7.5]
        fin_d, arc = [0.0, 1.0], 1
    hs = sorted({h * top / 7.5 for h in hs})
    # on up the trunk: plain rings of `sides`, square to it, starting at the same azimuth
    L = _length(pts)
    s = top + (0.35 if lod == "full" else 1.0)
    step = 1.5 if lod == "full" else 7.0  # (and a ring wherever V turns back, below)
    while s < L:
        hs.append(s)
        s += step * (1 + s / 8.0)
    hs.append(L)
    a0 = fins[0]["az"]
    rr = Rings()
    # The bark runs out along a fin from the fin's place round the trunk, towards the far edge of the strip: a
    # long fin's is drawn out a little (ku) so that it gets there and no further (the strip can't be left).
    g_min = 2 * math.pi * max(_along(pts, rad, top)[2], 0.01)
    for i, f in enumerate(fins):
        b = ((f["az"] - a0) / (2 * math.pi)) % 1.0 if i else 0.0
        room = (max(b, 1.0 - b) if i else 1.0) - (f["t"] + f["F"]) / g_min - 0.02
        f["ku"] = min(1.0, room / ((f["R"] * 1.01 + f["t"]) / g_min))
    girth0 = 2 * math.pi * 0.36
    e1 = [None]

    def radius(s):
        return max(_along(pts, rad, s)[2], 0.01) * (1 + fl * math.exp(-s / 0.7))

    def ring(s, v):
        c, t, _ = _along(pts, rad, s)
        r = radius(s)
        if s <= top + 1e-6:
            rr.add(*((lambda p, u, uc, sh: (p, v, u, uc, sh))(*bole_ring(c, r, s, fins, fin_d, arc, prof, toe))))
            return
        if e1[0] is None:
            e1[0] = unit(np.array([1.0, 0, 0]) - t * t[0])
        e1[0] = unit(e1[0] - t * np.dot(e1[0], t))
        e2 = np.cross(t, e1[0])  # (for an upright trunk -z: x cos + z sin is counter-clockwise from above, as the bole's)
        sh = [j / sides for j in range(sides)]
        rr.add([c + r * (e1[0] * math.cos(a0 + 2 * math.pi * a) - e2 * math.sin(a0 + 2 * math.pi * a)) for a in sh], v, sh, 1.0, sh)

    def dv(sa, sb):  # (V laid ring by ring at the trunk's own girth there: as bu.tube's vper = VPER * r / 0.36)
        return (sb - sa) / (vper0 * (math.pi * (radius(sa) + radius(sb))) / girth0)
    v, last = 0.0, None
    for s in hs:
        if last is not None:
            while int(v + dv(last, s) - 1e-3) > int(v + 1e-3):
                # V turns back (the strip is laid there and back) between these two: a ring at the turn itself,
                # or the bark would be drawn out along the trunk from one to the other.
                want, lo, hi = int(v + 1e-3) + 1.0, last, s
                for _ in range(30):
                    m = 0.5 * (lo + hi)
                    lo, hi = (m, hi) if v + dv(last, m) < want else (lo, m)
                v, last = want, hi
                ring(last, v)
            v += dv(last, s)
            if abs(v - round(v)) < 1e-3:
                v = float(round(v))
        ring(s, v)
        last = s
    rr.build(mb, rect)


def far_fins(mb, P, pts, rad, rect):
    """The far twin's buttresses: a triangle each (the bark material is two-sided), standing out from the trunk."""
    fins = fins_of(P, P["seed"] * 3 + 1)
    c = pts[0]
    for f in fins:
        d = np.array([math.cos(f["az"]), 0.0, math.sin(f["az"])])
        r = rad[0]
        a, b, e = c + d * r * 0.8, c + d * r * 0.8 + bo.UP * f["H"] * 0.9, c + d * (r + f["R"])
        u0, u1 = bp.cell_uv(rect, 0.2, 0.1), bp.cell_uv(rect, 0.8, 0.5)
        n = unit(np.cross(b - a, e - a))
        mb.quad([a, e, e + bo.UP * 0.01, b], [u0, (u1[0], u0[1]), (u1[0], u0[1] + 0.001), (u0[0], u1[1])], [n] * 4)


class RainTree(bo.Oak):
    """build_oak's mesh builder with a species' kit, the buttressed bole, and the almendro's epiphytes."""

    def wood(self, b, sides, keep=None, v0=None):
        if b["level"] == 0 and self.P.get("butt"):
            pts, rad = [s[0] for s in b["secs"]], [s[2] for s in b["secs"]]
            if self.lod == "far":
                n = len(pts) - 1
                k = sorted({0, n // 2, n})
                pts, rad = [pts[i] for i in k], [rad[i] * (1 + 0.25 * (i == 0)) for i in k]
                bu.tube(self.mb, pts, rad, 5, self.K["bark"], self.K["vper"], ground=True)
                far_fins(self.mb, self.P, pts, rad, self.K["bark"])
                return
            bole(self.mb, self.P, pts, rad, self.lod, self.K["bark"], self.K["vper"], min(sides, 8) if self.lod == "full" else 5)
            return
        super().wood(b, sides, keep, v0)

    def build(self):
        mb = super().build()
        if self.lod == "full" and self.P.get("epiphytes"):
            self.epiphytes()
        return self.mb

    def epiphytes(self):
        """Tank bromeliads sitting on the limbs near the trunk and in the forks (crossed cards on the wood's top)."""
        rng = np.random.default_rng(self.P["seed"] * 11 + 3)
        n = 0
        for b in self.sk:
            if b["level"] not in (1, 2) or b["secs"][0][2] < 0.12:
                continue
            for i in range(1, len(b["secs"]) - 1):
                if rng.random() > self.P["epiphytes"] * (1.6 if b["level"] == 1 else 0.6):
                    continue
                p, R, r = b["secs"][i]
                if r < 0.1:
                    break
                ax = unit(b["secs"][i + 1][0] - p)
                if abs(ax[1]) > 0.85:  # (nothing sits on wood that stands upright)
                    continue
                side = unit(np.cross(ax, bo.UP))
                top = p + unit(bo.UP - ax * ax[1]) * r * 0.85
                s = rng.uniform(0.8, 1.3) * (1.0 if b["level"] == 1 else 0.75)
                for k in range(2):
                    a = rng.uniform(0, math.pi) + k * math.pi / 2
                    sd = unit(side * math.cos(a) + ax * math.sin(a))
                    bu.card(self.mb, rng, top - bo.UP * 0.12 * s, bo.UP, sd, s, s * bo._aspect(EPI), EPI, lambda q: unit(np.asarray(q) - p + bo.UP * 0.5))
                n += 1
        return n


# ----------------------------------------------------------------------------------------------
# the habits (build_oak's BASE updated: EZ-Tree's `branch` options in metres and degrees, with our additions)
# ----------------------------------------------------------------------------------------------
def habit(**kw):
    P = dict(bo.BASE)
    P.update(kw)
    return P


# A forest tree grows its bole clear and straight up to the light (no limb below the canopy's underside, 12-28 m
# here), then its crown: the force lifts the trunk and limbs (negative fscale), the twigs spread level.
# ---- gavilán: from EZ-Tree's ash_medium (rounded, three levels, seven limbs), the bole drawn up to 14 m and the
# limbs ascending at 50-25 degrees into a rounded dome; small feathery sprays, flat to the light, many of them.
GAVILAN = dict(levels=3, length=[14.0, 7.5, 3.6, 1.8], radius=[0.42, 0.62, 0.6, 0.55], sections=[8, 7, 3, 1], segments=[9, 5, 3, 3],
               children=[7, 4, 3], angle=[0, 48, 55, 45], start=[0, 0.62, 0.3, 0.15], taper=[0.55, 0.62, 0.65, 0.8],
               gnarl=[0.04, 0.16, 0.18, 0.12], twist=[0.05, 0.0, 0.0, 0.0], limb_ang=(56, 26), limb_len=(1.05, 0.75),
               fscale=[-2.0, -4.0, -0.5, 1.0], up_bias=[0, 0.0, 0.3, 0.2], flare=0.2, vary=0.16, leader=0.75, leader_tilt=(10, 70),
               leaves=dict(count=6, start=0.25, angle=50, size=(2.3, 3.0), tips=0.06, boughs=0.5, bent=0.1), flat=0.8, hang=0.15, card_lift=(0.3, 0.3),
               mid_card=2.0, far_card=2.8, floor=8.0, mid_second=0.3,
               butt=dict(n=5, reach=1.3, height=2.2, thick=0.13, fillet=0.18, sway=0.35, prof=2.3))
# ---- Virola: from EZ-Tree's aspen_large (a single long leading stem carrying ten short limbs, two levels), the
# limbs level (aspen's 47 -> 84-72 degrees) in tiers on the straight axis that runs to the top, shorter up it, a
# little drooping at their ends; long simple leaves in flat sprays; heavy buttresses.
VIROLA = dict(levels=2, length=[29.0, 6.5, 2.8, 1.4], radius=[0.5, 0.36, 0.55, 0.55], sections=[14, 6, 3, 1], segments=[9, 5, 3, 3],
              children=[13, 5, 3], angle=[0, 82, 62, 45], start=[0, 0.52, 0.25, 0.1], taper=[0.82, 0.7, 0.75, 0.8],
              gnarl=[0.015, 0.1, 0.14, 0.1], twist=[0.0, 0.0, 0.0, 0.0], limb_ang=(86, 62), limb_len=(1.15, 0.45),
              fscale=[-3.0, 1.2, 0.2, 1.0], up_bias=[0, 0.0, 0.15, 0.0], flare=0.15, vary=0.2, leader=0.2,
              leaves=dict(count=9, start=0.15, angle=55, size=(2.1, 2.7), tips=0.08, boughs=0.45, bent=0.15), flat=0.9, hang=0.1, card_lift=(0.2, 0.25),
              mid_card=2.0, far_card=2.6, floor=10.0, far_every=2,
              butt=dict(n=6, reach=2.4, height=3.6, thick=0.12, fillet=0.2, sway=0.5, prof=2.6))
# ---- kapok: from EZ-Tree's ash_large (three levels, a long trunk), the trunk drawn up to 30 m (smooth, hardly
# tapering), five or six massive limbs from its top that leave nearly level (84-70 degrees) and spread far, sinking
# a little then turning up at their ends: an open, flat-topped umbrella; big plank buttresses, thin and sinuous,
# that run out along the ground.
CEIBA = dict(levels=3, length=[31.0, 10.5, 4.6, 2.3], radius=[0.9, 0.42, 0.55, 0.55], sections=[12, 8, 4, 1], segments=[10, 6, 4, 3],
             children=[6, 5, 3], angle=[0, 80, 55, 45], start=[0, 0.86, 0.25, 0.15], taper=[0.6, 0.66, 0.66, 0.8],
             gnarl=[0.012, 0.12, 0.18, 0.12], twist=[0.0, 0.0, 0.0, 0.0], limb_ang=(84, 66), limb_len=(1.1, 0.8),
             fscale=[-4.0, 2.5, -1.0, 1.0], up_bias=[0, 0.0, 0.35, 0.25], flare=0.12, vary=0.18, leader=0.45, leader_tilt=(30, 0),
             leaves=dict(count=5, start=0.25, angle=45, size=(3.0, 3.9), tips=0.05, boughs=0.5, bent=0.1), flat=0.85, hang=0.1, card_lift=(0.35, 0.25),
             mid_card=3.0, far_card=4.0, floor=20.0, mid_second=0.4,
             butt=dict(n=6, reach=4.4, height=6.5, thick=0.09, fillet=0.2, sway=1.1, prof=1.7, toe=0.25, fin_d=[0.0, 0.12, 0.4, 0.7, 1.0]))
# ---- almendro: from ash_large too, but its limbs ascend (60-35 degrees) and fork into a broad dome-topped
# umbrella; the trunk massive (1 m radius at the foot) on thick, rounded, sinuous buttresses reaching 3-4 m; moss and
# bromeliads on the limbs.
ALMENDRO = dict(levels=3, length=[25.0, 12.5, 5.0, 2.2], radius=[0.85, 0.5, 0.55, 0.55], sections=[11, 8, 4, 1], segments=[10, 6, 4, 3],
                children=[6, 5, 3], angle=[0, 52, 55, 45], start=[0, 0.8, 0.25, 0.15], taper=[0.55, 0.66, 0.66, 0.8],
                gnarl=[0.02, 0.16, 0.18, 0.12], twist=[0.03, 0.0, 0.0, 0.0], limb_ang=(62, 34), limb_len=(1.1, 0.85),
                fscale=[-3.0, -1.0, -0.5, 1.0], up_bias=[0, 0.0, 0.35, 0.25], flare=0.18, vary=0.18, leader=0.6, leader_tilt=(18, 120),
                leaves=dict(count=6, start=0.25, angle=48, size=(2.8, 3.5), tips=0.05, boughs=0.5, bent=0.1), flat=0.85, hang=0.12, card_lift=(0.3, 0.3),
                mid_card=3.0, far_card=4.0, floor=18.0, epiphytes=0.35, mid_second=0.4,
                butt=dict(n=5, reach=3.4, height=5.2, thick=0.26, fillet=0.45, sway=0.9, prof=1.9, toe=0.2, fin_d=[0.0, 0.12, 0.4, 0.7, 1.0]))


def _tiers(n, start, end, per, klen0, klen1, ang0, ang1, seed):
    """Limbs in whorls of `per` up the trunk (for build_oak.grow's `limbs`), each whorl turned from the last."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        u = i / max(n - 1, 1)
        base = rng.uniform(0, 360)
        for k in range(per):
            out.append((start + (end - start) * u + rng.uniform(-0.01, 0.01), _mix(ang0, ang1, u) + rng.normal(0, 4),
                        base + 360.0 * k / per + rng.normal(0, 18), _mix(klen0, klen1, u) * rng.uniform(0.85, 1.1), 1.0))
    return out


# Virola's limbs: five whorls of three on the straight axis, level below and rising a little at the top, shorter up it.
VIROLA_TIERS = _tiers(4, 0.56, 0.985, 4, 1.1, 0.95, 87, 80, 8724)


def hb(base, **kw):
    P = habit(**base)
    P.update(kw)
    return P


HABITS = {
    # A gavilán in the canopy: a straight bole clear to 14 m, a rounded crown to 30 m.
    "gavilan_0": hb(GAVILAN, seed=8501),
    # An old gavilán, the bole forked at 11 m into three ascending stems, broader and lower, leaning a little.
    "gavilan_1": hb(GAVILAN, seed=8612, length=[11.0, 11.0, 3.4, 1.8], sections=[6, 9, 3, 1], taper=[0.2, 0.68, 0.65, 0.8], radius=[0.5, 0.7, 0.58, 0.55],
                    children=[4, 7, 3], start=[0, 0.5, 0.36, 0.15], leader=1.0, leader_tilt=(20, 30), lean=(0.04, 1.0),
                    limbs=[(0.88, 58, 210, 0.55, 0.5), (0.96, 30, 140, 0.95, 0.85), (0.98, 34, 280, 0.9, 0.82)], fscale=[-1.0, -1.0, -0.5, 1.0],
                    gnarl=[0.04, 0.16, 0.18, 0.12], butt=dict(n=4, reach=1.6, height=2.5, thick=0.14, fillet=0.2, sway=0.4, prof=2.3)),
    # Virola: the straight single axis to 36 m, level limbs in tiers.
    "virola_0": hb(VIROLA, seed=8723, limbs=VIROLA_TIERS),
    # The emergent kapok, 46 m: the trunk clear to 31 m, the umbrella crown.
    "ceiba_0": hb(CEIBA, seed=8834),
    # A lesser kapok, 41 m, its crown deeper (a second tier of limbs below the first) and leaning a little.
    "ceiba_1": hb(CEIBA, seed=8945, length=[27.0, 9.5, 4.4, 2.2], children=[7, 4, 3], start=[0, 0.78, 0.25, 0.15], limb_ang=(82, 60), lean=(0.03, 2.5),
                  butt=dict(n=5, reach=3.8, height=5.8, thick=0.09, fillet=0.2, sway=1.0, prof=1.7, toe=0.25, fin_d=[0.0, 0.12, 0.4, 0.7, 1.0])),
    # The almendro, 44 m, its trunk massive on rounded buttresses, epiphytes on its limbs.
    "almendro_0": hb(ALMENDRO, seed=9056),
}


def species(name):
    return name.rsplit("_", 1)[0]


def tree(name, suf=""):
    return RainTree(HABITS[name], LOD[suf], KITS[species(name)])


ATLASES = {s: (lambda s=s: build_textures(s)) for s in SPECIES}
PLANTS = {name + suf: (species(name), (lambda name=name, suf=suf: tree(name, suf).build()), LIMITS[species(name)][suf])
          for name in HABITS for suf in LOD}
# What each species must measure: (height, the crown's greater spread, how far from the foot anything may be below
# CLEAR: the buttresses).
SIZES = {"gavilan": ((24.0, 35.0), (12.0, 26.0), 2.6), "virola": ((30.0, 45.0), (12.0, 26.0), 3.6),
         "ceiba": ((38.0, 52.0), (20.0, 42.0), 6.6), "almendro": ((38.0, 52.0), (18.0, 40.0), 5.0)}
FIRST_LIMB = 8.0  # (a rainforest tree's crown is high: none lower than this)


def measure(name):
    t = tree(name)
    v = np.array(t.build().verts)
    first = min(b["secs"][0][0][1] for b in t.sk if b["level"] == 1 and t.sk[b["parent"]]["level"] == 0)
    return float(v[:, 1].max()), float(np.ptp(v[:, 0])), float(np.ptp(v[:, 2])), first


def check(names=None):
    from PIL import Image
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    mine = {n + suf for n in HABITS for suf in LOD if not names or n in names}
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(SPECIES), {k: v for k, v in PLANTS.items() if k in mine}, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in HABITS:
        if names and name not in names:
            continue
        (h0, h1), (s0, s1), reach_max = SIZES[species(name)]
        for suf in LOD:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + suf + ".glb"))
            pos = bu.accessor(j, b, j["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
            dist = np.hypot(pos[:, 0], pos[:, 2])
            reach = float(dist[pos[:, 1] < CLEAR].max())
            under = float(dist[pos[:, 1] < FLOOR - 0.01].max())
            h, sx, sz = float(pos[:, 1].max()), float(np.ptp(pos[:, 0])), float(np.ptp(pos[:, 2]))
            good = reach < reach_max and under < reach_max + 0.5 and h0 <= h <= h1 and s0 <= max(sx, sz) <= s1
            print("%-14s height %.1f m  crown %.1f x %.1f m  below %.1f m nothing beyond %.2f m of the foot, below %.1f m %.2f m%s" % (
                name + suf, h, sx, sz, CLEAR, reach, FLOOR, under, "" if good else "   FAIL: size, clear bole or floor"))
            ok = ok and good
        first = measure(name)[3]
        print("%-14s lowest limb leaves the trunk at %.1f m%s" % (name, first, "" if first >= FIRST_LIMB else "   FAIL: a limb below %.1f m" % FIRST_LIMB))
        ok = ok and first >= FIRST_LIMB
    for s in SPECIES:
        mask = np.asarray(Image.open(os.path.join(TEX, s + "_mask.png")).convert("L")) >= 128
        print("%-10s leaf mean sRGB %s " % (s, bw.leaf_mean(s).round().astype(int)), end="")
        for nm, rects in (("boughs", BOUGHS), ("sprays", SPRAYS), ("tips", TIPS[:1]), ("canopy", [CANOPY])):
            share = np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in rects])
            gaps = (0.14 if nm == "tips" else 0.18) < share < 0.62
            print(" %s %.0f%% leaf%s" % (nm, 100 * share, "" if gaps else " FAIL: a mat, or too thin"), end="")
            ok = ok and gaps
        print()
    print("rainforest tree checks passed" if ok else "rainforest tree checks FAILED")
    return ok


def colours():
    for s in SPECIES:
        m = bw.leaf_mean(s, rects=BOUGHS + SPRAYS + TIPS[:1] + [CANOPY], linear=True)
        c = np.where(m <= 0.0031308, m * 12.92, 1.055 * m ** (1 / 2.4) - 0.055)
        print('{"%s_", 0x%02x%02x%02x},' % (s, *(int(round(v * 255)) for v in c)))


# ----------------------------------------------------------------------------------------------
# previews (Cycles)
# ----------------------------------------------------------------------------------------------
def _plants():
    d = dict(bo.PLANTS)
    d.update(PLANTS)
    return d


def forest(sc, sun=2.6):
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.07, 0.05, 0.03, 1)
    bpy.data.objects["sun"].data.energy = sun
    return sc


def render_row(names, out, res=(4200, 1100), gap=1.5, samples=32, az=-90):
    import bpy
    bp.reset_scene()
    saved, bu.PLANTS = bu.PLANTS, _plants()
    try:
        x, obs = 0.0, []
        bu.human(x, -1.0)
        x += 1.5
        for name in names:
            lo, hi = bw._extent(name)
            x += -lo[0] + gap
            obs += bu.load_model(name, x=x)
            x += hi[0]
        bpy.context.view_layer.update()
        sc = forest(bu.stage(res, samples=samples))
        lo, hi = bu.bounds(obs)
        bu.aim(sc, [-1.5, -1.0, 0.0], [x + 0.5, 1.0, hi[2]], az, 3.0, lens=85, fill=1.0)
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    finally:
        bu.PLANTS = saved


def render_view(name, out, cam_at, look_at, res=(1200, 1200), samples=32, lens=24, figure=True):
    import bpy
    from mathutils import Vector
    bp.reset_scene()
    saved, bu.PLANTS = bu.PLANTS, _plants()
    try:
        bu.load_model(name)
        if figure:
            bu.human(2.5, -2.0)
        sc = forest(bu.stage(res, samples=samples))
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.data.lens = lens
        cam.data.clip_end = 400
        cam.location = Vector(cam_at)
        cam.rotation_euler = (Vector(look_at) - cam.location).to_track_quat("-Z", "Y").to_euler()
        sc.collection.objects.link(cam)
        sc.camera = cam
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    finally:
        bu.PLANTS = saved


def review(out, tmp="/tmp/rftrees_review"):
    """Lineup, each tree's foot close, and its crown from the trail below (eye height, 9 m off, looking up)."""
    from PIL import Image
    os.makedirs(tmp, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    row = os.path.join(tmp, "lineup.png")
    render_row(list(HABITS), row)
    bw._jpeg(row, os.path.join(out, "lineup.jpg"), 3000)
    tiles = []
    for name in HABITS:
        (h, sx, sz, _) = measure(name)
        foot = os.path.join(tmp, name + "-foot.png")
        reach = SIZES[species(name)][2]
        render_view(name, foot, (-reach * 1.6, -reach * 2.2, 2.2), (0, 0, 1.5), res=(900, 900), lens=24)
        up = os.path.join(tmp, name + "-up.png")
        render_view(name, up, (-5.0, -8.0, 1.7), (0, 0, h * 0.62), res=(900, 900), lens=18, figure=False)
        tiles += [foot, up]
    ims = [Image.open(t).convert("RGB").resize((600, 600)) for t in tiles]
    sheet = Image.new("RGB", (600 * 4, 600 * ((len(ims) + 3) // 4)), "white")
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % 4) * 600, (i // 4) * 600))
    sheet.save(os.path.join(out, "feet-and-crowns.jpg"), quality=86)
    print("wrote", os.path.join(out, "feet-and-crowns.jpg"))


def main():
    args = sys.argv[1:]
    out_dir = None
    if "review" in args:
        i = args.index("review")
        out_dir = args[i + 1]
        args = args[:i + 1]
    names = [n for n in HABITS if n in args or species(n) in args]
    what = {a for a in args if a not in HABITS and a not in SPECIES} or {"textures", "models", "check", "previews"}
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names
    if "textures" in what:
        for s in SPECIES:
            if not names or any(species(n) == s for n in names):
                build_textures(s)
        print("wrote textures to", TEX)
    if "models" in what:
        for name in HABITS:
            if not sel(name):
                continue
            for suf in LOD:
                mb = finish_plant(tree(name, suf).build())
                lim = LIMITS[species(name)][suf]
                assert len(mb.tris) <= lim, (name + suf, len(mb.tris), "over the triangle budget")
                bp.export_model(name + suf, species(name), mb)
                print("  %s%s: %d triangles" % (name, suf, len(mb.tris)))
            print("%s: height %.1f m, crown %.1f x %.1f m, lowest limb at %.1f m" % ((name,) + measure(name)))
    if "check" in what and not check(names):
        sys.exit(1)
    if "colours" in what:
        colours()
    if "previews" in what:
        render_row([n for n in HABITS if sel(n)], os.path.join(PREV, "rftrees_lineup.png"))
    if out_dir:
        review(out_dir)


if __name__ == "__main__":
    main()
