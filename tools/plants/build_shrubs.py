# build_shrubs.py - nine real shrubs, each its own species, in place of the one round bush (bush_0/1 of
# tools/plants/build_plants.py, a 210-triangle dome of cards) that eleven biomes still planted beside the trail.
# After photographs of each (habit, twig, leaf, flower and fruit):
#   bramble_0/1     bramble (Rubus fruticosus): a sprawling mound of long arching canes that loop over and come
#                   down again (some root at the tip), purplish and green; leaves of three or five toothed, pleated
#                   leaflets; a few pale pink-white flowers and red and black berries. Wider than high, lopsided.
#   hollybush_0/1   holly (Ilex aquifolium) as an understorey shrub: a crooked leader (two in _1), short branches
#                   to the foot that shorten upwards, the stems seen between them; glossy, very dark, wavy, spiny
#                   leaves with a pale edge; a few clusters of red berries.
#   greywillow_0/1  grey willow (Salix cinerea): many grey stems fanning from the foot, branching above, open;
#                   dull grey-green obovate leaves, some showing the pale felted underside.
#   greenalder_0/1  green alder (Alnus alnobetula): stems pressed down the slope by the snow, leaving the foot
#                   almost level and bowing up; rounded, toothed, pleated leaves; small dark cones.
#   mugo_0/1        dwarf mountain pine (Pinus mugo): thick limbs lying out along the ground and then swept up,
#                   candelabra-wise, every shoot a dense dark brush of paired needles; brown cones.
#   mastic_0/1      mastic (Pistacia lentiscus): a dense, dark, dull evergreen in irregular lobes; leaves of four
#                   or five pairs of small leaflets on a reddish winged stalk (no end leaflet); clusters of small
#                   red berries turning black; dry grey twigs at the foot.
#   camellia_0/1    wild camellia (Camellia japonica): upright, the stems seen below; glossy dark elliptical
#                   leaves; scattered single red flowers with a boss of yellow stamens.
#   manuka_0/1      manuka (Leptospermum scoparium): wiry and upright, slender stems with flaking bark, tiny
#                   prickly leaves all along the twigs; _0 sprinkled with small white, dark-eyed flowers.
#   miconia_0/1     an understorey melastome of Costa Rica (Conostegia / Miconia): few arching stems, large
#                   opposite leaves each with three strong veins running from base to tip and fine cross-veins,
#                   pink flower panicles at the ends of the shoots.
# Each in three levels of detail, with the same origin and the same bounding box, so that they swap without a jump:
#   <name>.glb       up to 1,500 triangles: the wood as tubes and ribbons, every leafy twig a bent, cut-out card
#                    that leaves the wood where a twig would (lying with the branch, not crossed through a ball)
#   <name>_mid.glb   up to   350 triangles: the main stems, and a card or two for each cluster of twigs
#   <name>_far.glb   up to    50 triangles: seen from 45 m out to 150 m, in numbers: a pair of cards for each lobe
#                    (the full model's twigs, clustered), so the outline stays the shrub's own, and its legs
# Two atlases: "shrubsa" (bramble, holly, grey willow, green alder, mugo pine) and "shrubsb" (mastic, camellia,
# manuka, miconia). A species has one band of its atlas: a bark strip, three sprays (a leafy twig; the third with
# its flowers, berries or cones) and two boughs (a branch of such twigs, for the mid and far levels). Everything
# is painted here, leaf by leaf; no photograph's pixels are used.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_shrubs.py              # textures + models + check + previews
#     python3 -I tools/plants/build_shrubs.py textures     # only the atlases
#     python3 -I tools/plants/build_shrubs.py models       # only the .glb files, all three levels (needs the atlases)
#     python3 -I tools/plants/build_shrubs.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_shrubs.py colours      # each species' leaf colour (for the far levels' tint)
#     python3 -I tools/plants/build_shrubs.py previews     # Cycles previews (CPU) of each species + the line-up
#     python3 -I tools/plants/build_shrubs.py lineup       # only the line-up
#     python3 -I tools/plants/build_shrubs.py models previews mugo   # a name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/<name>_{0,1}{,_mid,_far}.glb
#     game/assets/plants/textures/shrubs{a,b}_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/shrub_<species>.png, shrubs_lineup.jpg (the line-up also to LINEUP_COPY)
#
# Conventions as build_utah.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL,
# TEXCOORD_0, material "plant:<atlas>", no images embedded, baseColorFactor = mean linear colour of the atlas's
# opaque texels, DirectX normal maps, UVs inside [0,1]. A card's normals lean out from the middle of the shrub
# (the game lights a model that has UVs by its own normals). Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
from build_plants import Canvas, MeshBuilder, cell_uv, finish_cards, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _mix, finish_plant, paint_bark, quad_out, tube  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
LINEUP_COPY = "/mnt/project-files/leftovers/shrubs-lineup.jpg"  # (a shared folder: written when it is there)
GA = 2.39996  # the golden angle
LODS = ("", "_mid", "_far")
LIMITS = {"": 1500, "_mid": 350, "_far": 50}
ATLAS_SPECIES = {"shrubsa": ["bramble", "hollybush", "greywillow", "greenalder", "mugo"],
                 "shrubsb": ["mastic", "camellia", "manuka", "miconia"]}
VPER = 0.6  # metres of stem one bark strip's height stands for


# ----------------------------------------------------------------------------------------------
# atlas layout: a band per species (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
def cells(name):
    """The species' cells: (bark, [three sprays], [two boughs])."""
    for atlas, names in ATLAS_SPECIES.items():
        if name in names:
            i, n = names.index(name), len(names)
            h = SIZE // n
            y0, y1 = i * h, (i + 1) * h
            sw, x1 = (164, 532) if n == 5 else (192, 616)
            bw = (SIZE - x1) // 2
            return ((0, y0, 40, y1), [(40 + k * sw, y0, 40 + (k + 1) * sw, y1) for k in range(3)],
                    [(x1 + k * bw, y0, x1 + (k + 1) * bw, y1) for k in range(2)])
    raise KeyError(name)


def atlas_of(name):
    return next(a for a, names in ATLAS_SPECIES.items() if name in names)


# ----------------------------------------------------------------------------------------------
# painting: leaves, flowers, berries; a leafy twig; a bough of twigs
# ----------------------------------------------------------------------------------------------
def leafstamp(cv, p, ang, L, W, col, peak=0.5, point=0.7, teeth=0, tdepth=0.0, spine=False, veins=0, three=False,
              rough=0.5, hamp=1.0, shade=0.16, rib=0.14, pleat=0.0, edge=0.0, wave=0.0):
    """One leaf from its base p along ang (0 = up the image, clockwise positive), L long and W wide (atlas pixels):
    widest at `peak` of its length, `point` < 1 blunter; `teeth` forward-pointing teeth a side (`spine`: spines
    between scooped bays, as holly); `veins` side veins a side (`pleat`: the blade puckered between them);
    `three`: two more veins from base to tip beside the midrib and a ladder of cross-veins (a melastome);
    `edge` lightens the margin; `wave` rolls the blade in three waves (shading only)."""
    dx, dy = math.sin(ang), -math.cos(ang)
    tip = (p[0] + dx * L, p[1] + dy * L)
    r = W * 0.8 + 1
    win = cv.window(min(p[0], tip[0]) - r, min(p[1], tip[1]) - r, max(p[0], tip[0]) + r, max(p[1], tip[1]) + r)
    if win is None:
        return
    sub, x, y = win
    al = ((x - p[0]) * dx + (y - p[1]) * dy) / L
    ac = (x - p[0]) * dy - (y - p[1]) * dx
    s = np.clip(al, 0, 1)
    prof = np.sin(np.pi * s ** (math.log(0.5) / math.log(peak))) ** point
    hw = W * 0.5 * prof
    if teeth:
        ph = s * teeth
        fr = ph - np.floor(ph)
        if spine:
            hw = hw * ((1 - tdepth) + 1.9 * tdepth * (1 - 2 * np.abs(fr - 0.5)) ** 3)
        else:
            hw = hw * (1 - tdepth * (1 - fr))
    sd = np.maximum(np.abs(ac) - hw, np.maximum(-al, al - 1) * L)
    cov = np.clip(0.5 - sd * cv.pxs, 0, 1)
    if not cov.any():
        return
    q = np.clip(ac / np.maximum(hw, 1e-9), -1, 1)
    aq = np.abs(q)
    lum = 1 + shade * q + rib * (1 - aq) ** 8 - 0.08 * (1 - s)
    h = hamp * (1 - 0.6 * q * q)
    if veins:
        c = np.cos(2 * np.pi * (s - 0.5 * np.abs(ac) / L) * veins)
        lum = lum + 0.07 * smoothstep(0.7, 1.0, c) * (aq > 0.08)
        h = h + pleat * hamp * 0.35 * c * aq
        lum = lum - pleat * 0.07 * c * aq
    if three:
        lum = lum + 0.3 * np.exp(-((aq - 0.56) / 0.07) ** 2) + 0.045 * np.cos(2 * np.pi * s * L / 3.2)
        h = h - 0.3 * hamp * np.exp(-((aq - 0.56) / 0.1) ** 2)
    if edge:
        lum = lum + edge * smoothstep(0.72, 1.0, aq)
    if wave:
        wv = np.sin(2 * np.pi * (s * 1.5 + 0.2)) * q
        lum = lum + wave * wv
        h = h + hamp * 0.8 * wave * wv
    cv.put(sub, cov, col * lum[..., None], h, rough)


def dot(cv, p, r, col, rough=0.35, hamp=1.5):
    cv.capsule(p, p, r, r, col, col, hamp=hamp, rough=rough, shade=0.0)
    cv.capsule((p[0] - r * 0.3, p[1] - r * 0.3), (p[0] - r * 0.3, p[1] - r * 0.3), r * 0.3, r * 0.3, col * 1.35, col * 1.35, hamp=hamp, rough=rough, shade=0.0)


def flower(cv, rng, p, r, petal, eye, n=5, er=0.3, wide=0.95, rough=0.6):
    a0 = rng.uniform(0, 2 * math.pi)
    for k in range(n):
        a = a0 + 2 * math.pi * k / n + rng.normal(0, 0.08)
        leafstamp(cv, p, a, r * rng.uniform(0.9, 1.08), r * wide, petal * rng.uniform(0.86, 1.1), peak=0.62, point=0.45, rough=rough, hamp=0.8, shade=0.3, rib=0.0)
    dot(cv, p, r * er, eye, rough=0.6, hamp=1.0)


def pick(rng, cols, p=1.2):
    """A leaf's colour between cols = (dark, light[, odd]): mostly the darker; one in sixteen the odd one."""
    c = _mix(cols[0], cols[1], rng.random() ** p)
    if len(cols) > 2 and rng.random() < cols[3]:
        c = cols[2]
    return c * (1 + rng.normal(0, 0.06))


# --- the species' leaves (p: where the leaf leaves the twig; S: atlas pixels to the metre; lum: 1, or less behind)
BR = (rgb(52, 80, 40), rgb(96, 120, 58), rgb(132, 140, 92), 0.06)
BR_CANE = (rgb(86, 50, 50), rgb(84, 94, 52))


def leaf_bramble(cv, rng, p, ang, S, lum):
    col = pick(rng, BR) * lum
    q = (p[0] + _dir(ang)[0] * 0.03 * S, p[1] + _dir(ang)[1] * 0.03 * S)
    cv.capsule(p, q, 0.0016 * S, 0.0013 * S, BR_CANE[1] * lum, BR_CANE[1] * lum, rough=0.7)

    def lf(a, ln):
        leafstamp(cv, q, a + rng.normal(0, 0.08), ln * S, ln * S * 0.64, col * rng.uniform(0.92, 1.08), peak=0.42, point=0.75, teeth=10,
                  tdepth=0.2, veins=7, pleat=0.7, rough=0.55)
    if rng.random() < 0.3:
        for sg in (-1, 1):
            lf(ang + sg * 1.85, 0.038)
    for sg in (-1, 1):
        lf(ang + sg * 1.05, 0.05)
    lf(ang, 0.066)


HO = (rgb(30, 52, 28), rgb(62, 88, 46), rgb(88, 108, 56), 0.05)


def leaf_holly(cv, rng, p, ang, S, lum):
    col = pick(rng, HO, 1.5) * lum
    ln = rng.uniform(0.055, 0.075) * S
    leafstamp(cv, p, ang, ln, ln * 0.6, col, peak=0.5, point=0.6, teeth=rng.integers(4, 6), tdepth=0.36, spine=True, rough=0.32, hamp=1.2,
              shade=0.3, rib=0.3, edge=0.3, wave=0.2)


GW = (rgb(84, 104, 72), rgb(128, 142, 102), rgb(172, 180, 156), 0.2)


def leaf_willow(cv, rng, p, ang, S, lum):
    col = pick(rng, GW) * lum
    ln = rng.uniform(0.045, 0.07) * S
    leafstamp(cv, p, ang, ln, ln * 0.42, col, peak=0.62, point=0.8, veins=9, pleat=0.3, rough=0.7, rib=0.2)


GA_ = (rgb(54, 80, 42), rgb(96, 118, 60), rgb(126, 140, 80), 0.05)


def leaf_alder(cv, rng, p, ang, S, lum):
    col = pick(rng, GA_) * lum
    q = (p[0] + _dir(ang)[0] * 0.012 * S, p[1] + _dir(ang)[1] * 0.012 * S)
    cv.capsule(p, q, 0.0012 * S, 0.0012 * S, rgb(96, 104, 56) * lum, rgb(96, 104, 56) * lum, rough=0.7)
    ln = rng.uniform(0.05, 0.07) * S
    leafstamp(cv, q, ang, ln, ln * 0.8, col, peak=0.45, point=0.55, teeth=16, tdepth=0.13, veins=8, pleat=1.0, rough=0.45, rib=0.18)


MU = (rgb(40, 58, 34), rgb(82, 100, 56), rgb(110, 116, 68), 0.05)


def leaf_needle(cv, rng, p, ang, S, lum):
    col = pick(rng, MU, 1.0) * lum
    ln = rng.uniform(0.04, 0.06) * S
    d = _dir(ang)
    cv.capsule(p, (p[0] + d[0] * ln, p[1] + d[1] * ln), 0.85, 0.6, col * 0.75, col * 1.2, hamp=0.9, rough=0.5, shade=0.2)


MA = (rgb(46, 66, 40), rgb(84, 102, 60), rgb(112, 120, 78), 0.06)
MA_STALK = rgb(118, 62, 52)


def leaf_mastic(cv, rng, p, ang, S, lum):
    col = pick(rng, MA) * lum
    n = int(rng.integers(3, 6))
    ln = (0.022 + 0.014 * n) * S
    d = _dir(ang)
    cv.capsule(p, (p[0] + d[0] * ln, p[1] + d[1] * ln), 0.0013 * S, 0.001 * S, MA_STALK * lum, _mix(MA_STALK, col, 0.5), rough=0.6)
    for k in range(n):
        f = 0.28 + 0.72 * k / max(n - 1, 1)
        b = (p[0] + d[0] * ln * f, p[1] + d[1] * ln * f)
        for sg in (-1, 1):
            leafstamp(cv, b, ang + sg * (1.0 - 0.45 * k / n) + rng.normal(0, 0.06), 0.026 * S, 0.0105 * S, col * rng.uniform(0.9, 1.1), peak=0.56,
                      point=0.6, rough=0.5, rib=0.25, shade=0.12)


CA = (rgb(30, 56, 28), rgb(62, 94, 44), rgb(92, 116, 56), 0.07)


def leaf_camellia(cv, rng, p, ang, S, lum):
    col = pick(rng, CA, 1.4) * lum
    ln = rng.uniform(0.07, 0.095) * S
    leafstamp(cv, p, ang, ln, ln * 0.5, col, peak=0.46, point=0.72, teeth=22, tdepth=0.05, veins=7, rough=0.3, hamp=1.3, shade=0.34, rib=0.3)


MK = (rgb(58, 72, 46), rgb(104, 114, 70), rgb(130, 118, 78), 0.08)


def leaf_manuka(cv, rng, p, ang, S, lum):
    ln = rng.uniform(0.009, 0.014) * S
    cv.leaf(p, ang, ln, max(0.004 * S, 1.7), pick(rng, MK) * lum, hamp=0.8, rough=0.55, rib=0.2)


MI = (rgb(50, 82, 46), rgb(92, 122, 64), rgb(128, 112, 72), 0.035)


def leaf_miconia(cv, rng, p, ang, S, lum):
    col = pick(rng, MI) * lum
    q = (p[0] + _dir(ang)[0] * 0.025 * S, p[1] + _dir(ang)[1] * 0.025 * S)
    cv.capsule(p, q, 0.002 * S, 0.0018 * S, rgb(120, 96, 70) * lum, rgb(110, 110, 64) * lum, rough=0.7)
    ln = rng.uniform(0.14, 0.19) * S
    leafstamp(cv, q, ang, ln, ln * 0.36, col, peak=0.4, point=0.8, three=True, rough=0.42, hamp=1.2, rib=0.2, shade=0.2)


# --- what a flowering or fruiting twig carries (at a point q on the twig, heading ang)
def extra_bramble(cv, rng, q, ang, S):
    for _ in range(int(rng.integers(3, 6))):
        b = (q[0] + rng.normal(0, 0.022) * S, q[1] + rng.normal(0, 0.022) * S)
        k = rng.random()
        if k < 0.4:
            flower(cv, rng, b, 0.012 * S, rgb(232, 218, 220), rgb(196, 180, 110), er=0.36)
        else:
            c = rgb(150, 28, 34) if k < 0.7 else rgb(30, 22, 34)
            for _ in range(5):  # a berry of drupelets
                dot(cv, (b[0] + rng.normal(0, 0.003) * S, b[1] + rng.normal(0, 0.003) * S), 0.0042 * S, c * rng.uniform(0.85, 1.15), rough=0.25)


def extra_holly(cv, rng, q, ang, S):
    for _ in range(int(rng.integers(3, 7))):
        dot(cv, (q[0] + rng.normal(0, 0.008) * S, q[1] + rng.normal(0, 0.008) * S), 0.0045 * S, rgb(176, 26, 22) * rng.uniform(0.85, 1.1), rough=0.2)


def extra_willow(cv, rng, q, ang, S):
    pass


def extra_alder(cv, rng, q, ang, S):
    for _ in range(int(rng.integers(2, 5))):  # the little woody cones, on a forked stalk
        a = ang + rng.normal(0, 0.9)
        b = (q[0] + _dir(a)[0] * 0.022 * S, q[1] + _dir(a)[1] * 0.022 * S)
        e = (b[0] + _dir(a)[0] * 0.011 * S, b[1] + _dir(a)[1] * 0.011 * S)
        cv.capsule(q, b, 0.001 * S, 0.001 * S, rgb(70, 54, 40), rgb(70, 54, 40), rough=0.8)
        cv.capsule(b, e, 0.0048 * S, 0.004 * S, rgb(62, 42, 30), rgb(84, 62, 42), hamp=1.6, rough=0.85, shade=0.3)
        for _ in range(5):
            dot(cv, (_mix(b[0], e[0], rng.random()) + rng.normal(0, 0.002) * S, _mix(b[1], e[1], rng.random()) + rng.normal(0, 0.002) * S),
                0.0012 * S, rgb(34, 24, 18), rough=0.9, hamp=0.5)


def extra_mugo(cv, rng, q, ang, S):
    a = ang + rng.choice((-1, 1)) * rng.uniform(0.7, 1.2)
    b = (q[0] + _dir(a)[0] * 0.008 * S, q[1] + _dir(a)[1] * 0.008 * S)
    e = (b[0] + _dir(a)[0] * 0.03 * S, b[1] + _dir(a)[1] * 0.03 * S)
    cv.capsule(b, e, 0.012 * S, 0.007 * S, rgb(94, 62, 40), rgb(128, 96, 66), hamp=2.2, rough=0.85, shade=0.3)
    for _ in range(14):  # the scales' dark navels
        f = rng.random()
        w = _mix(0.011, 0.006, f) * S
        dot(cv, (_mix(b[0], e[0], f) + rng.uniform(-1, 1) * w, _mix(b[1], e[1], f) + rng.uniform(-1, 1) * w), 0.0017 * S, rgb(56, 38, 28), rough=0.9, hamp=0.6)


def extra_mastic(cv, rng, q, ang, S):
    for _ in range(int(rng.integers(8, 16))):
        c = rgb(150, 40, 38) if rng.random() < 0.72 else rgb(34, 26, 28)
        dot(cv, (q[0] + rng.normal(0, 0.009) * S, q[1] + rng.normal(0, 0.009) * S), 0.0028 * S, c * rng.uniform(0.85, 1.15), rough=0.3)


def extra_camellia(cv, rng, q, ang, S):
    red = _mix(rgb(176, 22, 34), rgb(206, 44, 62), rng.random())
    flower(cv, rng, q, 0.04 * S, red, rgb(222, 176, 48), n=6, er=0.3, wide=1.15, rough=0.5)
    for _ in range(12):  # the stamens' anthers round the boss
        a, r_ = rng.uniform(0, 2 * math.pi), rng.uniform(0.004, 0.011) * S
        dot(cv, (q[0] + math.cos(a) * r_, q[1] + math.sin(a) * r_), 0.0017 * S, rgb(238, 204, 84), rough=0.6, hamp=0.5)


def extra_manuka(cv, rng, q, ang, S):
    flower(cv, rng, (q[0] + rng.normal(0, 0.006) * S, q[1] + rng.normal(0, 0.006) * S), 0.0075 * S, rgb(236, 232, 226), rgb(120, 40, 52), er=0.4, wide=1.05)


def extra_miconia(cv, rng, q, ang, S):
    ax, bud = rgb(176, 104, 100), rgb(208, 138, 152)

    def branch(p, a, ln, depth):
        e = (p[0] + _dir(a)[0] * ln, p[1] + _dir(a)[1] * ln)
        cv.capsule(p, e, 0.0016 * S, 0.0012 * S, ax, ax, rough=0.6)
        if depth:
            for f in (0.35, 0.65, 1.0):
                b = (_mix(p[0], e[0], f), _mix(p[1], e[1], f))
                for sg in (-1, 1):
                    branch(b, a + sg * rng.uniform(0.6, 1.0), ln * 0.4 * (1.2 - f * 0.5), depth - 1)
        else:
            if rng.random() < 0.35:
                flower(cv, rng, e, 0.0075 * S, rgb(214, 150, 176), rgb(230, 204, 90), er=0.3)
            else:
                dot(cv, e, 0.0034 * S, bud * rng.uniform(0.9, 1.1), rough=0.5)
    branch(q, ang, 0.1 * S, 2)


SPECIES = {
    # spray / bough: metres a spray's and a bough's card stand for (their cells' height). twig: colour at the
    # base and tip, tw: its width at the base (m). step: metres between leaves; arr: alternate, opposite, or a
    # brush all round; lang: a leaf's angle off the twig; frm: the bare share at the base; fork: (side twigs,
    # their angle, their length as a share) of a spray; nex: flowers / fruit clusters on the third spray.
    # reach: how far a leaf stands from its twig (m; a twig stops that far inside its cell).
    # bark: paint_bark's (dark, mid, light, streak, crack, warm, plates).
    "bramble": dict(reach=0.1, spray=0.46, bough=1.05, twig=BR_CANE, tw=0.006, leaf=leaf_bramble, step=0.062, arr="alt", lang=(0.75, 1.25), frm=0.06,
                    fork=(2, 0.75, 0.5), extra=extra_bramble, nex=3, cols=BR, term=1, curve=0.3,
                    bark=(rgb(60, 36, 40), rgb(96, 72, 56), rgb(108, 112, 66), 6.0, 0.25, rgb(118, 62, 60), 0.0)),
    "hollybush": dict(reach=0.075, spray=0.40, bough=0.95, twig=(rgb(70, 66, 50), rgb(62, 92, 44)), tw=0.006, leaf=leaf_holly, step=0.024, arr="alt",
                      lang=(0.6, 1.15), frm=0.14, fork=(2, 0.7, 0.55), extra=extra_holly, nex=3, cols=HO, term=2, curve=0.2,
                      bark=(rgb(60, 62, 54), rgb(104, 106, 94), rgb(134, 136, 122), 3.0, 0.15, rgb(84, 100, 70), 0.0)),
    "greywillow": dict(reach=0.07, spray=0.46, bough=1.05, twig=(rgb(92, 76, 58), rgb(112, 108, 68)), tw=0.005, leaf=leaf_willow, step=0.022, arr="alt",
                       lang=(0.5, 0.95), frm=0.16, fork=(2, 0.55, 0.6), extra=extra_willow, nex=0, cols=GW, term=2, curve=0.2,
                       bark=(rgb(62, 60, 52), rgb(112, 110, 98), rgb(150, 150, 138), 4.0, 0.3, rgb(108, 112, 86), 0.0)),
    "greenalder": dict(reach=0.082, spray=0.42, bough=1.0, twig=(rgb(84, 74, 60), rgb(98, 100, 58)), tw=0.005, leaf=leaf_alder, step=0.034, arr="alt",
                       lang=(0.7, 1.2), frm=0.12, fork=(2, 0.7, 0.55), extra=extra_alder, nex=2, cols=GA_, term=1, curve=0.25,
                       bark=(rgb(58, 54, 50), rgb(100, 96, 90), rgb(134, 132, 124), 2.0, 0.2, rgb(104, 92, 76), 0.0)),
    "mugo": dict(reach=0.06, spray=0.40, bough=0.9, twig=(rgb(74, 54, 40), rgb(110, 86, 58)), tw=0.012, leaf=leaf_needle, step=0.0045, arr="brush",
                 lang=(0.35, 0.8), frm=0.1, fork=(3, 0.55, 0.7), extra=extra_mugo, nex=1, cols=MU, term=3, curve=0.12,
                 bark=(rgb(42, 34, 30), rgb(96, 78, 66), rgb(132, 114, 100), 1.6, 0.6, rgb(124, 84, 60), 0.5)),
    "mastic": dict(reach=0.092, spray=0.38, bough=0.9, twig=(rgb(96, 70, 58), rgb(126, 72, 58)), tw=0.005, leaf=leaf_mastic, step=0.021, arr="alt",
                   lang=(0.55, 1.1), frm=0.1, fork=(3, 0.7, 0.55), extra=extra_mastic, nex=3, cols=MA, term=1, curve=0.25,
                   bark=(rgb(60, 54, 50), rgb(112, 104, 96), rgb(148, 142, 134), 3.0, 0.45, rgb(122, 100, 84), 0.2)),
    "camellia": dict(reach=0.095, spray=0.44, bough=1.0, twig=(rgb(98, 88, 72), rgb(88, 100, 52)), tw=0.005, leaf=leaf_camellia, step=0.03, arr="alt",
                     lang=(0.55, 1.1), frm=0.14, fork=(2, 0.65, 0.55), extra=extra_camellia, nex=1, cols=CA, term=2, curve=0.2,
                     bark=(rgb(84, 76, 64), rgb(132, 124, 108), rgb(166, 160, 144), 2.5, 0.15, rgb(140, 132, 100), 0.0)),
    "manuka": dict(reach=0.016, spray=0.5, bough=1.1, twig=(rgb(78, 62, 50), rgb(112, 92, 66)), tw=0.0035, leaf=leaf_manuka, step=0.0055, arr="brush",
                   lang=(0.5, 1.1), frm=0.05, fork=(10, 0.5, 0.5), extra=extra_manuka, nex=26, cols=MK, term=1, curve=0.25,
                   bark=(rgb(50, 40, 34), rgb(104, 88, 74), rgb(150, 134, 116), 5.0, 0.5, rgb(126, 94, 70), 0.6)),
    "miconia": dict(reach=0.2, spray=0.56, bough=1.15, twig=(rgb(96, 84, 64), rgb(112, 108, 64)), tw=0.007, leaf=leaf_miconia, step=0.085, arr="opp",
                    lang=(0.75, 1.15), frm=0.18, fork=None, extra=extra_miconia, nex=1, cols=MI, term=2, curve=0.2,
                    bark=(rgb(66, 58, 48), rgb(116, 104, 86), rgb(150, 140, 120), 3.0, 0.25, rgb(104, 108, 76), 0.0)),
}


def shoot(cv, rng, sp, p, ang, L, S, depth=0, w=None, nex=0, lum=1.0):
    """A leafy twig from p along ang, L long (atlas pixels), with `depth` orders of side twigs and `nex` flower or
    fruit clusters: the leaves behind first (darker), the wood, the side twigs, the leaves in front, the extras."""
    n, a = 6, ang
    rch = sp["reach"] * S + 3
    dx, dy = _dir(ang)
    rx = min(rch, cv.w / cv.sx * 0.3)  # (a twig running up the middle of a narrow cell: its leaves are checked one by one)
    room = min(((cv.w / cv.sx - rx - p[0]) / dx if dx > 0.2 else (p[0] - rx) / -dx if dx < -0.2 else 1e9),
               ((cv.h / cv.sy - rch - p[1]) / dy if dy > 1e-6 else (p[1] - rch) / -dy if dy < -1e-6 else 1e9))
    L = min(L, room * 0.94)
    if L < 6:
        return
    inside = lambda q, m: m <= q[0] <= cv.w / cv.sx - m and m <= q[1] <= cv.h / cv.sy - m
    bend = rng.normal(0, sp["curve"])
    pts, angs = [np.array(p, float)], [ang]
    for _ in range(n):
        a += bend / n + rng.normal(0, 0.035)
        pts.append(pts[-1] + _dir(a) * L / n)
        angs.append(a)

    def at(s):
        f = min(max(s / L, 0.0), 0.9999) * n
        i = int(f)
        return pts[i] + (pts[i + 1] - pts[i]) * (f - i), angs[i + 1]

    def leaves(back):
        s, k = (sp["frm"] + (0.03 if back else 0.0)) * L, int(rng.integers(2))
        step = sp["step"] * S * (1.6 if back else 1.0)
        l2 = lum * (0.68 if back else 1.0)
        while s < L * 0.985:
            q, a_ = at(s)
            size = S * (0.72 + 0.28 * math.sin(math.pi * min(s / L, 1.0)) ** 0.5) * rng.uniform(0.88, 1.08)
            sides = {"alt": (1 if k % 2 else -1,), "opp": (-1, 1), "brush": (-1, 1, 0)}[sp["arr"]]
            for sd in sides:
                la = a_ + sd * rng.uniform(*sp["lang"]) * (1.15 if back else 1.0) + rng.normal(0, 0.1) + (rng.normal(0, 0.3) if sd == 0 else 0.0)
                if inside(q + _dir(la) * sp["reach"] * size, 2.5):
                    sp["leaf"](cv, rng, q, la, size, l2 * rng.uniform(0.9, 1.06))
            s += step * rng.uniform(0.8, 1.2)
            k += 1
        if not back:
            for j in range(sp["term"]):
                sp["leaf"](cv, rng, pts[-1], angs[-1] + rng.normal(0, 0.1 + 0.25 * (j > 0)), S * 0.9, l2)

    leaves(True)
    w = sp["tw"] * S if w is None else w
    c0, c1 = sp["twig"]
    for i in range(n):
        cv.capsule(pts[i], pts[i + 1], max(_mix(w, w * 0.45, i / n), 1.0) * 0.5, max(_mix(w, w * 0.45, (i + 1) / n), 1.0) * 0.5,
                   _mix(c0, c1, i / n) * lum, _mix(c0, c1, (i + 1) / n) * lum, hamp=1.4, rough=0.8, shade=0.25)
    if depth and sp["fork"]:
        cnt, fa, fl = sp["fork"]
        for j in range(cnt):
            f = 0.14 + 0.62 * (j + rng.uniform(0.2, 0.8)) / cnt if sp["arr"] != "brush" or cnt > 4 else rng.uniform(0.1, 0.2)
            q, a_ = at(f * L)
            sd = 1 if j % 2 else -1
            shoot(cv, rng, sp, q, a_ + sd * fa * rng.uniform(0.75, 1.25), L * fl * (1.15 - 0.5 * f) * rng.uniform(0.85, 1.1), S, depth - 1, w * 0.6,
                  nex=0, lum=lum * rng.uniform(0.82, 1.0))
    leaves(False)
    for _ in range(nex):
        q, a_ = at(rng.uniform(0.25, 1.0) * L)
        off = _dir(a_ + rng.choice((-1, 1)) * 1.4) * rng.uniform(0.0, 0.05) * S * (0.4 if sp is SPECIES["hollybush"] else 1.0)
        sp["extra"](cv, rng, (q[0] + off[0], q[1] + off[1]), a_, S)


def sub_canvas(rect):
    return Canvas(int((rect[2] - rect[0]) * SS), int((rect[3] - rect[1]) * SS), SS, SS)


def blit(cv, sub, rect):
    x0, y0 = int(rect[0] * SS), int(rect[1] * SS)
    for k in ("rgb", "a", "hgt", "rough"):
        getattr(cv, k)[y0:y0 + sub.h, x0:x0 + sub.w] = getattr(sub, k)


def paint_spray(cv, rng, sp, rect, special, dead=False):
    """A spray cell: one twig with its side twigs, from the bottom centre (where its card joins the wood)."""
    sub = sub_canvas(rect)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    S = (h - 8) / sp["spray"]
    if dead:  # a dry, bare, forking twig (the mastic's foot)
        grey = dict(sp, twig=(rgb(104, 96, 86), rgb(138, 130, 118)), leaf=lambda *a: None, fork=(4, 0.7, 0.6), term=0, tw=0.006)
        shoot(sub, rng, grey, (w * 0.5, h - 2), rng.normal(0, 0.05), h - 14, S, depth=2)
    else:
        shoot(sub, rng, sp, (w * 0.5, h - 2), rng.normal(0, 0.05), h, S, depth=1, nex=sp["nex"] if special else 0)
    blit(cv, sub, rect)


def paint_bough(cv, rng, sp, rect, special):
    """A bough cell: a branch of twigs from the bottom centre, full enough to stand for a lobe of the shrub."""
    sub = sub_canvas(rect)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    S = (h - 8) / sp["bough"]
    leafy = sp["reach"] * S
    base, L = np.array([w * 0.5, h - 2.0]), h * 0.56
    a0 = rng.normal(0, 0.06)
    wood = sp["tw"] * S * 1.8
    c0 = sp["twig"][0]
    tip = base + _dir(a0) * L
    sub.capsule(base, tip, wood * 0.5, wood * 0.3, c0 * 0.9, c0, hamp=1.6, rough=0.85, shade=0.25)
    twigs = []
    nside = 12 if sp["arr"] != "opp" else 7
    for j in range(nside):
        f = 0.1 + 0.85 * (j + rng.uniform(0.25, 0.75)) / nside
        q = base + _dir(a0) * L * f
        sd = 1 if j % 2 else -1
        a = a0 + sd * rng.uniform(0.55, 1.05) * (1.1 - 0.35 * f)
        room = min((w * 0.5 - 4 - leafy) / max(abs(math.sin(a)), 0.2), (q[1] - 4 - leafy) / max(math.cos(a), 0.2))
        twigs.append((f, q, a, max(min(room, h * 0.6 * rng.uniform(0.8, 1.05)), 8.0)))
    twigs.append((1.0, tip, a0 + rng.normal(0, 0.1), max(h - 6 - leafy - L, 8.0) * 0.98))
    for f, q, a, ln in sorted(twigs, key=lambda t: -t[3]):
        shoot(sub, rng, sp, q, a, ln, S, depth=1, nex=(sp["nex"] + 1) // 2 if special and rng.random() < 0.6 else 0, lum=rng.uniform(0.8, 1.02))
    blit(cv, sub, rect)


def build_textures(atlas):
    rng = np.random.default_rng({"shrubsa": 7711, "shrubsb": 7722}[atlas])
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    for name in ATLAS_SPECIES[atlas]:
        sp = SPECIES[name]
        bark, sprays, boughs = cells(name)
        dark, mid, light, streak, crack, warm, plates = sp["bark"]
        paint_bark(cv, rng, bark, dark, mid, light, streak, 0, crack, warm=warm, plates=plates)
        for k, rect in enumerate(sprays):
            paint_spray(cv, rng, sp, rect, special=(k == 2), dead=(name == "mastic" and k == 1))
        for k, rect in enumerate(boughs):
            paint_bough(cv, rng, sp, rect, special=(k == 1))
    finish_cards(cv, atlas, 1.0)


# ----------------------------------------------------------------------------------------------
# the shrub as wood and sprays
# ----------------------------------------------------------------------------------------------
def dirh(a):
    return np.array([math.cos(a), 0.0, math.sin(a)])


def dir3(az, el):
    return np.array([math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el)])


def perp(a, hint=UP):
    e1 = hint - a * np.dot(hint, a)
    if np.linalg.norm(e1) < 1e-3:
        e1 = np.array([1.0, 0, 0]) - a * a[0]
    e1 = unit(e1)
    return e1, np.cross(a, e1)


def path(rng, p0, d0, L, n, pull=None, wig=0.0, floor=None):
    """A polyline of n steps from p0 heading d0: `pull(t, p, d)` is added to the heading at each step, `wig` kinks it."""
    pts, d = [np.asarray(p0, float)], unit(d0)
    for i in range(n):
        if pull is not None:
            d = unit(d + pull((i + 0.5) / n, pts[-1], d))
        if wig:
            d = unit(d + rng.normal(0, wig, 3))
        q = pts[-1] + d * L / n
        if floor is not None and q[1] < floor:
            q[1] = floor
        pts.append(q)
    return pts


def along(pts, t):
    """Point and unit tangent at fraction t of a polyline's length."""
    P = np.asarray(pts, float)
    seg = np.linalg.norm(P[1:] - P[:-1], axis=1)
    s = t * seg.sum()
    for i, ln in enumerate(seg):
        if s <= ln or i == len(seg) - 1:
            return P[i] + (P[i + 1] - P[i]) * min(s / max(ln, 1e-9), 1.0), unit(P[i + 1] - P[i])
        s -= ln


def length(pts):
    P = np.asarray(pts, float)
    return float(np.linalg.norm(P[1:] - P[:-1], axis=1).sum())


class Shrub:
    """Wood: (points, radii, order): order 0 the main stems (tubes at the full and mid levels, a ribbon at the far),
    1 branches (thin tubes, or ribbons), 2 twigs (ribbons). Sprays: (base, heading, face normal, length, kind)."""

    def __init__(self, name, seed):
        self.name, self.sp, self.rng = name, SPECIES[name], np.random.default_rng(seed)
        self.wood, self.sprays = [], []

    def limb(self, pts, r0, r1, order=0):
        self.wood.append(([np.asarray(p, float) for p in pts], list(np.linspace(r0, r1, len(pts))), order))
        return pts

    def spray(self, base, d, roll=0.5, scale=1.0, kind=0, lift=None):
        rng = self.rng
        base = np.asarray(base, float)
        L = self.sp["spray"] * scale
        d = unit(d)
        if base[1] + d[1] * L < 0.04:  # (not into the ground)
            d = unit(np.array([d[0], (0.04 - base[1]) / L, d[2]]))
        hor = np.array([base[0], 0.0, base[2]])
        hor = unit(hor) if np.linalg.norm(hor) > 0.05 else dirh(rng.uniform(0, 2 * math.pi))
        lf = unit(UP + 1.0 * hor) if lift is None else lift
        n = lf - d * np.dot(lf, d)
        if np.linalg.norm(n) < 0.25:
            n = hor - d * np.dot(hor, d)
        n = unit(n)
        a = rng.normal(0, roll)
        n = n * math.cos(a) + np.cross(d, n) * math.sin(a)
        self.sprays.append((base, d, n, L, kind, rng.random()))

    def foliage(self, pts, t0=0.2, t1=1.0, step=0.1, ang=0.9, up=0.25, roll=0.5, special=0.0, scale=(0.85, 1.1), tip=True, per=1, dmin=-0.3):
        """Sprays along a limb, turning round it by the golden angle: each leaves at `ang` to the limb, lifted by `up`."""
        rng = self.rng
        tot = length(pts)
        s, az = t0 * tot + rng.uniform(0, step), rng.uniform(0, 2 * math.pi)
        while s <= t1 * tot:
            p, t = along(pts, s / tot)
            e1, e2 = perp(t)
            for j in range(per):
                a = az + j * 2 * math.pi / per
                a_ = ang * rng.uniform(0.75, 1.2)
                d = t * math.cos(a_) + (e1 * math.cos(a) + e2 * math.sin(a)) * math.sin(a_) + UP * up
                d = unit(d)
                d[1] = max(d[1], dmin)
                self.spray(p, d, roll, rng.uniform(*scale), 2 if rng.random() < special else int(rng.integers(2)))
            az += GA + rng.normal(0, 0.3)
            s += step * rng.uniform(0.75, 1.25)
        if tip:
            p, t = along(pts, 1.0)
            self.spray(p, unit(t + rng.normal(0, 0.12, 3)), roll, rng.uniform(*scale), 2 if rng.random() < special else int(rng.integers(2)))


def bramble(seed, H, R, ncane, lop=0.0):
    """Canes arch out of two or three roots and come down again: some reach the ground and root."""
    s = Shrub("bramble", seed)
    rng = s.rng
    feet = [np.array([rng.normal(0, 0.16), 0.0, rng.normal(0, 0.16)]) for _ in range(3)]
    a0 = rng.uniform(0, 2 * math.pi)
    for i in range(ncane):
        az = a0 + GA * i + rng.normal(0, 0.35)
        reach = R * rng.uniform(0.5, 1.0) * (1 + 0.4 * math.cos(az - lop))
        top = H * (rng.uniform(0.5, 0.78) if i % 3 else rng.uniform(0.85, 1.0)) - 0.14
        end = rng.uniform(0.74, 1.0) if i % 2 else 1.0
        foot = feet[i % 3]
        side = np.cross(UP, dirh(az)) * rng.normal(0, 0.12)
        pts = []
        for t in np.linspace(0, end, 9):
            hgt = top * math.sin(math.pi * t ** 0.72) ** 0.85
            pts.append(foot + dirh(az) * reach * t + UP * hgt + side * math.sin(math.pi * t) * reach + rng.normal(0, 0.015, 3) * (0 < t < 1))
        pts[0][1] = 0.0
        pts[-1][1] = max(pts[-1][1], 0.0)
        s.limb(pts, 0.0085, 0.004, 0)
        s.foliage(pts, 0.1, 0.97, 0.1, ang=0.95, up=0.02, roll=0.6, special=0.16, tip=end < 1.0, scale=(0.7, 1.0), dmin=-0.5)
        for _ in range(int(rng.integers(1, 3))):  # a flowering side shoot off the top of the arch
            p, t = along(pts, rng.uniform(0.25, 0.6))
            d = unit(UP * rng.uniform(0.5, 1.0) + dirh(rng.uniform(0, 2 * math.pi)) * 0.7 + t * 0.4)
            br = path(rng, p, d, rng.uniform(0.3, 0.6), 2, pull=lambda t_, p_, d_: -UP * 0.25, wig=0.08)
            s.limb(br, 0.004, 0.002, 2)
            s.foliage(br, 0.25, 1.0, 0.12, ang=1.0, up=0.1, special=0.5, scale=(0.7, 1.0))
    return s


def hollybush(seed, H, leaders=1, lean=0.0):
    """A leader with short branches to the foot, shortening upwards: conical, but ragged and gappy."""
    s = Shrub("hollybush", seed)
    rng = s.rng
    gap = rng.uniform(0, 2 * math.pi)
    for k in range(leaders):
        h = H * (1.0 if k == 0 else rng.uniform(0.55, 0.7)) - 0.3
        az0 = rng.uniform(0, 2 * math.pi)
        d0 = unit(UP + dirh(az0) * (lean if k == 0 else 0.42))
        trunk = path(rng, (0.0, 0.0, 0.0) if k == 0 else dirh(az0) * 0.03, d0, h, 7, pull=lambda t, p, d: UP * 0.12, wig=0.07)
        s.limb(trunk, 0.03 if k == 0 else 0.02, 0.006, 0)
        n = int(h / 0.08)
        az = rng.uniform(0, 2 * math.pi)
        for i in range(n):
            f = 0.06 + 0.88 * (i + rng.uniform(0, 1)) / n
            p, t = along(trunk, f)
            az += GA + rng.normal(0, 0.25)
            ln = 0.33 * H * (1 - 0.8 * f) ** 0.8 * rng.uniform(0.55, 1.2) * (1.0 if k == 0 else 0.7)
            if math.cos(az - gap) > 0.6 and 0.25 < f < 0.6:
                ln *= 0.35  # a bay in one side
            if ln < 0.12:
                continue
            el = math.radians(rng.uniform(-8, 22) + 30 * f)
            br = path(rng, p, dir3(az, el), ln, 3, pull=lambda t_, p_, d_: UP * (0.3 * t_ - 0.1), wig=0.07)
            s.limb(br, 0.004 + 0.012 * ln, 0.003, 1)
            s.foliage(br, 0.2, 1.0, 0.1, ang=1.0, up=0.15, roll=0.6, special=0.07, scale=(0.75, 1.05))
            if ln > 0.4:
                q, tq = along(br, rng.uniform(0.35, 0.6))
                fk = path(rng, q, unit(tq + np.cross(UP, tq) * rng.choice((-1, 1)) * 0.9 + UP * 0.2), ln * 0.5, 2, wig=0.06)
                s.limb(fk, 0.004, 0.002, 2)
                s.foliage(fk, 0.3, 1.0, 0.11, ang=1.0, up=0.15, roll=0.6, special=0.07, scale=(0.75, 1.05))
        s.foliage(trunk, 0.8, 1.0, 0.09, ang=0.75, up=0.3, scale=(0.75, 1.0))
    return s


def greywillow(seed, H, nstem):
    """Many stems fanning from the foot, branching in their upper half: open, the stems seen through it."""
    s = Shrub("greywillow", seed)
    rng = s.rng
    a0 = rng.uniform(0, 2 * math.pi)
    for i in range(nstem):
        az = a0 + GA * i + rng.normal(0, 0.3)
        lean = math.radians(rng.uniform(6, 20) if i < 2 else rng.uniform(18, 44))
        h = (H - 0.35) * (rng.uniform(0.9, 1.0) if i < 2 else rng.uniform(0.55, 0.92))
        d0 = unit(UP * math.cos(lean) + dirh(az) * math.sin(lean) * 1.5)
        foot = dirh(az) * rng.uniform(0.02, 0.1)
        st = path(rng, foot, d0, h / math.cos(lean), 6, pull=lambda t, p, d: UP * 0.1, wig=0.05)
        s.limb(st, rng.uniform(0.017, 0.026), 0.005, 0)
        s.foliage(st, 0.72, 1.0, 0.13, ang=0.6, up=0.3, scale=(0.8, 1.05))
        for j in range(int(rng.integers(3, 6))):
            p, t = along(st, rng.uniform(0.38, 0.9))
            d = unit(t + dirh(rng.uniform(0, 2 * math.pi)) * rng.uniform(0.55, 0.95) + dirh(az) * 0.2)
            br = path(rng, p, d, rng.uniform(0.45, 0.9), 3, pull=lambda t_, p_, d_: UP * 0.14, wig=0.07)
            s.limb(br, 0.008, 0.003, 1)
            s.foliage(br, 0.25, 1.0, 0.15, ang=0.7, up=0.3, roll=0.7, scale=(0.8, 1.05))
    return s


def greenalder(seed, H, R, nstem, slope=0.0):
    """Stems pressed down the slope by the snow: leaving the foot almost level, then bowing up."""
    s = Shrub("greenalder", seed)
    rng = s.rng
    for i in range(nstem):
        back = i % 4 == 3
        az = slope + (math.pi + rng.normal(0, 0.5) if back else rng.uniform(-1.25, 1.25))
        ln = R * (rng.uniform(0.45, 0.65) if back else rng.uniform(0.75, 1.3))
        top = (H - 0.3) * (rng.uniform(0.55, 0.8) if back else rng.uniform(0.6, 1.0))
        el0 = math.radians(rng.uniform(4, 20))
        # a bow: out along the ground's fall, and up, more and more steeply
        pts = [np.zeros(3)]
        for t in np.linspace(0, 1, 8)[1:]:
            pts.append(dirh(az + 0.25 * rng.normal(0, 0.15) * t) * ln * (t ** 0.8) * 0.9 + UP * (math.tan(el0) * ln * t * 0.5 + top * t ** 2.1) + rng.normal(0, 0.012, 3))
        for q in pts[1:]:
            q[1] = max(q[1], 0.05)
        pts[0] = dirh(az) * rng.uniform(0.02, 0.1)
        s.limb(pts, rng.uniform(0.02, 0.03), 0.006, 0)
        s.foliage(pts, 0.7, 1.0, 0.12, ang=0.8, up=0.35, special=0.1)
        for j in range(int(rng.integers(3, 6))):  # the branches stand up off the top of the bow
            p, t = along(pts, rng.uniform(0.3, 0.92))
            d = unit(UP * rng.uniform(0.9, 1.4) + t * 0.6 + dirh(rng.uniform(0, 2 * math.pi)) * 0.5)
            br = path(rng, p, d, rng.uniform(0.3, 0.6) * min(1.0, H / 2.0), 3, pull=lambda t_, p_, d_: UP * 0.1, wig=0.08)
            s.limb(br, 0.008, 0.003, 1)
            s.foliage(br, 0.2, 1.0, 0.115, ang=0.95, up=0.2, roll=0.6, special=0.1)
    return s


def mugo(seed, H, R, nlimb):
    """Thick limbs lying out over the ground, then swept up like the arms of a candelabra; a brush on every shoot."""
    s = Shrub("mugo", seed)
    rng = s.rng
    a0 = rng.uniform(0, 2 * math.pi)
    for i in range(nlimb):
        az = a0 + 2 * math.pi * i / nlimb + rng.normal(0, 0.35)
        run = R * rng.uniform(0.3, 0.8) * (1.25 if i % 3 == 0 else 1.0)
        top = (H - 0.3) * rng.uniform(0.4, 1.0)
        pts = [dirh(az) * 0.04]
        for t in np.linspace(0, 1, 8)[1:]:
            lie = min(t / 0.55, 1.0)
            rise = max(t - 0.4, 0.0) / 0.6
            pts.append(dirh(az + rng.normal(0, 0.05)) * run * (0.85 * lie ** 0.9 + 0.2 * rise) + UP * (0.05 + 0.1 * lie + top * rise ** 1.5) + rng.normal(0, 0.02, 3))
        s.limb(pts, rng.uniform(0.035, 0.05), 0.012, 0)
        s.foliage(pts, 0.62, 1.0, 0.1, ang=0.6, up=0.45, roll=1.2, special=0.12, scale=(0.75, 1.0))
        for j in range(int(rng.integers(3, 6))):
            p, t = along(pts, rng.uniform(0.3, 0.9))
            d = unit(UP * rng.uniform(0.5, 1.3) + dirh(az + rng.normal(0, 1.2)) * 0.9)
            br = path(rng, p, d, rng.uniform(0.35, 0.75) * H / 1.6, 3, pull=lambda t_, p_, d_: UP * 0.3, wig=0.06)
            s.limb(br, 0.016, 0.007, 1)
            s.foliage(br, 0.25, 1.0, 0.1, ang=0.6, up=0.45, roll=1.2, special=0.12, scale=(0.75, 1.0))
    return s


def mastic(seed, H, R, nlimb):
    """Limbs of very different lengths forking twice: dense lobes at different heights; dry twigs at the foot."""
    s = Shrub("mastic", seed)
    rng = s.rng
    a0 = rng.uniform(0, 2 * math.pi)
    for i in range(nlimb):
        az = a0 + 2 * math.pi * i / nlimb + rng.normal(0, 0.3)
        big = i % 3 == 0
        el = math.radians(rng.uniform(50, 72) if big else rng.uniform(18, 48))
        ln = (H - 0.3) * rng.uniform(0.7, 1.0) / math.sin(el) * 0.9 if big else R * rng.uniform(0.55, 1.0)
        pts = path(rng, dirh(az) * 0.05, dir3(az, el), ln * 0.5, 3, pull=lambda t, p, d: UP * 0.05, wig=0.1, floor=0.04)
        s.limb(pts, rng.uniform(0.022, 0.032), 0.014, 0)
        for j in range(int(rng.integers(3, 5))):
            p, t = along(pts, 1.0 if j == 0 else rng.uniform(0.3, 0.95))
            d = unit(t + dirh(rng.uniform(0, 2 * math.pi)) * rng.uniform(0.3, 0.85) + UP * 0.15)
            br = path(rng, p, d, ln * 0.5 * rng.uniform(0.6, 1.0), 3, pull=lambda t_, p_, d_: UP * 0.08, wig=0.1, floor=0.1)
            s.limb(br, 0.012, 0.005, 1)
            s.foliage(br, 0.2, 1.0, 0.085, ang=1.0, up=0.25, roll=0.8, special=0.14)
            for k in range(2):
                q, tq = along(br, rng.uniform(0.3, 0.8))
                fk = path(rng, q, unit(tq + dirh(rng.uniform(0, 2 * math.pi)) * 0.9 + UP * 0.3), ln * 0.24 * rng.uniform(0.7, 1.1), 2, wig=0.1, floor=0.1)
                s.limb(fk, 0.005, 0.002, 2)
                s.foliage(fk, 0.2, 1.0, 0.085, ang=1.0, up=0.25, roll=0.8, special=0.14)
        for j in range(2):  # the dry twigs low on the limb
            p, t = along(pts, rng.uniform(0.1, 0.5))
            s.spray(p, unit(dirh(az + rng.normal(0, 0.9)) + UP * rng.uniform(-0.1, 0.5)), 1.0, rng.uniform(0.7, 1.0), 3)
    return s


def camellia(seed, H, ntrunk, flowers=0.12):
    """Upright: a trunk or two, ascending branches longest at mid-height, glossy leaves, scattered flowers."""
    s = Shrub("camellia", seed)
    rng = s.rng
    side = rng.uniform(0, 2 * math.pi)
    for k in range(ntrunk):
        h = (H - 0.35) * (1.0 if k == 0 else rng.uniform(0.6, 0.8))
        az0 = side + k * 2.6
        trunk = path(rng, dirh(az0) * 0.04 * k, unit(UP + dirh(az0) * (0.1 + 0.3 * (k > 0))), h, 6, pull=lambda t, p, d: UP * 0.1, wig=0.08)
        s.limb(trunk, 0.03 - 0.008 * k, 0.007, 0)
        n = int(h / 0.115)
        az = rng.uniform(0, 2 * math.pi)
        for i in range(n):
            f = 0.12 + 0.82 * (i + rng.uniform(0, 1)) / n
            p, t = along(trunk, f)
            az += GA + rng.normal(0, 0.3)
            ln = 0.34 * H * (0.35 + 0.65 * math.sin(math.pi * min(f * 1.15, 1.0)) ** 0.8) * rng.uniform(0.55, 1.15) * (1 + 0.3 * math.cos(az - side))
            br = path(rng, p, dir3(az, math.radians(rng.uniform(28, 58))), ln, 3, pull=lambda t_, p_, d_: UP * 0.12, wig=0.08)
            s.limb(br, 0.005 + 0.01 * ln, 0.003, 1)
            s.foliage(br, 0.25, 1.0, 0.095, ang=0.95, up=0.2, roll=0.7, special=flowers)
            if ln > 0.45:
                q, tq = along(br, rng.uniform(0.4, 0.65))
                fk = path(rng, q, unit(tq + np.cross(UP, tq) * rng.choice((-1, 1)) * 0.8 + UP * 0.3), ln * 0.5, 2, wig=0.06)
                s.limb(fk, 0.004, 0.002, 2)
                s.foliage(fk, 0.3, 1.0, 0.1, ang=0.95, up=0.2, roll=0.7, special=flowers)
        s.foliage(trunk, 0.82, 1.0, 0.09, ang=0.8, up=0.3, special=flowers)
    return s


def manuka(seed, H, nstem, flowers=0.0):
    """Wiry and upright: slender stems of different heights, many thin branches rising close to them."""
    s = Shrub("manuka", seed)
    rng = s.rng
    a0 = rng.uniform(0, 2 * math.pi)
    for i in range(nstem):
        az = a0 + GA * i + rng.normal(0, 0.3)
        lean = math.radians(rng.uniform(2, 9) if i == 0 else rng.uniform(6, 20))
        h = (H - 0.4) * (1.0 if i == 0 else rng.uniform(0.5, 0.92))
        st = path(rng, dirh(az) * 0.05 * (i > 0), unit(UP * math.cos(lean) + dirh(az) * math.sin(lean)), h, 7, pull=lambda t, p, d: UP * 0.06, wig=0.09)
        s.limb(st, rng.uniform(0.014, 0.022), 0.004, 0)
        s.foliage(st, 0.7, 1.0, 0.1, ang=0.45, up=0.5, special=flowers)
        for j in range(int(4 + h / 0.4)):
            p, t = along(st, rng.uniform(0.3, 0.92))
            d = unit(t * 1.3 + dirh(rng.uniform(0, 2 * math.pi)) * rng.uniform(0.4, 0.8))
            br = path(rng, p, d, rng.uniform(0.3, 0.65), 3, pull=lambda t_, p_, d_: UP * 0.18, wig=0.09)
            s.limb(br, 0.006, 0.002, 1)
            s.foliage(br, 0.15, 1.0, 0.105, ang=0.5, up=0.5, roll=0.9, special=flowers)
    return s


def miconia(seed, H, nstem):
    """Few arching stems; branches in opposite pairs; big leaves in pairs, nodding a little; panicles at the tips."""
    s = Shrub("miconia", seed)
    rng = s.rng
    a0 = rng.uniform(0, 2 * math.pi)
    for i in range(nstem):
        az = a0 + 2 * math.pi * i / nstem + rng.normal(0, 0.4)
        lean = math.radians(rng.uniform(6, 14) if i == 0 else rng.uniform(12, 26))
        h = (H - 0.4) * (1.0 if i == 0 else rng.uniform(0.55, 0.85))
        st = path(rng, dirh(az) * 0.04, unit(UP * math.cos(lean) + dirh(az) * math.sin(lean)), h / math.cos(lean), 6,
                  pull=lambda t, p, d: -UP * 0.07 * t + dirh(az) * 0.04, wig=0.05)
        s.limb(st, rng.uniform(0.016, 0.024), 0.006, 0)
        s.foliage(st, 0.5, 0.99, 0.17, ang=1.05, up=-0.05, roll=0.35, per=2, special=0.0, tip=False)
        p, t = along(st, 1.0)
        s.spray(p, unit(t + UP * 0.2), 0.4, 1.0, 2)
        ra = rng.uniform(0, math.pi)
        for j in range(int(rng.integers(3, 5))):  # (each pair turned a quarter from the last)
            f = rng.uniform(0.35, 0.85)
            p, t = along(st, f)
            e1, e2 = perp(t)
            ra += math.pi / 2
            for sg in (-1, 1):
                rad = (e1 * math.cos(ra) + e2 * math.sin(ra)) * sg
                br = path(rng, p, unit(t * 0.7 + rad + UP * 0.25), rng.uniform(0.35, 0.6) * (1.1 - 0.5 * f), 3,
                          pull=lambda t_, p_, d_: UP * 0.1 - UP * 0.2 * t_, wig=0.06)
                s.limb(br, 0.008, 0.004, 1)
                s.foliage(br, 0.3, 0.98, 0.16, ang=1.05, up=-0.05, roll=0.35, per=2, tip=False)
                q, tq = along(br, 1.0)
                s.spray(q, unit(tq + UP * 0.25), 0.4, 1.0, 2 if rng.random() < 0.6 else 0)
    return s


KINDS = {
    # name: (builder, the size wanted: height, the wider way across)
    "bramble_0": (lambda: bramble(8101, 0.84, 1.25, 11, lop=0.6), ((0.8, 1.3), (2.0, 3.0))),
    "bramble_1": (lambda: bramble(8112, 0.9, 1.0, 9, lop=3.9), ((0.8, 1.3), (2.0, 3.0))),
    "hollybush_0": (lambda: hollybush(8201, 2.75, 1, lean=0.06), ((1.8, 3.0), (1.0, 2.4))),
    "hollybush_1": (lambda: hollybush(8212, 2.05, 2, lean=0.12), ((1.8, 3.0), (1.0, 2.4))),
    "greywillow_0": (lambda: greywillow(8301, 3.8, 8), ((2.5, 4.0), (1.8, 4.2))),
    "greywillow_1": (lambda: greywillow(8312, 2.9, 7), ((2.5, 4.0), (1.8, 4.2))),
    "greenalder_0": (lambda: greenalder(8401, 1.95, 1.7, 9, slope=0.4), ((1.5, 2.5), (2.0, 4.0))),
    "greenalder_1": (lambda: greenalder(8412, 1.6, 1.35, 8, slope=2.7), ((1.5, 2.5), (2.0, 4.0))),
    "mugo_0": (lambda: mugo(8501, 1.55, 1.3, 8), ((1.0, 2.0), (2.0, 3.0))),
    "mugo_1": (lambda: mugo(8512, 1.1, 1.15, 7), ((1.0, 2.0), (2.0, 3.0))),
    "mastic_0": (lambda: mastic(8601, 2.0, 1.3, 7), ((1.2, 2.2), (1.6, 3.2))),
    "mastic_1": (lambda: mastic(8612, 1.45, 1.15, 6), ((1.2, 2.2), (1.6, 3.2))),
    "camellia_0": (lambda: camellia(8701, 2.85, 2, flowers=0.12), ((1.8, 3.0), (1.2, 2.6))),
    "camellia_1": (lambda: camellia(8712, 2.1, 3, flowers=0.07), ((1.8, 3.0), (1.2, 2.6))),
    "manuka_0": (lambda: manuka(8801, 2.55, 5, flowers=0.6), ((1.5, 3.0), (0.9, 2.2))),
    "manuka_1": (lambda: manuka(8812, 1.9, 4, flowers=0.0), ((1.5, 3.0), (0.9, 2.2))),
    "miconia_0": (lambda: miconia(8901, 2.4, 4), ((1.5, 2.5), (1.4, 3.0))),
    "miconia_1": (lambda: miconia(8912, 1.75, 3), ((1.5, 2.5), (1.4, 3.0))),
}
CROSS = ("mugo", "manuka")  # a brush is round: its spray is two cards crossed along the shoot
FAR_STEMS = {"greywillow": 5, "greenalder": 5, "mugo": 3, "manuka": 3, "hollybush": 1, "camellia": 2, "miconia": 3, "bramble": 0, "mastic": 2}


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def resample(pts, radii, n):
    idx = np.round(np.linspace(0, len(pts) - 1, min(n, len(pts) - 1) + 1)).astype(int)
    return [pts[i] for i in idx], [radii[i] for i in idx]


def ribbon(mb, pts, radii, rect, nfn, wide=1.6):
    """A twig too thin for a tube: a strip of bark, turned to face out of the shrub."""
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        o = nfn((a + b) * 0.5)
        sd = np.cross(b - a, o)
        if np.linalg.norm(sd) < 1e-6:
            sd = np.cross(b - a, UP + 0.1)
        sd = unit(sd)
        v0, v1 = (i % 2) * 1.0, ((i + 1) % 2) * 1.0
        q = [a - sd * radii[i] * wide, a + sd * radii[i] * wide, b + sd * radii[i + 1] * wide, b - sd * radii[i + 1] * wide]
        uv = [cell_uv(rect, 0.2, v0, 3), cell_uv(rect, 0.8, v0, 3), cell_uv(rect, 0.8, v1, 3), cell_uv(rect, 0.2, v1, 3)]
        quad_out(mb, q, uv, nfn)


def card(mb, base, d, nr, L, W, rect, nfn, droop=0.1, rows=3, flip=False):
    """A cut-out cell on a bent quad: from `base` (the cell's bottom centre) along `d`, its face to `nr`, the tip
    curling away from its face."""
    side = unit(np.cross(d, nr))
    cs = []
    for i in range(rows):
        f = i / (rows - 1)
        cs.append((np.asarray(base, float) + d * f * L - nr * droop * L * f * f, f))
    a, b = (1.0, 0.0) if flip else (0.0, 1.0)
    cn = lambda p: nfn(p, nr)
    for (ca, fa), (cb, fb) in zip(cs, cs[1:]):
        pts = [ca - side * W / 2, ca + side * W / 2, cb + side * W / 2, cb - side * W / 2]
        uv = [cell_uv(rect, a, fa, 2.5), cell_uv(rect, b, fa, 2.5), cell_uv(rect, b, fb, 2.5), cell_uv(rect, a, fb, 2.5)]
        quad_out(mb, pts, uv, cn)


def vcard(mb, base, d, nr, L, W, rect, nfn, fold=0.42, droop=0.1, flip=False):
    """A spray cell folded along its twig, the two halves raised towards `nr` as a twig holds its leaves: seen
    edge-on, it still shows a face."""
    side = unit(np.cross(d, nr))
    base = np.asarray(base, float)
    tip = base + d * L - nr * droop * L
    for sg in (-1, 1):
        wing = side * sg * math.cos(fold) + nr * math.sin(fold)
        face = unit(nr * math.cos(fold) - side * sg * math.sin(fold))
        u1 = 0.5 + (-sg if flip else sg) * 0.5
        pts = [base, base + wing * W / 2, tip + wing * W / 2, tip]
        uv = [cell_uv(rect, 0.5, 0.0, 2.5), cell_uv(rect, u1, 0.0, 2.5), cell_uv(rect, u1, 1.0, 2.5), cell_uv(rect, 0.5, 1.0, 2.5)]
        quad_out(mb, pts, uv, lambda p, face=face: nfn(p, face))


def kmeans(X, k, iters=12):
    """Clusters of points: farthest-point seeds (so that every outlying lobe has one), then Lloyd's steps."""
    X = np.asarray(X, float)
    k = min(k, len(X))
    c = [X[np.argmax(X[:, 1])]]
    d = np.linalg.norm(X - c[0], axis=1)
    for _ in range(k - 1):
        c.append(X[np.argmax(d)])
        d = np.minimum(d, np.linalg.norm(X - c[-1], axis=1))
    c = np.array(c)
    for _ in range(iters):
        lab = np.argmin(((X[:, None, :] - c[None, :, :]) ** 2).sum(-1), axis=1)
        for j in range(k):
            if (lab == j).any():
                c[j] = X[lab == j].mean(0)
    return lab


def wood_plan(s, lod, limit):
    """How each limb is drawn at this level, kept to under half of the triangles: [(points, radii, sides or 0 for a ribbon)]."""
    for cut in range(5):
        plan = []
        for pts, radii, order in s.wood:
            r0 = radii[0]
            if lod == "":
                if order == 0:
                    sides = (5 if r0 >= 0.034 else 4 if r0 >= 0.016 else 3) - (cut >= 3)
                    plan.append(resample(pts, radii, 7 - min(cut, 2)) + (max(sides, 3),))
                elif order == 1:
                    plan.append(resample(pts, radii, 2 if cut < 2 else 1) + ((3 if r0 >= 0.0075 and cut < 1 else 0),))
                else:
                    plan.append(resample(pts, radii, 2 if cut < 1 else 1) + (0,))
            elif lod == "_mid":
                if order == 0:
                    plan.append(resample(pts, radii, 4 - min(cut, 2)) + (3,))
                elif order == 1 and r0 >= 0.0075 and cut < 2:
                    plan.append(resample(pts, radii, 1) + (0,))
        tris = sum((len(p) - 1) * 2 * (sd if sd else 1) for p, r, sd in plan)
        if tris <= limit * (0.5 if lod == "" else 0.42):
            break
    return plan, tris


def emit(s, lod):
    sp, name, rng = s.sp, s.name, np.random.default_rng(99)
    bark, sprays, boughs = cells(name)
    mb = MeshBuilder()
    limit = LIMITS[lod]
    B = np.array([b + d * L * 0.5 for b, d, n, L, k, pr in s.sprays])
    lo, hi = B.min(0), B.max(0)
    c0 = np.array([(lo[0] + hi[0]) / 2, hi[1] * 0.35, (lo[2] + hi[2]) / 2])
    ext = np.maximum((hi - lo) / 2, 0.2)

    def nfn(p, face=None):
        v = unit((np.asarray(p, float) - c0) / ext) * 0.7 + UP * 0.3
        if face is not None:
            v = v + (face if np.dot(face, v) >= 0 else -face) * 0.6
        return unit(v)

    # the wood
    if lod != "_far":
        plan, wtris = wood_plan(s, lod, limit)
        for pts, radii, sides in plan:
            if sides:
                rr = [max(r, 0.004 if lod == "" else 0.007) for r in radii]
                tube(mb, pts, rr, sides, bark, VPER, ground=pts[0][1] < 0.03)
            else:
                ribbon(mb, pts, [max(r, 0.003 if lod == "" else 0.006) for r in radii], bark, nfn)
    else:
        mains = sorted([w for w in s.wood if w[2] == 0], key=lambda w: -length(w[0]))[:FAR_STEMS[name]]
        for pts, radii, order in mains:  # the legs: a ribbon each, up into the leaves
            cut = max(2, int(len(pts) * 0.7))
            p2, r2 = resample(pts[:cut], radii[:cut], 2 if name in ("greenalder", "mugo") else 1)
            ribbon(mb, p2, [max(r * 1.2, 0.016) for r in r2], bark, nfn)
    room = limit - len(mb.tris)

    aspect = lambda rect: (rect[2] - rect[0]) / (rect[3] - rect[1])
    if lod == "":
        per = 4 if name in CROSS else 2
        keep = sorted(s.sprays, key=lambda q: q[5])[:room // per]
        n4 = len(keep) if name in CROSS else max(0, min(len(keep), (room - 2 * len(keep)) // 2))
        for i, (b, d, n, L, kind, pr) in enumerate(keep):
            rect = sprays[1 if kind == 3 else (0 if name == "mastic" and kind == 1 else kind)]
            W = L * aspect(rect)
            if name in CROSS:
                card(mb, b, d, n, L, W, rect, nfn, droop=0.0, rows=2, flip=pr < 0.5)
                card(mb, b, d, np.cross(d, n), L, W, rect, nfn, droop=0.0, rows=2, flip=pr > 0.5)
            elif i < n4:
                vcard(mb, b, d, n, L, W, rect, nfn, droop=0.1 if kind != 3 else 0.0, flip=(pr * 7) % 1 < 0.5)
            else:
                card(mb, b, d, n, L, W, rect, nfn, droop=0.0, rows=2, flip=(pr * 7) % 1 < 0.5)
        s.stats = (len(s.sprays), len(keep), n4)
        return mb

    # the lower levels: the sprays in clusters, a pair of bough cards each
    live = [q for q in s.sprays if q[4] != 3]
    k = room // 4
    lab = kmeans([b + d * L * 0.5 for b, d, n, L, kind, pr in live], k)
    for j in range(lab.max() + 1):
        mem = [live[i] for i in np.nonzero(lab == j)[0]]
        if not mem:
            continue
        pts = np.array([q[0] for q in mem] + [q[0] + q[1] * q[3] for q in mem])
        c = pts.mean(0)
        Ls = float(np.mean([q[3] for q in mem]))
        u = unit(np.sum([q[1] for q in mem], axis=0) + (c - np.array([0, 0.2, 0])) * 0.3 + UP * 0.05)
        if lod == "_far" and abs(u[1]) < 0.5:
            u = UP  # (a low lobe: upright cards, to be seen from the side)
        nm = np.sum([q[2] for q in mem], axis=0)
        nm = nm - u * np.dot(nm, u)
        h = dirh(rng.uniform(0, 2 * math.pi))
        s1 = unit(np.cross(u, nm if (np.linalg.norm(nm) > 0.3 * len(mem) and lod != "_far") else h))
        s2 = np.cross(u, s1)
        t = (pts - c) @ u
        special = any(q[4] == 2 for q in mem) and (len(mem) < 4 or sum(q[4] == 2 for q in mem) * 3 >= len(mem))
        rect = boughs[1 if special else 0]
        for sd, wmin in ((s1, 0.0), (s2, 0.7)):
            w = np.abs((pts - c) @ sd).max() * 2 + Ls * 0.35
            if wmin:
                w = max(w, wmin * (np.abs((pts - c) @ s1).max() * 2 + Ls * 0.35))
            ln = t.max() - t.min() + Ls * 0.15
            ln, w = max(ln, Ls * 0.9), max(w, Ls * 0.7)
            base = c + u * t.min()
            if base[1] < 0.0:
                base = base - u * (base[1] / u[1]) if u[1] > 0.3 else base + UP * (-base[1])
            card(mb, base, u, np.cross(sd, u), ln, w, rect, nfn, droop=0.0, rows=2, flip=rng.random() < 0.5)
    return mb


_FULL = {}


def _box(mb):
    v = np.array(mb.verts, float)
    return v.min(0), v.max(0)


def build(name, lod=""):
    """The model at one level. The full one stands as it was grown; the others are set into its bounding box, so
    that all three have one origin and one size."""
    s = KINDS[name][0]()
    if name not in _FULL:
        full = finish_plant(emit(s, ""))
        _FULL[name] = _box(full), s.stats
        if lod == "":
            return full
    mb = finish_plant(emit(s, lod))
    if lod == "":
        return mb
    lo, hi = _box(mb)
    flo, fhi = _FULL[name][0]
    k = (fhi - flo) / np.maximum(hi - lo, 1e-9)
    assert 0.6 < k.min() and k.max() < 1.6, (name + lod, "does not fill the full model's box", k)
    mb.verts = [tuple(float(c) for c in (np.array(v) - lo) * k + flo) for v in mb.verts]
    return finish_plant(mb)


def kind_of(name):
    return name.split("_")[0]


ATLASES = {a: (lambda a=a: build_textures(a)) for a in ATLAS_SPECIES}
# For bu.check() and bu.load_model(): name -> (atlas, builder, triangle limit).
PLANTS = {name + lod: (atlas_of(kind_of(name)), (lambda name=name, lod=lod: build(name, lod)), LIMITS[lod]) for name in KINDS for lod in LODS}
OLD = {"bush_0": "bush", "bush_1": "bush"}  # (what these replace: drawn beside them in the line-up)


# ----------------------------------------------------------------------------------------------
# check
# ----------------------------------------------------------------------------------------------
def _srgb(c):
    c = np.asarray(c, float)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)


def cell_linear(atlas, rects, cache={}):
    """Mean linear colour of the opaque texels of some cells."""
    from PIL import Image
    if atlas not in cache:
        alb = np.asarray(Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB"), np.float64) / 255.0
        cache[atlas] = (np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4),
                        np.asarray(Image.open(os.path.join(TEX, atlas + "_mask.png")).convert("L")) >= 128)
    lin, mask = cache[atlas]
    px = np.concatenate([lin[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects])
    return px.mean(0), len(px) / sum((r[2] - r[0]) * (r[3] - r[1]) for r in rects)


def colours():
    """Each species' leaf colour: the mean of its plain bough (leaves, their shade and a little twig; what its far
    level mostly shows), as sRGB."""
    out = {}
    for atlas, names in ATLAS_SPECIES.items():
        for name in names:
            lin, cover = cell_linear(atlas, cells(name)[2][:1])
            c = np.round(_srgb(lin) * 255).astype(int)
            out[name] = c
            print('{"%s", 0x%02x%02x%02x},  // linear %s, its bough %.0f%% opaque' % (name, *c, np.round(lin, 4).tolist(), 100 * cover))
    return out


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved

    def fail(what):
        nonlocal ok
        ok = False
        print("   FAIL:", what)

    for name, (_, (hr, wr)) in KINDS.items():
        box = {}
        for lod in LODS:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + lod + ".glb"))
            acc = j["accessors"][j["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
            box[lod] = np.array(acc["min"] + acc["max"])
            if np.abs(box[lod] - box[""]).max() > 2e-3:
                fail("%s%s is not in the full model's box: %s vs %s" % (name, lod, box[lod].round(3).tolist(), box[""].round(3).tolist()))
        sz = box[""][3:] - box[""][:3]
        print("%-14s %.2f x %.2f x %.2f m (x, y, z), all three levels" % (name, *sz))
        if not hr[0] <= sz[1] <= hr[1]:
            fail("%s is %.2f m high, not %.1f-%.1f" % (name, sz[1], *hr))
        if not wr[0] <= max(sz[0], sz[2]) <= wr[1]:
            fail("%s is %.2f m across, not %.1f-%.1f" % (name, max(sz[0], sz[2]), *wr))
        if kind_of(name) in ("bramble", "mugo", "greenalder") and sz[1] > 0.8 * max(sz[0], sz[2]):
            fail("%s does not sprawl" % name)
        if abs(box[""][0] + box[""][3]) > 0.9 * sz[0] or abs(box[""][2] + box[""][5]) > 0.9 * sz[2]:
            fail("%s: the origin is not under the shrub" % name)
    # What the shrubs are for: a natural, restrained green (the round bush failed by being lime), a card full
    # enough to hold together far off, and each species a colour of its own.
    cols = colours()
    for name, c in cols.items():
        r, g, b = (int(v) for v in c)
        if not (g >= r and g > b and g <= 122 and (g - b) <= 0.5 * g and r >= 0.62 * g):
            fail("%s's leaves are not a dark, quiet green: %s" % (name, c.tolist()))
        if cell_linear(atlas_of(name), cells(name)[2])[1] < 0.33:
            fail("%s's boughs are too thin to stand for a lobe" % name)
    if not (cols["hollybush"].sum() < cols["greywillow"].sum() - 60 and cols["camellia"].sum() < cols["miconia"].sum() - 30):
        fail("the dark evergreens are not darker than the willow and the miconia")
    return ok


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def _all():
    return dict(PLANTS, **{n: (a, None, 0) for n, a in OLD.items()})


def _extent(name):
    j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
    acc = j["accessors"][j["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
    return acc["min"], acc["max"], j["accessors"][j["meshes"][0]["primitives"][0]["indices"]]["count"] // 3


def post(x, y=0.0, h=1.75):
    """A 1.75 m post banded every 25 cm."""
    import bpy
    for k in range(int(round(h / 0.25))):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(x, y, 0.25 * k + 0.125))
        ob = bpy.context.object
        ob.scale = (0.05, 0.05, 0.25)
        m = bpy.data.materials.new("post")
        m.use_nodes = True
        m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = ((0.8, 0.05, 0.03, 1) if k % 2 == 0 else (0.9, 0.9, 0.9, 1))
        ob.data.materials.append(m)


def _ground(sc):
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.16, 0.13, 0.075, 1)
    return sc


def render_row(names, out, width=2400, gap=0.35, el=5.0, samples=20):
    """The post, then the models side by side at one scale (an orthographic camera); returns each one's x in the
    picture (0..1) and the picture's height."""
    import bpy
    bp.reset_scene()
    saved = bu.PLANTS
    bu.PLANTS = _all()
    try:
        x, obs, xs = 0.3, [], []
        post(0.0)
        top = 1.75
        for name in names:
            lo, hi, _ = _extent(name)
            x += -lo[0] + gap
            obs += bu.load_model(name, x=x)
            xs.append(x)
            x += hi[0]
            top = max(top, hi[1])
        x0, x1 = -0.3, x + gap
        height = top * 1.06 + 0.5
        res = (width, int(width * height / (x1 - x0)) // 2 * 2)
        sc = _ground(bu.stage(res, samples=samples))
        cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
        cam.data.type = "ORTHO"
        cam.data.ortho_scale = x1 - x0
        e = math.radians(el)
        ctr = np.array([(x0 + x1) / 2, 0.0, height * 0.5 - 0.42])
        cam.location = tuple(ctr + np.array([0.0, -math.cos(e), math.sin(e)]) * 40.0)
        cam.rotation_euler = (math.pi / 2 - e, 0.0, 0.0)
        cam.data.clip_end = 200
        sc.collection.objects.link(cam)
        sc.camera = cam
        sc.render.filepath = out
        bpy.ops.render.render(write_still=True)
        print("rendered", out)
    finally:
        bu.PLANTS = saved
    return [(v - x0) / (x1 - x0) for v in xs]


def _label(path, names, xs, title=None):
    from PIL import Image, ImageDraw, ImageFont
    try:
        font = ImageFont.load_default(size=17)
    except TypeError:
        font = ImageFont.load_default()
    im = Image.open(path).convert("RGB")
    dr = ImageDraw.Draw(im)
    for i, (name, x) in enumerate(zip(names, xs)):
        label = "%s  %d" % (name, _extent(name)[2])
        tw = dr.textlength(label, font=font)
        dr.text((min(max(x * im.width - tw / 2, 2), im.width - tw - 2), im.height - 24 - 20 * (i % 2)), label, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    if title:
        dr.text((8, 6), title, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return im


def render_species(kind, out=None, samples=28):
    """One species close up, as from 5 m: the old bush, the post, both shrubs; under them their mid and far levels small."""
    from PIL import Image
    names = ["bush_0"] + [kind + "_%d" % i for i in range(2)]
    p = "/tmp/shrub_%s_a.png" % kind
    xs = render_row(names, p, width=1500, samples=samples, el=8.0)
    top = _label(p, names, xs, "%s: the round bush it replaces (left), a 1.75 m post, the two shrubs (triangles)" % kind)
    low = [kind + "_%d%s" % (i, lod) for lod in ("_mid", "_far") for i in range(2)]
    p = "/tmp/shrub_%s_b.png" % kind
    xs = render_row(low, p, width=1500, samples=samples, el=8.0)
    bot = _label(p, low, xs, "its mid and far levels")
    bot = bot.resize((bot.width // 2, bot.height // 2), Image.LANCZOS)
    im = Image.new("RGB", (top.width, top.height + bot.height), (24, 22, 18))
    im.paste(top, (0, 0))
    im.paste(bot, (0, top.height))
    out = out or os.path.join(PREV, "shrub_%s.png" % kind)
    im.save(out)
    print("wrote", out)


def render_lineup(out, samples=20):
    """Six rows: the full, mid and far levels of each atlas's shrubs, each row beside the post and the old bush."""
    from PIL import Image
    rows = []
    for lod, what in (("", "full (up to 1,500 triangles)"), ("_mid", "mid (up to 350)"), ("_far", "far (up to 50; seen from 45 m out)")):
        for atlas, names in ATLAS_SPECIES.items():
            row = ["bush_0"] + [n + "_%d%s" % (i, lod) for n in names for i in range(2)]
            p = "/tmp/shrubs_row_%s%s.png" % (atlas, lod)
            xs = render_row(row, p, width=2400, samples=samples)
            rows.append(_label(p, row, xs, "%s, %s; left: a 1.75 m post and the round bush these replace" % (atlas, what)))
    im = Image.new("RGB", (2400, sum(r.height for r in rows)), (24, 22, 18))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out, quality=88)
    print("wrote", out)
    if os.path.isdir(os.path.dirname(LINEUP_COPY)):
        im.save(LINEUP_COPY, quality=88)
        print("wrote", LINEUP_COPY)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in KINDS or a in SPECIES]
    what = {a for a in args if a not in names and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names or kind_of(n) in names
    if "textures" in what:
        for atlas, names_ in ATLAS_SPECIES.items():
            if not names or any(kind_of(n) in names_ for n in names):
                build_textures(atlas)
                print("wrote", atlas, "atlas")
    if "models" in what:
        for name in KINDS:
            if not sel(name):
                continue
            for lod in LODS:
                mb = build(name, lod)
                assert len(mb.tris) <= LIMITS[lod], (name + lod, len(mb.tris), "over the triangle budget")
                bp.export_model(name + lod, atlas_of(kind_of(name)), mb)
            lo, hi = _FULL[name][0]
            print("%s: %.2f m high, %.2f x %.2f m across; sprays grown %d, kept %d (%d bent)" % ((name, hi[1], hi[0] - lo[0], hi[2] - lo[2]) + _FULL[name][1]))
    if "check" in what and not check():
        sys.exit(1)
    if "colours" in what:
        colours()
    if "previews" in what:
        if "lineup" not in args:
            for kind in SPECIES:
                if not names or kind in names or any(kind_of(n) == kind for n in names):
                    render_species(kind)
        if not names or "lineup" in args:
            render_lineup(os.path.join(PREV, "shrubs_lineup.jpg"))


if __name__ == "__main__":
    main()
