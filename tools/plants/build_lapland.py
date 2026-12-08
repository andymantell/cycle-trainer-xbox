# build_lapland.py - the Winter stage as Finnish Lapland in late winter (Yllas, Levi, Pallas-Yllastunturi), textured:
#
#   atlas "lapland":
#       lapspruce_0..2  Norway spruce (Picea abies, the narrow northern form): a candle 9, 13 and 17 m tall and a
#                       fifth of that wide, short boughs hanging tier under tier, snow lying on every one, the dark
#                       blue-green needles showing under it; skirted to the snow.
#       tykky_0..2      the same spruce on a fell top under its crown-snow load (tykky: rime and snow, tonnes of it):
#                       a lumpy white "snow ghost" 3.5, 5 and 7 m tall, dark needles only in the gaps under the
#                       lumps; tykky_1 bent over in a hook. Opaque geometry but for a few rimed bough ends.
#       lappine_0/1     Scots pine (Pinus sylvestris), 14 and 18 m: a straight bare trunk, grey-brown below and
#                       orange above, a small rounded crown of needle tufts with the snow lying on them.
#       fellbirch_0/1   mountain birch (Betula pubescens ssp. czerepanovii), 4 and 6 m, leafless: two to four
#                       crooked stems from one base, white-grey bark with dark marks, the twigs white with hoar.
#       kelo_0          a kelo: a dead pine standing silver-grey without its bark, 9 m, a few broken limbs, snow on them.
#       twigs_0/1       what stands out of the snow on an open bog: red-brown willow shoots (Salix), 0.7 m, and the
#                       grey twigs of dwarf birch (Betula nana) with a few dead leaves left, 1.1 m.
#       buried_0/1      a young spruce all but buried: a white mound 1.2 and 2 m tall, a few dark tips out of it.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_lapland.py              # textures + models + check + previews
#     python3 -I tools/plants/build_lapland.py textures     # only the atlas
#     python3 -I tools/plants/build_lapland.py models       # only the .glb files, far twins too (needs the atlas)
#     python3 -I tools/plants/build_lapland.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_lapland.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_lapland.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_lapland.py models previews tykky_1     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{lapspruce_0..2,tykky_0..2,lappine_0/1,fellbirch_0/1,kelo_0,twigs_0/1,buried_0/1}.glb
#         and twigs_0/1_far.glb, buried_0/1_far.glb (the trees, 2 m and over, are baked into impostors far off)
#     game/assets/plants/textures/lapland_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, lapland_lineup.png
#
# Conventions as build_last.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL,
# TEXCOORD_0, material "plant:lapland", no images embedded, baseColorFactor = mean linear colour of the atlas's
# opaque texels, DirectX normal maps, UVs inside [0,1]. The spruces are skirted to the snow (their lowest boughs
# keep SKIRT above the base, so that they lie on the snow and not in it). Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_more as bm  # noqa: E402
import build_last as bl  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, cell_uv, fbm, finish_cards, fit, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, _twig, card, finish_plant, paint_bark, tube  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "lapland"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
SP_BARK = (0, 0, 48, 512)  # spruce bark (opaque, as all of this column)
PI_BARK = (48, 0, 96, 512)  # the pine's lower trunk: grey-brown plates
PI_ORANGE = (96, 0, 144, 512)  # and its upper trunk and limbs: thin flaking orange bark
BI_BARK = (144, 0, 192, 512)  # birch: white-grey, dark lenticels and scars
KELO = (0, 512, 48, 1024)  # the kelo's bare silver wood, its grain in a spiral
SNOW_T = (48, 512, 192, 832)  # rime and snow: once round a snow body, SNOW_VPER metres of it to the strip's height
GAP_T = (48, 832, 192, 1024)  # the same with the needles showing through in its middle (white round its edge): the
SNOW_VPER = 2.4               # whole of it on each face of a body's underside that shows them
LS_WHOLE = [(192, 0, 332, 600), (332, 0, 472, 600)]  # a whole candle spruce from the side
LS_SIDES = [(472, 0, 748, 170), (748, 0, 1024, 170), (472, 170, 748, 340), (748, 170, 1024, 340)]  # a bough from the side, the trunk on the left:
LS_DROP = (0.4, 0.3, 0.2, 0.08)  # how far its end hangs below its foot, of its length; its foot LS_ATTACH down the cell
LS_ATTACH = (0.18, 0.2, 0.26, 0.36)
LP_TUFTS = [(472, 340, 748, 600), (748, 340, 1024, 600)]  # a pine's branch end: needle tufts, snow on them; its foot at the bottom
BI_SPRAYS = [(192, 600, 469, 860), (469, 600, 746, 860), (746, 600, 1024, 860)]  # hoar-white birch twigs, the foot at the bottom
TW_SIDE = [(192, 860, 400, 1024), (400, 860, 608, 1024)]  # willow shoots; dwarf birch with dead leaves: out of the snow
BU_TIP = (608, 860, 748, 1024)  # the tip of a young spruce, snow on it
RIME = (748, 860, 1024, 1024)  # a bough end cased in rime, the trunk on the left, its foot RIME_ATTACH down the cell
RIME_ATTACH = 0.3

SNOW = (rgb(244, 247, 251), rgb(214, 224, 240), rgb(176, 192, 220))  # in the sun, in the sky's light, in shade
NEEDLE = (rgb(13, 27, 23), rgb(27, 50, 40), rgb(50, 78, 58))  # spruce: dark blue-green
PINE = (rgb(26, 42, 30), rgb(50, 72, 46), rgb(86, 106, 68))  # pine: greyer, more olive
FROST = (rgb(240, 244, 250), rgb(204, 216, 235))


# ----------------------------------------------------------------------------------------------
# painting: the opaque strips
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def _noise(rng, rect, beta, fmin, sx=1.0, sy=1.0):
    """Noise over a cell, the same grain both ways in pixels (sx, sy stretch it); fmin in cycles across the cell."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    return fbm(rng, h * SS, w * SS, beta, fmin, sx=sx, sy=sy * w / h)


def _tile(cv, rect, col, hgt, rough):
    s = _sub(rect)
    cv.rgb[s], cv.a[s], cv.hgt[s], cv.rough[s] = col, 1.0, hgt, rough


def paint_snow_tile(cv, rng, rect, gaps):
    """Rime: lumps in the light with blue hollows between them, a fine crust over it. With `gaps`, the frosted dark
    needles show through in patches across its middle."""
    st = 3.0  # (the strips lie stretched on the bodies: painted as much taller)
    n, g = _noise(rng, rect, 2.5, 2, sy=st), _noise(rng, rect, 1.0, 10, sy=st)
    t = smoothstep(-2.6, 0.0, n + 0.15 * g)[..., None]  # white, the hollows faintly blue
    col = SNOW[1] * 0.75 + SNOW[2] * 0.25 + (SNOW[0] - SNOW[1] * 0.75 - SNOW[2] * 0.25) * t
    hgt, rough = 1.6 * n + 0.3 * g, np.clip(0.86 + 0.04 * g, 0, 1)
    if gaps:
        h, w = n.shape
        band = np.sin(np.pi * (np.arange(h) + 0.5) / h)[:, None] ** 0.6 * np.sin(np.pi * (np.arange(w) + 0.5) / w)[None, :] ** 0.5
        m = smoothstep(0.25, 0.75, (_noise(rng, rect, 2.2, 2, sy=st) + 0.75) * band + 1.6 * (band - 1))
        k = _noise(rng, rect, 1.4, 6, sx=2.0, sy=st)  # the needles' cords hang: streaked downwards
        dark = NEEDLE[0] + (NEEDLE[2] - NEEDLE[0]) * smoothstep(-0.6, 1.6, k)[..., None]
        dark = dark + (FROST[1] - dark) * (smoothstep(0.9, 1.7, g) * 0.8)[..., None]  # hoar on them
        col = col * (1 - 0.25 * smoothstep(0.0, 0.3, m))[..., None]  # the snow's edge over the gap in shade
        col = col + (dark - col) * m[..., None]
        hgt = hgt - 3.0 * m + 0.5 * k * m
        rough = rough * (1 - m) + 0.6 * m
    _tile(cv, rect, col, hgt, rough)


def paint_birch_bark(cv, rng, rect):
    """Fell birch: chalky white-grey, peeling across, the lenticels dark dashes, black where a branch was."""
    n, big = _noise(rng, rect, 1.8, 1, sx=4.0), _noise(rng, rect, 2.4, 1)
    col = _mix(rgb(226, 222, 214), rgb(168, 164, 162), smoothstep(-0.3, 1.8, n)[..., None])
    col = col + (rgb(206, 190, 176) - col) * (smoothstep(0.4, 1.6, big) * 0.5)[..., None]  # the warmer under-bark
    sc = smoothstep(1.35, 1.75, _noise(rng, rect, 2.6, 1, sx=1.6))[..., None]
    col = col + (rgb(44, 40, 38) - col) * sc
    _tile(cv, rect, col, 0.8 * n - 1.5 * sc[..., 0], np.clip(0.7 + 0.2 * sc[..., 0], 0, 1))
    for _ in range(150):
        ln, y = rng.uniform(2, 9), rng.uniform(rect[1] + 2, rect[3] - 2)
        x = rng.uniform(rect[0] + 2, rect[2] - 2 - ln)
        c = _mix(rgb(52, 46, 44), rgb(110, 100, 96), rng.random())
        cv.capsule((x, y), (x + ln, y + rng.normal(0, 0.3)), 0.5, 0.35, c, c, hamp=-0.6, rough=0.85, shade=0.0)


def build_textures():
    rng = np.random.default_rng(8101)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_bark(cv, rng, SP_BARK, rgb(46, 38, 36), rgb(92, 78, 70), rgb(128, 116, 106), 2.2, 0, 0.45, warm=rgb(112, 88, 72), plates=0.5)
    paint_bark(cv, rng, PI_BARK, rgb(62, 50, 44), rgb(122, 102, 88), rgb(160, 144, 128), 2.6, 0, 0.55, warm=rgb(132, 96, 70), plates=0.7)
    paint_bark(cv, rng, PI_ORANGE, rgb(128, 62, 28), rgb(186, 106, 50), rgb(222, 150, 84), 1.6, 0, 0.25, warm=rgb(204, 132, 80), plates=0.9)
    lo, hi = _sub(PI_BARK), _sub(PI_ORANGE)  # the lower trunk's strip turns to the upper's orange towards its top
    k = smoothstep(0.62, 0.12, np.linspace(0, 1, cv.rgb[lo].shape[0]))[:, None]
    k = np.clip(k * (1 + 0.5 * fbm(rng, *cv.a[lo].shape, 2.0, 2)), 0, 1)
    cv.rgb[lo] = cv.rgb[lo] + (cv.rgb[hi] - cv.rgb[lo]) * k[..., None]
    cv.hgt[lo] = cv.hgt[lo] + (cv.hgt[hi] - cv.hgt[lo]) * k
    paint_birch_bark(cv, rng, BI_BARK)
    paint_bark(cv, rng, KELO, rgb(78, 76, 76), rgb(146, 146, 148), rgb(190, 190, 192), 5.0, 0.6, 0.6, warm=rgb(150, 138, 124))
    paint_snow_tile(cv, rng, SNOW_T, False)
    paint_snow_tile(cv, rng, GAP_T, True)
    saved = bl.SPRUCE, bl.snow
    bl.SPRUCE, bl.snow = NEEDLE, snow  # (build_last's strands and boughs, in this atlas's colours and under its snow)
    try:
        paint_candle(cv, rng, LS_WHOLE[0], 21)
        paint_candle(cv, rng, LS_WHOLE[1], 25)
        for rect, drop, attach in zip(LS_SIDES, LS_DROP, LS_ATTACH):
            bl.paint_snow_side(cv, rng, rect, drop, attach)
        for rect in LP_TUFTS:
            paint_pine_tuft(cv, rng, rect)
        for rect in BI_SPRAYS:
            paint_frost_spray(cv, rng, rect)
        paint_shrub(cv, rng, TW_SIDE[0], 11, (rgb(104, 38, 26), rgb(176, 88, 46)), 0.0)
        paint_shrub(cv, rng, TW_SIDE[1], 9, (rgb(54, 44, 42), rgb(112, 96, 88)), 0.3)
        paint_tip(cv, rng, BU_TIP)
        paint_rime_bough(cv, rng, RIME)
    finally:
        bl.SPRUCE, bl.snow = saved
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# painting: the cards
# ----------------------------------------------------------------------------------------------
def snow(cv, rng, a, b, ra, rb, lit=1.0, under=0.4, hb=2.0):
    """Snow lying from a to b, in lumps: each lump's underside in blue shade, its top in the light."""
    a, b = np.array(a, float), np.array(b, float)
    r = max(ra, rb)
    for u in np.linspace(0, 1, max(1, int(np.linalg.norm(b - a) / (r * 0.9))) + 1):
        if rng.random() < 0.1:
            continue
        c = a + (b - a) * u + rng.normal(0, 0.2 * r, 2)
        rr = (ra + (rb - ra) * u) * rng.uniform(0.7, 1.25)
        e = c + np.array([rr * rng.uniform(-0.5, 0.5), rr * rng.normal(0, 0.15)])
        sh = _mix(SNOW[2], SNOW[1], rng.random() * 0.6)
        off = np.array([0.0, under * rr])
        cv.capsule(c + off, e + off, rr, rr, sh, sh, hamp=1.4, rough=0.9, shade=0.0, hbase=hb)
        col = _mix(SNOW[1], SNOW[0], float(np.clip(lit + rng.normal(0, 0.12), 0, 1))) * rng.uniform(0.97, 1.0)
        cv.capsule(c, e, rr * 0.9, rr * 0.9, col, col, hamp=2.4, rough=0.85, shade=0.05, hbase=hb + 0.4)


def candle_profile(t, ph=0.0):
    """Half the crown's width (of its greatest) at fraction t up it: all but straight sides, a long point; the
    boughs' ends uneven under their loads."""
    return min(1.0, 2.2 * max(0.0, 1 - t) ** 0.8) * (0.72 + 0.28 * (1 - t)) * (0.9 + 0.1 * math.sin(t * 23 + ph)) + 0.03


def paint_candle(cv, rng, rect, tiers):
    """The whole spruce from the side: short boughs hanging tier under tier, each under its pillow of snow, the dark
    branchlets in curtains from under it; the leader a spike of snow lumps."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    hw, hc = (rect[2] - rect[0]) * 0.5 - 5, rect[3] - rect[1] - 8
    ph = rng.uniform(0, 6.28)
    _twig(cv, rng, (cx, by), (cx, by - hc * 0.97), 6.0, 1.4, rgb(52, 42, 38), rgb(88, 72, 62), wig=0.002)
    for _ in range(int(hw * hc * 0.03)):  # the dark of the crown's inside
        t = rng.random() ** 1.05 * 0.94 + 0.02
        q = np.array([cx + rng.uniform(-1, 1) * hw * candle_profile(t, ph) * 0.7, by - t * hc])
        if _inside(q, rect, 6):
            bl._strand(cv, rng, q, math.pi + rng.normal(0, 0.4), rng.uniform(10, 18), bl.needle_col(rng, rng.uniform(0.0, 0.3)) * 0.9, rect, 0.0)
    for k in range(tiers - 1, -1, -1):  # from the top down: each tier hangs over the one below
        t = 0.03 + 0.9 * (k / (tiers - 1)) ** 1.03
        y = by - t * hc
        reach = hw * candle_profile(t, ph)
        el = math.radians(52 - 34 * t)  # how far below level the bough's end hangs
        jobs = [(s, 1.0, 0.0) for s in (-1, 1)] + [(1 if rng.random() < 0.5 else -1, rng.uniform(0.2, 0.6), rng.uniform(-0.2, 0.5)) for _ in range(2)]
        for s, share, dy in jobs:
            r = reach * share * rng.uniform(0.62, 1.1)
            y0 = y + (dy + rng.normal(0, 0.25)) * hc * 0.5 / tiers
            drop = min(r * math.tan(el) * rng.uniform(0.8, 1.15), by - 4 - y0)
            p0 = np.array([cx, y0])
            p1 = np.array([cx + s * r * 0.6, y0 - r * 0.06 + drop * 0.25])
            p2 = np.array([cx + s * r, y0 + drop])
            pts = [(1 - u) ** 2 * p0 + 2 * u * (1 - u) * p1 + u * u * p2 for u in np.linspace(0, 1, max(4, int(r / 5)) + 1)]
            pts = [p for p in pts if _inside(p, rect, 5)]
            if len(pts) < 3:
                continue
            m = len(pts) - 1
            lit = float(np.clip(0.55 + 0.25 * s + rng.normal(0, 0.12), 0, 1))  # the sun from the right
            hb = 0.6 + 2.0 * (1 - k / tiers) + (0.8 if share < 1 else 0.0)
            for j, p in enumerate(pts):  # the hanging branchlets
                f = j / m
                for _ in range(2):
                    ln = (6 + (0.3 * hc / tiers + 9) * math.sin(math.pi * min(1.0, 0.25 + f * 0.8)) ** 0.8) * rng.uniform(0.6, 1.1)
                    bl._strand(cv, rng, p + rng.normal(0, 1.0, 2), math.pi - s * rng.uniform(0.0, 0.5), ln, bl.needle_col(rng, lit * rng.uniform(0.3, 1.0)), rect, hb)
            for da in (-0.4, 0.3):  # the shoots at its end
                bl._strand(cv, rng, pts[-1], s * (math.pi / 2 + el * 0.8) + da * 0.8, rng.uniform(6, 10), bl.needle_col(rng, 0.5 + 0.5 * lit), rect, hb + 0.2)
            thick = (2.4 + 0.02 * hw + 2.0 * (1 - t)) * (0.85 if share < 1 else 1.0) * rng.uniform(0.75, 1.15)
            for j in range(m):  # the snow along its top
                f = (j + 0.5) / m
                if f < 0.05 or rng.random() < 0.12:
                    continue
                rr = thick * (0.6 + 0.6 * math.sin(math.pi * min(1.0, 0.2 + 0.8 * f)) ** 0.7) * rng.uniform(0.85, 1.2)
                up = np.array([0.0, -rr * 0.55])
                snow(cv, rng, pts[j] + up, pts[j + 1] + up, rr, rr * rng.uniform(0.85, 1.1), lit=float(np.clip(lit + rng.normal(0.1, 0.1), 0, 1)), hb=hb + 1.0)
    top = np.array([cx, by - hc * 0.975])
    for j in range(6):  # the leader
        q = top + np.array([rng.normal(0, 0.6), 5.0 * j])
        for s in (-1, 1):
            bl._strand(cv, rng, q, s * rng.uniform(1.2, 2.0), 4 + 1.6 * j, bl.needle_col(rng, 0.7), rect, 3.0)
    for j in range(4):
        q = top + np.array([rng.normal(0, 1.0), 3 + 8.0 * j])
        snow(cv, rng, q, q + (rng.normal(0, 1.5), 4), 2.2 + 0.7 * j, 2.8 + 0.7 * j, hb=4.0)


def paint_pine_tuft(cv, rng, rect):
    """A Scots pine's branch end: orange twigs fanning up from the cell's foot, each ending in tufts of long needles;
    snow lying on the tufts."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    tufts = []
    for k in range(9):
        a = (k - 4) / 4 * 1.25 + rng.normal(0, 0.08)
        ln = min(h * rng.uniform(0.5, 0.74), (w * 0.5 - 30) / max(abs(math.sin(a)), 0.2))
        end = foot + _dir(a) * ln
        mid = foot + _dir(a * 0.7) * ln * 0.55
        _twig(cv, rng, foot, mid, 5.0, 3.2, rgb(96, 62, 40), rgb(150, 92, 52), wig=0.03)
        _twig(cv, rng, mid, end, 3.2, 1.8, rgb(118, 72, 42), rgb(168, 104, 58), wig=0.04)
        tufts += [(end, a, rng.uniform(24, 32)), (mid + rng.normal(0, 4, 2), a + rng.normal(0, 0.5), rng.uniform(20, 26))]
        for _ in range(3):
            tufts.append((_mix(mid, end, rng.uniform(0.2, 1.0)) + rng.normal(0, 12, 2), a + rng.normal(0, 0.6), rng.uniform(18, 26)))
    tufts.sort(key=lambda q: -q[0][1])  # the lowest first: the upper ones stand before them
    for i, (p, a, r) in enumerate(tufts):
        lit = float(np.clip(0.25 + 0.6 * (foot[1] - p[1]) / h + rng.normal(0, 0.15), 0, 1))
        for layer in range(2):
            for _ in range(70):
                ang = a * 0.5 + rng.normal(0, 1.1)
                q = p + _dir(ang) * r * rng.uniform(0.55, 1.0)
                if not _inside(q, rect, 3):
                    continue
                l2 = lit * (0.4 if layer == 0 else 1.0) * rng.uniform(0.5, 1.2)
                c = (_mix(PINE[0], PINE[1], l2 * 2) if l2 < 0.5 else _mix(PINE[1], PINE[2], min(1.0, l2 * 2 - 1))) * rng.uniform(0.9, 1.1)
                cv.capsule(p + rng.normal(0, 1.5, 2), q, 1.0, 0.55, c * 0.85, c * 1.1, hamp=0.9, rough=0.5, shade=0.12, hbase=0.5 * i / len(tufts) + layer)
        if rng.random() < 0.4 + 0.6 * (foot[1] - p[1]) / (0.6 * h):  # the snow on it: most on the topmost
            sw = r * rng.uniform(0.5, 0.95)
            c = p + np.array([rng.normal(0, 3), -r * rng.uniform(0.2, 0.45)])
            if _inside(c, rect, sw + 8):
                snow(cv, rng, c - (sw, rng.normal(0, 2.5)), c + (sw, rng.normal(0, 2.5)), r * rng.uniform(0.24, 0.4), r * rng.uniform(0.24, 0.4), lit=rng.uniform(0.6, 1.0),
                     hb=2.5 + 0.5 * i / len(tufts))


def _grow(rng, rect, p, a, ln, w, depth, st, segs, tips):
    """Grow a twig from p along a (0 = up, clockwise), forking; segments into `segs`, ends into `tips`."""
    step = st["step"]
    steps = max(2, int(ln / step))
    for i in range(steps):
        f = i / steps
        a += rng.normal(0, st["wig"]) + st["droop"] * (1 if a >= 0 else -1) * (0.5 + depth)
        a = float(np.clip(a, -2.7, 2.7))
        q = p + _dir(a) * step
        if not _inside(q, rect, st["margin"]) or (st["oval"] and np.hypot(*((q - np.array([rect[0] + rect[2], rect[1] + rect[3]]) / 2)
                                                                            / (np.array([rect[2] - rect[0], rect[3] - rect[1]]) / 2 - 3))) > 1):
            break
        segs.append((p, q, max(w * (1 - 0.55 * f), st["wmin"]), max(w * (1 - 0.55 * (i + 1) / steps), st["wmin"]), depth))
        if depth < len(st["branch"]) and i >= st["first"] and rng.random() < st["branch"][depth]:
            sg = 1 if rng.random() < 0.5 else -1
            _grow(rng, rect, q.copy(), a + sg * rng.uniform(*st["fork"]), ln * (1 - f) * rng.uniform(0.5, 0.85) + st["extra"], max(w * 0.62, st["wmin"]),
                  depth + 1, st, segs, tips)
        p = q
    tips.append((p, a, depth))


BIRCH_TWIG = dict(step=8.0, wig=0.13, droop=0.035, margin=5, wmin=1.5, branch=(0.6, 0.5, 0.36, 0.2), first=1, fork=(0.35, 0.9), extra=16.0, oval=True)
SHRUB_TWIG = dict(step=7.0, wig=0.07, droop=0.0, margin=5, wmin=1.7, branch=(0.3, 0.2), first=3, fork=(0.25, 0.6), extra=10.0, oval=False)


def paint_frost_spray(cv, rng, rect):
    """A birch's twigs in hoar frost: fine, forking, their ends hanging, every one cased in white; the dark wood
    shows only along the undersides of the thicker ones."""
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    segs, tips = [], []
    for k, a in enumerate((-0.75, -0.28, 0.2, 0.7)):
        _grow(rng, rect, foot + (2.0 * (k - 1.5), 0), a + rng.normal(0, 0.1), (rect[3] - rect[1]) * rng.uniform(0.7, 0.95), 5.5, 0, BIRCH_TWIG, segs, tips)
    for p, q, w0, w1, depth in sorted(segs, key=lambda s: -s[4]):
        dark = _mix(rgb(60, 46, 48), rgb(100, 84, 84), rng.random())
        if w0 > 2.2:
            cv.capsule(p, q, w0 * 0.5, w1 * 0.5, dark, dark, hamp=1.2, rough=0.8, shade=0.2, hbase=3 - depth)
        f = _mix(FROST[1], FROST[0], rng.uniform(0.2, 1.0))
        up = np.array([0.0, -0.28 * w0]) if w0 > 2.2 else np.zeros(2)
        r0, r1 = (w0 * 0.36 + 0.45, w1 * 0.36 + 0.45) if w0 > 2.2 else (w0 * 0.5 + 0.2, w1 * 0.5 + 0.2)
        cv.capsule(p + up, q + up, r0, r1, f, f, hamp=1.0, rough=0.8, shade=0.08, hbase=3.4 - depth)
    for p, a, depth in tips:  # the hoar's feathers at their ends
        for _ in range(3):
            q = p + _dir(a + rng.normal(0, 0.7)) * rng.uniform(3, 7)
            if _inside(q, rect, 3):
                cv.capsule(p, q, 0.8, 0.5, FROST[0], FROST[1], hamp=0.6, rough=0.8, shade=0.0, hbase=1.0)


def paint_shrub(cv, rng, rect, n, cols, leaves):
    """Shoots standing out of the snow from along the cell's foot: straight, sparsely forked, a little rime on
    them and snow in a fork or two; `leaves`: how many of their ends keep a dead leaf or two."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    segs, tips = [], []
    for k in range(n):
        x = (rect[0] + rect[2]) * 0.5 + (k - (n - 1) / 2) / n * w * 0.5 + rng.normal(0, 3)
        a = (k - (n - 1) / 2) / n * 1.3 + rng.normal(0, 0.12)
        _grow(rng, rect, np.array([x, rect[3] - 2.0]), a, h * rng.uniform(0.5, 1.0) / max(math.cos(a), 0.6), rng.uniform(2.6, 3.8), 0, SHRUB_TWIG, segs, tips)
    for p, q, w0, w1, depth in segs:
        c = _mix(cols[0], cols[1], rng.random())
        cv.capsule(p, q, w0 * 0.5, w1 * 0.5, c * 0.9, c, hamp=1.2, rough=0.6, shade=0.3, hbase=1 - 0.3 * depth)
        if rng.random() < 0.3:  # rime
            up = np.array([-0.2 * w0, -0.25 * w0])
            cv.capsule(p + up, q + up, 0.55, 0.5, FROST[0], FROST[1], hamp=0.5, rough=0.8, shade=0.0, hbase=2.0)
    for p, a, depth in tips:
        if rng.random() < leaves:
            for _ in range(int(rng.integers(1, 3))):
                c = _mix(rgb(106, 66, 34), rgb(158, 110, 58), rng.random())
                b = p - _dir(a) * rng.uniform(0, 10)
                cv.leaf(b, math.pi + rng.normal(0, 0.7), rng.uniform(6, 8.5), rng.uniform(4.5, 6), c, hamp=0.8, rough=0.7)
        elif rng.random() < 0.25 and _inside(p, rect, 8):
            snow(cv, rng, p + (-2, -1), p + (2, -1), 2.2, 2.2, lit=0.9)


def _shoot(cv, rng, rect, p, a, ln, snowy=0.6):
    """A young spruce shoot: its needles standing out all round, snow lying on it."""
    n = max(3, int(ln / 5))
    pts = [np.array(p, float) + _dir(a) * ln * i / n for i in range(n + 1)]
    cv.capsule(pts[0], pts[-1], 1.4, 0.8, rgb(60, 46, 38), rgb(80, 62, 48), hamp=1.0, rough=0.8)
    for i, q in enumerate(pts):
        for sg in (-1, 1):
            for _ in range(2):
                bl._strand(cv, rng, q, a + sg * rng.uniform(0.5, 1.2), (5.5 + 7 * (1 - i / n)) * rng.uniform(0.7, 1.1), bl.needle_col(rng, rng.uniform(0.2, 0.9)), rect, 1.0)
    for i in range(n):
        if rng.random() < snowy and _inside(pts[i], rect, 9):
            r = rng.uniform(3.2, 5.5) * (1.2 - 0.5 * i / n)
            off = np.array([0.0, -r * 0.5]) + _dir(a + math.pi / 2) * (r * 0.5 if math.sin(a) < 0 else -r * 0.5) * abs(math.sin(a))
            snow(cv, rng, pts[i] + off, pts[i + 1] + off, r, r * rng.uniform(0.8, 1.1), lit=rng.uniform(0.7, 1.0), hb=3.0)


def paint_tip(cv, rng, rect):
    """What shows of a buried young spruce: its leader and the shoots of its top whorl, snow on them."""
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    h = rect[3] - rect[1]
    for a, f in ((-1.0, 0.42), (0.95, 0.46), (-0.55, 0.3), (0.5, 0.34)):
        _shoot(cv, rng, rect, foot - (0, h * rng.uniform(0.05, 0.3)), a + rng.normal(0, 0.1), h * f)
    _shoot(cv, rng, rect, foot, rng.normal(0, 0.04), h * 0.86, snowy=0.45)


def paint_rime_bough(cv, rng, rect):
    """A bough end cased in rime, the trunk at the cell's left edge: a hanging club of white lumps, the needles dark
    in a gap or two under it."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    p0 = np.array([rect[0] + 3.0, rect[1] + RIME_ATTACH * h])
    p1 = p0 + np.array([(w - 40) * 0.55, -0.02 * h])
    p2 = np.array([rect[2] - 34.0, rect[1] + 0.66 * h])
    pts = [(1 - u) ** 2 * p0 + 2 * u * (1 - u) * p1 + u * u * p2 for u in np.linspace(0, 1, 25)]
    for j, p in enumerate(pts):
        for _ in range(3):
            bl._strand(cv, rng, p + rng.normal(0, 2.5, 2), math.pi - rng.uniform(-0.3, 0.6), rng.uniform(8, 20), bl.needle_col(rng, rng.uniform(0.0, 0.7)), rect, 0.0)
    for j in range(len(pts) - 1):
        f = (j + 0.5) / (len(pts) - 1)
        rr = min(RIME_ATTACH * h - 5, 20.0) * (0.55 + 0.6 * math.sin(math.pi * min(1.0, 0.15 + 0.8 * f)) ** 0.7) * rng.uniform(0.85, 1.15)
        up = np.array([0.0, -rr * 0.3])
        snow(cv, rng, pts[j] + up, pts[j + 1] + up, rr, rr * rng.uniform(0.9, 1.1), lit=rng.uniform(0.75, 1.0), hb=3.0)
        if rng.random() < 0.12:  # a lump hanging under it
            c = pts[j] + np.array([rng.normal(0, 4), rr * rng.uniform(0.6, 1.5)])
            r = rng.uniform(6, 11)
            if _inside(c, rect, r + 6):
                snow(cv, rng, c, c + rng.normal(0, 3, 2), r, r * 0.9, lit=rng.uniform(0.3, 0.9), hb=2.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
SKIRT = 0.22  # the spruces' boughs keep this far above the base


def _lift(mb, n0, floor):
    """Raise the vertices added since n0 so that none is below `floor`."""
    lo = min(v[1] for v in mb.verts[n0:])
    if lo < floor:
        mb.verts[n0:] = [(x, y + floor - lo, z) for x, y, z in mb.verts[n0:]]


def _hz(az):
    return np.array([math.cos(az), 0.0, math.sin(az)])


def snow_body(mb, rng, pts, radii, sides, rough=0.1, vper=SNOW_VPER, gaps=True, cap=True, ground=False):
    """A body of snow: a lumpy tube along `pts`, closed at its end, the snow strip round it; where its surface faces
    down (under a lump, under a bent-over top) the strip with the needles showing instead, on `gaps` of its sides.
    Smooth normals."""
    pts = [np.array(p, float) for p in pts]
    n = len(pts)
    V, rings, s, e1, ss = [], [], 0.0, None, []
    ph = rng.uniform(0, 6.28, 2)
    for i in range(n):
        t = unit(pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)])
        if i:
            s += float(np.linalg.norm(pts[i] - pts[i - 1]))
        if e1 is None:
            h = np.array([1.0, 0, 0]) if abs(t[0]) < 0.8 else np.array([0, 0, 1.0])
            e1 = unit(h - t * np.dot(h, t))
        e1 = unit(e1 - t * np.dot(e1, t))
        e2 = np.cross(t, e1)
        ids = []
        ph = ph + rng.normal(0, 0.6, 2)  # its lumps: broad swells that wander round it from ring to ring
        for j in range(sides):
            a = 2 * math.pi * j / sides
            k = 1 + rough * (1.3 * math.sin(2 * a + ph[0]) + math.sin(3 * a + ph[1]) + rng.normal(0, 0.3))
            p = pts[i] + (e1 * math.cos(a) + e2 * math.sin(a)) * radii[i] * k
            if ground and i == 0:
                p[1] = 0.0
            ids.append(len(V))
            V.append(p)
        rings.append(ids)
        ss.append(s)
    faces = []  # (vertex ids, (u, v-or-None) per corner, ring)
    for i in range(n - 1):
        for j in range(sides):
            a, b, c, d = rings[i][j], rings[i][(j + 1) % sides], rings[i + 1][(j + 1) % sides], rings[i + 1][j]
            u0, u1 = j / sides, (j + 1) / sides
            faces.append(((a, b, c), ((u0, 0), (u1, 0), (u1, 1)), i))
            faces.append(((a, c, d), ((u0, 0), (u1, 1), (u0, 1)), i))
    if cap:
        t = unit(pts[-1] - pts[-2])
        apex = len(V)
        V.append(pts[-1] + t * radii[-1] * 0.6)
        ss.append(s + radii[-1])
        for j in range(sides):
            faces.append(((rings[-1][j], rings[-1][(j + 1) % sides], apex), ((j / sides, 0), ((j + 1) / sides, 0), ((j + 0.5) / sides, 1)), n - 1))
    V = np.array(V)
    N = np.zeros_like(V)
    out = []
    for idx, uv, i in faces:
        p = V[list(idx)]
        g = np.cross(p[1] - p[0], p[2] - p[0])
        if np.dot(g, p.mean(0) - (pts[min(i, n - 1)] + pts[min(i + 1, n - 1)]) / 2) < 0:
            idx, uv, g = idx[::-1], uv[::-1], -g
        for k in idx:
            N[k] += g
        out.append((idx, uv, i, g / (np.linalg.norm(g) + 1e-12)))
    shown = {j / sides for j in range(sides) if rng.random() < float(gaps)}  # the sides whose undersides show their needles
    base = len(mb.verts)
    for p in V:
        mb.vert(p)

    def vcoord(sv):
        m = (sv / vper) % 2.0
        return m if m <= 1 else 2 - m

    for idx, uv, i, g in out:
        dark = g[1] < -0.3 and min(u for u, _ in uv) in shown
        rect = GAP_T if dark else SNOW_T
        x0, y0, x1, y1 = rect[0] + 1.0, rect[1] + 2.0, rect[2] - 1.0, rect[3] - 2.0
        tuv = []
        for u, v in uv:
            fv = (0.04 + 0.92 * v) if dark else vcoord(ss[i] + v * (ss[i + 1] - ss[i]))
            fu = (u - min(q for q, _ in uv)) * sides if dark else u
            tuv.append(((x0 + (x1 - x0) * fu) / SIZE, (y1 - (y1 - y0) * fv) / SIZE))
        mb.tri(tuple(base + k for k in idx), tuv, [N[k] for k in idx])
    return mb


def build_lapspruce(seed, size, tiers, per, whole):
    """A Lapland spruce: the whole candle on crossed cards at its heart, and round them tier under tier of short
    boughs hanging under their snow, down to the snow; what little trunk shows, at its foot."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, radius = size[1], (size[0] + size[2]) / 4
    cn = lambda p: unit(unit(np.array([p[0], 0.0, p[2]]) + 1e-6) * 0.7 + UP * 0.6)
    lean = rng.normal(0, 0.006, 3) * np.array([1, 0, 1])
    at = lambda y: lean * y + UP * y
    r0 = 0.008 * height + 0.03
    tube(mb, [np.zeros(3), at(1.2), at(0.55 * height)], [r0 * 1.4, r0, r0 * 0.5], 4, SP_BARK, 1.0, twist=0.1, ground=True, v0=rng.uniform(0, 1))
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        side = _hz(a0 + i * math.pi / 3 + rng.normal(0, 0.08)) * 2 * radius * 0.86
        card_strip(mb, rng, [(at(SKIRT), side, 0.0), (at(height), side, 1.0)], whole, cn)
    ph = rng.uniform(0, 6.28)
    for k in range(tiers):
        t = k / (tiers - 1)
        tc = 0.03 + 0.82 * t  # where up the crown the tier's boughs leave the trunk
        R = radius * candle_profile(max(0.0, tc - 0.05), ph) * 1.02
        n = max(3, int(round(per * (0.5 + 0.5 * R / radius))))
        az0 = rng.uniform(0, 2 * math.pi)
        for j in range(n):
            az = az0 + 2 * math.pi * (j + rng.uniform(-0.25, 0.25)) / n
            along = _hz(az + rng.normal(0, 0.3))  # (not quite edge on to whoever faces the trunk)
            c = int(np.clip(round(t * 2.4 + rng.normal(0, 0.6)), 0, 3))  # the steepest low down
            rect = LS_SIDES[c]
            ln = R * rng.uniform(0.85, 1.1)
            hd = ln * (rect[3] - rect[1]) / (rect[2] - rect[0]) * rng.uniform(1.0, 1.3)
            foot = at(SKIRT + (height - SKIRT) * tc + rng.uniform(-0.15, 0.15)) - _hz(az) * 0.02
            top = foot + UP * hd * LS_ATTACH[c]
            roll = np.cross(along, UP) * hd * rng.normal(0, 0.16)  # its curtain swung a little out of the upright
            tilt = UP * ln * rng.normal(0, 0.05)
            pts = [top - UP * hd + roll, top - UP * hd + along * ln + tilt + roll, top + along * ln + tilt, top]
            uv = [cell_uv(rect, 0, 0), cell_uv(rect, 1, 0), cell_uv(rect, 1, 1), cell_uv(rect, 0, 1)]
            n0 = len(mb.verts)
            bu.quad_out(mb, pts, uv, cn)
            _lift(mb, n0, SKIRT)
    return fit(mb, size)


def build_tykky(seed, size, hook, nlump, ncard):
    """A spruce under its crown-snow load: a pillar of rime in tiers, each a skirt of buried boughs swelling
    downwards and cut under, where the needles show dark; a mound at its foot, a round knob on top (or, `hook`,
    bowed right over by the load, its top hanging); `nlump` laden boughs standing out of it as clubs and `ncard`
    rimed bough ends on cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], min(size[0], size[2]) / 2
    ln = height * (1.45 if hook else 1.0)
    ntier = max(3, int(round(ln / 1.2)))
    fr = [0.0] + [(k + f) / ntier for k in range(ntier) for f in (0.16, 0.52, 0.84)] + [1.0]  # a tier: its skirt's edge, its waist, its neck
    kind = [6] + [0, 1, 2] * (ntier - 1) + [0, 3, 4, 5]  # (the topmost a round head)
    swx, swz = rng.normal(0, 0.04), rng.normal(0, 0.04)
    pts, p = [np.zeros(3)], np.zeros(3)
    for a, b in zip(fr, fr[1:]):
        m = (a + b) / 2
        if hook:
            phi = math.radians(215) * smoothstep(0.4, 1.0, m) ** 1.15  # from the upright, over and down
            d = np.array([math.sin(phi), math.cos(phi), 0.0])
        else:
            swx, swz = swx * 0.6 + rng.normal(0, 0.07), swz * 0.6 + rng.normal(0, 0.07)
            d = unit(np.array([swx, 1.0, swz]))
        p = p + d * ln * (b - a)
        pts.append(p.copy())
    env = lambda q: (1.0 - 0.4 * q ** 1.6) * (1 + 0.3 * (1 - q) ** 6) * (1 + (0.45 if hook else 0.12) * smoothstep(0.8, 1.0, q))
    swell = [rng.uniform(0.85, 1.2) for _ in range(ntier + 1)]
    radii = [R * 0.8 * env(q) * (1.12, 1.0, 0.8, 1.1, 0.92, 0.55, 1.3)[kd] * swell[min(int(q * ntier), ntier)] for q, kd in zip(fr, kind)]
    radii = [r * 0.97 * R / max(radii) for r in radii]
    snow_body(mb, rng, pts, radii, 8, rough=0.08, ground=True, gaps=0.5)
    az0 = rng.uniform(0, 6.28)
    for k in range(nlump):  # laden boughs: clubs of snow hanging out of it
        i = 1 + 3 * min(ntier - 1, int((0.1 + 0.6 * (k + rng.uniform(0, 0.6)) / nlump) * ntier))  # (from a skirt's edge)
        out = _hz(az0 + 2.4 * k + rng.normal(0, 0.3))
        if hook and fr[i] > 0.4:
            out = unit(out * np.array([0.3, 0, 1.0]))  # (across the bend, not along it)
        rr = radii[i] * rng.uniform(0.58, 0.72)
        L = min(radii[i] * rng.uniform(0.4, 0.55), max(R * 1.02 - radii[i] * 0.5 - rr * 0.8, 0.1))  # (inside the skirt's reach)
        a = pts[i] + out * radii[i] * 0.5
        club = [a, a + out * L * 0.7 - UP * L * 0.3, a + out * L - UP * L * rng.uniform(1.1, 1.6)]
        snow_body(mb, rng, club, [rr, rr * 1.05, rr * 0.8], 5, rough=0.1, gaps=0.5)
    cn = lambda q: unit(unit(np.array([q[0], 0.0, q[2]]) + 1e-6) * 0.5 + UP * 0.8)
    for k in range(ncard):
        i = 1 + 3 * min(ntier - 1, int((0.2 + 0.5 * (k + rng.uniform(0, 0.8)) / ncard) * ntier))
        along = _hz(az0 + 1.2 + 2.4 * k + rng.normal(0, 0.3))
        if hook:
            along = unit(along * np.array([0.3, 0, 1.0]))
        w = radii[i] * rng.uniform(1.45, 1.75)
        hd = w * (RIME[3] - RIME[1]) / (RIME[2] - RIME[0]) * 1.1
        top = pts[i] + along * radii[i] * 0.3 + UP * hd * RIME_ATTACH
        q = [top - UP * hd, top - UP * hd + along * w, top + along * w, top]
        bu.quad_out(mb, q, [cell_uv(RIME, 0, 0), cell_uv(RIME, 1, 0), cell_uv(RIME, 1, 1), cell_uv(RIME, 0, 1)], cn)
    return fit(mb, size)


def _tuft(mb, rng, c, s, cn):
    """A pine's needle tufts about c: two upright cards crossing (the snow on top whichever way the limb runs) and
    one lying nearly level, for whoever looks up into the crown."""
    rect = LP_TUFTS[int(rng.integers(2))]
    w = s * (rect[2] - rect[0]) / (rect[3] - rect[1])
    a = rng.uniform(0, math.pi)
    for k in range(2):
        card(mb, rng, c - UP * s * 0.42, unit(UP + rng.normal(0, 0.08, 3)), _hz(a + k * math.pi / 2 + rng.normal(0, 0.2)), s, w, rect, cn)
    az = rng.uniform(0, 6.28)
    tl = math.radians(rng.uniform(12, 28))
    u = _hz(az) * math.cos(tl) + UP * math.sin(tl)
    card(mb, rng, c - u * s * 0.5 + UP * s * 0.08, u, _hz(az + math.pi / 2), s, w, LP_TUFTS[int(rng.integers(2))], cn)


def build_lappine(seed, size, nlimb, ntop):
    """A Scots pine in snow: a straight trunk, bare for two thirds of its height, grey-brown plated bark giving way
    to orange; a few dead stubs under the crown; the limbs short, lifting at their ends, tufts on them."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    sway = [rng.normal(0, 0.012 * height, 3) * np.array([1, 0, 1]) for _ in range(2)]
    at = lambda y: UP * y + sway[0] * math.sin(math.pi * y / height) + sway[1] * (y / height) ** 2
    r0 = 0.0075 * height + 0.04
    rad = lambda y: r0 * (1 - 0.72 * (y / height) ** 1.3) + 0.012
    change = 0.36 * height
    ys = [0.0, 0.5, 0.18 * height, change]
    tube(mb, [at(y) for y in ys], [rad(0) * 1.3] + [rad(y) for y in ys[1:]], 7, PI_BARK, change * 1.01, ground=True)  # (the strip once up it)
    ys = [change, 0.55 * height, 0.74 * height, 0.88 * height, 0.975 * height]
    tube(mb, [at(y) for y in ys], [rad(y) for y in ys[:-1]] + [0.02], 6, PI_ORANGE, 1.6, twist=0.05, v0=rng.uniform(0, 1))
    cb = 0.64 * height
    centre = at(0.82 * height)
    cn = lambda p: unit(unit(np.asarray(p) - centre) * 0.75 + UP * 0.55)
    s0 = 0.4 * R + 0.8
    az = rng.uniform(0, 6.28)
    for k in range(nlimb):
        u = (k + rng.uniform(0.1, 0.9)) / nlimb
        y = cb + (0.95 * height - cb) * u
        az += 2.4 + rng.normal(0, 0.25)
        L = R * (0.42 + 0.58 * math.sin(math.pi * (0.18 + 0.7 * u)) ** 0.8) * rng.uniform(0.8, 1.0) - s0 * 0.25
        out = _hz(az)
        a = at(y)
        e = a + out * L + UP * L * rng.uniform(0.05, 0.4) * (0.4 + u)
        m = (a + e) / 2 - UP * L * rng.uniform(0.02, 0.14) + rng.normal(0, 0.05 * L, 3)
        r = rad(y) * 0.5
        tube(mb, [a, m, e], [r, r * 0.7, r * 0.35], 4, PI_ORANGE, 1.6, v0=rng.uniform(0, 1))
        _tuft(mb, rng, e + UP * s0 * 0.1, s0 * rng.uniform(0.9, 1.15), cn)
        if L > R * 0.4:
            _tuft(mb, rng, m + UP * s0 * 0.32 + rng.normal(0, 0.12, 3), s0 * rng.uniform(0.75, 0.95), cn)
    for k in range(ntop):
        _tuft(mb, rng, at(height * (0.9 + 0.07 * k / max(1, ntop - 1))) + _hz(k * 2.4) * R * 0.14 * (ntop - 1 - k), s0 * rng.uniform(0.85, 1.05), cn)
    for k in range(4):  # dead stubs under the crown
        y = height * rng.uniform(0.38, 0.62)
        out = _hz(az + 1.7 * k + rng.normal(0, 0.3))
        a, L = at(y), rng.uniform(0.5, 1.3)
        tube(mb, [a, a + out * L * 0.55 - UP * L * 0.05, a + out * L - UP * L * rng.uniform(0.1, 0.35)], [0.035, 0.026, 0.012], 3, PI_BARK, 1.6)
    return fit(mb, size)


def _crooked(rng, p, d, ln, n, kink, lift):
    """A crooked limb's path from p: n steps of ln / n, turning at each, pulled up by `lift`."""
    pts = [np.array(p, float)]
    for _ in range(n):
        d = unit(d + rng.normal(0, kink, 3) * np.array([1, 0.5, 1]) + UP * lift)
        pts.append(pts[-1] + d * ln / n)
    return pts, d


def build_fellbirch(seed, size, nstem):
    """A mountain birch, leafless: crooked stems leaning apart from one base, a few crooked limbs on each, and at
    every end sprays of twigs white with hoar, bending over."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    centre = UP * height * 0.6
    cn = lambda p: unit(unit(np.asarray(p) - centre) * 0.45 + UP * 0.9)  # (hoar: bright from every side)
    s0 = 0.13 * height + 0.5
    az0 = rng.uniform(0, 6.28)

    def spray(p, d, s):
        axis = unit(d * 0.7 + UP * 0.45 + rng.normal(0, 0.2, 3))
        hz = unit(np.array([axis[0], 0, axis[2]]) + 1e-6)
        a = rng.uniform(0, math.pi)
        rect = BI_SPRAYS[int(rng.integers(3))]
        side = unit(np.cross(axis, UP) * math.cos(a) + np.cross(axis, np.cross(axis, UP)) * math.sin(a))
        card(mb, rng, p - axis * s * 0.03, axis, side, s, s * (rect[2] - rect[0]) / (rect[3] - rect[1]), rect, cn, bend=rng.uniform(0.35, 0.8),
             bend_dir=unit(hz * 0.5 - UP))

    for k in range(nstem):
        az = az0 + 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / nstem
        th = math.radians(rng.uniform(14, 34))
        hs = height * (rng.uniform(0.62, 0.8) if k else 0.86)
        d = unit(_hz(az) * math.sin(th) + UP * math.cos(th))
        pts, d = _crooked(rng, _hz(az) * 0.06, d, hs / math.cos(th) * 0.92, 6, 0.36, 0.16)
        rb = (0.009 * height + 0.028) * rng.uniform(0.8, 1.1)
        radii = [rb * 1.35] + [rb * (1 - 0.78 * (i / 6) ** 0.9) for i in range(1, 7)]
        tube(mb, pts, radii, 5, BI_BARK, 1.0, twist=0.3, ground=True, v0=rng.uniform(0, 1))
        for _ in range(2):
            spray(pts[-1], d, s0 * rng.uniform(0.9, 1.1))
        for i in (2, 3, 4, 5):  # limbs, and twigs along the stem itself
            spray(pts[i], unit(_hz(rng.uniform(0, 6.28)) + d * 0.5), s0 * rng.uniform(0.6, 0.85))
            for _ in range(2 if i > 2 else 1):
                ld = unit(_hz(az + rng.normal(0, 1.5)) * 0.9 + UP * rng.uniform(0.1, 0.5) + d * 0.3)
                lp, ld = _crooked(rng, pts[i], ld, height * rng.uniform(0.14, 0.28), 2, 0.4, 0.1)
                tube(mb, lp, [radii[i] * 0.55, radii[i] * 0.38, 0.012], 3, BI_BARK, 1.0, v0=rng.uniform(0, 1))
                spray(lp[-1], ld, s0 * rng.uniform(0.85, 1.1))
                spray(lp[1], unit(ld + rng.normal(0, 0.5, 3)), s0 * rng.uniform(0.7, 0.95))
    return fit(mb, size)


def build_kelo(seed, size):
    """A kelo: a dead pine's bare silver trunk, its grain twisted, the top broken off, a few limbs left as stubs and
    one or two longer and crooked; snow lying along each and on the break."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height = size[1]
    lean = unit(np.array([rng.normal(0, 0.05), 1.0, rng.normal(0, 0.05)]))
    ys = [0.0, 0.4, 0.25 * height, 0.5 * height, 0.75 * height, 0.93 * height, height]
    kink = [np.zeros(3)] * 2 + [rng.normal(0, 0.05, 3) * np.array([1, 0, 1]) for _ in ys[2:]]
    at = lambda y: lean * y + kink[min(range(len(ys)), key=lambda i: abs(ys[i] - y))]
    r0 = 0.2
    rad = lambda y: r0 * (1 - 0.62 * y / height)
    pts = [lean * y + k for y, k in zip(ys, kink)]
    pts[-1] = pts[-1] + _hz(rng.uniform(0, 6.28)) * 0.05
    tube(mb, pts, [r0 * 1.35] + [rad(y) for y in ys[1:-1]] + [0.025], 7, KELO, 2.0, twist=0.35, ground=True)
    az = rng.uniform(0, 6.28)
    for k in range(6):
        y = height * (0.42 + 0.5 * (k + rng.uniform(0, 0.7)) / 6)
        az += 2.4 + rng.normal(0, 0.4)
        out = _hz(az)
        long = k in (1, 4)
        L = rng.uniform(1.0, 1.35) if long else rng.uniform(0.3, 0.7)
        a = pts[0] * 0 + lean * y + kink[min(range(len(ys)), key=lambda i: abs(ys[i] - y))]
        r = rad(y) * (0.42 if long else 0.36)
        if long:
            limb = [a, a + out * L * 0.5 + UP * L * 0.08, a + out * L * 0.8 + UP * L * 0.3 + rng.normal(0, 0.06, 3), a + out * L + UP * L * 0.62]
            rr = [r, r * 0.8, r * 0.55, r * 0.28]
        else:
            limb = [a, a + out * L * 0.6 + UP * L * 0.1, a + out * L + UP * L * rng.uniform(-0.1, 0.25)]
            rr = [r, r * 0.8, r * 0.55]
        tube(mb, limb, rr, 4, KELO, 2.0, twist=0.5)
        m = len(limb) - (1 if long else 0)  # the snow along it
        snow_body(mb, rng, [q + UP * (rq * 0.9 + 0.02) for q, rq in zip(limb[:m], rr[:m])][::-1], [max(rq * 1.5, 0.05) for rq in rr[:m]][::-1], 4, rough=0.1, gaps=False)
    snow_body(mb, rng, [pts[-2] + UP * 0.25, pts[-1] + UP * 0.04], [0.085, 0.06], 5, rough=0.1, gaps=False)
    return fit(mb, size)


def build_twigs(seed, size, cell, ninner, nouter):
    """Shoots out of the snow: cards of them crossing at the middle, more leaning out round them."""
    return fit(bp.build_drygrass(seed, ninner, nouter, size[1], 0.9 * (size[0] + size[2]) / 2, [cell], 0.16, (8, 30)), size)


def build_buried(seed, size, far=False):
    """A young spruce buried: a mound of snow, steeper than a drift, its top nodding; the leader and a few shoots of
    the top whorls dark out of it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    hm = height * 0.74
    nod = _hz(rng.uniform(0, 6.28)) * R * 0.3
    fr = (0.0, 0.5, 1.0) if far else (0.0, 0.1, 0.26, 0.45, 0.64, 0.82, 1.0)
    pts = [UP * hm * f * 0.9 + nod * f ** 2 for f in fr]
    radii = [R * (1 - (0.96 * f) ** 2.2) ** 0.6 * (1 + 0.08 * math.sin(7 * f + seed)) for f in fr]
    snow_body(mb, rng, pts, radii, 5 if far else 8, rough=0.05, gaps=False, ground=True)
    cn = lambda p: unit(unit(np.array([p[0], 0.0, p[2]]) + 1e-6) * 0.5 + UP * 0.8)
    top = pts[-1] - UP * 0.04 * height
    s = height - top[1]
    w = s * (BU_TIP[2] - BU_TIP[0]) / (BU_TIP[3] - BU_TIP[1])
    a = rng.uniform(0, math.pi)
    for k in range(1 if far else 2):
        card(mb, rng, top, UP, _hz(a + k * math.pi / 2), s, w, BU_TIP, cn)
    for k in range(0 if far else 4):  # shoots of the whorls below, out through the mound's side
        f = rng.uniform(0.35, 0.75)
        out = _hz(a + 1.0 + 1.7 * k + rng.normal(0, 0.2))
        i = min(range(len(fr)), key=lambda q: abs(fr[q] - f))
        ax = unit(out * 0.75 + UP * 0.65)
        ss = s * rng.uniform(0.6, 0.85)
        card(mb, rng, pts[i] + out * radii[i] * 0.55, ax, unit(np.cross(ax, UP)), ss, ss * (BU_TIP[2] - BU_TIP[0]) / (BU_TIP[3] - BU_TIP[1]), BU_TIP, cn)
    return fit(mb, size)


SIZES = {"lapspruce_0": (2.1, 9.0, 2.0), "lapspruce_1": (2.9, 13.0, 2.8), "lapspruce_2": (3.5, 17.0, 3.4),
         "tykky_0": (1.7, 3.5, 1.6), "tykky_1": (3.0, 5.0, 2.0), "tykky_2": (2.6, 7.0, 2.5),
         "lappine_0": (4.4, 14.0, 4.2), "lappine_1": (5.4, 18.0, 5.1),
         "fellbirch_0": (3.4, 4.0, 3.1), "fellbirch_1": (4.4, 6.0, 4.1), "kelo_0": (2.4, 9.0, 2.1),
         "twigs_0": (0.9, 0.7, 0.85), "twigs_1": (1.3, 1.1, 1.2), "buried_0": (1.25, 1.2, 1.15), "buried_1": (1.9, 2.0, 1.8)}
FAR = {"twigs_0": (0.8, 0.68, 0.8), "twigs_1": (1.15, 1.06, 1.15), "buried_0": (1.2, 1.18, 1.1), "buried_1": (1.8, 1.96, 1.7)}
TREES = ("lapspruce_", "tykky_", "lappine_", "fellbirch_", "kelo_")
S = SIZES
PLANTS = {
    # name: (atlas, builder, triangle limit)
    "lapspruce_0": (ATLAS, lambda: build_lapspruce(8201, S["lapspruce_0"], 12, 5, LS_WHOLE[0]), 200),
    "lapspruce_1": (ATLAS, lambda: build_lapspruce(8212, S["lapspruce_1"], 17, 5, LS_WHOLE[1]), 260),
    "lapspruce_2": (ATLAS, lambda: build_lapspruce(8223, S["lapspruce_2"], 22, 5, LS_WHOLE[0]), 320),
    "tykky_0": (ATLAS, lambda: build_tykky(8301, S["tykky_0"], False, 2, 2), 280),
    "tykky_1": (ATLAS, lambda: build_tykky(8312, S["tykky_1"], True, 2, 2), 420),
    "tykky_2": (ATLAS, lambda: build_tykky(8323, S["tykky_2"], False, 3, 3), 440),
    "lappine_0": (ATLAS, lambda: build_lappine(8401, S["lappine_0"], 12, 4), 620),
    "lappine_1": (ATLAS, lambda: build_lappine(8412, S["lappine_1"], 14, 4), 700),
    "fellbirch_0": (ATLAS, lambda: build_fellbirch(8501, S["fellbirch_0"], 3), 900),
    "fellbirch_1": (ATLAS, lambda: build_fellbirch(8512, S["fellbirch_1"], 4), 1200),
    "kelo_0": (ATLAS, lambda: build_kelo(8601, S["kelo_0"]), 420),
    "twigs_0": (ATLAS, lambda: build_twigs(8701, S["twigs_0"], TW_SIDE[0], 3, 4), 28),
    "twigs_1": (ATLAS, lambda: build_twigs(8712, S["twigs_1"], TW_SIDE[1], 3, 5), 32),
    "buried_0": (ATLAS, lambda: build_buried(8801, S["buried_0"]), 130),
    "buried_1": (ATLAS, lambda: build_buried(8812, S["buried_1"]), 130),
    "twigs_0_far": (ATLAS, lambda: bl.build_far(8721, FAR["twigs_0"], [TW_SIDE[0]]), 6),
    "twigs_1_far": (ATLAS, lambda: bl.build_far(8722, FAR["twigs_1"], [TW_SIDE[1]]), 6),
    "buried_0_far": (ATLAS, lambda: build_buried(8801, FAR["buried_0"], far=True), 32),
    "buried_1_far": (ATLAS, lambda: build_buried(8812, FAR["buried_1"], far=True), 32),
}
ATLASES = {ATLAS: build_textures}
# model prefix: the cells of its leaves, for colours()
LEAVES = {"lapspruce_": LS_SIDES + LS_WHOLE, "tykky_": [SNOW_T, GAP_T, RIME], "lappine_": LP_TUFTS, "fellbirch_": BI_SPRAYS, "kelo_": [KELO],
          "twigs_0": [TW_SIDE[0]], "twigs_1": [TW_SIDE[1]], "buried_": [SNOW_T, BU_TIP]}


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = [ATLAS], PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:  # sizes; the spruces' skirts; a far twin a third of the near model at most, and about its size
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"]).astype(np.float64)
        tris = j["accessors"][pr["indices"]]["count"] // 3
        size = pos.max(0) - pos.min(0)
        far = name.endswith("_far")
        near = name[:-4] if far else name
        want = np.array(FAR[near] if far else SIZES[near])
        bad = []
        if np.abs(size / want - 1).max() > 0.02:
            bad.append("size, not %s" % want.tolist())
        if abs(pos[:, 1].min()) > 1e-4:
            bad.append("base at %g" % pos[:, 1].min())
        if near.startswith("lapspruce_"):
            low = pos[pos[:, 1] < SKIRT * 0.9]
            if float(np.hypot(low[:, 0], low[:, 2]).max()) > 0.3:
                bad.append("boughs below the skirt")
        if not far and near in FAR and not os.path.exists(os.path.join(MODEL_DIR, name + "_far.glb")):
            bad.append("no far twin")
        if far:
            nj, _ = bu.load_glb(os.path.join(MODEL_DIR, near + ".glb"))
            nt = nj["accessors"][nj["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            ns = np.array(SIZES[near])
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
            if abs(size[1] - ns[1]) > 0.2 * ns[1] or abs(size[0] - ns[0]) > 0.35 * ns[0]:
                bad.append("not the near model's size %s" % ns.tolist())
        print("%-16s %3d triangles %3d vertices  size %s%s" % (name, tris, len(pos), size.round(2).tolist(), "".join("   FAIL: " + s for s in bad)))
        ok = ok and not bad
    return ok


def colours():
    """The mean colour (sRGB, averaged in linear light) of each plant's own leaves, for core/meshes.cpp's leafColour."""
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64) / 255
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
    for name, rects in LEAVES.items():
        px = np.concatenate([lin[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects])
        m = px.mean(0)
        s = np.where(m <= 0.0031308, m * 12.92, 1.055 * m ** (1 / 2.4) - 0.055)
        print('{"%s", 0x%02x%02x%02x},   // cut-out cover %.0f%%' % (name, *(int(round(v * 255)) for v in s),
                                                                 100 * np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in rects])))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
bm.GROUND[ATLAS] = (0.78, 0.8, 0.84, 1)  # snow
ROWS = [  # (the models, the picture's height, the gap between them, the camera's elevation)
    (["lapspruce_0", "lapspruce_1", "lapspruce_2", "lappine_0", "lappine_1", "kelo_0", "tykky_2"], 1100, 1.0, 2.0),
    (["tykky_0", "tykky_1", "tykky_2", "fellbirch_0", "fellbirch_1", "buried_0", "buried_1", "twigs_0", "twigs_1", "buried_0_far", "buried_1_far", "twigs_0_far",
      "twigs_1_far"], 800, 0.7, 4.0),
]


def render_one(name, az=-58, el=None, suffix=""):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = not name.startswith(TREES)
    sc = bm.ground(bu.stage((640, 640) if small else (640, 800)), ATLAS)
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, az, (18 if small else 6) if el is None else el, fill=0.8 if small else 0.7)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(out):
    """Two rows beside a 1.8 m figure: the tall trees; the fell-top and bog plants and the far twins."""
    from PIL import Image
    rows = []
    for i, (names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/lapland_row_%d.png" % i
        bm.render_row(names, path, (2400, h), gap, el, ATLAS)
        rows.append(Image.open(path).convert("RGB"))
    im = Image.new("RGB", (2400, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS]
    what = {a for a in args if a not in PLANTS and a not in ATLASES and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names or n[:-4] in names
    if "textures" in what:
        build_textures()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name):
                mb = finish_plant(fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget of", limit)
                bp.export_model(name, atlas, mb)
    ok = "check" not in what or check()
    if "colours" in what:
        colours()
    if "previews" in what:
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        try:
            for name in PLANTS:
                if sel(name) and not name.endswith("_far") and "lineup" not in args:
                    render_one(name)
            if not names:
                render_lineup(os.path.join(PREV, "lapland_lineup.png"))
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
