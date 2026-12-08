# build_autumn.py - the Autumn woods' trees in their turning leaves: pedunculate oak (Quercus robur,
# autumn_0: russet and ochre, some of it still green), beech (Fagus sylvatica, autumn_1: copper and
# gold), field maple (Acer campestre, autumn_2: butter yellow going orange) and hornbeam (Carpinus
# betulus, autumn_3: yellow, a third of it green yet); the bracken beside their trails (Pteridium
# aquilinum, bracken_0/1: gone golden-brown); and the Fjords' lupins (Lupinus polyphyllus /
# nootkatensis, lupin_0/1: blue-violet and purple spikes, the odd pink or white one, over a mound
# of palmate leaves). The trees are build_broadleaf.py's Tree (bark tubes, alpha-tested cards of
# leaf sprays); the bracken is fronds on bent strips like build_plants.py's fern; a lupin is crossed
# cards for each flowering stem among cards of leaves.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_autumn.py              # textures + models + far + check + previews
#     python3 -I tools/plants/build_autumn.py textures     # only the two atlases
#     python3 -I tools/plants/build_autumn.py models       # only the .glb files (needs the atlases)
#     python3 -I tools/plants/build_autumn.py far          # the _far twins (the trees': tools/plants/textured_far.py)
#     python3 -I tools/plants/build_autumn.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_autumn.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_autumn.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_autumn.py models previews autumn_1   # a name narrows models/far/previews
#
# Output (relative to the repo root):
#     game/assets/models/{autumn_0..3,lupin_0,lupin_1}.glb and their _far.glb twins, bracken_0.glb, bracken_1.glb
#     game/assets/plants/textures/<atlas>_{albedo.jpg,normal.png,rough.jpg,mask.png}, atlas = autumn, wayside
#     game/assets/plants/previews/<name>.png, autumn_lineup.png
#
# Conventions as build_broadleaf.py (whose helpers this imports): Y up, metres, origin at the base, one
# mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:<atlas>", no images embedded,
# baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside
# [0,1]. The models keep about the height and footprint of the plain ones they replace; the trees have
# nothing but the trunk below 1.5 m (core/scenery.cpp's girth() and the trail's clearance go by that).
# Fixed seeds: deterministic.
import math
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_broadleaf as bb  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, cell_uv, finish_cards, fit, ground_normal, rgb, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, finish_plant, paint_bark  # noqa: E402
from build_broadleaf import Tree, draw_twigs, grow_spray, layered, leaf2, maple_leaf, _fits  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS

# ----------------------------------------------------------------------------------------------
# atlas layouts (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
# "autumn": a bark strip and two leaf sprays (twig at the bottom centre) for each species.
SPECIES = ["oak", "beech", "maple", "hornbeam"]
AU_BARK = {s: (64 * i, 0, 64 * (i + 1), 1024) for i, s in enumerate(SPECIES)}
AU_CELLS = {s: [(256, 256 * i, 640, 256 * (i + 1)), (640, 256 * i, 1024, 256 * (i + 1))] for i, s in enumerate(SPECIES)}
# "wayside": three bracken fronds (the stalk's foot at the bottom centre); five lupin stems in flower;
# two mounds of lupin leaves; and a whole lupin plant for the far twin.
BRACKEN_CELLS = [(0, 0, 280, 560), (280, 0, 560, 560), (560, 0, 840, 560)]
LUPIN_SPIKES = [(840, 0, 932, 560), (932, 0, 1024, 560), (0, 560, 92, 1024), (92, 560, 184, 1024), (184, 560, 276, 1024)]
LUPIN_LEAVES = [(276, 560, 650, 792), (276, 792, 650, 1024)]
LUPIN_STAND = (650, 560, 1024, 1024)


# ----------------------------------------------------------------------------------------------
# painting: the trees
# ----------------------------------------------------------------------------------------------
def palette(rng, shaded, stops, odd=()):
    """A colour along `stops`, or now and then one of `odd` = [(chance, colour)]."""
    t = rng.random() * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    c = _mix(stops[i], stops[i + 1], t - i)
    u = rng.random()
    for p, col in odd:
        if u < p:
            c = _mix(col, c, rng.random() * 0.35)
            break
        u -= p
    return c * (0.68 if shaded else 1.0) * rng.uniform(0.92, 1.08)


def oak_col(rng, shaded):
    return palette(rng, shaded, [rgb(122, 70, 32), rgb(160, 92, 36), rgb(190, 122, 42), rgb(204, 152, 56)],
                   [(0.2, rgb(98, 112, 44)), (0.08, rgb(150, 146, 52)), (0.06, rgb(104, 62, 34))])


def beech_col(rng, shaded):
    return palette(rng, shaded, [rgb(158, 78, 28), rgb(196, 106, 32), rgb(218, 142, 40), rgb(230, 176, 54)],
                   [(0.07, rgb(132, 140, 50)), (0.05, rgb(128, 66, 30))])


def maple_col(rng, shaded):
    return palette(rng, shaded, [rgb(214, 150, 40), rgb(232, 184, 50), rgb(240, 206, 76)],
                   [(0.14, rgb(222, 118, 40)), (0.05, rgb(190, 74, 40)), (0.09, rgb(160, 164, 56))])


def hornbeam_col(rng, shaded):
    return palette(rng, shaded, [rgb(178, 166, 52), rgb(216, 182, 54), rgb(234, 200, 78)],
                   [(0.3, rgb(100, 126, 46)), (0.06, rgb(186, 128, 44))])


def oak_leaf(cv, rng, p, ang, ln, col, hbase):
    """Round-lobed: an obovate blade about the midrib and four pairs of lobes, the biggest past the middle."""
    leaf2(cv, p, ang, ln, ln * 0.34, col, peak=1.3, pw=0.8, hamp=1.0, rough=0.62, shade=0.14, rib=0.3, hbase=hbase)
    for f, k in ((0.26, 0.2), (0.44, 0.27), (0.62, 0.29), (0.79, 0.2)):
        q = p + _dir(ang) * ln * f
        for s in (-1, 1):
            ll = ln * k * rng.uniform(0.9, 1.1)
            leaf2(cv, q, ang + s * (1.0 - 0.3 * f + rng.normal(0, 0.06)), ll, ll * 0.8, col * rng.uniform(0.96, 1.04), peak=1.2, pw=0.55,
                  hamp=0.9, rough=0.62, shade=0.1, rib=0.1, hbase=hbase)


def paint_oak(cv, rng, rect):
    segs, nodes = grow_spray(rng, rect, 6, 1.15, 0.8, 12.0, 0.2, (0.36, 0.2), 5.5, margin=18, lump=0.28, turn=(0.5, 1.0))
    leaves = []
    for q, a, depth, i, f in nodes:
        if i == -1:  # a bunch at each twig's end
            for da in (-1.1, -0.55, 0.0, 0.55, 1.1):
                leaves.append((q, a + da + rng.normal(0, 0.15), rng.uniform(34, 46)))
        elif (f > 0.2 or depth) and i % 2 == 0:
            s = 1 if (i // 2) % 2 else -1
            leaves.append((q, a + s * rng.uniform(0.6, 1.1), rng.uniform(32, 44)))
    back, front = layered(rng, leaves, None, 0.42)

    def draw(items):
        for (q, a, ln), shaded in items:
            if _fits(q, a, ln, rect, 9):
                oak_leaf(cv, rng, q, a, ln, oak_col(rng, shaded), 0.0 if shaded else 1.0)
    draw(back)
    draw_twigs(cv, rng, segs, rgb(66, 58, 50), rgb(98, 88, 74))
    draw(front)


def paint_ranked(cv, rng, rect, col, wide, veins, nv, rough, twig, llen=(24, 34)):
    """Beech and hornbeam: flat zigzag sprays of oval leaves in two ranks."""
    segs, nodes = grow_spray(rng, rect, 6, 1.15, 0.82, 10.0, 0.16, (0.3, 0.2), 4.5, margin=16, turn=(0.5, 0.85))
    leaves = []
    for q, a, depth, i, f in nodes:
        if i == -1:
            leaves.append((q, a + rng.normal(0, 0.15), rng.uniform(llen[0] + 2, llen[1])))
        elif f > 0.12 or depth:
            s = 1 if i % 2 else -1
            leaves.append((q, a + s * rng.uniform(0.7, 1.05), rng.uniform(*llen)))
            if rng.random() < 0.35:
                leaves.append((q, a - s * rng.uniform(0.7, 1.05), rng.uniform(llen[0] - 2, llen[1] - 4)))
    back, front = layered(rng, leaves, None, 0.4)

    def draw(items):
        for (q, a, ln), shaded in items:
            if _fits(q, a, ln, rect, 5):
                leaf2(cv, q, a, ln, ln * wide, col(rng, shaded), peak=0.86, pw=0.62, hamp=1.0, rough=rng.uniform(*rough), shade=0.2,
                      rib=0.2, veins=veins, nv=nv, hbase=0.0 if shaded else 1.0)
    draw(back)
    draw_twigs(cv, rng, segs, *twig)
    draw(front)


def paint_maple(cv, rng, rect):
    """Field maple: opposite pairs of small blunt five-lobed leaves on long stalks."""
    segs, nodes = grow_spray(rng, rect, 5, 1.1, 0.74, 13.0, 0.09, (0.26, 0.14), 5.0, margin=22, lump=0.28, turn=(0.6, 0.9))
    leaves = []
    for q, a, depth, i, f in nodes:
        if i == -1:
            for da in (-0.8, 0.0, 0.8):
                leaves.append((q, a + da + rng.normal(0, 0.15), rng.uniform(6, 14), rng.uniform(28, 38)))
        elif i % 2 == 1 and (f > 0.18 or depth):
            for s in (-1, 1):
                leaves.append((q, a + s * rng.uniform(0.75, 1.25), rng.uniform(10, 24), rng.uniform(26, 38)))
    back, front = layered(rng, leaves, None)

    def draw(items):
        for (q, a, stalk, ln), shaded in items:
            b = q + _dir(a) * stalk
            a2 = a + rng.normal(0, 0.3)
            c = b + _dir(a2) * ln * 0.45
            if not (_inside(c, rect, ln * 0.62) and _inside(b, rect, 4)):
                continue
            pc = (rgb(176, 96, 60) if rng.random() < 0.5 else rgb(190, 160, 70)) * (0.7 if shaded else 1.0)
            cv.capsule(q, b, 0.9, 0.8, pc, pc, hamp=0.8, rough=0.6, hbase=0.4)
            maple_leaf(cv, rng, b, a2, ln, maple_col(rng, shaded), 0.0 if shaded else 1.0)
    draw(back)
    draw_twigs(cv, rng, segs, rgb(96, 80, 62), rgb(132, 112, 86))
    draw(front)


def soften(cv, rect, k):
    cv.hgt[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS] *= k


def build_autumn_textures():
    rng = np.random.default_rng(8801)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    # oak: grey-brown, deep fissures between flat-topped ridges, green with algae on the damp side
    paint_bark(cv, rng, AU_BARK["oak"], rgb(46, 40, 34), rgb(96, 86, 72), rgb(136, 126, 108), 9.0, 0, 0.6, warm=rgb(104, 108, 78),
               plates=0.35)
    # beech: smooth silver-grey, faint bands and paler lichen blotches
    paint_bark(cv, rng, AU_BARK["beech"], rgb(100, 102, 98), rgb(138, 140, 134), rgb(168, 170, 162), 4.0, 0, 0.12, warm=rgb(160, 166, 148))
    soften(cv, AU_BARK["beech"], 0.35)
    # field maple: pale brown and corky, in narrow ridges
    paint_bark(cv, rng, AU_BARK["maple"], rgb(70, 58, 46), rgb(126, 108, 88), rgb(164, 148, 124), 7.0, 0, 0.45, warm=rgb(150, 122, 92),
               plates=0.2)
    # hornbeam: smooth grey, fluted, streaked with silver down the stem
    paint_bark(cv, rng, AU_BARK["hornbeam"], rgb(76, 78, 74), rgb(122, 124, 118), rgb(178, 180, 172), 15.0, 0, 0.14, warm=rgb(146, 150, 128))
    soften(cv, AU_BARK["hornbeam"], 0.5)
    # The oak's and the maple's bark photo-scanned (Poly Haven, CC0) over the painted strips:
    # Korean oak's deep fissures, green with algae; willow's narrow corky ridges for the maple.
    # (Beech and hornbeam are smooth: painted as they were.) along = vper / the trunk's girth.
    bu.scan_bark(cv, AU_BARK["oak"], "jolcham_oak_bark_01", 1.3, 2 * math.pi * 0.2)
    bu.scan_bark(cv, AU_BARK["maple"], "bark_willow_02", 1.6, 2 * math.pi * 0.14)
    for rect in AU_CELLS["oak"]:
        paint_oak(cv, rng, rect)
    for rect in AU_CELLS["beech"]:  # glossy, the veins faint
        paint_ranked(cv, rng, rect, beech_col, 0.62, 0.10, 7, (0.36, 0.5), (rgb(70, 62, 56), rgb(98, 88, 76)))
    for rect in AU_CELLS["maple"]:
        paint_maple(cv, rng, rect)
    for rect in AU_CELLS["hornbeam"]:  # narrower, pleated along its many veins
        paint_ranked(cv, rng, rect, hornbeam_col, 0.52, 0.2, 11, (0.5, 0.62), (rgb(62, 58, 54), rgb(92, 86, 76)), llen=(22, 31))
    finish_cards(cv, "autumn", 1.1)


# ----------------------------------------------------------------------------------------------
# painting: bracken and lupins
# ----------------------------------------------------------------------------------------------
BRACKEN_TINTS = [  # (dark, light) of a frond's pinnules, and how much green is left at its foot
    (rgb(132, 78, 30), rgb(196, 134, 48), 0.0),    # russet to gold
    (rgb(150, 100, 36), rgb(218, 170, 66), 0.35),  # golden, greenish yet towards the stalk
    (rgb(108, 64, 30), rgb(170, 108, 44), 0.0),    # brown, nearly done
]


def paint_bracken(cv, rng, rect, tint):
    """One frond: a bare stalk, then a triangular blade of pinnae, each a small frond of pinnules itself."""
    dark, light, green = tint
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    ln = rect[3] - rect[1] - 14
    amp, ph = rng.uniform(-9, 9), rng.uniform(0, 3)
    centre = lambda f: np.array([cx + amp * math.sin(f * 3.0 + ph) * f, by - ln * f])
    hw = (rect[2] - rect[0]) * 0.5 - 10
    stalk0 = 0.2  # the blade starts here
    prev = centre(0.0)
    for k in range(1, 41):  # stalk and rachis: straw-brown
        q = centre(k / 40)
        r = 3.6 * (1 - 0.8 * k / 40)
        cv.capsule(prev, q, r, r, rgb(128, 92, 46), rgb(166, 128, 62), hamp=1.4, rough=0.75, shade=0.25)
        prev = q
    npair = 15
    for k in range(npair):
        g = k / (npair - 1)
        f = stalk0 + (0.985 - stalk0) * g ** 0.82
        p = centre(f)
        d = centre(min(f + 0.02, 1.0)) - centre(f - 0.02)
        ta = math.atan2(d[0], -d[1])
        pl = hw * (1 - g) ** 0.9 * (1.0 if k else 0.92) + 6
        for sg in (-1, 1):
            a = ta + sg * (1.22 - 0.5 * g + rng.normal(0, 0.05))
            l = pl * rng.uniform(0.9, 1.04)
            sweep = -sg * rng.uniform(0.15, 0.4)  # a pinna curves towards the frond's tip
            c0 = _mix(dark, light, rng.random() ** 1.1)
            if rng.random() < green * (1 - g) * 1.6:
                c0 = _mix(rgb(112, 128, 48), c0, rng.random() * 0.4)
            s, q, aa = 0.0, p.copy(), a
            step = 6.0
            while s < l:
                h = s / l
                q2 = q + _dir(aa) * step
                if not _inside(q2, rect, 3):
                    break
                cv.capsule(q, q2, 1.2, 0.9, rgb(140, 104, 50), rgb(160, 122, 58), hamp=1.1, rough=0.75)
                pn = (hw * 0.2 * (1 - h) ** 0.75 + 2.5) * (0.5 + 0.5 * min(1.0, l / (0.6 * hw)))
                if s > 3:
                    for s2 in (-1, 1):
                        if _inside(q2 + _dir(aa + s2 * 1.15) * pn, rect, 3):
                            cv.leaf(q2, aa + s2 * (1.15 + rng.normal(0, 0.07)), pn, max(3.4, pn * 0.3), c0 * (1 + rng.normal(0, 0.08)),
                                    hamp=1.0, rough=0.7, shade=0.22, rib=0.1)
                q, aa, s = q2, aa + sweep * step / max(l, 1), s + step
            if _inside(q, rect, 6):
                cv.leaf(q - _dir(aa) * 2, aa, 8, 4.5, c0, hamp=1.0, rough=0.7)


def lupin_green(rng, k=1.0):
    return _mix(rgb(58, 100, 44), rgb(118, 162, 72), rng.random() ** 1.1) * k * rng.uniform(0.93, 1.07)


def palmate(cv, rng, c, r, squash, k=1.0, turn=0.0):
    """A lupin leaf seen at a slant: leaflets radiating from the stalk's end, folded up along their midribs."""
    n = int(rng.integers(9, 13))
    col = lupin_green(rng, k)
    a0 = rng.uniform(0, 1)
    order = sorted(range(n), key=lambda i: -math.cos((i + a0) / n * 2 * math.pi))  # far leaflets first
    for i in order:
        a = (i + a0) / n * 2 * math.pi
        v = np.array([math.sin(a), -squash * math.cos(a)])
        ct, st = math.cos(turn), math.sin(turn)
        v = np.array([v[0] * ct - v[1] * st, v[0] * st + v[1] * ct])
        ln = r * float(np.linalg.norm(v)) * rng.uniform(0.9, 1.05)
        if ln < 3:
            continue
        cv.leaf(c, math.atan2(v[0], -v[1]), ln, max(r * 0.26, 3.0), col * (1 + rng.normal(0, 0.05)) * (0.86 if math.cos(a) > 0.3 else 1.0),
                hamp=1.0, rough=0.6, shade=0.2, rib=0.3)
    cv.capsule(c, c, 1.6, 1.6, rgb(150, 164, 96) * k, rgb(150, 164, 96) * k, hamp=0.6, rough=0.6)


def stalk_to(cv, rng, a, b, w, k=1.0, bow=0.12):
    """A bowed green stalk from a to b; returns its points."""
    a, b = np.array(a, float), np.array(b, float)
    d = b - a
    mid = (a + b) * 0.5 + np.array([-d[1], d[0]]) * bow * rng.uniform(-1, 1)
    pts = [(1 - t) ** 2 * a + 2 * t * (1 - t) * mid + t * t * b for t in np.linspace(0, 1, 9)]
    ca, cb = rgb(84, 112, 56) * k, rgb(118, 146, 74) * k
    for i, (p, q) in enumerate(zip(pts, pts[1:])):
        cv.capsule(p, q, w * (1 - 0.05 * i), w * (1 - 0.05 * (i + 1)), ca, cb, hamp=1.2, rough=0.65, shade=0.25, hbase=0.2)
    return pts


LUPIN_HUES = [  # (wings and keel, the banner's patch): what colour a spike is
    (rgb(84, 80, 188), rgb(206, 206, 240)),    # blue-violet, the banner white-eyed
    (rgb(124, 76, 178), rgb(190, 150, 214)),   # purple
    (rgb(66, 72, 164), rgb(150, 156, 222)),    # deep blue
    (rgb(202, 100, 150), rgb(238, 190, 208)),  # pink
    (rgb(226, 212, 226), rgb(250, 246, 240)),  # white, flushed
]


def spike(cv, rng, base, h, hue, rect, lean=0.0, k=1.0, s=1.0, leaves=True):
    """A flowering stem `h` pixels tall from `base`: leaves on the lower stalk, then the raceme, whorl on
    whorl of pea flowers, open at the bottom and in tight bud at the tip. `s` scales the flowers."""
    base = np.array(base, float)
    top = base + _dir(lean) * h
    pts = stalk_to(cv, rng, base, top, 2.3 * s, k, bow=0.03)
    at = lambda f: pts[min(int(f * 8), 7)] + (pts[min(int(f * 8), 7) + 1] - pts[min(int(f * 8), 7)]) * (f * 8 - min(int(f * 8), 7))
    r0 = rng.uniform(0.36, 0.44)  # where the flowers begin
    if leaves:
        for f in rng.uniform(0.08, r0 - 0.06, int(rng.integers(2, 4))):
            p = at(f)
            sg = 1 if rng.random() < 0.5 else -1
            c = p + _dir(lean + sg * rng.uniform(0.7, 1.2)) * rng.uniform(14, 24) * s
            if _inside(c, rect, 15 * s):
                stalk_to(cv, rng, p, c, 1.1 * s, k * 0.9)
                palmate(cv, rng, c, rng.uniform(13, 17) * s, rng.uniform(0.45, 0.85), k * 0.92, rng.uniform(-0.5, 0.5))
    wing, banner = hue
    gap = 7.0 * s
    n = max(int(h * (0.985 - r0) / gap), 4)
    faded = _mix(wing, rgb(120, 104, 110), 0.45)
    for j in range(n):  # from the bottom whorl up
        g = j / (n - 1)
        p = at(r0 + (0.985 - r0) * g)
        hw = (25.0 * (1 - g) ** 0.75 + 3.0) * s * min(1.0, 0.6 + 2.5 * g)  # tapering, a little narrow at its foot too
        bud = max(0.0, (g - 0.72) / 0.28)
        col = _mix(_mix(faded, wing, min(1.0, g * 5)), rgb(132, 150, 104), bud * 0.8) * k
        for x in sorted(rng.uniform(-1, 1, 6 if g < 0.8 else 3), key=abs, reverse=True):  # the outer florets behind
            c = p + np.array([x * hw, rng.normal(0, 1.2) * s])
            a = lean + x * 1.25 + rng.normal(0, 0.15)
            ll = (13.0 - 7.0 * bud) * s * rng.uniform(0.85, 1.1)
            shade = 1.0 - 0.22 * abs(x) + rng.normal(0, 0.05)
            if not _inside(c + _dir(a) * ll, rect, 2):
                continue
            leaf2(cv, c - _dir(a) * ll * 0.3, a, ll, ll * 0.72, col * shade, peak=1.1, pw=0.6, hamp=1.2, rough=0.55, shade=0.2, rib=0.0,
                  hbase=1.0 - abs(x))
            if bud < 0.5 and rng.random() < 0.75:  # the banner, turned up above the wings
                bc = _mix(banner, col, bud) * k
                q = c + _dir(a) * ll * 0.15 + _dir(lean) * ll * 0.3
                cv.capsule(q, q, ll * 0.2, ll * 0.2, bc, bc, hamp=0.6, rough=0.5, shade=0.1, hbase=1.6 - abs(x))


def leaf_mound(cv, rng, rect, n, reach, r, k=1.0, foot=None, lift=0.0):
    """A lupin's leaves from the side: long stalks fanning from the plant's foot, a palmate leaf on each."""
    foot = np.array(foot if foot is not None else ((rect[0] + rect[2]) * 0.5, rect[3] - 3), float)
    items = []
    for i in range(n):
        a = float(np.clip(rng.normal(0, 0.85), -1.45, 1.45))
        ln = reach * rng.uniform(0.35, 1.0) * (1.0 + 0.5 * abs(math.sin(a)))
        c = foot + _dir(a) * ln + np.array([0.0, -lift * rng.random()])
        rr = r * rng.uniform(0.8, 1.15)
        if _inside(c, rect, rr + 3):
            items.append((c, a, rr))
    items.sort(key=lambda t: t[0][1])  # the high ones behind
    for j, (c, a, rr) in enumerate(items):
        kk = k * (0.72 + 0.28 * j / max(len(items) - 1, 1))
        stalk_to(cv, rng, foot + np.array([rng.normal(0, 6), 0.0]), c, 1.3, kk * 0.9)
        palmate(cv, rng, c, rr, rng.uniform(0.35, 0.9), kk, rng.uniform(-0.6, 0.6))


def build_wayside_textures():
    rng = np.random.default_rng(8812)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    for rect, tint in zip(BRACKEN_CELLS, BRACKEN_TINTS):
        paint_bracken(cv, rng, rect, tint)
    for rect, hue in zip(LUPIN_SPIKES, LUPIN_HUES):
        spike(cv, rng, ((rect[0] + rect[2]) * 0.5, rect[3] - 3), (rect[3] - rect[1] - 10) * rng.uniform(0.94, 1.0), hue, rect,
              lean=rng.normal(0, 0.012))
    for rect in LUPIN_LEAVES:
        leaf_mound(cv, rng, rect, 44, 165, 31)
    # the far twin's whole plant, at about 0.37 of the near cards' scale: leaves, then its spikes through them
    rect = LUPIN_STAND
    cx, by, H = (rect[0] + rect[2]) * 0.5, rect[3] - 3, rect[3] - rect[1]
    leaf_mound(cv, rng, rect, 60, 150, 21, 0.85, lift=50)
    stems = [(-112, 0.74, 1), (-64, 0.9, 0), (-18, 0.97, 1), (30, 0.84, 2), (74, 0.93, 0), (118, 0.7, 3), (-90, 0.6, 2), (50, 0.62, 4)]
    for dx, hf, hue in sorted(stems, key=lambda t: -t[1]):
        spike(cv, rng, (cx + dx * 0.55, by), (H - 12) * hf, LUPIN_HUES[hue], rect, lean=dx / 118 * 0.2 + rng.normal(0, 0.03), s=0.62,
              leaves=False)
    leaf_mound(cv, rng, rect, 30, 120, 21, 1.0)
    finish_cards(cv, "wayside", 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def build_bracken(seed, size, ninner, nouter):
    """Fronds on upright stalks that arch over and out, each a strip of three quads along the frond."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, 6.28)
    nseg = 3
    for i in range(ninner + nouter):
        inner = i < ninner
        az = a0 + 2 * math.pi * ((i + rng.uniform(-0.22, 0.22)) / ninner if inner else (i + 0.5 + rng.uniform(-0.22, 0.22)) / nouter)
        out = np.array([math.cos(az), 0, math.sin(az)])
        tang = np.array([-math.sin(az), 0, math.cos(az)])
        ln = rng.uniform(0.8, 1.0) * (0.78 if inner else 1.0)
        e0 = math.radians(rng.uniform(72, 86) if inner else rng.uniform(52, 72))  # the stalk
        e1 = math.radians(rng.uniform(-4, 24) if inner else rng.uniform(-38, -8))  # the blade's tip, bowed over
        rect = BRACKEN_CELLS[int(rng.integers(3))]
        w = ln * (rect[2] - rect[0]) / (rect[3] - rect[1]) * 1.15
        roll = rng.normal(0, 0.22)
        p = out * rng.uniform(0.02, 0.1 if inner else 0.2)
        rows = [(p, tang * w, 0.0)]
        for s in range(nseg):
            e = e0 + (e1 - e0) * ((s + 0.35) / nseg) ** 0.8
            p = p + (out * math.cos(e) + UP * math.sin(e)) * ln / nseg
            p[1] = max(p[1], 0.05)
            side = unit(tang * math.cos(roll) + np.cross(out, tang) * math.sin(roll) * (s + 1) / nseg) * w
            rows.append((p.copy(), side, (s + 1) / nseg))
        card_strip(mb, rng, rows, rect, ground_normal)
    return fit(mb, size)


def lupin_normal(p):
    return unit(np.array([0.0, 0.8, 0.0]) + unit([p[0], 0.0, p[2]]) * 0.6)


def build_lupin(seed, size, nspike, nmound, nlay, hues):
    """A clump: `nspike` flowering stems (two crossed cards each) standing out of a mound of leaves
    (`nmound` upright cards bowed outward, `nlay` laid back to face the sky)."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, 6.28)
    H = size[1]
    for i in range(nmound):
        az = a0 + i * math.pi / nmound + rng.normal(0, 0.12)
        side = np.array([math.cos(az), 0, math.sin(az)])
        fwd = np.array([-math.sin(az), 0, math.cos(az)]) * (1 if i % 2 else -1)
        rect = LUPIN_LEAVES[i % 2]
        h = H * rng.uniform(0.4, 0.5)
        w = h * (rect[2] - rect[0]) / (rect[3] - rect[1]) * 0.95
        b = fwd * rng.uniform(0.0, 0.1) + side * rng.normal(0, 0.05)
        th = rng.uniform(0.25, 0.5)
        rows = [(b, side * w, 0.0), (b + UP * h * 0.5 + fwd * h * 0.06, side * w, 0.5),
                (b + UP * h * (0.5 + 0.5 * math.cos(th)) + fwd * h * (0.06 + 0.5 * math.sin(th)), side * w, 1.0)]
        card_strip(mb, rng, rows, rect, lupin_normal)
    for i in range(nlay):
        az = a0 + 1.0 + i * 2 * math.pi / nlay + rng.normal(0, 0.2)
        out = np.array([math.cos(az), 0, math.sin(az)])
        side = np.array([-math.sin(az), 0, math.cos(az)])
        rect = LUPIN_LEAVES[int(rng.integers(2))]
        h = H * rng.uniform(0.34, 0.42)
        w = h * (rect[2] - rect[0]) / (rect[3] - rect[1]) * 0.9
        el = math.radians(rng.uniform(24, 40))
        b = out * rng.uniform(0.04, 0.1) + UP * H * rng.uniform(0.1, 0.16)
        rows = [(b, side * w, 0.0), (b + (out * math.cos(el) + UP * math.sin(el)) * h, side * w, 1.0)]
        card_strip(mb, rng, rows, rect, lupin_normal)
    for i in range(nspike):
        r = 0.3 * size[0] * math.sqrt((i + 0.5) / nspike) if i else 0.03
        th = a0 + i * 2.39996 + rng.normal(0, 0.2)
        b = np.array([r * math.cos(th), 0.0, r * math.sin(th)])
        rect = LUPIN_SPIKES[hues[i % len(hues)]]
        h = H * (1.0 if i == 0 else rng.uniform(0.66, 0.97) * (1 - 0.25 * r / (0.3 * size[0])))
        w = h * (rect[2] - rect[0]) / (rect[3] - rect[1])
        axis = unit(UP + unit(b + 1e-6) * rng.uniform(0.0, 0.16) * (r > 0.05) + rng.normal(0, 0.035, 3) * np.array([1, 0, 1]))
        psi = rng.uniform(0, math.pi)
        mirror = rng.random() < 0.5
        for c in range(2):
            ps = psi + c * math.pi / 2
            side = np.array([math.cos(ps), 0, math.sin(ps)])
            card_strip(mb, rng, [(b, side * w, 0.0), (b + axis * h, side * w, 1.0)], rect, lupin_normal, mirror=mirror)
    return fit(mb, size)


def build_lupin_far(seed, size):
    """The far twin: the whole plant painted on three crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        az = a0 + i * math.pi / 3 + rng.normal(0, 0.1)
        side = np.array([math.cos(az), 0, math.sin(az)])
        b = np.array([-math.sin(az), 0, math.cos(az)]) * rng.normal(0, 0.04)
        card_strip(mb, rng, [(b, side * size[0], 0.0), (b + UP * size[1], side * size[0], 1.0)], LUPIN_STAND, lupin_normal)
    return fit(mb, size)


TREES = {
    # Oak: a stout bole, heavy crooked limbs spreading wide from a low fork, a broad lumpy dome.
    "autumn_0": ("autumn", Tree, dict(
        seed=301, height=3.85, crown_base=1.75, radius=0.95, widest=0.4, skirt=0.75, top=2.2, lump=0.22, trunk_r=0.2, leader=0.78,
        fork=0.4, kink=0.06, bark=AU_BARK["oak"], cells=AU_CELLS["oak"], limbs=8, limb_from=(0.36, 0.56), reach_t=(0.1, 0.9),
        gamma=1.0, arch=0.3, leaf_t=(0.55, 0.8, 1.0), twigs=2, cards=(2, 3), card=(0.68, 0.92), aim=(0.5, 0.5, 0.4, 0.38), lay="clump",
        bent=0.15, vper=1.3), 1200),
    # Beech: a smooth grey leader right up through a tall ovoid crown, limbs rising then levelling into flat layered sprays.
    "autumn_1": ("autumn", Tree, dict(
        seed=312, height=5.05, crown_base=1.7, radius=0.64, widest=0.4, skirt=0.6, top=1.6, lump=0.14, trunk_r=0.145, leader=0.9,
        kink=0.03, bark=AU_BARK["beech"], cells=AU_CELLS["beech"], limbs=11, limb_from=(0.3, 0.85), reach_t=(0.05, 0.93), gamma=0.9,
        arch=0.75, over=0.1, leaf_t=(0.5, 0.75, 1.0), twigs=2, cards=(2, 3), card=(0.5, 0.72), aim=(0.6, 0.6, 0.0, 0.3), lay="flat",
        tilt=0.75, bent=0.2, taper=0.9, twig_up=0.05), 1200),
    # Field maple: a short twisting stem, a round dense head as broad as it is tall.
    "autumn_2": ("autumn", Tree, dict(
        seed=323, height=3.85, crown_base=1.75, radius=1.02, widest=0.45, skirt=0.7, top=2.4, lump=0.14, trunk_r=0.14, leader=0.8,
        fork=0.36, kink=0.06, bark=AU_BARK["maple"], cells=AU_CELLS["maple"], limbs=9, limb_from=(0.32, 0.56), reach_t=(0.12, 0.92),
        gamma=0.9, arch=0.3, leaf_t=(0.55, 0.8, 1.0), twigs=2, cards=(2, 3), card=(0.64, 0.86), aim=(0.5, 0.5, 0.4, 0.4), lay="clump",
        bent=0.12, twist=0.5, lean=(-0.02, 0.03)), 1200),
    # Hornbeam: a fluted grey stem, many fine limbs climbing steeply into a neat egg of a crown.
    "autumn_3": ("autumn", Tree, dict(
        seed=334, height=3.45, crown_base=1.65, radius=0.68, widest=0.42, skirt=0.62, top=1.8, lump=0.12, trunk_r=0.12, leader=0.9,
        kink=0.035, bark=AU_BARK["hornbeam"], cells=AU_CELLS["hornbeam"], limbs=10, limb_from=(0.34, 0.8), reach_t=(0.1, 0.93),
        gamma=0.9, arch=0.5, over=0.05, leaf_t=(0.55, 0.8, 1.0), twigs=2, cards=(2, 3), card=(0.48, 0.66), aim=(0.6, 0.5, 0.3, 0.32),
        lay="clump", bent=0.15, taper=0.9, min_rise=0.15, lean=(0.02, 0.01)), 1200),
}
SMALL = {
    # name: (atlas, builder, triangle limit); sizes (x, y, z extents) as the plain models they replace
    "bracken_0": ("wayside", lambda: build_bracken(401, (1.03, 0.5, 1.06), 6, 12), 120),
    "bracken_1": ("wayside", lambda: build_bracken(402, (0.81, 0.51, 0.8), 5, 10), 120),
    "lupin_0": ("wayside", lambda: build_lupin(411, (0.95, 1.04, 0.97), 8, 5, 6, (0, 1, 0, 2, 1, 3, 0, 1)), 150),
    "lupin_1": ("wayside", lambda: build_lupin(412, (0.94, 0.93, 0.99), 6, 5, 5, (1, 0, 2, 0, 4, 1)), 150),
}
SMALL_FAR = {
    "lupin_0_far": ("wayside", lambda: build_lupin_far(421, (0.8, 1.0, 0.8)), 8),
    "lupin_1_far": ("wayside", lambda: build_lupin_far(422, (0.8, 0.9, 0.8)), 8),
}
ATLASES = {"autumn": build_autumn_textures, "wayside": build_wayside_textures}
# For bu.check() and bu.load_model(): name -> (atlas, builder, triangle limit).
PLANTS = {name: (atlas, (lambda cls=cls, sp=sp: cls(sp).build()), limit) for name, (atlas, cls, sp, limit) in TREES.items()}
PLANTS.update(SMALL)
PLANTS.update(SMALL_FAR)
FAR_ATLAS = {name + "_far": atlas for name, (atlas, _, _, _) in TREES.items()}  # (written by textured_far.py; for the previews)


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        return bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved


def colours():
    """The mean colour (sRGB, averaged in linear light) of each plant's own leaves, for core/meshes.cpp's leafColour."""
    from PIL import Image
    for atlas, cells in (("autumn", {"autumn_%d" % i: AU_CELLS[s] for i, s in enumerate(SPECIES)}),
                         ("wayside", {"bracken_": BRACKEN_CELLS, "lupin_": [LUPIN_STAND]})):
        alb = np.asarray(Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB"), np.float64) / 255
        mask = np.asarray(Image.open(os.path.join(TEX, atlas + "_mask.png")).convert("L")) >= 128
        lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
        for name, rects in cells.items():
            px = np.concatenate([lin[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects])
            m = px.mean(0)
            s = np.where(m <= 0.0031308, m * 12.92, 1.055 * m ** (1 / 2.4) - 0.055)
            print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in s)))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
def woodland(sc):
    import bpy
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.13, 0.12, 0.05, 1)
    return sc


def render_one(name):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = name in SMALL
    sc = woodland(bu.stage((640, 640) if small else (640, 800)))
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, -58, 24 if small else 7, fill=0.8 if small else 0.66)
    sc.render.filepath = os.path.join(PREV, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_row(names, out, res, gap, el, lens=85):
    import bpy
    bp.reset_scene()
    x, all_obs = 0.0, []
    bu.human(x, 0.0)
    x += 1.0
    for name in names:
        j, _ = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        acc = j["accessors"][j["meshes"][0]["primitives"][0]["attributes"]["POSITION"]]
        x += -acc["min"][0] + gap
        all_obs += bu.load_model(name, x=x)
        x += acc["max"][0]
    sc = woodland(bu.stage(res, samples=40))
    lo, hi = bu.bounds(all_obs)
    bu.aim(sc, [-0.6, -1.0, 0.0], [x + 0.3, 1.0, max(hi[2], 1.9)], -90, el, lens=lens, fill=1.0)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


def render_lineup(out):
    """Two rows beside a 1.8 m figure: the trees and their far twins; the bracken and the lupins, closer."""
    from PIL import Image
    saved = bu.PLANTS
    bu.PLANTS = dict(PLANTS, **{n: (a, None, 0) for n, a in FAR_ATLAS.items()})
    try:
        render_row(list(TREES) + [n + "_far" for n in TREES], "/tmp/autumn_row_a.png", (2400, 760), 0.5, 4.0)
        render_row(list(SMALL) + list(SMALL_FAR), "/tmp/autumn_row_b.png", (2400, 640), 0.35, 10.0)
    finally:
        bu.PLANTS = saved
    a, b = Image.open("/tmp/autumn_row_a.png").convert("RGB"), Image.open("/tmp/autumn_row_b.png").convert("RGB")
    im = Image.new("RGB", (a.width, a.height + b.height))
    im.paste(a, (0, 0))
    im.paste(b, (0, a.height))
    im.save(out)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS]
    atl = [a for a in args if a in ATLASES] or list(ATLASES)
    what = {a for a in args if a not in names and a not in ATLASES and a != "lineup"}
    what = what or ({"previews"} if "lineup" in args else {"textures", "models", "far", "check", "previews"})
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    sel = lambda n: not names or n in names
    if "textures" in what:
        for a in atl:
            ATLASES[a]()
        print("wrote textures to", TEX)
    if "models" in what:
        for name, (atlas, fn, limit) in PLANTS.items():
            if sel(name) and name not in SMALL_FAR:
                mb = finish_plant(fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget")
                bp.export_model(name, atlas, mb)
    if "far" in what:
        for name, (atlas, fn, limit) in SMALL_FAR.items():
            if sel(name) or sel(name[:-4]):
                mb = finish_plant(fn())
                assert len(mb.tris) <= limit, (name, len(mb.tris), "over the triangle budget")
                bp.export_model(name, atlas, mb)
        # textured_far.py thins and grows the cards of a lean build of each tree (Tree.far), written
        # beside the models for it to read and removed after.
        srcs, trees = [], [n for n in TREES if sel(n)]
        for name in trees:
            atlas, cls, sp, limit = TREES[name]
            bp.export_model(name + "_farsrc", atlas, finish_plant(cls(dict(sp, far=True)).build()))
            srcs.append(os.path.join(MODEL_DIR, name + "_farsrc.glb"))
        try:
            if trees:
                subprocess.check_call([sys.executable, "-I", os.path.join(HERE, "textured_far.py")] + trees)
        finally:
            for f in srcs:
                os.remove(f)
    if "check" in what and not check():
        sys.exit(1)
    if "colours" in what:
        colours()
    if "previews" in what:
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        for name in PLANTS:
            if sel(name) and name not in SMALL_FAR and not (names == [] and "lineup" in args):
                render_one(name)
        bu.PLANTS = saved
        if not names or "lineup" in args:
            render_lineup(os.path.join(PREV, "autumn_lineup.png"))


if __name__ == "__main__":
    main()
