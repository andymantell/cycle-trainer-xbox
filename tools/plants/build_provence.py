# build_provence.py - the planted rows of Provence and Tuscany, textured: lavender (lavandin, Lavandula x
# intermedia, as on the Valensole plateau in July: each bush a round hummock of narrow grey-green leaves
# under a haze of upright flower spikes on thin stems, violet; the bushes touch along the row, so a row is
# one ridge with a notch between each bush and the next, bristly all over: its outline is spikes against the
# earth and the sky, not a line) and vines (Vitis vinifera trained on a trellis: gnarled dark trunks to
# a cordon at knee height, the year's shoots tied up between wires into a leafy hedge from 0.6 to 1.7 m,
# palmate leaves, bunches of dark grapes low in it; a wooden post).
#
# Both are 6.4 m SEGMENTS of a row, along +X, centred on the origin; the game lays one every 6.4 m (the
# rows of core/scenery.cpp), so each end joins the next segment: the lavender's bushes are six to a
# segment with a notch at each end, the same at both; its strip shows two bushes and repeats; the vines' walls
# of leaves, cordon and wires run through, the trunks and the post stand clear of the ends. A lavender row's
# last segment is lavender_end: it begins as any other, and its last bush is a dome on its own, down to the
# ground by x = 2.6 (the game turns it round for the row's beginning).
#
# There are thousands of segments by the road, so they are light. The lavender is nearly all cut-out cards:
# along the row, seven of the strip (two bushes from the side: their fans of spikes, the notch between), one
# upright down the middle, two pairs leaning out from under it and a low one down each flank; across each
# bush two of a dome (a bush seen along the row) crossed; at its foot each side a mound of leaves. Inside, a
# low opaque ridge in the shade of all that, so nothing shows through the row. Its far twin (lavender_far,
# from 16 m): two cards of the strip crossed along the row and a dome aslant each bush. The vines are bark
# tubes (trunks, cordon), a post, two wires, and cards of leaves: a wall each side, one down the middle, and
# cards across. All share one atlas, "provence".
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_provence.py              # textures + models + check + previews
#     python3 -I tools/plants/build_provence.py textures     # only the atlas
#     python3 -I tools/plants/build_provence.py models       # only the .glb files (needs the atlas)
#     python3 -I tools/plants/build_provence.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_provence.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_provence.py field        # only the lavender field's four views, to /tmp
#     python3 -I tools/plants/build_provence.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_provence.py models previews vines     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{lavender,lavender_far,lavender_end,vines}.glb
#     game/assets/plants/textures/provence_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/{lavender,lavender_far,lavender_end,vines}.png, provence_lineup.png (the
#     lavender from the side and as a field from a rider's eye at 3 m, 15 m and 50 m and at the rows' ends; the
#     vines end to end and as a field)
#
# Conventions as build_waterside.py (whose helpers' homes this imports): Y up, metres, origin on the ground
# at the middle of the row, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material
# "plant:provence", no images embedded, baseColorFactor = mean linear colour of the atlas's opaque texels,
# DirectX normal maps, UVs inside [0,1]. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_more as bm  # noqa: E402
from build_plants import Canvas, MeshBuilder, cell_uv, finish_cards, fbm, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _mix, finish_plant, quad_out  # noqa: E402
from build_broadleaf import leaf2  # noqa: E402
from build_more import dot  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "provence"
SEG = 6.4  # a segment of row, metres
PERIOD = 3.2  # what the two strips show of a row before they repeat, metres
PXM = SIZE / PERIOD  # the strips' pixels to a metre

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
LAV_STRIP = (0, 0, 1024, 384)  # two bushes of a lavender row from the side (2.13 m, 0.8 m high), repeating across:
#                                leaves at its foot, the spikes fanning over them, their tips ragged against the sky
LAV_TUFTS = [(0, 736, 304, 820), (304, 736, 608, 820)]  # the foot of a bush: a low mound of leaves, 0.95 m by 0.26 m
LAV_DOMES = [(0, 820, 304, 1024), (304, 820, 608, 1024)]  # a bush seen along the row, a dome to the ground: 1.2 m by 0.8 m
VINE_WALL = (0, 384, 1024, 736)  # 3.2 m of the vines' wall of leaves from the side, 1.1 m high, repeating across
VINE_ENDS = [(608, 736, 784, 1024), (784, 736, 960, 1024)]  # the canopy seen along the row: 0.7 m by 1.15 m
VINE_BARK = (960, 736, 1008, 1024)  # opaque, round a trunk
POST_WOOD = (1008, 736, 1024, 1000)  # opaque, a weathered post
WIRE = (1008, 1000, 1024, 1024)  # opaque, galvanised
LAV_NB = 6  # bushes to a segment
BUSH = SEG / LAV_NB  # from one bush to the next along a row, metres
LAV_H = 0.8  # the lavender strip's height, metres
LAV_PXM = SIZE / (2 * BUSH)  # and its pixels to a metre
LAV_DIP = 0.5  # how high its spikes reach in the notch between two bushes
LAV_CORE = 0.3  # the strip has no holes below this height: what the row's core shows
DOME_PXM, TUFT_PXM = 253.0, 320.0
END_PXM = 250.0

LAV_LEAF = (rgb(100, 117, 90), rgb(138, 154, 120), rgb(166, 178, 146))  # 8a9a78 between its shade and its light
LAV_FLOWER = (rgb(111, 90, 168), rgb(138, 108, 192))  # 6f5aa8 .. 8a6cc0: violet, not blue
VINE_LEAF = (rgb(52, 80, 34), rgb(95, 138, 58), rgb(128, 160, 70), rgb(160, 172, 78))


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def _flower_col(rng, light, hue=0.0):
    """A lavender spike's colour: between the two violets, a few paler in the sun or pinker; `light` 0..1."""
    c = _mix(LAV_FLOWER[0], LAV_FLOWER[1], rng.random())
    k = rng.random()
    if k < 0.12:
        c = _mix(c, rgb(176, 160, 214), 0.6)  # catching the sun: lilac
    elif k < 0.18:
        c = _mix(c, rgb(150, 112, 178), 0.5)  # a pinker one
    c = c * np.array([1 + 0.05 * hue, 1.0, 1 - 0.04 * hue], np.float32)
    return c * (0.76 + 0.36 * light) * rng.uniform(0.93, 1.07)


def lav_spike(cv, rng, tip, ang, ln, light, stem, ymax, hue=0.0, scale=1.0):
    """A flower spike ending at `tip`, pointing along `ang` (0 = up): whorls of flowers down `ln` pixels of it,
    then `stem` pixels of bare thin stalk (not below image row ymax)."""
    d = _dir(ang)
    base = np.array(tip, float) - d * ln
    foot = base - _dir(ang + rng.normal(0, 0.1)) * stem
    if foot[1] > ymax:
        foot = base + (foot - base) * max(0.0, (ymax - base[1]) / (foot[1] - base[1]))
    sc = _mix(rgb(84, 86, 92), rgb(128, 142, 108), light) * (0.55 + 0.4 * light)  # (in the shade of the flowers, greyer)
    cv.capsule(foot, base, 0.72 * scale, 0.62 * scale, sc * 0.9, sc, hamp=0.6, rough=0.7, shade=0.15, hbase=0.2 + light)
    col = _flower_col(rng, light, hue)
    n = max(3, int(ln / (3.3 * scale)))
    for k in range(n):
        f = k / (n - 1)
        r = scale * (2.6 - 1.05 * f) * (0.78 if k == 0 else 1.0) * rng.uniform(0.9, 1.1)
        q = base + d * ln * f + np.array([rng.normal(0, 0.35), 0.0])
        dot(cv, q, r, col * rng.uniform(0.9, 1.1), hamp=1.4, rough=0.75, hbase=0.4 + 1.6 * light, shade=0.22)


def lav_leaf(cv, rng, p, ang, ln, light, scale=1.0):
    t = rng.random()
    c = _mix(LAV_LEAF[0], LAV_LEAF[1], t * 2) if t < 0.5 else _mix(LAV_LEAF[1], LAV_LEAF[2], t * 2 - 1)
    cv.leaf(p, ang, ln, rng.uniform(2.6, 3.6) * scale, c * (0.62 + 0.42 * light) * rng.uniform(0.92, 1.08), hamp=0.9, rough=0.7, shade=0.2, rib=0.2)


def _paste(cv, sub, rect):
    """A strip painted on its own (wrapping) canvas into its cell."""
    s = np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]
    cv.rgb[s], cv.a[s], cv.hgt[s], cv.rough[s] = sub.rgb, sub.a, sub.hgt, sub.rough


def _profile(rng, lo, full0, full1, hi, n):
    """n heights between lo and hi, most between full0 and full1 (a trapezium of density)."""
    out = []
    while len(out) < n:
        m = rng.uniform(lo, hi)
        w = min(1.0, (m - lo) / max(full0 - lo, 1e-6), (hi - m) / max(hi - full1, 1e-6))
        if rng.random() < w:
            out.append(m)
    return out


def paint_lav(sub, rng, w, h, pxm, top, mass, fan, nleaf, nspike, clump=0.035, leaf_top=0.26, head=(0.055, 0.085), low=0.2):
    """Lavender from the side on canvas `sub` (w by h pixels, its foot on the bottom edge, `pxm` pixels to a metre):
    `top(x)` the height the spikes' tips reach x metres along (0: none there), `mass(x)` the height it is opaque
    to (the shade inside the bush, behind the stems), `fan(x)` the way the stems lean there (radians, 0 = up).
    The narrow grey-green leaves round its foot (to `leaf_top`), then the spikes on their stems, the far ones
    first: tips anywhere from `low` to the top, more of them high; those at the top stand apart against the sky,
    ragged, in clumps (`clump` metres up and down)."""
    W = w / pxm
    k = pxm / 320.0 * 1.2  # the size of a spike's flowers and of a leaf (a little bolder than life: they are seen from afar)
    Y = lambda m: h - m * pxm
    xm = (np.arange(w * SS) + 0.5) / SS / pxm
    yy = (h - (np.arange(h * SS) + 0.5) / SS)[:, None] / pxm  # each row's height, m
    noise = fbm(rng, h * SS, w * SS, 1.6, 6)
    a = np.clip((mass(xm)[None, :] + 0.035 * noise - yy) * pxm * 0.35 + 0.5, 0, 1).astype(np.float32)
    a[yy[:, 0] > mass(xm).max() + 0.1] = 0
    t = np.clip(yy / 0.32, 0, 1)[..., None]
    base = (rgb(60, 68, 52) * (1 - t) + rgb(58, 48, 96) * t) * (1 + 0.1 * fbm(rng, h * SS, w * SS, 2.0, 3))[..., None]
    sub.rgb[:], sub.a[:], sub.rough[:] = base * a[..., None], a, 0.8 * a
    # Patches along it: a bush a little bluer or pinker, lighter or darker than the next; and the clumps of its top.
    ph = rng.uniform(0, 2 * math.pi, 7)
    wave = lambda x, n, p: math.sin(2 * math.pi * x / W * n + p)
    hue = lambda x: wave(x, 2, ph[0]) * 0.7 + wave(x, 5, ph[1]) * 0.5
    lum = lambda x: 1 + 0.07 * wave(x, 3, ph[2]) + 0.05 * wave(x, 7, ph[3])
    rag = lambda x: clump * (0.5 * wave(x, 9, ph[4]) + 0.35 * wave(x, 17, ph[5]) + 0.3 * wave(x, 31, ph[6]))
    one = lambda f, x: float(f(np.array([x]))[0])
    for _ in range(nleaf):
        x = rng.uniform(0, W)
        tp = one(top, x)
        m = rng.uniform(0.015, leaf_top) * rng.uniform(0.3, 1.0)
        if m > 0.75 * tp:
            continue
        ln = rng.uniform(0.035, 0.062) * pxm
        y = min(Y(m), h - 3)
        ang = float(np.clip(one(fan, x) * 1.3 + rng.normal(0, 0.5), -1.5, 1.5))
        lav_leaf(sub, rng, (x * pxm, y), ang, min(ln, y - 3), rng.uniform(0.25, 1.0) * (0.6 + 1.2 * m), k)
    jobs = []
    for _ in range(nspike):
        x = rng.uniform(0, W)
        tp = one(top, x)
        if tp < 0.05:
            continue
        tp = max(0.05, tp + rag(x) * min(1.0, tp / 0.3))
        lo = min(low, 0.35 * tp)
        m = min((lo + (tp - lo) * rng.random() ** 0.85) * float(np.clip(rng.normal(1, 0.045), 0.88, 1.1)), h / pxm - 0.012)
        jobs.append((rng.random(), x, m, tp))
    for depth, x, m, tp in sorted(jobs):
        clear = float(smoothstep(tp - 0.14, tp - 0.02, m))  # those against the sky are all in the light
        light = min(1.0, (0.3 + 0.7 * depth) * (0.72 + 0.33 * min(1.0, m / 0.6)) * lum(x) + 0.25 * clear)
        ang = float(np.clip(one(fan, x) + rng.normal(0, 0.14), -1.45, 1.45))
        lav_spike(sub, rng, (x * pxm, Y(m)), ang, rng.uniform(*head) * pxm, light, rng.uniform(0.07, 0.17) * pxm, h - 3, hue(x), k)


def _dome(x, c, r, hgt, p=0.6):
    return hgt * np.clip(1 - ((x - c) / r) ** 2, 0, 1) ** p


def paint_lav_strip(cv, rng):
    """Two bushes of a row from the side, the same at both ends: each a dome of spikes fanning from its middle,
    a notch where it meets the next."""
    w, h = LAV_STRIP[2] - LAV_STRIP[0], LAV_STRIP[3] - LAV_STRIP[1]
    sub = Canvas(w * SS, h * SS, SS, SS, wrap=True)
    peaks = (0.71, 0.66)

    def top(x, inset=0.0):
        i = np.floor(x / BUSH).astype(int) % 2
        d = x / BUSH - np.floor(x / BUSH) - 0.5  # -0.5 .. 0.5 across a bush
        pk = np.where(i == 0, peaks[0], peaks[1])
        return LAV_DIP - inset + (pk - LAV_DIP) * np.cos(math.pi * d) ** 0.7

    fan = lambda x: 1.05 * (x / BUSH - np.floor(x / BUSH) - 0.5)
    paint_lav(sub, rng, w, h, LAV_PXM, top, lambda x: top(x, 0.12), fan, 2600, 8000)
    _paste(cv, sub, LAV_STRIP)


def paint_lav_dome(cv, rng, rect, hgt):
    """A bush on its own, as the row is seen from its end: a dome to the ground, its spikes fanning out all round."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    sub = Canvas(w * SS, h * SS, SS, SS)
    c, r = w / DOME_PXM / 2, w / DOME_PXM / 2 - 0.045
    paint_lav(sub, rng, w, h, DOME_PXM, lambda x: _dome(x, c, r, hgt), lambda x: _dome(x, c, r - 0.1, hgt - 0.12),
              lambda x: 1.2 * np.clip((x - c) / r, -1, 1), 700, 2300, low=0.1)
    _paste(cv, sub, rect)


def paint_lav_tuft(cv, rng, rect):
    """The foot of a bush: a low mound of the grey-green leaves, the lowest spikes reaching out of it sideways."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    sub = Canvas(w * SS, h * SS, SS, SS)
    c, r = w / TUFT_PXM / 2, w / TUFT_PXM / 2 - 0.04
    paint_lav(sub, rng, w, h, TUFT_PXM, lambda x: _dome(x, c, r, 0.235), lambda x: _dome(x, c, r - 0.07, 0.15),
              lambda x: 1.3 * np.clip((x - c) / r, -1, 1), 900, 260, clump=0.02, leaf_top=0.2, head=(0.045, 0.07), low=0.1)
    _paste(cv, sub, rect)


def _vine_col(rng, shaded, young=0.0):
    dark, mid, light, sun = VINE_LEAF
    t = rng.random()
    c = _mix(dark, mid, t * 2) if t < 0.5 else _mix(mid, light, t * 2 - 1)
    if rng.random() < 0.06 + 0.5 * young:
        c = _mix(c, sun, 0.7)
    if rng.random() < 0.012:
        c = _mix(c, rgb(170, 150, 70), 0.5)  # one going yellow
    return c * (0.56 if shaded else 1.0) * rng.uniform(0.88, 1.1)


def vine_leaf(cv, rng, p, ang, ln, col, hbase):
    """A vine leaf from its stalk's end p: five lobes, the middle one along `ang` (0 = up), shallow between them."""
    for da, f in ((2.05, 0.62), (-2.05, 0.62), (1.02, 0.9), (-1.02, 0.9), (0.0, 1.0)):
        leaf2(cv, p, ang + da + rng.normal(0, 0.06), ln * f, ln * 0.78 * f ** 0.6, col * rng.uniform(0.95, 1.05), peak=0.8, pw=0.72,
              hamp=1.1, rough=0.55, shade=0.14, rib=0.28, veins=0.08, nv=4, hbase=hbase)


def grape_bunch(cv, rng, top, ln, light=1.0):
    """A bunch of black grapes hanging from `top`: broad at its shoulders, a point below; the bloom on the berries."""
    cv.capsule((top[0], top[1] - ln * 0.25), top, 1.0, 1.0, rgb(96, 84, 50), rgb(96, 84, 50), hamp=0.6, rough=0.7)
    n = int(ln * 0.9)
    for i in range(n):
        t = (i + rng.random()) / n
        hw = ln * 0.3 * (1 - t) ** 0.6 * min(1.0, (t + 0.06) * 7)
        q = (top[0] + rng.uniform(-1, 1) * hw, top[1] + t * ln)
        c = _mix(rgb(34, 28, 54), rgb(70, 58, 104), rng.random())
        if rng.random() < 0.15:
            c = rgb(104, 96, 142)
        dot(cv, q, ln * rng.uniform(0.075, 0.095), c * light, hamp=1.6, rough=0.45, hbase=1.5, shade=0.35)


def paint_vines(cv, rng, w, h, pxm, half, counts, nbunch, ncane):
    """A canopy of vine leaves on canvas `cv`, w by h pixels with its foot on the bottom edge: `half(m)` its half
    width in pixels at height m metres (None: the whole width, wrapping); canes behind, a shaded layer of leaves,
    bunches low down, then the leaves in the light, thinner at the foot so the grapes show; young shoots on top."""
    top = h / pxm
    k = pxm / PXM
    X = lambda m: (rng.uniform(0, w) if half is None else w * 0.5 + rng.uniform(-1, 1) * half(m))
    for _ in range(ncane):  # the year's canes, up through it
        x0 = X(0.1)
        x1 = x0 + rng.normal(0, 0.08) * pxm
        if half is not None:
            x1 = w * 0.5 + (x1 - w * 0.5) * 0.5
        y0, y1 = h - rng.uniform(0.14, 0.2) * pxm, h - rng.uniform(0.6, 0.94) * top * pxm
        xm = (x0 + x1) / 2 + rng.normal(0, 5)
        c0, c1 = rgb(112, 92, 50), rgb(124, 150, 72)
        pts = [np.array([x0, y0]), np.array([xm, (y0 + y1) / 2]), np.array([x1, y1])]
        cv.capsule(pts[0], pts[1], 1.9 * k, 1.5 * k, c0, _mix(c0, c1, 0.5), hamp=1.0, rough=0.6, hbase=0.2)
        cv.capsule(pts[1], pts[2], 1.5 * k, 1.0 * k, _mix(c0, c1, 0.5), c1, hamp=1.0, rough=0.6, hbase=0.2)

    def leaves(n, lo, full0, full1, hi, shaded, hbase, young=0.0, size=(21, 29)):
        for m in _profile(rng, lo * top, full0 * top, full1 * top, hi * top, n):
            ln = rng.uniform(*size) * k
            p = np.array([X(m), float(np.clip(h - m * pxm, ln + 5, h - ln - 5))])
            ang = math.pi + float(np.clip(rng.normal(0, 0.85), -2.2, 2.2))  # hanging: their points down and outward
            vine_leaf(cv, rng, p, ang, ln, _vine_col(rng, shaded, young), hbase)

    def bunches(n, light):
        for i in range(n):
            m = rng.uniform(0.16, 0.3)
            x = (i + rng.uniform(0.2, 0.8)) / n * w if half is None else w * 0.5 + rng.uniform(-0.6, 0.6) * half(m)
            grape_bunch(cv, rng, (x, h - m * pxm), rng.uniform(34, 44) * k, light)

    leaves(counts[0], 0.1, 0.2, 0.84, 0.95, True, 0.0)
    bunches(nbunch, 0.85)
    leaves(counts[1], 0.13, 0.3, 0.84, 0.96, False, 1.2)
    bunches(max(1, nbunch // 3), 1.0)
    leaves(counts[2], 0.24, 0.42, 0.86, 0.97, False, 2.4)
    leaves(counts[3], 0.8, 0.86, 0.93, 0.985, False, 3.0, young=1.0, size=(11, 17))  # the shoots' tips


def paint_vine_wall(cv, rng):
    w, h = VINE_WALL[2] - VINE_WALL[0], VINE_WALL[3] - VINE_WALL[1]
    sub = Canvas(w * SS, h * SS, SS, SS, wrap=True)
    paint_vines(sub, rng, w, h, PXM, None, (400, 300, 250, 90), 9, 30)
    _paste(cv, sub, VINE_WALL)


def paint_vine_end(cv, rng, rect):
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    sub = Canvas(w * SS, h * SS, SS, SS)
    top = h / END_PXM

    def half(m):
        f = m / top
        return (w * 0.5 - 24) * float(smoothstep(-0.25, 0.3, f) * (1 - 0.55 * smoothstep(0.62, 1.0, f)))
    paint_vines(sub, rng, w, h, END_PXM, half, (64, 50, 40, 12), 2, 5)
    _paste(cv, sub, rect)


def build_textures():
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    rng = np.random.default_rng(7311)
    paint_lav_strip(cv, rng)
    for rect, hgt in zip(LAV_DOMES, (0.71, 0.66)):
        paint_lav_dome(cv, rng, rect, hgt)
    for rect in LAV_TUFTS:
        paint_lav_tuft(cv, rng, rect)
    # (The vines are painted from where the generator stood after the lavender strip of this script's first
    # version, so redoing the lavender leaves the vines' cells as they were: Tuscany's vines are these too.)
    rng = np.random.default_rng(7301)
    rng.bit_generator.state = {"bit_generator": "PCG64", "has_uint32": 0, "uinteger": 0,
                               "state": {"state": 313938008050481524194008744986512175538, "inc": 270144010233136727081680042903076194187}}
    paint_vine_wall(cv, rng)
    for rect in VINE_ENDS:
        paint_vine_end(cv, rng, rect)
    # An old vine's bark: dark, in long shaggy strips. A split chestnut post, weathered grey. Galvanised wire.
    bu.paint_bark(cv, rng, VINE_BARK, rgb(34, 26, 20), rgb(74, 58, 44), rgb(112, 92, 70), 14.0, 0.25, 0.55, warm=rgb(92, 66, 44))
    bu.paint_bark(cv, rng, POST_WOOD, rgb(82, 72, 60), rgb(128, 116, 98), rgb(158, 148, 130), 20.0, 0, 0.4, warm=rgb(132, 110, 82))
    s = np.s_[WIRE[1] * SS:WIRE[3] * SS, WIRE[0] * SS:WIRE[2] * SS]
    cv.rgb[s], cv.a[s], cv.hgt[s], cv.rough[s] = rgb(132, 136, 138), 1.0, 0.0, 0.45
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def strip_uv(rect, x, m, top):
    """UV in a strip that repeats across the atlas: x in periods (0..1), m metres above its foot, `top` its height."""
    y = rect[3] - 1.0 - (rect[3] - rect[1] - 2.0) * m / top
    return ((rect[0] + (rect[2] - rect[0]) * x) / SIZE, y / SIZE)


def along(k, n, shift, period=PERIOD):
    """The strip's x (in periods) at each end of segment k of n along a 6.4 m model, begun `shift` segments in:
    whole segments of a period, so a quad never crosses the strip's end."""
    per = int(round(n * period / SEG))
    j = (k + shift) % per
    return j / per, (j + 1) / per


def ridge(mb, sect, uvs, nfn):
    """Quads between successive cross-sections: sect[k] = the points across at station k, uvs[k] = their UVs at
    the start and the end of the segments that meet there ((uv as segment k's end), (uv as segment k+1's start))."""
    for k in range(len(sect) - 1):
        a, b = sect[k], sect[k + 1]
        ua, ub = uvs[k][1], uvs[k + 1][0]
        for i in range(len(a) - 1):
            quad_out(mb, [a[i], a[i + 1], b[i + 1], b[i]], [ua[i], ua[i + 1], ub[i + 1], ub[i]], nfn)


def lav_stations(seed):
    """What varies along a row, at each notch between two bushes (LAV_NB + 1 of them, the last as the first, so a
    segment's end is the next one's beginning): how tall the bushes stand there, how far off the line."""
    rng = np.random.default_rng(seed)
    hs = rng.uniform(0.9, 1.06, LAV_NB + 1)
    zc = rng.normal(0, 0.025, LAV_NB + 1)
    hs[LAV_NB], zc[LAV_NB] = hs[0], zc[0]
    return hs, zc


def lav_normal(p):
    return unit(UP * 0.75 + unit(np.array([0.0, max(p[1] - 0.1, 0.0), p[2]]) + UP * 1e-3) * 0.6 + np.array([0.0, 0.0, 1e-3]))


def lav_x(k):
    return -SEG / 2 + BUSH * k


def lav_core(mb, hs, zc, nb, cap=None):
    """The dense inside of the row, opaque: a low ridge, narrow at the notches, painted with the strip's foot (leaves,
    then the flowers low on the bush). `cap`: where the row ends, the ridge runs down to the ground at this x."""
    n = 2 * LAV_NB
    st = []
    for k in range(2 * nb + 1):
        f = hs[k // 2] if k % 2 == 0 else (hs[k // 2] + hs[k // 2 + 1]) / 2
        z = zc[k // 2] if k % 2 == 0 else (zc[k // 2] + zc[k // 2 + 1]) / 2
        st.append((lav_x(k / 2), (0.46 if k % 2 else 0.35) * f, 0.35 if k % 2 else 0.27, z))
    if cap:
        x0 = st[-1][0]
        st[-1] = (x0, 0.42, 0.34, 0.0)
        st += [(x0 + (cap - x0) * 0.6, 0.3, 0.24, 0.0), (cap, 0.0, 0.02, 0.0)]
    for side, shift in ((-1, 0), (1, 2)):
        sect, uvs = [], []
        for k, (x, c, w, z) in enumerate(st):
            sect.append([np.array([x, 0.0, z + side * w]), np.array([x, c, z])])
            uvs.append(tuple([strip_uv(LAV_STRIP, u, m, LAV_H) for m in (0.12, 0.12 + (LAV_CORE - 0.12) * min(1.0, c / 0.35))]
                             for u in (along(k - 1, n, shift, 2 * BUSH)[1], along(k, n, shift, 2 * BUSH)[0])))
        ridge(mb, sect, uvs, lav_normal)


def lav_ribbon(mb, rng, hs, zc, nb, z0, lean, scale, shift, flip, tall=1.0):
    """A card of the strip along the row, a bush to a quad, standing from the ground at z0 off the line and leaning
    `lean` degrees away from it: the bushes' domes of spikes and the notches between them, cut out."""
    jit = rng.normal(0, 0.04, LAV_NB + 1)
    jit[LAV_NB] = jit[0]
    sect, uvs = [], []
    for k in range(nb + 1):
        a = math.radians(lean) + jit[k]
        d = np.array([0.0, math.cos(a), math.sin(a)])
        b = np.array([lav_x(k), 0.0, zc[k] + z0])
        sect.append([b, b + d * LAV_H * scale * (1 + (hs[k] - 1) * tall)])
        j = (shift - k) % 2 if flip else (k + shift) % 2
        ends = (((j + 1) % 2) / 2, (j + 1) / 2) if flip else (((j + 1) % 2 + 1) / 2, j / 2)  # (as the last bush's end, as this one's start)
        uvs.append(tuple([strip_uv(LAV_STRIP, u, m, LAV_H) for m in (0.0, LAV_H)] for u in ends))
    ridge(mb, sect, uvs, lav_normal)


def lav_card(mb, rect, base, across, up, flip=False):
    """A cut-out cell standing on `base` (the middle of its foot): `across` half its width, `up` its height."""
    f = (1, 0) if flip else (0, 1)
    pts = [base - across, base + across, base + across + up, base - across + up]
    quad_out(mb, pts, [cell_uv(rect, f[0], 0.0), cell_uv(rect, f[1], 0.0), cell_uv(rect, f[1], 1.0), cell_uv(rect, f[0], 1.0)], lav_normal)


DOME_W, DOME_H = 1.2, 0.8  # what a dome's cell shows, metres
TUFT_W, TUFT_H = 0.95, 0.26

# The cards of the strip along a row: (z0, lean, scale, shift, flip). One up the middle, a pair leaning out from under
# it, a pair lower and further out: the row's back is a fan of spikes, as a bush's stems are. And a low one down each
# flank, nearly upright (the strip squat: the spikes there point at you): the flowers come down to the leaves at the
# row's foot, and the core is behind them.
LAV_RIBBONS = ((0.0, 0, 1.0, 0, False), (0.05, 21, 0.96, 1, True), (-0.05, -21, 0.96, 1, False), (0.11, 38, 0.82, 0, True), (-0.11, -38, 0.82, 0, False),
               (0.31, 19, 0.7, 1, False), (-0.31, -19, 0.7, 0, True))


def build_lavender(seed, end=False):
    """6.4 m of row. `end`: the row's last segment, its last bush a dome on its own, down to the ground by x = 2.6."""
    rng = np.random.default_rng(seed)
    hs, zc = lav_stations(seed)
    nb = LAV_NB - 1 if end else LAV_NB
    mb = MeshBuilder()
    lav_core(mb, hs, zc, nb, 2.45 if end else None)
    for z0, lean, scale, shift, flip in LAV_RIBBONS:
        lav_ribbon(mb, rng, hs, zc, nb, z0, lean, scale, shift, flip, 0.4 if scale < 0.7 else 1.0)
    for i in range(LAV_NB):
        # (Every bush's numbers drawn whether it is built or not: the end segment's bushes are the whole one's.)
        draw = [(rng.normal(0, 0.04), rng.uniform(0.25, 0.6), rng.uniform(0.9, 1.04), rng.random() < 0.5) for _ in range(2)]
        tuft = [(rng.normal(0, 0.1), rng.uniform(0.33, 0.39), rng.normal(0, 0.14), rng.uniform(0.85, 1.0), rng.normal(0, 0.2)) for _ in range(2)]
        if i >= nb:
            continue
        cx, f, z = lav_x(i + 0.5), (hs[i] + hs[i + 1]) / 2, (zc[i] + zc[i + 1]) / 2
        # Across the row, two domes to a bush, crossed: the row's outline seen along it, and from any way between.
        for j, (dx, yaw, s, flip) in enumerate(draw):
            yaw = (0.78 + (yaw - 0.42) * 0.6) * (1 if j else -1)
            half = DOME_W / 2 * s * 0.9
            x = float(np.clip(cx + dx * 2, -SEG / 2 + 0.03 + half * abs(math.sin(yaw)), SEG / 2 - 0.03 - half * abs(math.sin(yaw))))
            lav_card(mb, LAV_DOMES[(i + j) % 2], np.array([x, 0.0, z]), np.array([math.sin(yaw), 0.0, math.cos(yaw)]) * half,
                     UP * DOME_H * s * f * 0.88, flip)
        # At its foot each side, a mound of leaves leaning out: the row's edge on the ground in scallops.
        for side, (dx, off, dl, s, yaw) in zip((-1, 1), tuft):
            a = math.radians(48) + dl
            half = TUFT_W / 2 * s
            x = float(np.clip(cx + dx, -SEG / 2 + 0.02 + half, SEG / 2 - 0.02 - half))
            lav_card(mb, LAV_TUFTS[(i + (side > 0)) % 2], np.array([x, 0.0, z + side * off]), np.array([math.cos(yaw * 0.3), 0.0, math.sin(yaw * 0.3)]) * half,
                     np.array([0.0, math.cos(a), side * math.sin(a)]) * TUFT_H * s, side > 0)
    if end:
        # The last bush, a dome on its own: a dome in the plane of each card along the row (so from the side it is
        # one more bush, and the row's last notch is before it), the outer ones smaller and further back, as its
        # foot is round; across it three more, each smaller and leaning further out over the row's end; and
        # mounds of leaves round its foot.
        c = lav_x(nb) - 0.1
        for z0, lean, scale, shift, flip in LAV_RIBBONS:
            a = math.radians(lean)
            wide, back = (0.74, 0.14) if scale < 0.75 else (0.9, 0.05) if scale < 0.9 else (0.96, 0.0)
            lav_card(mb, LAV_DOMES[shift], np.array([c - back, 0.0, z0 + (0.012 if z0 >= 0 else -0.012)]), np.array([DOME_W / 2 * wide, 0.0, 0.0]),
                     np.array([0.0, math.cos(a), math.sin(a)]) * DOME_H * scale * (1.0 if scale < 0.75 else 0.97), flip)
        for j, (dx, lean, scale) in enumerate(((-0.16, 0, 0.96), (0.1, 22, 0.86), (0.28, 22, 0.66))):
            yaw = (0.22 if j % 2 else -0.22) + rng.normal(0, 0.05)
            a = math.radians(lean)
            lav_card(mb, LAV_DOMES[j % 2], np.array([c + dx, 0.0, 0.0]), np.array([math.sin(yaw), 0.0, math.cos(yaw)]) * DOME_W / 2 * scale,
                     np.array([math.sin(a), math.cos(a), 0.0]) * DOME_H * scale, j == 1)
        for j, yaw in enumerate((0.0, 0.95, -0.95)):
            out = np.array([math.cos(yaw), 0.0, math.sin(yaw)])
            side = np.array([-math.sin(yaw), 0.0, math.cos(yaw)])
            lav_card(mb, LAV_TUFTS[j % 2], np.array([c, 0.0, 0.0]) + out * 0.4, side * TUFT_W / 2 * 0.8, (UP * math.cos(0.85) + out * math.sin(0.85)) * TUFT_H * 0.9, j == 1)
    return mb


def build_lavender_far(seed):
    """From 16 m: two cards of the strip crossed along the row, each from one side's foot to over the other's
    shoulder (so the row has its width from above and its ragged back from the side), and a dome aslant each bush."""
    rng = np.random.default_rng(seed + 1)
    hs, zc = lav_stations(seed)
    mb = MeshBuilder()
    for z0, lean, shift, flip in ((-0.4, 38, 0, False), (0.4, -38, 1, True)):
        lav_ribbon(mb, rng, hs, zc, LAV_NB, z0, lean, 1.08, shift, flip)
    for i in range(LAV_NB):
        yaw = rng.uniform(0.55, 0.9) * (1 if i % 2 else -1)
        s = rng.uniform(0.86, 0.94)
        lav_card(mb, LAV_DOMES[i % 2], np.array([lav_x(i + 0.5) + rng.normal(0, 0.06), 0.0, (zc[i] + zc[i + 1]) / 2]),
                 np.array([math.sin(yaw), 0.0, math.cos(yaw)]) * DOME_W / 2 * s, UP * DOME_H * s * (hs[i] + hs[i + 1]) / 2, rng.random() < 0.5)
    return mb


VINE_N = 6  # vines to a segment
VINE_FOOT, VINE_TOP = 0.58, 1.68  # the wall of leaves, metres above the ground


def vine_normal(p):
    return unit(UP * 0.6 + np.array([0.0, 0.0, float(np.clip(p[2] / 0.2, -1, 1))]) * 0.8)


def build_vines(seed):
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    # The trunks: gnarled, leaning this way and that, each up to the cordon; and the cordon along the wire.
    heads = []
    for i in range(VINE_N):
        x = -SEG / 2 + SEG * (i + 0.5) / VINE_N + rng.normal(0, 0.05)
        z = rng.normal(0, 0.025)
        hy = rng.uniform(0.7, 0.78)
        head = np.array([x + rng.normal(0, 0.05), hy, rng.normal(0, 0.02)])
        foot = np.array([x, 0.0, z])
        pts = [foot]
        for f in (0.36, 0.72):
            pts.append(foot + (head - foot) * f + np.array([rng.normal(0, 0.035), 0.0, rng.normal(0, 0.03)]))
        pts.append(head)
        r = rng.uniform(0.9, 1.15)
        bu.tube(mb, pts, [0.06 * r, 0.04 * r, 0.036 * r, 0.03 * r], 4, VINE_BARK, 0.55, twist=rng.uniform(-2, 2), ground=True)
        heads.append(head)
    end = np.array([SEG / 2, 0.75, 0.0])
    near = np.array([0.2, 0, 0])
    cordon = [end - np.array([SEG, 0, 0]), end - np.array([SEG, 0, 0]) + near] + [h + np.array([0, 0.012, 0]) for h in heads] + [end - near, end]
    bu.tube(mb, cordon, [0.022] * (VINE_N + 4), 3, VINE_BARK, 0.6)
    # The post, and two wires: one under the cordon, one near the top of the leaves.
    pr = 0.05
    bu.tube(mb, [np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.74, 0.0])], [pr, pr * 0.92], 4, POST_WOOD, 1.8, ground=True)
    cap = [np.array([pr * 0.92 * math.cos(a), 1.74, pr * 0.92 * math.sin(a)]) for a in (0, math.pi / 2, math.pi, 1.5 * math.pi)]
    quad_out(mb, cap, [cell_uv(POST_WOOD, fx, fy, 3.0) for fx, fy in ((0, 0.9), (1, 0.9), (1, 0.95), (0, 0.95))], lambda p: UP)
    wuv = [cell_uv(WIRE, fx, fy, 5.0) for fx, fy in ((0, 0), (1, 0), (1, 1), (0, 1))]
    for y in (0.6, 1.6):
        for dy, dz in ((0.007, 0.0), (0.0, 0.007)):
            d = np.array([0.0, dy, dz])
            pts = [np.array([-SEG / 2, y, 0.0]) - d, np.array([SEG / 2, y, 0.0]) - d, np.array([SEG / 2, y, 0.0]) + d, np.array([-SEG / 2, y, 0.0]) + d]
            quad_out(mb, pts, wuv, lambda p: unit(UP + np.array([0.0, 0.0, 0.4])))
    # The leaves: a wall each side, leaning in at the top, and one down the middle.
    n = VINE_N
    H = VINE_TOP - VINE_FOOT
    for side, shift in ((-1, 0), (1, 1), (0, 2)):
        jit = rng.normal(0, 0.035, (n + 1, 3))
        jit[n] = jit[0]
        sect, uvs = [], []
        for k in range(n + 1):
            x = -SEG / 2 + SEG * k / n
            if side:
                zs = [side * (0.2 + jit[k, 0]), side * (0.29 + jit[k, 1]), side * (0.1 + abs(jit[k, 2]))]
                ys = [VINE_FOOT, VINE_FOOT + 0.6 * H, VINE_TOP]
            else:
                zs, ys = [jit[k, 0], jit[k, 2]], [VINE_FOOT, VINE_TOP]
            sect.append([np.array([x, y, z]) for y, z in zip(ys, zs)])
            uvs.append(tuple([strip_uv(VINE_WALL, u, y - VINE_FOOT, H) for y in ys] for u in (along(k - 1, n, shift)[1], along(k, n, shift)[0])))
        ridge(mb, sect, uvs, vine_normal)
    # And cards across the row, two to a vine, turned a little this way and that.
    nc = 2 * VINE_N
    for k in range(nc):
        x = -SEG / 2 + SEG * (k + 0.5) / nc + rng.normal(0, 0.04)
        yaw = rng.uniform(0.2, 0.55) * (1 if k % 2 else -1)
        rect = VINE_ENDS[k % 2]
        half, hgt = 0.35 * rng.uniform(0.9, 1.0), 1.15 * rng.uniform(0.94, 1.0)
        side = np.array([math.sin(yaw), 0.0, math.cos(yaw)]) * half
        base = np.array([x, VINE_FOOT - 0.02, 0.0])
        f = (0, 1) if rng.random() < 0.5 else (1, 0)
        pts = [base - side, base + side, base + side + UP * hgt, base - side + UP * hgt]
        uv = [cell_uv(rect, f[0], 0.0), cell_uv(rect, f[1], 0.0), cell_uv(rect, f[1], 1.0), cell_uv(rect, f[0], 1.0)]
        quad_out(mb, pts, uv, vine_normal)
    return mb


PLANTS = {
    # name: (atlas, builder, triangle limit)
    "lavender": (ATLAS, lambda: build_lavender(5101), 200),
    "lavender_far": (ATLAS, lambda: build_lavender_far(5101), 40),
    "lavender_end": (ATLAS, lambda: build_lavender(5101, end=True), 200),
    "vines": (ATLAS, lambda: build_vines(5201), 366),
}
ATLASES = {ATLAS: build_textures}
# Their sizes (x, y, z), metres: (least, most).
SIZES = {"lavender": ((6.4, 0.68, 0.95), (6.4, 0.88, 1.35)), "lavender_far": ((6.4, 0.68, 0.85), (6.4, 0.88, 1.25)),
         "lavender_end": ((5.6, 0.68, 0.95), (5.95, 0.88, 1.45)), "vines": ((6.4, 1.66, 0.6), (6.4, 1.78, 0.8))}
# model prefix: the cells of its leaves, for colours()
LEAVES = {"lavender": [LAV_STRIP] + LAV_DOMES + LAV_TUFTS, "vines": [VINE_WALL] + VINE_ENDS}


def _cell_mean(rects):
    """The mean colour (sRGB, averaged in linear light) of the opaque texels of `rects`, and their cover."""
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64) / 255
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
    px = np.concatenate([lin[r[1]:r[3], r[0]:r[2]][mask[r[1]:r[3], r[0]:r[2]]] for r in rects])
    m = px.mean(0)
    s = np.where(m <= 0.0031308, m * 12.92, 1.055 * m ** (1 / 2.4) - 0.055)
    return [int(round(v * 255)) for v in s], float(np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in rects]))


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:  # a segment of row: 6.4 m, ends at x = +-3.2 that meet the next one's
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"])
        idx = bu.accessor(j, b, pr["indices"]).ravel()
        tris = len(idx) // 3
        size = pos.max(0) - pos.min(0)
        lo, hi = SIZES[name]
        bad = []
        if (size < np.array(lo) - 1e-3).any() or (size > np.array(hi) + 1e-3).any():
            bad.append("size %s, not within %s..%s" % (size.round(4).tolist(), list(lo), list(hi)))
        if abs(pos[:, 2].max() + pos[:, 2].min()) > 0.2:
            bad.append("not on the row's line")
        # Whatever reaches an end reaches the other at the same height and place across (and nothing stops short).
        ends = [pos[np.abs(pos[:, 0] - s * SEG / 2) < 1e-4][:, 1:] for s in (-1, 1)]
        gap = max(np.abs(a[:, None] - b[None]).max(-1).min(1).max() for a, b in (ends, ends[::-1])) if all(len(e) >= 4 for e in ends) else 1.0
        if name.endswith("_end"):
            # A row's last segment: its beginning is a whole segment's, and it is down to the ground short of its end.
            nj, nb_ = bu.load_glb(os.path.join(MODEL_DIR, name[:-4] + ".glb"))
            npos = bu.accessor(nj, nb_, nj["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
            whole = npos[np.abs(npos[:, 0] + SEG / 2) < 1e-4][:, 1:]
            gap = max(np.abs(a[:, None] - b[None]).max(-1).min(1).max() for a, b in ((ends[0], whole), (whole, ends[0]))) if len(ends[0]) >= 4 else 1.0
            if gap > 1e-4:
                bad.append("its beginning is not the whole segment's")
            if not 2.4 <= pos[:, 0].max() <= 2.7:
                bad.append("it ends at x = %.2f, not about 2.6" % pos[:, 0].max())
        elif gap > 0.015:
            bad.append("the ends do not meet (%d and %d points)" % (len(ends[0]), len(ends[1])))
        if tris * 3 > (120 if name.endswith("_far") else 900) and name.startswith("lavender"):
            bad.append("%d vertices as the game draws it: there are thousands of these" % (tris * 3))
        if name.endswith("_far"):
            nj, _ = bu.load_glb(os.path.join(MODEL_DIR, name[:-4] + ".glb"))
            nt = nj["accessors"][nj["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
        print("%-14s %3d triangles %4d vertices (%4d as the game draws it)  size %s%s" % (
            name, tris, len(pos), tris * 3, size.round(2).tolist(), "".join("   FAIL: " + s for s in bad)))
        ok = ok and not bad
    # The lavender is violet, not blue nor purple, over grey-green; the vines green.
    (r, g, b_), _ = _cell_mean([(LAV_STRIP[0], LAV_STRIP[1] + 60, LAV_STRIP[2], LAV_STRIP[1] + 200)])
    if not (b_ > r > g and b_ - g > 30 and r * 100 >= b_ * 64):
        print("   FAIL: the lavender's flowers are %d, %d, %d: not violet" % (r, g, b_))
        ok = False
    (r, g, b_), _ = _cell_mean([VINE_WALL])
    if not (g > r > b_):
        print("   FAIL: the vines' leaves are %d, %d, %d: not green" % (r, g, b_))
        ok = False
    return ok


def colours():
    """The mean colour of each model's own cells, for core/meshes.cpp's leafColour."""
    for name, rects in LEAVES.items():
        c, cover = _cell_mean(rects)
        print('{"%s", 0x%02x%02x%02x},   // cut-out cover %.0f%%' % (name, *c, 100 * cover))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
SOIL = (0.44, 0.35, 0.21, 1)  # pale stony soil (the vines' previews)
bm.GROUND[ATLAS] = SOIL


def _scene(names_at, res, lo, hi, az, el, out, lens=50, fill=0.8, samples=40):
    """Render models set down at (name, x, y) (Blender axes: the row along X, Y across)."""
    import bpy
    bp.reset_scene()
    for name, x, y in names_at:
        bu.load_model(name, x=x, y=y)
    sc = bm.ground(bu.stage(res, samples=samples), ATLAS)
    bu.aim(sc, lo, hi, az, el, lens=lens, fill=fill)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


EARTH = (0.584, 0.456, 0.254, 1)  # c9b48a: the bare earth between the rows of a lavender field


def render_one(name):
    h = 1.8 if name == "vines" else 0.8
    bm.GROUND[ATLAS] = SOIL if name == "vines" else EARTH
    try:
        _scene([(name, 0, 0)], (1100, 520), [-3.2, -0.5, 0], [3.2, 0.5, h], -62, 14 if h < 1 else 8, os.path.join(PREV, name + ".png"), fill=0.62)
    finally:
        bm.GROUND[ATLAS] = SOIL


SUN = (-0.439, -0.627, 0.643)  # towards bu.stage()'s sun


def _as_game(mat, atlas, _plain=bu.plant_material):
    """The atlas's material lit as the game lights a plant: by the model's own normals, the same on both faces of a
    card (world_ps.hlsl), which a Cycles BSDF will not do: it turns the normal round on a card's back, and the cards
    of a row, whose normals all look up and out, come out half of them black. So: the colour times (sky + sun by
    N.L) as an emission; the plants cast shadows on the ground but none on each other."""
    _plain(mat, atlas)
    nt = mat.node_tree
    cut = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0].inputs["Surface"].links[0].from_node
    alb = [n for n in nt.nodes if n.type == "TEX_IMAGE" and "albedo" in n.image.name][0]

    def node(kind, op=None, **vals):
        n = nt.nodes.new(kind)
        if op:
            n.operation = op
        for k, v in vals.items():
            n.inputs[int(k[1:])].default_value = v
        return n
    geo = node("ShaderNodeNewGeometry")
    sign = node("ShaderNodeMath", "MULTIPLY_ADD", i1=-2.0, i2=1.0)  # (Cycles has turned a back face's normal: turn it back)
    nrm, ndl = node("ShaderNodeVectorMath", "SCALE"), node("ShaderNodeVectorMath", "DOT_PRODUCT", i1=SUN)
    lit, light = node("ShaderNodeMath", "MAXIMUM", i1=0.0), node("ShaderNodeMath", "MULTIPLY_ADD", i1=1.0, i2=0.35)
    col, em = node("ShaderNodeVectorMath", "SCALE"), node("ShaderNodeEmission")
    for a, b in ((geo.outputs["Backfacing"], sign.inputs[0]), (geo.outputs["Normal"], nrm.inputs[0]), (sign.outputs[0], nrm.inputs["Scale"]),
                 (nrm.outputs[0], ndl.inputs[0]), (ndl.outputs["Value"], lit.inputs[0]), (lit.outputs[0], light.inputs[0]),
                 (alb.outputs["Color"], col.inputs[0]), (light.outputs[0], col.inputs["Scale"]), (col.outputs[0], em.inputs["Color"]),
                 (em.outputs[0], cut.inputs[2])):
        nt.links.new(a, b)


def render_field(out, eye, look, road_y, lens=28, as_game=True, res=(1000, 560), samples=32):
    """A lavender field as the game plants it, from a rider's eye: rows 1.75 m apart on bare earth, 64 m long (along
    X, from y = 0 back to 70 m), each ending in a last bush; whole bushes within 16 m of the road (the line y =
    road_y), the far twin beyond. Camera at `eye`, looking at `look` (Blender axes: Z up). `as_game`: lit as the
    game lights them (see _as_game); otherwise path-traced like the other previews, cards' backs dark."""
    import bpy
    from mathutils import Vector
    bp.reset_scene()
    saved = bu.plant_material
    bu.plant_material = _as_game if as_game else saved
    try:
        _render_field(out, eye, look, road_y, lens, res, samples)
    finally:
        bu.plant_material = saved


def _render_field(out, eye, look, road_y, lens, res, samples):
    import bpy
    from mathutils import Vector
    protos = {}

    def put(name, x, y, rot=0.0):
        if name not in protos:
            protos[name] = bu.load_model(name)[0]
            ob = protos[name]
        else:
            ob = protos[name].copy()  # (the same mesh: one import a model)
            bpy.context.scene.collection.objects.link(ob)
        ob.location, ob.rotation_mode = (x, y, 0.0), "XYZ"
        ob.rotation_euler.z = rot

    for r in range(41):
        y = 1.75 * r
        near = abs(y - road_y) <= 16
        for k in range(10):
            x = -28.8 + SEG * k
            if near and k in (0, 9):
                put("lavender_end", x, y, math.pi if k == 0 else 0.0)
            else:
                put("lavender" if near else "lavender_far", x, y)
    sc = bu.stage(res, samples=samples)
    bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = EARTH
    cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam"))
    cam.data.lens, cam.data.clip_end = lens, 2000
    cam.location = Vector(eye)
    cam.rotation_euler = (Vector(look) - cam.location).to_track_quat("-Z", "Y").to_euler()
    sc.collection.objects.link(cam)
    sc.camera = cam
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


# The lavender from a rider's eye (1.6 m): 3 m, 15 m and 50 m from the field's nearest row (the further two through
# a longer lens, as much of the screen as they fill is all that changes), and where the rows end.
FIELD_VIEWS = (("3m", (-12.0, -3.0, 1.6), (-3.0, 3.5, 0.2), -3.0, 28), ("15m", (-18.0, -15.0, 1.6), (-8.0, 3.0, 0.3), -15.0, 70),
               ("50m", (-30.0, -50.0, 1.6), (-10.0, 6.0, 0.3), -50.0, 200), ("end", (-34.5, 2.6, 1.6), (-27.0, 6.0, 0.3), 2.6, 28))


def render_lineup(out):
    """The lavender: a segment and a row's last one from the side (the join is at a third of the way across), and
    the far twin; the field from 3 m, 15 m and 50 m and at the rows' ends, lit as the game lights it; the 3 m and
    rows' ends again path-traced. The vines: three segments from the side and along the row, and a field of them,
    rows 3.2 m apart."""
    from PIL import Image
    shots = []
    for names in (("lavender", "lavender_end"), ("lavender_far",) * 2):
        p = "/tmp/provence_%s_side.png" % names[1]
        bm.GROUND[ATLAS] = EARTH
        try:
            _scene([(n, x, 0) for n, x in zip(names, (-SEG, 0))], (2000, 380), [-4.9, -0.5, 0], [4.9, 0.5, 0.8], -90, 9, p, lens=85, fill=1.0)
        finally:
            bm.GROUND[ATLAS] = SOIL
        shots.append(p)
    views = {}
    for tag, eye, look, road, lens in FIELD_VIEWS:
        for as_game in (True, False):
            if as_game or tag in ("3m", "end"):
                views[tag, as_game] = "/tmp/provence_lavender_%s%s.png" % (tag, "" if as_game else "_traced")
                render_field(views[tag, as_game], eye, look, road, lens, as_game)
    shots += [(views["3m", True], views["15m", True]), (views["50m", True], views["end", True]), (views["3m", False], views["end", False])]
    name, h, gap = "vines", 1.8, 3.2
    three = [(name, x, 0) for x in (-SEG, 0, SEG)]
    p = "/tmp/provence_%s_side.png" % name
    _scene(three, (2000, 520), [-9.6, -0.5, 0], [9.6, 0.5, h], -90, 9, p, lens=85, fill=0.5)
    shots.append(p)
    p = "/tmp/provence_%s_along.png" % name
    _scene(three, (1000, 620), [-9.6, -0.6, 0], [9.6, 0.6, h], -168, 9, p, lens=50, fill=0.52)
    q = "/tmp/provence_%s_field.png" % name
    field = [(name, x, r * gap) for r in range(-3, 4) for x in (-SEG, 0, SEG)]
    _scene(field, (1000, 620), [-9.6, -3 * gap, 0], [9.6, 3 * gap, h], -150, 11, q, lens=35, fill=0.42)
    shots.append((p, q))
    rows = []
    for s in shots:
        if isinstance(s, tuple):
            a, b = (Image.open(x).convert("RGB") for x in s)
            im = Image.new("RGB", (2000, a.height))
            im.paste(a, (0, 0))
            im.paste(b, (1000, 0))
            rows.append(im)
        else:
            rows.append(Image.open(s).convert("RGB"))
    im = Image.new("RGB", (2000, sum(r.height for r in rows)))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    im.save(out)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    names = [a for a in args if a in PLANTS]
    what = {a for a in args if a not in PLANTS and a not in ("lineup", "field")}
    what = what or ({"previews"} if "lineup" in args else set() if "field" in args else {"textures", "models", "check", "previews"})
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
    if "field" in args:
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        try:
            for tag, eye, look, road, lens in FIELD_VIEWS:
                render_field("/tmp/provence_lavender_%s.png" % tag, eye, look, road, lens)
        finally:
            bu.PLANTS = saved
    if "previews" in what:
        saved = bu.PLANTS
        bu.PLANTS = PLANTS
        try:
            for name in PLANTS:
                if sel(name) and "lineup" not in args:
                    render_one(name)
            if not names:
                render_lineup(os.path.join(PREV, "provence_lineup.png"))
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
