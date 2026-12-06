# build_provence.py - the planted rows of Provence and Tuscany, textured: lavender (lavandin, Lavandula x
# intermedia, as on the Valensole plateau in July: each bush a round hummock of narrow grey-green leaves
# under a dense haze of upright flower spikes on thin stems, blue-violet; the bushes touch along the row,
# so a row is one undulating ridge) and vines (Vitis vinifera trained on a trellis: gnarled dark trunks to
# a cordon at knee height, the year's shoots tied up between wires into a leafy hedge from 0.6 to 1.7 m,
# palmate leaves, bunches of dark grapes low in it; a wooden post).
#
# Both are 6.4 m SEGMENTS of a row, along +X, centred on the origin; the game lays one every 6.4 m (the
# rows of core/scenery.cpp), so each end joins the next segment: the lavender's hummocks are five to a
# segment with a valley at each end, the same at both; its textures repeat every 3.2 m; the vines' walls
# of leaves, cordon and wires run through, the trunks and the post stand clear of the ends.
#
# There are thousands of segments by the road, so they are light: the lavender is a low shell of the
# row's shape (opaque, painted with the flowers seen from the side), with cards of the flower spikes
# standing a hand clear of it along its crest and shoulders; its far twin
# (lavender_far, from 16 m) a ridge of two slopes and the crest's card. The vines are bark tubes (trunks,
# cordon), a post, two wires, and cards of leaves: a wall each side, one down the middle, and cards across.
# All share one atlas, "provence".
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_provence.py              # textures + models + check + previews
#     python3 -I tools/plants/build_provence.py textures     # only the atlas
#     python3 -I tools/plants/build_provence.py models       # only the .glb files (needs the atlas)
#     python3 -I tools/plants/build_provence.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_provence.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_provence.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_provence.py models previews vines     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{lavender,lavender_far,vines}.glb
#     game/assets/plants/textures/provence_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/{lavender,lavender_far,vines}.png, provence_lineup.png (three segments of
#     each end to end, and a field of each: the rows as the game plants them)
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
LAV_STRIP = (0, 0, 1024, 384)  # 3.2 m of a lavender row from the side, 1.2 m high, repeating across: leaves at its
#                                foot, flowers over them (opaque to LAV_SOLID m), the spikes' tips against the sky above
VINE_WALL = (0, 384, 1024, 736)  # 3.2 m of the vines' wall of leaves from the side, 1.1 m high, repeating across
VINE_ENDS = [(608, 736, 784, 1024), (784, 736, 960, 1024)]  # the canopy seen along the row: 0.7 m by 1.15 m
VINE_BARK = (960, 736, 1008, 1024)  # opaque, round a trunk
POST_WOOD = (1008, 736, 1024, 1000)  # opaque, a weathered post
WIRE = (1008, 1000, 1024, 1024)  # opaque, galvanised
LAV_SOLID = 0.66  # the lavender strip has no holes below this height (m)
LAV_TOP = 1.0  # and nothing above this
LAV_FIN = 0.75  # the cards of spikes that stand out of the shell show the strip from here up
END_PXM = 250.0

LAV_LEAF = (rgb(100, 117, 90), rgb(138, 154, 120), rgb(166, 178, 146))  # 8a9a78 between its shade and its light
LAV_FLOWER = (rgb(122, 111, 176), rgb(142, 124, 192))  # 7a6fb0 .. 8e7cc0
VINE_LEAF = (rgb(52, 80, 34), rgb(95, 138, 58), rgb(128, 160, 70), rgb(160, 172, 78))


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def _flower_col(rng, light, hue=0.0):
    """A lavender spike's colour: between the two violets, a few paler in the sun or pinker; `light` 0..1."""
    c = _mix(LAV_FLOWER[0], LAV_FLOWER[1], rng.random())
    k = rng.random()
    if k < 0.08:
        c = _mix(c, rgb(176, 160, 214), 0.6)  # catching the sun
    elif k < 0.16:
        c = _mix(c, rgb(150, 112, 178), 0.5)  # a pinker one
    c = c * np.array([1 + 0.05 * hue, 1.0, 1 - 0.04 * hue], np.float32)
    return c * (0.56 + 0.5 * light) * rng.uniform(0.93, 1.07)


def lav_spike(cv, rng, tip, ang, ln, light, stem, ymax, hue=0.0, scale=1.0):
    """A flower spike ending at `tip`, pointing along `ang` (0 = up): whorls of flowers down `ln` pixels of it,
    then `stem` pixels of bare thin stalk (not below image row ymax)."""
    d = _dir(ang)
    base = np.array(tip, float) - d * ln
    foot = base - _dir(ang + rng.normal(0, 0.1)) * stem
    if foot[1] > ymax:
        foot = base + (foot - base) * max(0.0, (ymax - base[1]) / (foot[1] - base[1]))
    sc = _mix(rgb(84, 86, 92), rgb(128, 142, 108), light) * (0.55 + 0.4 * light)  # (in the shade of the flowers, greyer)
    cv.capsule(foot, base, 0.62 * scale, 0.55 * scale, sc * 0.9, sc, hamp=0.6, rough=0.7, shade=0.15, hbase=0.2 + light)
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


def paint_lav_strip(cv, rng):
    """The row from the side, 3.2 m of it, the same at both ends: the bushes' leaves below, the haze of spikes over
    them, opaque to LAV_SOLID; above, the spikes that stand clear, thinning to LAV_TOP."""
    w, h = LAV_STRIP[2] - LAV_STRIP[0], LAV_STRIP[3] - LAV_STRIP[1]
    sub = Canvas(w * SS, h * SS, SS, SS, wrap=True)
    Y = lambda m: h - m * PXM
    # The shade inside the bush: opaque to LAV_SOLID, breaking up over the next hand's breadth.
    yy = (h - (np.arange(h * SS) + 0.5) / SS)[:, None] / PXM  # each row's height, m
    noise = fbm(rng, h * SS, w * SS, 1.6, 6)
    edge = LAV_SOLID + 0.035 + 0.035 * noise
    a = np.clip((edge - yy) * PXM * 0.5 + 0.5, 0, 1).astype(np.float32)
    a[: int(8 * SS)] = 0
    t = np.clip(yy / 0.5, 0, 1)[..., None]
    base = (rgb(58, 66, 50) * (1 - t) + rgb(72, 66, 104) * t) * (1 + 0.1 * fbm(rng, h * SS, w * SS, 2.0, 3))[..., None]
    sub.rgb[:], sub.a[:], sub.rough[:] = base * a[..., None], a, 0.8 * a
    # Patches along the row: a bush a little bluer or pinker, lighter or darker than the next.
    ph = rng.uniform(0, 2 * math.pi, 4)
    hue = lambda x: math.sin(2 * math.pi * x / w * 2 + ph[0]) * 0.7 + math.sin(2 * math.pi * x / w * 5 + ph[1]) * 0.5
    lum = lambda x: 1 + 0.07 * math.sin(2 * math.pi * x / w * 3 + ph[2]) + 0.05 * math.sin(2 * math.pi * x / w * 7 + ph[3])
    for m in _profile(rng, 0.02, 0.03, 0.12, 0.34, 2600):  # the leaves
        ln = rng.uniform(11, 20)
        y = min(Y(m), h - 5)
        lav_leaf(sub, rng, (rng.uniform(0, w), y), float(np.clip(rng.normal(0, 0.6), -1.3, 1.3)), min(ln, y - 5), rng.uniform(0.2, 1.0) * (0.55 + m))
    jobs = []
    for m in _profile(rng, 0.1, 0.3, LAV_SOLID - 0.02, LAV_TOP, 11000):  # the spikes, by the height of their tips
        jobs.append((rng.random(), m))
    for depth, m in sorted(jobs):
        x = rng.uniform(0, w)
        clear = smoothstep(LAV_SOLID - 0.1, LAV_SOLID + 0.1, m)  # those against the sky are all in the light
        light = min(1.0, (0.25 + 0.75 * depth) * (0.7 + 0.35 * min(1.0, m / 0.7)) * lum(x) + 0.25 * clear)
        ln = rng.uniform(17, 26)
        tip = (x, max(Y(m), 6.0))
        lav_spike(sub, rng, tip, float(np.clip(rng.normal(0, 0.2), -0.55, 0.55)), ln, light, rng.uniform(25, 60), h - 5, hue(x))
    _paste(cv, sub, LAV_STRIP)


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
    rng = np.random.default_rng(7301)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_lav_strip(cv, rng)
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


def along(k, n, shift):
    """The strip's x (in periods) at each end of segment k of n along a 6.4 m model, begun `shift` segments in:
    whole segments of a period, so a quad never crosses the strip's end."""
    per = int(round(n * PERIOD / SEG))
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


LAV_NB = 5  # bushes to a segment


def lav_stations(seed):
    """The row's shape at each valley and bush (x, crest, half width, sideways): the same at both ends."""
    rng = np.random.default_rng(seed)
    n = 2 * LAV_NB
    st = []
    for k in range(n + 1):
        peak = k % 2 == 1
        c = rng.uniform(0.52, 0.58) if peak else rng.uniform(0.36, 0.4)
        w = rng.uniform(0.44, 0.48) if peak else rng.uniform(0.31, 0.34)
        st.append([-SEG / 2 + SEG * k / n, c, w, rng.normal(0, 0.02)])
    st[n][1:] = st[0][1:] = [0.38, 0.325, 0.0]
    return st


def lav_normal(p):
    return unit(UP * 0.75 + unit(np.array([0.0, max(p[1] - 0.1, 0.0), p[2]]) + UP * 1e-3) * 0.6)


def build_lavender(seed):
    rng = np.random.default_rng(seed)
    st = lav_stations(seed)
    n = len(st) - 1
    mb = MeshBuilder()
    # The shell, a round back: ground, hip, shoulder, crest; the strip's foot to LAV_SOLID up each side.
    for side, shift in ((-1, 0), (1, 2)):
        sect, uvs = [], []
        for k, (x, c, w, zc) in enumerate(st):
            pts = [np.array([x, y * c, zc + side * z * w]) for z, y in ((0.9, 0.0), (1.0, 0.38), (0.62, 0.82), (0.0, 1.0))]
            arc = np.cumsum([0.0] + [float(np.linalg.norm(q - p)) for p, q in zip(pts, pts[1:])])
            ms = [0.03 + (LAV_SOLID - 0.05) * t / arc[-1] for t in arc]
            uvs.append(tuple([strip_uv(LAV_STRIP, u, m, 1.2) for m in ms] for u in (along(k - 1, n, shift)[1], along(k, n, shift)[0])))
            sect.append(pts)
        ridge(mb, sect, uvs, lav_normal)
    # The spikes that stand clear of it, a hand high: a card along the crest and one out of each shoulder.
    for side, fc, fw, lean, shift in ((0.0, 1.0, 0.0, 0, 1), (1, 0.82, 0.62, 40, 3), (-1, 0.82, 0.62, 40, 4)):
        jit = rng.normal(0, 0.08, n + 1)
        jit[n] = jit[0]
        sect, uvs = [], []
        for k, (x, c, w, zc) in enumerate(st):
            a = math.radians(lean) * side + jit[k]
            d = np.array([0.0, math.cos(a), math.sin(a)])
            b = np.array([x, fc * c, side * fw * 0.5 * (w + 0.4)])  # (straighter than the shell: a card that zigzags is lit in stripes)
            sect.append([b - d * 0.03, b + d * (LAV_TOP - LAV_FIN - 0.03)])
            uvs.append(tuple([strip_uv(LAV_STRIP, u, m, 1.2) for m in (LAV_FIN, LAV_TOP)] for u in (along(k - 1, n, shift)[1], along(k, n, shift)[0])))
        nrm = unit(UP * 0.55 + np.array([0.0, 0.0, side * 0.85 if side else 0.3]))  # (every quad of a card wound the same way)
        ridge(mb, sect, uvs, lambda p, nrm=nrm: nrm)
    return mb


def build_lavender_far(seed):
    """From 16 m: the row as a ridge of two slopes, and the crest's card over it, rising and falling with the bushes."""
    st = lav_stations(seed)
    n = len(st) - 1
    mb = MeshBuilder()
    for side in (-1, 1):
        for j in range(2):
            xa, xb = -SEG / 2 + PERIOD * j, -SEG / 2 + PERIOD * (j + 1)
            ua, ub = (0.0, 1.0) if side < 0 else (1.0, 0.0)  # (the other slope the other way round, so the two differ)
            pts = [np.array([xa, 0.0, side * 0.47]), np.array([xb, 0.0, side * 0.47]), np.array([xb, 0.52, side * 0.06]), np.array([xa, 0.52, side * 0.06])]
            uv = [strip_uv(LAV_STRIP, ua, 0.03, 1.2), strip_uv(LAV_STRIP, ub, 0.03, 1.2), strip_uv(LAV_STRIP, ub, LAV_SOLID - 0.02, 1.2),
                  strip_uv(LAV_STRIP, ua, LAV_SOLID - 0.02, 1.2)]
            quad_out(mb, pts, uv, lav_normal)
    sect, uvs = [], []
    for k, (x, c, w, zc) in enumerate(st):
        sect.append([np.array([x, c - 0.03, 0.0]), np.array([x, c + LAV_TOP - LAV_FIN - 0.03, 0.0])])
        uvs.append(tuple([strip_uv(LAV_STRIP, u, m, 1.2) for m in (LAV_FIN, LAV_TOP)] for u in (along(k - 1, n, 1)[1], along(k, n, 1)[0])))
    ridge(mb, sect, uvs, lambda p: unit(UP + np.array([0.0, 0.0, 0.05])))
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
    "lavender": (ATLAS, lambda: build_lavender(5101), 180),
    "lavender_far": (ATLAS, lambda: build_lavender_far(5101), 28),
    "vines": (ATLAS, lambda: build_vines(5201), 366),
}
ATLASES = {ATLAS: build_textures}
# Their sizes (x, y, z), metres: (least, most).
SIZES = {"lavender": ((6.4, 0.68, 0.95), (6.4, 0.86, 1.15)), "lavender_far": ((6.4, 0.68, 0.85), (6.4, 0.86, 1.0)),
         "vines": ((6.4, 1.66, 0.6), (6.4, 1.78, 0.8))}
# model prefix: the cells of its leaves, for colours()
LEAVES = {"lavender": [LAV_STRIP], "vines": [VINE_WALL] + VINE_ENDS}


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
        if gap > 0.015:
            bad.append("the ends do not meet (%d and %d points)" % (len(ends[0]), len(ends[1])))
        if name.endswith("_far"):
            nj, _ = bu.load_glb(os.path.join(MODEL_DIR, name[:-4] + ".glb"))
            nt = nj["accessors"][nj["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
        print("%-14s %3d triangles %4d vertices (%4d as the game draws it)  size %s%s" % (
            name, tris, len(pos), tris * 3, size.round(2).tolist(), "".join("   FAIL: " + s for s in bad)))
        ok = ok and not bad
    # The lavender is violet, not blue nor purple, over grey-green; the vines green.
    (r, g, b_), _ = _cell_mean([(LAV_STRIP[0], LAV_STRIP[1] + 40, LAV_STRIP[2], LAV_STRIP[1] + 150)])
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
bm.GROUND[ATLAS] = (0.44, 0.35, 0.21, 1)  # pale stony soil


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


def render_one(name):
    h = 1.8 if name == "vines" else 0.8
    _scene([(name, 0, 0)], (1100, 520), [-3.2, -0.5, 0], [3.2, 0.5, h], -62, 14 if h < 1 else 8, os.path.join(PREV, name + ".png"), fill=0.62)


def render_lineup(out):
    """Three segments of each end to end (the joins are at a third and two thirds of each row), from the side and
    along the row; then a field of each as the game plants them, rows 2.5 m and 3.2 m apart."""
    from PIL import Image
    shots = []
    for name, h, gap in (("lavender", 0.8, 2.5), ("lavender_far", 0.8, 2.5), ("vines", 1.8, 3.2)):
        three = [(name, x, 0) for x in (-SEG, 0, SEG)]
        p = "/tmp/provence_%s_side.png" % name
        _scene(three, (2000, 380 if h < 1 else 520), [-9.6, -0.5, 0], [9.6, 0.5, h], -90, 9, p, lens=85, fill=0.5)
        shots.append(p)
        if name.endswith("_far"):
            continue
        p = "/tmp/provence_%s_along.png" % name
        _scene(three, (1000, 620), [-9.6, -0.6, 0], [9.6, 0.6, h], -168, 9, p, lens=50, fill=0.52)
        q = "/tmp/provence_%s_field.png" % name
        field = [(name if abs(r) < 2 or name == "vines" else name + "_far", x, r * gap) for r in range(-3, 4) for x in (-SEG, 0, SEG)]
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
    what = {a for a in args if a not in PLANTS and a != "lineup"}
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
