# build_provence.py - the planted rows of Provence and Tuscany, textured: lavender (lavandin, Lavandula x
# intermedia, as on the Valensole plateau in July: each bush a round hummock about a metre across and knee
# high, narrow grey-green leaves at its foot and up its flanks, and out of them thin green stalks to a haze of
# flower spikes over its top, a muted, greyed violet with the green showing through, paler where the sun is on
# it; the bushes just touch along the row, so a row is a chain of domes, a deep notch between each and the
# next, bare earth either side) and vines (Vitis vinifera trained on a trellis: gnarled dark trunks to
# a cordon at knee height, the year's shoots tied up between wires into a leafy hedge from 0.6 to 1.7 m,
# palmate leaves, bunches of dark grapes low in it; a wooden post).
#
# Both are 6.4 m SEGMENTS of a row, along +X, centred on the origin; the game lays one every 6.4 m (the
# rows of core/scenery.cpp), so each end joins the next segment: the lavender's bushes are six to a
# segment, each whole within it, a low ridge of leaves running through under them from end to end; the vines'
# walls of leaves, cordon and wires run through, the trunks and the post stand clear of the ends. A lavender
# row's last segment is lavender_end: it begins as any other, and its six bushes stand a little closer, the
# last one down to the ground by x = 2.6 (the game turns it round for the row's beginning).
#
# There are thousands of segments by the road, so they are light. A lavender bush is a solid dome of six sides
# (a ring at the ground, one high on its shoulder, its crown), wrapped in the bush's skin unrolled (leaves
# below, stalks, the spikes over its top), its normals a dome's, so each bush has its own sunlit side and its
# own shade and the row reads as a chain of them from far off; through its corners three upright cut-out cards
# of a bush from the side, a hand bigger than the dome all round: the haze of spikes standing off it, its
# outline against the earth and the sky; at its foot each side a mound of leaves leaning out. Under them all
# the low ridge, opaque. Its far twin (lavender_far, from 16 m): the three cards of each bush alone, and two
# low cards crossed along the row for the ridge. The vines are bark tubes (trunks, cordon), a post, two wires,
# and cards of leaves: a wall each side, one down the middle, and cards across. All share one atlas,
# "provence".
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
#     lavender, lit as the game lights it, from the side and as a field from a rider's eye at 3 m, 15 m and 50 m and at the rows' ends; the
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
LAV_STRIP = (0, 0, 1024, 384)  # a lavender bush's skin unrolled: once round it across (repeating), from its foot (the leaves) up
#                                over its shoulder to its crown (the spikes on their stalks, the green between them): opaque
LAV_TUFTS = [(0, 736, 304, 820), (304, 736, 608, 820)]  # the foot of a bush: a low mound of leaves, 0.95 m by 0.26 m (painted, and
#                                                         spare: the triangles went to the domes; no model wears them now)
LAV_DOMES = [(0, 820, 304, 1024), (304, 820, 608, 1024)]  # a bush from the side, a dome to the ground: 1.2 m by 0.8 m
VINE_WALL = (0, 384, 1024, 736)  # 3.2 m of the vines' wall of leaves from the side, 1.1 m high, repeating across
VINE_ENDS = [(608, 736, 784, 1024), (784, 736, 960, 1024)]  # the canopy seen along the row: 0.7 m by 1.15 m
VINE_BARK = (960, 736, 1008, 1024)  # opaque, round a trunk
POST_WOOD = (1008, 736, 1024, 1000)  # opaque, a weathered post
WIRE = (1008, 1000, 1024, 1024)  # opaque, galvanised
LAV_NB = 6  # bushes to a segment
BUSH = SEG / LAV_NB  # from one bush to the next along a row, metres
# A bush: a dome LAV_R in radius and LAV_H high (the body of it, which the solid dome is), the spikes standing
# a hand further out all round (the cards'). Its profile, as rings of (radius, height) in fractions of those,
# from the ground over its shoulder to its crown.
LAV_R, LAV_H = 0.49, 0.6
LAV_RINGS = ((0.9, 0.0), (1.0, 0.42), (0.55, 0.88), (0.0, 1.0))  # (a little undercut at the ground, as a bush is)
LAV_ARC = [0.0]
for (_r0, _y0), (_r1, _y1) in zip(LAV_RINGS[:-1], LAV_RINGS[1:]):
    LAV_ARC.append(LAV_ARC[-1] + math.hypot((_r1 - _r0) * LAV_R, (_y1 - _y0) * LAV_H))
SKIN_M = LAV_ARC[-1]  # what the skin shows from foot to crown, metres over the bush's surface (0.85)
SKIN_PXM = (LAV_STRIP[3] - LAV_STRIP[1]) / SKIN_M
DOME_PXM, TUFT_PXM = 253.0, 320.0
DOME_BODY = 0.92  # a dome's cell: its body's radius, of LAV_R (within the solid dome, whose sides are flat)
DOME_FRINGE = 0.09  # and how far the spikes' tips stand off it, metres
END_PXM = 250.0

LAV_LEAF = (rgb(100, 117, 90), rgb(138, 154, 120), rgb(166, 178, 146))  # 8a9a78 between its shade and its light
LAV_FLOWER = (rgb(98, 83, 121), rgb(131, 113, 150))  # 625379 .. 837196: a greyed violet, neither blue nor bright
VINE_LEAF = (rgb(52, 80, 34), rgb(95, 138, 58), rgb(128, 160, 70), rgb(160, 172, 78))


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def _flower_col(rng, light, hue=0.0):
    """A lavender spike's colour: between the two violets, a few paler in the sun or pinker; `light` 0..1."""
    c = _mix(LAV_FLOWER[0], LAV_FLOWER[1], rng.random())
    k = rng.random()
    if k < 0.06 + 0.1 * light:
        c = _mix(c, rgb(190, 178, 208), 0.5)  # catching the sun: a pale lilac
    elif k < 0.3:
        c = _mix(c, rgb(140, 108, 146), 0.5)  # a pinker one
    c = c * np.array([1 + 0.04 * hue, 1.0, 1 - 0.03 * hue], np.float32)
    return c * (0.74 + 0.4 * light) * rng.uniform(0.93, 1.07)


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


def paint_lav(sub, rng, w, h, pxm, top, mass, fan, nleaf, nspike, clump=0.035, leaf_top=0.26, head=(0.055, 0.085), low=0.2, high=0.85, thin=0.0):
    """Lavender from the side on canvas `sub` (w by h pixels, its foot on the bottom edge, `pxm` pixels to a metre):
    `top(x)` the height the spikes' tips reach x metres along (0: none there), `mass(x)` the height it is opaque
    to (the shade inside the bush, behind the stems), `fan(x)` the way the stems lean there (radians, 0 = up).
    The narrow grey-green leaves round its foot (to `leaf_top`), then the spikes on their stems, the far ones
    first: tips anywhere from `low` to the top, more of them high (the smaller `high`, the more); those at the top
    stand apart against the sky, ragged, in clumps (`clump` metres up and down). Between the spikes the shade
    inside the bush is its leaves' and stalks', a dull green."""
    W = w / pxm
    k = pxm / 320.0 * 1.2  # the size of a spike's flowers and of a leaf (a little bolder than life: they are seen from afar)
    Y = lambda m: h - m * pxm
    xm = (np.arange(w * SS) + 0.5) / SS / pxm
    yy = (h - (np.arange(h * SS) + 0.5) / SS)[:, None] / pxm  # each row's height, m
    noise = fbm(rng, h * SS, w * SS, 1.6, 6)
    a = np.clip((mass(xm)[None, :] + 0.035 * noise - yy) * pxm * 0.35 + 0.5, 0, 1).astype(np.float32)
    a[yy[:, 0] > mass(xm).max() + 0.1] = 0
    t = np.clip(yy / 0.32, 0, 1)[..., None]
    base = (rgb(58, 66, 50) * (1 - t) + rgb(76, 86, 68) * t) * (1 + 0.12 * fbm(rng, h * SS, w * SS, 2.0, 3))[..., None]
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
        if tp < thin * rng.uniform(1.0, 2.2):  # (`thin`: few so low: the flanks at the ground are leaves)
            continue
        lo = min(low, 0.35 * tp)
        m = min((lo + (tp - lo) * rng.random() ** high) * float(np.clip(rng.normal(1, 0.045), 0.88, 1.1)), h / pxm - 0.012)
        jobs.append((rng.random(), x, m, tp))
    for depth, x, m, tp in sorted(jobs):
        clear = float(smoothstep(tp - 0.14, tp - 0.02, m))  # those against the sky are all in the light
        light = min(1.0, (0.3 + 0.7 * depth) * (0.6 + 0.45 * min(1.0, m / 0.5)) * lum(x) + 0.18 * clear)
        ang = float(np.clip(one(fan, x) + rng.normal(0, 0.14), -1.45, 1.45))
        lav_spike(sub, rng, (x * pxm, Y(m)), ang, rng.uniform(*head) * pxm, light, rng.uniform(0.07, 0.17) * pxm, h - 3, hue(x), k)


def _dome(x, c, r, hgt, p=0.6):
    return hgt * np.clip(1 - ((x - c) / r) ** 2, 0, 1) ** p


def paint_lav_skin(cv, rng):
    """A bush's skin unrolled, once round it across the cell (the same at both ends), opaque: at its foot the
    narrow grey-green leaves, dark underneath, thinning out up its flank; out of them the thin stalks, and from
    knee height the spikes, thick over the shoulder and the crown, the leaves and the shade still showing between
    them. All pointing up the cell: over the bush, at its crown. (The crown's triangles pinch the top of the cell
    to a point: the spikes there are painted bigger and fewer.)"""
    w, h = LAV_STRIP[2] - LAV_STRIP[0], LAV_STRIP[3] - LAV_STRIP[1]
    pad = 48  # (painted on a taller canvas and cut down: what hangs over the top or the foot is not to wrap round)
    hh = h + 2 * pad
    sub = Canvas(w * SS, hh * SS, SS, SS, wrap=True)
    pxm = SKIN_PXM
    W = w / pxm
    k = pxm / 320.0 * 1.2
    Y = lambda m: pad + h - m * pxm
    yy = ((pad + h) - (np.arange(hh * SS) + 0.5) / SS)[:, None] / pxm  # each row's height, m
    t = np.clip(yy / 0.3, 0, 1)[..., None]
    base = rgb(46, 50, 38) * (1 - t) + rgb(80, 92, 68) * t
    sub.rgb[:] = base * (1 + 0.14 * fbm(rng, hh * SS, w * SS, 1.8, 4))[..., None]
    sub.a[:], sub.rough[:] = 1.0, 0.8
    ph = rng.uniform(0, 2 * math.pi, 5)
    wave = lambda x, n, p: math.sin(2 * math.pi * x / W * n + p)
    lum = lambda x: 1 + 0.08 * wave(x, 2, ph[0]) + 0.06 * wave(x, 5, ph[1]) + 0.04 * wave(x, 11, ph[2])
    hue = lambda x: 0.7 * wave(x, 3, ph[3]) + 0.5 * wave(x, 7, ph[4])
    # The leaves: thick to a hand's breadth above the knee of the flank, a few all the way up.
    for m in _profile(rng, -0.03, 0.0, 0.16, 0.36, 2600) + _profile(rng, 0.2, 0.36, SKIN_M, SKIN_M + 0.05, 500):
        x = rng.uniform(0, W)
        ln = rng.uniform(0.035, 0.062) * pxm
        light = rng.uniform(0.3, 1.0) * (0.42 + 0.58 * min(1.0, max(m, 0.0) / 0.22)) * lum(x)
        lav_leaf(sub, rng, (x * pxm, Y(m)), float(np.clip(rng.normal(0, 0.45), -1.3, 1.3)), ln, min(light, 1.0), k)
    # The spikes, the far ones first: as thick as on a dome's card, from the knee up.
    jobs = [(rng.random(), rng.uniform(0, W), m) for m in _profile(rng, 0.1, 0.3, SKIN_M + 0.02, SKIN_M + 0.06, 4600)]
    for depth, x, m in sorted(jobs):
        pinch = max(0.0, (m - LAV_ARC[2]) / (SKIN_M - LAV_ARC[2]))  # 0 at the dome's upper ring, 1 at its crown
        if rng.random() < 0.5 * pinch:
            continue
        sc = k * (1 + 0.5 * min(pinch, 1.0))
        light = min(1.0, (0.3 + 0.7 * depth) * (0.66 + 0.4 * min(1.0, m / 0.5)) * lum(x) + 0.12 * depth * min(1.0, m / 0.5))
        lav_spike(sub, rng, (x * pxm, Y(m)), float(np.clip(rng.normal(0, 0.16), -1.2, 1.2)), rng.uniform(0.055, 0.085) * pxm, light,
                  rng.uniform(0.08, 0.2) * pxm, hh + 40, hue(x), sc)
    cut_ = np.s_[pad * SS:(pad + h) * SS]
    s = np.s_[LAV_STRIP[1] * SS:LAV_STRIP[3] * SS, LAV_STRIP[0] * SS:LAV_STRIP[2] * SS]
    cv.rgb[s], cv.a[s], cv.hgt[s], cv.rough[s] = sub.rgb[cut_], sub.a[cut_], sub.hgt[cut_], sub.rough[cut_]


def paint_lav_dome(cv, rng, rect):
    """A bush on its own from the side: a dome to the ground, leaves round its foot and up its flanks, its spikes
    fanning out all round and standing off it. Its body (what is opaque) is the solid dome's, LAV_R by LAV_H, less
    a finger: on the near model only what stands off the dome shows."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    sub = Canvas(w * SS, h * SS, SS, SS)
    c = w / DOME_PXM / 2
    br, bh = DOME_BODY * LAV_R, LAV_H - 0.02
    paint_lav(sub, rng, w, h, DOME_PXM, lambda x: _dome(x, c, br + DOME_FRINGE, bh + DOME_FRINGE), lambda x: _dome(x, c, br, bh),
              lambda x: 0.7 * np.clip((x - c) / (br + DOME_FRINGE), -1, 1), 1700, 1900, leaf_top=0.4, low=0.3, high=0.9, thin=0.17)
    _paste(cv, sub, rect)


def paint_lav_tuft(cv, rng, rect):
    """The foot of a bush: a low mound of the grey-green leaves, the lowest spikes reaching out of it sideways."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    sub = Canvas(w * SS, h * SS, SS, SS)
    c, r = w / TUFT_PXM / 2, w / TUFT_PXM / 2 - 0.04
    paint_lav(sub, rng, w, h, TUFT_PXM, lambda x: _dome(x, c, r, 0.235), lambda x: _dome(x, c, r - 0.07, 0.15),
              lambda x: 1.3 * np.clip((x - c) / r, -1, 1), 900, 110, clump=0.02, leaf_top=0.2, head=(0.045, 0.07), low=0.1)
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
    paint_lav_skin(cv, rng)
    for rect in LAV_DOMES:
        paint_lav_dome(cv, rng, rect)
    for rect in LAV_TUFTS:
        paint_lav_tuft(cv, rng, rect)
    # (The vines are painted from where the generator stood after the lavender of this script's first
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


def tri_out(mb, pts, uv, cn):
    """A triangle wound so that its face normal agrees with its shading normals."""
    nr = [cn(p) for p in pts]
    g = np.cross(np.asarray(pts[1]) - np.asarray(pts[0]), np.asarray(pts[2]) - np.asarray(pts[0]))
    if np.dot(g, np.sum(nr, axis=0)) < 0:
        pts, uv, nr = pts[::-1], uv[::-1], nr[::-1]
    mb.tri([mb.vert(p) for p in pts], uv, nr)


def skin_uv(u, m):
    """UV in the skin: u once round the bush (0..1), m metres up its surface from its foot."""
    return ((LAV_STRIP[0] + (LAV_STRIP[2] - LAV_STRIP[0]) * u) / SIZE, (LAV_STRIP[3] - 1.0 - (LAV_STRIP[3] - LAV_STRIP[1] - 2.0) * m / SKIN_M) / SIZE)


END_X = 2.6  # where a row's last segment is down to the ground


def lav_bushes(seed, end=False):
    """The bushes of a segment: (x, z, radius along the row, radius across, height, the way it is turned), each a
    little its own size and a little off the line. `end`: the row's last segment, the same bushes a tenth closer,
    so the last is whole by END_X."""
    rng = np.random.default_rng(seed)
    x0 = -SEG / 2 + BUSH / 2
    step = (END_X - 0.53 - x0) / (LAV_NB - 1) if end else BUSH
    out = []
    for i in range(LAV_NB):
        s = rng.uniform(0.93, 1.06)
        rx, rz = LAV_R * s * rng.uniform(0.96, 1.04), LAV_R * 0.96 * s * rng.uniform(0.95, 1.04)
        hgt = LAV_H * (0.4 + 0.6 * s) * rng.uniform(0.92, 1.05)
        dx, dz = float(np.clip(rng.normal(0, 0.025), -0.04, 0.04)), float(np.clip(rng.normal(0, 0.03), -0.05, 0.05))
        out.append((x0 + step * i + dx, dz, rx, rz, hgt, math.radians(rng.uniform(20, 40))))
    return out


def bush_normal(b):
    """The shading normals of a bush: a dome's, from a centre a little above the ground (so its foot looks out, not
    down), leaning up: the top of it in the sun, one flank lit and one in its own shade."""
    cx, cz, rx, rz, hgt, _ = b
    return lambda p: unit(unit(np.array([(p[0] - cx) / rx, (p[1] - 0.22 * hgt) / hgt, (p[2] - cz) / rz])) + UP * 0.7)


LAV_SIDES = 5
LAV_FAT = 0.98  # (the dome's corners stand this far out, of its radius: within the cards' spikes)


def lav_shell(mb, b, flip):
    """The body of a bush: a dome of five sides, each ring turned half a side from the one below (so from above it
    is a ring of ten, and no edge runs straight from the ground to the crown), wrapped in the skin."""
    cx, cz, rx, rz, hgt, yaw = b
    nfn = bush_normal(b)
    n = LAV_SIDES
    span = n + 0.5  # (the skin's width is five sides and the half the rings are turned by: a seam, where the bush's back is)

    def ring(j, k):
        f, y = LAV_RINGS[j]
        a = yaw + 2 * math.pi * (k + 0.5 * (j % 2)) / n
        return np.array([cx + rx * LAV_FAT * f * math.cos(a), hgt * y, cz + rz * LAV_FAT * f * math.sin(a)])

    def uv(j, k):
        u = (k + 0.5 * (j % 2)) / span
        return skin_uv(1 - u if flip else u, LAV_ARC[j])
    for k in range(n):
        for j in range(2):
            if j % 2 == 0:  # the upper ring's corner k is over the middle of this side
                tris = ((j, k), (j, k + 1), (j + 1, k)), ((j + 1, k), (j, k + 1), (j + 1, k + 1))
            else:  # the lower ring's corner k is under the middle of the upper ring's side
                tris = ((j + 1, k), (j + 1, k + 1), (j, k)), ((j, k), (j + 1, k + 1), (j, k + 1))
            for t in tris:
                tri_out(mb, [ring(*c) for c in t], [uv(*c) for c in t], nfn)
        um = (k + 0.5) / span
        tri_out(mb, [ring(2, k), ring(2, k + 1), ring(3, 0)], [uv(2, k), uv(2, k + 1), skin_uv(1 - um if flip else um, SKIN_M)], nfn)


DOME_W, DOME_H = 1.2, 0.8  # what a dome's cell shows, metres


def lav_card(mb, rect, base, across, up, nfn, flip=False):
    """A cut-out cell standing on `base` (the middle of its foot): `across` half its width, `up` its height."""
    f = (1, 0) if flip else (0, 1)
    pts = [base - across, base + across, base + across + up, base - across + up]
    quad_out(mb, pts, [cell_uv(rect, f[0], 0.0), cell_uv(rect, f[1], 0.0), cell_uv(rect, f[1], 1.0), cell_uv(rect, f[0], 1.0)], nfn)


def lav_fins(mb, rng, b, i, x_lo, x_hi):
    """The three upright cards of a bush, through the corners of its dome: a bush from the side in each, its body
    the dome's (so on the near model it is inside it), its spikes standing off it all round. Kept within x_lo..x_hi."""
    cx, cz, rx, rz, hgt, yaw = b
    nfn = bush_normal(b)
    for j in range(3):
        a = yaw + math.pi * j / 3
        across = np.array([rx * math.cos(a), 0.0, rz * math.sin(a)]) * (DOME_W / 2 / LAV_R)
        x = float(np.clip(cx, x_lo + abs(across[0]), x_hi - abs(across[0])))
        lav_card(mb, LAV_DOMES[(i + j) % 2], np.array([x, 0.0, cz]), across, UP * DOME_H * hgt / LAV_H, nfn, rng.random() < 0.5)


RIDGE_H, RIDGE_FOOT, RIDGE_TOP = 0.2, 0.28, 0.03  # the low ridge of leaves under the bushes: its height, half its width at the ground and on top


def ridge_normal(p):
    return unit(UP + np.array([0.0, 0.0, float(np.clip(p[2] / RIDGE_FOOT, -1, 1))]) * 0.7)


def lav_ridge(mb, x_end):
    """Where one bush meets the next their leaves run together: a low opaque ridge from the segment's beginning to
    x_end (its end, or the middle of a row's last bush), painted with the skin's foot. It is what the notch between
    two domes comes down to, and what reaches the segment's ends."""
    xs = [-SEG / 2, 0.0, x_end]
    for k in range(2):
        x0, x1 = xs[k], xs[k + 1]
        u1 = (x1 - x0) / (SEG / 2)
        sect = lambda x: [np.array([x, 0.0, -RIDGE_FOOT]), np.array([x, RIDGE_H, -RIDGE_TOP]), np.array([x, RIDGE_H, RIDGE_TOP]), np.array([x, 0.0, RIDGE_FOOT])]
        a, b = sect(x0), sect(x1)
        for i, (m0, m1, fl) in enumerate(((0.02, 0.26, False), (0.2, 0.26, False), (0.02, 0.26, True))):
            p, q = (i + 1, i) if fl else (i, i + 1)
            ua, ub = (u1, 0.0) if (fl ^ bool(k)) else (0.0, u1)
            quad_out(mb, [a[p], a[q], b[q], b[p]], [skin_uv(ua, m0), skin_uv(ua, m1), skin_uv(ub, m1), skin_uv(ub, m0)], ridge_normal)


def build_lavender(seed, end=False):
    """6.4 m of row. `end`: the row's last segment, its last bush whole and down to the ground by x = 2.6."""
    rng = np.random.default_rng(seed + 7)
    bushes = lav_bushes(seed, end)
    mb = MeshBuilder()
    x_lo, x_hi = -SEG / 2 + 0.02, (END_X + 0.06 if end else SEG / 2 - 0.02)
    lav_ridge(mb, bushes[-1][0] if end else SEG / 2)
    for i, b in enumerate(bushes):
        lav_shell(mb, b, i % 2 == 1)
        lav_fins(mb, rng, b, i, x_lo, x_hi)
    return mb


def build_lavender_far(seed):
    """From 16 m: each bush its three upright cards alone (a bush from the side whichever way it is seen, lit as
    the dome is), and two low cards crossed along the row, the ridge of leaves under them."""
    rng = np.random.default_rng(seed + 7)
    mb = MeshBuilder()
    for side in (-1, 1):
        a, b = [np.array([x, 0.0, side * RIDGE_FOOT]) for x in (-SEG / 2, SEG / 2)]
        up = np.array([0.0, RIDGE_H, -side * (RIDGE_FOOT + RIDGE_TOP)])
        u = (0.0, 1.0) if side < 0 else (1.0, 0.0)
        quad_out(mb, [a, b, b + up, a + up], [skin_uv(u[0], 0.02), skin_uv(u[1], 0.02), skin_uv(u[1], 0.26), skin_uv(u[0], 0.26)], ridge_normal)
    for i, b in enumerate(lav_bushes(seed)):
        lav_fins(mb, rng, b, i, -SEG / 2 + 0.02, SEG / 2 - 0.02)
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
SIZES = {"lavender": ((6.4, 0.68, 0.95), (6.4, 0.88, 1.35)), "lavender_far": ((6.4, 0.68, 0.95), (6.4, 0.88, 1.35)),
         "lavender_end": ((5.6, 0.68, 0.95), (5.95, 0.88, 1.45)), "vines": ((6.4, 1.66, 0.6), (6.4, 1.78, 0.8))}
# model prefix: the cells of its leaves, for colours()
LEAVES = {"lavender": [LAV_STRIP] + LAV_DOMES, "vines": [VINE_WALL] + VINE_ENDS}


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
    # The lavender's spikes, with the green that shows between them (the upper half of the skin): a greyed violet,
    # neither grey nor green, and not the blue-violet of a postcard.
    (r, g, b_), _ = _cell_mean([(LAV_STRIP[0], LAV_STRIP[1] + 20, LAV_STRIP[2], LAV_STRIP[1] + 150)])
    if not (b_ > r > g - 4 and 12 <= b_ - g <= 50 and r * 100 >= b_ * 76):
        print("   FAIL: the lavender's flowers are %d, %d, %d: not a muted violet" % (r, g, b_))
        ok = False
    # And its body is whole: nothing shows through the dome or the ridge.
    _, cover = _cell_mean([LAV_STRIP])
    if cover < 0.999:
        print("   FAIL: the lavender's skin is %.1f%% opaque" % (100 * cover))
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


def _scene(names_at, res, lo, hi, az, el, out, lens=50, fill=0.8, samples=40, as_game=False):
    """Render models set down at (name, x, y) (Blender axes: the row along X, Y across). `as_game`: lit as the game
    lights a plant (see _as_game), not path-traced."""
    import bpy
    bp.reset_scene()
    saved = bu.plant_material
    bu.plant_material = _as_game if as_game else saved
    try:
        for name, x, y in names_at:
            bu.load_model(name, x=x, y=y)
    finally:
        bu.plant_material = saved
    sc = bm.ground(bu.stage(res, samples=samples), ATLAS)
    bu.aim(sc, lo, hi, az, el, lens=lens, fill=fill)
    sc.render.filepath = out
    bpy.ops.render.render(write_still=True)
    print("rendered", out)


EARTH = (0.584, 0.456, 0.254, 1)  # c9b48a: the bare earth between the rows of a lavender field


def render_one(name):
    # (The lavender lit as the game lights it, as its field is below: path-traced, its cards' backs come out dark.)
    h = 1.8 if name == "vines" else 0.8
    bm.GROUND[ATLAS] = SOIL if name == "vines" else EARTH
    try:
        _scene([(name, 0, 0)], (1100, 520), [-3.2, -0.5, 0], [3.2, 0.5, h], -62, 14 if h < 1 else 8, os.path.join(PREV, name + ".png"), fill=0.62, as_game=name != "vines")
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
    the far twin, both lit as the game lights them; the field from 3 m, 15 m and 50 m and at the rows' ends, lit as the game lights it; the 3 m and
    rows' ends again path-traced. The vines: three segments from the side and along the row, and a field of them,
    rows 3.2 m apart."""
    from PIL import Image
    shots = []
    for names in (("lavender", "lavender_end"), ("lavender_far",) * 2):
        p = "/tmp/provence_%s_side.png" % names[1]
        bm.GROUND[ATLAS] = EARTH
        try:
            _scene([(n, x, 0) for n, x in zip(names, (-SEG, 0))], (2000, 380), [-4.9, -0.5, 0], [4.9, 0.5, 0.8], -90, 9, p, lens=85, fill=1.0, as_game=True)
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
