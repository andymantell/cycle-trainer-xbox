# build_rotorua.py - the Volcano stage as Rotorua, New Zealand: Whakarewarewa Forest ("The Redwoods") and the
# steaming geothermal ground beside it, textured:
#
#   atlas "rotorua":
#       redwood_0..2    coast redwood (Sequoia sempervirens) as in the grove planted in 1901: 42, 52 and 60 m, a
#                       dead-straight trunk 1.4 to 2.4 m through at its flared, buttressed foot, thick fibrous
#                       cinnamon bark in deep furrows; clear of live branches for half its height (a few dead grey
#                       stubs), then short boughs sweeping down under flat sprays of dark needles: a narrow, open
#                       column of a crown.
#       radpine_0/1     radiata pine (Pinus radiata) of the plantation, 30 and 36 m: a straight trunk pruned for its
#                       lower half, grey-brown fissured bark, a dense uneven crown of dark needle tufts on heavy
#                       upswept limbs.
#       ponga_0/1       silver fern (Cyathea dealbata), 4 and 6.5 m: a slender dark trunk patterned with old frond
#                       bases, a wide flat crown of arching fronds, dark green above and silver-white beneath (a
#                       second card under each frond, so that the silver shows from below and from the side).
#       wheki_0         rough tree fern (Dicksonia squarrosa), 3.5 m: a rough dark hairy trunk, harsh upright fronds,
#                       a skirt of dead brown ones hanging down the trunk under them.
#       mamaku_0        black tree fern (Cyathea medullaris), 9 m: a tall black trunk in hexagonal frond scars, huge
#                       fronds on black stalks arching into an umbrella.
#       kanuka_0/1      kanuka (Kunzea robusta), 6 and 9 m: a few slender leaning crooked stems in stringy peeling
#                       bark, fine feathery grey-green foliage in wisps at their tops.
#       geokanuka_0/1   geothermal kanuka (Kunzea tenuicaulis) on hot bare ground: a wiry mat 0.5 m high and a
#                       stunted bush of 1.3 m, the same fine olive foliage, a few dead grey twigs.
#       crownfern_0/1   crown fern (Lomaria discolor), 0.7 and 1 m: a neat rosette of stiff once-divided fronds,
#                       yellow-green, standing up and arching over, on a tiny stump.
#       tanglefern_0    tangle fern (Gleichenia), a mat 1.5 m across and 0.6 m high of forked comb fronds,
#                       yellow-green, some of them dead and rusty.
#       mudpot_0/1      a mud pool, 3.5 and 6 m across: a low rim of cracked grey-white dried mud stained with ochre
#                       and sulphur, sloping in to smooth wet grey mud (glossy in the rough map) with a few bubbles
#                       and their rings. Its outer edge lies at y = 0 (the rim tapers to nothing there, its edge
#                       ragged in the mask); the mud's surface is MUD_Y above the base, inside the rim.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_rotorua.py              # textures + models + check + previews
#     python3 -I tools/plants/build_rotorua.py textures     # only the atlas
#     python3 -I tools/plants/build_rotorua.py models       # only the .glb files, far twins too (needs the atlas)
#     python3 -I tools/plants/build_rotorua.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_rotorua.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_rotorua.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_rotorua.py models previews ponga_1     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{redwood_0..2,radpine_0/1,ponga_0/1,wheki_0,mamaku_0,kanuka_0/1,geokanuka_0/1,
#         crownfern_0/1,tanglefern_0,mudpot_0/1}.glb and geokanuka_0/1_far.glb, crownfern_0/1_far.glb,
#         tanglefern_0_far.glb (the trees are baked into impostors far off)
#     game/assets/plants/textures/rotorua_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, rotorua_lineup.png
#
# Conventions as build_lapland.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION, NORMAL,
# TEXCOORD_0, material "plant:rotorua", no images embedded, baseColorFactor = mean linear colour of the atlas's
# opaque texels, DirectX normal maps, UVs inside [0,1]. Fixed seeds: deterministic.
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
import build_tropic as bt  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, cell_uv, fbm, finish_cards, fit, ground_normal, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, _twig, card, clump, finish_plant, paint_bark, tube  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "rotorua"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
RW_BARK = (0, 0, 96, 1024)  # redwood bark (opaque, as all of these strips): RW_REP times round the trunk
RP_BARK = (96, 0, 144, 1024)  # radiata: grey-brown, fissured, in plates
KN_BARK = (144, 0, 176, 512)  # kanuka: stringy, peeling in long strips
DEAD = (144, 512, 176, 1024)  # dead wood, grey
PG_TRUNK = (176, 0, 216, 512)  # the silver fern's trunk: the pale bases of old stalks
WK_TRUNK = (176, 512, 216, 1024)  # the wheki's: dark matted fibre, the stubs black
MK_TRUNK = (216, 0, 256, 512)  # the mamaku's: black, in hexagonal scars
CF_FROND = (216, 512, 256, 1024)  # a crown fern's frond, its foot at the bottom (cut out, as all below)
PG_FROND = [(256, 0, 360, 440), (360, 0, 464, 440)]  # a silver fern's frond from above, its foot at the bottom
PG_UNDER = [(464, 0, 568, 440), (568, 0, 672, 440)]  # the same two from below: silver
WK_FROND = (672, 0, 760, 440)  # a wheki's: narrower, harsher, darker
WK_DEAD = (760, 0, 824, 440)  # a dead one, brown, its pinnae fallen in
MK_FROND = (824, 0, 1024, 440)  # a mamaku's: three times divided, on a long black stalk
RW_SIDE = [(256, 440, 496, 580), (256, 580, 496, 720)]  # a redwood bough from the side, the trunk on the left, its
RW_DROP = (0.36, 0.24)  # end this far below its foot (of its length), its foot RW_ATTACH down the cell
RW_ATTACH = 0.2
RW_FLAT = [(496, 440, 646, 720), (646, 440, 796, 720)]  # and from above: flat sprays either side of it, its foot at the bottom
RP_TUFTS = [(796, 440, 1024, 580), (796, 580, 1024, 720)]  # a radiata's branch end: brushes of long needles
KN_SPRAYS = [(256, 720, 364, 864), (364, 720, 472, 864), (472, 720, 580, 864)]  # kanuka: wisps of fine twigs and tiny leaves
TG_TOP = (580, 720, 720, 864)  # tangle fern looked down on
GK_SIDE = [(256, 864, 416, 944), (416, 864, 576, 1024)]  # geothermal kanuka from the side: the mat, the stunted bush
TG_SIDE = (256, 944, 416, 1024)  # tangle fern from the side
CF_SIDE = (576, 864, 720, 1024)  # a crown fern from the side (far twin)
MUD = (720, 720, 1024, 1024)  # the mud pool from above (opaque but for its ragged outer edge): MUD_RINGS of the cell's
MUD_K = 0.94                  # half width times MUD_K are the pool's edge, the rim's crest and its outer edge
MUD_RINGS = (0.56, 0.74, 1.0)
MUD_BUBBLES = [(0.2, 0.7, 0.085), (0.34, 2.9, 0.06), (0.3, 4.6, 0.07), (0.05, 5.5, 0.045), (0.43, 1.75, 0.04)]  # (radius, bearing, size) in the same units
MUD_Y = 0.03  # the mud's surface above the base (m)
RW_REP, RP_REP, FERN_REP = 5, 3, 3  # how many times a strip goes round its trunk

RW = (rgb(15, 32, 19), rgb(34, 62, 33), rgb(72, 102, 52))  # redwood needles: in shade, in the sky's light, in the sun
RAD = (rgb(17, 34, 21), rgb(38, 64, 35), rgb(76, 102, 56))  # radiata: as dark, a little bluer
KAN = (rgb(58, 68, 42), rgb(108, 118, 72), rgb(162, 166, 114))  # kanuka: grey-green, olive
TWIG = rgb(84, 60, 42)


def _tri(cols, t):
    t = float(np.clip(t, 0, 1))
    return _mix(cols[0], cols[1], t * 2) if t < 0.5 else _mix(cols[1], cols[2], t * 2 - 1)


# ----------------------------------------------------------------------------------------------
# painting: the opaque strips
# ----------------------------------------------------------------------------------------------
def _sub(rect):
    return np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]


def _noise(rng, rect, beta, fmin, sx=1.0, sy=1.0):
    """Noise over a cell, the same grain both ways in pixels (sx, sy stretch it); fmin in cycles across the cell."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    return fbm(rng, h * SS, w * SS, beta, fmin, sx=sx, sy=sy * w / h)


def paint_stub_trunk(cv, rng, rect, bark, rows, per, stub, size, moss=None):
    """A tree fern's trunk: a mat of dark fibre and, in `rows` rows of `per` round it (each row set off from the
    last), the stubs of old stalks standing out of it."""
    paint_bark(cv, rng, rect, *bark, 14.0, 0, 0.5, warm=moss)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    for k in range(per * rows):
        row, i = divmod(k, per)
        if rng.random() < 0.1:
            continue
        x = rect[0] + w * (((i + 0.5 * (row % 2)) / per + rng.normal(0, 0.03)) % 1.0)
        p = np.array([x, rect[1] + 8 + (h - 14) * (row + rng.uniform(0.3, 0.7)) / rows])
        q = p + np.array([rng.normal(0, 0.5), -rng.uniform(2.0, 4.0) * size])
        if not (_inside(p, rect, 4 * size) and _inside(q, rect, 4 * size)):
            continue
        cv.capsule(p, q, 3.6 * size, 3.0 * size, bark[0] * 0.8, bark[0] * 0.9, hamp=1.5, rough=0.9, hbase=0.5)
        m = rng.uniform(0.8, 1.1)
        cv.capsule(p, q, 2.5 * size, 1.9 * size, stub[0] * m, stub[1] * m, hamp=2.6, rough=0.85, shade=0.3, hbase=1.5)


def paint_hex_trunk(cv, rng, rect, rows=24, per=3):
    """The mamaku's trunk: black, the scars of fallen fronds in a honeycomb, each a raised grey rim round a dark
    oval pitted where the strands ran."""
    paint_bark(cv, rng, rect, rgb(12, 11, 11), rgb(34, 31, 30), rgb(62, 57, 54), 6.0, 0, 0.5)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    rx, ry = w / per * 0.43, h / rows * 0.5
    for row in range(rows):
        for i in range(per):
            c = np.array([rect[0] + w * ((i + 0.5 * (row % 2) + 0.25) / per % 1.0), rect[1] + (row + 0.5) * h / rows])
            if not _inside(c, rect, rx + 1):
                continue
            hexa = [c + np.array([rx * math.sin(a), -ry * 1.12 * math.cos(a)]) for a in np.arange(6) * math.pi / 3]
            k = rng.uniform(0.8, 1.15)
            for a, b in zip(hexa, hexa[1:] + hexa[:1]):
                cv.capsule(a, b, 0.9, 0.9, rgb(88, 82, 76) * k, rgb(104, 98, 90) * k, hamp=1.8, rough=0.8, shade=0.2, hbase=1.0)
            cv.capsule(c - (0, ry * 0.3), c + (0, ry * 0.3), rx * 0.62, rx * 0.62, rgb(22, 20, 20), rgb(30, 27, 26), hamp=-1.0, rough=0.9, shade=0.1, hbase=0.4)
            for _ in range(5):
                q = c + rng.normal(0, 0.3, 2) * (rx, ry)
                cv.capsule(q, q, 0.6, 0.6, rgb(70, 62, 54), rgb(70, 62, 54), hamp=0.5, rough=0.8, hbase=0.8)


def paint_mud(cv, rng, rect):
    """The mud pool from above: wet grey mud in its middle, bubbles and the rings round them; a damp bank; a rim of
    dried mud, grey-white, cracked into plates, stained ochre and sulphur yellow; its outer edge ragged in the mask."""
    w = (rect[2] - rect[0]) * SS
    yy, xx = np.mgrid[0:w, 0:w]
    u, v = (xx + 0.5) / w * 2 - 1, (yy + 0.5) / w * 2 - 1
    r = np.hypot(u, v) / MUD_K
    n1, n2, n3, n4 = _noise(rng, rect, 2.4, 2), _noise(rng, rect, 1.4, 6), _noise(rng, rect, 2.2, 1), _noise(rng, rect, 0.8, 24)
    rb = r + 0.03 * n1 + 0.012 * n2
    pool = smoothstep(MUD_RINGS[0] + 0.03, MUD_RINGS[0] - 0.03, rb)
    crust = smoothstep(MUD_RINGS[0] + 0.07, MUD_RINGS[1] - 0.04, rb)
    swirl = fbm(rng, w, w, 2.8, 1)
    wet = _mix(rgb(96, 95, 92), rgb(136, 134, 128), smoothstep(-1.5, 1.5, swirl)[..., None])
    damp = _mix(rgb(132, 128, 120), rgb(158, 153, 143), smoothstep(-1.0, 1.0, n2)[..., None])
    dry = _mix(rgb(176, 170, 158), rgb(214, 210, 200), smoothstep(-1.2, 1.2, n1 * 0.6 + n2 * 0.5)[..., None])
    ochre = (smoothstep(0.3, 1.5, n3) * 0.55 * smoothstep(MUD_RINGS[0] + 0.04, MUD_RINGS[1], rb))[..., None]
    dry = dry + (rgb(190, 158, 92) - dry) * ochre
    sul = (smoothstep(1.2, 2.0, _noise(rng, rect, 2.0, 4)) * 0.6)[..., None]
    dry = dry + (rgb(214, 198, 104) - dry) * sul
    dry = dry * (1 + 0.04 * n4)[..., None]
    col = damp + (dry - damp) * crust[..., None]
    col = col + (wet - col) * pool[..., None]
    hgt = 0.5 * n1 * crust + 0.25 * n4 * crust
    rough = 0.62 + 0.3 * crust
    rough = rough + (0.2 + 0.05 * swirl - rough) * pool
    # the cracks: the edges of the plates the crust dries into (smaller towards the pool's wet edge)
    pts = rng.uniform(-1, 1, (520, 2))
    d1, d2 = np.full(u.shape, 9.0, np.float32), np.full(u.shape, 9.0, np.float32)
    wu, wv = u + 0.01 * n2, v + 0.01 * np.roll(n2, 97, 0)
    for px, py in pts:
        d = np.hypot(wu - px, wv - py).astype(np.float32)
        d2 = np.where(d < d1, d1, np.minimum(d2, d))
        d1 = np.minimum(d1, d)
    crack = smoothstep(0.009, 0.002, d2 - d1) * smoothstep(MUD_RINGS[0] + 0.02, MUD_RINGS[0] + 0.12, rb)
    col = col + (rgb(86, 80, 72) - col) * (crack * 0.6)[..., None]
    hgt = hgt - 1.2 * crack + 0.25 * crust * smoothstep(0.0, 0.04, d2 - d1)
    rough = np.clip(rough + 0.1 * crack, 0, 1)
    # the bubbles, the rings going out from them
    for br, ba, bs in MUD_BUBBLES:
        c = np.array([math.cos(ba), math.sin(ba)]) * br * MUD_K
        d = np.hypot(u - c[0], v - c[1]) / MUD_K
        dome = smoothstep(bs * 0.5, 0.0, d)
        ring = sum(np.exp(-((d - bs * (0.8 + 0.75 * k)) / (0.009 + 0.003 * k)) ** 2) * (1.0 - 0.22 * k) for k in range(4)) * pool
        col = col * (1 + 0.16 * ring - 0.1 * np.roll(ring, 3, 0) + 0.12 * dome)[..., None]
        hgt = hgt + 1.6 * ring + 2.5 * dome
    for _ in range(26):  # where smaller ones burst: pocks
        a, rr = rng.uniform(0, 6.28), rng.uniform(0, MUD_RINGS[0] - 0.08)
        d = np.hypot(u - math.cos(a) * rr * MUD_K, v - math.sin(a) * rr * MUD_K) / MUD_K
        s = rng.uniform(0.008, 0.02)
        pock = np.exp(-(d / s) ** 2) - 0.7 * np.exp(-((d - 1.6 * s) / (0.5 * s)) ** 2)
        col = col * (1 - 0.14 * pock)[..., None]
        hgt = hgt - 1.2 * pock
    th = np.arctan2(v, u)
    edge = 0.955 + 0.03 * np.sin(5 * th + 1.0) * np.sin(3 * th) + 0.02 * n2 + 0.012 * n4  # the outer edge, ragged
    a = smoothstep(edge + 0.012, edge - 0.012, r).astype(np.float32)
    s = _sub(rect)
    cv.rgb[s], cv.a[s], cv.hgt[s], cv.rough[s] = col * a[..., None], a, hgt, rough * a


# ----------------------------------------------------------------------------------------------
# painting: the cards
# ----------------------------------------------------------------------------------------------
def feather(cv, rng, rect, p, a, ln, col, hb=0.0, nl=3.4, twig=TWIG, r=0.75):
    """A shoot in two ranks of needles (redwood; a tangle fern's comb): from p along a."""
    d = _dir(a)
    n = max(2, int(ln / 1.7))
    if twig is not None:
        cv.capsule(p, p + d * ln, 0.6, 0.4, twig, twig, hamp=0.8, rough=0.8, hbase=hb)
    for i in range(n):
        f = (i + 0.5) / n
        q = p + d * ln * f
        l2 = nl * (0.5 + 0.5 * math.sin(math.pi * min(1.0, 0.12 + 0.86 * f)) ** 0.6)
        for sg in (-1, 1):
            e = q + _dir(a + sg * rng.uniform(0.95, 1.3)) * l2
            if _inside(e, rect, 2) and _inside(q, rect, 2):
                c = col(rng)
                cv.capsule(q, e, r, r * 0.6, c, c * 1.1, hamp=0.7, rough=0.5, shade=0.1, hbase=hb + 0.3)


def rw_col(lit):
    return lambda rng: _tri(RW, lit * rng.uniform(0.5, 1.25)) * rng.uniform(0.92, 1.08)


def _spray(cv, rng, rect, p, a, ln, lit, hb, gap=9.0):
    """A redwood branchlet: a twig from p along a, shoots standing off it either side and one at its end."""
    d = _dir(a)
    if not _inside(p + d * ln, rect, 3):
        ln *= 0.6
        if not _inside(p + d * ln, rect, 3):
            return
    cv.capsule(p, p + d * ln, 0.9, 0.5, TWIG * 0.9, TWIG * 1.1, hamp=1.0, rough=0.8, hbase=hb)
    s, sg = gap * 0.5, 1
    while s < ln:
        g = s / ln
        feather(cv, rng, rect, p + d * s, a + sg * rng.uniform(0.6, 0.9), (8 + 0.42 * ln * (1 - g)) * rng.uniform(0.75, 1.1), rw_col(lit), hb)
        sg, s = -sg, s + gap * rng.uniform(0.4, 0.75)
    feather(cv, rng, rect, p + d * ln * 0.9, a + rng.normal(0, 0.15), rng.uniform(10, 15), rw_col(min(1.0, lit + 0.15)), hb + 0.2)


def paint_rw_flat(cv, rng, rect):
    """A redwood bough from above: its branchlets either side of it in one plane, each a flat spray of shoots."""
    centre, heading = bt._spine(rect, rng, 5.0)
    hw = (rect[2] - rect[0]) * 0.5 - 6
    for k in range(48):
        fa, fb = k / 48, (k + 1) / 48
        cv.capsule(centre(fa), centre(fb), 2.6 * (1 - 0.75 * fa), 2.6 * (1 - 0.75 * fb), rgb(74, 50, 36), rgb(104, 72, 50), hamp=1.6, rough=0.85, shade=0.25, hbase=0.5)
    jobs = []
    for k in range(12):
        f = 0.06 + 0.9 * k / 11
        for sg in (-1, 1):
            if rng.random() < 0.16:
                continue
            a0 = 1.15 - 0.45 * f + rng.normal(0, 0.1)
            ln = hw * (min(1.0, 0.45 + 1.6 * f) * (1 - f) ** 0.55 + 0.1) / max(math.sin(a0), 0.4) * rng.uniform(0.6, 1.05)
            jobs.append((f + rng.uniform(-0.02, 0.02), sg, a0, ln))
    order = rng.permutation(len(jobs))
    for n, i in enumerate(order):
        f, sg, a0, ln = jobs[i]
        lit = 0.2 if n < len(jobs) * 0.35 else rng.uniform(0.45, 1.0)
        _spray(cv, rng, rect, centre(f), heading(f) + sg * a0, ln, lit, 0.0 if lit < 0.3 else 1.0)
    _spray(cv, rng, rect, centre(0.9), heading(0.95), (rect[3] - rect[1]) * 0.08, 0.9, 1.2)


def paint_rw_side(cv, rng, rect, drop):
    """A redwood bough from the side, the trunk at the cell's left edge: sweeping down and out, its end lifting,
    the sprays hanging from it in thin layers, light between them."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    p0 = np.array([rect[0] + 3.0, rect[1] + RW_ATTACH * h])
    r = w - 30
    p1 = p0 + np.array([r * 0.45, drop * r * 0.75])
    p2 = p0 + np.array([r, drop * r])
    pts = [(1 - t) ** 2 * p0 + 2 * t * (1 - t) * p1 + t * t * p2 for t in np.linspace(0, 1, 33)]
    m = len(pts) - 1
    for j in range(m):
        cv.capsule(pts[j], pts[j + 1], 2.4 * (1 - 0.7 * j / m), 2.4 * (1 - 0.7 * (j + 1) / m), rgb(70, 48, 36), rgb(100, 70, 50), hamp=1.6, rough=0.85, shade=0.25, hbase=0.6)
    room = rect[3] - 6 - max(p[1] for p in pts)
    for layer in range(2):
        for j in range(2, m + 1):
            f = j / m
            for _ in range(2):
                if rng.random() < 0.5:
                    continue
                a = math.pi / 2 + rng.uniform(0.15, 1.15) if rng.random() < 0.8 else math.pi / 2 - rng.uniform(0.0, 0.5)  # out and down; a few out and up
                ln = min(room / max(-math.cos(a), 0.3), 18 + 0.2 * w * math.sin(math.pi * min(1.0, 0.2 + 0.8 * f)) ** 0.8) * rng.uniform(0.5, 1.0)
                lit = rng.uniform(0.05, 0.3) if layer == 0 else rng.uniform(0.4, 1.0)
                _spray(cv, rng, rect, pts[j] + rng.normal(0, 1.5, 2), a, ln, lit, float(layer), gap=10.0)
    for da in (-0.4, 0.1, 0.5):
        _spray(cv, rng, rect, pts[-1], math.pi / 2 + da, rng.uniform(16, 24), 0.9, 1.5)


def paint_rad_tuft(cv, rng, rect):
    """A radiata's branch end: stout twigs fanning up from the cell's foot, each ending in dense brushes of long
    dark needles."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 3.0])
    tufts = []
    for k in range(9):
        a = (k - 4) / 4 * 1.3 + rng.normal(0, 0.08)
        ln = min(h * rng.uniform(0.5, 0.72), (w * 0.5 - 20) / max(abs(math.sin(a)), 0.2))
        end, mid = foot + _dir(a) * ln, foot + _dir(a * 0.7) * ln * 0.55
        _twig(cv, rng, foot, mid, 4.0, 2.6, rgb(70, 54, 42), rgb(110, 84, 60), wig=0.03)
        _twig(cv, rng, mid, end, 2.6, 1.5, rgb(88, 66, 46), rgb(124, 92, 62), wig=0.04)
        tufts += [(end, a, rng.uniform(15, 20)), (mid + rng.normal(0, 3, 2), a + rng.normal(0, 0.5), rng.uniform(13, 17))]
        for _ in range(4):
            tufts.append((_mix(mid, end, rng.uniform(0.1, 1.0)) + rng.normal(0, 8, 2), a + rng.normal(0, 0.6), rng.uniform(12, 17)))
    tufts.sort(key=lambda q: -q[0][1])  # the lowest first: the upper ones stand before them
    for i, (p, a, r) in enumerate(tufts):
        lit = float(np.clip(0.2 + 0.65 * (foot[1] - p[1]) / h + rng.normal(0, 0.15), 0, 1))
        for layer in range(2):
            for _ in range(60):
                q = p + _dir(a * 0.5 + rng.normal(0, 1.15)) * r * rng.uniform(0.5, 1.0)
                if not _inside(q, rect, 3):
                    continue
                c = _tri(RAD, lit * (0.4 if layer == 0 else 1.0) * rng.uniform(0.5, 1.2)) * rng.uniform(0.9, 1.1)
                cv.capsule(p + rng.normal(0, 1.2, 2), q, 0.8, 0.45, c * 0.85, c * 1.1, hamp=0.9, rough=0.5, shade=0.12, hbase=0.5 * i / len(tufts) + layer)
        if rng.random() < 0.3:  # a cone, or last year's brown needles
            cv.capsule(p, p + _dir(a + 2.6) * 4, 2.2, 1.6, rgb(108, 84, 56), rgb(132, 104, 70), hamp=1.5, rough=0.8, hbase=1.8)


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
                                                                            / (np.array([rect[2] - rect[0], rect[3] - rect[1]]) / 2 - np.array([st.get("inset", 3), 3])))) > 1):
            break
        if st.get("dome") and np.hypot((q[0] - (rect[0] + rect[2]) / 2) / ((rect[2] - rect[0]) / 2 - 9), (rect[3] - q[1]) / (rect[3] - rect[1] - 10)) > 1:
            break
        segs.append((p, q, max(w * (1 - 0.55 * f), st["wmin"]), max(w * (1 - 0.55 * (i + 1) / steps), st["wmin"]), depth))
        if depth < len(st["branch"]) and i >= st["first"] and rng.random() < st["branch"][depth]:
            sg = 1 if rng.random() < 0.5 else -1
            _grow(rng, rect, q.copy(), a + sg * rng.uniform(*st["fork"]), ln * (1 - f) * rng.uniform(0.5, 0.85) + st["extra"], max(w * 0.62, st["wmin"]),
                  depth + 1, st, segs, tips)
        p = q
    tips.append((p, a, depth))


KN_TWIG = dict(step=6.0, wig=0.14, droop=0.0, margin=5, inset=11, wmin=1.0, branch=(0.6, 0.5, 0.34), first=1, fork=(0.3, 0.8), extra=8.0, oval=True)
GK_TWIG = dict(step=6.0, wig=0.2, droop=-0.03, margin=5, wmin=1.0, branch=(0.6, 0.5, 0.3), first=1, fork=(0.3, 0.9), extra=8.0, oval=False, dome=True)


def kn_leaves(cv, rng, rect, p, a, n, spread, lit):
    """Kanuka's tiny leaves about p: a soft wisp."""
    for _ in range(n):
        q = p + rng.normal(0, spread, 2)
        e = q + _dir(a + rng.normal(0, 0.9)) * rng.uniform(2.0, 3.8)
        if _inside(e, rect, 2) and _inside(q, rect, 2):
            c = _tri(KAN, lit * rng.uniform(0.4, 1.3)) * rng.uniform(0.92, 1.08)
            cv.capsule(q, e, 0.72, 0.42, c, c * 1.08, hamp=0.6, rough=0.55, shade=0.1, hbase=0.5 + lit)


def paint_kanuka(cv, rng, rect, starts, st, dead=()):
    """Kanuka: fine forking twigs from `starts` (point, bearing, length, width), wisps of tiny leaves along the
    finer ones and at every end; those numbered in `dead` bare and grey."""
    for k, (p, a, ln, w) in enumerate(starts):
        segs, tips = [], []
        _grow(rng, rect, np.array(p, float), a, ln, w, 0, st, segs, tips)
        gone = k in dead
        for p0, q, w0, w1, depth in segs:
            c = _mix(rgb(120, 116, 110), rgb(168, 164, 156), rng.random()) if gone else _mix(rgb(72, 58, 46), rgb(120, 100, 80), rng.random())
            cv.capsule(p0, q, w0 * 0.5, w1 * 0.5, c * 0.9, c, hamp=1.2, rough=0.8, shade=0.25, hbase=1 - 0.3 * depth)
        if gone:
            continue
        top = rect[1] + 0.3 * (rect[3] - rect[1])
        for p0, q, w0, w1, depth in segs:
            if depth >= 1:
                kn_leaves(cv, rng, rect, (p0 + q) / 2, math.atan2(q[0] - p0[0], -(q[1] - p0[1])), 3, 3.0, 0.3 + 0.3 * rng.random())
        for p0, a0, depth in tips:
            kn_leaves(cv, rng, rect, p0, a0, 11, 5.0, float(np.clip(0.75 - 0.5 * (p0[1] - top) / (rect[3] - rect[1]) + rng.normal(0, 0.15), 0.2, 1)))


def comb(cv, rng, rect, pts, hw, col, step=3.0, lw=3.0, ang=1.4, hb=0.0, rib=None, prof=None):
    """A once-divided frond along the path `pts`: pinnae standing off it either side, `hw` long at their longest."""
    pts = [np.array(p, float) for p in pts]
    seg = [float(np.linalg.norm(b - a)) for a, b in zip(pts, pts[1:])]
    total = sum(seg)
    prof = prof or (lambda f: 0.12 + 0.88 * math.sin(math.pi * f ** 0.8) ** 0.7)
    if rib is not None:
        for i, (a, b) in enumerate(zip(pts, pts[1:])):
            cv.capsule(a, b, 1.1 * (1 - 0.6 * i / len(seg)), 1.1 * (1 - 0.6 * (i + 1) / len(seg)), rib, rib, hamp=1.2, rough=0.7, hbase=hb + 0.2)
    s = step
    while s < total:
        t, i = s, 0
        while t > seg[i]:
            t -= seg[i]
            i += 1
        q = pts[i] + (pts[i + 1] - pts[i]) * t / seg[i]
        d = pts[i + 1] - pts[i]
        ta = math.atan2(d[0], -d[1])
        ln = hw * prof(s / total)
        for sg in (-1, 1):
            a = ta + sg * (ang + rng.normal(0, 0.06))
            if _inside(q + _dir(a) * ln, rect, 2) and _inside(q, rect, 2):
                cv.leaf(q, a, ln * rng.uniform(0.9, 1.05), lw, col(rng), hamp=1.0, rough=0.5, shade=0.2, rib=0.15)
        s += step


def cf_col(shade=1.0):
    return lambda rng: _mix(rgb(84, 122, 36), rgb(158, 180, 66), rng.random() ** 1.1) * shade * rng.uniform(0.93, 1.07)


def tg_col(rng):
    if rng.random() < 0.14:
        return _mix(rgb(124, 72, 38), rgb(176, 112, 60), rng.random())  # dead: rust
    return _mix(rgb(98, 132, 42), rgb(172, 188, 80), rng.random()) * rng.uniform(0.93, 1.07)


def paint_crown_frond(cv, rng, rect):
    """A crown fern's frond: once divided, a close comb of narrow pinnae, longest above its middle and dwindling
    down to its foot; a short dark stalk."""
    cx, by, top = (rect[0] + rect[2]) * 0.5, rect[3] - 3, rect[1] + 5
    amp = rng.uniform(-2, 2)
    pts = [(cx + amp * math.sin(3.0 * f) * f, by + (top - by) * f) for f in np.linspace(0, 1, 25)]
    cv.capsule(pts[0], pts[3], 1.6, 1.3, rgb(60, 44, 30), rgb(92, 80, 44), hamp=1.5, rough=0.7, hbase=0.4)
    comb(cv, rng, rect, pts[1:], (rect[2] - rect[0]) * 0.5 - 3, cf_col(), step=4.4, lw=4.0, ang=1.45, rib=rgb(112, 124, 54),
         prof=lambda f: 0.1 + 0.9 * math.sin(math.pi * min(1.0, f * 1.04) ** 0.62) ** 0.75)


def _arch(foot, a0, a1, ln, n=14):
    """A frond's path from `foot`: setting out at bearing a0 and arching over to a1."""
    pts, p = [np.array(foot, float)], np.array(foot, float)
    for i in range(n):
        p = p + _dir(_mix(a0, a1, ((i + 0.5) / n) ** 1.5)) * ln / n
        pts.append(p.copy())
    return pts


def paint_crown_side(cv, rng, rect):
    """A crown fern from the side (far twin): a shuttlecock of stiff fronds, the outer ones arching over."""
    foot = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - 4.0])
    h, w = rect[3] - rect[1], rect[2] - rect[0]
    jobs = [(a, rng.random()) for a in np.linspace(-1.2, 1.2, 15)]
    for k, (a, z) in enumerate(sorted(jobs, key=lambda j: j[1])):
        a += rng.normal(0, 0.06)
        ln = min(h * 0.86, (w * 0.5 - 8) / max(abs(math.sin(a * 1.15)), 0.3) * 1.05) * rng.uniform(0.85, 1.0)
        pts = [p for p in _arch(foot + (rng.normal(0, 2), 0), a * 0.42, a * 1.5, ln) if _inside(p, rect, 4)]
        if len(pts) > 3:
            comb(cv, rng, rect, pts, 9.0 * rng.uniform(0.6, 1.0), cf_col(0.62 + 0.38 * k / 14), step=3.2, lw=3.0, ang=1.3, hb=k / 14, rib=rgb(104, 116, 50))
    cv.capsule(foot + (0, 2), foot - (0, 6), 5.0, 4.0, rgb(48, 36, 26), rgb(76, 58, 40), hamp=2.0, rough=0.9, hbase=1.0)


def _fork(cv, rng, rect, c, a, ln, hb, n=4, fan=2.6):
    """A tangle fern's frond end at c: `n` comb pinnae forking from it about bearing a."""
    for k in range(n):
        b = a + (k - (n - 1) / 2) / max(n - 1, 1) * fan + rng.normal(0, 0.15)
        l2 = ln * rng.uniform(0.7, 1.05)
        if _inside(c + _dir(b) * l2, rect, 3):
            feather(cv, rng, rect, c, b, l2, tg_col, hb, nl=4.2, twig=rgb(104, 84, 44), r=0.8)


def paint_tangle_top(cv, rng, rect):
    """Tangle fern looked down on: wiry stems forking and forking again, a star of combs at each fork, tier over tier."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    c0 = np.array([rect[0] + w / 2, rect[1] + h / 2])
    nodes = [c0 + np.array([math.cos(a), math.sin(a)]) * np.array([w, h]) * 0.5 * math.sqrt(rng.uniform(0.0, 0.72)) for a in rng.uniform(0, 6.28, 34)]
    for i, p in enumerate(nodes):
        q = nodes[int(rng.integers(len(nodes)))]
        if np.linalg.norm(p - q) < 50:
            cv.capsule(p, q, 0.7, 0.7, rgb(92, 66, 40), rgb(118, 88, 52), hamp=0.8, rough=0.7)
    for i, p in enumerate(nodes):
        _fork(cv, rng, rect, p, rng.uniform(0, 6.28), rng.uniform(15, 24), i / len(nodes), n=int(rng.integers(4, 7)), fan=5.2)


def paint_tangle_side(cv, rng, rect):
    """The mat from the side: wiry stalks standing in a low dome, each carrying its forked combs spread level
    and drooping at their ends, tier over tier."""
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    cx, by = rect[0] + w / 2, rect[3] - 3
    nodes = []
    for _ in range(40):
        xn = rng.uniform(-0.86, 0.86)
        y = rng.uniform(0.15, 1.0) * (h - 16) * (1 - abs(xn) ** 2.4) ** 0.6
        nodes.append((y, xn))
    for y, xn in sorted(nodes):
        p = np.array([cx + xn * (w / 2 - 8), by - y])
        if rng.random() < 0.5:
            cv.capsule((p[0] + rng.normal(0, 4), by), p, 0.5, 0.45, rgb(86, 62, 38), rgb(116, 88, 50), hamp=0.8, rough=0.7)
        for sg in (-1, 1):
            _fork(cv, rng, rect, p, sg * rng.uniform(1.3, 1.8), rng.uniform(14, 22), y / h, n=2, fan=0.7)


def paint_frond(cv, seed, rect, col, rib, stalk, f0=0.12, npair=30, pin=(1.36, 0.5), step=4.2, pn0=9.0, lw=0.52, dead=False, rw=(6.5, 1.3),
                rough=0.5, scales=None):
    """A tree fern's frond from above: twice divided, each pinna a row of small blunt leaflets either side of its
    own rib; bare stalk for `f0` of its length. The same seed paints the same frond (the silver underside of a
    green one: only `col`, `rib` and `stalk` differ). Dead: brown, the pinnae fallen in."""
    rng = np.random.default_rng(seed)
    centre, heading = bt._spine(rect, rng, 4.0)
    hw = (rect[2] - rect[0]) * 0.5 - 6
    for k in range(npair):
        f = f0 + (0.99 - f0) * k / (npair - 1)
        p, ta = centre(f), heading(f)
        g = (f - f0) / (0.99 - f0)
        pl = hw * (1.1 * (1 - 0.6 * f) if dead else (0.5 + 0.5 * float(smoothstep(0.0, 0.32, g))) * (1 - g ** 2.0) ** 0.75) + 3
        for sg in (-1, 1):
            r1, r2, r3 = rng.random(), rng.normal(), rng.random()
            c0 = col(rng)
            if dead and r1 < 0.12:
                continue
            a = ta + sg * ((0.8 - 0.25 * f + 0.16 * r2) if dead else (pin[0] - pin[1] * f + 0.04 * r2))
            ln = pl * (0.92 + 0.13 * r3) * ((0.7 + 0.3 * r1) if dead else 1.0)
            e = p + _dir(a) * ln
            cv.capsule(p, e, 1.1, 0.5, rib, rib, hamp=1.2, rough=0.7)
            s = step * 0.9
            while s < ln:
                g = s / ln
                q = p + _dir(a) * s
                pn = (pn0 * (1 - g) ** 0.7 + 2.2) * (0.55 + 0.45 * min(1.0, ln / 50)) * (0.8 if dead else 1.0)
                for s2 in (-1, 1):
                    j1, j2 = rng.normal(0, 0.06), rng.normal(0, 0.06)
                    la = a + s2 * ((0.8 if dead else 1.1) + j1)
                    if _inside(q + _dir(la) * pn, rect, 3):
                        cv.leaf(q, la, pn, max(3.0, pn * lw) * (0.8 if dead else 1.0), c0 * (1 + j2), hamp=1.0, rough=rough, shade=0.2, rib=0.1)
                s += step
            if _inside(e, rect, 5):
                cv.leaf(e - _dir(a) * 3, a, 6, 3.4, c0, hamp=1.0, rough=rough)
    bt._rachis(cv, centre, rw[0], rw[1], stalk)
    if scales is not None:  # the scales on the stalk's foot
        for _ in range(24):
            p = centre(rng.uniform(0.0, f0)) + rng.normal(0, 1.4, 2)
            cv.capsule(p, p + _dir(rng.normal(0, 0.8)) * 4, 0.9, 0.5, scales * 0.85, scales * 1.1, hamp=0.6, rough=0.8, hbase=1.6)


def _green(dark, light):
    return lambda rng: _mix(dark, light, rng.random() ** 1.2) * rng.uniform(0.94, 1.06)


def build_textures():
    rng = np.random.default_rng(9101)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_bark(cv, rng, RW_BARK, rgb(48, 27, 20), rgb(114, 65, 44), rgb(164, 106, 74), 1.5, 0, 0.62, warm=rgb(138, 80, 50))
    s = _sub(RW_BARK)  # weathered grey on the ridges' faces here and there
    g = smoothstep(0.6, 1.8, _noise(rng, RW_BARK, 2.2, 1, sy=0.3))[..., None] * smoothstep(0.0, 1.0, cv.hgt[s])[..., None] * 0.45
    cv.rgb[s] = cv.rgb[s] + (rgb(150, 128, 112) - cv.rgb[s]) * g
    paint_bark(cv, rng, RP_BARK, rgb(36, 29, 26), rgb(98, 82, 70), rgb(146, 128, 110), 2.0, 0, 0.66, warm=rgb(118, 88, 66), plates=0.45)
    paint_bark(cv, rng, KN_BARK, rgb(66, 54, 46), rgb(140, 122, 104), rgb(192, 176, 156), 1.1, 0.15, 0.42, warm=rgb(154, 116, 86))
    paint_bark(cv, rng, DEAD, rgb(80, 78, 76), rgb(140, 138, 136), rgb(184, 182, 180), 3.0, 0.3, 0.5, warm=rgb(140, 128, 114))
    paint_stub_trunk(cv, rng, PG_TRUNK, (rgb(24, 16, 12), rgb(62, 42, 30), rgb(98, 72, 50)), 34, 3, (rgb(118, 96, 72), rgb(168, 148, 118)), 1.0, moss=rgb(60, 62, 36))
    paint_stub_trunk(cv, rng, WK_TRUNK, (rgb(16, 11, 9), rgb(50, 32, 22), rgb(94, 60, 36)), 22, 3, (rgb(30, 22, 18), rgb(62, 44, 30)), 1.15, moss=rgb(86, 50, 28))
    paint_hex_trunk(cv, rng, MK_TRUNK)
    paint_mud(cv, rng, MUD)
    paint_crown_frond(cv, rng, CF_FROND)
    for i, (top, under) in enumerate(zip(PG_FROND, PG_UNDER)):
        paint_frond(cv, 9111 + i, top, _green(rgb(24, 56, 26), rgb(74, 116, 44)), rgb(70, 96, 44),
                    lambda f: _mix(rgb(96, 88, 66), rgb(84, 110, 50), float(smoothstep(0.08, 0.3, f))), scales=rgb(150, 112, 70))
        paint_frond(cv, 9111 + i, under, _green(rgb(170, 188, 182), rgb(232, 238, 232)), rgb(150, 164, 140),
                    lambda f: _mix(rgb(168, 160, 138), rgb(176, 188, 160), float(smoothstep(0.08, 0.3, f))), rough=0.7, scales=rgb(170, 150, 120))
    paint_frond(cv, 9121, WK_FROND, _green(rgb(20, 46, 22), rgb(60, 96, 38)), rgb(66, 84, 40),
                lambda f: _mix(rgb(52, 34, 22), rgb(70, 88, 40), float(smoothstep(0.1, 0.35, f))), f0=0.1, pin=(1.2, 0.45), pn0=7.5, lw=0.42, step=4.0,
                scales=rgb(96, 58, 32))
    paint_frond(cv, 9122, WK_DEAD, lambda rng: _mix(rgb(88, 58, 34), rgb(154, 112, 70), rng.random()) * rng.uniform(0.9, 1.05), rgb(104, 78, 50),
                lambda f: _mix(rgb(70, 46, 28), rgb(120, 90, 58), f), dead=True, npair=26, rough=0.65)
    paint_frond(cv, 9123, MK_FROND, _green(rgb(26, 62, 28), rgb(86, 130, 48)), rgb(44, 54, 34),
                lambda f: _mix(rgb(16, 15, 15), rgb(46, 58, 34), float(smoothstep(0.45, 0.9, f))), f0=0.2, npair=22, step=3.8, pn0=6.0, lw=0.42, rw=(9.0, 1.6))
    for rect, drop in zip(RW_SIDE, RW_DROP):
        paint_rw_side(cv, rng, rect, drop)
    for rect in RW_FLAT:
        paint_rw_flat(cv, rng, rect)
    for rect in RP_TUFTS:
        paint_rad_tuft(cv, rng, rect)
    for rect in KN_SPRAYS:
        foot = ((rect[0] + rect[2]) * 0.5, rect[3] - 3.0)
        h = rect[3] - rect[1]
        paint_kanuka(cv, rng, rect, [(foot, a + rng.normal(0, 0.08), h * rng.uniform(0.7, 0.95), 3.6) for a in (-0.7, -0.25, 0.2, 0.65)], KN_TWIG)
    r = GK_SIDE[0]  # the mat: wiry stems sprawling either way from its middle, their ends turning up
    foot = ((r[0] + r[2]) * 0.5, r[3] - 3.0)
    paint_kanuka(cv, rng, r, [((foot[0] + rng.normal(0, 6), foot[1]), a, (r[2] - r[0]) * rng.uniform(0.3, 0.52), 3.2)
                              for a in (-1.45, -1.25, -1.0, -0.6, -0.2, 0.25, 0.6, 1.0, 1.25, 1.45, -1.35, 1.38)], GK_TWIG, dead=(10, 11))
    r = GK_SIDE[1]  # the bush: a stunted dome
    foot = ((r[0] + r[2]) * 0.5, r[3] - 3.0)
    paint_kanuka(cv, rng, r, [((foot[0] + rng.normal(0, 4), foot[1]), a, (r[3] - r[1]) * rng.uniform(0.55, 0.85) / max(math.cos(a), 0.62), 4.0)
                              for a in (-1.2, -0.95, -0.65, -0.35, -0.1, 0.15, 0.4, 0.7, 0.95, 1.2, -0.8, 1.05)], dict(KN_TWIG, oval=False, dome=True), dead=(10, 11))
    paint_tangle_top(cv, rng, TG_TOP)
    paint_tangle_side(cv, rng, TG_SIDE)
    paint_crown_side(cv, rng, CF_SIDE)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def _hz(az):
    return np.array([math.cos(az), 0.0, math.sin(az)])


def trunk(mb, at, ys, rad, sides, rect, vper, rep=1, flare=None, v0=0.0):
    """An upright trunk through at(y) at the heights `ys`, rad(y) thick; the strip goes `rep` times round it (the
    sides a multiple of that) and once up every `vper` metres, there and back; `flare(a, y)` swells it by bearing
    (buttresses). Its lowest ring lies on the ground."""
    x0, y0, x1, y1 = rect[0] + 1.0, rect[1] + 2.0, rect[2] - 1.0, rect[3] - 2.0
    assert sides % rep == 0
    rings = []
    for i, y in enumerate(ys):
        m = ((v0 + y) / vper) % 2.0
        v = (y1 - (y1 - y0) * (m if m <= 1 else 2 - m)) / SIZE
        ids, nr = [], []
        for j in range(sides):
            a = 2 * math.pi * j / sides
            d = np.array([math.cos(a), 0.0, -math.sin(a)])
            p = at(y) + d * rad(y) * (flare(a, y) if flare else 1.0)
            if i == 0:
                p[1] = 0.0
            ids.append(mb.vert(p))
            nr.append(d)
        rings.append((ids, nr, v))
    for (ia, na, va), (ib, nb, vb) in zip(rings, rings[1:]):
        for j in range(sides):
            k = (j + 1) % sides
            fa = (j * rep % sides) / sides
            ua, ub = (x0 + (x1 - x0) * fa) / SIZE, (x0 + (x1 - x0) * (fa + rep / sides)) / SIZE
            mb.tri((ia[j], ia[k], ib[k]), ((ua, va), (ub, va), (ub, vb)), (na[j], na[k], nb[k]))
            mb.tri((ia[j], ib[k], ib[j]), ((ua, va), (ub, vb), (ua, vb)), (na[j], nb[k], nb[j]))


def build_redwood(seed, size, dia, nbranch):
    """A coast redwood: the trunk flared and buttressed at its foot, clear for more than half its height but for a
    few dead stubs; above, short boughs sweeping down, each a card of it from the side and one of its flat sprays
    from above, bent over; a spire of the same at its top."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    lean = rng.normal(0, 0.003, 3) * np.array([1, 0, 1])
    at = lambda y: lean * y + UP * y
    r0 = dia / 2
    rad = lambda y: r0 * ((0.6 + 0.4 * math.exp(-y / 1.3)) * (1 - 0.9 * (y / height) ** 1.15)) + 0.03
    ph = rng.uniform(0, 6.28, 2)
    flare = lambda a, y: 1 + (0.15 * math.sin(5 * a + ph[0]) + 0.08 * math.sin(3 * a + ph[1])) * math.exp(-y / 0.9)
    v0 = rng.uniform(0, 20)
    trunk(mb, at, [0.0, 0.5, 1.4, 3.2, 0.22 * height], rad, 10, RW_BARK, 12.0, RW_REP, flare, v0)
    trunk(mb, at, [f * height for f in (0.22, 0.42, 0.6, 0.76, 0.9, 0.985)], rad, 8, RW_BARK, 12.0, 4, None, v0)
    cb = 0.55 * height
    cn = lambda p: unit(unit(np.array([p[0], 0.0, p[2]]) + 1e-6) * 0.7 + UP * 0.6)
    az = rng.uniform(0, 6.28)
    for k in range(nbranch):
        t = ((k + rng.uniform(0, 1)) / nbranch) ** 0.9
        y = cb + (0.97 * height - cb) * t
        az += 2.39996 + rng.normal(0, 0.3)
        L = (R * (min(1.0, 0.7 + 1.5 * t) * (1 - t ** 1.6) ** 0.8) + 0.9) * rng.uniform(0.55, 1.0)
        c = 0 if rng.random() < 0.75 - 0.6 * t else 1  # the steeper low down
        rect = RW_SIDE[c]
        along, foot = _hz(az), at(y)
        hd = L * (rect[3] - rect[1]) / (rect[2] - rect[0]) * 1.08
        top = foot + UP * hd * RW_ATTACH
        roll = np.cross(along, UP) * hd * rng.normal(0, 0.14)
        pts = [top - UP * hd + roll, top - UP * hd + along * L + roll, top + along * L, top]
        bu.quad_out(mb, pts, [cell_uv(rect, 0, 0), cell_uv(rect, 1, 0), cell_uv(rect, 1, 1), cell_uv(rect, 0, 1)], cn)
        flat = RW_FLAT[int(rng.integers(2))]
        el = math.atan(RW_DROP[c] * 0.75) + rng.normal(0, 0.06)
        ax = along * math.cos(el) - UP * math.sin(el)
        side = unit(np.cross(ax, UP) + UP * rng.normal(0, 0.2))
        card(mb, rng, foot + along * rad(y) * 0.5, ax, side, L * 0.98, L * 0.98 * (flat[2] - flat[0]) / (flat[3] - flat[1]) * 1.15, flat, cn,
             bend=rng.uniform(0.15, 0.4), bend_dir=unit(-UP + along * 0.2))
    a0 = rng.uniform(0, math.pi)
    for k in range(2):  # the leader
        s = 0.05 * height + 1.0
        card(mb, rng, at(height - s), UP, _hz(a0 + k * math.pi / 2), s, s * 0.52, RW_FLAT[k], cn)
    for k in range(5):  # dead stubs below the crown
        y = height * rng.uniform(0.3, 0.56)
        out = _hz(az + 1.9 * k + rng.normal(0, 0.3))
        a, L = at(y) + out * rad(y) * 0.7, rng.uniform(0.7, 1.9)
        tube(mb, [a, a + out * L * 0.6 - UP * L * 0.12, a + out * L - UP * L * rng.uniform(0.25, 0.5)], [0.05, 0.035, 0.012], 3, DEAD, 1.6)
    return fit(mb, size)


def _tuft(mb, rng, c, s, cn):
    """A pine's needle tufts about c: two upright cards crossing and one lying nearly level, for whoever looks up
    into the crown."""
    rect = RP_TUFTS[int(rng.integers(2))]
    w = s * (rect[2] - rect[0]) / (rect[3] - rect[1])
    a = rng.uniform(0, math.pi)
    for k in range(2):
        card(mb, rng, c - UP * s * 0.42, unit(UP + rng.normal(0, 0.1, 3)), _hz(a + k * math.pi / 2 + rng.normal(0, 0.2)), s, w, rect, cn)
    az = rng.uniform(0, 6.28)
    tl = math.radians(rng.uniform(12, 30))
    u = _hz(az) * math.cos(tl) + UP * math.sin(tl)
    card(mb, rng, c - u * s * 0.5 + UP * s * 0.05, u, _hz(az + math.pi / 2), s, w, RP_TUFTS[int(rng.integers(2))], cn)


def build_radpine(seed, size, nlimb, ntop):
    """A plantation radiata: a straight trunk pruned for half its height (a few stubs left), heavy limbs lifting
    out of it above, needle tufts at their ends and along them: a dense, uneven crown."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    sway = [rng.normal(0, 0.004 * height, 3) * np.array([1, 0, 1]) for _ in range(2)]
    at = lambda y: UP * y + sway[0] * math.sin(math.pi * y / height) + sway[1] * (y / height) ** 2
    r0 = 0.0085 * height + 0.07
    rad = lambda y: r0 * (0.8 + 0.2 * math.exp(-y / 0.8)) * (1 - 0.86 * (y / height) ** 1.2) + 0.02
    trunk(mb, at, [f * height for f in (0.0, 0.03, 0.28, 0.52, 0.72, 0.87, 0.97)], rad, 6, RP_BARK, 9.0, RP_REP, None, rng.uniform(0, 9))
    cb = 0.5 * height
    centre = at(0.78 * height)
    cn = lambda p: unit(unit(np.asarray(p) - centre) * 0.75 + UP * 0.55)
    s0 = 0.34 * R + 1.2
    az = rng.uniform(0, 6.28)
    for k in range(nlimb):
        u = (k + rng.uniform(0.1, 0.9)) / nlimb
        y = cb + (0.93 * height - cb) * u
        az += 2.39996 + rng.normal(0, 0.3)
        L = (R * (0.5 + 0.5 * math.sin(math.pi * (0.22 + 0.68 * u)) ** 0.8) - s0 * 0.3) * rng.uniform(0.8, 1.05)
        out = _hz(az)
        a = at(y)
        e = a + out * L + UP * L * rng.uniform(0.35, 0.8)  # upswept
        m = (a + e) / 2 - UP * L * rng.uniform(0.08, 0.2) + rng.normal(0, 0.05 * L, 3)
        r = rad(y) * 0.5 + 0.02
        tube(mb, [a, m, e], [r, r * 0.7, r * 0.3], 4, RP_BARK, 3.0, v0=rng.uniform(0, 3))
        _tuft(mb, rng, e + UP * s0 * 0.1, s0 * rng.uniform(0.9, 1.2), cn)
        _tuft(mb, rng, m + UP * s0 * 0.34 + rng.normal(0, 0.2, 3), s0 * rng.uniform(0.8, 1.05), cn)
        if rng.random() < 0.5:
            _tuft(mb, rng, _mix(a, m, 0.6) + UP * s0 * 0.3 + rng.normal(0, 0.3, 3), s0 * rng.uniform(0.7, 0.9), cn)
    for k in range(ntop):
        _tuft(mb, rng, at(height * (0.9 + 0.075 * k / max(1, ntop - 1))) + _hz(k * 2.4) * R * 0.16 * (ntop - 1 - k) / ntop, s0 * rng.uniform(0.85, 1.05), cn)
    for k in range(5):  # the pruned limbs' stubs, and a dead limb or two under the crown
        y = height * rng.uniform(0.3, 0.5)
        out = _hz(az + 1.7 * k + rng.normal(0, 0.3))
        a, L = at(y), rng.uniform(0.4, 1.6)
        tube(mb, [a, a + out * L * 0.55 + UP * L * 0.02, a + out * L - UP * L * rng.uniform(0.0, 0.3)], [0.05, 0.035, 0.014], 3, DEAD, 1.6)
    return fit(mb, size)


def frond(mb, rng, p0, az, el0, drop, L, w, rect, cn, nseg=3, twist=0.0, roll=0.0, fold=0.0, under=None, gap=0.04):
    """A frond on a strip of `nseg` quads (with `fold`, its two halves a strip each, hanging from the midrib by that
    angle: a roof): from p0 out
    along `az`, setting out at elevation el0 and falling over by `drop` along its length. `under`: a second strip
    `gap` beneath it carrying that cell (the frond's underside)."""
    out, tang = _hz(az), np.array([-math.sin(az), 0, math.cos(az)])
    p, rows = np.array(p0, float), []
    for s in range(nseg + 1):
        f = s / nseg
        e = el0 - drop * f ** 1.3
        d = out * math.cos(e) + UP * math.sin(e)
        r = roll + twist * f
        side = tang * math.cos(r) + np.cross(d, tang) * math.sin(r)
        rows.append((p.copy(), side * w, f, np.cross(d, side)))  # (the last: the frond's underside's way)
        if s < nseg:
            e = el0 - drop * ((s + 0.5) / nseg) ** 1.3
            p = p + (out * math.cos(e) + UP * math.sin(e)) * L / nseg
    u = (0.0, 1.0) if rng.random() < 0.5 else (1.0, 0.0)
    k = math.cos(fold) * 0.5
    for cell, off in ((rect, 0.0),) + (((under, gap),) if under else ()):
        for (ca, sa, fa, da), (cb, sb, fb, db) in zip(rows, rows[1:]):
            ha, hb = da * (w * 0.5 * math.sin(fold)), db * (w * 0.5 * math.sin(fold))
            if not fold:  # flat: one quad across it
                pts = [ca - sa * 0.5 + da * off, ca + sa * 0.5 + da * off, cb + sb * 0.5 + db * off, cb - sb * 0.5 + db * off]
                uv = [cell_uv(cell, u[0], fa), cell_uv(cell, u[1], fa), cell_uv(cell, u[1], fb), cell_uv(cell, u[0], fb)]
                mb.quad(pts, uv, [cn(q) for q in pts])
                continue
            for i in (0, 1):
                sg = 2 * i - 1
                pts = [ca + da * off, ca + sg * sa * k + ha + da * off, cb + sg * sb * k + hb + db * off, cb + db * off]
                uv = [cell_uv(cell, 0.5, fa), cell_uv(cell, u[i], fa), cell_uv(cell, u[i], fb), cell_uv(cell, 0.5, fb)]
                mb.quad(pts, uv, [cn(q) for q in pts])


def build_treefern(seed, size, cy, lean, nfr, L, el, drop, bark, r, cells, under=None, wide=1.35, nseg=3, skirt=0, young=0.72, vper=2.0, rep=FERN_REP,
                   fold=(16, 26)):
    """A tree fern: a slender trunk, thicker at its foot with roots, a little crooked, to its crown at `cy`; `nfr`
    fronds arching out of it (with `under`, each has its silver underside); `skirt` dead ones hanging down the
    trunk under them."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    bow = rng.normal(0, 0.03 * cy, 3) * np.array([1, 0, 1])
    lv = _hz(rng.uniform(0, 6.28)) * lean
    at = lambda y: UP * y + lv * (y / cy) ** 1.5 + bow * math.sin(math.pi * min(y / cy, 1.0))
    rad = lambda y: r * (1 + 0.7 * math.exp(-y / 0.35)) * (1.0 if y < cy else 0.35)
    trunk(mb, at, [0.0, 0.3, cy * 0.35, cy * 0.7, cy, cy + 0.14], rad, 6, bark, vper, rep, None, rng.uniform(0, 2))
    top = at(cy)
    cn = bt._crown_normal(top + UP * 0.2)
    aspect = lambda q: (q[2] - q[0]) / (q[3] - q[1])
    for az, el0, dr, ln, t in bt.crown_fronds(rng, nfr, el, drop, L, young=young):
        i = int(rng.integers(len(cells)))
        frond(mb, rng, top + UP * 0.05, az, el0, dr, ln, ln * aspect(cells[i]) * wide, cells[i], cn, nseg, twist=rng.normal(0, 0.3), roll=rng.normal(0, 0.2),
              fold=math.radians(rng.uniform(*fold)) if fold else 0.0, under=under[i] if under else None)
    a0 = rng.uniform(0, 6.28)
    for k in range(skirt):  # last years' fronds
        az = a0 + 2 * math.pi * (k + rng.uniform(-0.3, 0.3)) / skirt
        out, tang = _hz(az), np.array([-math.sin(az), 0, math.cos(az)])
        h = min(L * rng.uniform(0.75, 1.0), cy - 0.25)
        b = rng.normal(0, 0.5)
        card(mb, rng, top - UP * rng.uniform(0.0, 0.25) + out * r * 0.9, unit(out * rng.uniform(0.1, 0.32) - UP), unit(tang * math.cos(b) + out * math.sin(b)), h,
             h * aspect(WK_DEAD) * 1.9, WK_DEAD, cn, bend=rng.uniform(0.0, 0.25), bend_dir=-out)
    return fit(mb, size)


def _crooked(rng, p, d, ln, n, kink, lift):
    """A crooked limb's path from p: n steps of ln / n, turning at each, pulled up by `lift`."""
    pts = [np.array(p, float)]
    for _ in range(n):
        d = unit(d + rng.normal(0, kink, 3) * np.array([1, 0.5, 1]) + UP * lift)
        pts.append(pts[-1] + d * ln / n)
    return pts, d


def build_kanuka(seed, size, nstem, nlimb):
    """A kanuka: slender crooked stems leaning apart from one foot, bare for most of their height; a few crooked
    limbs towards their tops, and wisps of fine foliage at every end."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height = size[1]
    centre = UP * height * 0.7
    cn = lambda p: unit(unit(np.asarray(p) - centre) * 0.6 + UP * 0.75)
    s0 = 0.14 * height + 0.75
    az0 = rng.uniform(0, 6.28)

    def wisp(p, d, s, cap=True):
        clump(mb, rng, np.asarray(p) + unit(d) * s * 0.3, unit(d * 0.5 + UP * 0.8 + rng.normal(0, 0.2, 3)), s, KN_SPRAYS, cn, cap=cap)

    for k in range(nstem):
        az = az0 + 2 * math.pi * (k + rng.uniform(-0.25, 0.25)) / nstem
        th = math.radians(rng.uniform(8, 24) if k else rng.uniform(3, 10))
        hs = height * (rng.uniform(0.66, 0.84) if k else 0.9)
        d = unit(_hz(az) * math.sin(th) + UP * math.cos(th))
        pts, d = _crooked(rng, _hz(az) * 0.1, d, hs / math.cos(th) * 0.9, 6, 0.26, 0.12)
        rb = (0.007 * height + 0.03) * rng.uniform(0.8, 1.15)
        radii = [rb * 1.4] + [rb * (1 - 0.8 * (i / 6) ** 0.9) for i in range(1, 7)]
        tube(mb, pts, radii, 5, KN_BARK, 1.1, twist=0.4, ground=True, v0=rng.uniform(0, 1))
        wisp(pts[-1], d, s0 * rng.uniform(0.95, 1.15))
        wisp(pts[-2], unit(_hz(rng.uniform(0, 6.28)) + d), s0 * rng.uniform(0.8, 1.0), cap=False)
        for j in range(nlimb):
            i = 2 + j % 4
            ld = unit(_hz(az + rng.normal(0, 1.6)) * 0.9 + UP * rng.uniform(0.3, 0.7) + d * 0.3)
            lp, ld = _crooked(rng, pts[i], ld, height * rng.uniform(0.14, 0.26), 2, 0.4, 0.15)
            tube(mb, lp, [radii[i] * 0.5, radii[i] * 0.34, 0.012], 3, KN_BARK, 1.1, v0=rng.uniform(0, 1))
            wisp(lp[-1], ld, s0 * rng.uniform(0.9, 1.15))
            wisp(lp[1], unit(ld + rng.normal(0, 0.5, 3)), s0 * rng.uniform(0.7, 0.95), cap=False)
    return fit(mb, size)


def build_geokanuka(seed, size, side, nstem, nspray, ndead, s, el):
    """Geothermal kanuka: the whole of it from the side on three crossed cards; wiry stems sprawling out of its
    middle, wisps of foliage on cards leaning out over them (`el`: how steeply, degrees), a few dead grey twigs."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        sd = _hz(a0 + i * math.pi / 3 + rng.normal(0, 0.1)) * 2 * R * 0.95
        card_strip(mb, rng, [(np.zeros(3), sd, 0.0), (UP * height * 0.95, sd, 1.0)], side, bl.mound_normal)
    for k in range(nstem):
        az = a0 + 2 * math.pi * (k + rng.uniform(-0.25, 0.25)) / nstem
        out = _hz(az)
        L = R * rng.uniform(0.55, 0.85)
        lift = height * rng.uniform(0.25, 0.6)
        pts = [out * 0.03, out * L * 0.5 + UP * lift * 0.3 + rng.normal(0, 0.05, 3), out * L + UP * lift]
        tube(mb, pts, [0.022, 0.016, 0.007], 3, KN_BARK, 0.6, ground=True, v0=rng.uniform(0, 1))
    for k in range(nspray):
        az = a0 + 2.39996 * k + rng.normal(0, 0.2)
        out = _hz(az)
        e = math.radians(rng.uniform(*el))
        ax = out * math.cos(e) + UP * math.sin(e)
        ss = s * rng.uniform(0.8, 1.1)
        rect = KN_SPRAYS[int(rng.integers(3))]
        base = out * R * rng.uniform(0.0, 0.45) + UP * height * rng.uniform(0.03, 0.3)
        card(mb, rng, base, ax, unit(np.cross(ax, UP) + UP * rng.normal(0, 0.3)), ss, ss * (rect[2] - rect[0]) / (rect[3] - rect[1]), rect, bl.mound_normal,
             bend=rng.uniform(0.2, 0.5), bend_dir=unit(out * 0.6 - UP))
    for k in range(ndead):
        out = _hz(a0 + 1.0 + 2.2 * k + rng.normal(0, 0.3))
        a = out * R * rng.uniform(0.1, 0.4) + UP * height * 0.2
        L = R * rng.uniform(0.4, 0.7)
        tube(mb, [a, a + out * L * 0.5 + UP * L * 0.3 + rng.normal(0, 0.04, 3), a + out * L + UP * L * rng.uniform(0.3, 0.7)], [0.012, 0.008, 0.003], 3, DEAD, 0.6)
    return fit(mb, size)


def build_crownfern(seed, size, nfr):
    """A crown fern: stiff fronds in a shuttlecock from the top of a tiny stump, the inner ones upright, the outer
    arching over."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height = size[1]
    hs = 0.1 * height
    tube(mb, [np.zeros(3), UP * hs], [0.03 + 0.012 * height, 0.022 + 0.01 * height], 4, PG_TRUNK, 0.5, ground=True)
    L = height * 1.05
    w = L * (CF_FROND[2] - CF_FROND[0]) / (CF_FROND[3] - CF_FROND[1]) * 1.9
    for az, el0, dr, ln, t in bt.crown_fronds(rng, nfr, (84, 50), (30, 82), L, young=0.7):
        frond(mb, rng, UP * hs * 0.9, az, el0, dr, ln, w * ln / L, CF_FROND, ground_normal, 3, twist=rng.normal(0, 0.25), roll=rng.normal(0, 0.15), fold=0.0)
    return fit(mb, size)


def build_tanglefern(seed, size, ntop, nring):
    """Tangle fern: the mat from the side on three crossed cards, its top laid over them in cards like tiles, more
    of its side leaning in round it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    height, R = size[1], (size[0] + size[2]) / 4
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        sd = _hz(a0 + i * math.pi / 3 + rng.normal(0, 0.1)) * 2 * R * 0.95
        card_strip(mb, rng, [(np.zeros(3), sd, 0.0), (UP * height * 0.96, sd, 1.0)], TG_SIDE, bl.mound_normal)
    for k in range(nring):
        az = a0 + 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / nring
        out, tang = _hz(az), np.array([-math.sin(az), 0, math.cos(az)])
        w = R * rng.uniform(0.9, 1.2)
        card(mb, rng, out * R * rng.uniform(0.45, 0.62) + tang * rng.normal(0, 0.1), unit(UP - out * rng.uniform(0.2, 0.5)), tang, height * rng.uniform(0.75, 0.95), w,
             TG_SIDE, bl.mound_normal)
    for k in range(ntop):
        rr = R * 0.78 * math.sqrt((k + 0.5) / ntop)
        az = a0 + 2.39996 * k
        c = _hz(az) * rr + UP * height * (0.9 - 0.55 * (rr / R) ** 2) * rng.uniform(0.85, 1.0)
        s = R * rng.uniform(0.75, 1.0)
        ax = unit(_hz(rng.uniform(0, 6.28)) + UP * rng.normal(0, 0.12) - _hz(az) * 0.0)
        tilt = unit(np.cross(ax, UP) - UP * 0.25 * (rr / R) * np.dot(np.cross(ax, UP), _hz(az)))
        card(mb, rng, c - ax * s * 0.5, ax, tilt, s, s, TG_TOP, bl.mound_normal, bend=rng.uniform(0.15, 0.4), bend_dir=-UP)
    return fit(mb, size)


def build_mudpot(seed, size, sides, crest):
    """A mud pool: rings from its outer edge on the ground up over the rim's crest (`crest` m, uneven) and down to
    the flat mud, the picture of it laid over them ring for ring; a low dome on each of the bigger bubbles."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    R = (size[0] + size[2]) / 4
    ph = rng.uniform(0, 6.28, 6)
    rot = rng.uniform(0, 6.28)
    wob = lambda a: 1 + 0.07 * math.sin(2 * a + ph[0]) + 0.05 * math.sin(3 * a + ph[1]) + 0.025 * math.sin(5 * a + ph[2])
    top = lambda a: crest * (0.72 + 0.2 * math.sin(2 * a + ph[3]) + 0.14 * math.sin(3 * a + ph[4]) + 0.08 * math.sin(7 * a + ph[5]))
    fr = [(1.0, lambda a: 0.0), (0.9, lambda a: top(a) * 0.3), (MUD_RINGS[1], top), (0.65, lambda a: MUD_Y + (top(a) - MUD_Y) * 0.5), (MUD_RINGS[0], lambda a: MUD_Y),
          (0.3, lambda a: MUD_Y)]

    def pos(f, a, y):
        return np.array([math.cos(a + rot) * f * R * wob(a), y, math.sin(a + rot) * f * R * wob(a)])

    def uv(f, a):
        return cell_uv(MUD, 0.5 + 0.5 * MUD_K * f * math.cos(a), 0.5 - 0.5 * MUD_K * f * math.sin(a), inset=0.0)

    V, T, tris = [], [], []
    for f, yf in fr:
        for j in range(sides):
            a = 2 * math.pi * j / sides
            V.append(pos(f, a, yf(a)))
            T.append(uv(f, a))
    V.append(np.array([0.0, MUD_Y, 0.0]))
    T.append(uv(0.0, 0.0))
    for i in range(len(fr) - 1):
        for j in range(sides):
            k = (j + 1) % sides
            a, b, c, d = i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j
            tris += [(a, b, c), (a, c, d)]
    last = (len(fr) - 1) * sides
    tris += [(last + j, last + (j + 1) % sides, len(V) - 1) for j in range(sides)]
    for br, ba, bs in MUD_BUBBLES[:3]:  # the bubbles' domes
        c = pos(br, ba, MUD_Y)
        n0 = len(V)
        for j in range(5):
            a = 2 * math.pi * j / 5
            off = np.array([math.cos(a), math.sin(a)]) * bs * 0.55
            f2, a2 = math.hypot(br * math.cos(ba) + off[0], br * math.sin(ba) + off[1]), math.atan2(br * math.sin(ba) + off[1], br * math.cos(ba) + off[0])
            V.append(pos(f2, a2, MUD_Y + 0.004))
            T.append(uv(f2, a2))
        V.append(c + UP * bs * R * 0.42)
        T.append(uv(br, ba))
        tris += [(n0 + j, n0 + (j + 1) % 5, n0 + 5) for j in range(5)]
    V = np.array(V)
    N = np.zeros_like(V)
    out = []
    for t in tris:
        g = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
        if g[1] < 0:
            t, g = t[::-1], -g
        for k in t:
            N[k] += g / (np.linalg.norm(g) + 1e-12)
        out.append(t)
    base = len(mb.verts)
    for p in V:
        mb.vert(p)
    for t in out:
        mb.tri(tuple(base + k for k in t), [T[k] for k in t], [N[k] for k in t])
    return fit(mb, size)


SIZES = {"redwood_0": (8.0, 42.0, 7.6), "redwood_1": (9.6, 52.0, 9.2), "redwood_2": (11.0, 60.0, 10.6),
         "radpine_0": (8.4, 30.0, 8.0), "radpine_1": (10.0, 36.0, 9.4),
         "ponga_0": (5.2, 4.0, 5.0), "ponga_1": (6.2, 6.5, 6.0), "wheki_0": (3.5, 3.5, 3.4), "mamaku_0": (8.8, 9.0, 8.5),
         "kanuka_0": (4.4, 6.0, 4.1), "kanuka_1": (6.0, 9.0, 5.6),
         "geokanuka_0": (1.9, 0.5, 1.7), "geokanuka_1": (1.9, 1.3, 1.75), "crownfern_0": (0.95, 0.7, 0.9), "crownfern_1": (1.3, 1.0, 1.25),
         "tanglefern_0": (1.5, 0.6, 1.4), "mudpot_0": (3.5, 0.17, 3.3), "mudpot_1": (6.0, 0.24, 5.6)}
FAR = {"geokanuka_0": (1.8, 0.48, 1.8), "geokanuka_1": (1.8, 1.26, 1.8), "crownfern_0": (0.9, 0.68, 0.9), "crownfern_1": (1.2, 0.97, 1.2),
       "tanglefern_0": (1.45, 0.58, 1.45)}
TREES = ("redwood_", "radpine_", "ponga_", "wheki_", "mamaku_", "kanuka_")
S = SIZES
PG = dict(bark=PG_TRUNK, r=0.1, cells=PG_FROND, under=PG_UNDER, el=(66, -12), drop=(30, 56), wide=1.75, nseg=4, fold=None)
PLANTS = {
    # name: (atlas, builder, triangle limit)
    "redwood_0": (ATLAS, lambda: build_redwood(9201, S["redwood_0"], 1.4, 95), 1400),
    "redwood_1": (ATLAS, lambda: build_redwood(9212, S["redwood_1"], 1.9, 115), 1400),
    "redwood_2": (ATLAS, lambda: build_redwood(9223, S["redwood_2"], 2.4, 135), 1400),
    "radpine_0": (ATLAS, lambda: build_radpine(9301, S["radpine_0"], 20, 5), 1000),
    "radpine_1": (ATLAS, lambda: build_radpine(9312, S["radpine_1"], 23, 5), 1000),
    "ponga_0": (ATLAS, lambda: build_treefern(9401, S["ponga_0"], 3.3, 0.2, 22, 2.6, **PG), 450),
    "ponga_1": (ATLAS, lambda: build_treefern(9412, S["ponga_1"], 5.7, 0.35, 22, 3.0, **PG), 450),
    "wheki_0": (ATLAS, lambda: build_treefern(9501, S["wheki_0"], 2.5, 0.15, 20, 1.9, (80, 16), (22, 42), WK_TRUNK, 0.12, [WK_FROND], wide=1.6, skirt=12, fold=(12, 20),
                                              vper=1.6), 450),
    "mamaku_0": (ATLAS, lambda: build_treefern(9601, S["mamaku_0"], 7.4, 0.5, 24, 4.6, (68, -8), (36, 64), MK_TRUNK, 0.1, [MK_FROND], wide=1.2, nseg=4, fold=None,
                                               vper=2.2, rep=2), 500),
    "kanuka_0": (ATLAS, lambda: build_kanuka(9701, S["kanuka_0"], 3, 7), 900),
    "kanuka_1": (ATLAS, lambda: build_kanuka(9712, S["kanuka_1"], 4, 6), 900),
    "geokanuka_0": (ATLAS, lambda: build_geokanuka(9801, S["geokanuka_0"], GK_SIDE[0], 6, 14, 3, 0.7, (14, 42)), 260),
    "geokanuka_1": (ATLAS, lambda: build_geokanuka(9812, S["geokanuka_1"], GK_SIDE[1], 5, 18, 4, 0.9, (35, 80)), 260),
    "crownfern_0": (ATLAS, lambda: build_crownfern(9901, S["crownfern_0"], 20), 140),
    "crownfern_1": (ATLAS, lambda: build_crownfern(9912, S["crownfern_1"], 21), 140),
    "tanglefern_0": (ATLAS, lambda: build_tanglefern(9921, S["tanglefern_0"], 14, 8), 160),
    "mudpot_0": (ATLAS, lambda: build_mudpot(9931, S["mudpot_0"], 16, 0.2), 300),
    "mudpot_1": (ATLAS, lambda: build_mudpot(9942, S["mudpot_1"], 20, 0.28), 300),
    "geokanuka_0_far": (ATLAS, lambda: bl.build_far(9821, FAR["geokanuka_0"], [GK_SIDE[0]]), 6),
    "geokanuka_1_far": (ATLAS, lambda: bl.build_far(9822, FAR["geokanuka_1"], [GK_SIDE[1]]), 6),
    "crownfern_0_far": (ATLAS, lambda: bl.build_far(9902, FAR["crownfern_0"], [CF_SIDE]), 6),
    "crownfern_1_far": (ATLAS, lambda: bl.build_far(9913, FAR["crownfern_1"], [CF_SIDE]), 6),
    "tanglefern_0_far": (ATLAS, lambda: bl.build_far(9922, FAR["tanglefern_0"], [TG_SIDE]), 6),
}
ATLASES = {ATLAS: build_textures}
# model prefix: the cells of its leaves, for colours()
LEAVES = {"redwood_": RW_SIDE + RW_FLAT, "radpine_": RP_TUFTS, "ponga_": PG_FROND, "wheki_": [WK_FROND], "mamaku_": [MK_FROND], "kanuka_": KN_SPRAYS,
          "geokanuka_": GK_SIDE, "crownfern_": [CF_FROND], "tanglefern_": [TG_TOP, TG_SIDE], "mudpot_": [MUD]}


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = [ATLAS], PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:  # sizes; a far twin a third of the near model at most, and about its size; the pools' rims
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
        if near.startswith("mudpot_"):  # its outer edge on the ground all round
            rr = np.hypot(pos[:, 0], pos[:, 2])
            if pos[rr > 0.93 * rr.max(), 1].max() > 0.06:
                bad.append("outer edge off the ground")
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
        print("%-18s %4d triangles %4d vertices  size %s%s" % (name, tris, len(pos), size.round(2).tolist(), "".join("   FAIL: " + s for s in bad)))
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
bm.GROUND[ATLAS] = (0.2, 0.115, 0.07, 1)  # the redwoods' needle litter
ROWS = [  # (the models, the picture's height, the gap between them, the camera's elevation)
    (["redwood_0", "redwood_1", "redwood_2", "radpine_0", "radpine_1", "mamaku_0", "kanuka_1"], 1500, 2.0, 1.0),
    (["mamaku_0", "ponga_0", "ponga_1", "wheki_0", "kanuka_0", "kanuka_1"], 900, 0.8, 3.0),
    (["geokanuka_0", "geokanuka_1", "crownfern_0", "crownfern_1", "tanglefern_0", "geokanuka_0_far", "geokanuka_1_far", "crownfern_0_far", "crownfern_1_far",
      "tanglefern_0_far", "mudpot_0", "mudpot_1"], 560, 0.5, 9.0),
]


def render_one(name, az=-58, el=None, suffix=""):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = not name.startswith(TREES)
    sc = bm.ground(bu.stage((640, 640) if small else (640, 800)), ATLAS)
    if name.startswith("mudpot_"):  # (on the pale ground it lies in)
        bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.45, 0.43, 0.39, 1)
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, az, ((30 if name.startswith("mudpot_") else 18) if small else 6) if el is None else el, fill=0.8 if small else 0.7)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(out):
    """Three rows beside a 1.8 m figure: the forest's trees; the tree ferns and kanuka; the ground's plants, the
    far twins and the mud pools."""
    from PIL import Image
    rows = []
    for i, (names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/rotorua_row_%d.png" % i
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
                render_lineup(os.path.join(PREV, "rotorua_lineup.png"))
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
