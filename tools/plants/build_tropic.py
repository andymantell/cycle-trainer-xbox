# build_tropic.py - the palms and ferns of the hot places, textured: coconut palm (Cocos nucifera, palm_0/1,
# the Coast's and the Volcanic island's: a slender grey trunk ringed with leaf scars, swollen at the foot and
# curving up, a crown of long pinnate fronds that arch over and twist, a few nuts under it), date palm
# (Phoenix dactylifera, datepalm_0/1, round the Desert's wells and oases: a stout straight trunk in a diamond
# pattern of old leaf bases, stiff grey-green fronds in a round head, dead ones hanging in a skirt, bunches
# of dates), tree fern (Cyathea / Dicksonia, treefern_0/1, the island's heights and Jaguar Falls' Fern
# Hollow: a fibrous dark brown trunk, a wide crown of big arching bipinnate fronds, last year's hanging
# brown under it) and the Rainforest's ground cover (junglefern_0: a big arching fern of the same fronds;
# junglefern_1: a bird's-nest fern, Asplenium, a rosette of broad glossy strap fronds).
#
# The palms stand in their hundreds along the Coast, the ferns in thousands under the Rainforest, so all
# of them are lighter than the plain models they replace: a palm is a five-sided trunk and fourteen to
# eighteen fronds of three quads each, a fern a dozen fronds; the far twins are a three-sided stem and
# the whole crown from the side on three crossed cards, painted for them in the atlas. All share one
# atlas, "tropic".
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_tropic.py              # textures + models + check + previews
#     python3 -I tools/plants/build_tropic.py textures     # only the atlas
#     python3 -I tools/plants/build_tropic.py models       # only the .glb files, far twins too (needs the atlas)
#     python3 -I tools/plants/build_tropic.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_tropic.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_tropic.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_tropic.py models previews palm_1     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{palm_0,palm_1,datepalm_0,datepalm_1,treefern_0,treefern_1,junglefern_0,junglefern_1}.glb
#         and their _far.glb twins
#     game/assets/plants/textures/tropic_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, tropic_lineup.png
#
# Conventions as build_japan.py (whose helpers' homes this imports): Y up, metres, origin at the base, one
# mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:tropic", no images embedded,
# baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside
# [0,1]. The models keep about the height and footprint of the plain ones they replace; the palms and
# tree ferns have nothing but their trunks below 1.5 m (core/scenery.cpp's girth() and the trail's
# clearance go by that), and the palms' fronds hang no lower than 2.9 m. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_more as bm  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, cell_uv, fbm, finish_cards, fit, ground_normal, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, bezier, card, finish_plant, paint_bark, tube  # noqa: E402
from build_broadleaf import _fits, layered, leaf2  # noqa: E402
from build_more import dot  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "tropic"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
CO_TRUNK = (0, 0, 40, 1024)  # the coconut's trunk: fourteen leaf scars to the strip
DP_TRUNK = (40, 0, 152, 1024)  # the date palm's: old leaf bases, eight round it (the whole trunk's height: it does not mirror)
TF_TRUNK = (152, 0, 208, 1024)  # the tree fern's: a mat of dark roots and fibres, the stubs of old stalks
CO_FRONDS = [(208, 0, 344, 520), (344, 0, 480, 520)]  # a coconut frond from above, its foot at the bottom centre: green; older, yellowing
DP_FROND = (480, 0, 608, 520)  # a date frond
DP_DEAD = (608, 0, 694, 520)  # a dead one, dry and folded
TF_FRONDS = [(694, 0, 824, 520), (824, 0, 954, 520)]  # a fern's frond
TF_DEAD = (954, 0, 1024, 520)  # a dead one, brown and shrivelled
CO_WHOLE = (208, 520, 496, 760)  # the coconut's whole crown from the side (far twin)
DP_WHOLE = (496, 520, 784, 760)  # the date palm's
JF_STRAPS = [(784, 520, 904, 900), (904, 520, 1024, 900)]  # a bird's-nest fern's strap frond
TF_WHOLE = (208, 760, 548, 900)  # the tree fern's whole crown from the side (far twin)
DP_DATES = (548, 760, 648, 900)  # a bunch of dates (its stalk's foot at the bottom centre)
CO_NUTS = (648, 760, 784, 900)  # coconuts, either side of the trunk (their stalks' foot at the bottom centre)
JF_FAR = [(208, 900, 496, 1024), (496, 900, 784, 1024)]  # the ground ferns from the side (far twins): the arching fern, the bird's-nest
CO_VPER = 1.82  # metres of trunk to the strip: a scar every 13 cm
CO_FY, DP_FY, TF_FY = 0.45, 0.42, 0.5  # where in its cell (up from the bottom) a whole crown's heart is
CO_PPM, DP_PPM, TF_PPM, JF_PPM = 58.0, 53.0, 57.0, 104.0  # the whole crowns' scale: pixels to the metre


# ----------------------------------------------------------------------------------------------
# painting: trunks
# ----------------------------------------------------------------------------------------------
def paint_coco_trunk(cv, rng, rect, rings=14):
    """A coconut's trunk: smooth grey, cracked a little lengthways, a ring where each frond fell (a dark groove,
    a pale lip under it), patches of lichen."""
    paint_bark(cv, rng, rect, rgb(74, 68, 60), rgb(130, 122, 108), rgb(176, 168, 152), 9.0, 0, 0.3, warm=rgb(156, 150, 120))
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    y = ((np.arange(h) + 0.5) / h * rings)[:, None]
    ph = rng.uniform(0, 6.28, rings + 1)[np.floor(y).astype(int)]
    y = y + 0.04 * np.sin(2 * np.pi * (np.arange(w)[None, :] + 0.5) / w + ph)  # each ring a little askew
    d = (y - np.floor(y) - 0.5) * (h / SS / rings)  # final pixels from the ring (in the middle of its cell: the strip mirrors)
    groove = np.exp(-(d / 1.5) ** 2)
    lip = np.exp(-((np.abs(d) - 3.6) / 2.2) ** 2)
    sub = np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]
    col = cv.rgb[sub]
    col = col + (rgb(58, 50, 42) - col) * (0.75 * groove)[..., None]
    col = col + (rgb(186, 178, 160) - col) * (0.3 * lip)[..., None]
    cv.rgb[sub] = col
    cv.hgt[sub] = 0.6 * cv.hgt[sub] + 2.2 * lip - 2.4 * groove
    cv.rough[sub] = np.clip(cv.rough[sub] - 0.06, 0, 1)


def paint_date_trunk(cv, rng, rect, nx=8, ny=40):
    """A date palm's trunk: the stubs of the old fronds' stalks, cut off, each lapping over the two above it in
    a diamond pattern; brown and fibrous, their cut ends weathered grey."""
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    fib = fbm(rng, h, w, 1.6, 3, sx=1.0, sy=10.0)
    big = fbm(rng, h, w, 2.4, 1)
    U = np.broadcast_to(((np.arange(w) + 0.5) / w * nx)[None, :], (h, w))
    V = np.broadcast_to(((h - (np.arange(h) + 0.5)) / h * ny)[:, None], (h, w))  # rows counted up the trunk
    col = np.zeros((h, w, 3), np.float32) + rgb(40, 29, 22)
    hgt = np.zeros((h, w), np.float32)
    done = np.zeros((h, w), bool)
    tint = rng.uniform(0.82, 1.14, (ny + 4, nx)).astype(np.float32)
    jit = rng.uniform(-0.08, 0.08, (ny + 4, nx)).astype(np.float32)
    span = 1.9  # how many rows a stub stands up through
    for back in (0, 1):  # the stub from the row below is in front
        r = np.floor(V) - 1 + back
        ri = (r.astype(int) + 2) % (ny + 4)
        off = 0.5 * (r % 2)
        i = np.floor(U - off).astype(int) % nx
        du = (U - off) - np.floor(U - off) - 0.5 + jit[ri, i]
        t = (V - r) / span
        hw = 0.56 * np.clip((1.03 - t) / 0.4, 0, 1) ** 0.55
        e = np.abs(du) / np.maximum(hw, 1e-6)
        inside = (e < 1) & (t < 1) & ~done
        c = _mix(rgb(98, 72, 50), rgb(166, 146, 118), 1.0)  # (the cut end)
        body = rgb(98, 72, 50) + (c - rgb(98, 72, 50)) * smoothstep(0.5, 0.97, t)[..., None]
        body = body * (tint[ri, i] * (1 + 0.14 * fib + 0.05 * big) * (1 - 0.4 * smoothstep(0.55, 1.0, e)))[..., None]
        if back:
            body = body * (0.55 + 0.45 * smoothstep(0.0, 0.3, t - 1 / span + 0.5 / span))[..., None]  # in the shade of the stub lapping it
        col[inside] = body[inside]
        hgt[inside] = ((1.2 if back else 2.2) + 3.0 * t * (1 - e * e) + 0.3 * fib)[inside]
        done |= inside
    sub = np.s_[rect[1] * SS:rect[3] * SS, rect[0] * SS:rect[2] * SS]
    cv.rgb[sub] = col
    cv.a[sub] = 1.0
    cv.hgt[sub] = hgt
    cv.rough[sub] = np.clip(0.88 + 0.04 * fib, 0, 1)


def paint_fern_trunk(cv, rng, rect):
    """A tree fern's trunk: a thick mat of dark roots and fibres, the oval stubs of old stalks standing out of it, moss."""
    paint_bark(cv, rng, rect, rgb(26, 17, 12), rgb(72, 48, 32), rgb(118, 84, 56), 16.0, 0, 0.5, warm=rgb(64, 72, 36))
    for k in range(3 * 40):  # (three to a row, each row set off from the last)
        row, i = divmod(k, 3)
        if rng.random() < 0.15:
            continue
        x = rect[0] + 8 + (rect[2] - rect[0] - 16) * (((i + 0.5 * (row % 2)) / 3 + 0.12 + rng.normal(0, 0.04)) % 1.0)
        p = np.array([x, rect[1] + 12 + (rect[3] - rect[1] - 20) * (row + rng.uniform(0.2, 0.8)) / 40])
        q = p + np.array([rng.normal(0, 0.6), -rng.uniform(2.5, 5)])
        cv.capsule(p, q, 4.6, 4.0, rgb(30, 20, 14), rgb(34, 22, 15), hamp=1.5, rough=0.9, hbase=0.5)
        k = rng.uniform(0.8, 1.1)
        cv.capsule(p, q, 3.0, 2.4, rgb(104, 76, 50) * k, rgb(138, 106, 72) * k, hamp=2.6, rough=0.85, shade=0.3, hbase=1.5)


# ----------------------------------------------------------------------------------------------
# painting: fronds
# ----------------------------------------------------------------------------------------------
def _spine(rect, rng, sway, top=5):
    """A frond's midrib from the cell's bottom centre to its top, swaying a little: (point at f, heading at f)."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    ln = rect[3] - rect[1] - 3 - top
    amp, ph = rng.uniform(-sway, sway), rng.uniform(0, 3)
    centre = lambda f: np.array([cx + amp * math.sin(f * 3.0 + ph) * f, by - ln * f])

    def heading(f):
        d = centre(min(f + 0.02, 1.0)) - centre(max(f - 0.02, 0.0))
        return math.atan2(d[0], -d[1])
    return centre, heading


def _rachis(cv, centre, w0, w1, col, n=48, f1=1.0, hbase=1.0):
    for k in range(n):
        fa, fb = f1 * k / n, f1 * (k + 1) / n
        cv.capsule(centre(fa), centre(fb), _mix(w0, w1, fa ** 0.7) * 0.5, _mix(w0, w1, fb ** 0.7) * 0.5, col(fa), col(fb), hamp=1.6, rough=0.6,
                   shade=0.25, hbase=hbase)


def paint_frond(cv, rng, rect, n, stalk, ang, prof, lw, col, rachis, rw=(8.0, 1.6), sway=5.0, jit=0.05, gaps=0.0, ragged=0.0, peak=0.5,
                rough=(0.4, 0.55), spines=0):
    """A palm's frond from above: `n` pairs of leaflets along the midrib from `stalk` of its length on, standing
    off it by ang(f) and reaching prof(f) of the cell's half width; `gaps` of them lost, `ragged` broken short."""
    centre, heading = _spine(rect, rng, sway)
    hw = (rect[2] - rect[0]) * 0.5 - 5 - sway * 0.5
    leaves = []
    for k in range(n):
        f = stalk + (0.985 - stalk) * k / (n - 1)
        p, ta = centre(f), heading(f)
        for sg in (-1, 1):
            if rng.random() < gaps:
                continue
            a0 = ang(f) + rng.normal(0, jit)
            ln = hw * prof(f) / max(math.sin(a0), 0.3) * rng.uniform(0.93, 1.04)
            if rng.random() < ragged:
                ln *= rng.uniform(0.35, 0.8)
            a = ta + sg * a0
            for _ in range(8):
                if _fits(p, a, ln, rect, 3):
                    leaves.append((p, a, ln, f))
                    break
                ln *= 0.88
    leaves.append((centre(0.985), heading(0.985) + rng.normal(0, 0.1), hw * prof(1.0) * 0.9, 1.0))  # the leaflet at its end
    back, front = layered(rng, leaves, None, 0.4)
    for items in (back, front):
        for (p, a, ln, f), shaded in items:
            leaf2(cv, p, a, ln, lw * rng.uniform(0.85, 1.12), col(rng, shaded, f), peak=peak, pw=0.8, hamp=0.9, rough=rng.uniform(*rough), shade=0.2,
                  rib=0.3, hbase=0.0 if shaded else 0.8)
    for _ in range(spines):  # a date frond's stalk is armed with spines where the leaflets give out
        f = rng.uniform(0.04, stalk)
        p, a = centre(f), heading(f) + (1 if rng.random() < 0.5 else -1) * rng.uniform(0.7, 1.2)
        cv.capsule(p, p + _dir(a) * rng.uniform(9, 16), 1.1, 0.5, rgb(170, 160, 96), rgb(196, 184, 120), hamp=0.8, rough=0.5, hbase=0.6)
    _rachis(cv, centre, rw[0], rw[1], rachis)


def coco_col(old):
    def col(rng, shaded, f):
        c = _mix(rgb(48, 86, 28), rgb(112, 150, 46), rng.random())
        if old:
            c = _mix(c, rgb(152, 150, 62), rng.uniform(0.15, 0.5) * (0.5 + 0.5 * f))
            if rng.random() < 0.1:  # a leaflet dried out
                c = _mix(rgb(150, 122, 70), rgb(186, 164, 96), rng.random())
        elif rng.random() < 0.03:
            c = _mix(rgb(150, 150, 60), rgb(176, 160, 80), rng.random())
        return c * (0.64 if shaded else 1.0) * rng.uniform(0.93, 1.07)
    return col


def date_col(rng, shaded, f):
    c = _mix(rgb(78, 104, 72), rgb(134, 152, 108), rng.random())  # glaucous: a grey bloom on the green
    return c * (0.66 if shaded else 1.0) * rng.uniform(0.93, 1.07)


def dead_col(rng, shaded, f):
    c = _mix(rgb(112, 84, 54), rgb(180, 150, 104), rng.random())
    return c * (0.66 if shaded else 1.0) * rng.uniform(0.9, 1.08)


def fern_col(rng, tint=1.0):
    c = _mix(rgb(34, 76, 28), rgb(96, 144, 50), rng.random() ** 1.2)
    return c * tint * rng.uniform(0.94, 1.06)


def paint_fern_frond(cv, rng, rect, dead=False, tint=1.0, npair=30):
    """A tree fern's frond from above: twice divided, each pinna a row of small blunt leaflets either side of its
    own rib, the longest two fifths of the way up; the stalk brown and scaly. Dead: brown, the pinnae fallen in."""
    centre, heading = _spine(rect, rng, 6.0)
    hw = (rect[2] - rect[0]) * 0.5 - 8
    f0 = 0.14
    for k in range(npair):
        f = f0 + (0.99 - f0) * k / (npair - 1)
        p, ta = centre(f), heading(f)
        pl = hw * (min(1.0, 0.55 + 2.6 * (f - f0)) * (1 - f) ** 0.6 if not dead else 1.15 * (1 - 0.6 * f)) + 5
        for sg in (-1, 1):
            if dead and rng.random() < 0.12:
                continue
            a0 = (0.8 - 0.25 * f + rng.normal(0, 0.16)) if dead else (1.36 - 0.5 * f + rng.normal(0, 0.04))
            a = ta + sg * a0
            ln = pl * rng.uniform(0.92, 1.05) * (rng.uniform(0.7, 1.0) if dead else 1.0)
            e = p + _dir(a) * ln
            c0 = _mix(rgb(96, 66, 40), rgb(160, 122, 80), rng.random()) * rng.uniform(0.9, 1.05) if dead else fern_col(rng, tint)
            rib = rgb(110, 84, 54) if dead else rgb(92, 118, 52)
            cv.capsule(p, e, 1.2, 0.6, rib, rib, hamp=1.2, rough=0.7)
            s = 4.0
            while s < ln:
                g = s / ln
                q = p + _dir(a) * s
                pn = (10.0 * (1 - g) ** 0.7 + 2.4) * (0.55 + 0.45 * min(1.0, ln / 60)) * (0.8 if dead else 1.0)
                for s2 in (-1, 1):
                    if dead and rng.random() < 0.15:
                        continue
                    la = a + s2 * ((0.8 if dead else 1.1) + rng.normal(0, 0.06))
                    if _inside(q + _dir(la) * pn, rect, 3):
                        cv.leaf(q, la, pn, max(3.4, pn * 0.52) * (0.8 if dead else 1.0), c0 * (1 + rng.normal(0, 0.06)), hamp=1.0, rough=0.6 if dead else 0.5,
                                shade=0.2, rib=0.1)
                s += 4.4
            if _inside(e, rect, 5):
                cv.leaf(e - _dir(a) * 3, a, 6, 3.6, c0, hamp=1.0, rough=0.55)
    if dead:
        stalk = lambda f: _mix(rgb(84, 56, 34), rgb(126, 96, 62), f)
    else:
        stalk = lambda f: _mix(rgb(88, 58, 34), rgb(100, 124, 54), float(smoothstep(0.08, 0.3, f)))
    _rachis(cv, centre, 7.5, 1.4, stalk)
    if not dead:  # the scales on the stalk's foot
        for _ in range(26):
            f = rng.uniform(0.0, 0.16)
            p = centre(f) + rng.normal(0, 1.6, 2)
            cv.capsule(p, p + _dir(rng.normal(0, 0.8)) * 4, 1.0, 0.5, rgb(132, 92, 52), rgb(160, 120, 72), hamp=0.6, rough=0.8, hbase=1.6)


def paint_strap(cv, rng, rect):
    """A bird's-nest fern's frond: one broad undivided blade, glossy apple green, its edge wavy, a dark midrib and
    fine veins running out from it side by side."""
    centre, heading = _spine(rect, rng, 7.0, top=7)
    hw = (rect[2] - rect[0]) * 0.5 - 14
    ph = rng.uniform(0, 6.28)
    base, lit = _mix(rgb(56, 106, 32), rgb(84, 132, 40), rng.random()), _mix(rgb(104, 152, 50), rgb(134, 172, 62), rng.random())
    rad = lambda f: max(1.4, hw * math.sin(math.pi * min(1.0, 0.04 + 0.96 * f) ** 1.3) ** 0.75 * (1 + 0.06 * math.sin(f * 40 + ph)))
    n = 64
    for k in range(n):
        fa, fb = k / n, (k + 1) / n
        cv.capsule(centre(fa), centre(fb), rad(fa), rad(fb), _mix(base, lit, fa), _mix(base, lit, fb), hamp=2.2, rough=0.32, shade=0.2)
    for k in range(int(n * 2.2)):  # the veins
        f = 0.05 + 0.92 * k / (n * 2.2)
        p, ta = centre(f), heading(f)
        for sg in (-1, 1):
            e = p + _dir(ta + sg * 1.2) * rad(f) * 0.9
            c = _mix(base, lit, f) * (0.84 if k % 2 else 1.1)
            cv.capsule(p, e, 0.55, 0.4, c, c, hamp=0.5, rough=0.32, shade=0.0, hbase=1.6)
    for _ in range(int(rng.integers(2, 6))):  # a brown spot or two, where something has eaten it
        f = rng.uniform(0.3, 0.97)
        p = centre(f) + _dir(heading(f) + (1.57 if rng.random() < 0.5 else -1.57)) * rad(f) * rng.uniform(0.3, 0.85)
        dot(cv, p, rng.uniform(1.5, 3.2), rgb(118, 92, 50), hamp=0.3, rough=0.6, hbase=1.8)
    _rachis(cv, centre, 5.0, 1.0, lambda f: _mix(rgb(58, 46, 26), rgb(112, 132, 56), f ** 0.6), hbase=2.4)


# ----------------------------------------------------------------------------------------------
# painting: fruit
# ----------------------------------------------------------------------------------------------
def paint_nuts(cv, rng, rect):
    """Coconuts in their husks, hanging in two bunches either side of the trunk: green, some yellowing or brown."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    nuts = []
    for sg in (-1, 1):
        for k in range(4):
            x = cx + sg * (0.19 + 0.2 * (k % 2) + rng.normal(0, 0.02)) * w
            y = by - (0.26 + 0.17 * k + rng.normal(0, 0.02)) * h
            nuts.append(np.array([float(np.clip(x, rect[0] + 20, rect[2] - 20)), float(np.clip(y, rect[1] + 22, rect[3] - 22))]))
    for p in nuts:
        cv.capsule((cx, by), p, 2.2, 1.6, rgb(128, 132, 58), rgb(150, 146, 70), hamp=1.2, rough=0.6, hbase=0.2)
    for i in np.argsort([-p[1] for p in nuts]):  # the upper ones (nearer the crown) behind
        p = nuts[i]
        g = rng.random()
        c = _mix(rgb(88, 122, 40), rgb(150, 150, 58), g) if g < 0.75 else _mix(rgb(138, 104, 58), rgb(166, 130, 76), rng.random())
        d = unit(p - np.array([cx, by]))
        cv.capsule(p - d * 3, p + d * 5, 15.0, 13.5, c * 0.95, c * 1.08, hamp=5.0, rough=0.45, shade=0.28, hbase=1.0 + 0.2 * i)
        dot(cv, p - d * 15, 4.0, rgb(96, 84, 44), hamp=1.0, rough=0.7, hbase=3.0 + 0.2 * i)


def paint_dates(cv, rng, rect):
    """A bunch of dates: a flat orange stalk arching out, a broom of yellow strands from its end, strung with fruit
    going from yellow through amber to brown."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    h = rect[3] - rect[1]
    knee = np.array([cx + rng.normal(0, 2), by - 0.3 * h])
    cv.capsule((cx, by), knee, 3.0, 2.4, rgb(204, 150, 56), rgb(220, 170, 70), hamp=1.6, rough=0.5, shade=0.25, hbase=0.5)
    ripe = rng.uniform(0.2, 0.8)
    for a0 in np.linspace(-0.85, 0.85, 15):
        p, a = knee.copy(), a0 + rng.normal(0, 0.06)
        for i in range(int(rng.uniform(0.5, 0.64) * h / 4.2)):
            a += -0.035 * a + rng.normal(0, 0.03)
            q = p + _dir(a) * 4.2
            if not _inside(q, rect, 5):
                break
            cv.capsule(p, q, 0.8, 0.7, rgb(214, 176, 84), rgb(224, 190, 100), hamp=0.6, rough=0.5, hbase=0.4)
            if i >= 2:
                g = rng.random()
                c = _mix(rgb(222, 170, 52), rgb(196, 112, 36), g / max(ripe, 0.05)) if g < ripe else _mix(rgb(150, 76, 34), rgb(96, 50, 30), rng.random())
                e = q + _dir(a + (1 if i % 2 else -1) * 1.2) * 2.2
                cv.capsule(e, e + _dir(a) * 2.2, 2.3, 2.1, c * 0.95, c * 1.05, hamp=1.6, rough=0.4, shade=0.25, hbase=0.8)
            p = q


# ----------------------------------------------------------------------------------------------
# painting: whole crowns from the side (the far twins)
# ----------------------------------------------------------------------------------------------
def paint_crown(cv, rng, rect, fy0, ppm, fronds, col, llen, lw, hang, lift=0.0, rachis=(rgb(120, 136, 60), 2.4), blade=None, step=4.0):
    """Fronds from one point, seen from the side: each (azimuth, elevation it sets out at, how far it falls
    over, length in metres) an arching midrib, its leaflets hanging from it (`hang`) or standing off it
    (`lift`); those on the far side drawn first, in the shade. `blade`: an undivided frond of that width."""
    cx, cy = (rect[0] + rect[2]) * 0.5, rect[3] - fy0 * (rect[3] - rect[1])
    for az, el0, drop, L in sorted(fronds, key=lambda f: math.sin(f[0])):
        depth, c = math.sin(az), math.cos(az)
        whole = col(rng, 0.5) if blade else None
        n = max(3, int(L * ppm / step))
        pts = [np.array([cx, cy])]
        for i in range(n):
            e = el0 - drop * ((i + 0.5) / n) ** 1.3
            q = pts[-1] + np.array([c * math.cos(e), -math.sin(e)]) * step
            if not _inside(q, rect, 4):
                break
            pts.append(q)
        k = 0.8 + 0.25 * (depth * 0.5 + 0.5)
        for i in range(1, len(pts)):
            f = i / n
            tan = unit(pts[i] - pts[i - 1])
            if blade:
                r = max(0.8, blade * 0.5 * math.sin(math.pi * min(1.0, 0.05 + 0.95 * f) ** 1.3) ** 0.75 * (0.45 + 0.55 * abs(depth)) + 1.0)
                cc = whole * k * (0.9 + 0.2 * f)
                cv.capsule(pts[i - 1], pts[i], r, r, cc * 0.92, cc, hamp=1.5, rough=0.35, shade=0.25, hbase=depth + 1)
                continue
            if f < 0.12:
                continue
            ll = llen * min(1.0, 0.5 + 1.6 * f) * (1 - 0.7 * f ** 2.5)
            for sg in (-1, 1):
                v = np.array([sg * abs(depth) * (1 - 0.5 * hang), 0.0]) + np.array([0.0, 1.0]) * hang + tan * 0.3
                v = v + np.array([-tan[1], tan[0]]) * (-1 if tan[0] > 0 else 1) * lift * (1.0 if sg > 0 else 0.5)
                a = math.atan2(v[0], -v[1]) + rng.normal(0, 0.12)
                ln = ll * rng.uniform(0.8, 1.1)
                if _fits(pts[i], a, ln, rect, 2):
                    cv.leaf(pts[i], a, ln, lw, col(rng, f) * k, hamp=0.8, rough=0.5)
        if not blade:
            for i in range(1, len(pts)):
                r = rachis[1] * 0.5 * (1 - 0.6 * i / n)
                cv.capsule(pts[i - 1], pts[i], r, r, rachis[0] * k, rachis[0] * k, hamp=1.2, rough=0.6, shade=0.2, hbase=0.6)


def crown_fronds(rng, n, el, drop, L, young=0.78):
    """The fronds of a crown, youngest (and steepest) first, a golden angle apart: (azimuth, elevation, fall, length)."""
    out, a0 = [], rng.uniform(0, 6.28)
    for i in range(n):
        t = (i + rng.uniform(0.2, 0.8)) / n
        out.append((a0 + i * 2.39996 + rng.normal(0, 0.12), math.radians(_mix(el[0], el[1], t) + rng.normal(0, 4)),
                    math.radians(_mix(drop[0], drop[1], t) + rng.normal(0, 4)), L * _mix(young, 1.0, min(1.0, t * 3)) * rng.uniform(0.94, 1.04), t))
    return out


# What each kind's crown is: the elevations its youngest and oldest fronds set out at, how far they fall over (degrees)
CO_CROWN = dict(el=(78, -10), drop=(48, 58))
DP_CROWN = dict(el=(82, -24), drop=(24, 34))


def build_textures():
    rng = np.random.default_rng(9505)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_coco_trunk(cv, rng, CO_TRUNK)
    paint_date_trunk(cv, rng, DP_TRUNK)
    paint_fern_trunk(cv, rng, TF_TRUNK)
    co_rachis = lambda f: _mix(rgb(150, 138, 76), rgb(132, 152, 62), float(smoothstep(0.0, 0.25, f)))
    for k, rect in enumerate(CO_FRONDS):
        paint_frond(cv, rng, rect, 46, 0.12, lambda f: 1.0 - 0.45 * f, lambda f: min(1.0, 0.5 + 1.7 * f) * (1 - 0.72 * f ** 2.4), 5.6, coco_col(k == 1),
                    co_rachis, gaps=0.02 + 0.06 * k, ragged=0.03 + 0.1 * k)
    paint_frond(cv, rng, DP_FROND, 58, 0.2, lambda f: 0.78 - 0.32 * f, lambda f: min(1.0, 0.6 + 1.3 * f) * (1 - 0.6 * f ** 3), 3.9, date_col,
                lambda f: _mix(rgb(176, 150, 84), rgb(132, 146, 96), float(smoothstep(0.05, 0.4, f))), rw=(7.0, 1.4), sway=3.0, jit=0.12, peak=0.42,
                rough=(0.5, 0.62), spines=18)
    paint_frond(cv, rng, DP_DEAD, 44, 0.16, lambda f: 0.46 - 0.16 * f, lambda f: 0.8 * (1 - 0.5 * f ** 3), 3.6, dead_col,
                lambda f: _mix(rgb(150, 116, 72), rgb(128, 100, 64), f), rw=(6.5, 1.4), sway=4.0, jit=0.2, gaps=0.14, ragged=0.3, rough=(0.7, 0.8))
    paint_fern_frond(cv, rng, TF_FRONDS[0])
    paint_fern_frond(cv, rng, TF_FRONDS[1], tint=np.array([1.1, 1.04, 0.86], np.float32))
    paint_fern_frond(cv, rng, TF_DEAD, dead=True, npair=22)
    for rect in JF_STRAPS:
        paint_strap(cv, rng, rect)
    paint_nuts(cv, rng, CO_NUTS)
    paint_dates(cv, rng, DP_DATES)
    # the whole crowns
    co = coco_col(False)
    paint_crown(cv, rng, CO_WHOLE, CO_FY, CO_PPM, [f[:4] for f in crown_fronds(rng, 17, L=2.5, **CO_CROWN)], lambda r, f: co(r, False, f), 20.0, 3.2, 0.85)
    c = (np.array([(CO_WHOLE[0] + CO_WHOLE[2]) * 0.5, CO_WHOLE[3] - CO_FY * (CO_WHOLE[3] - CO_WHOLE[1])]))
    for sg in (-1, 1):  # (its nuts)
        for k in range(2):
            dot(cv, c + np.array([sg * (5 + 5 * k), 9 + 6 * k]), 4.2, _mix(rgb(96, 124, 44), rgb(150, 140, 60), rng.random()), hamp=2.0, rough=0.5, hbase=2.0, shade=0.25)
    c = np.array([(DP_WHOLE[0] + DP_WHOLE[2]) * 0.5, DP_WHOLE[3] - DP_FY * (DP_WHOLE[3] - DP_WHOLE[1])])
    skirt = [(a, math.radians(-68 + rng.normal(0, 5)), math.radians(14), rng.uniform(1.3, 1.75)) for a in np.linspace(0.2, 6.2, 9)]
    paint_crown(cv, rng, DP_WHOLE, DP_FY, DP_PPM, skirt, lambda r, f: dead_col(r, False, f), 9.0, 2.6, 0.7, rachis=(rgb(140, 110, 70), 2.2))
    paint_crown(cv, rng, DP_WHOLE, DP_FY, DP_PPM, [f[:4] for f in crown_fronds(rng, 22, L=2.7, **DP_CROWN)], lambda r, f: date_col(r, False, f), 13.0, 2.4,
                0.12, lift=0.75, rachis=(rgb(150, 150, 96), 2.2))
    for a in (-2.2, 2.3, 2.9):  # (its dates)
        p = c + np.array([math.sin(a) * 9, 5.0])
        cv.capsule(c, p, 1.2, 1.0, rgb(214, 160, 60), rgb(214, 160, 60), hamp=1.0, hbase=2.0)
        for _ in range(12):
            dot(cv, p + rng.normal(0, 1, 2) * np.array([3.0, 5.0]) + np.array([0, 6.0]), 1.5, _mix(rgb(214, 150, 48), rgb(150, 76, 34), rng.random()), hamp=0.8,
                rough=0.4, hbase=2.5)
    tf = [(a, e, d, L) for a, e, d, L, t in crown_fronds(rng, 15, (66, 22), (88, 72), 3.0, young=0.72)]
    skirt = [(a, math.radians(-74 + rng.normal(0, 5)), math.radians(10), rng.uniform(0.8, 1.1)) for a in np.linspace(0.4, 6.0, 7)]
    paint_crown(cv, rng, TF_WHOLE, TF_FY, TF_PPM, skirt, lambda r, f: _mix(rgb(96, 66, 40), rgb(150, 114, 74), r.random()), 8.0, 3.0, 0.7,
                rachis=(rgb(104, 76, 48), 2.0))
    paint_crown(cv, rng, TF_WHOLE, TF_FY, TF_PPM, tf, lambda r, f: fern_col(r), 19.0, 5.2, 0.6, rachis=(rgb(92, 104, 50), 2.2))
    jf = [(a, e, d, L) for a, e, d, L, t in crown_fronds(rng, 15, (74, 12), (70, 46), 1.36, young=0.7)]
    paint_crown(cv, rng, JF_FAR[0], 0.04, JF_PPM, jf, lambda r, f: fern_col(r), 17.0, 5.0, 0.35, rachis=(rgb(92, 104, 50), 2.2))
    st = [(a, e, d, L) for a, e, d, L, t in crown_fronds(rng, 16, (78, 22), (40, 62), 1.25, young=0.7)]
    paint_crown(cv, rng, JF_FAR[1], 0.04, JF_PPM, st, lambda r, f: _mix(rgb(60, 110, 32), rgb(128, 168, 58), r.random()), 0, 0, 0, blade=30.0)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def frond(mb, rng, p0, az, el0, drop, L, w, rect, cn, nseg=3, twist=0.0, roll=0.0, fold=0.0):
    """A frond on a strip of `nseg` quads: from p0 out along `az`, setting out at elevation el0 and falling
    over by `drop` along its length, rolled about its midrib by `roll` at its foot and `twist` more at its tip.
    `fold`: its two halves are a strip each, hanging from the midrib by that angle (a roof; a trough if negative),
    so that it is not a line when seen edge on."""
    out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
    p, rows = np.array(p0, float), []
    for s in range(nseg + 1):
        f = s / nseg
        e = el0 - drop * f ** 1.3
        d = out * math.cos(e) + UP * math.sin(e)
        r = roll + twist * f
        side = tang * math.cos(r) + np.cross(d, tang) * math.sin(r)
        rows.append((p.copy(), side * w, f, np.cross(d, side) * (w * 0.5 * math.sin(fold))))
        if s < nseg:
            e = el0 - drop * ((s + 0.5) / nseg) ** 1.3
            p = p + (out * math.cos(e) + UP * math.sin(e)) * L / nseg
    if not fold:
        card_strip(mb, rng, [r[:3] for r in rows], rect, cn)
        return
    u = (0.0, 1.0) if rng.random() < 0.5 else (1.0, 0.0)
    k = math.cos(fold) * 0.5
    for (ca, sa, fa, ha), (cb, sb, fb, hb) in zip(rows, rows[1:]):
        for i in (0, 1):
            sg = 2 * i - 1
            pts = [ca, ca + sg * sa * k + ha, cb + sg * sb * k + hb, cb]
            uv = [cell_uv(rect, 0.5, fa), cell_uv(rect, u[i], fa), cell_uv(rect, u[i], fb), cell_uv(rect, 0.5, fb)]
            mb.quad(pts, uv, [cn(q) for q in pts])


def crown_cards(mb, rng, heart, width, rect, fy0, below, above, cn, n=3):
    """A whole crown from the side on `n` crossed cards through its heart, as much of the cell as it fills."""
    hc = width * (rect[3] - rect[1]) / (rect[2] - rect[0])  # the whole cell's height in metres
    a0 = rng.uniform(0, math.pi)
    for i in range(n):
        az = a0 + i * math.pi / n + rng.normal(0, 0.06)
        side = np.array([math.cos(az), 0, math.sin(az)]) * width
        card_strip(mb, rng, [(heart - UP * below, side, fy0 - below / hc), (heart + UP * above, side, fy0 + above / hc)], rect, cn)


def _crown_normal(heart):
    return lambda p: unit(unit(np.asarray(p, float) - heart + 1e-6) * 0.55 + UP * 0.6)


def build_coconut(seed, cy, lean, nfr, L, far=False):
    """A coconut palm: the trunk swollen at its foot, leaning out and curving up to its crown at `cy`, `lean`
    metres off; `nfr` fronds, the young ones standing up, the old ones hanging, all twisting towards their
    tips; a bunch of nuts under them. The far twin is the stem and the crown on crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    top = np.array([lean, cy, 0.0])
    path = bezier(np.zeros(3), np.array([lean * 0.12, cy * 0.5, rng.normal(0, 0.1)]), top, 3)
    cn = _crown_normal(top + UP * 0.3)
    if far:
        tube(mb, path, [0.2, 0.125, 0.11, 0.1], 3, CO_TRUNK, CO_VPER, ground=True)
        crown_cards(mb, rng, top, 2 * L * 0.97, CO_WHOLE, CO_FY, 1.75, 1.85, cn)
        return mb
    tube(mb, path, [0.21, 0.13, 0.112, 0.095], 5, CO_TRUNK, CO_VPER, ground=True, v0=rng.uniform(0, 2))
    for az, el0, drop, ln, t in crown_fronds(rng, nfr, L=L, **CO_CROWN):
        rect = CO_FRONDS[1 if t > 0.55 and rng.random() < 0.6 else 0]  # the older fronds are the lower ones
        w = ln * (rect[2] - rect[0]) / (rect[3] - rect[1]) * 1.4
        frond(mb, rng, top, az, el0, drop, ln, w, rect, cn, 3, twist=(1 if rng.random() < 0.5 else -1) * rng.uniform(0.3, 0.9), roll=rng.normal(0, 0.15),
              fold=math.radians(rng.uniform(32, 46)))  # (the leaflets hang either side of the midrib)
    a0 = rng.uniform(0, math.pi)
    for i in range(2):
        az = a0 + i * math.pi / 2
        card(mb, rng, top - UP * 0.02, -UP, np.array([math.cos(az), 0, math.sin(az)]), 0.78, 0.78 * (CO_NUTS[2] - CO_NUTS[0]) / (CO_NUTS[3] - CO_NUTS[1]), CO_NUTS, cn)
    return mb


def build_date(seed, cy, nfr, L, far=False):
    """A date palm: a stout straight trunk of old leaf bases, widest at the foot and under the crown at `cy`;
    `nfr` stiff fronds in a round head, the dead ones hanging down the trunk under it, bunches of dates."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    top = np.array([rng.normal(0, 0.12), cy, rng.normal(0, 0.12)])
    at = lambda y: top * (y / cy)
    cn = _crown_normal(top + UP * 0.3)
    vper = cy + 0.6  # (the strip's whole height: the leaf bases all point up)
    if far:
        tube(mb, [at(0), at(0.5), at(cy)], [0.29, 0.22, 0.24], 3, DP_TRUNK, vper, ground=True)
        crown_cards(mb, rng, top, 2 * L * 0.97, DP_WHOLE, DP_FY, 1.75, 2.1, cn)
        return mb
    tube(mb, [at(0), at(0.45), at(cy - 1.0), at(cy - 0.15), at(cy + 0.3)], [0.31, 0.225, 0.205, 0.27, 0.06], 5, DP_TRUNK, vper, ground=True)
    aspect = lambda r: (r[2] - r[0]) / (r[3] - r[1])
    for az, el0, drop, ln, t in crown_fronds(rng, nfr, L=L, young=0.8, **DP_CROWN):
        frond(mb, rng, top, az, el0, drop, ln, ln * aspect(DP_FROND) * 1.3, DP_FROND, cn, 2, twist=rng.normal(0, 0.3), roll=rng.normal(0, 0.3),
              fold=-math.radians(rng.uniform(30, 42)))  # (the leaflets stand up off the midrib in a trough)
    a0 = rng.uniform(0, 6.28)
    for k in range(6):  # the skirt
        az = a0 + 2 * math.pi * (k + rng.uniform(-0.25, 0.25)) / 6
        out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        h = min(rng.uniform(1.5, 1.95), cy - 3.1)  # (clear of the 2.6 m under which there is only the trunk)
        b = rng.normal(0, 0.4)
        card(mb, rng, at(cy - 0.3) + out * 0.2, unit(out * rng.uniform(0.25, 0.42) - UP), unit(tang * math.cos(b) + out * math.sin(b)), h, h * aspect(DP_DEAD) * 1.35,
             DP_DEAD, cn)
    for k in range(3):  # the dates
        az = a0 + 1.0 + 2 * math.pi * (k + rng.uniform(-0.2, 0.2)) / 3
        out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        h = rng.uniform(0.8, 0.95)
        card(mb, rng, at(cy - 0.12) + out * 0.2, unit(out * 0.75 - UP), tang, h, h * aspect(DP_DATES), DP_DATES, cn)
    return mb


def build_treefern(seed, cy, lean, nfr, L, el, drop, far=False):
    """A tree fern: a fibrous trunk, thick with roots at the foot, a little crooked, to its crown at `cy`; `nfr`
    big fronds arching out and over, last year's hanging dead against the trunk."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    top = np.array([lean, cy, 0.0])
    path = bezier(np.zeros(3), np.array([lean * 0.2, cy * 0.5, rng.normal(0, 0.08)]), top, 2 if far else 3)
    cn = _crown_normal(top + UP * 0.2)
    aspect = lambda r: (r[2] - r[0]) / (r[3] - r[1])
    if far:
        tube(mb, path, [0.24, 0.15, 0.14], 3, TF_TRUNK, 1.6, ground=True)
        crown_cards(mb, rng, top, 2 * L * 0.96, TF_WHOLE, TF_FY, min(1.15, cy - 1.0), 1.15, cn)
        return mb
    path.append(top + UP * 0.16)
    tube(mb, path, [0.25, 0.165, 0.145, 0.14, 0.04], 5, TF_TRUNK, 1.6, ground=True, v0=rng.uniform(0, 2))
    for az, el0, dr, ln, t in crown_fronds(rng, nfr, el, drop, L, young=0.72):
        rect = TF_FRONDS[int(rng.integers(2))]
        frond(mb, rng, top, az, el0, dr, ln, ln * aspect(rect) * 1.35, rect, cn, 3, twist=rng.normal(0, 0.25), roll=rng.normal(0, 0.15),
              fold=math.radians(rng.uniform(18, 28)))
    a0 = rng.uniform(0, 6.28)
    for k in range(5):  # last year's
        az = a0 + 2 * math.pi * (k + rng.uniform(-0.25, 0.25)) / 5
        out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        h = min(rng.uniform(1.0, 1.3), cy - 0.1 - 1.62)  # (clear of the 1.5 m under which there is only the trunk)
        b = rng.normal(0, 0.4)
        card(mb, rng, top - UP * 0.1 + out * 0.12, unit(out * rng.uniform(0.12, 0.3) - UP), unit(tang * math.cos(b) + out * math.sin(b)), h, h * aspect(TF_DEAD) * 2.2,
             TF_DEAD, cn)
    return mb


def build_fern(seed, size, ninner, nouter, rects, nseg=3, wide=1.3, el=((62, 80), (30, 52)), end=((0, 24), (-34, -10))):
    """A ground fern: fronds arching out from the middle, an inner ring standing up, an outer one bowing to the
    ground (as build_plants.py's fern)."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, 6.28)
    for i in range(ninner + nouter):
        inner = i < ninner
        az = a0 + 2 * math.pi * ((i + rng.uniform(-0.22, 0.22)) / ninner if inner else (i + 0.5 + rng.uniform(-0.22, 0.22)) / nouter)
        out, tang = np.array([math.cos(az), 0, math.sin(az)]), np.array([-math.sin(az), 0, math.cos(az)])
        ln = rng.uniform(0.82, 1.0) * (0.7 if inner else 1.0)
        e0, e1 = math.radians(rng.uniform(*el[0 if inner else 1])), math.radians(rng.uniform(*end[0 if inner else 1]))
        rect = rects[int(rng.integers(len(rects)))]
        w = ln * (rect[2] - rect[0]) / (rect[3] - rect[1]) * wide
        roll = rng.normal(0, 0.2)
        p = out * 0.04
        rows = [(p, tang * w, 0.0)]
        for s in range(nseg):
            e = e0 + (e1 - e0) * (s + 0.5) / nseg
            p = p + (out * math.cos(e) + UP * math.sin(e)) * ln / nseg
            p[1] = max(p[1], 0.05)
            rows.append((p.copy(), unit(tang * math.cos(roll) + np.cross(out, tang) * math.sin(roll) * (s + 1) / nseg) * w, (s + 1) / nseg))
        card_strip(mb, rng, rows, rect, ground_normal)
    return fit(mb, size)


def build_fern_far(seed, size, rect):
    """The far twin: the whole plant from the side on three crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        az = a0 + i * math.pi / 3 + rng.normal(0, 0.08)
        side = np.array([math.cos(az), 0, math.sin(az)])
        card_strip(mb, rng, [(np.zeros(3), side * size[0], 0.02), (UP * size[1], side * size[0], 0.98)], rect, ground_normal)
    return fit(mb, size)


# Extents (x, y, z) of the plain models these replace: the new ones stay within 15%.
OLD_SIZE = {"palm_0": (4.58, 6.76, 4.96), "palm_1": (4.41, 6.76, 4.86), "datepalm_0": (5.25, 8.09, 5.37), "datepalm_1": (5.06, 6.89, 5.20),
            "treefern_0": (5.62, 4.20, 5.76), "treefern_1": (5.71, 3.30, 6.28), "junglefern_0": (2.70, 0.66, 2.67), "junglefern_1": (2.42, 0.74, 2.40)}
TF0 = dict(el=(64, 26), drop=(88, 74))
TF1 = dict(el=(52, 24), drop=(82, 56))
PLANTS = {
    # name: (atlas, builder, triangle limit)
    "palm_0": (ATLAS, lambda: build_coconut(2101, 5.0, 0.6, 12, 2.5), 184),
    "palm_1": (ATLAS, lambda: build_coconut(2112, 4.9, 1.0, 12, 2.45), 184),
    "datepalm_0": (ATLAS, lambda: build_date(2201, 5.9, 18, 2.72), 210),
    "datepalm_1": (ATLAS, lambda: build_date(2212, 4.72, 18, 2.65), 210),
    "treefern_0": (ATLAS, lambda: build_treefern(2301, 3.1, 0.25, 12, 3.0, **TF0), 200),
    "treefern_1": (ATLAS, lambda: build_treefern(2312, 2.25, -0.3, 12, 3.1, **TF1), 200),
    "junglefern_0": (ATLAS, lambda: build_fern(2401, OLD_SIZE["junglefern_0"], 5, 8, TF_FRONDS), 90),
    "junglefern_1": (ATLAS, lambda: build_fern(2412, OLD_SIZE["junglefern_1"], 5, 9, JF_STRAPS, nseg=2, wide=0.95, el=((60, 80), (34, 56)), end=((30, 50), (-22, 4))), 90),
    "palm_0_far": (ATLAS, lambda: build_coconut(2101, 5.0, 0.6, 0, 2.5, far=True), 24),
    "palm_1_far": (ATLAS, lambda: build_coconut(2112, 4.9, 1.0, 0, 2.45, far=True), 24),
    "datepalm_0_far": (ATLAS, lambda: build_date(2201, 5.9, 0, 2.72, far=True), 24),
    "datepalm_1_far": (ATLAS, lambda: build_date(2212, 4.72, 0, 2.65, far=True), 24),
    "treefern_0_far": (ATLAS, lambda: build_treefern(2301, 3.1, 0.25, 0, 3.0, far=True, **TF0), 24),
    "treefern_1_far": (ATLAS, lambda: build_treefern(2312, 2.25, -0.3, 0, 3.1, far=True, **TF1), 24),
    "junglefern_0_far": (ATLAS, lambda: build_fern_far(2421, (2.4, 0.62, 2.4), JF_FAR[0]), 9),
    "junglefern_1_far": (ATLAS, lambda: build_fern_far(2422, (2.2, 0.7, 2.2), JF_FAR[1]), 9),
}
# model prefix: the cells of its leaves, for colours()
LEAVES = {"palm_": CO_FRONDS, "datepalm_": [DP_FROND], "treefern_": TF_FRONDS, "junglefern_0": TF_FRONDS, "junglefern_1": JF_STRAPS}
TREES = ("palm_", "datepalm_", "treefern_")
CLEAR = {"palm_": 2.9, "datepalm_": 2.6}  # below this a palm is only its trunk (its fronds' tips hang no lower)


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = [ATLAS], PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:  # sizes; nothing but the trunks below 1.5 m; a far twin a third of the near model at most
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"])
        tris = j["accessors"][pr["indices"]]["count"] // 3
        size = pos.max(0) - pos.min(0)
        near = name[:-4] if name.endswith("_far") else name
        ratio = size / np.array(OLD_SIZE[near])
        tol = 0.25 if name.endswith("_far") else 0.15
        bad, note = [], ""
        if np.abs(ratio - 1).max() > tol:
            bad.append("size %s of the old model's" % ratio.round(2).tolist())
        if near.startswith(TREES):
            clear = next((v for k, v in CLEAR.items() if near.startswith(k)), 1.5)
            low = pos[pos[:, 1] < clear - 0.01]
            reach = float(np.hypot(low[:, 0], low[:, 2]).max())
            wide = pos[(np.hypot(pos[:, 0] - pos[:, 0].mean(), pos[:, 2] - pos[:, 2].mean()) > 1.0) & (pos[:, 1] > 1.0)]
            note = "  reach below %.1f m %.2f, the crown down to %.2f m" % (clear, reach, wide[:, 1].min())
            if reach > 0.5 and not name.endswith("_far"):
                bad.append("reaches %.2f m below %.1f m" % (reach, clear))
        if name.endswith("_far"):
            nj, _ = bu.load_glb(os.path.join(MODEL_DIR, near + ".glb"))
            nt = nj["accessors"][nj["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
        print("%-18s %3d triangles  size %s (x%s)%s%s" % (name, tris, size.round(2).tolist(), ratio.round(2).tolist(), note, "".join("   FAIL: " + s for s in bad)))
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
        print('{"%s", 0x%02x%02x%02x},' % (name, *(int(round(v * 255)) for v in s)))
    for name, rects in (("coconut", CO_FRONDS + [CO_WHOLE]), ("date", [DP_FROND, DP_DEAD, DP_WHOLE]), ("tree fern", TF_FRONDS + [TF_DEAD, TF_WHOLE]),
                        ("ferns", JF_STRAPS + JF_FAR)):
        print("%-9s cut-out cover %.0f%%" % (name, 100 * np.mean([mask[r[1]:r[3], r[0]:r[2]].mean() for r in rects])))


# ----------------------------------------------------------------------------------------------
# previews
# ----------------------------------------------------------------------------------------------
bm.GROUND[ATLAS] = (0.3, 0.26, 0.16, 1)
ROWS = [  # (the models, the picture's height, the gap between them, the camera's elevation)
    (["palm_0", "palm_1", "datepalm_0", "datepalm_1", "treefern_0", "treefern_1"], 900, 0.5, 3.0),
    (["palm_0_far", "palm_1_far", "datepalm_0_far", "datepalm_1_far", "treefern_0_far", "treefern_1_far"], 900, 0.5, 3.0),
    (["junglefern_0", "junglefern_1", "junglefern_0_far", "junglefern_1_far"], 560, 0.5, 12.0),
]


def render_one(name):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = name.startswith("junglefern")
    sc = bm.ground(bu.stage((640, 640) if small else (640, 800)), ATLAS)
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, -58, 16 if small else 5, fill=0.8 if small else 0.7)
    sc.render.filepath = os.path.join(PREV, name + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(out):
    """A row for each group beside a 1.8 m figure: the trees, their far twins, the ground ferns and theirs."""
    from PIL import Image
    rows = []
    for i, (names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/tropic_row_%d.png" % i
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
                if sel(name) and not name.endswith("_far") and "lineup" not in args:
                    render_one(name)
            if not names:
                render_lineup(os.path.join(PREV, "tropic_lineup.png"))
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
