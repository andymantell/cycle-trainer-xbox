# build_rainforest.py - what stands under and between the Rainforest's canopy trees (a Costa Rican lowland /
# premontane forest, seen from a trail): the wall of big leaves at the ground and the wood that hangs and lies
# in it, textured.
#
#   heliconia_0/1   clumps of Heliconia, 2 to 3 m: upright stalks with big paddle leaves like a banana's, some torn
#                   along their veins; _0 (H. latispatha / wagneriana) with upright red and yellow bracts, _1
#                   (H. rostrata) with hanging lobster claws.
#   bigleaf_0/1     clumps of large glossy leaves, 0.9 to 1.3 m: _0 an elephant ear (Xanthosoma / Philodendron:
#                   heart-shaped blades hanging from long stalks), _1 a Calathea / Dieffenbachia (broad ovals
#                   standing up in a rosette, some striped or spotted pale).
#   seedlings_0     a patch 1.5 m across of tree seedlings and herbs, 0.2 to 0.6 m, dead leaves lying between them.
#   rfpalm_0/1      slender understorey palms (Chamaedorea, Geonoma, a young Euterpe): a thin ringed stem (_1: a
#                   clump of three), arching pinnate fronds; only the stems below 2.2 m.
#   liana_0/1       lianas from the canopy (about 20 m) to the ground, to stand right beside a trunk: _0 woody
#                   ropes twining round one another, swinging out in loops; _1 a corkscrew and a curtain of
#                   aerial roots hanging plumb. A few leaves.
#   rfgiant_0       a buttressed canopy giant, 30 m: five plank buttresses, a straight mottled trunk mossed and
#                   lichened, bromeliads and bird's-nest ferns on trunk and limbs, a broad dark crown.
#   rflog_0/1       mossy fallen trunks, 7 and 8.5 m, half sunk in the litter: ferns, seedlings and bracket fungi
#                   on them, a jagged broken end; _1 with its root plate standing.
#
# The floor plants stand in thousands, so they are a few cards each (and have far twins: the heliconias the
# whole clump from the side on three crossed cards, the others a few of their own leaves); the taller ones
# need no twin (a far tree is its baked impostor). All share one atlas, "rainforest".
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_rainforest.py              # textures + models + check + previews
#     python3 -I tools/plants/build_rainforest.py textures     # only the atlas
#     python3 -I tools/plants/build_rainforest.py models       # only the .glb files, far twins too (needs the atlas)
#     python3 -I tools/plants/build_rainforest.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_rainforest.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_rainforest.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_rainforest.py models previews rfpalm_1     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{heliconia_0,heliconia_1,bigleaf_0,bigleaf_1,seedlings_0}.glb and their _far.glb twins,
#         {rfpalm_0,rfpalm_1,liana_0,liana_1,rfgiant_0,rflog_0,rflog_1}.glb
#     game/assets/plants/textures/rainforest_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, rainforest_lineup.png
#
# Conventions as build_tropic.py and build_wild.py (whose helpers this imports): Y up, metres, origin at the
# base, one mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:rainforest", no images
# embedded, baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside
# [0,1]. The palms have nothing but their stems below 2.2 m (core/scenery.cpp's girth(), which keeps a trail
# clear of them); the logs' undersides are a little under the ground (they lie settled in the litter). Fixed
# seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_more as bm  # noqa: E402
import build_tropic as bt  # noqa: E402
import build_wild as bw  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, cell_uv, fbm, finish_cards, fit, ground_normal, rgb, smoothstep, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, bezier, card, finish_plant, gnarl, paint_bark, tube  # noqa: E402
from build_broadleaf import _fits, leaf2  # noqa: E402
from build_more import dot  # noqa: E402
from build_wild import _blotch, _creases, _sub  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "rainforest"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
RG_BARK = (0, 0, 88, 1024)  # the giant's bark: mottled grey-brown, mossed, lichened (a quarter of the way round the trunk)
LOG_BARK = (88, 0, 176, 1024)  # a fallen trunk's: dark and rotten, moss down the strip's middle (half the way round: its top)
LN_BARK = (176, 0, 208, 1024)  # a liana's: a woody rope
PM_STEM = (208, 0, 228, 1024)  # an understorey palm's stem: green going grey, ringed
STALK = (228, 0, 240, 1024)  # a green stalk
HL_LEAVES = [(240, 0, 376, 380), (376, 0, 512, 380)]  # a heliconia's leaf on its stalk (the foot at the bottom centre): whole; torn
PM_FRONDS = [(512, 0, 636, 380), (636, 0, 760, 380)]  # a palm's frond from above
CURTAIN = (760, 0, 808, 380)  # aerial roots hanging (it joins its own mirror image above and below)
HL_UP = (808, 0, 904, 190)  # a heliconia's upright bracts
LN_LEAVES = (808, 190, 904, 380)  # a climber's shoot in leaf
HL_HANG = (904, 0, 1024, 250)  # a heliconia's hanging bracts (they hang from the top centre)
FUNGI = (904, 250, 1024, 380)  # bracket fungi from above (the wood they grow from along the bottom)
EARS = [(240, 380, 410, 620), (410, 380, 580, 620)]  # an elephant ear's blade, its tip up, the stalk's end a quarter of the way up
CALS = [(580, 380, 700, 620), (700, 380, 820, 620)]  # a Calathea's leaf on its stalk: striped; spotted
BROM = (820, 380, 1024, 510)  # a bromeliad from the side
NEST = (820, 510, 1024, 620)  # a bird's-nest fern from the side
RG_SPRAYS = [(240, 620, 440, 820), (440, 620, 640, 820)]  # a bough of the giant's crown
RG_CLOUD = (640, 620, 860, 820)  # a mass of its leaves
RG_BUTT = (860, 620, 1024, 820)  # a buttress from the side, the trunk on its left (not on a model now: the giant's are solid, in RG_BARK)
SEEDS = [(240, 820, 340, 1024), (340, 820, 440, 1024), (440, 820, 540, 1024)]  # a tree seedling; a herb; a sapling and a palm seedling
LITTER = (540, 820, 640, 920)  # dead leaves on the ground, from above
LOG_END = (540, 920, 640, 1024)  # a broken trunk's end: dark rotten wood
ROOTS = (640, 820, 790, 970)  # a fallen tree's root plate, end on
HL_FAR = [(790, 820, 907, 1024), (907, 820, 1024, 1024)]  # a whole clump of heliconia from the side (far twins)
RG_VPER, RG_WRAPS = 12.0, 4  # metres of the giant's trunk to the strip, and strips round it
LOG_VPER = 7.0
ROOT_FY = 0.5

# (dark, light) ends of the leaves' greens
DEEP = (rgb(20, 56, 24), rgb(64, 118, 40))  # the deep glossy green of the shade
MID = (rgb(34, 78, 28), rgb(92, 146, 48))
FRESH = (rgb(74, 122, 36), rgb(150, 182, 68))  # new growth


def aspect(r):
    return (r[2] - r[0]) / (r[3] - r[1])


# ----------------------------------------------------------------------------------------------
# painting: helpers
# ----------------------------------------------------------------------------------------------
def erase(cv, a, b, ra, rb):
    """Cut a tapering slit out of what is painted."""
    r = max(ra, rb)
    win = cv.window(min(a[0], b[0]) - r, min(a[1], b[1]) - r, max(a[0], b[0]) + r, max(a[1], b[1]) + r)
    if win is None:
        return
    sub, x, y = win
    dx, dy = b[0] - a[0], b[1] - a[1]
    l2 = max(dx * dx + dy * dy, 1e-9)
    t = np.clip(((x - a[0]) * dx + (y - a[1]) * dy) / l2, 0, 1)
    d = np.hypot(x - (a[0] + t * dx), y - (a[1] + t * dy))
    k = 1 - np.clip(0.5 - (d - (ra + (rb - ra) * t)) * cv.pxs, 0, 1)
    cv.rgb[sub] *= k[..., None]
    cv.a[sub] *= k
    cv.rough[sub] *= k
    cv.hgt[sub] *= k


def blade(cv, rng, p, ang, ln, hw, lo, hi, rect, nv=0, vk=0.6, vein=0.0, vcol=None, rib=None, rough=0.3, hbase=0.0, hamp=1.6, s0=0.0, sinus=None,
          stripe=None, tone=0.0):
    """A big leaf's blade from `p` along `ang` (0 = up, clockwise), `ln` long; hw(s): its half width at s = 0..1
    of its length (from s0 < 0: a heart's lobes behind the stalk, parted by sinus(s)). `nv` side veins sweeping
    forward by `vk`, corrugating it, drawn pale by `vein`; rib = (colour, half width); stripe = (colour, strength,
    bands): pale bands between the veins. One half of it catches more light than the other."""
    d = _dir(ang)
    n = np.array([-d[1], d[0]])
    W = float(np.max(hw(np.linspace(s0, 1, 96)))) + 2
    cs = [np.asarray(p, float) + d * ln * s + n * sg * W for s in (s0, 1.0) for sg in (-1, 1)]
    win = cv.window(min(c[0] for c in cs), min(c[1] for c in cs), max(c[0] for c in cs), max(c[1] for c in cs))
    if win is None:
        return
    sub, x, y = win
    al = ((x - p[0]) * d[0] + (y - p[1]) * d[1]) / ln
    ac = (x - p[0]) * n[0] + (y - p[1]) * n[1]
    s = np.clip(al, s0, 1)
    h = hw(s)
    sd = np.maximum(np.abs(ac) - h, np.maximum(s0 - al, al - 1) * ln)
    if sinus is not None:
        sd = np.maximum(sd, sinus(s) - np.abs(ac))
    cov = np.clip(0.5 - sd * cv.pxs, 0, 1)
    cov = cov * ((x > rect[0] + 1.5) & (x < rect[2] - 1.5) & (y > rect[1] + 1.5) & (y < rect[3] - 1.5))
    if not cov.any():
        return
    q = np.clip(ac / np.maximum(h, 1e-6), -1, 1)
    aq = np.abs(q)
    c = np.cos(2 * np.pi * (s * nv - vk * aq)) if nv else np.zeros_like(q)
    sg = 1 if rng.random() < 0.5 else -1
    t = np.clip(0.5 + 0.26 * q * sg + 0.2 * c + tone + 0.08 * np.sin(s * 5 + rng.uniform(0, 6)), 0, 1)
    col = lo + (hi - lo) * t[..., None]
    if stripe is not None:
        band = smoothstep(0.1, 0.7, np.cos(2 * np.pi * (s * stripe[2] - vk * aq))) * smoothstep(0.97, 0.78, aq) * smoothstep(0.05, 0.16, aq)
        col = col + (stripe[0] - col) * (stripe[1] * band)[..., None]
    if vein:
        vl = smoothstep(0.86, 1.0, c) * smoothstep(1.0, 0.9, aq)
        col = col + ((vcol if vcol is not None else hi * 1.2) - col) * (vein * vl)[..., None]
    col = col * (1 - 0.12 * smoothstep(0.82, 1.0, aq) - 0.08 * (1 - s))[..., None]
    hgt = hbase + hamp * (1 - 0.6 * q * q) + 0.5 * c
    if rib is not None:
        rw = rib[1] * (1 - 0.65 * np.clip(s, 0, 1))
        m = smoothstep(rw + 0.8, rw - 0.4, np.abs(ac)) * (al > min(s0, 0.0) * 0.2 - 0.02)
        col = col + (rib[0] - col) * m[..., None]
        hgt = hgt + 1.2 * m
    cv.put(sub, cov, col, hgt, rough)


def tear(cv, p, ang, ln, hw, nv, vk, s_edge, side, depth, w):
    """A slit in a blade from its margin at `s_edge` in along the vein, `depth` of the way to the midrib."""
    d = _dir(ang)
    n = np.array([-d[1], d[0]])
    at = lambda q: np.asarray(p, float) + d * ln * (s_edge - vk * (1 - q) / max(nv, 1)) + n * side * q * float(hw(np.array(s_edge)))
    erase(cv, at(1.12), at(1 - depth), w, 0.35)


def strap(cv, rng, p, a0, bend, ln, w, lo, hi, rect, rough=0.4, hbase=0.0, n=10, rib=None, m=3):
    """A long narrow leaf arching: from p along a0, turning by `bend` over its length."""
    q, a = np.array(p, float), a0
    prof = lambda f: (1 - f) ** 0.6 * min(1.0, 0.45 + 3 * f) + 0.06
    pts = [q.copy()]
    for i in range(n):
        a += bend / n
        q2 = q + _dir(a) * ln / n
        if not _inside(q2, rect, m):
            break
        cv.capsule(q, q2, w * 0.5 * prof(i / n), w * 0.5 * prof((i + 1) / n), _mix(lo, hi, i / n), _mix(lo, hi, (i + 1) / n), hamp=1.3, rough=rough,
                   shade=0.28, hbase=hbase)
        q = q2
        pts.append(q.copy())
    if rib is not None:
        for a_, b_ in zip(pts, pts[1:-1]):
            cv.capsule(a_, b_, 0.6, 0.5, rib, rib, hamp=0.5, rough=rough, shade=0.0, hbase=hbase + 1.2)
    return q


def stem(cv, pts, w0, w1, ca, cb, rough=0.6, hbase=0.2):
    n = len(pts) - 1
    for i in range(n):
        fa, fb = i / n, (i + 1) / n
        cv.capsule(pts[i], pts[i + 1], _mix(w0, w1, fa) * 0.5, _mix(w0, w1, fb) * 0.5, _mix(ca, cb, fa), _mix(ca, cb, fb), hamp=1.4, rough=rough, shade=0.25,
                   hbase=hbase)


def leaf_col(rng, pal=MID, shaded=False, fresh=0.0):
    c = _mix(pal[0], pal[1], rng.random() ** 1.2)
    if rng.random() < fresh:
        c = _mix(FRESH[0], FRESH[1], rng.random())
    return c * (0.62 if shaded else 1.0) * rng.uniform(0.93, 1.07)


# ----------------------------------------------------------------------------------------------
# painting: wood
# ----------------------------------------------------------------------------------------------
def paint_giant_bark(cv, rng, rect):
    """A big rainforest tree's bark: grey-brown, shallowly fissured, wet and dark in streaks, mottled with crusts
    of pale lichen and sheets of moss."""
    paint_bark(cv, rng, rect, rgb(44, 37, 30), rgb(98, 86, 70), rgb(138, 126, 106), 5.0, 0, 0.34, warm=rgb(104, 86, 60))
    cv.hgt[_sub(rect)] *= 0.8
    _blotch(cv, rng, rect, rgb(54, 46, 38), 0.6, 0.7, beta=2.2, fmin=1, sy=0.35)  # where the rain runs down it
    _blotch(cv, rng, rect, rgb(168, 172, 150), 1.05, 0.75, beta=2.3, fmin=3)  # lichen: pale grey-green crusts
    _blotch(cv, rng, rect, rgb(150, 132, 112), 1.3, 0.6, beta=2.2, fmin=4)  # pinkish ones
    m = _blotch(cv, rng, rect, rgb(52, 80, 34), 0.95, 0.85, beta=2.7, fmin=1, sy=0.6)  # moss
    m2 = _blotch(cv, rng, rect, rgb(92, 122, 44), 1.5, 0.8, beta=2.4, fmin=2)  # brighter cushions of it
    cv.hgt[_sub(rect)] += 1.6 * m + 1.2 * m2
    _creases(cv, rng, rect, 0.2, fmin=12, sx=6.0)
    cv.rough[_sub(rect)] = np.clip(cv.rough[_sub(rect)] + 0.04 * m, 0, 1)


def paint_log_bark(cv, rng, rect):
    """A fallen trunk's bark: dark, sodden, rotting; a thick fleece of moss along its top (the strip's middle)."""
    paint_bark(cv, rng, rect, rgb(30, 23, 17), rgb(72, 56, 40), rgb(108, 88, 62), 7.0, 0, 0.4, warm=rgb(84, 62, 38), plates=0.3)
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    X = ((np.arange(w) + 0.5) / w)[None, :]
    n = fbm(rng, h, w, 2.3, 2, sx=1.0, sy=0.5)
    fine = fbm(rng, h, w, 1.2, 12)
    top = 0.5 + 0.5 * np.cos(2 * np.pi * (X - 0.5))  # 1 along the top, 0 at the sides
    m = smoothstep(0.42, 0.68, top + 0.16 * n) * (0.86 + 0.14 * smoothstep(-0.5, 0.5, fine))
    moss = rgb(40, 70, 26) + (rgb(104, 136, 46) - rgb(40, 70, 26)) * np.clip(0.5 + 0.3 * fine + 0.25 * n, 0, 1)[..., None]
    s = _sub(rect)
    cv.rgb[s] = cv.rgb[s] + (moss - cv.rgb[s]) * m[..., None]
    cv.hgt[s] = cv.hgt[s] * (1 - 0.5 * m) + m * (2.5 + 1.2 * fine)
    _blotch(cv, rng, rect, rgb(150, 150, 128), 1.5, 0.5, beta=2.2, fmin=4)  # a little lichen on the sides
    cv.rough[s] = np.clip(cv.rough[s] + 0.05 * m, 0, 1)


def paint_liana_bark(cv, rng, rect):
    """A liana's bark: brown, corded, the cords spiralling; a little moss."""
    paint_bark(cv, rng, rect, rgb(40, 31, 23), rgb(92, 74, 54), rgb(136, 114, 84), 9.0, 2, 0.4, warm=rgb(110, 88, 56))
    _blotch(cv, rng, rect, rgb(60, 84, 36), 1.0, 0.7, beta=2.5, fmin=1, sy=0.3)
    _creases(cv, rng, rect, 0.2, fmin=10, sx=3.0)


def paint_palm_stem(cv, rng, rect, rings=12):
    """An understorey palm's stem: smooth, dull green going grey-brown with lichen, a pale ring where each frond fell."""
    paint_bark(cv, rng, rect, rgb(50, 62, 38), rgb(88, 104, 62), rgb(122, 134, 88), 10.0, 0, 0.15, warm=rgb(120, 112, 86))
    cv.hgt[_sub(rect)] *= 0.4
    _blotch(cv, rng, rect, rgb(128, 122, 100), 0.7, 0.7, beta=2.4, fmin=1)
    _blotch(cv, rng, rect, rgb(166, 170, 150), 1.3, 0.6, beta=2.2, fmin=3)
    w, h = (rect[2] - rect[0]) * SS, (rect[3] - rect[1]) * SS
    y = ((np.arange(h) + 0.5) / h * rings)[:, None] + np.zeros((1, w))
    d = (y - np.floor(y) - 0.5) * (h / SS / rings)  # final pixels from the ring (in the middle of its cell: the strip mirrors)
    groove, lip = np.exp(-(d / 1.6) ** 2), np.exp(-((np.abs(d) - 3.4) / 2.0) ** 2)
    s = _sub(rect)
    col = cv.rgb[s]
    col = col + (rgb(52, 46, 34) - col) * (0.7 * groove)[..., None]
    col = col + (rgb(160, 160, 128) - col) * (0.35 * lip)[..., None]
    cv.rgb[s] = col
    cv.hgt[s] += 2.0 * lip - 2.2 * groove
    cv.rough[s] = np.clip(cv.rough[s] - 0.15, 0, 1)


def paint_stalk(cv, rng, rect):
    paint_bark(cv, rng, rect, rgb(40, 76, 30), rgb(72, 114, 44), rgb(110, 148, 62), 14.0, 0, 0.1, warm=rgb(120, 140, 60))
    cv.hgt[_sub(rect)] *= 0.4
    cv.rough[_sub(rect)] = 0.45


def paint_log_end(cv, rng, rect):
    """Where a trunk broke: dark rotten heartwood, splintered, hollow at the middle, moss creeping in from the rim."""
    c = np.array([(rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5])
    R = min(rect[2] - rect[0], rect[3] - rect[1]) * 0.5 - 3
    win = cv.window(rect[0] + 2, rect[1] + 2, rect[2] - 2, rect[3] - 2)
    sub, x, y = win
    r = np.hypot(x - c[0], y - c[1]) / R
    th = np.arctan2(y - c[1], x - c[0])
    ph = rng.uniform(0, 6.28, 3)
    ray = 0.5 + 0.5 * np.sin(th * 23 + ph[0] + 3 * r) * np.sin(th * 7 + ph[1])
    rim = 1 + 0.05 * np.sin(th * 9 + ph[2]) + 0.03 * np.sin(th * 17 + ph[0])
    cov = np.clip(0.5 - (r - rim) * R * cv.pxs, 0, 1) * ((x > rect[0] + 2) & (x < rect[2] - 2) & (y > rect[1] + 2) & (y < rect[3] - 2))
    col = rgb(22, 16, 12) + (rgb(84, 64, 44) - rgb(22, 16, 12)) * smoothstep(0.1, 0.8, r)[..., None]
    col = col * (0.75 + 0.45 * ray)[..., None]
    ring = 0.5 + 0.5 * np.cos(r * 40)
    col = col * (0.9 + 0.12 * ring)[..., None]
    moss = smoothstep(0.78, 1.0, r + 0.1 * np.sin(th * 5 + ph[1]))
    col = col + (rgb(58, 86, 34) - col) * (0.8 * moss)[..., None]
    cv.put(sub, cov, col, 2.0 * smoothstep(0.0, 0.7, r) + 1.2 * ray, 0.9)


def paint_roots(cv, rng, rect):
    """A fallen tree's root plate, end on: a disc of dark earth held in the roots, which stand out of it all round,
    broken off; small stones; moss beginning on it."""
    c = np.array([(rect[0] + rect[2]) * 0.5, rect[3] - ROOT_FY * (rect[3] - rect[1])])
    R = (rect[2] - rect[0]) * 0.5 - 5
    for i in range(300):  # the earth
        a, r = rng.uniform(0, 6.28), R * 0.74 * math.sqrt(rng.random())
        p = c + np.array([math.cos(a), math.sin(a) * 0.95]) * r
        if not _inside(p, rect, 8):
            continue
        k = rng.random()
        col = _mix(rgb(34, 25, 18), rgb(84, 60, 40), k)
        if rng.random() < 0.1:
            col = _mix(rgb(50, 76, 30), rgb(86, 112, 42), rng.random())  # moss
        elif rng.random() < 0.06:
            col = _mix(rgb(110, 104, 96), rgb(150, 144, 132), rng.random())  # a stone
        dot(cv, p, rng.uniform(3.5, 8.0), col, hamp=2.0, rough=0.95, hbase=rng.uniform(0, 1.5), shade=0.3)
    for i in range(26):  # the roots
        a = 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / 26
        p, L = c + np.array([math.cos(a), math.sin(a)]) * R * rng.uniform(0.05, 0.3), R * rng.uniform(0.6, 1.02)
        w = rng.uniform(3.0, 7.5)
        n = int(L / 5)
        pts = [p.copy()]
        for k in range(n):
            a += rng.normal(0, 0.16)
            q = pts[-1] + np.array([math.cos(a), math.sin(a)]) * 5
            if not _inside(q, rect, 4):
                break
            pts.append(q)
        if len(pts) > 2:
            tone = rng.uniform(0.8, 1.1)
            stem(cv, pts, w, 1.2, rgb(70, 54, 38) * tone, rgb(128, 104, 74) * tone, rough=0.85, hbase=2.0)
    for i in range(7):  # the trunk's own wood at the middle
        a = rng.uniform(0, 6.28)
        dot(cv, c + np.array([math.cos(a), math.sin(a)]) * rng.uniform(0, 0.16) * R, rng.uniform(5, 9), _mix(rgb(56, 42, 30), rgb(96, 76, 54), rng.random()),
            hamp=2.4, rough=0.9, hbase=2.5, shade=0.3)


def paint_curtain(cv, rng, rect):
    """Aerial roots hanging: three or four thin cords, each straight but for a slow sway, some forking; they meet
    the cell's top and bottom square, so that the cell joins its own mirror image."""
    y0, y1 = rect[1] + 2.5, rect[3] - 2.5
    for k, fx in enumerate((0.2, 0.47, 0.7, 0.86)):
        x0 = rect[0] + (rect[2] - rect[0]) * fx
        amp, ph, w = rng.uniform(1.5, 3.0), rng.uniform(0, 6.28), rng.uniform(1.6, 3.0) if k != 1 else 3.6
        f = lambda y: x0 + amp * math.sin(math.pi * (y - y0) / (y1 - y0)) * math.sin(3.0 * (y - y0) / (y1 - y0) + ph)
        ys = np.linspace(y0, y1, 40)
        tone = rng.uniform(0.85, 1.1)
        for ya, yb in zip(ys, ys[1:]):
            c = _mix(rgb(62, 48, 34), rgb(118, 98, 70), 0.5 + 0.5 * math.sin(ya * 0.21 + ph)) * tone
            cv.capsule((f(ya), ya), (f(yb), yb), w * 0.5, w * 0.5, c * 0.9, c, hamp=1.6, rough=0.85, shade=0.3, hbase=0.3 * k)
        if rng.random() < 0.8:  # moss on a stretch of it
            ya = rng.uniform(y0 + 30, y1 - 90)
            for y in np.arange(ya, ya + rng.uniform(30, 70), 3.0):
                dot(cv, (f(y) + rng.normal(0, 0.6), y), w * 0.5 + rng.uniform(0.2, 1.2), _mix(rgb(54, 84, 32), rgb(98, 128, 46), rng.random()), hamp=1.2,
                    rough=0.9, hbase=1.0 + 0.3 * k)


# ----------------------------------------------------------------------------------------------
# painting: leaves
# ----------------------------------------------------------------------------------------------
def paddle(W):
    return lambda s: W * np.sin(np.pi * np.clip(0.03 + 0.97 * s, 0, 1) ** 0.85) ** 0.5


def paint_heliconia_leaf(cv, rng, rect, torn):
    """A heliconia's leaf from above: a long stalk, channelled, and an oblong paddle of a blade with a stout pale
    midrib and fine veins running out from it side by side; `torn`: slit along them by the wind, as a banana's."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    h = rect[3] - rect[1]
    foot = np.array([cx, by])
    base = np.array([cx + rng.normal(0, 1.0), by - 0.2 * h])
    ln, W = 0.8 * h - 8, (rect[2] - rect[0]) * 0.5 - 7
    hw = paddle(W)
    lo, hi = (rgb(26, 70, 26), rgb(82, 138, 44)) if not torn else (rgb(34, 78, 26), rgb(100, 150, 48))
    stem(cv, [foot, (foot + base) * 0.5, base], 7.0, 5.0, rgb(58, 96, 36), rgb(96, 136, 52), rough=0.4)
    blade(cv, rng, base, 0.0, ln, hw, lo, hi, rect, nv=34, vk=0.9, vein=0.25, vcol=rgb(120, 164, 62), rib=(rgb(150, 178, 78), 3.4), rough=0.26)
    if torn:
        for _ in range(11):
            s, side = rng.uniform(0.12, 0.93), 1 if rng.random() < 0.5 else -1
            tear(cv, base, 0.0, ln, hw, 34, 0.9, s, side, rng.uniform(0.45, 0.9), rng.uniform(1.4, 3.4))
        for _ in range(3):  # the edge browned where it has frayed
            s, side = rng.uniform(0.3, 0.95), 1 if rng.random() < 0.5 else -1
            p = base + _dir(0.0) * ln * s + np.array([side * float(hw(np.array(s))) * 0.93, 0.0])
            dot(cv, p, rng.uniform(1.5, 2.6), rgb(128, 100, 52), hamp=0.3, rough=0.6, hbase=2.0)
    else:
        for _ in range(2):
            s, side = rng.uniform(0.3, 0.9), 1 if rng.random() < 0.5 else -1
            tear(cv, base, 0.0, ln, hw, 34, 0.9, s, side, rng.uniform(0.3, 0.6), 1.3)


def bract(cv, p, a, ln, wid, red, edge, hbase=1.0):
    """A boat-shaped bract: its keel `red`, its lip and tip `edge`."""
    leaf2(cv, p, a, ln, ln * wid, edge, peak=0.5, pw=0.8, hamp=1.6, rough=0.35, shade=0.2, rib=0.0, hbase=hbase)
    leaf2(cv, p, a, ln * 0.8, ln * wid * 0.62, red, peak=0.5, pw=0.8, hamp=1.8, rough=0.3, shade=0.25, rib=0.1, hbase=hbase + 0.6)


def paint_heliconia_up(cv, rng, rect):
    """Upright bracts (H. latispatha / wagneriana): a zigzag red stem above the leaves, a bract at each bend standing
    off it to one side and the other, orange-red with yellow lips, smaller towards the top."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    h = rect[3] - rect[1]
    n = 9
    pts = [np.array([cx, by]), np.array([cx, by - 0.2 * h])]
    for i in range(n):
        pts.append(np.array([cx + (2.6 if i % 2 else -2.6), by - (0.2 + 0.74 * (i + 1) / n) * h]))
    stem(cv, pts[:2], 4.0, 3.4, rgb(70, 110, 44), rgb(150, 110, 44), rough=0.4)
    stem(cv, pts[1:], 3.4, 2.0, rgb(196, 60, 30), rgb(214, 96, 34), rough=0.4)
    for i in range(n):
        f = i / (n - 1)
        sg = 1 if i % 2 else -1
        ln = _mix(40, 20, f) * rng.uniform(0.92, 1.06)
        a = sg * _mix(1.12, 0.72, f)
        for _ in range(6):
            if _fits(pts[i + 1], a, ln, rect, 3):
                break
            ln *= 0.9
        red = _mix(rgb(206, 36, 24), rgb(226, 86, 26), rng.random())
        bract(cv, pts[i + 1], a, ln, 0.4, red, _mix(rgb(236, 180, 40), rgb(240, 208, 70), rng.random()), hbase=1.0 + 0.2 * i)


def paint_heliconia_hang(cv, rng, rect):
    """Hanging bracts (H. rostrata, the lobster claw): a red stem hanging from the cell's top centre, zigzag, the
    bracts either side of it like claws, scarlet, their tips and lips yellow edged with green."""
    cx, ty = (rect[0] + rect[2]) * 0.5, rect[1] + 3
    h = rect[3] - rect[1]
    n = 11
    pts = [np.array([cx, ty]), np.array([cx, ty + 0.1 * h])]
    for i in range(n):
        pts.append(np.array([cx + (2.4 if i % 2 else -2.4), ty + (0.1 + 0.76 * (i + 1) / n) * h]))
    stem(cv, pts[:2], 3.6, 3.2, rgb(84, 120, 46), rgb(170, 70, 36), rough=0.4)
    stem(cv, pts[1:], 3.2, 2.0, rgb(200, 44, 30), rgb(210, 60, 32), rough=0.4)
    for i in range(n):
        f = i / (n - 1)
        sg = 1 if i % 2 else -1
        ln = _mix(46, 24, f ** 1.5) * rng.uniform(0.94, 1.05)
        a = sg * _mix(1.75, 2.25, f)  # (out and a little down)
        for _ in range(6):
            if _fits(pts[i + 1], a, ln, rect, 3):
                break
            ln *= 0.9
        p = pts[i + 1]
        leaf2(cv, p, a, ln, ln * 0.42, rgb(96, 150, 50), peak=0.5, pw=0.8, hamp=1.6, rough=0.35, shade=0.2, rib=0.0, hbase=1.0 + 0.2 * i)
        leaf2(cv, p, a, ln * 0.93, ln * 0.4, _mix(rgb(238, 196, 50), rgb(244, 214, 80), rng.random()), peak=0.5, pw=0.8, hamp=1.6, rough=0.35, shade=0.2, rib=0.0,
              hbase=1.2 + 0.2 * i)
        leaf2(cv, p, a, ln * 0.74, ln * 0.36, _mix(rgb(204, 26, 26), rgb(226, 50, 32), rng.random()), peak=0.5, pw=0.8, hamp=1.9, rough=0.3, shade=0.25, rib=0.1,
              hbase=1.6 + 0.2 * i)


def ear_shape(W, lobe=0.38):
    def hw(s):
        fwd = W * (1 - np.clip(s, 0, 1)) ** 0.72 * (1 + 0.22 * np.sin(np.pi * np.clip(s, 0, 1) ** 0.8))
        back = W * np.sqrt(np.clip(1 - (np.clip(-s, 0, lobe) / lobe) ** 2.2, 0, 1))
        return np.where(s >= 0, fwd, back)

    def sinus(s):
        return np.where(s >= 0, 0.0, W * 0.46 * (np.clip(-s, 0, lobe) / lobe) ** 0.6)
    return hw, sinus


def paint_ear(cv, rng, rect, k):
    """An elephant ear's blade (Xanthosoma, Philodendron), its tip up: an arrow-head with two round lobes behind
    the stalk's end; deep glossy green, the midrib and the veins to its lobes and edges pale and standing out."""
    cx = (rect[0] + rect[2]) * 0.5
    h = rect[3] - rect[1]
    lobe = 0.38
    ln = (h - 12) / (1 + lobe)
    p = np.array([cx, rect[3] - 6 - ln * lobe])
    W = (rect[2] - rect[0]) * 0.5 - 7
    hw, sinus = ear_shape(W, lobe)
    lo, hi = ((rgb(22, 64, 28), rgb(70, 128, 44)), (rgb(34, 80, 28), rgb(98, 150, 50)))[k]
    blade(cv, rng, p, 0.0, ln, hw, lo, hi, rect, nv=0, s0=-lobe, sinus=sinus, rough=0.24, hamp=1.8, rib=(rgb(150, 184, 96), 2.6))
    pale = rgb(140, 178, 92)

    def vein(a, f0, s_at, w):
        q0 = p + _dir(0.0) * ln * s_at
        best = 0.0
        for t in np.arange(4, 200, 2.0):  # as far as the blade goes that way
            q = q0 + _dir(a) * t
            s = -(q[1] - p[1]) / ln
            ac = abs(q[0] - p[0])
            if s < -lobe or s > 1 or ac > float(hw(np.array(s))) - 2.5 or ac < float(sinus(np.array(s))) + 1.5:
                break
            best = t
        if best > 6:
            a2 = a + (0.25 if a > 0 else -0.25) * (1 if abs(a) < 1.6 else -1)
            mid = q0 + _dir(a) * best * 0.55
            end = mid + _dir(a2 if abs(a) < 1.6 else a) * best * 0.42 * f0
            stem(cv, [q0, mid, end], w, 0.7, pale, pale * 0.92, rough=0.24, hbase=2.4)
            return mid, a
        return None

    for sg in (-1, 1):
        r = vein(sg * 2.62, 1.0, 0.0, 2.6)  # into the lobes
        if r:
            for da in (0.5, -0.5):
                q0, a = r
                stem(cv, [q0, q0 + _dir(a + sg * da) * W * 0.24], 1.3, 0.6, pale, pale * 0.9, rough=0.24, hbase=2.2)
        vein(sg * 1.75, 0.9, 0.0, 2.0)
        for s_at in (0.14, 0.3, 0.46, 0.62, 0.77):
            vein(sg * 1.02, 0.95, s_at, 1.7)
    if k == 1:
        for _ in range(3):  # holes eaten in it
            s = rng.uniform(0.15, 0.7)
            q = p + _dir(0.0) * ln * s + np.array([rng.choice([-1, 1]) * float(hw(np.array(s))) * rng.uniform(0.35, 0.75), 0.0])
            erase(cv, q, q + rng.normal(0, 2.0, 2), rng.uniform(1.6, 3.0), 1.2)


def paint_calathea(cv, rng, rect, k):
    """A Calathea's (k = 0: dark green, banded pale between its veins) or a Dieffenbachia's (k = 1: fresh green,
    spattered cream about the midrib) leaf on its stalk: a broad oval drawn to a short point."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    h = rect[3] - rect[1]
    base = np.array([cx + rng.normal(0, 1.0), by - 0.36 * h])
    ln, W = 0.64 * h - 8, (rect[2] - rect[0]) * 0.5 - 6
    hw = lambda s: W * np.sin(np.pi * np.clip(0.02 + 0.98 * s, 0, 1) ** 0.8) ** 0.62
    stem(cv, [np.array([cx, by]), (np.array([cx, by]) + base) * 0.5 + np.array([rng.normal(0, 1.0), 0]), base], 5.0, 3.6, rgb(50, 88, 34), rgb(88, 128, 48), rough=0.4)
    if k == 0:
        blade(cv, rng, base, 0.0, ln, hw, rgb(18, 58, 28), rgb(58, 112, 44), rect, nv=11, vk=0.55, vein=0.3, vcol=rgb(120, 160, 80),
              rib=(rgb(150, 186, 104), 2.4), rough=0.25, stripe=(rgb(150, 190, 120), 0.6, 5.5))
    else:
        blade(cv, rng, base, 0.0, ln, hw, rgb(40, 92, 30), rgb(108, 160, 54), rect, nv=13, vk=0.55, vein=0.2, vcol=rgb(150, 186, 84),
              rib=(rgb(190, 210, 130), 2.6), rough=0.25)
        for _ in range(150):
            s = rng.uniform(0.06, 0.92)
            q = base + _dir(0.0) * ln * s + np.array([rng.normal(0, 0.3) * float(hw(np.array(s))), 0.0])
            if abs(q[0] - base[0]) < float(hw(np.array(s))) * 0.72:
                dot(cv, q, rng.uniform(1.0, 2.6), _mix(rgb(178, 200, 110), rgb(222, 226, 160), rng.random()), hamp=0.2, rough=0.25, hbase=2.2, shade=0.0)


def paint_palm_frond(cv, rng, rect, k):
    """An understorey palm's frond from above (Chamaedorea, Geonoma): fewer and broader leaflets than a coconut's,
    dark and glossy, the pair at the end joined in a fish-tail."""
    def col(r, shaded, f):
        c = _mix(rgb(22, 62, 26), rgb(74, 126, 42), r.random() ** 1.1)
        if k and r.random() < 0.12:
            c = _mix(rgb(96, 140, 44), rgb(150, 170, 62), r.random())
        return c * (0.62 if shaded else 1.0) * r.uniform(0.94, 1.06)
    bt.paint_frond(cv, rng, rect, 17 if k == 0 else 13, 0.16, lambda f: 1.02 - 0.5 * f, lambda f: min(1.0, 0.62 + 1.4 * f) * (1 - 0.5 * f ** 2.6),
                   10.5 if k == 0 else 15.0, col, lambda f: _mix(rgb(70, 104, 44), rgb(110, 144, 56), f), rw=(6.0, 1.6), sway=4.0, jit=0.06, gaps=0.03,
                   ragged=0.05, peak=0.55, rough=(0.28, 0.4))


def paint_climber(cv, rng, rect):
    """A climber's shoot hanging off a liana: a thin stem, heart-shaped leaves along it on their stalks."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    pts, a = [np.array([cx, by])], rng.normal(0, 0.1)
    for i in range(16):
        a += rng.normal(0, 0.16) - 0.03 * (pts[-1][0] - cx) / 10
        q = pts[-1] + _dir(a) * 10.5
        if not _inside(q, rect, 12):
            break
        pts.append(q)
    stem(cv, pts, 2.4, 1.2, rgb(84, 70, 46), rgb(96, 116, 56), rough=0.6)
    for i, q in enumerate(pts[1:]):
        a = (1 if i % 2 else -1) * rng.uniform(1.0, 2.0)
        l = rng.uniform(22, 31) * (1 - 0.3 * i / len(pts))
        e = q + _dir(a) * 5
        for _ in range(6):
            if _fits(e, a, l, rect, 3):
                cv.capsule(q, e, 0.8, 0.7, rgb(96, 116, 60), rgb(96, 116, 60), hamp=0.6, rough=0.5)
                leaf2(cv, e, a, l, l * 0.74, leaf_col(rng, MID, fresh=0.12 if i > len(pts) - 5 else 0.0), peak=0.42, pw=0.62, hamp=1.5, rough=0.3, shade=0.22,
                      rib=0.3, veins=0.08, nv=5, hbase=1.0 + 0.1 * i)
                break
            l *= 0.85


def paint_fungi(cv, rng, rect):
    """Bracket fungi from above, growing out of the wood along the cell's bottom: half rounds, zoned cream, tan and
    brown, their growing edges pale."""
    by = rect[3] - 3
    for cx, r in ((rect[0] + 34, 30), (rect[2] - 38, 34), ((rect[0] + rect[2]) * 0.5 - 4, 44)):
        r = min(r * rng.uniform(0.92, 1.05), by - rect[1] - 5)
        win = cv.window(cx - r - 2, by - r - 2, cx + r + 2, by)
        sub, x, y = win
        ph = rng.uniform(0, 6.28, 2)
        th = np.arctan2(by - y, x - cx)
        d = np.hypot(x - cx, (y - by) * 1.15) / (r * (1 + 0.06 * np.sin(th * 7 + ph[0])))
        cov = np.clip(0.5 - (d - 1) * r * cv.pxs, 0, 1) * (y < by - 0.5)
        zone = 0.5 + 0.5 * np.cos(d * 17 + ph[1])
        col = rgb(96, 64, 40) + (rgb(196, 160, 108) - rgb(96, 64, 40)) * (0.25 + 0.75 * zone * smoothstep(0.1, 0.6, d))[..., None]
        col = col + (rgb(226, 214, 180) - col) * smoothstep(0.86, 1.0, d)[..., None]
        cv.put(sub, cov, col, 1.5 + 2.5 * (1 - d * d) + 0.4 * zone, 0.7)


def paint_rosette(cv, rng, rect, n, ln, w, lo, hi, bend=(0.5, 1.3), spread=1.45, heart=None, rough=0.38, rib=None):
    """An epiphyte from the side (a bromeliad, a bird's-nest fern): a rosette of arching strap leaves from the
    cell's bottom centre; those behind first, in the shade."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
    for layer in (0, 1):
        for i in range(n):
            f = (i + rng.uniform(0.2, 0.8)) / n
            a0 = (2 * f - 1) * spread
            k = (0.6 if layer == 0 else 1.0) * rng.uniform(0.92, 1.08)
            l = rng.uniform(*ln) * (0.85 if layer == 0 else 1.0) * (1 - 0.25 * abs(a0) / spread)
            c0 = _mix(lo, hi, rng.random())
            strap(cv, rng, (cx + rng.normal(0, 2.0), by), a0 * 0.7, a0 * rng.uniform(*bend), l, rng.uniform(*w), c0 * 0.8 * k, c0 * 1.12 * k, rect, rough=rough,
                  hbase=layer * 1.2, rib=None if rib is None else rib * k)
    if heart is not None:  # a bromeliad's red spike
        for a in (-0.3, 0.0, 0.3):
            strap(cv, rng, (cx, by - 6), a, a * 0.5, 30, 6.0, heart * 0.9, heart, rect, rough=0.35, hbase=3.0, n=5)


def paint_seedling(cv, rng, rect, kind):
    """What comes up on the forest floor, from the side: 0 a tree seedling (a thin stem, big drip-tipped leaves
    held out level, the newest pale); 1 a herb (several stems from the foot, rounder leaves); 2 a sapling
    with narrow leaves beside a palm seedling's first split leaves."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    h = rect[3] - rect[1]

    def shoot(p0, a0, length, nleaf, ll, wid, pal, from_f=0.25, hang=0.35, peak=0.6):
        pts, a = [np.array(p0, float)], a0
        n = max(3, int(length / 9))
        for i in range(n):
            a += rng.normal(0, 0.07)
            pts.append(pts[-1] + _dir(a) * length / n)
        stem(cv, pts, 2.6, 1.2, rgb(74, 62, 40), rgb(92, 120, 54), rough=0.6)
        leaves = []
        for j in range(nleaf):
            f = from_f + (1 - from_f) * j / max(1, nleaf - 1)
            q = pts[int(round(f * n))]
            sg = 1 if j % 2 else -1
            la = a + sg * (rng.uniform(0.8, 1.2) + hang * (1 - f)) if j < nleaf - 1 else a + rng.normal(0, 0.25)
            leaves.append((q, la, rng.uniform(*ll) * (0.7 + 0.3 * f if j < nleaf - 1 else 0.8), f))
        for layer in (0, 1):
            for j, (q, la, l, f) in enumerate(leaves):
                if (j % 3 == 0) != (layer == 0):
                    continue
                for _ in range(8):
                    if _fits(q, la, l, rect, 3):
                        leaf2(cv, q, la, l, l * wid, leaf_col(rng, pal, shaded=layer == 0, fresh=0.7 if f > 0.9 else 0.06), peak=peak, pw=0.7, hamp=1.5,
                              rough=rng.uniform(0.26, 0.4), shade=0.22, rib=0.3, veins=0.1, nv=6, hbase=layer * 1.2)
                        break
                    l *= 0.86

    if kind == 0:
        shoot((cx, by), rng.normal(0, 0.05), 0.74 * h, 11, (40, 50), 0.4, MID, from_f=0.2)
    elif kind == 1:
        for a in (-0.75, -0.38, 0.0, 0.4, 0.8):
            shoot((cx + a * 6, by), a + rng.normal(0, 0.08), rng.uniform(0.4, 0.7) * h, 8, (24, 32), 0.6, (rgb(30, 74, 30), rgb(104, 152, 56)), hang=0.1, peak=0.55)
    else:
        shoot((cx - 14, by), -0.06, 0.86 * h, 15, (32, 42), 0.26, MID, from_f=0.15, hang=0.5, peak=0.7)
        for a, bend in ((0.2, 0.7), (0.62, 0.9), (0.95, 0.6), (-0.1, -0.3)):  # the palm seedling
            c = leaf_col(rng, MID)
            strap(cv, rng, (cx + 14, by), a, bend, rng.uniform(0.4, 0.56) * h, rng.uniform(13, 17), c * 0.85, c * 1.1, rect, rough=0.32, hbase=1.5, rib=c * 1.3)


def paint_litter(cv, rng, rect):
    """Dead leaves on the forest floor, from above: browns, tans and greys, a yellow one, a twig or two."""
    c = np.array([(rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5])
    R = (rect[2] - rect[0]) * 0.5 - 4
    for i in range(34):
        p = c + rng.uniform(-0.9, 0.9, 2) * R
        a, l = rng.uniform(0, 6.28), rng.uniform(20, 32)
        k = rng.random()
        col = _mix(rgb(62, 44, 30), rgb(118, 88, 56), k)
        if rng.random() < 0.07:
            col = _mix(rgb(132, 116, 60), rgb(150, 130, 66), rng.random())
        elif rng.random() < 0.15:
            col = _mix(rgb(84, 76, 64), rgb(110, 100, 84), rng.random())
        if _fits(p, a, l, rect, 4) and np.linalg.norm(p + _dir(a) * l * 0.5 - c) < R * 1.05:
            leaf2(cv, p, a, l, l * rng.uniform(0.34, 0.5), col * rng.uniform(0.85, 1.05), peak=0.6, pw=0.7, hamp=1.2, rough=0.8, shade=0.2, rib=0.15, veins=0.1,
                  nv=6, hbase=0.2 * i)
    for _ in range(3):
        p = c + rng.normal(0, 0.3, 2) * R
        a = rng.uniform(0, 6.28)
        q = p + _dir(a) * rng.uniform(24, 40)
        if _inside(q, rect, 5) and _inside(p, rect, 5):
            cv.capsule(p, q, 1.3, 0.8, rgb(58, 44, 32), rgb(84, 66, 46), hamp=1.4, rough=0.9, hbase=7.0)


def paint_heliconia_far(cv, rng, rect, hang):
    """A whole clump of heliconia from the side, for the far twins: stalks fanning from the foot, a paddle of a
    leaf on each, the red of the bracts among them."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 3
    h = rect[3] - rect[1]
    shoots = []
    for i in range(13):
        f = (i + rng.uniform(0.2, 0.8)) / 13
        shoots.append((2 * f - 1, rng.random()))
    order = rng.permutation(len(shoots))
    for layer in (0, 1):
        for j in order[:7] if layer == 0 else order[7:]:
            xn, r = shoots[j]
            a0 = xn * 0.55
            ls = h * rng.uniform(0.22, 0.42)
            knee = np.array([cx + xn * 5, by]) + _dir(a0) * ls
            k = 0.62 if layer == 0 else 1.0
            stem(cv, [np.array([cx + xn * 5, by]), knee], 3.0, 2.2, rgb(52, 92, 34) * k, rgb(84, 126, 46) * k, rough=0.4, hbase=layer)
            a = a0 + xn * rng.uniform(0.15, 0.5) + rng.normal(0, 0.08)
            ln = h * rng.uniform(0.4, 0.52)
            for _ in range(8):
                if _fits(knee, a, ln, rect, 4):
                    break
                ln *= 0.9
            W = ln * rng.uniform(0.12, 0.17) * (0.55 + 0.45 * abs(math.cos(j * 1.7)))  # (some seen edge on)
            blade(cv, rng, knee, a, ln, paddle(W), rgb(26, 70, 26) * k, rgb(92, 144, 46) * k, rect, nv=12, vk=0.8, vein=0.15, rib=(rgb(140, 170, 72) * k, 1.5),
                  rough=0.28, hbase=layer * 1.5)
    for xn in (-0.3, 0.22, 0.5)[:3 if hang else 2]:  # the bracts
        p = np.array([cx + xn * 26, by - h * rng.uniform(0.42, 0.56)])
        for i in range(6):
            sg = 1 if i % 2 else -1
            q = p + np.array([0, (i * 5.0) * (1 if hang else -1)])
            a = sg * (2.0 if hang else 0.95)
            if _fits(q, a, 11, rect, 3):
                leaf2(cv, q, a, 11 - 0.6 * i, 4.6, rgb(214, 44, 26), peak=0.5, pw=0.8, hamp=1.5, rough=0.3, rib=0.0, hbase=3.0)
                dot(cv, q + _dir(a) * (10 - 0.6 * i), 1.3, rgb(238, 196, 50), hamp=0.5, rough=0.3, hbase=3.5)


def build_textures():
    rng = np.random.default_rng(9911)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_giant_bark(cv, rng, RG_BARK)
    paint_log_bark(cv, rng, LOG_BARK)
    paint_liana_bark(cv, rng, LN_BARK)
    paint_palm_stem(cv, rng, PM_STEM)
    paint_stalk(cv, rng, STALK)
    for k, rect in enumerate(HL_LEAVES):
        paint_heliconia_leaf(cv, rng, rect, k == 1)
    for k, rect in enumerate(PM_FRONDS):
        paint_palm_frond(cv, rng, rect, k)
    paint_curtain(cv, rng, CURTAIN)
    paint_heliconia_up(cv, rng, HL_UP)
    paint_climber(cv, rng, LN_LEAVES)
    paint_heliconia_hang(cv, rng, HL_HANG)
    paint_fungi(cv, rng, FUNGI)
    for k, rect in enumerate(EARS):
        paint_ear(cv, rng, rect, k)
    for k, rect in enumerate(CALS):
        paint_calathea(cv, rng, rect, k)
    paint_rosette(cv, rng, BROM, 17, (84, 118), (9.0, 12.0), rgb(48, 96, 40), rgb(128, 160, 66), heart=rgb(206, 52, 40))
    paint_rosette(cv, rng, NEST, 12, (80, 108), (17.0, 23.0), rgb(54, 106, 32), rgb(128, 170, 58), bend=(0.3, 0.9), spread=1.35, rough=0.3, rib=rgb(52, 60, 30))
    bw.paint_mass(cv, rng, RG_SPRAYS[0], rgb(18, 52, 24), rgb(66, 112, 40), (11, 16), 0.42, nblob=10, dens=0.05, stem=(6.0, rgb(52, 44, 34), rgb(104, 92, 72)))
    bw.paint_mass(cv, rng, RG_SPRAYS[1], rgb(24, 60, 26), rgb(84, 130, 46), (11, 16), 0.42, nblob=10, dens=0.05, stem=(6.0, rgb(52, 44, 34), rgb(104, 92, 72)))
    bw.paint_mass(cv, rng, RG_CLOUD, rgb(18, 52, 24), rgb(70, 116, 42), (8, 12), 0.42, dens=0.07)
    bw.paint_buttress(cv, rng, RG_BUTT, (rgb(46, 39, 31), rgb(98, 86, 70), rgb(136, 124, 104)), 1.9, 0.95)
    before = cv.rgb[_sub(RG_BUTT)].copy()
    _blotch(cv, rng, RG_BUTT, rgb(162, 166, 144), 1.2, 0.6, beta=2.3, fmin=3)  # the trunk's lichens on it too
    cv.rgb[_sub(RG_BUTT)] = before + (cv.rgb[_sub(RG_BUTT)] - before) * cv.a[_sub(RG_BUTT)][..., None]  # (only where it is not cut away)
    for k, rect in enumerate(SEEDS):
        paint_seedling(cv, rng, rect, k)
    paint_litter(cv, rng, LITTER)
    paint_log_end(cv, rng, LOG_END)
    paint_roots(cv, rng, ROOTS)
    for k, rect in enumerate(HL_FAR):
        paint_heliconia_far(cv, rng, rect, k == 1)
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def hdir(az):
    return np.array([math.cos(az), 0.0, math.sin(az)])


def cross_cards(mb, rng, base, axis, h, w, rect, cn, n=2, a0=None):
    """A cell on `n` cards crossed about `axis` through `base`."""
    axis = unit(axis)
    e1 = unit(np.cross(axis, UP if abs(axis[1]) < 0.9 else np.array([1.0, 0, 0])))
    a0 = rng.uniform(0, math.pi) if a0 is None else a0
    for i in range(n):
        a = a0 + i * math.pi / n
        card(mb, rng, np.asarray(base, float), axis, e1 * math.cos(a) + np.cross(axis, e1) * math.sin(a), h, w, rect, cn)


def build_heliconia(seed, shoots, hang, Ls=(1.15, 1.6)):
    """A clump of heliconia: `shoots` = [(stalk height, leaves, bracts?)]; each a stalk standing a little out of the
    clump's middle, its leaves in two ranks from its top: their own stalks going up, the paddles arching out and
    over; the bracts stand between them (or hang beside them: `hang`)."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, 6.28)
    for i, (hs, nleaf, flower) in enumerate(shoots):
        az = a0 + i * 2.39996 + rng.normal(0, 0.2)
        out = hdir(az)
        foot = out * (0.06 + 0.26 * math.sqrt((i + 0.5) / len(shoots)))
        tilt = rng.uniform(0.06, 0.22)
        top = foot + (UP * math.cos(tilt) + out * math.sin(tilt)) * hs
        tube(mb, [foot, top], [0.034, 0.024], 3, STALK, 1.4, ground=True, v0=rng.uniform(0, 1))
        rank = az + rng.uniform(0.6, 2.4)  # the plane its leaves are in
        for j in range(nleaf):
            laz = rank + (j % 2) * math.pi + rng.normal(0, 0.3)
            L = rng.uniform(*Ls) * (0.8 if j >= 2 else 1.0)
            rect = HL_LEAVES[1 if rng.random() < 0.45 else 0]
            p0 = foot + (top - foot) * (1.0 - 0.22 * (j // 2) - 0.1 * (j % 2))
            bt.frond(mb, rng, p0, laz, math.radians(rng.uniform(64, 84)), math.radians(rng.uniform(40, 96)), L, L * aspect(rect) * 1.12, rect, ground_normal,
                     2, twist=rng.normal(0, 0.3), roll=rng.normal(0, 0.25), fold=math.radians(rng.uniform(10, 24)))
        if flower:
            if hang:
                h = rng.uniform(0.62, 0.78)
                arm = top + UP * 0.3 + hdir(rank + 1.57) * 0.22
                tube(mb, [top, top + UP * 0.22 + hdir(rank + 1.57) * 0.08, arm], [0.016, 0.014, 0.012], 3, STALK, 1.4)
                cross_cards(mb, rng, arm - UP * h, UP, h, h * aspect(HL_HANG), HL_HANG, ground_normal)
            else:
                h = rng.uniform(0.66, 0.8)
                cross_cards(mb, rng, top + UP * 0.12, unit(UP + out * 0.12), h, h * aspect(HL_UP), HL_UP, ground_normal)
    return mb


def build_ear(seed, n, H):
    """An elephant ear: `n` long stalks from one foot, the young ones upright in the middle, the old ones leaning out;
    from each stalk's end its blade hangs, tip down and out, facing the light."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, 6.28)
    for i in range(n):
        f = (i + rng.uniform(0.2, 0.8)) / n
        az = a0 + i * 2.39996 + rng.normal(0, 0.15)
        out = hdir(az)
        el = math.radians(_mix(84, 44, f) + rng.normal(0, 4))
        ls = H * _mix(0.78, 0.98, f) * rng.uniform(0.9, 1.05) * (0.62 if i == 0 else 1.0)
        foot = out * 0.05
        d = out * math.cos(el) + UP * math.sin(el)
        mid = foot + d * ls * 0.55 - out * 0.05 * ls
        tip = foot + d * ls
        tube(mb, [foot, mid, tip], [0.017, 0.013, 0.01], 3, STALK, 1.2, ground=True, v0=rng.uniform(0, 1))
        rect = EARS[int(rng.integers(2))]
        Lb = rng.uniform(0.52, 0.74) * (0.7 if i == 0 else 1.0) * H / 1.2
        e0 = math.radians(rng.uniform(-18, 16) - 40 * f)  # the blade's own slope at the stalk: out and down
        d0 = out * math.cos(e0) + UP * math.sin(e0)
        bt.frond(mb, rng, tip - d0 * Lb * 0.27, az + rng.normal(0, 0.2), e0, math.radians(rng.uniform(14, 40)), Lb, Lb * aspect(rect), rect,
                 lambda q, o=out: unit(o * 0.75 + UP * 0.6), 2, roll=rng.normal(0, 0.2), fold=math.radians(rng.uniform(6, 16)))
    return mb


def build_calathea(seed, ninner, nouter, H):
    """A Calathea: a rosette of broad oval leaves on their stalks, the inner ones standing, the outer ones leaning
    out; striped ones and spotted ones together (it reads as two plants grown into each other)."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, 6.28)
    for i in range(ninner + nouter):
        inner = i < ninner
        az = a0 + 2 * math.pi * ((i + rng.uniform(-0.2, 0.2)) / ninner if inner else (i + 0.5 + rng.uniform(-0.2, 0.2)) / nouter)
        rect = CALS[0 if rng.random() < 0.6 else 1]
        L = H * (rng.uniform(0.95, 1.08) if inner else rng.uniform(0.9, 1.15))
        el = math.radians(rng.uniform(72, 86) if inner else rng.uniform(46, 64))
        bt.frond(mb, rng, hdir(az) * (0.03 if inner else 0.08), az, el, math.radians(rng.uniform(18, 40) if inner else rng.uniform(34, 62)), L, L * aspect(rect) * 1.05,
                 rect, ground_normal, 2, roll=rng.normal(0, 0.25), twist=rng.normal(0, 0.2), fold=math.radians(rng.uniform(8, 18)))
    return mb


def build_seedlings(seed, nplant, nlitter, R=0.72):
    """A patch of the forest floor: seedlings and herbs standing in it (the taller ones on crossed cards), dead
    leaves lying flat between them."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    pts = []
    for i in range(nplant):
        best, bd = None, -1.0
        for _ in range(16):
            a, r = rng.uniform(0, 6.28), R * 0.9 * math.sqrt(rng.random())
            p = hdir(a) * r
            dmin = min((float(np.linalg.norm(p - q)) for q in pts), default=9.0)
            if dmin > bd:
                best, bd = p, dmin
        pts.append(best)
        k = int(rng.integers(3))
        rect = SEEDS[k]
        h = rng.uniform(0.38, 0.62) if i < nplant // 2 else rng.uniform(0.22, 0.4)
        cross_cards(mb, rng, best, unit(UP + rng.normal(0, 0.06, 3) * np.array([1, 0, 1])), h, h * aspect(rect) * 1.1, rect, ground_normal, n=2 if i < nplant // 2 else 1)
    for i in range(nlitter):
        a, r = 2 * math.pi * (i + rng.uniform(-0.3, 0.3)) / nlitter, R * (0.12 if i == 0 else rng.uniform(0.4, 0.75))
        s = rng.uniform(0.5, 0.7)
        bw.flat_card(mb, rng, hdir(a) * r + UP * (0.012 + 0.004 * i), UP, s, s, LITTER, lambda p: UP)
    return mb


def near_size(name):
    v = np.array(finish_plant(PLANTS[name][1]()).verts)
    return v.max(0) - v.min(0)


def build_heliconia_far(seed, name, rect):
    """The far twin: the whole clump from the side on three crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    size = near_size(name)
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        side = hdir(a0 + i * math.pi / 3 + rng.normal(0, 0.08))
        card_strip(mb, rng, [(np.zeros(3), side * size[0] * 0.9, 0.0), (UP * size[1], side * size[0] * 0.9, 1.0)], rect, ground_normal)
    return mb


def build_leaves_far(seed, name, rects, n, el, lift=0.0):
    """The far twin of a clump of big leaves: `n` of its leaves, one card each, as wide and as high as the clump."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    size = near_size(name)
    a0 = rng.uniform(0, 6.28)
    for i in range(n):
        az = a0 + 2 * math.pi * i / n + rng.normal(0, 0.1)
        rect = rects[i % len(rects)]
        e = math.radians(rng.uniform(*el))
        L = size[1] * 1.05 if not lift else 0.5 * size[0]
        d = hdir(az) * math.cos(e) + UP * math.sin(e)
        base = hdir(az) * 0.04 + UP * lift * size[1] - (d * L * 0.5 if lift else 0)
        card(mb, rng, base, d, hdir(az + 1.5708), L, L * aspect(rect) * 1.1, rect, ground_normal)
    v = np.array(mb.verts)
    v[:, 1] -= v[:, 1].min()
    k = np.array([size[0] / (v[:, 0].max() - v[:, 0].min()), size[1] / v[:, 1].max(), size[2] / (v[:, 2].max() - v[:, 2].min())])
    mb.verts = [tuple(float(x) for x in r) for r in v * np.clip(k, 0.6, 1.6)]
    return mb


def build_seedlings_far(seed):
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    for i in range(4):
        a = 2 * math.pi * i / 4 + rng.normal(0, 0.2)
        rect = SEEDS[i % 3]
        h = (0.6, 0.48, 0.4, 0.5)[i]
        card(mb, rng, hdir(a) * 0.4, UP, hdir(a + 1.2 + rng.normal(0, 0.3)), h, h * aspect(rect) * 1.25, rect, ground_normal)
    for i in range(2):
        bw.flat_card(mb, rng, hdir(i * 3.1 + 0.8) * 0.3 + UP * (0.012 + 0.004 * i), UP, 0.8, 0.8, LITTER, lambda p: UP)
    return mb


def build_palm(seed, stems, el=(74, 4), drop=(46, 72), floor=2.35):
    """An understorey palm: each of `stems` = (foot's offset, lean at the top, height to the crown, fronds, their
    length) a thin ringed stem, green at its top where the fronds' sheaths clasp it, and a small crown of arching
    fronds; none of them comes lower than `floor`."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    for foot, lean, cy, nfr, L in stems:
        foot, top = np.array(foot, float), np.array(foot, float) + np.array([lean[0], cy, lean[1]])
        path = bezier(foot, foot + np.array([lean[0] * 0.25, cy * 0.5, lean[1] * 0.25]), top, 3)
        r = 0.035 + 0.006 * cy
        tube(mb, path, [r * 1.35, r, r * 0.92, r * 0.85], 4, PM_STEM, 1.3, ground=True, v0=rng.uniform(0, 2))
        tube(mb, [top, top + UP * 0.5], [r * 0.95, r * 0.5], 4, STALK, 1.4)  # the crownshaft
        top = top + UP * 0.42
        cn = bt._crown_normal(top + UP * 0.3)
        n0 = len(mb.verts)
        for az, el0, dr, ln, t in bt.crown_fronds(rng, nfr, el, drop, L, young=0.72):
            rect = PM_FRONDS[int(rng.integers(2))]
            bt.frond(mb, rng, top, az, el0, dr, ln, ln * aspect(rect) * 1.25, rect, cn, 3, twist=rng.normal(0, 0.3), roll=rng.normal(0, 0.15),
                     fold=math.radians(rng.uniform(14, 28)))
        low = min(v[1] for v in mb.verts[n0:])
        if low < floor:  # lift the hanging tips: squeeze the crown's underside up
            k = (top[1] - floor) / (top[1] - low)
            mb.verts[n0:] = [(x, top[1] - (top[1] - y) * k if y < top[1] else y, z) for x, y, z in mb.verts[n0:]]
    return mb


def leaf_normal(p):
    return unit(np.array([p[0], 0.0, p[2]]) * 0.6 + UP * 0.7 + 1e-6)


def rope(mb, rng, pts, r0, r1, sides=3, twist=1.2):
    n = len(pts)
    tube(mb, pts, [_mix(r0, r1, (i / (n - 1)) ** 0.8) for i in range(n)], sides, LN_BARK, 2.2, twist=twist, ground=True, v0=rng.uniform(0, 2))


def climber_leaves(mb, rng, pts, n, y0=2.6):
    """Shoots in leaf hanging off a rope at `n` places above y0."""
    cand = [p for p in pts if p[1] > y0]
    for i in range(n):
        p = cand[int((i + rng.uniform(0.1, 0.9)) / n * len(cand))]
        az = rng.uniform(0, 6.28)
        h = rng.uniform(1.2, 1.7)
        d = unit(hdir(az) * 0.8 - UP * rng.uniform(0.2, 0.9))
        card(mb, rng, p, d, unit(np.cross(d, UP)), h, h * aspect(LN_LEAVES) * 1.1, LN_LEAVES, leaf_normal)


def curtain(mb, rng, top, bottom, w, az, n=3):
    """Aerial roots on a strip of cards from `top` down to `bottom`, the cell and its mirror image by turns."""
    side = hdir(az) * w
    rows = [(top + (bottom - top) * (i / n) + hdir(az + 1.57) * 0.05 * math.sin(i * 2.1), side, float(i % 2)) for i in range(n + 1)]
    card_strip(mb, rng, rows[::-1], CURTAIN, leaf_normal)


def build_liana_loops(seed, H=20.5):
    """Lianas as ropes: a thick one coming in along the ground and going up in a slow spiral; a thinner one twined
    tight about it, then swinging out in a sagging loop and back; a third hanging from above in a long U that
    comes back up to the first. Aerial roots, shoots in leaf."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    ph = rng.uniform(0, 6.28, 4)
    axis = lambda y: np.array([0.12 * math.sin(y * 0.31 + ph[0]) * min(1.0, y / 3), y, 0.12 * math.sin(y * 0.23 + ph[1]) * min(1.0, y / 3)])
    A = [np.array([0.95, 0.0, 0.42]), np.array([0.62, 0.07, 0.3]), np.array([0.3, 0.1, 0.14]), np.array([0.1, 0.34, 0.03])]
    for y in np.linspace(0.9, H, 34):
        a = ph[2] + 2 * math.pi * y / 5.2
        A.append(axis(y) + hdir(a) * 0.15 * min(1.0, y / 2))
    rope(mb, rng, A, 0.078, 0.045)
    B = []
    for y in np.linspace(0.0, 8.6, 17):
        a = ph[2] + math.pi + 2 * math.pi * y / 2.3
        B.append(axis(y) + hdir(a) * (0.2 + 0.1 * math.exp(-y)))
    sw = hdir(ph[3])
    for t in np.linspace(0.08, 0.92, 9):  # the loop
        y = 8.6 + 6.4 * t - 2.6 * math.sin(math.pi * t)
        B.append(axis(y) + sw * (0.2 + 1.55 * math.sin(math.pi * t) ** 0.9) + hdir(ph[3] + 1.57) * 0.15 * math.sin(6.28 * t))
    for y in np.linspace(15.0, H - 1.2, 8):
        a = ph[3] + 2 * math.pi * (y - 15) / 3.0
        B.append(axis(y) + hdir(a) * 0.2)
    rope(mb, rng, B, 0.046, 0.03, twist=2.0)
    C, sw2 = [], hdir(ph[3] + 2.5)
    c_top, c_low, c_end = np.array([0.0, H + 0.4, 0.0]) + sw2 * 0.75, np.array([0.0, 3.3, 0.0]) + sw2 * 0.95, axis(9.5) + sw2 * 0.12
    for t in np.linspace(0, 1, 9):
        C.append(c_top + (c_low + UP * 0.9 - c_top) * t + hdir(ph[0]) * 0.1 * math.sin(5 * t))
    for a in np.linspace(0.35, math.pi - 0.35, 5):  # its bottom
        C.append(c_low + UP * 0.9 - sw2 * 0.42 * (1 - math.cos(a)) - UP * 0.9 * math.sin(a))
    up0 = C[-1]
    for t in np.linspace(0.15, 1, 7):
        C.append(up0 + (c_end - up0) * t + hdir(ph[1]) * 0.12 * math.sin(3.14 * t))
    n0 = len(mb.verts)
    rope(mb, rng, C[::-1], 0.04, 0.036, twist=1.5)
    mb.verts[n0:n0 + 3] = [tuple(C[-1] + (np.array(v) - C[-1]) * np.array([1, 0, 1]) + UP * 0.0) for v in mb.verts[n0:n0 + 3]]  # (tube() grounded its first ring)
    curtain(mb, rng, axis(H) + hdir(ph[0]) * 0.45, axis(7.5) + hdir(ph[0]) * 0.5, 0.55, ph[0] + 1.3)
    curtain(mb, rng, axis(H - 2) + hdir(ph[0] + 2.6) * 0.5, axis(12.5) + hdir(ph[0] + 2.6) * 0.55, 0.5, ph[0] + 0.4, n=2)
    climber_leaves(mb, rng, A, 7)
    climber_leaves(mb, rng, B[17:], 5)
    climber_leaves(mb, rng, C, 2, y0=6.0)
    return mb


def build_liana_curtain(seed, H=21.0):
    """A corkscrew of a liana, as thick as an arm, and beside it a curtain of aerial roots let down plumb from the
    crown: some rooted in the ground, some still hanging short of it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    ph = rng.uniform(0, 6.28, 4)
    A, a, y = [], ph[0], 0.0
    while y < H - 1.5:
        pitch = 1.5 + 0.11 * y  # (it winds tighter low down)
        A.append(np.array([0.0, y, 0.0]) + hdir(a) * 0.15 * (1 + 0.3 * math.sin(y * 0.7 + ph[1])) * min(1.0, 0.3 + y))
        y += pitch / 6.5
        a += 2 * math.pi / 6.5
    rope(mb, rng, A, 0.085, 0.05, twist=1.6)
    for i in range(7):
        az = ph[2] + 0.5 * i + rng.normal(0, 0.12)
        d = 0.38 + 0.11 * i + rng.normal(0, 0.03)
        top = hdir(az) * d * 0.8 + UP * rng.uniform(H - 3.5, H + 1.0)
        y_end = 0.0 if i % 3 != 2 else rng.uniform(1.6, 4.0)
        foot = hdir(az + rng.normal(0, 0.1)) * d + UP * y_end
        mid = (top + foot) * 0.5 + rng.normal(0, 0.06, 3) * np.array([1, 0, 1])
        r = rng.uniform(0.018, 0.034)
        n0 = len(mb.verts)
        tube(mb, [foot, mid, top], [r * (1.3 if y_end == 0 else 0.6), r, r * 0.9], 3, LN_BARK, 2.2, ground=y_end == 0, v0=rng.uniform(0, 2))
    curtain(mb, rng, hdir(ph[2] + 1.0) * 0.5 + UP * (H - 0.5), hdir(ph[2] + 1.0) * 0.6 + UP * 4.0, 0.62, ph[2] + 2.4, n=4)
    curtain(mb, rng, hdir(ph[2] + 2.6) * 0.45 + UP * (H - 2.0), hdir(ph[2] + 2.6) * 0.5 + UP * 9.0, 0.55, ph[2] + 0.6, n=3)
    climber_leaves(mb, rng, A, 10)
    return mb


def build_giant(seed, H=30.0, cb=18.0, rx=12.5, rz=11.6, ncards=175, nl=9, nbutt=5):
    """A canopy giant: plank buttresses as high as a man's reach and more, a straight trunk bare to `cb` but for its
    moss, lichens and the epiphytes sitting on it; great limbs going up and out, epiphytes along them, roots
    hanging from them; a broad crown: leaf masses on crossed cards at its heart, boughs all through and round it."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    lean = np.array([rng.normal(0, 0.006), 0.0, rng.normal(0, 0.006)])
    at = lambda y: lean * y + UP * y
    ext = np.array([rx, (H - cb) * 0.5, rz])
    heart = at(cb + ext[1])
    cn = bw._crown(heart, ext)
    ys, rs = [0.0, 1.2, 3.2, cb, cb + ext[1] * 1.15], [1.32, 1.08, 0.92, 0.7, 0.2]
    radius = lambda y: float(np.interp(y, ys, rs))
    a0 = rng.uniform(0, math.pi)
    bw.tubew(mb, [at(y) for y in ys], rs, 8, RG_BARK, RG_VPER, wraps=RG_WRAPS, ground=True, v0=rng.uniform(0, 1))
    for i in range(nbutt):
        az = a0 + 2 * math.pi * (i + rng.uniform(-0.18, 0.18)) / nbutt
        bw.buttress_round(mb, az, 0.8, rng.uniform(2.9, 3.6), rng.uniform(2.5, 3.1), RG_BARK, RG_VPER, 2 * math.pi * 1.0 / RG_WRAPS, (0.2, 0.1, 0.085, 0.07),
                          power=1.9, root=0.27, bend=rng.normal(0, 0.45), rings=8)
    # epiphytes on the trunk
    for i in range(7):
        y = 4.5 + (cb - 6.0) * (i + rng.uniform(0.1, 0.9)) / 7
        out = hdir(rng.uniform(0, 6.28))
        rect = BROM if rng.random() < 0.55 else NEST
        w = rng.uniform(1.7, 2.4)
        cross_cards(mb, rng, at(y) + out * radius(y) * 0.86, unit(UP * 0.8 + out * 0.6), w / aspect(rect), w, rect, lambda p, o=out: unit(o * 0.5 + UP * 0.75), a0=0.0)
    spots = []
    phi0 = rng.uniform(0, 6.28)
    for i in range(nl):
        f = (i + rng.uniform(0.2, 0.8)) / nl
        phi = phi0 + i * 2.39996 + rng.normal(0, 0.2)
        el = math.radians(_mix(14, 50, f) + rng.normal(0, 5))
        d = np.array([math.cos(phi) * math.cos(el), math.sin(el), math.sin(phi) * math.cos(el)])
        p0 = at(cb - 3.0 + (ext[1] * 0.9 + 3.0) * f)
        pe = p0 + d * bw._ell(rx, rz, phi) * rng.uniform(0.6, 0.74)
        pe[1] = min(pe[1], H - 1.6)
        path = gnarl(rng, bezier(p0, (p0 + pe) * 0.5 + UP * 0.9, pe, 3), 0.22)
        r = rng.uniform(0.3, 0.38) * (1 - 0.35 * f)
        tube(mb, path, [r, r * 0.74, r * 0.5, 0.07], 4, RG_BARK, 6.0, v0=rng.uniform(0, 1))
        spots += [(path[2], unit(path[3] - path[1])), (path[3], unit(path[3] - path[2]))]
        if i < 6:  # an epiphyte sitting on the limb, a root hanging from it
            q = path[1] + UP * r * 0.6
            rect = NEST if i % 2 else BROM
            w = rng.uniform(1.8, 2.6)
            cross_cards(mb, rng, q, UP, w / aspect(rect), w, rect, lambda p: unit(UP + np.array([0.01, 0, 0])))
        if i % 3 == 0:
            q = path[2]
            curtain(mb, rng, q, q - UP * rng.uniform(6.0, 10.0), 0.7, rng.uniform(0, 3.14), n=2)
    for p in bw.shell_spots(rng, ncards - len(spots), heart, ext, (0.4, 0.8), ty=(-0.4, 0.95), have=[q for q, _ in spots]):
        spots.append((p, None))
    s0 = 0.165 * (rx + rz)
    for p, _ in spots:
        out = unit(np.array([p[0] - heart[0], 0.0, p[2] - heart[2]]) + 1e-6)
        nrm = unit((p - heart) / ext + out * 0.25) + rng.normal(0, 0.3, 3)
        bw.shell_spray(mb, rng, p + rng.normal(0, 0.1, 3), nrm, s0 * rng.uniform(0.88, 1.14), RG_SPRAYS[int(rng.integers(2))], cn, floor=cb - 1.0)
    for i in range(3):  # the heart of it
        az = a0 + 0.3 + i * math.pi / 3 + rng.normal(0, 0.1)
        side = hdir(az) * 2 * bw._ell(rx, rz, az) * 0.78
        card_strip(mb, rng, [(at(cb - 0.4), side, 0.0), (at(H - 0.8), side, 1.0)], RG_CLOUD, cn)
    bw.flat_card(mb, rng, heart - UP * ext[1] * 0.45, UP, 1.4 * rx, 1.4 * rz, RG_CLOUD, cn)
    bw.flat_card(mb, rng, heart + UP * ext[1] * 0.25, UP, 1.2 * rx, 1.2 * rz, RG_CLOUD, cn)
    return mb


def build_log(seed, L, r, plate, sides=8, sink=0.085):
    """A fallen trunk along X, half sunk: its underside under the ground, moss along its top; ferns, seedlings and
    a bird's-nest fern growing on it, bracket fungi out of its side; one end broken off jagged and hollow. `plate`:
    the other end is its root plate, standing on edge and holding that end of the trunk up off the ground;
    otherwise that end is broken too, lower and rotted away."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    n = 6
    xs = np.linspace(-L / 2, L / 2, n + 1)
    ph = rng.uniform(0, 6.28, 3)
    lift = 0.42 if plate else 0.0  # the root end's rise
    rad = lambda f: r * (0.88 + 0.2 * f + (0.22 * smoothstep(0.8, 1.0, f) if plate else 0.0)) * (1 + 0.05 * math.sin(f * 9 + ph[0]))
    ctr = lambda f: np.array([xs[0] + L * f, rad(f) * 0.52 + lift * f ** 1.5 + 0.04 * math.sin(f * 7 + ph[1]), 0.22 * math.sin(f * 2.4 + ph[2]) * (1 - f)])
    x0, y0, x1, y1 = LOG_BARK[0] + 1.0, LOG_BARK[1] + 2.0, LOG_BARK[2] - 1.0, LOG_BARK[3] - 2.0
    rings, v0 = [], rng.uniform(0, 2)
    for i in range(n + 1):
        f = i / n
        c, rr = ctr(f), rad(f)
        m = (v0 + L * f / LOG_VPER) % 2.0
        v = (y1 - (y1 - y0) * (m if m <= 1 else 2 - m)) / SIZE
        ids, nr = [], []
        for j in range(sides):
            a = 2 * math.pi * j / sides
            d = UP * math.cos(a) + np.array([0, 0, 1.0]) * math.sin(a)
            p = c + d * rr * (1 + 0.07 * math.sin(3 * a + f * 5 + ph[0]))
            if i == 0:
                p[0] += rng.uniform(-0.1, 0.5) * (1 if j % 2 else 0.3)  # the jagged end: splinters left standing
            p[1] = max(p[1], -sink)
            ids.append(mb.vert(p))
            nr.append(d)
        rings.append((ids, nr, v, c))
    for (ia, na, va, _), (ib, nb, vb, _) in zip(rings, rings[1:]):
        for j in range(sides):
            k = (j + 1) % sides
            fa = (j * 2 / sides + 0.5) % 1.0  # (twice round: the strip's middle is the top; and the bottom, in the ground)
            ua, ub = (x0 + (x1 - x0) * fa) / SIZE, (x0 + (x1 - x0) * (fa + 2 / sides)) / SIZE
            mb.tri((ia[j], ia[k], ib[k]), ((ua, va), (ub, va), (ub, vb)), (na[j], na[k], nb[k]))
            mb.tri((ia[j], ib[k], ib[j]), ((ua, va), (ub, vb), (ua, vb)), (na[j], nb[k], nb[j]))

    def cap(ring, sign, deep):
        ids, _, _, c = ring
        ax = np.array([sign, 0.0, 0.0])
        cc = c - ax * deep  # (hollow: the middle is back inside the trunk)
        cc[1] = max(cc[1], -sink + 0.02)
        uvc = cell_uv(LOG_END, 0.5, 0.5)
        for j in range(sides):
            k = (j + 1) % sides
            aj, ak = 2 * math.pi * j / sides, 2 * math.pi * k / sides
            pj, pk = np.array(mb.verts[ids[j]]), np.array(mb.verts[ids[k]])
            uvj = cell_uv(LOG_END, 0.5 + 0.46 * math.sin(aj), 0.5 + 0.46 * math.cos(aj))
            uvk = cell_uv(LOG_END, 0.5 + 0.46 * math.sin(ak), 0.5 + 0.46 * math.cos(ak))
            i3 = [mb.vert(pj), mb.vert(pk), mb.vert(cc)]
            nj, nk = unit(ax + unit(pj - c) * 0.5), unit(ax + unit(pk - c) * 0.5)
            mb.tri(i3 if sign < 0 else i3[::-1], (uvj, uvk, uvc) if sign < 0 else (uvc, uvk, uvj), (nj, nk, ax) if sign < 0 else (ax, nk, nj))

    cap(rings[0], -1, 0.5)
    top = lambda f: ctr(f) + UP * rad(f) * 0.96
    if plate:
        c = ctr(1.0)
        w = 5.6 * r + 0.4
        h = w / aspect(ROOTS)
        cnp = lambda p: unit(np.array([1.0, 0.25, 0.0]) + unit(p - c) * 0.4)
        base = np.array([c[0] + 0.05, c[1] - ROOT_FY * h, c[2]])
        for k, (yaw, lean) in enumerate(((0.0, 0.08), (0.42, -0.06), (-0.4, 0.14))):
            axis = unit(UP + np.array([lean, 0, 0]))
            side = unit(np.array([math.sin(yaw), 0.0, math.cos(yaw)]))
            b = base + np.array([0.05 * k, 0, 0])
            pts = [b - side * w / 2, b + side * w / 2, b + side * w / 2 + axis * h, b - side * w / 2 + axis * h]
            lo = -sink - pts[0][1]  # cut the card off at the ground (and its picture with it)
            f0 = max(0.0, lo / (axis[1] * h))
            pts[0], pts[1] = pts[0] + axis * h * f0, pts[1] + axis * h * f0
            uv = [cell_uv(ROOTS, 0, f0), cell_uv(ROOTS, 1, f0), cell_uv(ROOTS, 1, 1), cell_uv(ROOTS, 0, 1)]
            mb.quad(pts, uv, [cnp(p) for p in pts])
    else:
        cap(rings[-1], 1, 0.25)
    # what grows on it
    grow = lambda p: unit(UP + np.array([0.0, 0.0, p[2] * 0.5]))
    for i, f in enumerate((0.16, 0.34, 0.5, 0.66, 0.84) if not plate else (0.12, 0.3, 0.47, 0.62, 0.78)):
        f += rng.uniform(-0.05, 0.05)
        kind = (2, 0, 1, 2, 0)[i] if plate else (0, 2, 1, 0, 2)[i]
        p = top(f) + np.array([0, -0.04, rng.normal(0, 0.08)])
        if kind == 1:
            w = rng.uniform(1.3, 1.6)
            cross_cards(mb, rng, p, UP, w / aspect(NEST), w, NEST, grow)
        elif kind == 0:
            rect = SEEDS[int(rng.integers(3))]
            h = rng.uniform(0.55, 0.8)
            cross_cards(mb, rng, p, UP, h, h * aspect(rect) * 1.1, rect, grow)
        else:
            w = rng.uniform(1.0, 1.3)
            cross_cards(mb, rng, p, UP, w / aspect(BROM) * 0.9, w, BROM, grow, n=2)
    for i in range(4):  # the fungi: shelves out of its flank
        f = rng.uniform(0.15, 0.85)
        sg = 1 if i % 2 else -1
        c, rr = ctr(f), rad(f)
        a = rng.uniform(0.75, 1.25)
        p = c + (UP * math.cos(a) + np.array([0, 0, sg]) * math.sin(a)) * rr * 0.97
        w = rng.uniform(0.45, 0.65)
        outd = unit(np.array([0.0, 0.12, sg]))
        card(mb, rng, p - outd * 0.02, outd, np.array([1.0, 0, 0]), w / aspect(FUNGI), w, FUNGI, lambda q: unit(UP + np.array([0, 0, 0.3 * sg])))
    return mb


def weld(mb):
    """One vertex where cards and strips share a point (they are built quad by quad); every face towards its light."""
    seen, remap, verts = {}, [], []
    for v in mb.verts:
        k = tuple(round(c, 5) for c in v)
        if k not in seen:
            seen[k] = len(verts)
            verts.append(v)
        remap.append(seen[k])
    mb.verts = verts
    tris = [tuple(remap[i] for i in t) for t in mb.tris]
    keep = [i for i, t in enumerate(tris) if len(set(t)) == 3]
    mb.tris, mb.uvs, mb.nrm = [tris[i] for i in keep], [mb.uvs[i] for i in keep], [mb.nrm[i] for i in keep]
    for i, t in enumerate(mb.tris):  # wind each triangle so that its face agrees with its shading normals
        a, b, c = (np.array(mb.verts[j]) for j in t)
        if np.dot(np.cross(b - a, c - a), np.sum(mb.nrm[i], axis=0)) < 0:
            mb.tris[i], mb.uvs[i], mb.nrm[i] = t[::-1], mb.uvs[i][::-1], mb.nrm[i][::-1]
    return mb


def finish_log(mb):
    """As finish_plant, but a log's underside stays under the ground."""
    keep = []
    for i, t in enumerate(mb.tris):
        p = [np.array(mb.verts[j]) for j in t]
        if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) > 1e-9:
            keep.append(i)
    mb.tris, mb.uvs, mb.nrm = [mb.tris[i] for i in keep], [mb.uvs[i] for i in keep], [mb.nrm[i] for i in keep]
    return mb


PLANTS = {
    # name: (atlas, builder, triangle limit)
    "heliconia_0": (ATLAS, lambda: build_heliconia(3101, [(1.1, 3, True), (0.9, 3, False), (1.25, 3, True), (0.6, 2, False), (0.8, 2, False), (0.45, 2, False), (1.0, 2, True)], False), 200),
    "heliconia_1": (ATLAS, lambda: build_heliconia(3112, [(1.5, 3, True), (1.25, 3, False), (1.65, 3, True), (0.9, 2, False), (1.15, 2, True), (0.6, 2, False), (0.75, 2, False)], True, (1.3, 1.8)), 230),
    "bigleaf_0": (ATLAS, lambda: build_ear(3201, 11, 1.2), 220),
    "bigleaf_1": (ATLAS, lambda: build_calathea(3212, 5, 9, 0.92), 120),
    "seedlings_0": (ATLAS, lambda: build_seedlings(3301, 14, 5), 60),
    "rfpalm_0": (ATLAS, lambda: build_palm(3401, [((0, 0, 0), (0.25, 0.1), 4.4, 9, 2.0)]), 200),
    "rfpalm_1": (ATLAS, lambda: build_palm(3412, [((0.1, 0, 0), (0.3, 0.05), 4.3, 4, 1.5), ((-0.08, 0, 0.1), (-0.3, 0.25), 3.5, 4, 1.35),
                                                  ((-0.04, 0, -0.1), (-0.1, -0.34), 5.1, 5, 1.5)]), 270),
    "liana_0": (ATLAS, lambda: build_liana_loops(3501), 620),
    "liana_1": (ATLAS, lambda: build_liana_curtain(3512), 620),
    "rfgiant_0": (ATLAS, lambda: build_giant(3601), 1000),
    "rflog_0": (ATLAS, lambda: build_log(3701, 7.0, 0.42, False), 200),
    "rflog_1": (ATLAS, lambda: build_log(3712, 8.5, 0.5, True), 200),
    "heliconia_0_far": (ATLAS, lambda: build_heliconia_far(3121, "heliconia_0", HL_FAR[0]), 9),
    "heliconia_1_far": (ATLAS, lambda: build_heliconia_far(3122, "heliconia_1", HL_FAR[1]), 9),
    "bigleaf_0_far": (ATLAS, lambda: build_leaves_far(3221, "bigleaf_0", EARS, 5, (-50, -25), lift=0.72), 12),
    "bigleaf_1_far": (ATLAS, lambda: build_leaves_far(3222, "bigleaf_1", CALS, 5, (52, 70)), 12),
    "seedlings_0_far": (ATLAS, lambda: build_seedlings_far(3321), 12),
}
LOGS = ("rflog_",)
# model prefix: the cells of its leaves (the lianas' and logs': of what they mostly are), for colours()
LEAVES = {"heliconia_": HL_LEAVES, "bigleaf_0": EARS, "bigleaf_1": CALS, "seedlings_": SEEDS, "rfpalm_": PM_FRONDS, "liana_": [LN_BARK, LN_LEAVES],
          "rfgiant_": RG_SPRAYS + [RG_CLOUD], "rflog_": [LOG_BARK]}
# model prefix: (the most vertices, the least and greatest height in metres)
LIMITS = {"heliconia_": (350, 1.5, 3.1), "bigleaf_": (350, 0.6, 1.45), "seedlings_": (350, 0.2, 0.7), "rfpalm_": (400, 3.0, 7.0), "liana_": (600, 18.0, 22.5),
          "rfgiant_": (1500, 28.0, 32.0), "rflog_": (600, 0.5, 3.2)}
CLEAR = 2.2  # below this a palm is only its stems, within REACH of its foot
REACH = 0.4


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = [ATLAS], PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"])
        tris = j["accessors"][pr["indices"]]["count"] // 3
        size = pos.max(0) - pos.min(0)
        near = name[:-4] if name.endswith("_far") else name
        nv, hlo, hhi = next(v for k, v in LIMITS.items() if near.startswith(k))
        bad, note = [], ""
        if len(pos) > nv:
            bad.append("%d vertices, over %d" % (len(pos), nv))
        if not hlo <= pos[:, 1].max() <= hhi:
            bad.append("%.2f m high, not %.1f to %.1f" % (pos[:, 1].max(), hlo, hhi))
        if near.startswith("rfpalm_"):
            low = pos[pos[:, 1] < CLEAR]
            reach = float(np.hypot(low[:, 0], low[:, 2]).max())
            wide = pos[np.hypot(pos[:, 0], pos[:, 2]) > 0.6]
            note = "  reach below %.1f m %.2f, the fronds down to %.2f m" % (CLEAR, reach, wide[:, 1].min())
            if reach > REACH:
                bad.append("reaches %.2f m below %.1f m" % (reach, CLEAR))
        if near.startswith(LOGS):
            note = "  lowest %.3f" % pos[:, 1].min()
            if not -0.115 < pos[:, 1].min() < -0.03:
                bad.append("its underside at %.3f m" % pos[:, 1].min())
        if name.endswith("_far"):
            nj, nb = bu.load_glb(os.path.join(MODEL_DIR, near + ".glb"))
            npr = nj["meshes"][0]["primitives"][0]
            npos = bu.accessor(nj, nb, npr["attributes"]["POSITION"])
            nsize = npos.max(0) - npos.min(0)
            nt = nj["accessors"][npr["indices"]]["count"] // 3
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
            if abs(size[1] - nsize[1]) > 0.2 * nsize[1] or abs(size[0] - nsize[0]) > 0.3 * nsize[0]:
                bad.append("size %s, the near model %s" % (size.round(2).tolist(), nsize.round(2).tolist()))
        print("%-16s %3d triangles %4d vertices  size %s  height %.2f%s%s" % (name, tris, len(pos), size.round(2).tolist(), pos[:, 1].max(), note,
                                                                             "".join("   FAIL: " + s for s in bad)))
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
bm.GROUND[ATLAS] = (0.11, 0.085, 0.05, 1)  # leaf litter on wet earth
ROWS = [  # (the models, the picture's height, the gap between them, the camera's elevation)
    (["heliconia_0", "heliconia_1", "bigleaf_0", "bigleaf_1", "seedlings_0", "heliconia_0_far", "heliconia_1_far", "bigleaf_0_far", "bigleaf_1_far",
      "seedlings_0_far"], 620, 0.45, 7.0),
    (["rfpalm_0", "rfpalm_1", "rflog_0", "rflog_1"], 660, 0.6, 5.0),
    (["liana_0", "liana_1", "rfgiant_0"], 2300, 1.2, 2.0),
]
SMALL = ("bigleaf_", "seedlings_", "rflog_")


def render_one(name, az=-58, el=None, suffix=""):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = name.startswith(SMALL)
    tall = name.startswith("liana_")
    sc = bm.ground(bu.stage((640, 640) if small else (400, 1000) if tall else (640, 800)), ATLAS)
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, az, (16 if small else 5) if el is None else el, fill=0.8 if small else 0.7)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(out):
    """A row for each group beside a 1.8 m figure: the floor plants and their far twins; the palms and logs; the
    lianas and the giant."""
    from PIL import Image
    rows = []
    for i, (names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/rainforest_row_%d.png" % i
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
                mb = weld(finish_log(fn()) if name.startswith(LOGS) else bw.finish_tree(fn()))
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
                render_lineup(os.path.join(PREV, "rainforest_lineup.png"))
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
