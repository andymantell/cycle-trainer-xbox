# build_azaleas.py - the Cherry blossom valley's azaleas as the wild shrub, in place of the clipped pink dome
# (azalea_0/1 of tools/plants/build_japan.py, 84 triangles covered in flowers). After photographs of
# Rhododendron kaempferi and R. indicum at a wood's edge in Japan (habit, twig, leaf, flower):
#   azalea_0   in flower, salmon-red (yama-tsutsuji, R. kaempferi)
#   azalea_1   in flower, a soft magenta-pink (the pink forms, and R. indicum)
#   azalea_2   the same shrub mostly in leaf: a few late flowers, some spent
# Many thin grey-brown stems from the foot, bare below; each ends in a tier of twigs spreading almost level,
# every twig's end a rosette of small, dull, slightly hairy elliptical leaves, so that the shrub is built of
# open layers with the stems and the air seen between. The flowers (five-lobed funnels 4-5 cm across, darker
# flecks on the upper lobe, long stamens) stand in loose trusses of two or three at the ends of the outer and
# upper shoots: a third to a half of the outline, green between, pointed buds among them. Irregular: stems of
# very different lengths, one side higher, a low limb reaching out. They are planted in banks, touching, so
# each is 1.2-1.8 m across and 0.9-1.6 m high.
#
# Built with the parts of build_shrubs.py (its canvas stamps, Shrub, emit, cards): three levels with one
# origin and one bounding box,
#   <name>.glb       <= 700 triangles: the stems as thin tubes and ribbons, each leafy twig a cut-out card
#   <name>_mid.glb   <= 180: the main stems, and a pair of bough cards for each cluster of twigs
#   <name>_far.glb   <=  30: seven clusters, a pair of textured cards each (same atlas, outline and colour)
# One atlas, "azaleas" (the same four files and SIZE as shrubsa): a band per model, each a bark strip, three
# sprays (0 in leaf, 1 with buds and a flower, 2 a truss in bloom; azalea_2: leaf, leaf, a late flower) and two
# boughs (a branch of such twigs for the mid and far levels: 0 with few flowers, 1 in bloom). Everything is
# painted here, leaf by leaf and petal by petal; no photograph's pixels are used.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_azaleas.py              # textures + models + check + line-up
#     python3 -I tools/plants/build_azaleas.py textures     # only the atlas
#     python3 -I tools/plants/build_azaleas.py models       # only the .glb files (needs the atlas)
#     python3 -I tools/plants/build_azaleas.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_azaleas.py colours      # each model's leaf colour and whole colour
#     python3 -I tools/plants/build_azaleas.py lineup       # the Cycles line-up (CPU) against the old domes
#
# Output (relative to the repo root):
#     game/assets/models/azalea_{0,1,2}{,_mid,_far}.glb
#     game/assets/plants/textures/azaleas_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/azaleas_lineup.jpg (also to LINEUP_COPY)
#
# Conventions as build_shrubs.py: Y up, metres, origin at the base, one mesh / one primitive with POSITION,
# NORMAL, TEXCOORD_0, material "plant:azaleas", no images embedded, baseColorFactor = mean linear colour of the
# atlas's opaque texels, DirectX normal map, UVs inside [0,1]. Fixed seeds: deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_shrubs as bs  # noqa: E402
from build_plants import Canvas, finish_cards, rgb, unit  # noqa: E402
from build_utah import UP, _dir, _mix, finish_plant, paint_bark  # noqa: E402
from build_shrubs import GA, Shrub, along, blit, dir3, dirh, dot, leafstamp, path, sub_canvas  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "azaleas"
LINEUP_COPY = "/mnt/project-files/leftovers/azaleas-lineup.jpg"  # (a shared folder: written when it is there)
OLD_DIR = "/tmp/azalea_old"  # copies of the domes these replace (azalea_0/1.glb of build_japan.py), for the line-up
LODS = ("", "_mid", "_far")
LIMITS = {"": 700, "_mid": 180, "_far": 30}
NAMES = ["azalea_0", "azalea_1", "azalea_2"]
SPRAY, BOUGH = 0.30, 0.78  # metres a spray's and a bough's cell stand for (their height)

# Colours (sRGB): leaf (dark, light, odd, how often the odd one), petal (deep, pale), the flecks on the upper
# lobe, a bud. Restrained: a petal's albedo is well inside what paint or cloth could be.
LEAF = (rgb(64, 92, 44), rgb(116, 140, 66), rgb(144, 150, 82), 0.07)
TWIG = (rgb(92, 78, 62), rgb(112, 100, 66))
BARK = (rgb(62, 54, 46), rgb(112, 102, 90), rgb(146, 138, 124), 3.5, 0.3, rgb(120, 98, 76), 0.15)
BLOOM = {
    "azalea_0": dict(petal=(rgb(186, 70, 52), rgb(214, 104, 80)), fleck=rgb(150, 40, 40), bud=rgb(170, 56, 46)),
    "azalea_1": dict(petal=(rgb(176, 84, 122), rgb(204, 124, 152)), fleck=rgb(142, 50, 96), bud=rgb(160, 66, 104)),
    "azalea_2": dict(petal=(rgb(186, 70, 52), rgb(214, 104, 80)), fleck=rgb(150, 40, 40), bud=rgb(170, 56, 46)),
}
# What each cell carries: the share of a twig's ends in flower, and in bud. (sprays 0, 1, 2), (boughs 0, 1)
CELLS = {
    "azalea_0": (((0.0, 0.1), (0.2, 0.45), (0.8, 0.15)), ((0.3, 0.25), (0.66, 0.2))),
    "azalea_1": (((0.0, 0.1), (0.2, 0.45), (0.8, 0.15)), ((0.3, 0.25), (0.66, 0.2))),
    "azalea_2": (((0.0, 0.0), (0.0, 0.0), (0.3, 0.0)), ((0.03, 0.0), (0.12, 0.0))),
}


# ----------------------------------------------------------------------------------------------
# atlas layout: a band per model (pixels: x0, y0, x1, y1; image row 0 on top)
# ----------------------------------------------------------------------------------------------
def cells(name):
    """The model's cells: (bark, [three sprays], [two boughs]). A spray is wider than long (a level fan)."""
    i = NAMES.index(name)
    h = SIZE // 3
    y0 = i * h
    ym = y0 + 150
    return ((0, y0, 32, y0 + h), [(32 + k * 216, y0, 32 + (k + 1) * 216, ym) for k in range(3)],
            [(32 + k * 250, ym, 32 + (k + 1) * 250, y0 + h) for k in range(2)])


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def leaf(cv, rng, p, ang, S, lum):
    """One leaf, 2-4.5 cm: elliptical to obovate, a short point, dull, the midrib sunk."""
    col = bs.pick(rng, LEAF, 1.3) * lum
    ln = rng.uniform(0.028, 0.05) * S
    leafstamp(cv, p, ang, ln, ln * rng.uniform(0.4, 0.5), col, peak=0.56, point=0.7, veins=5, pleat=0.25, rough=0.6, hamp=0.9,
              shade=0.2, rib=0.16)


def flower(cv, rng, p, S, bl, lum, spent=False):
    """A funnel of five lobes seen into, the upper lobe flecked darker; five long stamens curving up."""
    r = rng.uniform(0.019, 0.024) * S
    col = _mix(bl["petal"][0], bl["petal"][1], rng.random()) * lum
    if spent:  # a withered flower: shrunk, browned, hanging
        col = _mix(col, rgb(132, 96, 70), 0.6)
        r *= 0.7
    a0 = rng.uniform(0, 2 * math.pi)
    for k in range(5):
        a = a0 + 2 * math.pi * k / 5 + rng.normal(0, 0.1)
        leafstamp(cv, p, a, r * rng.uniform(0.9, 1.1), r * (0.6 if spent else 0.98), col * rng.uniform(0.9, 1.08), peak=0.6, point=0.5,
                  rough=0.55, hamp=0.7, shade=0.25, rib=0.0, wave=0.12)
    if spent:
        return
    for _ in range(7):  # the flecks, on the lobe that points up
        f = rng.uniform(0.3, 0.7)
        q = (p[0] + _dir(a0)[0] * r * f + rng.normal(0, 0.1) * r, p[1] + _dir(a0)[1] * r * f + rng.normal(0, 0.1) * r)
        dot(cv, q, max(0.045 * r, 0.6), bl["fleck"] * lum, rough=0.6, hamp=0.2)
    dot(cv, p, 0.16 * r, col * 0.62, rough=0.6, hamp=0.3)  # the throat
    for k in range(5):
        a = a0 + math.pi + rng.normal(0, 0.5)
        e = (p[0] + _dir(a)[0] * r * 0.9, p[1] + _dir(a)[1] * r * 0.9)
        cv.capsule(p, e, 0.45, 0.4, col * 1.1, col * 1.2, hamp=0.3, rough=0.5, shade=0.0)
        dot(cv, e, max(0.05 * r, 0.65), rgb(88, 52, 60) * lum, rough=0.6, hamp=0.3)


def bud(cv, rng, p, ang, S, bl, lum):
    ln = rng.uniform(0.012, 0.02) * S
    leafstamp(cv, p, ang, ln, ln * 0.42, bl["bud"] * lum * rng.uniform(0.9, 1.1), peak=0.42, point=0.9, rough=0.5, hamp=1.0, shade=0.25, rib=0.0)
    leafstamp(cv, p, ang, ln * 0.4, ln * 0.4, rgb(108, 116, 62) * lum, peak=0.5, point=0.6, rough=0.6, hamp=0.6, shade=0.1, rib=0.0)  # the calyx


def rosette(cv, rng, tip, ang, S, lum, n=None):
    """The leaves crowded at a twig's end, spread like the ribs of a fan (and one or two behind)."""
    n = int(rng.integers(7, 11)) if n is None else n
    for k in rng.permutation(n):
        a = ang + (k / max(n - 1, 1) - 0.5) * rng.uniform(2.6, 3.6) + rng.normal(0, 0.12)
        leaf(cv, rng, tip, a, S * (1.0 - 0.25 * abs(k / max(n - 1, 1) - 0.5)), lum * rng.uniform(0.86, 1.06))


def twiglet(cv, rng, q, e, fa, S, lum, w):
    """This year's shoot: leaves alternately along its outer two thirds, and the rosette at its end."""
    cv.capsule(q, e, w, w * 0.75, TWIG[0] * lum, TWIG[1] * lum, hamp=1.2, rough=0.8, shade=0.25)
    ln = float(np.linalg.norm(e - q))
    k, f = int(rng.integers(2)), 0.3
    while f < 0.92:
        sd = 1 if k % 2 else -1
        leaf(cv, rng, q + (e - q) * f, fa + sd * rng.uniform(0.6, 1.15), S * 0.9, lum * rng.uniform(0.82, 1.0))
        f += rng.uniform(0.7, 1.2) * 0.016 * S / max(ln, 1.0)
        k += 1
    rosette(cv, rng, e, fa, S, lum)


def fan(cv, rng, base, ang, L, S, bl, share, lum=1.0, w0=None, inside=None):
    """A leafy twig as the azalea makes it: a twig from `base` along `ang`, L long (atlas pixels), ending in a
    whorl of three or four shoots, with two or three more lower down, each leafy and ending in a rosette;
    `share` = (in flower, in bud): which ends carry a truss or buds. The ends are kept `inside` (a function
    of a point)."""
    w0 = 0.004 * S if w0 is None else w0
    bend = rng.normal(0, 0.22)
    pts, a = [np.array(base, float)], ang
    for i in range(4):
        a += bend / 4 + rng.normal(0, 0.05)
        pts.append(pts[-1] + _dir(a) * L * 0.6 / 4)
    ends = []
    nf = int(rng.integers(3, 5))
    for j in range(nf):  # the pseudo-whorl at the end of last year's wood
        fa = a + (j / max(nf - 1, 1) - 0.5) * rng.uniform(1.6, 2.4) + rng.normal(0, 0.12)
        ends.append((pts[-1], fa, L * 0.4 * rng.uniform(0.7, 1.05)))
    for j in range(int(rng.integers(2, 4))):  # older side twigs
        sd = 1 if j % 2 else -1
        ends.append((pts[1 + j % 3], a + sd * rng.uniform(0.7, 1.25), L * 0.42 * rng.uniform(0.6, 1.0)))
    tips = []
    for q, fa, fl in ends:
        e = q + _dir(fa) * fl
        k = 0
        while inside is not None and not inside(e) and k < 6:
            fl *= 0.8
            e = q + _dir(fa) * fl
            k += 1
        if inside is not None and not inside(e):
            continue
        tips.append((q, e, fa))
    order = rng.permutation(len(tips))
    back = lum * 0.7
    for i in order[: len(tips) // 3]:  # the shoots behind, darker
        twiglet(cv, rng, *tips[i], S, back, w0 * 0.3)
    for i in range(4):
        cv.capsule(pts[i], pts[i + 1], max(_mix(w0, w0 * 0.6, i / 4), 1.0) * 0.5, max(_mix(w0, w0 * 0.6, (i + 1) / 4), 1.0) * 0.5,
                   TWIG[0] * lum, TWIG[0] * lum, hamp=1.4, rough=0.8, shade=0.25)
    for i in order[len(tips) // 3:]:
        twiglet(cv, rng, *tips[i], S, lum * rng.uniform(0.9, 1.04), w0 * 0.3)
    for i in order:  # the trusses and buds stand on the rosettes
        q, e, fa = tips[i]
        u = rng.random()
        if u < share[0]:
            for _ in range(int(rng.integers(2, 4))):
                o = _dir(fa + rng.normal(0, 0.9)) * rng.uniform(0.008, 0.03) * S
                p = e + o
                if inside is None or inside(p):
                    flower(cv, rng, p, S, bl, lum * rng.uniform(0.88, 1.04), spent=bl.get("late", False) and rng.random() < 0.45)
            if rng.random() < 0.5 and not bl.get("late"):
                bud(cv, rng, e, fa + rng.normal(0, 0.8), S, bl, lum)
        elif u < share[0] + share[1]:
            for _ in range(int(rng.integers(1, 4))):
                bud(cv, rng, e + rng.normal(0, 0.004, 2) * S, fa + rng.normal(0, 0.6), S, bl, lum)


def paint_spray(cv, rng, name, rect, share):
    """A spray cell: a level fan of two or three twigs from the bottom centre (where its card joins the wood)."""
    sub = sub_canvas(rect)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    S = (h - 6) / SPRAY
    m = 0.05 * S
    inside = lambda q: m <= q[0] <= w - m and m <= q[1] <= h - m
    base = np.array([w * 0.5, h - 2.0])
    stem = base + _dir(rng.normal(0, 0.06)) * h * 0.2
    sub.capsule(base, stem, 0.0026 * S, 0.0022 * S, TWIG[0] * 0.9, TWIG[0], hamp=1.5, rough=0.8, shade=0.25)
    n = 3
    angs = [(-1.0, 0.0, 1.0)[k] * rng.uniform(0.85, 1.1) + rng.normal(0, 0.1) for k in range(n)]
    for a in sorted(angs, key=lambda a: -abs(a)):
        room = min((w * 0.5 - m) / max(abs(math.sin(a)), 0.25), (stem[1] - m) / max(math.cos(a), 0.25))
        fan(sub, rng, stem, a, room * rng.uniform(0.86, 0.98), S, BLOOM[name], share, lum=rng.uniform(0.9, 1.03), inside=inside)
    blit(cv, sub, rect)


def paint_bough(cv, rng, name, rect, share):
    """A bough cell: stems rising and spreading from the bottom centre, their fans in tiers one over another,
    the further ones darker: what a lobe of the shrub looks like from outside it."""
    sub = sub_canvas(rect)
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    S = (h - 6) / BOUGH
    m = 0.04 * S
    inside = lambda q: m <= q[0] <= w - m and m <= q[1] <= h - m
    base = np.array([w * 0.5, h - 2.0])
    spots = []
    for tier, (yf, nx) in enumerate(((0.82, 3), (0.62, 5), (0.42, 5), (0.25, 5), (0.12, 4))):
        for k in range(nx):
            x = w * (0.08 + 0.84 * (k + rng.uniform(0.2, 0.8)) / nx)
            y = h * (yf + rng.normal(0, 0.05)) + abs(x - w * 0.5) / (w * 0.5) * h * 0.1
            spots.append((tier, np.array([x, min(y, h * 0.86)])))
    for j in rng.permutation(len(spots)):
        tier, q = spots[j]
        behind = j % 3 == 0
        lum = (0.84 if behind else 1.0) * rng.uniform(0.94, 1.08) * (0.96 + 0.03 * tier)
        d = q - base
        a = math.atan2(d[0], -d[1]) * 0.75 + rng.normal(0, 0.25)
        if tier < 2 or j % 4 == 0:  # (the stems are seen below and here and there between)
            mid = base + d * 0.5 + np.array([0.0, h * 0.06])
            sub.capsule(base, mid, 0.0035 * S, 0.003 * S, TWIG[0] * 0.7 * lum, TWIG[0] * 0.8 * lum, hamp=1.5, rough=0.85, shade=0.25)
            sub.capsule(mid, q, 0.003 * S, 0.0022 * S, TWIG[0] * 0.8 * lum, TWIG[0] * 0.8 * lum, hamp=1.5, rough=0.85, shade=0.25)
        # (the upper and outer fans flower most: the lowest tier half as much)
        sh = (share[0] * (0.4 if tier == 0 else 0.9 if tier == 1 else 1.2) * (0.6 if behind else 1.0), share[1])
        fan(sub, rng, q, a, 0.2 * S * rng.uniform(0.8, 1.15), S, BLOOM[name], sh, lum=lum, w0=0.003 * S, inside=inside)
    blit(cv, sub, rect)


def build_textures():
    rng = np.random.default_rng(9911)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    BLOOM["azalea_2"]["late"] = True
    for name in NAMES:
        bark, sprays, boughs = cells(name)
        dark, mid, light, streak, crack, warm, plates = BARK
        paint_bark(cv, rng, bark, dark, mid, light, streak, 0, crack, warm=warm, plates=plates)
        for k, rect in enumerate(sprays):
            paint_spray(cv, rng, name, rect, CELLS[name][0][k])
        for k, rect in enumerate(boughs):
            paint_bough(cv, rng, name, rect, CELLS[name][1][k])
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# the shrub
# ----------------------------------------------------------------------------------------------
def azalea(name, seed, H, R, nstem, bloom, lop, low=None):
    """Thin stems fan from the foot, the outer ones leaning far out, of very different heights (highest towards
    `lop`); each ends in a tier of twigs spreading almost level, and bears one or two more tiers below it.
    `bloom`: the share of the outer and upper sprays that are trusses. `low`: the azimuth of a long low limb."""
    s = Shrub(name, seed)
    rng = s.rng
    a0 = rng.uniform(0, 2 * math.pi)

    def kind(p, outer):
        # flowers on the outer and upper shoots; buds on some of the rest
        hgt = min(p[1] / H, 1.0)
        u = rng.random()
        if u < bloom * (0.35 + 0.65 * outer) * (0.55 + 0.6 * hgt):
            return 2
        return 1 if rng.random() < 0.4 else 0

    def tier(p, t, az, reach, n, top):
        """A whorl of twigs about p, spreading almost level, more of them outwards (az)."""
        b0 = rng.uniform(0, 2 * math.pi)
        for j in range(n):
            b = b0 + 2 * math.pi * j / n + rng.normal(0, 0.3)
            out = 0.5 + 0.5 * math.cos(b - az)
            ln = reach * (0.5 + 0.6 * out) * rng.uniform(0.8, 1.15)
            d = unit(dir3(b, math.radians(rng.uniform(4, 30))) + t * 0.35)
            tw = path(rng, p, d, ln, 2, pull=lambda t_, p_, d_: UP * 0.1, wig=0.08, floor=0.12)
            s.limb(tw, 0.0045, 0.0025, 2)
            e, te = along(tw, 1.0)
            s.spray(e - te * 0.03, unit(te + UP * 0.12), 0.45, rng.uniform(0.85, 1.1), kind(e, max(out, 0.8 if top else 0.0)))
            if ln > 0.22:
                q, tq = along(tw, rng.uniform(0.35, 0.6))
                sd = np.cross(UP, tq) * rng.choice((-1, 1))
                s.spray(q, unit(tq * 0.6 + sd + UP * 0.15), 0.45, rng.uniform(0.75, 1.0), kind(q, out * 0.7))
        if top:  # the leader's own end
            s.spray(p, unit(t + UP * 0.5 + dirh(az) * 0.2), 0.6, rng.uniform(0.8, 1.0), kind(p, 1.0))

    for i in range(nstem):
        az = a0 + GA * i + rng.normal(0, 0.3)
        inner = i < 3
        short = not inner and i % 3 == 0  # a skirt of short stems: leaves to within a hand of the ground
        lean = math.radians(rng.uniform(6, 20) if inner else rng.uniform(40, 58) if short else rng.uniform(22, 44))
        tall = 0.62 + 0.38 * (0.5 + 0.5 * math.cos(az - lop))
        h = (H - SPRAY * 0.75) * tall * (rng.uniform(0.9, 1.0) if inner else rng.uniform(0.3, 0.42) if short else rng.uniform(0.55, 0.85))
        if low is not None and i == nstem - 1:  # the low limb: out along the ground and up at the end
            az, lean, h = low, math.radians(66), 0.3 * H
        ln = min(h / math.cos(lean), R * 1.0 / max(math.sin(lean), 0.3))
        foot = dirh(az) * rng.uniform(0.02, 0.09)
        d0 = unit(UP * math.cos(lean) + dirh(az) * math.sin(lean))
        st = path(rng, foot, d0, ln, 4, pull=lambda t, p, d: UP * 0.12, wig=0.07, floor=0.1)
        s.limb(st, rng.uniform(0.009, 0.014) if inner else rng.uniform(0.007, 0.011), 0.005, 0 if i < 5 else 1)
        p, t = along(st, 1.0)
        tier(p, t, az, 0.24, int(rng.integers(3, 5)), True)
        for f in ((0.74, 0.5, 0.3) if ln > 0.9 else (0.68, 0.4) if ln > 0.55 else (0.6,)):
            p, t = along(st, f + rng.normal(0, 0.04))
            if p[1] > 0.2:
                tier(p, t, az, 0.2, int(rng.integers(2, 4)), False)
    return s


KINDS = {
    # name: (builder, the size wanted: height, the wider way across)
    "azalea_0": (lambda: azalea("azalea_0", 9101, 1.3, 0.46, 12, 0.86, lop=0.8, low=3.6), ((0.9, 1.6), (1.2, 1.8))),
    "azalea_1": (lambda: azalea("azalea_1", 9112, 1.06, 0.44, 12, 0.86, lop=4.4, low=None), ((0.9, 1.6), (1.2, 1.8))),
    "azalea_2": (lambda: azalea("azalea_2", 9123, 1.2, 0.45, 12, 0.22, lop=2.6, low=5.6), ((0.9, 1.6), (1.2, 1.8))),
}


class _hooked:
    """build_shrubs' emit() works from its module's tables: these are put in their place, and put back."""

    def __enter__(self):
        self.saved = bs.cells, bs.LIMITS, dict(bs.SPECIES), dict(bs.FAR_STEMS)
        bs.cells, bs.LIMITS = cells, LIMITS
        for n in NAMES:
            bs.SPECIES[n] = dict(spray=SPRAY, bough=BOUGH)
            bs.FAR_STEMS[n] = 0

    def __exit__(self, *a):
        bs.cells, bs.LIMITS = self.saved[0], self.saved[1]
        for n in NAMES:
            bs.SPECIES.pop(n, None)
            bs.FAR_STEMS.pop(n, None)


_FULL = {}


def build(name, lod=""):
    """The model at one level; the lower ones are set into the full one's bounding box."""
    with _hooked():
        s = KINDS[name][0]()
        if name not in _FULL:
            full = finish_plant(bs.emit(s, ""))
            _FULL[name] = bs._box(full), s.stats
            if lod == "":
                return full
        mb = finish_plant(bs.emit(s, lod))
    if lod == "":
        return mb
    lo, hi = bs._box(mb)
    flo, fhi = _FULL[name][0]
    k = (fhi - flo) / np.maximum(hi - lo, 1e-9)
    assert 0.6 < k.min() and k.max() < 1.6, (name + lod, "does not fill the full model's box", k)
    mb.verts = [tuple(float(c) for c in (np.array(v) - lo) * k + flo) for v in mb.verts]
    return finish_plant(mb)


PLANTS = {name + lod: (ATLAS, (lambda name=name, lod=lod: build(name, lod)), LIMITS[lod]) for name in NAMES for lod in LODS}


# ----------------------------------------------------------------------------------------------
# colours, check
# ----------------------------------------------------------------------------------------------
def _hex(lin):
    return "#%02x%02x%02x" % tuple(int(v) for v in np.round(bs._srgb(lin) * 255))


def colours():
    """Per model: its leaf colour (the mean of the opaque texels of its band that are not petal: leaves, their
    shade, a little twig), the colour of all of its two boughs (what the mid and far levels show), and the
    share of those boughs' opaque texels that is petal."""
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64) / 255.0
    lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    petal = (alb[..., 0] > alb[..., 1] * 1.12) & (alb[..., 0] > 0.35)
    out = {}
    for name in NAMES:
        bark, sprays, boughs = cells(name)

        def px(rects, sel):
            return np.concatenate([lin[r[1]:r[3], r[0]:r[2]][sel[r[1]:r[3], r[0]:r[2]]] for r in rects])
        leafc = px(sprays + boughs, mask & ~petal).mean(0)
        allb = px(boughs, mask)
        share = len(px(boughs, mask & petal)) / len(allb)
        cover = len(allb) / sum((r[2] - r[0]) * (r[3] - r[1]) for r in boughs)
        share2 = len(px(sprays[2:], mask & petal)) / len(px(sprays[2:], mask))
        out[name] = (leafc, allb.mean(0), share, cover)
        print("%s: leaf %s; its boughs (mid and far levels) %s, %.0f%% of them petal, %.0f%% opaque; the truss spray %.0f%% petal"
              % (name, _hex(leafc), _hex(allb.mean(0)), 100 * share, 100 * cover, 100 * share2))
    return out


def lod_colours():
    """What each level shows: the mean colour (sRGB) of the opaque texels under its triangles, each triangle
    weighted by its area and its cell's opaque share. The levels of one model should agree."""
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64) / 255.0
    lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    out = {}
    for name in NAMES:
        bark, sprays, boughs = cells(name)
        rects = [bark] + sprays + boughs
        stat = []
        for r in rects:
            m = mask[r[1]:r[3], r[0]:r[2]]
            stat.append((lin[r[1]:r[3], r[0]:r[2]][m].mean(0), m.mean()))
        for lod in LODS:
            j, b = bu.load_glb(os.path.join(MODEL_DIR, name + lod + ".glb"))
            pr = j["meshes"][0]["primitives"][0]
            pos, uv = bu.accessor(j, b, pr["attributes"]["POSITION"]), bu.accessor(j, b, pr["attributes"]["TEXCOORD_0"])
            idx = bu.accessor(j, b, pr["indices"]).reshape(-1, 3)
            t = pos[idx].astype(np.float64)
            area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
            c = uv[idx].mean(1) * SIZE
            tot, wsum = np.zeros(3), 0.0
            for k, r in enumerate(rects):
                inr = (c[:, 0] >= r[0]) & (c[:, 0] < r[2]) & (c[:, 1] >= r[1]) & (c[:, 1] < r[3])
                w = area[inr].sum() * stat[k][1]
                tot, wsum = tot + stat[k][0] * w, wsum + w
            out[name + lod] = tot / wsum
            print("%-14s shows %s (%.1f m2 of leaf and flower)" % (name + lod, _hex(tot / wsum), wsum))
    return out


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = [ATLAS], PLANTS, {}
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
            tris = j["accessors"][j["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            print("%-14s %4d triangles (limit %d)" % (name + lod, tris, LIMITS[lod]))
            if np.abs(box[lod] - box[""]).max() > 2e-3:
                fail("%s%s is not in the full model's box" % (name, lod))
        sz = box[""][3:] - box[""][:3]
        print("%-14s %.2f x %.2f x %.2f m (x, y, z), all three levels" % (name, *sz))
        if not hr[0] <= sz[1] <= hr[1]:
            fail("%s is %.2f m high, not %.1f-%.1f" % (name, sz[1], *hr))
        if not (wr[0] <= max(sz[0], sz[2]) <= wr[1] and min(sz[0], sz[2]) >= 0.9 * wr[0]):
            fail("%s is %.2f x %.2f m across, not %.1f-%.1f" % (name, sz[0], sz[2], *wr))
        if abs(box[""][0] + box[""][3]) > 0.9 * sz[0] or abs(box[""][2] + box[""][5]) > 0.9 * sz[2]:
            fail("%s: the origin is not under the shrub" % name)
    cols = colours()
    for name, (leafc, allc, share, cover) in cols.items():
        r, g, b = (int(v) for v in np.round(bs._srgb(leafc) * 255))
        if not (g >= r and g > b and g <= 122 and r >= 0.62 * g):
            fail("%s's leaves are not a quiet green: %s" % (name, _hex(leafc)))
        want = (0.0, 0.12) if name == "azalea_2" else (0.12, 0.5)
        if not want[0] <= share <= want[1]:
            fail("%s: %.0f%% of its boughs is petal, not %.0f-%.0f%%" % (name, 100 * share, 100 * want[0], 100 * want[1]))
        if cover < 0.33:
            fail("%s's boughs are too thin to stand for a lobe" % name)
    shown = lod_colours()
    for name in NAMES:
        for lod in LODS[1:]:
            d = np.abs(bs._srgb(shown[name + lod]) - bs._srgb(shown[name])).max() * 255
            if d > 14:
                fail("%s%s's colour is %.0f/255 off the full model's" % (name, lod, d))
    # no neon: no opaque texel of the atlas both bright and saturated beyond what a petal in shade-free light is
    from PIL import Image
    alb = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_albedo.jpg")).convert("RGB"), np.float64)
    mask = np.asarray(Image.open(os.path.join(TEX, ATLAS + "_mask.png")).convert("L")) >= 128
    hot = (alb.max(-1) > 235) & mask
    if hot.mean() > 0.002:
        fail("%.2f%% of the atlas is brighter than 235" % (100 * hot.mean()))
    return ok


# ----------------------------------------------------------------------------------------------
# the line-up
# ----------------------------------------------------------------------------------------------
def _extent(path):
    j, _ = bu.load_glb(path)
    pr = j["meshes"][0]["primitives"][0]
    acc = j["accessors"][pr["attributes"]["POSITION"]]
    return acc["min"], acc["max"], j["accessors"][pr["indices"]]["count"] // 3


def render_row(items, out, title, width=2000, gap=0.3, el=7.0, samples=24, touch=False):
    """A 1.75 m post, then the models side by side at one scale (orthographic). items: (label, folder, file
    name without .glb, atlas). `touch`: planted as in a bank, each overlapping the next by a tenth."""
    import bpy
    from PIL import Image, ImageDraw, ImageFont
    bp.reset_scene()
    saved = bu.PLANTS, bu.MODEL_DIR
    try:
        x, xs, top, labels = 0.35, [], 1.75, []
        bs.post(0.0)
        for label, folder, fname, atlas in items:
            lo, hi, tris = _extent(os.path.join(folder, fname + ".glb"))
            bu.PLANTS, bu.MODEL_DIR = {fname: (atlas, None, 0)}, folder
            x += -lo[0] + (-0.12 * (hi[0] - lo[0]) if touch and xs else gap)
            bu.load_model(fname, x=x, y=(0.25 * (len(xs) % 2) if touch else 0.0))
            xs.append(x)
            labels.append("%s  %d" % (label, tris))
            x += hi[0]
            top = max(top, hi[1])
        x0, x1 = -0.3, x + gap
        height = top * 1.06 + 0.5
        res = (width, int(width * height / (x1 - x0)) // 2 * 2)
        sc = bu.stage(res, samples=samples)
        bpy.data.materials["ground"].node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.10, 0.085, 0.05, 1)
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
    finally:
        bu.PLANTS, bu.MODEL_DIR = saved
    try:
        font = ImageFont.load_default(size=17)
    except TypeError:
        font = ImageFont.load_default()
    im = Image.open(out).convert("RGB")
    dr = ImageDraw.Draw(im)
    for i, (label, xv) in enumerate(zip(labels, xs)):
        tw = dr.textlength(label, font=font)
        px = (xv - x0) / (x1 - x0) * im.width
        dr.text((min(max(px - tw / 2, 2), im.width - tw - 2), im.height - 24 - 20 * (i % 2)), label, fill=(255, 255, 255), font=font,
                stroke_width=2, stroke_fill=(0, 0, 0))
    dr.text((8, 6), title, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
    return im


def render_lineup(samples=24):
    from PIL import Image
    old = [("%s old" % n, OLD_DIR, n, "japan") for n in ("azalea_0", "azalea_1") if os.path.exists(os.path.join(OLD_DIR, n + ".glb"))]
    new = lambda lod: [(n + lod, MODEL_DIR, n + lod, ATLAS) for n in NAMES]
    rows = [render_row(old + new(""), "/tmp/azaleas_row0.png", "azaleas: a 1.75 m post; the clipped domes they replace; the full models (triangles)", samples=samples),
            render_row(new("_mid") + new("_far"), "/tmp/azaleas_row1.png", "the mid and far levels", samples=samples),
            render_row([(n, MODEL_DIR, n, ATLAS) for n in ("azalea_0", "azalea_2", "azalea_1", "azalea_0", "azalea_1", "azalea_2", "azalea_0")],
                       "/tmp/azaleas_row2.png", "planted touching, as in a bank (full models)", samples=samples, touch=True)]
    w = max(r.width for r in rows)
    im = Image.new("RGB", (w, sum(r.height for r in rows)), (24, 22, 18))
    y = 0
    for r in rows:
        im.paste(r, (0, y))
        y += r.height
    out = os.path.join(PREV, "azaleas_lineup.jpg")
    im.save(out, quality=88)
    print("wrote", out)
    if os.path.isdir(os.path.dirname(LINEUP_COPY)):
        im.save(LINEUP_COPY, quality=88)
        print("wrote", LINEUP_COPY)


def main():
    args = sys.argv[1:]
    what = set(args) or {"textures", "models", "check", "lineup"}
    for d in (TEX, PREV, MODEL_DIR):
        os.makedirs(d, exist_ok=True)
    if "textures" in what:
        build_textures()
        print("wrote", ATLAS, "atlas")
    if "models" in what:
        for name in NAMES:
            for lod in LODS:
                mb = build(name, lod)
                assert len(mb.tris) <= LIMITS[lod], (name + lod, len(mb.tris), "over the triangle budget")
                bp.export_model(name + lod, ATLAS, mb)
            lo, hi = _FULL[name][0]
            print("%s: %.2f m high, %.2f x %.2f m across; sprays grown %d, kept %d (%d bent)" % ((name, hi[1], hi[0] - lo[0], hi[2] - lo[2]) + _FULL[name][1]))
    if "check" in what and not check():
        sys.exit(1)
    if "colours" in what:
        colours()
    if "lineup" in what:
        render_lineup()


if __name__ == "__main__":
    main()
