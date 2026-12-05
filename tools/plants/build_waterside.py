# build_waterside.py - the plants of the water's edge, textured: common reed (Phragmites australis, reeds_0/1:
# a stand of slender jointed stems two metres high, narrow grey-green leaves flagging from them, each stem
# ending in a feathery purple-brown plume that nods to one side; last year's dead straw stems among them),
# tussock sedge and soft rush (Carex, Juncus, sedge_0/1: a dense tussock at the water's edge, dark green,
# the sedge's blades arching over, the rush's stiff and pointed with small brown flowers at their sides;
# straw-coloured dead blades in both) and bulrush or reedmace (Typha latifolia, cattail_0: a clump of flat
# strap-like blue-green blades and, among them, stalks with the brown cigar heads).
#
# They stand in long bands along every river and lake shore of the temperate stages, so they are as light
# as the tall grass: a few upright cards crossing at the middle of the clump and a ring of them round it,
# each bent once; the far twins are three crossed cards. All share one atlas, "waterside".
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/plants/build_waterside.py              # textures + models + check + previews
#     python3 -I tools/plants/build_waterside.py textures     # only the atlas
#     python3 -I tools/plants/build_waterside.py models       # only the .glb files, far twins too (needs the atlas)
#     python3 -I tools/plants/build_waterside.py check        # verify every .glb this script writes
#     python3 -I tools/plants/build_waterside.py previews     # Cycles previews + the line-up
#     python3 -I tools/plants/build_waterside.py colours      # the leaves' mean colours (core/meshes.cpp leafColour)
#     python3 -I tools/plants/build_waterside.py models previews reeds_1     # a model's name narrows models/previews
#
# Output (relative to the repo root):
#     game/assets/models/{reeds_0,reeds_1,sedge_0,sedge_1,cattail_0}.glb and their _far.glb twins
#     game/assets/plants/textures/waterside_{albedo.jpg,normal.png,rough.jpg,mask.png}
#     game/assets/plants/previews/<name>.png, waterside_lineup.png
#
# Conventions as build_wild.py (whose helpers' homes this imports): Y up, metres, origin at the base, one
# mesh / one primitive with POSITION, NORMAL, TEXCOORD_0, material "plant:waterside", no images embedded,
# baseColorFactor = mean linear colour of the atlas's opaque texels, DirectX normal maps, UVs inside
# [0,1]. These are new models (no plain ones before them): their sizes are SIZES below. Fixed seeds:
# deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_plants as bp  # noqa: E402
import build_utah as bu  # noqa: E402
import build_more as bm  # noqa: E402
from build_plants import Canvas, MeshBuilder, card_strip, cell_uv, finish_cards, fit, rgb, unit  # noqa: E402
from build_utah import UP, _dir, _inside, _mix, bezier, finish_plant  # noqa: E402
from build_broadleaf import _fits  # noqa: E402
from build_more import dot  # noqa: E402

TEX, PREV, MODEL_DIR, SIZE, SS = bp.TEX, bp.PREV, bp.MODEL_DIR, bp.SIZE, bp.SS
ATLAS = "waterside"

# ----------------------------------------------------------------------------------------------
# atlas layout (pixels: x0, y0, x1, y1; image row 0 on top); every cell's plant stands on its bottom centre
# ----------------------------------------------------------------------------------------------
RD_STANDS = [(0, 0, 256, 700), (256, 0, 512, 700)]  # a few stems of reed, their plumes at the top
CT_CLUMPS = [(512, 0, 768, 700), (768, 0, 1024, 700)]  # bulrush: blades and heads
SG_CAREX = [(0, 700, 341, 1024), (341, 700, 682, 1024)]  # a tussock of sedge from the side
SG_RUSH = [(682, 700, 1024, 1024)]  # a tussock of soft rush

REED = (rgb(86, 110, 54), rgb(92, 128, 62), rgb(130, 152, 84))  # a blade's colours: at its foot, along it, at its tip
CULM = (rgb(146, 142, 80), rgb(128, 142, 74), rgb(118, 138, 72))
TYPHA = (rgb(116, 130, 76), rgb(84, 120, 70), rgb(118, 144, 90))
CAREX = (rgb(52, 64, 30), rgb(52, 90, 38), rgb(98, 124, 56))
JUNCUS = (rgb(72, 72, 36), rgb(44, 82, 40), rgb(80, 112, 54))
STRAW = (rgb(128, 104, 64), rgb(186, 160, 102), rgb(204, 184, 130))


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def _tint(rng, yellow=0.12, blue=0.16):
    k = rng.random()
    t = np.array([1.14, 1.05, 0.78]) if k < yellow else np.array([0.86, 0.95, 0.97]) if k < yellow + blue else np.ones(3)
    return (t * (1 + rng.normal(0, 0.07))).astype(np.float32)


def _bez(p, t):
    return (1 - t) ** 2 * p[0] + 2 * t * (1 - t) * p[1] + t * t * p[2]


def _heading(p, t):
    d = 2 * (1 - t) * (p[1] - p[0]) + 2 * t * (p[2] - p[1])
    return math.atan2(d[0], -d[1])


def _droop(a, k):
    """Heading a (0 = up, clockwise) pulled towards the ground by k."""
    d = _dir(a) + np.array([0.0, k])
    return math.atan2(d[0], -d[1])


class Culm:
    """A stem's path up a cell: straight, leaning by `lean`, the last of it nodding over by `nod` (radians, signed)."""

    def __init__(self, base, lean, ln, nod, n=40):
        self.pts, self.ang = [np.array(base, float)], []
        for i in range(n):
            a = lean + nod * bp.smoothstep(0.62, 1.0, (i + 0.5) / n) ** 1.6
            self.ang.append(a)
            self.pts.append(self.pts[-1] + _dir(a) * ln / n)
        self.n = n

    def at(self, t):
        x = min(max(t, 0.0), 1.0) * self.n
        i = min(int(x), self.n - 1)
        return self.pts[i] + (self.pts[i + 1] - self.pts[i]) * (x - i)

    def heading(self, t):
        return self.ang[min(int(min(max(t, 0.0), 1.0) * self.n), self.n - 1)]

    def draw(self, cv, w0, cols, tint):
        for i in range(self.n):
            f = i / self.n
            c = _mix(_mix(cols[0], cols[1], min(1.0, f * 3)), cols[2], max(0.0, f * 1.5 - 0.5)) * tint
            r0, r1 = (max(0.6, w0 * 0.5 * (1 - 0.55 * g)) for g in (f, f + 1 / self.n))
            cv.capsule(self.pts[i], self.pts[i + 1], r0, r1, c, c, hamp=1.0, rough=0.6, shade=0.22)


def reed_plume(cv, rng, rect, culm, wind, dead):
    """A reed's panicle on the last of its stem: many fine branches, hanging to the side the stem nods to."""
    n = 20
    for j in range(n):
        f = j / (n - 1)
        t = 0.855 + 0.145 * f
        q = culm.at(t)
        full = math.sin(math.pi * min(1.0, 0.1 + f * 1.05) ** 0.7) ** 0.8  # fullest below its middle, a point at its end
        for sg in ((wind, wind, -wind) if not dead else (wind, -wind)):
            a = _droop(culm.heading(t) + sg * rng.uniform(0.2, 0.75), 0.45 if sg == wind else 0.15)
            ln = rng.uniform(24, 38) * full * (1.0 if sg == wind else 0.7) * (0.7 if dead else 1.0)
            if dead:
                c = _mix(rgb(150, 132, 104), rgb(196, 182, 152), rng.random())
            else:
                c = _mix(rgb(88, 56, 66), rgb(146, 104, 102), rng.random())
                if rng.random() < 0.18:  # the silky hairs catching the light
                    c = _mix(rgb(160, 130, 124), rgb(190, 166, 152), rng.random())
            if ln > 5 and _fits(q, a, ln + 3, rect, 3):
                cv.leaf(q, a, ln, rng.uniform(4.2, 5.8), c, hamp=0.9, rough=0.85, shade=0.15, rib=0.0)
                m = q + _dir(a) * ln * 0.45
                a2 = _droop(a + sg * rng.uniform(0.2, 0.5), 0.3)
                if _fits(m, a2, ln * 0.6 + 3, rect, 3):
                    cv.leaf(m, a2, ln * 0.6, 3.6, c * 1.06, hamp=0.9, rough=0.85, shade=0.15, rib=0.0)


def paint_reeds(cv, rng, rect, nstems, wind):
    """A few stems of common reed: each a thin jointed culm, leaves flagging from its joints (most to the side the
    wind has set them), a plume on the tallest; one or two of last year's, dead, straw-coloured and all but bare."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    for _ in range(9):  # dead leaves and broken straw at the foot
        bx = cx + rng.normal(0, w * 0.13)
        ang = float(np.clip(rng.normal(0, 0.7) + (bx - cx) / (w * 0.4), -1.3, 1.3))
        bp._blade(cv, rng, (bx, by), ang, rng.uniform(0.08, 0.2) * h, rng.uniform(5, 7), rect, _tint(rng) * 0.85, cols=STRAW)
    stems = []
    for i in range(nstems):
        bx = cx + (i + 0.5 - nstems / 2) / nstems * w * 0.6 + rng.normal(0, w * 0.02)
        dead = i in (1, nstems - 2) if nstems > 6 else i == 1
        stems.append((bx, h * (rng.uniform(0.66, 0.84) if dead else rng.uniform(0.76, 0.985)), dead))
    for i in rng.permutation(nstems):
        bx, ln, dead = stems[i]
        plume = dead or ln > h * 0.82
        lean = float(np.clip(rng.normal(0, 0.012) + (bx - cx) / (w * 9.0), -0.05, 0.05))
        nod = wind * rng.uniform(0.5, 0.95) if plume else wind * rng.uniform(0.0, 0.2)
        culm = Culm((bx, by), lean, ln, nod)
        for _ in range(8):  # (keep its head in the cell)
            if _inside(culm.pts[-1], rect, 34 if plume else 8):
                break
            nod *= 0.7
            culm = Culm((bx, by), lean - wind * 0.012, ln, nod)
        culm.draw(cv, 3.3 if dead else 3.8, STRAW if dead else CULM, np.ones(3, np.float32) if dead else _tint(rng))
        for t in np.arange(0.14, 0.8 if plume else 0.9, 0.062):
            t = float(t + rng.normal(0, 0.008))
            q = culm.at(t)
            dot(cv, q, 2.3, (STRAW[0] if dead else rgb(112, 120, 62)) * 0.9, hamp=1.2, rough=0.6)  # the joint
            if dead and rng.random() < 0.8:
                continue
            sg = wind if rng.random() < 0.7 else -wind
            a = culm.heading(t) + sg * rng.uniform(0.5, 1.0)
            ll = rng.uniform(92, 140) * (1.05 - 0.5 * abs(t - 0.5)) * (0.6 if dead else 1.0)
            yel = t < 0.3 and rng.random() < 0.4  # the lowest leaves going over
            bp._blade(cv, rng, q, a, ll, rng.uniform(6.0, 8.2), rect, _tint(rng, 0.2) * (0.9 if yel else 1.0), droop=rng.uniform(0.0, 0.4), nseg=18,
                      taper=1.6, cols=STRAW if dead or yel else REED)
        if plume:
            reed_plume(cv, rng, rect, culm, wind, dead)


def paint_cattail(cv, rng, rect, nheads):
    """A clump of bulrush: stiff flat blades fanning a little from the foot, a few bent over at the tip; stalks among
    them, each with its brown velvet cigar and the bare spike of the spent male flowers over it."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
    w, h = rect[2] - rect[0], rect[3] - rect[1]

    def blade(lo, hi, dead=False):
        bx = cx + rng.normal(0, w * 0.085)
        ang = float(np.clip(rng.normal(0, 0.3 if dead else 0.085) + (bx - cx) / (w * 1.15), -0.9, 0.9))
        bent = rng.random() < 0.14
        bp._blade(cv, rng, (bx, by), ang, rng.uniform(lo, hi) * h, rng.uniform(7.0, 9.5), rect, _tint(rng, 0.1, 0.25) * (0.86 if dead else 1.0),
                  droop=rng.uniform(0.7, 1.3) if bent or dead else rng.uniform(0.0, 0.16), nseg=30, taper=1.3 if dead else 3.2, cols=STRAW if dead else TYPHA)

    for _ in range(7):
        blade(0.2, 0.5, True)
    for _ in range(17):
        blade(0.6, 0.985)
    for i in range(nheads):
        bx = cx + (i + 0.5 - nheads / 2) / nheads * w * 0.42 + rng.normal(0, w * 0.03)
        ang = float(np.clip(rng.normal(0, 0.03) + (bx - cx) / (w * 1.6), -0.3, 0.3))
        p = bp._blade(cv, rng, (bx, by), ang, rng.uniform(0.7, 0.93) * h, 3.8, rect, np.ones(3, np.float32), droop=0.03, nseg=24, taper=9.0,
                      cols=(TYPHA[0], rgb(132, 140, 80), rgb(168, 150, 96)))
        t0, t1 = 0.775, 0.775 + rng.uniform(0.11, 0.15)
        r = rng.uniform(4.6, 5.6)
        brown = _mix(rgb(70, 42, 26), rgb(98, 60, 36), rng.random())
        pts = [_bez(p, t) for t in np.linspace(t0, t1, 6)]
        for a, b in zip(pts, pts[1:]):
            cv.capsule(a, b, r, r, brown * 0.9, brown * 1.1, hamp=3.0, rough=0.95, shade=0.3, hbase=1.0)
        for _ in range(40):  # the velvet
            f = rng.random()
            q = _bez(p, t0 + (t1 - t0) * f) + np.array([rng.uniform(-0.7, 0.7) * r, 0.0])
            dot(cv, q, 0.9, brown * rng.uniform(0.8, 1.3), hamp=0.5, rough=0.95, hbase=3.4)
    for _ in range(9):  # the shorter blades in front of the stalks
        blade(0.45, 0.74)


def _dome(a, hw, hh):
    """How far a blade may reach from the tussock's foot, its tip heading a: an ellipse hw wide, hh high."""
    return 1.0 / math.hypot(math.sin(a) / hw, math.cos(a) / hh)


def paint_sedge(cv, rng, rect):
    """A tussock of sedge: a thatch of dead straw at its foot, a dense fountain of narrow dark blades arching up and over
    all round, a share of them dead and straw-coloured, a few thin stalks with brown spikes."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    hw, hh = w * 0.5 - 12, h - 16
    jobs = []
    for i in range(118):
        kind = "t" if i < 22 else "d" if i < 38 else "s" if i < 44 else "b"
        ang = float(np.clip(rng.normal(0, 0.95 if kind in "td" else 0.3 if kind == "s" else 0.56), -1.4, 1.4))
        droop = rng.uniform(0.2, 0.9 if kind in "td" else 0.7) if kind != "s" else rng.uniform(0.1, 0.4)
        droop = min(droop, 1.52 - abs(ang))  # (no tip below the foot)
        ln = _dome(abs(ang) + droop, hw, hh) * (rng.uniform(0.3, 0.55) if kind == "t" else rng.uniform(0.62, 1.0))
        jobs.append((kind, cx + rng.normal(0, w * 0.03), ang, droop, ln))
    order = [j for j in jobs if j[0] == "t"] + [jobs[i] for i in rng.permutation(len(jobs)) if jobs[i][0] != "t"]
    for kind, bx, ang, droop, ln in order:
        if kind == "s":
            p = bp._blade(cv, rng, (bx, by), ang, ln, 2.8, rect, _tint(rng), droop=droop, taper=7.0, cols=CAREX)
            for j in range(7):  # its spikes: a few brown catkins near the end
                t = 0.7 + 0.3 * j / 6
                a = _heading(p, t) + (1 if j % 2 else -1) * rng.uniform(0.2, 0.6)
                cv.leaf(_bez(p, t), a, rng.uniform(9, 14), rng.uniform(4.0, 5.2), _mix(rgb(82, 56, 32), rgb(128, 96, 54), rng.random()), hamp=1.2, rough=0.8,
                        rib=0.0)
            continue
        dead = kind in "td"
        bp._blade(cv, rng, (bx, by), ang, ln, rng.uniform(4.6, 6.4), rect, _tint(rng, 0.08, 0.2) * (0.8 if kind == "t" else 1.0), droop=droop, nseg=20,
                  taper=1.5, cols=STRAW if dead else CAREX)


def paint_rush(cv, rng, rect):
    """A tussock of soft rush: stiff round stems, dark and glossy, standing out all round like a pincushion, each ending
    in a sharp point; a tuft of small brown flowers at the side of many, a hand below the tip; dead straw ones among them."""
    cx, by = (rect[0] + rect[2]) * 0.5, rect[3] - 4
    w, h = rect[2] - rect[0], rect[3] - rect[1]
    hw, hh = w * 0.5 - 14, h - 14
    for i in rng.permutation(125):
        dead = i < 26
        ang = float(np.clip(rng.normal(0, 0.8 if dead else 0.48), -1.35, 1.35))
        droop = min(rng.uniform(0.3, 0.9) if dead and rng.random() < 0.5 else rng.uniform(0.0, 0.14), 1.5 - abs(ang))
        ln = _dome(abs(ang) + droop, hw, hh) * (rng.uniform(0.35, 0.8) if dead else rng.uniform(0.6, 1.0))
        p = bp._blade(cv, rng, (cx + rng.normal(0, w * 0.035), by), ang, ln, rng.uniform(3.4, 4.4), rect, _tint(rng, 0.06, 0.2), droop=droop, nseg=14,
                      taper=4.5, cols=STRAW if dead else JUNCUS)
        if not dead and rng.random() < 0.42:
            t = rng.uniform(0.7, 0.84)
            q, a = _bez(p, t), _heading(p, t)
            sg = 1 if rng.random() < 0.5 else -1
            for _ in range(5):
                c = q + _dir(a + sg * rng.uniform(0.5, 1.5)) * rng.uniform(2.0, 6.5)
                if _inside(c, rect, 4):
                    dot(cv, c, rng.uniform(1.6, 2.5), _mix(rgb(84, 56, 32), rgb(140, 100, 56), rng.random()), hamp=1.5, rough=0.8, hbase=1.0)


def build_textures():
    rng = np.random.default_rng(9901)
    cv = Canvas(SIZE * SS, SIZE * SS, SS, SS)
    paint_reeds(cv, rng, RD_STANDS[0], 7, 1)
    paint_reeds(cv, rng, RD_STANDS[1], 6, -1)
    paint_cattail(cv, rng, CT_CLUMPS[0], 3)
    paint_cattail(cv, rng, CT_CLUMPS[1], 4)
    for rect in SG_CAREX:
        paint_sedge(cv, rng, rect)
    paint_rush(cv, rng, SG_RUSH[0])
    finish_cards(cv, ATLAS, 1.0)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def _nfn(out):
    return lambda p: unit(UP * 0.85 + unit(np.array([p[0], 0, p[2]]) + out * 1e-3) * 0.45 + out * 0.15)


def build_stand(seed, size, cells, ncross, nring, ring, lean, turn=0.5):
    """A stand of upright stems: `ncross` cards crossing near its middle and `nring` round them at up to `ring` metres,
    turned every way and leaning out by `lean` degrees; each card is bent once (4 triangles) and keeps its cell's shape."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, math.pi)
    for i in range(ncross + nring):
        outer = i >= ncross
        rect = cells[i % len(cells)]
        h = size[1] * (rng.uniform(0.74, 0.93) if outer else rng.uniform(0.92, 1.0))
        w = h * (rect[2] - rect[0]) / (rect[3] - rect[1])
        if outer:
            az = a0 + 2 * math.pi * (i - ncross + rng.uniform(-0.25, 0.25)) / nring
            out = np.array([math.cos(az), 0, math.sin(az)])
            base = out * ring * rng.uniform(0.6, 1.0)
            psi = az + math.pi / 2 + rng.normal(0, turn)
            th = math.radians(rng.uniform(*lean))
        else:
            psi = a0 + math.pi * (i + rng.uniform(-0.15, 0.15)) / ncross
            az = psi + (math.pi / 2 if rng.random() < 0.5 else -math.pi / 2)
            out = np.array([math.cos(az), 0, math.sin(az)])
            base = out * rng.uniform(0, 0.04)
            th = math.radians(rng.uniform(*lean)) * 0.3
        side = np.array([math.cos(psi), 0, math.sin(psi)]) * w
        rows = [(base + UP * (h * fy * math.cos(th * k)) + out * (h * fy * math.sin(th * k)), side, fy) for fy, k in ((0.0, 0.0), (0.5, 0.35), (1.0, 1.0))]
        card_strip(mb, rng, rows, rect, _nfn(out))
    return fit(mb, size)


def build_tussock(seed, size, cells, ninner, nouter, spread, lean):
    """A tussock: cards of it crossing at the middle, more leaning out round them (as build_plants.py's dry grass)."""
    return fit(bp.build_drygrass(seed, ninner, nouter, size[1], 0.9 * (size[0] + size[2]) / 2, cells, spread, lean), size)


def build_far(seed, size, cells):
    """The far twin: three crossed cards."""
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    a0 = rng.uniform(0, math.pi)
    for i in range(3):
        az = a0 + i * math.pi / 3 + rng.normal(0, 0.1)
        side = np.array([math.cos(az), 0, math.sin(az)])
        card_strip(mb, rng, [(np.zeros(3), side * size[0], 0.0), (UP * size[1], side * size[0], 1.0)], cells[i % len(cells)], _nfn(np.zeros(3)))
    return fit(mb, size)


# Extents (x, y, z) of the models, metres.
SIZES = {"reeds_0": (1.15, 2.3, 1.1), "reeds_1": (0.95, 1.8, 0.9), "sedge_0": (0.95, 0.55, 0.9), "sedge_1": (0.8, 0.68, 0.76),
         "cattail_0": (0.95, 1.85, 0.9)}
FAR = {"reeds_0": (0.95, 2.2, 0.9), "reeds_1": (0.8, 1.72, 0.76), "sedge_0": (0.85, 0.5, 0.82), "sedge_1": (0.72, 0.63, 0.7),
       "cattail_0": (0.8, 1.78, 0.78)}
S = SIZES
PLANTS = {
    # name: (atlas, builder, triangle limit)
    "reeds_0": (ATLAS, lambda: build_stand(4101, S["reeds_0"], RD_STANDS, 3, 9, 0.3, (3, 11)), 120),
    "reeds_1": (ATLAS, lambda: build_stand(4112, S["reeds_1"], RD_STANDS[::-1], 3, 7, 0.24, (4, 13)), 120),
    "sedge_0": (ATLAS, lambda: build_tussock(4201, S["sedge_0"], SG_CAREX, 3, 7, 0.13, (14, 40)), 80),
    "sedge_1": (ATLAS, lambda: build_tussock(4212, S["sedge_1"], SG_RUSH, 3, 6, 0.1, (10, 32)), 80),
    "cattail_0": (ATLAS, lambda: build_stand(4301, S["cattail_0"], CT_CLUMPS, 3, 7, 0.22, (3, 12)), 120),
    "reeds_0_far": (ATLAS, lambda: build_far(4121, FAR["reeds_0"], RD_STANDS), 12),
    "reeds_1_far": (ATLAS, lambda: build_far(4122, FAR["reeds_1"], RD_STANDS[::-1]), 12),
    "sedge_0_far": (ATLAS, lambda: build_far(4221, FAR["sedge_0"], SG_CAREX), 12),
    "sedge_1_far": (ATLAS, lambda: build_far(4222, FAR["sedge_1"], SG_RUSH), 12),
    "cattail_0_far": (ATLAS, lambda: build_far(4321, FAR["cattail_0"], CT_CLUMPS), 12),
}
ATLASES = {ATLAS: build_textures}
# model prefix: the cells of its leaves, for colours()
LEAVES = {"reeds_": RD_STANDS, "sedge_0": SG_CAREX, "sedge_1": SG_RUSH, "cattail_": CT_CLUMPS}


def check():
    saved = bu.ATLASES, bu.PLANTS, bu.PROPS
    bu.ATLASES, bu.PLANTS, bu.PROPS = list(ATLASES), PLANTS, {}
    try:
        ok = bu.check()
    finally:
        bu.ATLASES, bu.PLANTS, bu.PROPS = saved
    for name in PLANTS:  # sizes; a far twin a third of the near model at most, and about its size (tests/models_test.cpp)
        j, b = bu.load_glb(os.path.join(MODEL_DIR, name + ".glb"))
        pr = j["meshes"][0]["primitives"][0]
        pos = bu.accessor(j, b, pr["attributes"]["POSITION"])
        tris = j["accessors"][pr["indices"]]["count"] // 3
        size = pos.max(0) - pos.min(0)
        far = name.endswith("_far")
        near = name[:-4] if far else name
        want = np.array(FAR[near] if far else SIZES[near])
        bad = []
        if np.abs(size / want - 1).max() > 0.02:
            bad.append("size, not %s" % want.tolist())
        if far:
            nj, _ = bu.load_glb(os.path.join(MODEL_DIR, near + ".glb"))
            nt = nj["accessors"][nj["meshes"][0]["primitives"][0]["indices"]]["count"] // 3
            ns = np.array(SIZES[near])
            if tris * 3 > nt:
                bad.append("%d triangles, the near model %d" % (tris, nt))
            if abs(size[1] - ns[1]) > 0.2 * ns[1] or abs(size[0] - ns[0]) > 0.35 * ns[0]:
                bad.append("not the near model's size %s" % ns.tolist())
        print("%-14s %3d triangles %3d vertices  size %s  reach %.2f m  largest %.2f m%s" % (
            name, tris, len(pos), size.round(2).tolist(), float(np.hypot(pos[:, 0], pos[:, 2]).max()), float(size.max()),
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
bm.GROUND[ATLAS] = (0.13, 0.12, 0.06, 1)  # a muddy bank
NEAR = ["reeds_0", "reeds_1", "cattail_0", "sedge_0", "sedge_1"]
ROWS = [  # (the models, the picture's height, the gap between them, the camera's elevation)
    (NEAR, 760, 0.5, 4.0),
    ([n + "_far" for n in NEAR], 760, 0.5, 4.0),
]


def render_one(name, az=-58, el=None, suffix=""):
    import bpy
    bp.reset_scene()
    obs = bu.load_model(name)
    small = name.startswith("sedge")
    sc = bm.ground(bu.stage((640, 640) if small else (640, 800)), ATLAS)
    lo, hi = bu.bounds(obs)
    bu.aim(sc, lo, hi, az, (16 if small else 6) if el is None else el, fill=0.8 if small else 0.74)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def render_lineup(out):
    """Beside a 1.8 m figure: the models, then their far twins."""
    from PIL import Image
    rows = []
    for i, (names, h, gap, el) in enumerate(ROWS):
        path = "/tmp/waterside_row_%d.png" % i
        bm.render_row(names, path, (2000, h), gap, el, ATLAS)
        rows.append(Image.open(path).convert("RGB"))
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
                if sel(name) and not name.endswith("_far") and "lineup" not in args:
                    render_one(name)
            if not names:
                render_lineup(os.path.join(PREV, "waterside_lineup.png"))
        finally:
            bu.PLANTS = saved
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
