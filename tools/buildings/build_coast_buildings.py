# build_coast_buildings.py - the stonework of the Cornish coast (the South West Coast Path), textured:
#
#     enginehouse     a ruined tin-mine engine house, as they stand on the cliffs from St Agnes to Botallack:
#                     a tall narrow house of killas (slate) rubble with granite quoins and brick-arched openings,
#                     8 m by 6 m and 11 m to its gables, roofless, its side walls' tops fallen in ragged bites; the
#                     bob wall (the front, +Z: the thick one that carried the beam) with the great arched plug
#                     doorway and the beam's opening over it; a round stack 20 m tall built into a back corner,
#                     rubble for two thirds of its height and brick above (lighter to carry up, and cheaper).
#     cornish_hedge   4 m of a Cornish hedge: an earth bank a metre high faced with stone both sides, the faces
#                     battered (and a little hollow, as they are built): big grounders at the foot, coursed
#                     stone above, the top two courses set on edge; its rounded top grown over with turf whose
#                     shaggy grass hangs over the faces' edges and stands in tufts along it. It runs along X,
#                     centred on the origin; its ends are cut square at x = -2 and x = +2 (each closed with its
#                     own stone face), so sections laid end to end along a line make one hedge.
#
# Both share one atlas, "cornish", and are built with build_buildings.py's kit (its Layer, Atlas, Mesh and Wall:
# each wall painted whole as an elevation, the geometry cutting the openings into it), with the same conventions:
# Y up, metres, origin at the base centre on the ground, the front towards +Z; one mesh / one primitive per .glb
# with POSITION, NORMAL, TEXCOORD_0, material "plant:cornish", no images embedded; DirectX normal maps;
# baseColorFactor = the mean linear colour of the atlas's opaque texels. Each has a flat-coloured "_far" twin.
# The atlas is registered in game/assets/plants/plants.json and core/material.h's kPlantAtlases.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_coast_buildings.py              # textures + models + previews + check
#     python3 -I tools/buildings/build_coast_buildings.py textures     # only the atlas
#     python3 -I tools/buildings/build_coast_buildings.py models       # only the .glb files
#     python3 -I tools/buildings/build_coast_buildings.py previews     # only the preview renders
#     python3 -I tools/buildings/build_coast_buildings.py check        # verify the written files
#
# Output (relative to the repo root):
#     game/assets/models/{enginehouse,cornish_hedge}.glb and their _far.glb twins
#     game/assets/plants/textures/cornish_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/{enginehouse,cornish_hedge}.png
#
# Everything is procedural with fixed seeds, so the build is deterministic.
import json
import math
import os
import struct
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
import build_buildings as bb  # noqa: E402
from build_buildings import Atlas, Far, Layer, Mesh, Region, V, Wall, foot, mix, palette, streaks  # noqa: E402
from build_plants import blur, rgb, smoothstep, unit  # noqa: E402

TEX, PREV, MODEL_DIR, S = bp.TEX, bp.PREV, bp.MODEL_DIR, bb.S
ATLAS = "cornish"
BUDGET = {"enginehouse": 2500, "cornish_hedge": 260}
FAR_BUDGET = {"enginehouse": 60, "cornish_hedge": 30}

KILLAS = [rgb(126, 112, 98), rgb(108, 100, 94), rgb(142, 124, 102), rgb(96, 90, 86), rgb(134, 110, 88), rgb(118, 116, 110), rgb(150, 132, 112)]
GRANITE = [rgb(158, 152, 140), rgb(140, 136, 128), rgb(170, 162, 148), rgb(150, 140, 126)]
BRICK = [rgb(150, 82, 60), rgb(128, 66, 50), rgb(166, 98, 70), rgb(112, 64, 54), rgb(142, 92, 72), rgb(158, 108, 84)]
LIME = rgb(168, 160, 142)  # old lime mortar
EARTH = rgb(74, 60, 44)
LICHEN, XANTH, MOSS = rgb(188, 192, 174), rgb(206, 164, 62), rgb(84, 100, 48)

# ----------------------------------------------------------------------------------------------
# the engine house
# ----------------------------------------------------------------------------------------------
EH = dict(hx=3.0, hz=4.0, t=0.75, tb=1.1, ye=8.4, peak=11.0)
EH["tn"] = (EH["peak"] - EH["ye"]) / EH["hx"]
# Openings (u0, v0, u1, the arch's springing), u from the wall's left end seen from outside; each a round arch.
# Every wall's are about its middle, so the inside of a wall can wear the same elevation.
EH_FRONT = [(1.8, 0.0, 4.2, 3.3), (2.3, 6.0, 3.7, 7.5)]  # the plug doorway; the beam's opening over it
EH_BACK = [(2.25, 0.0, 3.75, 2.5), (2.5, 4.9, 3.5, 6.2), (2.72, 8.7, 3.28, 9.35)]  # the cylinder doorway, a window, the gable's light
EH_SIDE = [(3.45, 2.2, 4.55, 3.7), (3.5, 5.7, 4.5, 6.9)]
# The side walls' ragged tops: (u, height) along each from its front end (the bob wall's) to its back.
EH_TOP = {1: [(0.0, 8.4), (1.25, 8.4), (1.7, 7.75), (2.6, 7.5), (3.1, 8.0), (4.9, 8.15), (5.4, 8.4), (8.0, 8.4)],  # east (+X)
          -1: [(0.0, 8.4), (2.9, 8.4), (3.2, 8.1), (4.9, 7.95), (5.3, 7.3), (6.1, 6.85), (6.6, 7.5), (7.0, 8.4), (8.0, 8.4)]}  # west
# The stack: round, built into the back corner on the west; rubble to STACK_BRICK, brick above.
STACK = dict(x=-EH["hx"] + 0.15, z=-EH["hz"] - 0.95, n=12, brick=13.4, top=20.0)
STACK_STONE = [(0.0, 1.42), (3.6, 1.24), (13.4, 0.95)]  # (height, radius)
STACK_RING = [(13.4, 0.95), (13.4, 1.03), (13.62, 1.03), (13.74, 0.9)]  # the string course where the brick begins
STACK_SHAFT = [(13.74, 0.9), (19.1, 0.75)]
STACK_LIP = [(19.1, 0.75), (19.26, 0.84), (19.62, 0.84), (19.72, 0.78), (20.0, 0.78)]
STACK_BORE = 0.5
STONE_W, BRICK_W = 1.9, 1.32  # the width of the stack's two strips: a quarter of the way round it, about


def stonework(L, *a, **kw):
    """build_buildings.py's, with nothing undefined below a first course that starts above the layer's foot."""
    with np.errstate(divide="ignore", invalid="ignore"):
        (col, hgt, rough), stone = bb.stonework(L, *a, **kw)
    return (np.nan_to_num(col), np.nan_to_num(hgt), rough), np.nan_to_num(stone)


def arch_top(o):
    return o[3] + (o[2] - o[0]) / 2


def rubble(L, rh=0.22, sw=0.42, quoins=None, top=None):
    """Killas rubble, roughly coursed, in old lime mortar; `quoins`: the wall's width, for granite corners."""
    one = np.ones_like(L.hgt)
    st, sm = stonework(L, rh, sw, KILLAS, LIME * 0.9, joint=0.02, r=0.05, bulge=0.022, jh=0.5, jw=0.6, wob=0.022, tone=0.14)
    L.mat(one, st)
    L.ao = 0.55 + 0.45 * sm
    L.tint(smoothstep(0.3, 1.2, L.noise(0.9, beta=2.0)) * sm, rgb(150, 112, 78), 0.3)  # the iron in the killas
    if quoins:
        k = np.floor(L.Y / 0.42)
        f = L.Y / 0.42 - k
        ql = np.where(k % 2 == 0, 0.72, 0.4)
        qm = np.maximum(smoothstep(0.012, -0.012, L.X - ql), smoothstep(0.012, -0.012, quoins - ql - L.X))
        if top is not None:
            qm = qm * (L.Y < top)
        qc = palette(GRANITE, (np.sin(k * 12.9898) * 0.5 + 0.5)) * (1 + 0.05 * L.noise(0.2) + 0.05 * L.noise(0.012, beta=0.7))[..., None]
        L.put(qm, qc, 0.03 + 0.003 * L.noise(0.04, beta=1.2), 0.82, 1.0)
        L.shade(qm * (1 - smoothstep(0.0, 0.03, np.minimum(f, 1 - f) * 0.42)), 0.45)
        L.shade(np.clip(blur(qm, 1.2) - qm, 0, 1) * 2, 0.35)
    return sm


def arch_paint(L, o, dark=True):
    """A round-headed opening: two rings of brick round its head, granite blocks down its jambs, the dark inside."""
    u0, v0, u1, vs = o
    uc, r = (u0 + u1) / 2, (u1 - u0) / 2
    dx, dy = L.X - uc, L.Y - vs
    d = np.hypot(dx, dy)
    th = np.arctan2(dy, dx)
    head = (L.Y >= vs)
    ring = smoothstep(-0.012, 0.012, d - r) * smoothstep(0.012, -0.012, d - r - 0.36) * head
    rc = np.floor((d - r) / 0.18).clip(0, 1)
    arc = th * (r + 0.09 + 0.18 * rc) / 0.085 + rc * 0.5
    kb = np.floor(arc)
    fb = arc - kb
    bc = palette(BRICK, (np.sin(kb * 12.9898 + rc * 78.233) * 43758.5453) % 1.0) * (1 + 0.06 * L.noise(0.1) + 0.05 * L.noise(0.012, beta=0.7))[..., None]
    joint = np.maximum(1 - smoothstep(0.06, 0.2, np.minimum(fb, 1 - fb)), 1 - smoothstep(0.008, 0.024, np.abs((d - r) - 0.18)))
    L.put(ring, mix(bc, LIME * 0.85, joint), 0.02 * (1 - joint), 0.85, 0.75 + 0.25 * (1 - joint))
    L.shade(np.clip(blur(ring, 1.2) - ring, 0, 1) * 2, 0.3)
    # jambs: granite, long and short
    k = np.floor((L.Y - v0) / 0.4)
    jl = np.where(k % 2 == 0, 0.42, 0.26)
    jm = np.maximum(L.rect(u0 - 1, v0 - 0.01, u0, vs, 0.8) * (L.X > u0 - jl), L.rect(u1, v0 - 0.01, u1 + 1, vs, 0.8) * (L.X < u1 + jl))
    f = (L.Y - v0) / 0.4 - k
    jc = palette(GRANITE, (np.sin(k * 7.31 + u0) * 0.5 + 0.5)) * (1 + 0.05 * L.noise(0.2) + 0.05 * L.noise(0.012, beta=0.7))[..., None]
    L.put(jm, jc, 0.028, 0.82, 1.0)
    L.shade(jm * (1 - smoothstep(0.0, 0.03, np.minimum(f, 1 - f) * 0.4)), 0.45)
    if v0 > 0.05:  # a granite sill, and its drip down the wall
        sill = L.rect(u0 - 0.18, v0 - 0.2, u1 + 0.18, v0, 0.8)
        L.put(sill, GRANITE[0] * (1 + 0.05 * L.noise(0.2))[..., None], 0.03, 0.82, 1.0)
        run = L.rect(u0 - 0.1, v0 - 2.2, u1 + 0.1, v0 - 0.2, 3.0) * smoothstep(-0.2, 0.9, streaks(L, 0.08, 1.4)) * smoothstep(v0 - 2.3, v0 - 0.2, L.Y)
        L.tint(run, rgb(70, 66, 58), 0.45)
    if dark:  # (the geometry cuts it out; this is what the far side of the wall's own picture shows through mips)
        inside = np.where(head, smoothstep(0.012, -0.012, d - r), L.rect(u0, v0, u1, vs + 0.02, 0.8))
        L.put(inside, rgb(52, 46, 40), -0.01, 0.9, 0.5)


def weather(L, top):
    """What a century and a half of Atlantic weather does: rain's dark runs from the wall's head, lichen, green at the foot."""
    L.col = L.col * (1 + 0.09 * L.noise(2.2) + 0.05 * streaks(L, 0.1, 2.5))[..., None]
    L.tint(smoothstep(0.3, 1.3, L.noise(1.8, beta=2.2)), rgb(88, 82, 74), 0.32)
    head = smoothstep(1.6, 0.0, top - L.Y) * smoothstep(-0.6, 0.9, streaks(L, 0.12, 2.0))
    L.tint(head, rgb(62, 58, 52), 0.42)
    L.tint(smoothstep(1.0, 1.9, L.noise(0.22, beta=1.4)), LICHEN, 0.5)
    L.tint(smoothstep(1.45, 2.1, L.noise(0.12, beta=1.2)) * smoothstep(0.3, 0.9, L.Y / np.maximum(top, 1e-3)), XANTH, 0.6)
    L.tint(smoothstep(0.9, 1.8, L.noise(0.5, beta=1.6) + 0.8 * smoothstep(top - 1.2, top, L.Y)), MOSS, 0.3)
    foot(L, rgb(78, 70, 52), 0.9, 0.5, rgb(70, 88, 44))


def sockets(L, pts, w=0.34, h=0.3):
    """The holes the floor beams sat in."""
    for x, y in pts:
        m = L.rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2, 0.8)
        L.put(m, rgb(38, 34, 30), -0.03, 0.9, 0.35)
        L.shade(np.clip(blur(m, 1.5) - m, 0, 1) * 2, 0.3)


def eh_paint(atl, ppm=42):
    c = EH
    W, D, ye, peak = 2 * c["hx"], 2 * c["hz"], c["ye"], c["peak"]
    roof = lambda L: ye + (c["hx"] - np.abs(L.X - c["hx"])) * c["tn"]  # noqa: E731
    L = Layer(W, peak + 0.04, ppm, 701)
    rubble(L, quoins=W, top=ye)
    for o in EH_FRONT:
        arch_paint(L, o)
    sockets(L, [(0.9, 5.2), (5.1, 5.2)])
    weather(L, roof(L))
    atl.add("front", L)
    L = Layer(W, peak + 0.04, ppm, 702)
    rubble(L, quoins=W, top=ye)
    for o in EH_BACK:
        arch_paint(L, o)
    render = smoothstep(0.5, 1.3, L.noise(1.6, beta=2.4) + 0.6 * smoothstep(5.0, 2.0, L.Y) - 0.5) * (L.Y < 5.5)  # what is left of the lime render
    L.put(render * 0.8, rgb(176, 168, 150) * (1 + 0.06 * L.noise(0.3))[..., None], 0.03, 0.9)
    weather(L, roof(L))
    atl.add("back", L)
    L = Layer(D, ye + 0.04, ppm, 703)
    rubble(L, quoins=D)
    for o in EH_SIDE:
        arch_paint(L, o)
    sockets(L, [(1.6, 4.75), (2.6, 4.75), (5.4, 4.75), (6.4, 4.75), (2.1, 1.3), (5.9, 1.3)])
    weather(L, ye)
    atl.add("side", L)
    # The stack: a quarter of the way round it, laid mirrored round and round (so it has no seam).
    L = Layer(STONE_W, STACK["brick"] + 0.04, 54, 704)
    rubble(L, 0.2, 0.38)
    L.col = L.col * (1 + 0.08 * L.noise(2.0) + 0.06 * streaks(L, 0.1, 3.0))[..., None]
    L.tint(smoothstep(0.8, 1.8, L.noise(0.25, beta=1.4)), LICHEN, 0.45)
    L.tint(smoothstep(0.4, 1.4, L.noise(1.5, beta=2.0)), rgb(86, 80, 72), 0.3)
    foot(L, rgb(78, 70, 52), 1.0, 0.5, rgb(70, 88, 44))
    atl.add("stack", L)
    L = Layer(BRICK_W, STACK["top"] - STACK["brick"] + 0.04, 60, 705)
    bk, bm = stonework(L, 0.078, 0.23, BRICK, LIME * 0.9, joint=0.012, r=0.005, bulge=0.005, jh=0.0, jw=0.04, wob=0.003, tone=0.14)
    L.mat(np.ones_like(L.hgt), bk)
    L.ao = 0.7 + 0.3 * bm
    L.col = L.col * (1 + 0.07 * L.noise(1.5) + 0.05 * streaks(L, 0.08, 2.0))[..., None]
    L.tint(smoothstep(L.hm - 2.2, L.hm, L.Y + 0.3 * L.noise(0.5)), rgb(44, 40, 38), 0.6)  # soot at its mouth
    L.tint(smoothstep(0.7, 1.5, L.noise(0.6, beta=2.0)), rgb(196, 190, 170), 0.3)  # salts
    L.tint(smoothstep(1.2, 2.0, L.noise(0.2, beta=1.3)), LICHEN, 0.4)
    atl.add("brick", L)
    L = Layer(3.0, 2.0, 48, 706)  # rubble seen in the wall's thickness: reveals, the walls' broken tops
    sm = rubble(L, 0.2, 0.34)
    L.tint(smoothstep(0.2, 1.2, L.noise(0.4, beta=1.6)), MOSS, 0.35)
    L.tint(smoothstep(0.6, 1.6, L.noise(0.3, beta=1.6)), rgb(70, 64, 56), 0.4)
    atl.add("core", L)
    L = Layer(0.6, 0.6, 30, 707)  # the stack's bore
    L.put(np.ones_like(L.hgt), rgb(26, 23, 21) * (1 + 0.2 * L.noise(0.2))[..., None], 0.0, 0.95, 0.5)
    atl.add("soot", L)


def arch_pts(o, n=4):
    """The arch's curve from its left springing over to its right: [(u, v)]."""
    uc, r = (o[0] + o[2]) / 2, (o[2] - o[0]) / 2
    return [(uc - r * math.cos(math.pi * k / (2 * n)), o[3] + r * math.sin(math.pi * k / (2 * n))) for k in range(2 * n + 1)]


def wall_face(w, strips, opens):
    """A wall's face: `strips` are convex pieces [(u, v)] of it; the openings are cut out, round heads and all."""
    rects = [(o[0], o[1], o[2], arch_top(o)) for o in opens]
    for poly in strips:
        w.fill(poly, rects)
    for o in opens:
        pts = arch_pts(o)
        top, n = arch_top(o), len(pts) // 2
        for corner, arc in (((o[0], top), pts[:n + 1]), ((o[2], top), pts[n:])):
            for a, b in zip(arc, arc[1:]):
                w.face([(corner[0], corner[1], 0.0), (a[0], a[1], 0.0), (b[0], b[1], 0.0)])


def strips_of(profile, u0=None, u1=None):
    """A wall under a ragged top (u, height) as convex pieces, between u0 and u1."""
    u0 = profile[0][0] if u0 is None else u0
    u1 = profile[-1][0] if u1 is None else u1
    h = lambda u: float(np.interp(u, [p[0] for p in profile], [p[1] for p in profile]))  # noqa: E731
    us = [u0] + [p[0] for p in profile if u0 + 1e-6 < p[0] < u1 - 1e-6] + [u1]
    return [[(a, 0.0), (b, 0.0), (b, h(b)), (a, h(a))] for a, b in zip(us, us[1:])], h


def through(m, wo, wi, o, to_inner, core, brick):
    """An opening's reveals through the wall's thickness: `wo` the outside face's Wall, `wi` the inside's, to_inner(u)
    the inside's u of the outside's."""
    u0, v0, u1, vs = o
    ctr = (wo.P((u0 + u1) / 2, (v0 + arch_top(o)) / 2) + wi.P(to_inner((u0 + u1) / 2), (v0 + arch_top(o)) / 2)) / 2

    def band(reg, a, b):
        pa, pb, qa, qb = wo.P(*a), wo.P(*b), wi.P(to_inner(a[0]), a[1]), wi.P(to_inner(b[0]), b[1])
        m.quad(reg, pa, pb, qb, qa, ctr - (pa + pb + qa + qb) / 4)
    band(core, (u0, v0), (u0, vs))
    band(core, (u1, v0), (u1, vs))
    if v0 > 0.05:
        band(core, (u0, v0), (u1, v0))
    pts = arch_pts(o)
    for a, b in zip(pts, pts[1:]):
        band(brick, a, b)


def lathe(m, reg, cx, cz, prof, n, wraps=4, v0=0.0, out=1):
    """A round stack about the upright through (cx, cz): `prof` is [(height, radius)] from the bottom up. The strip
    `reg` goes round it `wraps` times, there and back (mirrored, so its ends never show); its v is the height less v0."""
    for (ya, ra), (yb, rb) in zip(prof, prof[1:]):
        slope = math.atan2(ra - rb, max(yb - ya, 1e-9)) if abs(yb - ya) > 1e-9 else (math.pi / 2 if ra > rb else -math.pi / 2)
        for j in range(n):
            a0, a1 = 2 * math.pi * j / n, 2 * math.pi * (j + 1) / n
            ph0, ph1 = j / n * wraps, (j + 1) / n * wraps
            k = math.floor(ph0 + 1e-9)
            f0, f1 = ph0 - k, ph1 - k
            if k % 2:
                f0, f1 = 1 - f0, 1 - f1
            pts, uv, nr = [], [], []
            for (ang, f), (y, r) in (((a0, f0), (ya, ra)), ((a1, f1), (ya, ra)), ((a1, f1), (yb, rb)), ((a0, f0), (yb, rb))):
                d = V(math.cos(ang), 0, math.sin(ang))
                pts.append(V(cx, y, cz) + d * r)
                # (a level ledge takes a sliver of the strip at its height)
                uv.append(reg.uv(f * reg.wm, y - v0 + (0.0 if abs(yb - ya) > 1e-9 else 0.03 * (r - min(ra, rb)) / max(abs(ra - rb), 1e-9))))
                nr.append(unit(d * math.cos(slope) * out + V(0, 1, 0) * math.sin(slope)))
            mid = V(math.cos((a0 + a1) / 2), 0, math.sin((a0 + a1) / 2))
            m.poly(pts, uv, mid * math.cos(slope) * out + V(0, math.sin(slope) + 1e-6, 0), nr)


def tufts(m, reg, a, b, h, rng, lean=0.0, n=None):
    """Grass standing along the line a..b: an upright cut-out card (and its far side)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    ln = np.linalg.norm(b - a)
    u0 = rng.uniform(0, max(0.0, reg.wm - ln))
    top = V(0, h, 0) + (np.asarray(lean, float) if np.ndim(lean) else V(0, 0, 0))
    up = [unit(V(0, 1, 0) + (n if n is not None else V(0, 0, 0)))] * 4
    uv = [reg.uv(u0, 0), reg.uv(u0 + min(ln, reg.wm), 0), reg.uv(u0 + min(ln, reg.wm), reg.hm), reg.uv(u0, reg.hm)]
    pts = [a, b, b + top, a + top]
    idx = [m.vert(p) for p in pts]
    m.tri((idx[0], idx[1], idx[2]), (uv[0], uv[1], uv[2]), (up[0], up[1], up[2]))
    m.tri((idx[0], idx[2], idx[3]), (uv[0], uv[2], uv[3]), (up[0], up[2], up[3]))


def eh_build(R):
    c = EH
    m = Mesh(71)
    hx, hz, t, tb, ye, peak, tn = c["hx"], c["hz"], c["t"], c["tb"], c["ye"], c["peak"], c["tn"]
    W, D, xi = 2 * hx, 2 * hz, hx - t
    zi_f, zi_b = hz - tb, -hz + t  # the inside faces of the bob wall and the back wall
    core, brick = R["core"], R["brick"]
    # The gable walls, outside and in.
    for reg, opens, zo, zi, sg in ((R["front"], EH_FRONT, hz, zi_f, 1), (R["back"], EH_BACK, -hz, zi_b, -1)):
        wo = Wall(m, reg, (-hx * sg, 0, zo), (sg, 0, 0), (0, 0, sg))
        wall_face(wo, [[(0, 0), (W, 0), (W, ye), (W / 2, peak), (0, ye)]], opens)
        wi = Wall(m, reg, (xi * sg, 0, zi), (-sg, 0, 0), (0, 0, -sg), uoff=t)
        yi = ye + t * tn
        wall_face(wi, [[(0, 0), (2 * xi, 0), (2 * xi, yi), (xi, peak), (0, yi)]], [(o[0] - t, o[1], o[2] - t, o[3]) for o in opens])
        for o in opens:
            through(m, wo, wi, o, lambda u: W - u - t, core, brick)
        for s in (-1, 1):  # the gable's broken edge, and the corner's back above the side wall
            m.quad(core, (0, peak, zo), (s * hx, ye, zo), (s * hx, ye, zi), (0, peak, zi), (s * tn, 1, 0), rnd=True)
            m.poly([(s * xi, ye, zi), (s * hx, ye, zi), (s * xi, yi, zi)], [reg.uv(hx + s * sg * xi, ye), reg.uv(hx + s * sg * hx, ye), reg.uv(hx + s * sg * xi, yi)], (0, 0, -sg))
    # The side walls under their ragged tops, outside and in; their broken tops.
    side = R["side"]
    rng = np.random.default_rng(72)
    for s in (1, -1):
        prof = EH_TOP[s]
        wo = Wall(m, side, (s * hx, 0, hz), (0, 0, -1), (s, 0, 0))
        strips, h = strips_of(prof)
        wall_face(wo, strips, EH_SIDE)
        # inside: u' from the back wall's inside face forwards; the outside's u of it is D - t - u'
        Li = D - t - tb
        iprof = [(D - t - u, v) for u, v in prof[::-1]]
        istrips, _ = strips_of(iprof, 0.0, Li)
        wi = Wall(m, side, (s * xi, 0, zi_b), (0, 0, 1), (-s, 0, 0), uoff=t)
        wall_face(wi, istrips, [(D - t - o[2], o[1], D - t - o[0], o[3]) for o in EH_SIDE])
        for o in EH_SIDE:
            through(m, wo, wi, o, lambda u: D - t - u, core, brick)
        us = [tb] + [p[0] for p in prof if tb + 1e-6 < p[0] < D - t - 1e-6] + [D - t]
        for a, b in zip(us, us[1:]):
            pa, pb = V(s * hx, h(a), hz - a), V(s * hx, h(b), hz - b)
            qa, qb = V(s * xi, h(a), hz - a), V(s * xi, h(b), hz - b)
            m.quad(core, pa, pb, qb, qa, (0, 1, 0), rnd=True)
            if abs(h(a) - h(b)) < 0.3 and b - a > 0.6:  # grass along the level stretches of the wall's head
                mid = s * (hx + xi) / 2
                tufts(m, R["tuft"], (mid + rng.uniform(-0.15, 0.15), h(a) - 0.02, hz - a - 0.05), (mid + rng.uniform(-0.15, 0.15), h(b) - 0.02, hz - b + 0.05), R["tuft"].hm * 1.3, rng)
    # The stack.
    st = STACK
    lathe(m, R["stack"], st["x"], st["z"], STACK_STONE, st["n"])
    for prof in (STACK_RING, STACK_SHAFT, STACK_LIP):
        lathe(m, brick, st["x"], st["z"], prof, st["n"], v0=st["brick"])
    top, r1 = st["top"], STACK_LIP[-1][1]
    lathe(m, brick, st["x"], st["z"], [(top, r1), (top, STACK_BORE)], st["n"], v0=st["brick"])
    lathe(m, R["soot"], st["x"], st["z"], [(top, STACK_BORE), (top - 1.6, STACK_BORE)], st["n"], wraps=st["n"], v0=top - 1.6, out=-1)
    ring = [V(st["x"] + STACK_BORE * math.cos(2 * math.pi * j / st["n"]), top - 1.6, st["z"] + STACK_BORE * math.sin(2 * math.pi * j / st["n"])) for j in range(st["n"])]
    m.poly(ring, [R["soot"].uv(0.3 + 0.25 * math.cos(2 * math.pi * j / st["n"]), 0.3 + 0.25 * math.sin(2 * math.pi * j / st["n"])) for j in range(st["n"])], (0, 1, 0))
    return m


def eh_far(f):
    c, st = EH, STACK
    hx, hz, ye, peak = c["hx"], c["hz"], c["ye"], c["peak"]
    stone = f.group("killas", f.colour((-hx - 0.05, 0, -hz - 0.05), (hx + 0.05, 12, hz + 0.05)))
    f.box(stone, (-hx, 0, -hz), (hx, ye - 0.3, hz), "-y+y")
    for z, sg in ((hz, 1), (-hz, -1)):
        f.poly(stone, [(-hx, ye - 0.3, z), (hx, ye - 0.3, z), (0, peak, z)], (0, 0, sg))
    f.poly(f.group("inside", f.colour((-hx - 0.05, 0, -hz - 0.05), (hx + 0.05, 12, hz + 0.05)) * 0.45), [(-hx, ye - 0.3, -hz), (hx, ye - 0.3, -hz), (hx, ye - 0.3, hz), (-hx, ye - 0.3, hz)], (0, 1, 0))
    n = 6
    for key, y0, r0, y1, r1 in (("stack", 0.0, STACK_STONE[0][1] * 0.95, st["brick"], STACK_STONE[-1][1]), ("brick", st["brick"], STACK_STONE[-1][1], st["top"], STACK_LIP[-1][1])):
        g = f.group(key, f.colour((st["x"] - 2, y0 + 0.5, st["z"] - 2), (st["x"] + 2, y1 - 0.2, -hz - 0.2), (-0.5, 0.5)))
        for j in range(n):
            a0, a1 = 2 * math.pi * j / n, 2 * math.pi * (j + 1) / n
            p = lambda a, y, r: V(st["x"] + r * math.cos(a), y, st["z"] + r * math.sin(a))  # noqa: E731
            f.poly(g, [p(a0, y0, r0), p(a1, y0, r0), p(a1, y1, r1), p(a0, y1, r1)], V(math.cos((a0 + a1) / 2), 0, math.sin((a0 + a1) / 2)))


# ----------------------------------------------------------------------------------------------
# the Cornish hedge
# ----------------------------------------------------------------------------------------------
HG = dict(len=4.0, half=2.0)
# Its cross-section, one side: (z out from the middle, height): the foot, the face's hollow, the face's head (where
# the turf begins), the turf's shoulder, the crown.
HG_PROF = [(0.70, 0.0), (0.565, 0.44), (0.47, 0.90), (0.30, 0.985), (0.0, 1.02)]
HG_FACE = math.hypot(0.135, 0.44) + math.hypot(0.095, 0.46)  # the face's height up its slope
HG_TURF = math.hypot(0.17, 0.085) + math.hypot(0.30, 0.035)


def grass_cols(L, t):
    g = mix(mix(rgb(44, 66, 28), rgb(78, 110, 42), np.clip(t * 2, 0, 1)), rgb(132, 146, 74), np.clip(t * 2 - 1, 0, 1))
    return g


def blades(L, n, y0, y1, ln, sway, down, width=0.006, cols=None, seed=0):
    """Grass blades as a cut-out: feet between y0 and y1 (metres), each `ln` long, arching (hanging, if `down`).
    Returns nothing; paints colour, height and alpha."""
    rng = np.random.default_rng(seed)
    for layer in range(3):
        segs = []
        for _ in range(n // 3):
            x, y = rng.uniform(-0.05, L.wm + 0.05), rng.uniform(y0, y1)
            a = rng.normal(0, sway)
            l = rng.uniform(*ln)
            bend = rng.normal(0, 0.9)
            p = np.array([x, y])
            k = 5
            for i in range(k):
                d = np.array([math.sin(a), -math.cos(a) if down else math.cos(a)])
                q = p + d * l / k
                segs.append((tuple(p), tuple(q)))
                p = q
                a += bend / k
        mk = L.lines(segs, width, 0.35)
        t = np.clip(0.2 + 0.3 * layer + 0.25 * L.noise(0.15, beta=1.2), 0, 1)
        col = grass_cols(L, t) if cols is None else mix(cols[0], cols[1], t)
        if layer == 1:
            col = mix(col, rgb(168, 150, 96), smoothstep(0.6, 1.4, L.noise(0.3, beta=1.5)) * 0.7)  # last year's straw among it
        L.put(np.clip(mk * 1.5, 0, 1), col, 0.004 + 0.004 * layer, 0.7)
        L.a = np.maximum(L.a, np.clip(mk * 1.7, 0, 1))


def turf(L, seed):
    """Rough cliff-top turf looked down on: tussocky, a little straw in it."""
    n1, n2, n3 = L.noise(0.35, beta=1.8), L.noise(0.06, beta=1.2), L.noise(0.012, 0.03, 0.8)
    t = np.clip(0.45 + 0.22 * n1 + 0.16 * n2 + 0.12 * n3, 0, 1)
    L.put(np.ones_like(L.hgt), grass_cols(L, t), 0.02 * n2 + 0.006 * n3, 0.8)
    L.tint(smoothstep(0.7, 1.6, L.noise(0.2, beta=1.5)), rgb(160, 146, 92), 0.45)
    L.ao = np.clip(0.75 + 0.2 * n2, 0, 1)
    a = L.a.copy()
    blades(L, 900, 0.0, L.hm, (0.05, 0.12), 1.4, False, 0.007, seed=seed)
    L.a = a


def hedge_paint(atl, ppm=168):
    ln = HG["len"]
    # A face, as it is built: grounders, coursed stone, two courses set on edge under the turf; earth in the joints.
    L = Layer(ln, HG_FACE + 0.02, ppm, 801)
    cols = KILLAS[:5] + GRANITE
    low, lm = stonework(L, 0.3, 0.52, GRANITE + KILLAS[:2], EARTH, joint=0.022, r=0.07, bulge=0.035, jh=0.12, jw=0.5, wob=0.02, tone=0.12)
    mid, mm = stonework(L, 0.13, 0.27, cols, EARTH, joint=0.016, r=0.035, bulge=0.022, jh=0.35, jw=0.6, wob=0.014, tone=0.14, y0=0.3)
    edge, em = stonework(L, 0.17, 0.075, KILLAS, EARTH, joint=0.011, r=0.012, bulge=0.016, jh=0.1, jw=0.5, wob=0.006, tone=0.16, y0=0.3 + 0.13 * 3)
    y1 = 0.3 + 0.13 * 3
    b1 = (L.Y > 0.3 + 0.012 * L.noise(0.3)).astype(np.float32)
    b2 = (L.Y > y1).astype(np.float32)
    L.mat(np.ones_like(L.hgt), low)
    L.mat(b1, mid)
    L.mat(b2, edge)
    sm = lm * (1 - b1) + mm * b1 * (1 - b2) + em * b2
    L.ao = 0.5 + 0.5 * sm
    L.col = L.col * (1 + 0.08 * L.noise(1.2) + 0.04 * streaks(L, 0.06, 0.8))[..., None]
    L.tint((1 - sm) * smoothstep(-0.3, 0.8, L.noise(0.3, beta=1.5)), rgb(64, 84, 40), 0.75)  # moss and grass in the joints
    L.tint(smoothstep(1.0, 1.9, L.noise(0.14, beta=1.3)) * sm, LICHEN, 0.5)
    L.tint(smoothstep(1.4, 2.0, L.noise(0.07, beta=1.1)) * sm, XANTH, 0.6)
    L.tint(smoothstep(0.5, 1.5, L.noise(0.6, beta=2.0) + 0.5 * smoothstep(0.5, 0.0, L.Y)), MOSS, 0.4)
    L.shade(smoothstep(0.16, 0.0, L.hm - L.Y), 0.5, 0.5)  # under the turf's overhang
    foot(L, rgb(70, 62, 44), 0.22, 0.5, rgb(66, 92, 40))
    # pennywort in the joints, and a fern or two's worth of green
    rng = L.rng
    pts = [(rng.uniform(0, ln), rng.uniform(0.08, HG_FACE - 0.1), rng.uniform(0.011, 0.02)) for _ in range(150)]
    pw = L.discs(pts, 1.0) * smoothstep(0.2, 1.0, L.noise(0.5, beta=1.6) + 0.5)
    L.put(pw, mix(rgb(70, 112, 44), rgb(112, 150, 62), np.clip(0.5 + 0.5 * L.noise(0.03, beta=0.8), 0, 1)), 0.03, 0.45)
    atl.add("face", L)
    L = Layer(ln, HG_TURF + 0.02, ppm, 802)
    turf(L, 812)
    atl.add("turf", L)
    # The grass that hangs over the face's head: its roots in the turf at the strip's top.
    L = Layer(ln, 0.34, ppm, 803)
    L.a[:] = 0
    L.col[:] = rgb(70, 100, 40)
    blades(L, 1500, 0.24, 0.345, (0.1, 0.3), 0.5, True, 0.007, seed=813)
    thatch = smoothstep(0.26, 0.31, L.Y + 0.02 * L.noise(0.08, beta=1.2))
    L.a = np.maximum(L.a, thatch)
    L.col = mix(L.col, grass_cols(L, np.clip(0.4 + 0.25 * L.noise(0.05, beta=1.0), 0, 1)), thatch * 0.5)
    atl.add("fringe", L)
    # Tufts standing along the top (and on the engine house's wall heads): blades and a few seed heads.
    L = Layer(2.6, 0.26, ppm, 804)
    L.a[:] = 0
    L.col[:] = rgb(78, 108, 44)
    blades(L, 800, -0.01, 0.02, (0.08, 0.22), 0.45, False, 0.007, seed=814)
    blades(L, 110, -0.01, 0.01, (0.18, 0.25), 0.25, False, 0.005, cols=(rgb(150, 132, 84), rgb(196, 180, 128)), seed=815)
    atl.add("tuft", L)
    # An end: the hedge's own stone, turned across it.
    L = Layer(1.44, 1.04, 120, 805)
    low, lm = stonework(L, 0.3, 0.5, GRANITE + KILLAS[:2], EARTH, joint=0.022, r=0.07, bulge=0.035, jh=0.12, jw=0.5, wob=0.02, tone=0.12)
    mid, mm = stonework(L, 0.14, 0.27, cols, EARTH, joint=0.016, r=0.035, bulge=0.022, jh=0.35, jw=0.6, wob=0.014, tone=0.14, y0=0.3)
    b1 = (L.Y > 0.3).astype(np.float32)
    L.mat(np.ones_like(L.hgt), low)
    L.mat(b1, mid)
    sm = lm * (1 - b1) + mm * b1
    L.ao = 0.5 + 0.5 * sm
    L.tint((1 - sm) * smoothstep(-0.3, 0.8, L.noise(0.3, beta=1.5)), rgb(64, 84, 40), 0.75)
    L.tint(smoothstep(0.8, 1.7, L.noise(0.14, beta=1.3)) * sm, LICHEN, 0.6)
    top = smoothstep(0.9, 0.96, L.Y + 0.02 * L.noise(0.1))
    L.put(top, grass_cols(L, np.clip(0.45 + 0.3 * L.noise(0.05, beta=1.0), 0, 1)), 0.03, 0.8)
    foot(L, rgb(70, 62, 44), 0.22, 0.5, rgb(66, 92, 40))
    atl.add("end", L)


def hedge_build(R):
    m = Mesh(81)
    rng = np.random.default_rng(82)
    face, tf, fr, tuft, end = R["face"], R["turf"], R["fringe"], R["tuft"], R["end"]
    xs = [-2.0, -1.0, 0.0, 1.0, 2.0]
    # Each station's section; the ends hold the pattern (so sections meet), the ones between wander a little.
    secs = []
    for i, x in enumerate(xs):
        inner = 0 < i < len(xs) - 1
        sec = {}
        for s in (1, -1):
            d = [rng.normal(0, 0.022) if inner else 0.0 for _ in range(4)]
            sec[s] = [V(x, y + (d[3] if j >= 2 else 0.0) * (1.0 if j > 2 else 0.6), s * (z + (d[min(j, 2)] if j < 3 else d[2] * 0.6)))
                      for j, (z, y) in enumerate(HG_PROF)]
        sec[1][4] = sec[-1][4] = (sec[1][4] + sec[-1][4]) / 2
        secs.append(sec)
    fv = [0.0, math.hypot(0.135, 0.44), HG_FACE]
    tv = [0.0, math.hypot(0.17, 0.085), HG_TURF]
    for s in (1, -1):
        out = V(0, 0, s)
        nf = [unit(V(0, 0.2, s)), unit(V(0, 0.25, s)), unit(V(0, 0.3, s))]  # the face's (smooth up it)
        nt = [unit(V(0, 1, s * 0.75)), unit(V(0, 1, s * 0.3)), V(0, 1, 0)]  # the turf's
        for (xa, a), (xb, b) in zip(zip(xs, secs), zip(xs[1:], secs[1:])):
            ua, ub = (xa + 2.0, xb + 2.0) if s > 0 else (2.0 - xa, 2.0 - xb)
            for j in range(2):  # the face
                m.poly([a[s][j], b[s][j], b[s][j + 1], a[s][j + 1]], [face.uv(ua, fv[j]), face.uv(ub, fv[j]), face.uv(ub, fv[j + 1]), face.uv(ua, fv[j + 1])], out,
                       [nf[j], nf[j], nf[j + 1], nf[j + 1]])
            for j in range(2):  # the turf
                m.poly([a[s][j + 2], b[s][j + 2], b[s][j + 3], a[s][j + 3]], [tf.uv(ua, tv[j]), tf.uv(ub, tv[j]), tf.uv(ub, tv[j + 1]), tf.uv(ua, tv[j + 1])], V(0, 1, s * 0.3),
                       [nt[j], nt[j], nt[j + 1], nt[j + 1]])
            # The fringe: rooted in the turf just inside the face's head, hanging out over it.
            ra, rb = a[s][2] + V(0, 0.05, -s * 0.01), b[s][2] + V(0, 0.05, -s * 0.01)
            ha, hb = a[s][2] + V(0, -0.25, s * 0.11), b[s][2] + V(0, -0.25, s * 0.11)
            nn = [unit(V(0, 0.9, s * 0.6))] * 4
            m.poly([ha, hb, rb, ra], [fr.uv(ua, 0.0), fr.uv(ub, 0.0), fr.uv(ub, fr.hm), fr.uv(ua, fr.hm)], out, nn)
    # Tufts along the top: a zigzag of upright cards, within the section's length.
    zz = [(-2.0, 0.12), (-1.0, -0.14), (0.0, 0.13), (1.0, -0.1), (2.0, 0.12)]
    for (xa, za), (xb, zb) in zip(zz, zz[1:]):
        tufts(m, tuft, (xa, 0.985, za), (xb, 0.985, zb), 0.25, rng)
    zz = [(-2.0, -0.3), (-0.6, -0.16), (0.7, 0.3), (2.0, 0.26)]
    for (xa, za), (xb, zb) in zip(zz, zz[1:]):
        tufts(m, tuft, (xa, 0.955, za), (xb, 0.955, zb), 0.2, rng)
    # The ends.
    for x, sg in ((-2.0, -1), (2.0, 1)):
        pts = [(z, y) for z, y in HG_PROF[:4]] + [(0.0, HG_PROF[4][1])] + [(-z, y) for z, y in HG_PROF[3::-1]]
        c = (0.0, 0.4)  # (the faces are hollow: a fan about the middle)
        for (za, ya), (zb, yb) in zip(pts, pts[1:] + pts[:1]):
            m.poly([V(x, c[1], c[0]), V(x, ya, za), V(x, yb, zb)], [end.uv(0.72 + c[0] * sg, c[1]), end.uv(0.72 + za * sg, ya), end.uv(0.72 + zb * sg, yb)], (sg, 0, 0))
    return m


def hedge_far(f):
    stone = f.group("stone", f.colour((-9, 0, -9), (9, 0.85, 9), (-0.2, 0.6)))
    grass = f.group("turf", f.colour((-9, 0.9, -9), (9, 9, 9), (0.6, 1.0)))
    p = HG_PROF
    for s in (1, -1):
        f.poly(stone, [(-2, 0, s * p[0][0]), (2, 0, s * p[0][0]), (2, p[2][1], s * p[2][0]), (-2, p[2][1], s * p[2][0])], (0, 0, s))
        f.poly(grass, [(-2, p[2][1], s * p[2][0]), (2, p[2][1], s * p[2][0]), (2, p[4][1] + 0.12, 0), (-2, p[4][1] + 0.12, 0)], (0, 1, s))
    for x, sg in ((-2.0, -1), (2.0, 1)):
        f.poly(stone, [(x, 0, p[0][0]), (x, p[2][1], p[2][0]), (x, p[4][1] + 0.12, 0), (x, p[2][1], -p[2][0]), (x, 0, -p[0][0])], (sg, 0, 0))


# ----------------------------------------------------------------------------------------------
# export, check, previews
# ----------------------------------------------------------------------------------------------
MODELS = {"enginehouse": (eh_build, eh_far), "cornish_hedge": (hedge_build, hedge_far)}
GROUND = (0.12, 0.15, 0.06)  # cliff-top turf


# Where each region lies in the atlas (its top left corner): laid out by hand, the walls along the top, the
# hedge's long strips under them.
PLACE = {"front": (6, 6), "back": (264, 6), "side": (522, 6), "stack": (864, 6), "soot": (973, 6), "core": (522, 367), "face": (6, 476), "end": (684, 476),
         "turf": (6, 647), "fringe": (6, 739), "tuft": (6, 802), "brick": (690, 610)}


def paint():
    atl = Atlas(ATLAS)
    eh_paint(atl)
    hedge_paint(atl)
    return atl


def place(atl):
    used = np.zeros((S, S), bool)
    regs = {}
    for key, L in atl.layers:
        x, y = PLACE[key]
        assert x >= bb.GUT and y >= bb.GUT and x + L.w <= S - bb.GUT and y + L.h <= S - bb.GUT, "%s (%d x %d) is off the atlas at %s" % (key, L.w, L.h, (x, y))
        g = bb.GUT // 2
        assert not used[y - g:y + L.h + g, x - g:x + L.w + g].any(), "%s (%d x %d) at %s lies over another region" % (key, L.w, L.h, (x, y))
        used[y - g:y + L.h + g, x - g:x + L.w + g] = True
        regs[key] = Region(key, x, y, L)
    atl.regs = regs
    return regs


def check():
    bad = []
    for name in MODELS:
        d = open(os.path.join(MODEL_DIR, name + ".glb"), "rb").read()
        n = struct.unpack_from("<I", d, 12)[0]
        j = json.loads(d[20:20 + n])
        b = d[20 + n + 8:]

        def acc(i):
            a = j["accessors"][i]
            bv = j["bufferViews"][a["bufferView"]]
            k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
            ty = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a["componentType"]]
            return np.frombuffer(b, ty, a["count"] * k, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], k)

        def ok(cond, what):
            if not cond:
                bad.append(name + ": " + what)
                print("   FAIL:", what)
        ok(len(j["meshes"]) == 1 and len(j["meshes"][0]["primitives"]) == 1, "one mesh, one primitive")
        ok(len(j["nodes"]) == 1 and not any(k in j["nodes"][0] for k in ("translation", "rotation", "scale", "matrix")), "node transform")
        for k in ("images", "textures", "skins", "animations"):
            ok(not j.get(k), "no " + k)
        pr = j["meshes"][0]["primitives"][0]
        ok(sorted(pr["attributes"]) == ["NORMAL", "POSITION", "TEXCOORD_0"], "attributes")
        pos, nrm, uv = (acc(pr["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
        idx = acc(pr["indices"]).ravel()
        tris = len(idx) // 3
        ok(tris <= BUDGET[name], "triangles %d <= %d" % (tris, BUDGET[name]))
        ok(j["materials"][0]["name"] == "plant:" + ATLAS, "material name")
        bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
        ok(np.abs(bcf[:3] - np.array(bp.atlas_mean_linear(ATLAS))).max() < 2e-3, "baseColorFactor")
        ok(abs(pos[:, 1].min()) < 1e-4, "base at y = 0 (%g)" % pos[:, 1].min())
        ok(uv.min() >= 0 and uv.max() <= 1, "uv range")
        ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
        t = pos[idx.reshape(-1, 3)]
        gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        ok((np.linalg.norm(gn, axis=1) > 1e-10).all(), "no degenerate triangles")
        for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
            p = os.path.join(TEX, ATLAS + suf)
            ok(os.path.exists(p) and Image.open(p).size == (S, S), "texture " + suf)
        print("%-14s tris %4d  verts %4d  min %s  max %s" % (name, tris, len(pos), pos.min(0).round(2).tolist(), pos.max(0).round(2).tolist()))
        # The far twin: a few flat-coloured triangles, the same size.
        d = open(os.path.join(MODEL_DIR, name + "_far.glb"), "rb").read()
        n = struct.unpack_from("<I", d, 12)[0]
        j = json.loads(d[20:20 + n])
        b = d[20 + n + 8:]
        fp = np.concatenate([acc(p["attributes"]["POSITION"]) for p in j["meshes"][0]["primitives"]])
        ok(len(fp) // 3 <= FAR_BUDGET[name] and len(fp) <= tris, "far twin: triangles %d <= %d, a third of the near model's" % (len(fp) // 3, FAR_BUDGET[name]))
        ok(abs(fp[:, 1].min()) < 1e-4, "far twin: base at y = 0")
        ok(np.abs((fp.max(0) - fp.min(0)) / (pos.max(0) - pos.min(0)) - 1).max() < 0.25, "far twin: size %s" % ((fp.max(0) - fp.min(0)) / (pos.max(0) - pos.min(0))).round(2))
        print("%-14s  far %4d tris, %d colours" % ("", len(fp) // 3, len(j["materials"])))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


def load_model(name, x=0.0, y=0.0, rot=0.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.location.x += x
        ob.location.y += y
        ob.rotation_mode = "XYZ"
        ob.rotation_euler.z += rot
        if not name.endswith("_far"):
            for mt in ob.data.materials:
                bb.atlas_material(mt, ATLAS)
    bpy.context.view_layer.update()
    return obs


def render_one(name, suffix="", az=-58, el=7, dist=None, res=(960, 720), target=None, lens=50):
    import bpy
    from mathutils import Vector
    bp.reset_scene()
    if name == "cornish_hedge":  # three sections end to end, as they are laid
        obs = [o for k in (-1, 0, 1) for o in load_model(name, x=4.0 * k)]
        target, dist, el = target or (0, 0, 0.5), dist or 9.0, 14
    else:
        obs = load_model(name)
        res, dist = (720, 960), dist or 44.0
    sc = bb.stage(res, GROUND, samples=24 if os.environ.get("QUICK") else 64)
    pts = [o.matrix_world @ Vector(c) for o in obs for c in o.bound_box]
    hi = max(p[2] for p in pts)
    bb.camera(sc, target or (0, 0, hi * 0.47), az, el, dist, lens)
    sc.render.filepath = os.path.join(PREV, name + suffix + ".png")
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "previews", "check")] or ["textures", "models", "previews", "check"]
    names = [a for a in args if a in MODELS] or list(MODELS)
    os.makedirs(TEX, exist_ok=True)
    os.makedirs(PREV, exist_ok=True)
    atl = paint() if "textures" in steps or "models" in steps else None
    regs = place(atl) if atl else None
    if "textures" in steps:
        atl.write()
    if "models" in steps:
        for name in names:
            build, far = MODELS[name]
            m = build(regs)
            lo = min(v[1] for v in m.verts)
            assert abs(lo) < 1e-6, "%s: lowest point %g" % (name, lo)
            assert len(m.tris) <= BUDGET[name], "%s: %d triangles" % (name, len(m.tris))
            bp.export_model(name, ATLAS, m)
            f = Far(ATLAS, m)
            far(f)
            assert sum(len(t) for _, _, t in f.groups) <= FAR_BUDGET[name], name
            f.write(name)
    if "previews" in steps:
        for name in names:
            render_one(name)
    if "check" in steps and not check():
        sys.exit(1)


if __name__ == "__main__":
    main()
