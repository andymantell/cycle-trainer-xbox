# build_farmprops.py - the farm's, the mill hill's and the fjord's furniture, textured (they were the first game's
# flat-coloured models, game/blender/biomes.py and lands.py; the game sets them down by name, so each keeps its name,
# origin, facing and footprint):
#
#     haybale_0       a round straw bale as the baler dropped it: 1.2 m wide (along Z), 1.33 m across, sagged flat at
#                     the foot, net wrap round it, the straw wound in a spiral on its ends, wisps and stubble about it.
#     haybale_1       three small square bales (1.0 x 0.5 x 0.42 m, two strings of blue twine), two end to end along X
#                     and one thrown on top: what the old one was, and what a hay field carried before the round baler.
#     moulin          a Provencal tower mill (as at Fontvieille): a round rubble tower with a batter, 5.2 m across at
#                     the foot and 6 m to the curb, its lime render worn off in patches; a plank door and a shuttered
#                     window on the side (towards +X), a conical boarded cap, the windshaft's dormer looking to +Z,
#                     a tail pole going down behind (-Z). No sails: they are
#     moulin_sails    four lattice sails on two stocks through the windshaft's head, part of their cloth set (sword
#                     point). Origin at the middle of the hub, the sails in the XY plane, the shaft along +Z pointing
#                     out. The game sets it at HUB in moulin's coordinates, facing +Z, and turns it about Z.
#     borie           a Provencal dry-stone hut: a corbelled beehive of flat limestone courses with two drip ledges,
#                     4.2 m across and 3.25 m high, a low doorway under a slab lintel (towards +Z), dark inside.
#     hives           six Dadant hives in a row along X on two rails over concrete blocks, their entrances to +Z:
#                     faded mixed colours, galvanised lids with a stone on each, none quite square to the next.
#     fishrack        a Lofoten hjell, 5.5 m along X: three A-frames of poles, a ridge pole and two rails a side,
#                     headless split cod hung over them in pairs by the tail.
#     boat_0, boat_1  clinker rowing boats afloat, the bow to +X: 0 a tarred double-ender (a faering's shape), 1 a
#                     painted and faded transom-sterned skiff. Thwarts, the oars shipped, a painter going down from the
#                     stem. The water is at y = WL (0.136: where the game's placement puts the old one's waterline).
#     naust           a Norwegian boathouse, 6.0 x 4.2 m, the ridge along X: grey vertical boards on a stone footing,
#                     a turf roof, the doors in the +X gable standing open with a boat in the dark inside, a slip of
#                     logs going down from them to x = 7.2.
#     windpump        an American farm windpump: a four-legged lattice tower of galvanised angle, 7 m, an 18-blade
#                     wheel facing -X, the vane to +X, the pump rod down the middle to a pump, a pipe across to a
#                     corrugated stock tank (at x = 2.6, z = -1.5).
#     standing_stone_0, _1   lichened slabs of gneiss, 2.5 and 3.3 m, their broad faces to +Z and -Z, leaning a
#                     little, packed with stones at the foot.
#
# One atlas, "farmprops", every surface painted here (nothing from a photograph: the reference photographs in the
# project's leftovers/refs were looked at for how bales, hives, mills and standing stones look and weather, no
# more; the borie, the fish rack, the boats, the boathouse and the windpump are from how the real ones are built).
# Every model has a "_far" twin on the same atlas; the mill and its sails have "_mid" twins too.
# Built with build_buildings.py's kit and build_trailprops.py's helpers, with the same conventions: Y up, metres,
# origin at the base centre on the ground; one mesh / one primitive per .glb with POSITION, NORMAL, TEXCOORD_0,
# material "plant:farmprops", no images embedded; DirectX normal maps; baseColorFactor = the mean linear colour of
# the atlas. Thin things (cloth, fish, blades, cards) are two faces back to back. What stands in the ground runs on
# 0.3 m below y = 0 (the bales a few centimetres; the boats float; the sails have no ground).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_farmprops.py              # textures + models + check
#     python3 -I tools/buildings/build_farmprops.py textures     # only the atlas
#     python3 -I tools/buildings/build_farmprops.py models       # only the .glb files
#     python3 -I tools/buildings/build_farmprops.py check        # verify the written files
#     python3 -I tools/buildings/build_farmprops.py lineup [out.jpg]   # daylight views at eye height, labelled
#     python3 -I tools/buildings/build_farmprops.py moulin ...   # any step, only for those models (or those views)
#
# Output (relative to the repo root):
#     game/assets/models/{haybale_0,haybale_1,moulin,moulin_sails,borie,hives,fishrack,boat_0,boat_1,naust,windpump,
#         standing_stone_0,standing_stone_1}.glb, each with a _far.glb; {moulin,moulin_sails}_mid.glb
#     game/assets/plants/textures/farmprops_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#
# Everything is procedural with fixed seeds, so the build is deterministic.
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
import build_buildings as bb  # noqa: E402
import build_trailprops as tp  # noqa: E402
from build_buildings import Atlas, Layer, Mesh, V, mix  # noqa: E402
from build_plants import blur, rgb, smoothstep, unit  # noqa: E402
from build_trailprops import ONE, UP, band, bar, cap, checks, colonies, font, holed, loft, poly_mask, read_glb, ref_post, ring, softwood, text_mask, tube  # noqa: E402

TEX, MODEL_DIR, S = bp.TEX, bp.MODEL_DIR, bb.S
ATLAS = "farmprops"
FOOT = 0.3
WL = 0.136  # the boats' waterline (the game sets them 0.15 m under the water at a scale of 1.1)
HUB = (0.0, 6.5, 3.0)  # the middle of the sails' hub in the mill's coordinates; the shaft points to +Z

STRAW_D, STRAW_M, STRAW_L = rgb(126, 96, 44), rgb(194, 160, 86), rgb(232, 208, 140)
LIME = [rgb(176, 166, 142), rgb(158, 150, 130), rgb(194, 184, 158), rgb(142, 136, 122), rgb(168, 152, 122), rgb(184, 178, 160)]
RUBBLE = [rgb(172, 156, 126), rgb(154, 142, 118), rgb(190, 176, 146), rgb(136, 126, 108), rgb(166, 146, 112)]
GREYSTONE = [rgb(120, 120, 116), rgb(138, 136, 130), rgb(104, 104, 102), rgb(128, 122, 112), rgb(150, 148, 142)]
GREY_D, GREY_L, SILVER = rgb(62, 58, 52), rgb(128, 122, 112), rgb(150, 148, 140)
GALV, RUST = rgb(150, 154, 156), rgb(128, 72, 38)
ALGAE, SOIL = rgb(74, 92, 46), rgb(52, 44, 34)
LICHEN, LICHEN_Y, LICHEN_W = rgb(168, 174, 150), rgb(190, 150, 52), rgb(208, 208, 196)
HIVE_COLS = [rgb(222, 218, 202), rgb(134, 166, 194), rgb(210, 180, 96), rgb(146, 170, 128), rgb(176, 160, 186), rgb(206, 200, 184)]
HIVE_WEAR = [0.10, 0.22, 0.15, 0.26, 0.12, 0.62]
HIVE = dict(w=0.43, d=0.50, brood=0.31, sup=0.17)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def into(m, t, M=None, pos=(0.0, 0.0, 0.0)):
    """Take another mesh's triangles, turned by the matrix M and moved to pos (its normals turned with it)."""
    M = np.eye(3) if M is None else M
    pos = np.asarray(pos, float)
    base = len(m.verts)
    for p in t.verts:
        m.verts.append(tuple(float(c) for c in M @ np.array(p) + pos))
    for tr, uv, n in zip(t.tris, t.uvs, t.nrm):
        m.tris.append(tuple(i + base for i in tr))
        m.uvs.append(uv)
        m.nrm.append([tuple(float(c) for c in M @ np.array(k)) for k in n])


def drum(m, reg, prof, n, rep=1, at=(0.0, 0.0), phase=0.0, jit=None, skip=(), v0=0.0, vcrease=(), inside=False):
    """The profile [(r, y), ...] turned about the upright through `at` in n sides, smooth-shaded (the rings in
    `vcrease` are edges). The region goes `rep` times round and up the profile from v0, starting again from its
    foot when its height runs out. jit: a factor on r for each (ring, side). skip: the (band, side) left open.
    Returns the points [ring][side] and each band's (v0, v1)."""
    M = len(prof)
    P = np.zeros((M, n, 3))
    for i, (r, y) in enumerate(prof):
        for j in range(n):
            a = phase + 2 * math.pi * j / n
            rr = r * (jit[i][j] if jit is not None else 1.0)
            P[i, j] = (at[0] + rr * math.sin(a), y, at[1] + rr * math.cos(a))
    rad = [V(math.sin(phase + 2 * math.pi * j / n), 0, math.cos(phase + 2 * math.pi * j / n)) for j in range(n)]

    def nrm(i, j, i0):
        j = j % n
        lo, hi = max(i - 1, 0), min(i + 1, M - 1)
        if i in vcrease:
            lo, hi = i0, i0 + 1
        dv = P[hi, j] - P[lo, j]
        if np.linalg.norm(dv) < 1e-9:
            dv = P[i0 + 1, j] - P[i0, j]
        tg = np.cross(UP, rad[j])
        k = np.cross(tg, dv)
        k = k if np.dot(k, rad[j]) + 1e-6 * k[1] >= 0 else -k
        if np.linalg.norm(k) < 1e-9:
            k = UP
        return unit(k) * (-1.0 if inside else 1.0)
    per = max(1, n // rep)
    s = v0
    VS = []
    for i in range(M - 1):
        d = math.hypot(prof[i + 1][0] - prof[i][0], prof[i + 1][1] - prof[i][1])
        if s + d > reg.hm + 1e-6 and s > 1e-6:
            s = 0.0
        va, vb = s, s + d
        s = vb
        VS.append((va, vb))
        for j in range(n):
            if (i, j) in skip:
                continue
            ua, ub = reg.wm * (j % per) / per, reg.wm * ((j % per) + 1) / per
            nn = [nrm(i, j, i), nrm(i, j + 1, i), nrm(i + 1, j + 1, i), nrm(i + 1, j, i)]
            m.poly([P[i, j], P[i, (j + 1) % n], P[i + 1, (j + 1) % n], P[i + 1, j]], [reg.uv(ua, va), reg.uv(ub, va), reg.uv(ub, vb), reg.uv(ua, vb)],
                   nn[0] + nn[1] + nn[2] + nn[3], nn)
    return P, VS


def flat(m, reg, pts, out, o, eu, ev, two=False):
    """A flat polygon, the region laid on it from the point o: u along eu, v along ev (metres)."""
    pts = [np.asarray(p, float) for p in pts]
    o, eu, ev = np.asarray(o, float), np.asarray(eu, float), np.asarray(ev, float)
    uv = [reg.uv(float(np.dot(p - o, eu)), float(np.dot(p - o, ev))) for p in pts]
    m.poly(pts, uv, out)
    if two:
        m.poly(pts, uv, -np.asarray(out, float))


def card(m, reg, p0, p1, p2, p3, fr=(0.0, 0.0, 1.0, 1.0), two=True):
    """A quad (p0 -> p1 its foot, p3 above p0) carrying the part `fr` (u0, v0, u1, v1, as fractions) of a region;
    `two`: a face on each side."""
    u0, v0, u1, v1 = fr[0] * reg.wm, fr[1] * reg.hm, fr[2] * reg.wm, fr[3] * reg.hm
    pts = [np.asarray(p, float) for p in (p0, p1, p2, p3)]
    uv = [reg.uv(u0, v0), reg.uv(u1, v0), reg.uv(u1, v1), reg.uv(u0, v1)]
    n = np.cross(pts[1] - pts[0], pts[3] - pts[0])
    m.poly(pts, uv, n)
    if two:
        m.poly(pts, uv, -n)


def lump(m, reg, c, r, h, rng, n=5, sink=0.1):
    """A stone lying in the ground at c: about r across and h high, no two alike."""
    c = np.asarray(c, float)
    ph = rng.uniform(0, 6.28)
    sq = rng.uniform(0.7, 1.0)
    j0, j1 = rng.uniform(0.8, 1.15, n), rng.uniform(0.75, 1.1, n)
    secs = [[c + V(r * j0[j] * math.sin(ph + 6.283 * j / n), -sink, r * sq * j0[j] * math.cos(ph + 6.283 * j / n)) for j in range(n)],
            [c + V(r * 0.95 * j0[j] * math.sin(ph + 6.283 * j / n), h * 0.45 * j1[j], r * sq * 0.95 * j0[j] * math.cos(ph + 6.283 * j / n)) for j in range(n)],
            [c + V(r * 0.55 * j1[j] * math.sin(ph + 6.283 * j / n), h * (0.85 + 0.15 * j0[j]), r * sq * 0.55 * j1[j] * math.cos(ph + 6.283 * j / n)) for j in range(n)]]
    loft(m, reg, secs, True, fit=True, vcrease=(1,))
    cap(m, reg, secs[2], UP)


def strake(m, lower, upper, uvl, uvu, side):
    """A plank: a strip between two rows of points, smooth along its length and flat across; `side`: a direction
    it faces. uvl, uvu: texture coordinates for each point of the two rows."""
    lower, upper = [np.asarray(p, float) for p in lower], [np.asarray(p, float) for p in upper]
    n = len(lower)
    nn = []
    for i in range(n):
        lo, hi = max(i - 1, 0), min(i + 1, n - 1)
        k = np.cross((lower[hi] + upper[hi]) - (lower[lo] + upper[lo]), upper[i] - lower[i])
        if np.linalg.norm(k) < 1e-9:
            k = np.asarray(side, float)
        k = unit(k)
        nn.append(k if np.dot(k, side) >= 0 else -k)
    for i in range(n - 1):
        m.poly([lower[i], lower[i + 1], upper[i + 1], upper[i]], [uvl[i], uvl[i + 1], uvu[i + 1], uvu[i]], nn[i] + nn[i + 1], [nn[i], nn[i + 1], nn[i + 1], nn[i]])


def catmull(vals, k):
    """A smooth curve through the values, k points for each span."""
    v = [np.asarray(x, float) for x in vals]
    v = [2 * v[0] - v[1]] + v + [2 * v[-1] - v[-2]]
    out = []
    for i in range(1, len(v) - 2):
        for j in range(k):
            t = j / k
            out.append(0.5 * (2 * v[i] + (v[i + 1] - v[i - 1]) * t + (2 * v[i - 1] - 5 * v[i] + 4 * v[i + 1] - v[i + 2]) * t * t + (3 * v[i] - v[i - 1] - 3 * v[i + 1] + v[i + 2]) * t ** 3))
    out.append(v[-2])
    return out


def pole(m, reg, a, b, r, n=5, caps=(False, False), end=None, r1=None):
    """A round pole from a to b (the region's grain up it), tapering to r1."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit(b - a)
    e1 = np.cross(t, (0, 0, 1))
    e1 = unit(e1 if np.linalg.norm(e1) > 0.1 else np.cross(t, (1, 0, 0)))
    e2 = np.cross(t, e1)
    r1 = r if r1 is None else r1
    secs = [[p + rr * (e1 * math.cos(6.283185 * j / n) + e2 * math.sin(6.283185 * j / n)) for j in range(n)] for p, rr in ((a, r), (b, r1))]
    loft(m, reg, secs, True, fit=np.linalg.norm(b - a) > reg.hm)
    for on, i, sg in ((caps[0], 0, -1), (caps[1], 1, 1)):
        if on:
            cap(m, end or reg, secs[i], t * sg, fit=end is not None)


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
K = 1.15  # every region's texels per metre are this much more than the figure given where it is made: what the atlas holds


def Lay(wm, hm, ppm, seed):
    return Layer(wm, hm, ppm * K, seed)


def strokes(L, n, ang, spread, l0, l1, width, soft=0.5):
    """A mask of n straight strokes about the angle `ang` (0: along x), l0..l1 metres long."""
    segs = []
    for _ in range(int(n)):
        x, y, a, ln = L.rng.uniform(0, L.wm), L.rng.uniform(0, L.hm), ang + L.rng.normal(0, spread), L.rng.uniform(l0, l1)
        dx, dy = math.cos(a) * ln / 2, math.sin(a) * ln / 2
        segs.append(((x - dx, y - dy), (x + dx, y + dy)))
    return L.lines(segs, width, soft)


def straw(L, ang=0.0, spread=0.10, dens=1.0, grey=0.2, length=(0.08, 0.4)):
    """Baled straw: stalks lying one way (ang; None: every way), bright where they catch the light, dark between."""
    horiz = ang is None or abs(math.cos(ang)) > 0.7
    N = (lambda a, t, beta=1.5: L.noise(a, t, beta)) if horiz else (lambda a, t, beta=1.5: L.noise(t, a, beta))
    if ang is None:
        g1, g2 = L.noise(0.03, beta=1.2), L.noise(0.008, beta=0.8)
    else:
        g1, g2 = N(0.4, 0.008, 1.4), N(0.15, 0.003, 1.0)
    big = L.noise(0.35, beta=2.2)
    t = np.clip(0.45 + 0.2 * g1 + 0.14 * g2 + 0.1 * big, 0, 1)
    L.put(ONE(L), mix(STRAW_D * 1.05, STRAW_M, t), 0.003 * g1 + 0.0015 * g2, 0.82, 1.0)
    area = L.wm * L.hm * dens
    for cnt, c, wd, k, hh in ((900, STRAW_L, 0.004, 0.75, 0.003), (700, rgb(214, 180, 104), 0.005, 0.7, 0.002), (520, rgb(84, 62, 28), 0.0045, 0.62, -0.004), (260, rgb(244, 228, 176), 0.003, 0.8, 0.004)):
        mk = strokes(L, cnt * area, 0.0 if ang is None else ang, 1.6 if ang is None else spread, length[0], length[1], wd)
        L.tint(mk, c, k)
        L.hgt = L.hgt + hh * mk
        if hh < 0:
            L.ao = L.ao * (1 - 0.35 * mk)
    L.tint(smoothstep(-0.2, 1.4, L.noise(0.3, beta=2.0)) * grey, rgb(150, 140, 116), 1.0)  # weathered grey by the rain


def paint_bale_side(L):
    straw(L, 0.0, 0.07, 1.0, 0.3)
    # the net wrap: threads round the bale every 48 mm and a zigzag between them, tight over the straw
    ty = L.Y % 0.048
    thread = smoothstep(0.008, 0.002, np.abs(ty - 0.024))
    zz = np.abs(((L.X / 0.048) % 2.0) - 1.0) * 0.048
    zig = smoothstep(0.007, 0.002, np.abs(ty - zz))
    net = np.clip(0.55 * thread + 0.32 * zig, 0, 1) * (0.7 + 0.3 * smoothstep(-1, 1, L.noise(0.1, beta=1.5)))
    L.tint(net, rgb(226, 232, 216), 0.6)
    L.hgt = L.hgt - 0.0015 * thread
    L.rough = np.clip(L.rough - 0.15 * net, 0, 1)
    L.shade(smoothstep(0.05, 0.0, np.minimum(L.Y, L.hm - L.Y)), 0.22, 0.2)  # the shoulders
    L.tint(smoothstep(0.7, 1.8, L.noise(0.5, 0.2, 2.0)), rgb(118, 104, 78), 0.35)  # where it has lain in the wet


def paint_bale_end(L):
    straw(L, None, 0.0, 0.25, 0.25, (0.02, 0.06))
    cx = cy = L.wm / 2
    d, th = np.hypot(L.X - cx, L.Y - cy), np.arctan2(L.Y - cy, L.X - cx)
    lay = 0.5 + 0.5 * np.cos(2 * math.pi * (d / 0.034 - th / (2 * math.pi)) + 1.2 * L.noise(0.2, beta=2.0))
    L.col = L.col * (0.74 + 0.36 * lay)[..., None]  # the layers the baler wound, one turn every 34 mm
    L.hgt = L.hgt + 0.005 * lay
    L.ao = L.ao * (0.75 + 0.25 * lay)
    for cnt, c, k, hh in ((2600, STRAW_L, 0.7, 0.003), (1600, rgb(88, 64, 30), 0.55, -0.003), (900, rgb(244, 228, 176), 0.75, 0.004)):
        segs = []
        for _ in range(cnt):
            r, a = math.sqrt(L.rng.uniform(0, 1)) * 0.66, L.rng.uniform(0, 6.283)
            ln, t = L.rng.uniform(0.04, 0.2) * min(1.0, 0.3 + r / 0.3), a + math.pi / 2 + L.rng.normal(0, 0.16)
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
            segs.append(((x - ln / 2 * math.cos(t), y - ln / 2 * math.sin(t)), (x + ln / 2 * math.cos(t), y + ln / 2 * math.sin(t))))
        mk = L.lines(segs, 0.004, 0.5)
        L.tint(mk, c, k)
        L.hgt = L.hgt + hh * mk
    L.shade(smoothstep(0.09, 0.0, d), 0.45, 0.4)  # the soft heart
    rim = smoothstep(0.585, 0.615, d)
    L.tint(rim * (0.5 + 0.5 * np.cos(d * 2 * math.pi / 0.012)), rgb(226, 232, 216), 0.5)  # the net wrap lapping over the edge
    L.tint(smoothstep(0.5, 1.7, L.noise(0.3, beta=2.0)) * 0.3, rgb(150, 140, 116), 1.0)


def paint_sq(L, kind):
    """A small square bale's faces. "top": the string face, the straw lying across, two strings of twine pulled
    into it; "side": the cut face, the wads the plunger packed showing; "end": the folds, and the twine going over."""
    if kind == "top":
        straw(L, math.pi / 2, 0.3, 1.0, 0.15, (0.05, 0.25))
    elif kind == "side":
        straw(L, math.pi / 2, 0.9, 0.8, 0.15, (0.02, 0.08))
        wad = L.X + 0.012 * L.noise(0.1, 0.3, 1.6)
        fl = smoothstep(0.012, 0.003, np.abs((wad % 0.085) - 0.0425))
        L.shade(fl, 0.4, 0.35)
        L.hgt = L.hgt - 0.006 * fl
        sp = L.noise(0.006, beta=0.4)
        L.tint(smoothstep(0.8, 1.8, sp), STRAW_L, 0.6)  # the cut ends of the stalks
        L.shade(smoothstep(0.8, 1.8, -sp), 0.35)
    else:
        straw(L, 0.0, 0.35, 1.0, 0.15, (0.05, 0.2))
    if kind != "side":
        T = L.Y if kind == "top" else L.X
        for tw in (0.14, 0.36):
            dd = np.abs(T - tw)
            L.shade(smoothstep(0.035, 0.004, dd), 0.3, 0.3)
            L.hgt = L.hgt - 0.012 * smoothstep(0.04, 0.0, dd)
            L.put(smoothstep(0.0055, 0.0025, dd), rgb(58, 108, 172), None, 0.5)
    L.shade(smoothstep(0.03, 0.0, np.minimum(np.minimum(L.X, L.wm - L.X), np.minimum(L.Y, L.hm - L.Y))), 0.15)


def paint_wisps(L, n, l0, l1, fan, cols=(STRAW_L, STRAW_M, rgb(244, 228, 176), rgb(150, 120, 60)), width=0.006):
    """A card of loose stalks standing up from its foot, cut out."""
    L.put(ONE(L), np.asarray(cols[1], np.float32), 0.0, 0.85, 1.0)
    L.a[:] = 0
    for c in cols:
        segs = []
        for _ in range(n):
            x, a, ln = L.rng.uniform(0.04, L.wm - 0.04), math.pi / 2 + L.rng.normal(0, fan), L.rng.uniform(l0, l1)
            x1, y1 = np.clip(x + ln * math.cos(a), 0.01, L.wm - 0.01), min(ln * math.sin(a), L.hm - 0.01)
            segs.append(((x, -0.01), (float(x1), float(y1))))
        mk = L.lines(segs, width, 0.3)
        L.put(np.clip(mk * 1.6, 0, 1), np.asarray(c, np.float32) * (0.85 + 0.3 * L.rng.uniform(0, 1)), 0.002, 0.85)
        L.a = np.maximum(L.a, np.clip(mk * 1.8, 0, 1))
    L.col = L.col * (0.7 + 0.3 * smoothstep(0.0, 0.5 * L.hm, L.Y))[..., None]


def cells(L, rh, sw, jh=0.3, jw=0.4):
    """Courses of cells that close on themselves across the region and up it: per pixel the cell's id and how far
    the pixel is from its left, right, lower and upper edge."""
    rng = L.rng
    nrow = max(1, int(round(L.hm / rh)))
    hs = rh * (1 + jh * rng.uniform(-1, 1, nrow))
    ys = np.concatenate([[0.0], np.cumsum(hs * L.hm / hs.sum())])
    cid = np.zeros((L.h, L.w), np.int32)
    DL, DR, DB, DT = (np.zeros((L.h, L.w), np.float32) for _ in range(4))
    ypix, xpix = L.Y[:, 0], L.X[0]
    base = 0
    for r in range(nrow):
        n = max(2, int(round(L.wm / sw * (1 + 0.15 * rng.uniform(-1, 1)))))
        ws = 1 + jw * rng.uniform(-1, 1, n)
        xs = np.concatenate([[0.0], np.cumsum(ws * L.wm / ws.sum())]).astype(np.float32)
        o = rng.uniform(0, L.wm)
        rows = np.nonzero((ypix >= ys[r]) & (ypix < ys[r + 1]))[0]
        if rows.size:
            xl = (xpix - o) % L.wm
            i = np.clip(np.searchsorted(xs, xl, side="right") - 1, 0, n - 1)
            sl = slice(rows[0], rows[-1] + 1)
            cid[sl] = base + i[None, :]
            DL[sl], DR[sl] = (xl - xs[i])[None, :], (xs[i + 1] - xl)[None, :]
            DB[sl], DT[sl] = (ypix[sl] - ys[r])[:, None], (ys[r + 1] - ypix[sl])[:, None]
        base += n
    return cid, DL, DR, DB, DT


def drystone(L, rh, sw, cols, gap, joint=0.010, r=0.02, bulge=0.012, jh=0.4, jw=0.5, wob=0.007, tone=0.12, deep=0.03):
    """Stones laid in courses with nothing between them but shadow (or `gap`'s colour, for mortar): the walling is
    put down, and the mask of the stones comes back. It closes on itself across the region and up it."""
    cid, dl, dr, db, dt = cells(L, rh, sw, jh, jw)
    dx = np.minimum(dl, dr) + wob * L.noise(0.07, beta=1.6)
    dy = np.minimum(db, dt) + wob * 0.6 * L.noise(0.07, beta=1.6)
    d = np.where((dx < r) & (dy < r), r - np.hypot(np.maximum(r - dx, 0), np.maximum(r - dy, 0)), np.minimum(dx, dy))
    stone = smoothstep(joint * 0.4, joint * 1.5, d)
    rnd = bb.per_cell(L, cid, 4)
    big, fine = L.noise(0.12, beta=1.8), L.noise(0.02, beta=1.0)
    col = bb.palette(cols, rnd[..., 0]) * (1 + tone * (rnd[..., 1] - 0.5) * 2 + 0.07 * big + 0.06 * fine)[..., None]
    fx, fy = dl / np.maximum(dl + dr, 1e-6) - 0.5, db / np.maximum(db + dt, 1e-6) - 0.5
    hgt = stone * (bulge * smoothstep(0.0, 0.04, d) + 0.014 * ((rnd[..., 2] - 0.5) * fx + (rnd[..., 3] - 0.5) * fy) + 0.004 * (rnd[..., 2] - 0.5)
                   + 0.003 * big + 0.0015 * fine) - (1 - stone) * deep
    gcol = np.asarray(gap, np.float32) * (1 + 0.08 * big + 0.06 * fine)[..., None]
    col = mix(gcol, col, stone) * (0.70 + 0.30 * smoothstep(0, 0.025, d))[..., None]
    col = col * (1 - 0.22 * smoothstep(0.03, 0.0, db) * stone)[..., None] * (1 + 0.08 * smoothstep(0.03, 0.0, dt) * stone)[..., None]  # lit from above
    L.put(ONE(L), col, hgt, 0.84 + 0.1 * (1 - stone), 1.0)
    L.ao = L.ao * (0.5 + 0.5 * stone)
    return stone


def crusts(L, k, top=0.0):
    """Lichen on stone: grey-green and white crusts, a few of orange (`top`: more towards the region's top)."""
    area = L.wm * L.hm
    li, lm = colonies(L, int(k * area * 55), 0.015, 0.06)
    w = (0.6 + 0.4 * smoothstep(-1, 1, L.noise(0.4, beta=2.0))) * (1 - top + top * smoothstep(0.0, L.hm, L.Y) * 1.6).clip(0, 1)
    L.tint(li * w, mix(rgb(142, 148, 128), LICHEN, lm), 0.75)
    L.tint(lm * w * smoothstep(-0.5, 1.0, L.noise(0.01, beta=1.0)), LICHEN_W, 0.4)
    ly, _ = colonies(L, int(k * area * 20), 0.008, 0.022)
    L.tint(ly, LICHEN_Y, 0.72)
    L.hgt = L.hgt + 0.0008 * li * w + 0.001 * ly


def paint_lime(L):
    """The borie's walling: thin flat limestone, laid dry, grey with a century's weather."""
    stone = drystone(L, 0.062, 0.27, LIME, rgb(74, 68, 58), joint=0.0055, r=0.01, bulge=0.007, jh=0.6, jw=0.65, wob=0.005, tone=0.09, deep=0.03)
    L.tint(smoothstep(-0.6, 1.3, L.noise(0.5, beta=2.2)) * stone, rgb(124, 122, 114), 0.42)  # the grey skin the weather gives it
    L.tint(smoothstep(0.6, 1.8, L.noise(0.05, 0.5, 1.6)) * stone, rgb(70, 66, 58), 0.3)
    L.tint(smoothstep(0.9, 1.9, L.noise(0.3, beta=2.0)) * stone, rgb(206, 190, 150), 0.3)  # a few fresher, ochre
    crusts(L, 0.5)


def paint_tower(L, upper):
    """The mill's wall: limestone rubble in lime mortar, the render that once covered it holding on in sheets
    (most of it above; fallen from the foot, where the damp gets behind it)."""
    stone = drystone(L, 0.2, 0.32, RUBBLE, rgb(146, 132, 106), joint=0.02, r=0.06, bulge=0.02, jh=0.5, jw=0.6, wob=0.02, tone=0.2, deep=0.014)
    L.ao = np.minimum(L.ao + 0.3, 1.0)
    L.tint(smoothstep(-0.5, 1.4, L.noise(0.6, beta=2.2)) * stone, rgb(128, 120, 104), 0.3)
    big, mid, fine = L.noise(1.8, beta=2.6), L.noise(0.5, beta=2.2), L.noise(0.05, beta=1.5)
    hy = L.Y / L.hm
    bias = (0.75 + 0.3 * hy) if upper else (-0.95 + 1.6 * smoothstep(0.15, 1.0, hy))
    rn = bias + 1.0 * big + 0.2 * mid + 0.04 * fine
    on = smoothstep(-0.03, 0.03, rn)
    R = Layer(L.wm, L.hm, L.ppm, 77 + int(upper))
    pc, ph, pr = bb.plaster(R, rgb(224, 210, 178), rgb(202, 184, 148), 0.8, 0.004, 0.006)
    thin = smoothstep(0.0, 0.2, rn)  # thin at its edges, the stones' shapes showing through
    pc = pc * (0.92 + 0.08 * thin)[..., None]
    pc = mix(pc, rgb(150, 140, 120), 0.35 * smoothstep(0.3, 1.6, L.noise(0.5, beta=2.0))[..., None])
    wc, wh = L.col.copy(), L.hgt.copy()
    L.put(on, pc, wh * (1 - thin) * 0.6 + 0.014 + ph, pr)
    edge = np.clip(on - np.roll(on, -2, axis=0), 0, 1)  # the shadow under a sheet's lower edge
    L.col = L.col * (1 - 0.4 * np.roll(edge, 2, axis=0) * (1 - on))[..., None]
    L.tint(smoothstep(0.0, 0.12, rn) * (1 - smoothstep(0.12, 0.3, rn)), rgb(226, 214, 186), 0.3)  # crumbling pale at the edge
    ck = bb.cracks(L, 5, 0.9, 0.003, 0.8)
    L.shade(ck * on, 0.45, 0.3)
    sk = L.noise(0.05, 1.2, 1.7) + 0.3 * L.noise(0.02, 0.5, 1.4)
    L.tint(smoothstep(0.5, 1.9, sk) * (0.5 + 0.5 * hy if upper else 0.6), rgb(84, 76, 62), 0.4)  # the rain's runs
    if upper:
        L.shade(smoothstep(0.3, 0.0, L.hm - L.Y), 0.25, 0.3)  # under the cap's eave
        crusts(L, 0.12)
    else:
        bb.foot(L, rgb(112, 96, 70), 0.75, 0.55, green=rgb(96, 104, 62), y0=FOOT)
        crusts(L, 0.2)
    del wc


def paint_dressed(L):
    """Worked limestone: a sill, a lintel, a doorstep: sawn faces, worn, a joint or two."""
    mt, stone = bb.stonework(L, 0.26, 0.55, [rgb(196, 184, 156), rgb(184, 172, 146), rgb(204, 194, 170)], rgb(150, 140, 120), joint=0.006, r=0.01, bulge=0.003, jh=0.1, jw=0.3, wob=0.002, tone=0.06)
    L.mat(ONE(L), mt)
    L.tint(smoothstep(0.0, 1.6, L.noise(0.2, beta=2.0)), rgb(132, 124, 108), 0.4)
    L.tint(smoothstep(0.7, 1.8, L.noise(0.03, 0.3, 1.6)), rgb(76, 70, 60), 0.3)
    tool = L.noise(0.01, 0.2, 0.8)
    L.hgt = L.hgt + 0.0008 * tool


def grey_boards(L, bw=0.15, green=0.5, nails=(0.5, 1.75, 3.0)):
    """Vertical boards never painted, forty years in the sea wind: silver grey, brown-black where the wet lies,
    checked, each nail weeping rust, green at the foot (the region's foot is 0.1 m below the wall's)."""
    mt, gap = bb.boards(L, False, bw, GREY_D, GREY_L, 0.009, 0.75, SILVER, 0.22, depth=0.01, cup=0.003)
    L.mat(ONE(L), mt)
    late = 0.5 + 0.5 * np.sin((L.X + 0.01 * L.noise(0.08, 1.2, 2.2)) * 2 * math.pi / 0.011 + 2.5 * L.noise(0.05, 0.8, 2.0))
    L.col = L.col * (0.90 + 0.2 * late)[..., None]
    L.hgt = L.hgt + 0.0012 * (late - 0.5)
    L.tint(smoothstep(0.2, 1.6, L.noise(0.12, 1.4, 1.8)), rgb(58, 50, 42), 0.5)  # the dark the rain leaves
    L.tint(smoothstep(0.6, 1.8, L.noise(0.3, 0.8, 2.0)), rgb(168, 166, 158), 0.35)  # silvered
    checks(L, int(10 * L.wm * L.hm), False, 0.5, 0.003, 0.6)
    k = np.floor(L.X / bw)
    for y in nails:
        if y > L.hm:
            continue
        pts = [((i + f) * bw, y + L.rng.normal(0, 0.008), 0.0045) for i in range(int(L.wm / bw) + 1) for f in (0.2, 0.8)]
        nm = L.discs(pts, 0.6)
        run = np.zeros_like(L.hgt)
        for x, yy, _ in pts:
            run = np.maximum(run, smoothstep(0.012, 0.002, np.abs(L.X - x)) * smoothstep(0.0, 0.01, yy - L.Y) * smoothstep(0.16, 0.0, yy - L.Y))
        L.tint(run * (0.5 + 0.5 * smoothstep(-1, 1, L.noise(0.05, beta=1.5))), RUST * 0.8, 0.5)
        L.put(nm, rgb(52, 36, 28), -0.001, 0.7)
    del k
    n = 0.5 * L.noise(0.4, beta=2.0) + 0.3 * L.noise(0.05, beta=1.6)
    gm = smoothstep(0.75 * (1 + 0.5 * n), 0.05, L.Y) * (0.4 + 0.6 * smoothstep(-0.6, 0.9, L.noise(0.04, 0.3, 1.5)))
    L.tint(gm * green, ALGAE, 0.6)
    L.tint(smoothstep(0.22 * (1 + 0.5 * n), 0.0, L.Y), rgb(44, 40, 34), 0.6)  # the foot, wet and rotting
    L.ao = L.ao * (1 - 0.3 * smoothstep(0.2, 0.0, L.Y))


def grey_wood(L, horiz, seed_tone=0.0, green=0.2, knots=3, nchecks=8):
    softwood(L, horiz, GREY_D * 1.05, GREY_L, 0.72, nchecks, knots, None, seed_tone, 1.3)
    L.tint(smoothstep(0.5, 1.7, L.noise(0.3, beta=2.0)), rgb(170, 168, 160), 0.3)
    L.tint(smoothstep(0.6, 1.7, L.noise(0.2, beta=2.0)), ALGAE, green)


def painted(L, colour, horiz, wear=0.3, chalk=0.4, bare=(rgb(70, 58, 46), rgb(134, 118, 98)), low=0.0):
    """Paint on softwood, years out of doors: chalked and faded, flaked back to the grey wood in strips along the
    grain. Returns where it has gone."""
    softwood(L, horiz, bare[0], bare[1], 0.6, 0, 0)
    wc, wh = L.col.copy(), L.hgt.copy()
    N = (lambda a, t, beta=1.5: L.noise(a, t, beta)) if horiz else (lambda a, t, beta=1.5: L.noise(t, a, beta))
    big, mid, g = L.noise(0.4, beta=2.2), L.noise(0.06, beta=1.8), N(0.8, 0.012)
    c = np.asarray(colour, np.float32) * (1 + 0.07 * big + 0.05 * mid + 0.03 * g)[..., None]
    c = mix(c, rgb(214, 212, 204), (0.5 * chalk * smoothstep(-0.5, 1.5, L.noise(0.3, beta=2.0)))[..., None])
    fl = N(0.5, 0.05, 2.0) + 0.22 * L.noise(0.05, beta=1.6)
    gone = smoothstep(0.0, 0.12, fl + 1.6 * wear - 1.75 + low * smoothstep(0.12, 0.0, L.Y))  # (`low`: more gone along the foot)
    L.put(1 - gone, c, wh * 0.4 + 0.0006, 0.6, 1.0)
    L.put(gone, wc, wh, 0.86)
    L.shade(np.clip(gone - blur(gone, 1.0), 0, 1) * 1.5, 0.25, 0.1)
    return gone


def paint_hive(L, colour, wear, num):
    """A hive's body, a brood box and a super on it: its front (the region's first 0.43 m, the entrance at its foot)
    and one side (the next 0.50 m)."""
    w, d, hb, hs = HIVE["w"], HIVE["d"], HIVE["brood"], HIVE["sup"]
    painted(L, colour, True, wear, 0.5, bare=(rgb(104, 94, 82), rgb(152, 144, 132)), low=0.9)
    jl = smoothstep(0.007, 0.002, np.abs(L.Y - hb))
    L.shade(jl, 0.6, 0.5)
    L.hgt = L.hgt - 0.004 * jl
    for x0, wd in ((0.0, w), (w, d)):  # a hand hold cut in each box, front and side
        for y in (hb * 0.64, hb + hs * 0.55):
            hm_ = L.rect(x0 + wd / 2 - 0.05, y - 0.011, x0 + wd / 2 + 0.05, y + 0.011, 1.5)
            L.shade(hm_, 0.5, 0.4)
            L.hgt = L.hgt - 0.006 * hm_
    for xc in (0.0, w, w + d):  # the finger joints at the corners, their end grain taking the weather
        fj = smoothstep(0.022, 0.014, np.abs(L.X - xc)) * ((np.floor(L.Y / 0.028) % 2) == 0)
        L.tint(fj, rgb(92, 80, 66), 0.3)
    front = (L.X < w).astype(np.float32)
    L.tint(smoothstep(0.13, 0.0, L.Y) * front * smoothstep(-0.8, 0.8, L.noise(0.03, 0.1, 1.5)), rgb(112, 84, 44), 0.5)  # the bees' traffic
    L.put(L.rect(0.07, -0.01, w - 0.07, 0.016, 1.0), rgb(14, 12, 10), -0.01, 0.9, 0.5)
    tm = text_mask(L, str(num), w / 2 + 0.085, hb * 0.64, 0.05)
    L.tint(tm * (0.6 + 0.4 * smoothstep(-1, 0.5, L.noise(0.02, beta=1.5))), rgb(38, 38, 42), 0.75)
    L.tint(smoothstep(0.5, 1.7, L.noise(0.03, 0.4, 1.6)), rgb(70, 66, 58), 0.28)
    L.shade(smoothstep(0.05, 0.0, L.hm - L.Y), 0.3, 0.3)  # under the lid's rim


def galv(L, rust=0.3, low=0.0):
    """Galvanised steel some years out: dull spangle, white bloom, rust coming (`low`: more of it at the foot)."""
    sp, big = L.noise(0.02, beta=0.6), L.noise(0.3, beta=2.0)
    col = np.asarray(GALV, np.float32) * (0.9 + 0.07 * np.sign(sp) * np.minimum(np.abs(sp), 1.5) + 0.06 * big)[..., None]
    L.put(ONE(L), col, 0.0003 * sp, 0.42 + 0.1 * smoothstep(-1, 1, big), 1.0)
    L.tint(smoothstep(0.9, 1.9, L.noise(0.08, beta=2.0)), rgb(198, 200, 198), 0.45)
    L.tint(smoothstep(0.5, 1.8, L.noise(0.015, 0.25, 1.5)), rgb(96, 98, 98), 0.3)
    rn = L.noise(0.05, beta=1.8) + 0.5 * L.noise(0.012, 0.2, 1.5) + low * 1.5 * smoothstep(0.35 * L.hm, 0.0, L.Y)
    r = smoothstep(2.1 - 1.8 * rust, 2.7 - 1.8 * rust, rn)
    L.tint(r, RUST * (0.8 + 0.3 * smoothstep(-1, 1, L.noise(0.01, beta=1.0)))[..., None], 0.78)
    L.rough = np.clip(L.rough + 0.4 * r, 0, 1)


def paint_corr(L):
    """The tank's wall: corrugated sheet, the corrugations running round it, riveted laps, lime from the rim down."""
    galv(L, 0.3, 0.8)
    ph = L.Y * 2 * math.pi / 0.076
    L.hgt = L.hgt + 0.009 * np.sin(ph)
    L.col = L.col * (0.84 + 0.2 * (0.5 + 0.5 * np.sin(ph + 0.9)))[..., None]
    L.ao = L.ao * (0.8 + 0.2 * (0.5 + 0.5 * np.sin(ph)))
    lap = smoothstep(0.012, 0.004, np.abs(L.X - 0.5))
    L.shade(lap, 0.35)
    L.tint(smoothstep(0.05, 0.0, np.abs(L.X - 0.51)) * smoothstep(0.2, 1.4, L.noise(0.02, 0.3, 1.5)), RUST, 0.45)
    top = L.hm - L.Y
    L.tint(smoothstep(0.5, 0.0, top) * smoothstep(0.2, 1.5, L.noise(0.03, 0.5, 1.6)), rgb(206, 204, 192), 0.45)  # lime where it has brimmed over
    L.tint(smoothstep(0.55, 0.3, L.Y), rgb(96, 84, 62), 0.5)  # mud the stock have splashed up it
    L.tint(smoothstep(0.75, 0.35, L.Y) * smoothstep(0.0, 1.5, L.noise(0.2, beta=2.0)), ALGAE, 0.35)


def tar(L, wear=0.3):
    """Planking tarred year on year: brown-black, a dull shine where it is thick, worn to the wood on the chafes."""
    softwood(L, True, rgb(74, 58, 42), rgb(136, 110, 80), 0.35, 4, 2)
    wc, wh = L.col.copy(), L.hgt.copy()
    big, mid, g = L.noise(0.5, beta=2.2), L.noise(0.06, beta=1.8), L.noise(0.8, 0.012, 1.5)
    c = mix(rgb(26, 21, 18), rgb(62, 46, 34), np.clip(0.45 + 0.3 * big + 0.2 * mid + 0.1 * g, 0, 1))
    gone = smoothstep(0.0, 0.3, L.noise(0.5, 0.03, 1.8) + 0.3 * L.noise(0.04, beta=1.5) + 1.6 * wear - 1.9)
    L.put(1 - gone, c, wh * 0.5 + 0.0008 * mid, 0.42 + 0.25 * smoothstep(-0.5, 1.5, big), 1.0)
    L.put(gone * 0.8, wc, wh, 0.85)
    L.tint(smoothstep(0.8, 1.9, L.noise(0.02, 0.2, 1.5)), rgb(18, 15, 13), 0.5)  # runs of it
    L.tint(smoothstep(0.7, 1.9, L.noise(0.3, beta=2.0)), rgb(110, 104, 92), 0.22)  # salt and dust


def waterline(L, wl, below, weed=0.8):
    """What the sea does to a hull at v = wl: the bottom's colour below it, a band of green scum on it, a pale
    line of salt above."""
    n = 0.012 * L.noise(0.15, beta=1.8)
    L.tint(smoothstep(wl + 0.012, wl - 0.012, L.Y + n), below, 0.85)
    L.tint(smoothstep(wl - 0.01, wl - 0.2, L.Y) * smoothstep(-0.5, 1.2, L.noise(0.05, beta=1.6)), rgb(48, 60, 38), weed)  # weed on the bottom
    L.tint(smoothstep(0.07, 0.0, np.abs(L.Y + n - wl - 0.015)), rgb(82, 92, 50), 0.78)
    L.tint(smoothstep(0.06, 0.0, np.abs(L.Y + n - wl - 0.075)) * smoothstep(-0.3, 1.2, L.noise(0.03, 0.1, 1.5)), rgb(178, 176, 160), 0.4)
    sp = L.noise(0.012, beta=0.6)
    L.tint(smoothstep(1.7, 2.3, sp) * smoothstep(wl + 0.01, wl - 0.03, L.Y), rgb(196, 194, 180), 0.7)  # barnacles
    L.rough = np.clip(L.rough + 0.3 * smoothstep(wl + 0.06, wl, L.Y), 0, 1)


HULL = dict(base=-0.10, hm=0.70, wm=2.1, ppm=112)  # a hull's side: the region's width its whole length, its height the heights from `base` up


def paint_hull(kind, seed):
    L = Lay(HULL["wm"], HULL["hm"], HULL["ppm"], seed)
    wl = WL - HULL["base"]
    if kind == "tar":
        tar(L, 0.3)
        waterline(L, wl, rgb(34, 30, 26))
    else:
        gone = painted(L, rgb(220, 216, 200), True, 0.36, 0.6)
        L.tint(smoothstep(0.6, 1.8, L.noise(0.3, 0.1, 2.0)), rgb(150, 150, 140), 0.3)
        for _ in range(9):  # rust weeping from the fastenings
            x, y = L.rng.uniform(0, L.wm), L.rng.uniform(wl + 0.1, L.hm)
            L.tint(smoothstep(0.008, 0.001, np.abs(L.X - x)) * smoothstep(0.0, 0.01, y - L.Y) * smoothstep(0.2, 0.0, y - L.Y), RUST, 0.5)
        waterline(L, wl, rgb(118, 52, 40), 0.6)
        del gone
    return L


def paint_sheer(kind, seed):
    """The top strake, the region's height its width: rubbed along its top by oars and warps."""
    L = Lay(HULL["wm"], 0.14, HULL["ppm"], seed)
    if kind == "tar":
        tar(L, 0.45)
    else:
        painted(L, rgb(64, 104, 96), True, 0.42, 0.5)
    L.tint(smoothstep(0.03, 0.0, L.hm - L.Y) * smoothstep(-0.5, 1.0, L.noise(0.1, 0.02, 1.5)), rgb(128, 112, 90), 0.6)
    L.shade(smoothstep(0.012, 0.0, L.Y), 0.3, 0.4)
    L.shade(smoothstep(0.004, 0.001, np.abs((L.X % 0.7) - 0.35)), 0.4)  # scarfs
    return L


def paint_inside(L):
    """A clinker boat's inside: the strakes' laps, the bent frames across them, oiled wood gone grey, wet in the bilge."""
    softwood(L, True, rgb(70, 54, 38), rgb(140, 112, 80), 0.4, 5, 3)
    v = L.Y / L.hm
    lapd = (v * 5.0) % 1.0
    lap = smoothstep(0.10, 0.0, lapd)
    L.shade(lap, 0.5, 0.45)
    L.hgt = L.hgt + 0.008 * lapd
    fr = np.abs((L.X % 0.21) - 0.105)
    rib = smoothstep(0.014, 0.009, fr)
    L.shade(smoothstep(0.03, 0.012, fr) * (1 - rib), 0.4, 0.4)
    L.put(rib, mix(rgb(96, 78, 58), rgb(150, 126, 96), smoothstep(-1, 1, L.noise(0.02, 0.3, 1.5))), L.hgt + 0.012, 0.8)
    L.tint(smoothstep(0.3, 0.0, v), rgb(34, 30, 24), 0.7)  # the bilge
    L.tint(smoothstep(0.45, 0.1, v) * smoothstep(0.0, 1.4, L.noise(0.1, beta=2.0)), rgb(62, 74, 44), 0.4)
    L.tint(smoothstep(0.5, 1.8, L.noise(0.2, beta=2.0)), rgb(160, 150, 132), 0.3)
    L.ao = L.ao * (0.6 + 0.4 * smoothstep(0.0, 0.8, v))


def sailcloth(L, bars=None):
    """Flax canvas that has spent its summers on the sails: bleached and stained, sewn in cloths, sagging between
    the sail bars (`bars`: their heights in the region)."""
    big, mid, fine = L.noise(0.6, beta=2.2), L.noise(0.08, beta=1.8), L.noise(0.004, beta=0.3)
    col = mix(rgb(168, 154, 126), rgb(220, 210, 186), np.clip(0.62 + 0.22 * big + 0.14 * mid, 0, 1)) * (1 + 0.05 * fine)[..., None]
    L.put(ONE(L), col, 0.0004 * fine + 0.004 * L.noise(0.3, 0.15, 2.4), 0.92, 1.0)
    seam = np.abs((L.X % 0.42) - 0.21)
    L.shade(smoothstep(0.008, 0.002, np.abs(seam - 0.012)), 0.22)
    L.hgt = L.hgt + 0.0015 * smoothstep(0.02, 0.0, seam)
    for y in bars or ():
        dd = np.abs(L.Y - y)
        L.shade(smoothstep(0.045, 0.01, dd), 0.2, 0.2)  # the bar it lies on showing through
        L.hgt = L.hgt + 0.01 * smoothstep(0.1, 0.0, dd)
    L.tint(smoothstep(0.5, 1.6, L.noise(0.5, 0.3, 2.0)), rgb(122, 118, 104), 0.4)  # mildew
    L.tint(smoothstep(1.3, 2.1, L.noise(0.015, beta=0.9)), rgb(84, 84, 76), 0.5)
    L.tint(smoothstep(0.6, 1.8, L.noise(0.04, 0.6, 1.6)), rgb(150, 124, 86), 0.3)  # the rain's brown runs from the wood
    ed = np.minimum(L.X, L.wm - L.X)
    L.shade(smoothstep(0.012, 0.004, np.abs(ed - 0.03)), 0.2)  # the hem


SAIL = dict(y0=1.3, dy=0.38, nb=11, lead=0.35, trail=0.92, stock=(0.15, 0.12), len=5.2, cx0=0.10, cw0=0.80, cw1=0.30, cy0=1.34, cy1=5.06)
SAIL_BARS = [SAIL["y0"] + SAIL["dy"] * k for k in range(SAIL["nb"])]
CLOTH = dict(x0=0.06, y0=1.25, wm=0.90, hm=3.90, ppm=72)  # the cloth's region: its corner in a sail's own coordinates
SCARD = dict(x0=-0.42, y0=1.15, wm=1.40, hm=4.10, ppm=72)  # the whole sail as a card: frame, cloth and gaps


def cloth_outline():
    c = SAIL
    return [(c["cx0"], c["cy0"]), (c["cx0"] + c["cw0"], c["cy0"]), (c["cx0"] + c["cw1"], c["cy1"]), (c["cx0"], c["cy1"])]


def paint_sailcard(L, seed):
    c = SAIL
    grey_wood(L, False, 0.0, 0.1, 0, 4)
    x, y = L.X + SCARD["x0"], L.Y + SCARD["y0"]
    fr = (np.abs(x) < c["stock"][0] / 2 + 0.01).astype(np.float32)
    inb = (y > c["y0"] - 0.03) & (y < SAIL_BARS[-1] + 0.03)
    for xe in (-c["lead"], c["trail"]):
        fr = np.maximum(fr, ((np.abs(x - xe) < 0.028) & inb).astype(np.float32))
    for yb in SAIL_BARS:
        fr = np.maximum(fr, ((np.abs(y - yb) < 0.03) & (x > -c["lead"]) & (x < c["trail"])).astype(np.float32))
    T = Layer(L.wm, L.hm, L.ppm, seed + 1)
    sailcloth(T, [yb - SCARD["y0"] for yb in SAIL_BARS])
    cm = poly_mask(L, [(px - SCARD["x0"], py - SCARD["y0"]) for px, py in cloth_outline()])
    L.shade(blur(fr, 1.2) * (1 - fr), 0.3)
    L.put(cm, T.col, T.hgt, T.rough)
    L.a = np.clip(np.maximum(fr, cm), 0, 1)


def paint_fish(L):
    """Four headless cod, split and dried hard, hanging by the tail (the tail at the region's top)."""
    L.put(ONE(L), rgb(186, 170, 134), 0.0, 0.8, 1.0)
    L.a[:] = 0
    for k in range(4):
        cx = L.wm * (k + 0.5) / 4 + L.rng.uniform(-0.012, 0.012)
        ln, wd = L.rng.uniform(0.56, 0.72), L.rng.uniform(0.047, 0.058)
        top = L.hm - 0.03
        bend = L.rng.uniform(-0.02, 0.02)
        left, right = [], []
        for t in np.linspace(0, 1, 14):
            y = top - ln * t
            w = wd * (0.16 + 0.84 * smoothstep(0.0, 0.75, t) ** 0.8) * (1 - 0.25 * smoothstep(0.85, 1.0, t))
            xm = cx + bend * math.sin(t * 2.4)
            left.append((xm - w, y))
            right.append((xm + w, y))
        notch = [(cx + bend * math.sin(2.4), top - ln * 0.9)]  # the belly, cut open to the collar
        body = poly_mask(L, left + [(left[-1][0] + 0.004, top - ln * 1.03)] + notch + [(right[-1][0] - 0.004, top - ln * 1.03)] + right[::-1])
        tail = poly_mask(L, [(cx - 0.008, top - 0.01), (cx - 0.045, top + 0.03), (cx, top + 0.014), (cx + 0.045, top + 0.03), (cx + 0.008, top - 0.01)])
        t = np.clip((top - L.Y) / ln, 0, 1)
        g = L.noise(0.02, 0.2, 1.5)
        c = mix(rgb(160, 142, 104), rgb(214, 198, 158), np.clip(0.5 + 0.3 * g + 0.2 * L.noise(0.08, beta=2.0), 0, 1))
        c = mix(c, rgb(120, 112, 96), (smoothstep(0.02, 0.0, np.abs(L.X - cx + wd * 0.55)) * 0.5)[..., None])  # the back's dark skin showing at one edge
        cav = smoothstep(0.022, 0.004, np.abs(L.X - cx - bend * np.sin(t * 2.4))) * smoothstep(0.3, 0.6, t)
        c = mix(c, rgb(128, 96, 66), (cav * 0.75)[..., None])  # the open belly, darker, the backbone's line in it
        L.put(body, c, 0.004 + 0.003 * g - 0.006 * cav, 0.72, 1 - 0.4 * cav)
        L.put(tail, rgb(120, 110, 90), 0.002, 0.8)
        tie = L.lines([((cx - 0.012, top - 0.012), (cx + 0.012, top - 0.012))], 0.007, 0.3)
        L.put(tie, rgb(206, 196, 170), 0.004, 0.8)
        L.a = np.maximum(L.a, np.clip(np.maximum(np.maximum(body, tail), tie) * 1.6, 0, 1))
    L.col = L.col * (1 - 0.25 * (np.clip(blur(L.a, 1.2), 0, 1) < 0.75) * L.a)[..., None]


def paint_menhir(L):
    """A standing stone's skin (the ground 0.3 m up the region): banded grey gneiss, the rain's runs, shaggy grey
    lichen thickest towards the top, orange where the birds sit, green and earth at the foot."""
    tp.granite(L, 0.22, 0.35, 0.7, low=0.0, wet=0.4)
    bandn = L.noise(0.9, 0.05, 1.8)
    sh = np.sin((L.Y + 0.35 * L.X) * 2 * math.pi / 0.16 + 3.0 * L.noise(0.5, beta=2.2) + bandn)
    L.col = L.col * (1 + 0.09 * sh)[..., None]  # the gneiss's banding
    L.tint(smoothstep(0.6, 1.0, sh) * smoothstep(0.0, 1.2, L.noise(0.3, beta=2.0)), rgb(176, 150, 140), 0.25)  # pink feldspar
    crusts(L, 1.1, top=0.7)
    tuft = smoothstep(1.2, 2.0, L.noise(0.03, beta=1.2) + 1.2 * smoothstep(0.45, 1.0, L.Y / L.hm) - 0.3)
    L.tint(tuft, rgb(176, 186, 160), 0.7)  # sea ivory, in tufts
    L.hgt = L.hgt + 0.004 * tuft
    top = smoothstep(0.35, 0.0, L.hm - L.Y) * smoothstep(-0.2, 1.2, L.noise(0.08, beta=1.6))
    L.tint(top, LICHEN_Y, 0.55)
    n = 0.5 * L.noise(0.3, beta=2.0)
    L.tint(smoothstep(0.75 * (1 + n), 0.0, L.Y - FOOT) * smoothstep(-0.6, 1.0, L.noise(0.06, 0.4, 1.6)), ALGAE, 0.5)
    L.tint(smoothstep(0.12 * (1 + n), -0.02, L.Y - FOOT), SOIL, 0.75)
    L.ao = L.ao * (1 - 0.35 * smoothstep(0.15, 0.0, L.Y - FOOT))


def paint_turf(L):
    """A turf roof from above: rough grass, green and bleached, moss, the sods' lumps."""
    big, mid, fine = L.noise(0.7, beta=2.2), L.noise(0.12, beta=1.8), L.noise(0.01, beta=0.6)
    col = mix(rgb(66, 88, 38), rgb(126, 138, 62), np.clip(0.5 + 0.25 * big + 0.2 * mid, 0, 1)) * (1 + 0.12 * fine)[..., None]
    L.put(ONE(L), col, 0.03 * L.noise(0.3, beta=2.6) + 0.008 * mid, 0.93, 1.0)
    area = L.wm * L.hm
    for cnt, c, k in ((1500, rgb(140, 150, 76), 0.4), (1100, rgb(56, 76, 32), 0.4), (700, rgb(186, 174, 112), 0.5)):
        mk = strokes(L, cnt * area, math.pi / 2, 0.4, 0.03, 0.1, 0.007)
        L.tint(mk, c, k)
    L.tint(smoothstep(0.5, 1.6, L.noise(0.5, beta=2.0)), rgb(172, 156, 98), 0.5)  # bleached
    L.tint(smoothstep(0.8, 1.8, L.noise(0.25, beta=2.0)), rgb(98, 118, 38), 0.5)  # moss
    L.ao = L.ao * (1 - 0.3 * smoothstep(0.3, -1.2, mid))


def paint_capwood(L):
    """The mill cap's boarding, the eave at the foot: boards running up to the point, two tiers of them, grey-brown."""
    mt, gap = bb.boards(L, False, 0.166, rgb(58, 50, 42), rgb(120, 108, 92), 0.007, 0.6, rgb(136, 132, 122), 0.22, depth=0.008, cup=0.003)
    L.mat(ONE(L), mt)
    L.tint(smoothstep(0.2, 1.6, L.noise(0.1, 1.2, 1.8)), rgb(52, 44, 38), 0.45)
    for y in (0.62 * L.hm,):  # the upper tier lapping the lower
        L.shade(smoothstep(0.03, 0.0, y - L.Y) * (L.Y < y), 0.5, 0.4)
        L.hgt = L.hgt + 0.012 * (L.Y > y)
    checks(L, 14, False, 0.5, 0.003, 0.6)
    crusts(L, 0.35)
    L.tint(smoothstep(0.4, 0.0, L.Y) * smoothstep(-0.2, 1.3, L.noise(0.1, 0.4, 1.8)), rgb(84, 96, 50), 0.4)  # green towards the eave
    L.shade(smoothstep(0.04, 0.0, L.Y), 0.3)


def paint_leaf(L, colour, bw, wear, hinges):
    """A boarded door or shutter in faded paint, its iron strap hinges weeping rust."""
    painted(L, colour, False, wear, 0.6)
    g = np.abs((L.X % bw) - bw / 2)
    gapm = smoothstep(0.006, 0.002, np.abs(g - bw / 2))
    L.shade(gapm, 0.6, 0.5)
    L.hgt = L.hgt - 0.005 * gapm
    for y in hinges:
        st = L.rect(0.0, y - 0.022, 0.72 * L.wm, y + 0.022, 0.8)
        L.tint(smoothstep(0.0, 0.01, y - L.Y) * smoothstep(0.22, 0.0, y - L.Y) * (L.X < 0.72 * L.wm) * smoothstep(-0.3, 1.2, L.noise(0.02, 0.2, 1.5)), RUST, 0.4)
        L.put(st, rgb(40, 32, 28), 0.005, 0.6)
    L.tint(smoothstep(0.3, 0.0, L.Y) * smoothstep(-0.8, 1.0, L.noise(0.05, 0.2, 1.6)), rgb(60, 54, 46), 0.6)  # the foot, splashed and rotting
    L.shade(1 - L.rect(0.012, 0.012, L.wm - 0.012, L.hm - 0.012, 1.0), 0.4)


def paint_towerfar(L):
    """One face of the windpump's tower for the far twin: legs, girts and braces, cut out."""
    galv(L, 0.2)
    L.col = L.col * 0.8
    L.a[:] = 0
    lv = [0.0, 1.9, 3.7, 5.3, 6.5, 7.0]
    w = L.wm
    segs = [((0.03, 0), (0.03, L.hm)), ((w - 0.03, 0), (w - 0.03, L.hm))]
    for a, b in zip(lv, lv[1:]):
        segs += [((0, b), (w, b)), ((0.03, a), (w - 0.03, b)), ((w - 0.03, a), (0.03, b))]
    L.a = np.clip(L.lines(segs[:2], 0.11, 0.0) + L.lines(segs[2:], 0.07, 0.0), 0, 1)


def paint_wheelfar(L):
    """The windpump's wheel face on for the far twin: eighteen blades between two rims, cut out."""
    galv(L, 0.15)
    c = L.wm / 2
    d, th = np.hypot(L.X - c, L.Y - c), np.arctan2(L.Y - c, L.X - c)
    bl = ((th * 18 / (2 * math.pi)) % 1.0 < 0.74) & (d > 0.36) & (d < 1.19)
    L.col = L.col * (0.75 + 0.25 * ((th * 18 / (2 * math.pi)) % 1.0))[..., None]
    L.a = (bl | (np.abs(d - 1.1) < 0.03) | (np.abs(d - 0.42) < 0.03) | (d < 0.12)).astype(np.float32)


def paint():
    atl = Atlas(ATLAS)
    # --- straw
    L = Lay(1.36, 1.2, 144, 5101)
    paint_bale_side(L)
    atl.add("bside", L)
    L = Lay(1.3, 1.3, 128, 5102)
    paint_bale_end(L)
    atl.add("bend", L)
    for key, w, h, seed in (("sqtop", 1.0, 0.5, 5103), ("sqside", 1.0, 0.42, 5104), ("sqend", 0.5, 0.42, 5105)):
        L = Lay(w, h, 128, seed)
        paint_sq(L, key[2:])
        atl.add(key, L)
    L = Lay(0.5, 0.3, 128, 5106)
    paint_wisps(L, 16, 0.08, 0.28, 0.55)
    atl.add("wisps", L)
    L = Lay(0.6, 0.14, 128, 5107)
    paint_wisps(L, 26, 0.05, 0.13, 0.22, width=0.007)
    atl.add("stubble", L)
    # --- stone: the borie's dry limestone, the mill's rubble and render (below and above), worked limestone,
    #     grey field stone for footings and packing, the standing stones' gneiss
    L = Lay(2.2, 1.5, 110, 5201)
    paint_lime(L)
    atl.add("lime", L)
    for key, hm, seed in (("towerA", 3.36, 5202), ("towerB", 3.02, 5203)):
        L = Lay(4.08, hm, 64, seed)
        paint_tower(L, key == "towerB")
        atl.add(key, L)
    L = Lay(1.0, 0.5, 72, 5204)
    paint_dressed(L)
    atl.add("dressed", L)
    L = Lay(1.6, 0.5, 80, 5205)
    drystone(L, 0.17, 0.34, GREYSTONE, rgb(34, 32, 28), joint=0.012, r=0.05, bulge=0.02, jh=0.45, jw=0.6, wob=0.015, tone=0.16, deep=0.04)
    crusts(L, 0.8)
    L.tint(smoothstep(0.3, 0.0, L.Y) * smoothstep(-0.8, 1.0, L.noise(0.1, beta=1.8)), ALGAE * 0.9, 0.5)
    L.tint(smoothstep(0.9, 1.8, L.noise(0.2, beta=2.2)), rgb(60, 80, 36), 0.55)  # moss
    atl.add("field", L)
    L = Lay(1.35, 3.1, 88, 5206)
    paint_menhir(L)
    atl.add("menhir", L)
    L = Lay(1.3, 0.3, 80, 5207)  # one stone's face: a lintel, a stone on a lid
    big = L.noise(0.4, beta=2.0)
    L.put(ONE(L), mix(LIME[3], LIME[2], np.clip(0.5 + 0.3 * big + 0.2 * L.noise(0.05, beta=1.6), 0, 1)), 0.004 * L.noise(0.1, beta=2.2) + 0.001 * L.noise(0.01, beta=1.0), 0.88, 1.0)
    L.tint(smoothstep(-0.4, 1.3, L.noise(0.3, beta=2.2)), rgb(124, 122, 114), 0.45)
    L.shade(bb.cracks(L, 3, 0.25, 0.003, 0.3), 0.4, 0.3)
    crusts(L, 0.9)
    atl.add("slab", L)
    L = Lay(0.6, 0.4, 80, 5208)  # a field stone, grey, mossed: the packing at a standing stone's foot
    tp.granite(L, 0.45, 0.8, 0.2, low=0.6)
    atl.add("cobble", L)
    # --- timber: boards, a round pole (the grain up the region), a sawn beam (along it), end grain; the mill's
    #     cap, door and shutter; the boathouse's window
    L = Lay(2.1, 3.6, 80, 5301)
    grey_boards(L)
    atl.add("boards", L)
    L = Lay(0.25, 2.4, 96, 5302)
    grey_wood(L, False, 0.0, 0.25, 4, 8)
    atl.add("pole", L)
    L = Lay(2.4, 0.3, 96, 5303)
    grey_wood(L, True, 0.03, 0.15, 5, 8)
    atl.add("beam", L)
    L = Lay(0.2, 0.2, 96, 5304)
    bb.end_grain(L, GREY_D, GREY_L * 1.05, 9)
    L.tint(smoothstep(-0.5, 1.2, L.noise(0.05, beta=2.0)), SILVER, 0.4)
    atl.add("endg", L)
    L = Lay(2.0, 1.75, 72, 5305)
    paint_capwood(L)
    atl.add("capwood", L)
    L = Lay(1.0, 2.0, 72, 5306)
    paint_leaf(L, rgb(98, 128, 144), 0.2, 0.3, (0.4, 1.6))
    atl.add("door", L)
    L = Lay(0.46, 0.75, 72, 5307)
    paint_leaf(L, rgb(98, 128, 144), 0.153, 0.5, (0.15, 0.6))
    atl.add("shutter", L)
    L = Lay(0.7, 0.7, 72, 5308)
    painted(L, rgb(206, 202, 190), False, 0.4, 0.5)
    bb.window(L, 0.07, 0.07, 0.63, 0.63, rgb(200, 196, 184), fw=0.045, nx=2, ny=2, sky=0.8)
    L.tint(smoothstep(0.5, 1.6, L.noise(0.05, 0.3, 1.6)), rgb(84, 80, 72), 0.3)
    atl.add("win", L)
    L = Lay(0.12, 0.12, 128, 5309)
    L.put(ONE(L), np.asarray(rgb(13, 12, 11), np.float32) * (1 + 0.3 * L.noise(0.03, beta=1.5))[..., None], 0.0, 0.95, 0.5)
    atl.add("dark", L)
    # --- the boathouse's turf, and grass standing on it
    L = Lay(2.3, 1.6, 64, 5401)
    paint_turf(L)
    atl.add("turf", L)
    L = Lay(0.6, 0.3, 128, 5402)
    paint_wisps(L, 22, 0.1, 0.28, 0.3, cols=(rgb(120, 136, 62), rgb(88, 108, 44), rgb(190, 178, 112), rgb(60, 80, 34)), width=0.007)
    atl.add("grass", L)
    # --- the hives
    for i, (c, wr) in enumerate(zip(HIVE_COLS, HIVE_WEAR)):
        L = Lay(HIVE["w"] + HIVE["d"], HIVE["brood"] + HIVE["sup"], 128, 5501 + i)
        paint_hive(L, c, wr, (4, 7, 2, 11, 5, 9)[i])
        atl.add("hive%d" % i, L)
    L = Lay(0.56, 0.56, 96, 5510)
    galv(L, 0.35)
    L.tint(smoothstep(0.3, 1.5, L.noise(0.12, beta=2.2)), rgb(96, 92, 80), 0.3)
    L.shade(1 - L.rect(0.02, 0.02, 0.54, 0.54, 2.0), 0.25)
    atl.add("lid", L)
    L = Lay(0.44, 0.22, 110, 5511)
    sp = L.noise(0.006, beta=0.4)
    L.put(ONE(L), np.asarray(rgb(142, 140, 134), np.float32) * (1 + 0.1 * L.noise(0.1, beta=2.0) + 0.07 * sp)[..., None], 0.002 * sp, 0.92, 1.0)
    L.shade(smoothstep(1.2, 2.0, sp), 0.35, 0.3)
    L.tint(smoothstep(0.0, 1.4, L.noise(0.1, beta=2.0)), ALGAE, 0.3)
    L.tint(smoothstep(0.1, 0.0, L.Y), SOIL, 0.6)
    atl.add("block", L)
    # --- the boats
    atl.add("hull0", paint_hull("tar", 5601))
    atl.add("hull1", paint_hull("paint", 5602))
    atl.add("sheer0", paint_sheer("tar", 5603))
    atl.add("sheer1", paint_sheer("paint", 5604))
    L = Lay(2.1, 0.8, 100, 5605)
    paint_inside(L)
    atl.add("inside", L)
    L = Lay(0.06, 0.5, 128, 5606)
    tw = np.sin((L.Y + 0.8 * L.X) * 2 * math.pi / 0.022)
    L.put(ONE(L), mix(rgb(120, 104, 74), rgb(190, 172, 130), 0.5 + 0.5 * tw), 0.002 * tw, 0.9, 1.0)
    L.tint(smoothstep(0.25, 0.1, L.Y), rgb(70, 84, 50), 0.7)
    atl.add("rope", L)
    # --- the mill's sails
    L = Lay(CLOTH["wm"], CLOTH["hm"], CLOTH["ppm"], 5701)
    sailcloth(L, [yb - CLOTH["y0"] for yb in SAIL_BARS])
    atl.add("cloth", L)
    L = Lay(SCARD["wm"], SCARD["hm"], SCARD["ppm"], 5702)
    paint_sailcard(L, 5702)
    atl.add("sailcard", L)
    # --- the windpump's steel
    L = Lay(0.5, 1.0, 96, 5801)
    galv(L, 0.3, 0.6)
    atl.add("galv", L)
    L = Lay(1.07, 1.25, 80, 5802)
    paint_corr(L)
    atl.add("corr", L)
    L = Lay(1.2, 1.0, 72, 5803)
    galv(L, 0.25)
    L.tint(smoothstep(0.85, 0.95, L.X / L.wm), rgb(150, 58, 44), 0.55)  # a red tip, mostly gone
    L.tint(L.discs([(0.08, y, 0.012) for y in (0.2, 0.5, 0.8)] + [(0.5, y, 0.012) for y in (0.12, 0.88)], 3.0), RUST, 0.8)
    L.tint(smoothstep(0.5, 1.6, L.noise(0.03, 0.4, 1.5)), RUST, 0.3)
    atl.add("vane", L)
    L = Lay(0.5, 0.5, 64, 5804)
    L.put(ONE(L), mix(rgb(30, 42, 34), rgb(58, 74, 56), smoothstep(-1, 1, L.noise(0.2, beta=2.2))), 0.0, 0.12, 1.0)
    L.tint(smoothstep(0.9, 1.6, L.noise(0.06, beta=1.6)), rgb(96, 120, 60), 0.6)  # weed on it
    atl.add("water", L)
    L = Lay(1.6, 7.0, 28, 5805)
    paint_towerfar(L)
    atl.add("towerfar", L)
    L = Lay(2.4, 2.4, 36, 5806)
    paint_wheelfar(L)
    atl.add("wheelfar", L)
    # --- the cod
    L = Lay(0.6, 0.78, 150, 5901)
    paint_fish(L)
    atl.add("fish", L)
    F = Lay(4.8, 0.78, 27, 5902)  # 4.8 m of them in a row, for the far twin
    bw = F.w // 8
    for arr, name in ((L.col, "col"), (L.a, "a")):
        small = np.asarray(Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).resize((bw, F.h), Image.BOX), np.float32) / 255.0
        row = np.concatenate([small if k % 2 == 0 else small[:, ::-1] for k in range(8)], 1)
        pad = F.w - row.shape[1]
        row = np.concatenate([row, row[:, :pad]], 1) if pad > 0 else row
        setattr(F, name, row)
    F.a = (F.a > 0.3).astype(np.float32)
    atl.add("fishrow", F)
    return atl


# ----------------------------------------------------------------------------------------------
# the bales
# ----------------------------------------------------------------------------------------------
def sheet(m, reg, G, U, Vv, out, two=False):
    """A smooth sheet through the grid of points G[row][col], the region's (u, v) given for each column and row."""
    G = np.array(G, float)
    nr, nc = G.shape[:2]
    N = np.zeros_like(G)
    for i in range(nr):
        for j in range(nc):
            du = G[i, min(j + 1, nc - 1)] - G[i, max(j - 1, 0)]
            dv = G[min(i + 1, nr - 1), j] - G[max(i - 1, 0), j]
            k = unit(np.cross(du, dv))
            N[i, j] = k if np.dot(k, out) >= 0 else -k
    for i in range(nr - 1):
        for j in range(nc - 1):
            idx = ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))
            pts, uv, nn = [G[a, b] for a, b in idx], [reg.uv(U[b], Vv[a]) for a, b in idx], [N[a, b] for a, b in idx]
            m.poly(pts, uv, out, nn)
            if two:
                m.poly(pts, uv, -np.asarray(out, float), [-k for k in nn])


def bale_round(R, far=False):
    m = Mesh(5100)
    rng = np.random.default_rng(5110)
    n, rep = (12, 4) if far else (18, 3)
    rx, ry, cy, hw, drop = 0.665, 0.66, 0.66, 0.60, 0.124

    def pt(a, k, z):
        x, y = k * rx * math.sin(a), cy - k * ry * math.cos(a)
        if y < 0.12:  # sagged flat where it lies
            y = 0.12 - (0.12 - y) * 0.3
        return V(x, y - drop, z)
    zs = ((-hw, 0.97), (hw, 0.97)) if far else ((-hw, 0.955), (-hw + 0.06, 1.0), (0.0, 1.012), (hw - 0.06, 1.0), (hw, 0.955))
    secs = [[pt(2 * math.pi * j / n, k, z) for j in range(n)] for z, k in zs]
    loft(m, R["bside"], secs, True, rep=rep, fit=True)
    be = R["bend"]
    c0 = be.wm / 2
    for s, sec in ((-1, secs[0]), (1, secs[-1])):
        T = lambda p: be.uv(c0 + s * p[0] * 0.98, c0 + (p[1] + drop - cy) * 0.98)  # noqa: E731
        Z = V(0, 0, s)
        if far:
            m.poly(sec, [T(p) for p in sec], Z)
            continue
        mid = [pt(2 * math.pi * j / n, 0.5, s * (hw + 0.03)) for j in range(n)]
        cen = V(0, cy - drop - 0.01, s * (hw + 0.045))
        for j in range(n):
            j1 = (j + 1) % n
            ro = [unit(V(p[0], p[1] - cy + drop, 0)) for p in (sec[j], sec[j1])]
            m.poly([sec[j], sec[j1], mid[j1], mid[j]], [T(sec[j]), T(sec[j1]), T(mid[j1]), T(mid[j])], Z,
                   [unit(Z + 0.4 * ro[0]), unit(Z + 0.4 * ro[1]), unit(Z + 0.1 * ro[1]), unit(Z + 0.1 * ro[0])])
            m.poly([mid[j], mid[j1], cen], [T(mid[j]), T(mid[j1]), T(cen)], Z, [unit(Z + 0.1 * ro[0]), unit(Z + 0.1 * ro[1]), Z])
    lo = min(v[1] for v in m.verts)  # (it lies 5 cm into the stubble)
    m.verts = [(x, y - 0.05 - lo, z) for x, y, z in m.verts]
    if far:
        return m
    st, wi = R["stubble"], R["wisps"]
    for sx in (-1, 1):  # the stubble it lies in, and what the baler dropped
        for z in (-0.38, 0.02, 0.4):
            x, zz, ln = sx * (0.36 + rng.uniform(0, 0.12)), z + rng.uniform(-0.05, 0.05), rng.uniform(0.22, 0.3)
            a, b = V(x, -0.05, zz - ln), V(x + sx * rng.uniform(-0.05, 0.05), -0.05, zz + ln)
            card(m, st, a, b, b + V(sx * 0.04, 0.15, 0), a + V(sx * 0.04, 0.15, 0))
    for s in (-1, 1):
        for x in (-0.3, 0.28):
            xx, z = x + rng.uniform(-0.05, 0.05), s * (hw + 0.07 + rng.uniform(0, 0.08))
            a, b = V(xx - 0.26, -0.05, z), V(xx + 0.26, -0.05, z + rng.uniform(-0.06, 0.06))
            card(m, wi, a, b, b + V(0, 0.3, s * 0.06), a + V(0, 0.3, s * 0.06))
        xx, y = rng.uniform(-0.25, 0.25), rng.uniform(0.55, 0.95)  # a wisp hanging out of the end
        a, b = V(xx - 0.2, y, s * (hw + 0.035)), V(xx + 0.2, y, s * (hw + 0.035))
        card(m, wi, a, b, b + V(0, -0.26, s * 0.07), a + V(0, -0.26, s * 0.07))
    return m


SQ = dict(l=1.0, w=0.50, h=0.42)


def sq_bale(R, seed, far=False):
    """One small bale about its own middle, its length along x, the string faces up and down."""
    m = Mesh(seed)
    w, h = SQ["w"], SQ["h"]
    xs, sc = ([-0.5, 0.5], [0.97, 0.97]) if far else ([-0.5, -0.47, -0.16, 0.16, 0.47, 0.5], [0.92, 1.0, 1.025, 1.02, 1.0, 0.92])
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]  # (z, y), round from the foot
    for f in range(4):
        if far and f == 0:
            continue
        (za, ya), (zb, yb) = corners[f], corners[(f + 1) % 4]
        reg, wd = (R["sqtop"], w) if f % 2 == 0 else (R["sqside"], h)
        fn = V(0, (ya + yb) / 2, (za + zb) / 2)
        for i in range(len(xs) - 1):
            pts, uvs, nn = [], [], []
            for ii, (zc, yc), vv in ((i, (za, ya), 0.0), (i + 1, (za, ya), 0.0), (i + 1, (zb, yb), wd), (i, (zb, yb), wd)):
                pts.append(V(xs[ii], yc * h / 2 * sc[ii], zc * w / 2 * sc[ii]))
                uvs.append(reg.uv(xs[ii] + 0.5, vv))
                nn.append(unit(fn + 0.45 * unit(V(0, yc, zc)) + (V(0.5 * np.sign(xs[ii]), 0, 0) if ii in (0, len(xs) - 1) else 0)))
            m.poly(pts, uvs, fn, nn)
    en = R["sqend"]
    for i, s in ((0, -1), (len(xs) - 1, 1)):
        pts = [V(xs[i], yc * h / 2 * sc[i], zc * w / 2 * sc[i]) for zc, yc in corners]
        m.poly(pts, [en.uv((zc * 0.5 + 0.5) * w, (yc * 0.5 + 0.5) * h) for zc, yc in corners], V(s, 0, 0), [unit(V(s, 0, 0) + 0.45 * unit(V(0, yc, zc))) for zc, yc in corners])
    return m


def bales_square(R, far=False):
    m = Mesh(5150)
    rng = np.random.default_rng(5151)
    h, sink = SQ["h"], 0.03
    for k, (x, y, z, yaw, roll) in enumerate(((-0.53, h / 2, 0.0, 0.03, 0.0), (0.53, h / 2, 0.02, -0.05, 0.0), (0.04, 1.5 * h - 0.012, -0.01, 0.13, 0.03))):
        into(m, sq_bale(R, 5152 + k, far), rot_y(yaw) @ rot_x(roll), (x, y - sink, z))
    lo = min(v[1] for v in m.verts)
    m.verts = [(x, y - sink - lo, z) for x, y, z in m.verts]
    if not far:
        for s in (-1, 1):
            for x in (-0.6, 0.45):
                xx, z = x + rng.uniform(-0.1, 0.1), s * (0.27 + rng.uniform(0, 0.05))
                a, b = V(xx - 0.25, -sink, z), V(xx + 0.25, -sink, z)
                card(m, R["wisps"], a, b, b + V(0, 0.26, s * 0.08), a + V(0, 0.26, s * 0.08))
        a, b = V(-0.3, 2 * h - sink - 0.04, 0.262), V(0.2, 2 * h - sink - 0.04, 0.262)  # a flake pulled out of the top one
        card(m, R["wisps"], a, b, b + V(0, -0.24, 0.05), a + V(0, -0.24, 0.05))
    return m


# ----------------------------------------------------------------------------------------------
# the mill and its sails
# ----------------------------------------------------------------------------------------------
MILL = dict(r0=2.60, r1=2.20, h=5.95, cap_r=2.46, cap_y=5.86, apex=8.30, az=math.radians(73.125), yd=(0.2, 2.2))


def mill_r(y):
    return MILL["r0"] + (MILL["r1"] - MILL["r0"]) * y / MILL["h"]


def pierced(m, reg, c00, c10, c11, c01, uv4, hole, out):
    """A four-sided face with a hole in it (a0, b0, a1, b1: fractions of it across and up); the region goes over
    it from (ua, va) to (ub, vb). Returns the hole's corners."""
    ua, va, ub, vb = uv4
    P = lambda a, b: (c00 * (1 - a) + c10 * a) * (1 - b) + (c01 * (1 - a) + c11 * a) * b  # noqa: E731
    T = lambda a, b: reg.uv(ua + (ub - ua) * a, va + (vb - va) * b)  # noqa: E731
    a0, b0, a1, b1 = hole
    for x0, y0, x1, y1 in ((0, 0, 1, b0), (0, b1, 1, 1), (0, b0, a0, b1), (a1, b0, 1, b1)):
        m.poly([P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)], [T(x0, y0), T(x1, y0), T(x1, y1), T(x0, y1)], out)
    return [P(a0, b0), P(a1, b0), P(a1, b1), P(a0, b1)]


def recess(m, rev, loop, out, depth, back, back_at=None, fit=True):
    """The reveals of an opening (its corners `loop`, anticlockwise from outside: foot left, foot right, head
    right, head left) going `depth` in, and a panel `back` closing it at back_at."""
    inw = -unit(out) * depth
    cen = sum(loop) / len(loop)
    for a, b in zip(loop, loop[1:] + loop[:1]):
        m.quad(rev, a, b, b + inw, a + inw, cen - (a + b) / 2)
    q = [p - unit(out) * (depth if back_at is None else back_at) for p in loop]
    m.quad(back, q[0], q[1], q[2], q[3], out, fit=fit)


def mill_build(R, lod=0):
    m = Mesh(5200)
    rng = np.random.default_rng(5201)
    c = MILL
    n = (32, 16, 8)[lod]
    phase = -math.pi / n  # a side square to +Z
    out, tg = V(math.sin(c["az"]), 0, math.cos(c["az"])), V(math.cos(c["az"]), 0, -math.sin(c["az"]))
    dre, beam, dark = R["dressed"], R["beam"], R["dark"]
    if lod == 0:
        ys = [-FOOT, 0.2, 1.2, 2.2, 3.0, 3.55, 4.4, 5.2, c["h"]]
        jit = 1 + 0.011 * rng.normal(size=(len(ys), n))
        jd, wins = 6, ((5, 3, 0.62), (4, 21, 0.5))  # the door's two sides; the windows' (band, side, how high in it)
        for i in range(len(ys)):
            for j in (jd, jd + 1, jd + 2, 3, 4, 21, 22):
                jit[i, j] = 1.0
        skip = {(1, jd), (1, jd + 1), (2, jd), (2, jd + 1)} | {(b, j) for b, j, _ in wins}
        PA, VA = drum(m, R["towerA"], [(mill_r(y), y) for y in ys[:5]], n, 4, phase=phase, jit=jit[:5], skip=skip)
        PB, VB = drum(m, R["towerB"], [(mill_r(y), y) for y in ys[4:]], n, 4, phase=phase, jit=jit[4:], skip={(b - 4, j) for b, j in skip if b >= 4})
        # the door: its reveals of worked stone, a boarded leaf set back in them, a lintel, a doorstep
        a0, a1, am, b0, b1, bm = PA[1][jd], PA[1][jd + 2], PA[1][jd + 1], PA[3][jd], PA[3][jd + 2], PA[3][jd + 1]
        dp = 0.36
        inw = -out * dp
        m.quad(dre, a0, a0 + inw, b0 + inw, b0, tg)
        m.quad(dre, a1 + inw, a1, b1, b1 + inw, -tg)
        m.poly([b0, bm, b1, b1 + inw, b0 + inw], [dre.uv(0.0, 0.3), dre.uv(0.45, 0.33), dre.uv(0.9, 0.3), dre.uv(0.9, 0.02), dre.uv(0.0, 0.02)], -UP)
        m.poly([a0, am, a1, a1 + inw, a0 + inw], [dre.uv(0.0, 0.3), dre.uv(0.45, 0.33), dre.uv(0.9, 0.3), dre.uv(0.9, 0.02), dre.uv(0.0, 0.02)], UP)
        k = out * (dp - 0.05)
        m.quad(R["door"], a0 - k, a1 - k, b1 - k, b0 - k, out, fit=True)
        mid = (b0 + b1) / 2 - out * 0.03
        bar(m, dre, mid - tg * 0.72 + UP * 0.15, mid + tg * 0.72 + UP * 0.15, 0.2, 0.3, bev=0.012)
        st = Mesh(5202)
        rc = float(np.dot((a0 + a1) / 2, out))
        st.box(dre, (-0.78, -FOOT, rc - 0.25), (0.78, 0.19, rc + 0.5), grain=None, end=dre, skip="-y")
        into(m, st, rot_y(c["az"]))
        # the windows: a shuttered one over towards the sails, a slit round the back
        for b, j, hfrac in wins:
            P_, VS, reg = (PA, VA, R["towerA"]) if b < 4 else (PB, VB, R["towerB"])
            bb_ = b if b < 4 else b - 4
            q = [P_[bb_][j], P_[bb_][j + 1], P_[bb_ + 1][j + 1], P_[bb_ + 1][j]]
            per = n // 4
            ua, ub = reg.wm * (j % per) / per, reg.wm * ((j % per) + 1) / per
            wn = unit(np.cross(q[1] - q[0], q[3] - q[0]))
            wn = wn if np.dot(wn, q[0]) > 0 else -wn
            slit = hfrac < 0.6
            hole = (0.34, 0.2, 0.66, 0.2 + hfrac) if slit else (0.05, 0.12, 0.95, 0.12 + hfrac)
            lp = pierced(m, reg, q[0], q[1], q[2], q[3], (ua, VS[bb_][0], ub, VS[bb_][1]), hole, wn)
            recess(m, dre, lp, wn, 0.3 if slit else 0.26, dark if slit else R["shutter"], None if slit else 0.1)
            if not slit:
                sm = (lp[0] + lp[1]) / 2 + wn * 0.03
                e = unit(lp[1] - lp[0])
                bar(m, dre, sm - e * 0.3 - UP * 0.05, sm + e * 0.3 - UP * 0.05, 0.16, 0.09, bev=0.01)
    else:
        ys = [-FOOT, 3.0, c["h"]]
        drum(m, R["towerA"], [(mill_r(y), y) for y in ys[:2]], n, 4, phase=phase)
        drum(m, R["towerB"], [(mill_r(y), y) for y in ys[1:]], n, 4, phase=phase)
        rc = mill_r(1.2) + 0.02
        o = out * rc
        m.quad(R["door"], o - tg * 0.5 + UP * 0.2, o + tg * 0.5 + UP * 0.2, o + tg * 0.5 + UP * 2.2 - out * 0.12, o - tg * 0.5 + UP * 2.2 - out * 0.12, out, fit=True)
        if lod == 1:
            mid = out * (mill_r(2.35) + 0.03) + UP * 2.35
            bar(m, dre, mid - tg * 0.72, mid + tg * 0.72, 0.2, 0.3, bev=0)
            st = Mesh(5202)
            st.box(dre, (-0.9, -FOOT, rc - 0.3), (0.9, 0.19, rc + 0.6), grain=None, end=dre, skip="-y")
            into(m, st, rot_y(c["az"]))
            aw = -math.pi / 32 + 2 * math.pi * 3.5 / 32  # where the finer model's shuttered window is
            ow, tw = V(math.sin(aw), 0, math.cos(aw)), V(math.cos(aw), 0, -math.sin(aw))
            o = ow * (mill_r(4.0) + 0.015)
            m.quad(R["shutter"], o - tw * 0.2 + UP * 3.7, o + tw * 0.2 + UP * 3.7, o + tw * 0.2 + UP * 4.3 - ow * 0.04, o - tw * 0.2 + UP * 4.3 - ow * 0.04, ow, fit=True)
    r1 = c["r1"]
    if lod == 0:  # the stone course the curb sits on
        drum(m, dre, [(r1, 5.58), (r1 + 0.075, 5.65), (r1 + 0.075, c["h"])], n, n // 2, phase=phase, vcrease=(1,))
    if lod < 2:  # the cap's eave from below
        drum(m, beam, [(r1 + (0.075 if lod == 0 else 0.0), c["h"] if lod == 0 else c["cap_y"] + 0.05), (c["cap_r"], c["cap_y"])], n, n // 4, phase=phase, inside=True)
    cone = [(c["cap_r"], c["cap_y"]), (1.72, 6.66), (0.92, 7.50), (0.13, 8.30)] if lod == 0 else ([(c["cap_r"], c["cap_y"]), (1.3, 7.1), (0.0, 8.42)] if lod == 1 else [(c["cap_r"], c["cap_y"]), (0.0, 8.42)])
    drum(m, R["capwood"], cone, n, max(2, n // 4), phase=phase)
    if lod == 0:
        cap(m, R["endg"], ring(0.13, 8.30, n, phase), UP)
        pole(m, R["pole"], V(0, 8.2, 0), V(0, 8.85, 0), 0.05, 5, caps=(False, True), r1=0.03)
    # the dormer the windshaft comes out of
    if lod < 2:
        x0, ya, yb, zf, yr = 0.44, 6.06, 6.94, 2.44, 7.16
        cw = R["capwood"]
        if lod == 0:
            holed(m, beam, V(-x0, ya, zf), V(1, 0, 0), UP, 2 * x0, yb - ya, [(x0 - 0.21, HUB[1] - ya - 0.21), (x0 + 0.21, HUB[1] - ya - 0.21), (x0 + 0.21, HUB[1] - ya + 0.21), (x0 - 0.21, HUB[1] - ya + 0.21)],
                  V(0, 0, 1), 0.3, dark)
            m.quad(dark, V(-0.21, HUB[1] - 0.21, zf - 0.3), V(0.21, HUB[1] - 0.21, zf - 0.3), V(0.21, HUB[1] + 0.21, zf - 0.3), V(-0.21, HUB[1] + 0.21, zf - 0.3), V(0, 0, 1))
        else:
            m.quad(beam, V(-x0, ya, zf), V(x0, ya, zf), V(x0, yb, zf), V(-x0, yb, zf), V(0, 0, 1))
        m.poly([V(-x0 - 0.08, yb, zf), V(x0 + 0.08, yb, zf), V(0, yr, zf)], [beam.uv(0.1, 0.02), beam.uv(1.1, 0.02), beam.uv(0.6, 0.26)], V(0, 0, 1))
        for s in (-1, 1):
            m.quad(beam, V(s * x0, ya, 1.35), V(s * x0, ya, zf), V(s * x0, yb, zf), V(s * x0, yb, 1.35), V(s, 0, 0))
            m.quad(cw, V(s * (x0 + 0.1), yb - 0.04, zf + 0.08), V(s * (x0 + 0.1), yb - 0.04, 0.95), V(0, yr + 0.01, 0.95), V(0, yr + 0.01, zf + 0.08), V(s * 0.4, 1, 0))
        m.quad(beam, V(-x0, ya, 1.35), V(-x0, ya, zf), V(x0, ya, zf), V(x0, ya, 1.35), -UP)
    # the tail pole, and its two stays from the curb
    a, b = V(0, 6.3, -1.95), V(0, 0.95, -5.0)
    if lod == 2:
        card(m, beam, a - V(0.1, 0, 0), b - V(0.1, 0, 0), b + V(0.1, 0, 0), a + V(0.1, 0, 0), (0.0, 0.1, 1.0, 0.7))
    else:
        bar(m, beam, a, b, 0.17, 0.17, up=V(0, 1, 1), bev=0.012 if lod == 0 else 0, end=R["endg"], caps=(False, True))
        if lod == 0:
            for s in (-1, 1):
                bar(m, beam, V(s * 1.75, 5.95, -1.6), a + (b - a) * 0.5 + V(s * 0.06, 0, 0), 0.09, 0.09, bev=0, caps=(False, False))
            bar(m, beam, b + V(-0.45, 0.12, 0.05), b + V(0.45, 0.12, 0.05), 0.07, 0.07, bev=0, end=R["endg"])  # the bar they push on
    return m


def sail_one(R, lod, k):
    """One sail in its own frame: the stock up +Y from the hub, the cloth's face to +Z, its wide side to +X."""
    m = Mesh(5300 + k)
    rng = np.random.default_rng(5310 + k)
    c = SAIL
    sw, st = c["stock"]
    beam = R["beam"]
    sc = R["sailcard"]
    cx, cy = SCARD["x0"], SCARD["y0"]
    if lod == 2:
        card(m, sc, V(cx, cy, 0), V(cx + sc.wm, cy, 0), V(cx + sc.wm, cy + sc.hm, 0), V(cx, cy + sc.hm, 0))
        if k < 2:  # the stock's middle, through the hub to the sail opposite
            card(m, beam, V(-sw / 2, -cy, 0), V(-sw / 2, cy, 0), V(sw / 2, cy, 0), V(sw / 2, -cy, 0), (0.0, 0.2, 0.9, 0.7))
        return m
    bar(m, beam, V(0, -0.3, 0), V(0, c["len"], 0), sw, st, up=V(0, 0, 1), bev=0, caps=(False, True), end=R["endg"])
    if lod == 1:
        z = st / 2 + 0.005
        card(m, sc, V(cx, cy, z), V(cx + sc.wm, cy, z), V(cx + sc.wm, cy + sc.hm, z), V(cx, cy + sc.hm, z))
        return m
    for y in SAIL_BARS:
        bar(m, beam, V(-c["lead"], y, 0), V(c["trail"], y, 0), 0.05, 0.04, up=V(0, 0, 1), bev=0, caps=(False, False))
    for x in (-c["lead"], c["trail"]):
        bar(m, beam, V(x, c["y0"] - 0.04, 0.004), V(x, SAIL_BARS[-1] + 0.04, 0.004), 0.05, 0.045, up=V(0, 0, 1), bev=0, caps=(False, False))
    cl = R["cloth"]
    rows, G = 5, []
    for i in range(rows):
        t = i / (rows - 1)
        y = c["cy0"] + (c["cy1"] - c["cy0"]) * t
        w = c["cw0"] + (c["cw1"] - c["cw0"]) * t
        G.append([V(c["cx0"] + w * f, y, 0.028 + 0.03 * math.sin(math.pi * f) * (0.5 + 0.5 * math.sin(math.pi * t)) + 0.012 * rng.normal() * (0 < f < 1)) for f in (0.0, 0.5, 1.0)])
    for i in range(rows - 1):
        for j in range(2):
            q = [G[i][j], G[i][j + 1], G[i + 1][j + 1], G[i + 1][j]]
            uv = [cl.uv(p[0] - CLOTH["x0"], p[1] - CLOTH["y0"]) for p in q]
            nn = unit(np.cross(q[1] - q[0], q[3] - q[0]) + np.cross(q[2] - q[1], q[0] - q[1]))
            nn = nn if nn[2] > 0 else -nn
            m.poly(q, uv, nn)
            m.poly(q, uv, -nn)
    return m


def sails_build(R, lod=0):
    m = Mesh(5300)
    for k in range(4):
        into(m, sail_one(R, lod, k), rot_z(math.radians(22 + 90 * k)) @ rot_y(math.radians(12)), (0, 0, 0.17 if k % 2 else 0.0))
    if lod < 2:  # the windshaft's head, the stocks through it
        m.cyl(R["beam"], V(0, 0, -0.62), V(0, 0, 0.34), 0.185, 0.17, 8 if lod == 0 else 6, end=R["endg"], caps=(False, True))
    return m


# ----------------------------------------------------------------------------------------------
# the borie
# ----------------------------------------------------------------------------------------------
BORIE = [(2.12, -FOOT), (2.12, 0.05), (2.08, 0.65), (2.02, 1.25), (1.90, 1.55), (1.79, 1.58), (1.60, 1.95), (1.42, 2.28), (1.31, 2.31), (1.08, 2.60),
         (0.80, 2.85), (0.50, 3.03), (0.30, 3.13), (0.35, 3.16), (0.33, 3.23), (0.0, 3.25)]
BORIE_MID = [(2.12, -FOOT), (2.12, 0.05), (2.02, 1.25), (1.86, 1.57), (1.60, 1.95), (1.38, 2.3), (1.08, 2.60), (0.50, 3.03), (0.0, 3.25)]
BORIE_FAR = [(2.12, -FOOT), (1.92, 1.55), (1.08, 2.62), (0.0, 3.25)]


def borie_build(R, lod=0):
    m = Mesh(5400)
    rng = np.random.default_rng(5401)
    lime, dark, slab = R["lime"], R["dark"], R["slab"]
    n = (18, 12, 6)[lod]
    prof = (BORIE, BORIE_MID, BORIE_FAR)[lod]
    phase = -math.pi / n  # a side square to +Z: the doorway's
    if lod == 0:
        jit = 1 + 0.02 * rng.normal(size=(len(prof), n))
        jit[:5, 0:2] = 1.0
        P, _ = drum(m, lime, prof, n, 6, phase=phase, jit=jit, skip={(1, 0), (2, 0)}, vcrease=(4, 5, 7, 8, 12, 13, 14))
        c00, c10, c11, c01 = P[1][0], P[1][1], P[3][1], P[3][0]
        zb = 1.1
        back = lambda p: V(p[0], p[1], zb)  # noqa: E731
        band(m, lime, c00, back(c00), c01, back(c01), V(1, 0, 0))
        band(m, lime, back(c10), c10, back(c11), c11, V(-1, 0, 0))
        m.quad(slab, c01, c11, back(c11), back(c01), -UP)
        m.quad(dark, c00, c10, back(c10), back(c00), UP)
        m.quad(dark, back(c00), back(c10), back(c11), back(c01), V(0, 0, 1))
        m.box(slab, (-0.66, 1.25, 1.5), (0.66, 1.47, 2.035), grain="x", end=slab)  # the lintel
        for _ in range(7):  # stones fallen or left at its foot
            a = rng.uniform(0.6, 5.7)
            r = rng.uniform(2.2, 2.75)
            lump(m, slab, V(r * math.sin(a), 0.0, r * math.cos(a)), rng.uniform(0.12, 0.26), rng.uniform(0.1, 0.2), rng)
    else:
        drum(m, lime, prof, n, 6, phase=phase)
        rz = 2.12 * math.cos(math.pi / n) + 0.02
        m.quad(dark, V(-0.36, 0.0, rz), V(0.36, 0.0, rz), V(0.36, 1.25, rz - 0.1), V(-0.36, 1.25, rz - 0.1), V(0, 0, 1))
        if lod == 1:
            m.box(slab, (-0.66, 1.25, 1.5), (0.66, 1.47, rz + 0.03), grain="x", end=slab)
    return m


# ----------------------------------------------------------------------------------------------
# the hives
# ----------------------------------------------------------------------------------------------
HIVES_X0, HIVES_DX, RAIL_TOP = -1.45, 0.58, 0.305
HIVE_EXTRA = {1: 3, 4: 0}  # the hives with a second super on, and whose colour it is


def hive_body(m, reg, ya, yb, va, vb):
    w, d = HIVE["w"], HIVE["d"]
    hw, hd = w / 2, d / 2
    T = reg.uv
    m.poly([V(-hw, ya, hd), V(hw, ya, hd), V(hw, yb, hd), V(-hw, yb, hd)], [T(0, va), T(w, va), T(w, vb), T(0, vb)], V(0, 0, 1))
    m.poly([V(hw, ya, hd), V(hw, ya, -hd), V(hw, yb, -hd), V(hw, yb, hd)], [T(w, va), T(w + d, va), T(w + d, vb), T(w, vb)], V(1, 0, 0))
    m.poly([V(-hw, ya, -hd), V(-hw, ya, hd), V(-hw, yb, hd), V(-hw, yb, -hd)], [T(w + d, va), T(w, va), T(w, vb), T(w + d, vb)], V(-1, 0, 0))
    m.poly([V(hw, ya, -hd), V(-hw, ya, -hd), V(-hw, yb, -hd), V(hw, yb, -hd)], [T(w + 0.035, va), T(w + 0.035 + w, va), T(w + 0.035 + w, vb), T(w + 0.035, vb)], V(0, 0, -1))


def hive_one(R, i, rng):
    m = Mesh(5500 + i)
    w, d, hb, hs = HIVE["w"], HIVE["d"], HIVE["brood"], HIVE["sup"]
    fl = 0.05
    m.box(R["beam"], (-w / 2 - 0.012, 0, -d / 2 - 0.012), (w / 2 + 0.012, fl, d / 2 + 0.08), grain="x", skip="-y")  # the floor, its landing board
    hive_body(m, R["hive%d" % i], fl, fl + hb + hs, 0.0, hb + hs)
    top = fl + hb + hs
    if i in HIVE_EXTRA:
        hive_body(m, R["hive%d" % HIVE_EXTRA[i]], top, top + hs, hb, hb + hs)
        top += hs
    m.box(R["lid"], (-w / 2 - 0.028, top - 0.025, -d / 2 - 0.028), (w / 2 + 0.028, top + 0.08, d / 2 + 0.028), grain="x", skip="-y")
    lump(m, R["slab"], V(rng.uniform(-0.08, 0.08), top + 0.08, rng.uniform(-0.1, 0.1)), rng.uniform(0.075, 0.11), rng.uniform(0.06, 0.1), rng, sink=0.0)
    return m, top + 0.08


def hives_build(R, far=False):
    m = Mesh(5500)
    rng = np.random.default_rng(5520)
    w, d, hb, hs = HIVE["w"], HIVE["d"], HIVE["brood"], HIVE["sup"]
    if far:
        for i in range(6):
            x, reg = HIVES_X0 + HIVES_DX * i, R["hive%d" % i]
            y0, y1 = 0.0, RAIL_TOP + 0.05 + hb + hs + (hs if i in HIVE_EXTRA else 0) + 0.08
            for s in (1, -1):
                m.poly([V(x - s * w / 2, y0, s * d / 2), V(x + s * w / 2, y0, s * d / 2), V(x + s * w / 2, y1, s * d / 2), V(x - s * w / 2, y1, s * d / 2)],
                       [reg.uv(0, 0), reg.uv(w, 0), reg.uv(w, hb + hs), reg.uv(0, hb + hs)], V(0, 0, s))
            m.quad(R["lid"], V(x - w / 2, y1, d / 2), V(x + w / 2, y1, d / 2), V(x + w / 2, y1, -d / 2), V(x - w / 2, y1, -d / 2), UP)
            if i in (0, 5):
                s = -1 if i == 0 else 1
                m.poly([V(x + s * w / 2, y0, d / 2), V(x + s * w / 2, y0, -d / 2), V(x + s * w / 2, y1, -d / 2), V(x + s * w / 2, y1, d / 2)],
                       [reg.uv(w, 0), reg.uv(w + d, 0), reg.uv(w + d, hb + hs), reg.uv(w, hb + hs)], V(s, 0, 0))
        return m
    for x in (-1.42, -0.02, 1.40):  # concrete blocks on edge
        m.box(R["block"], (x - 0.1, -FOOT, -0.22), (x + 0.1, 0.215, 0.22), grain=None, end=R["block"], skip="-y")
    for s, dz, dy in ((-1, 0.0, 0.0), (1, 0.015, 0.004)):  # two rails on them
        bar(m, R["beam"], V(-1.74, 0.26, s * 0.15 + dz), V(1.74, 0.26 + dy, s * 0.15 - dz), 0.07, 0.09, bev=0.005, end=R["endg"])
    for i in range(6):
        t, _ = hive_one(R, i, rng)
        into(m, t, rot_y(rng.uniform(-0.1, 0.1)) @ rot_z(rng.uniform(-0.012, 0.012)), (HIVES_X0 + HIVES_DX * i + rng.uniform(-0.025, 0.025), RAIL_TOP, rng.uniform(-0.025, 0.025)))
    for x in (-1.5, -0.6, 0.5, 1.35):  # grass nobody strims under the stand
        for s in (-1, 1):
            xx, z = x + rng.uniform(-0.15, 0.15), s * (0.24 + rng.uniform(0, 0.06))
            a, b = V(xx - 0.3, -0.02, z), V(xx + 0.3, -0.02, z + rng.uniform(-0.05, 0.05))
            card(m, R["grass"], a, b, b + V(0, 0.3, s * 0.05), a + V(0, 0.3, s * 0.05))
    return m


# ----------------------------------------------------------------------------------------------
# the fish rack
# ----------------------------------------------------------------------------------------------
RACK = dict(xs=(-2.4, 0.0, 2.4), half=1.5, top=3.0, rails=(2.3, 1.6), l=2.75, ridge=3.075)


def rack_z(y):
    return RACK["half"] * (1 - y / RACK["top"])


def rack_build(R, far=False):
    m = Mesh(5600)
    rng = np.random.default_rng(5601)
    pl, fish, endg = R["pole"], R["fish"], R["endg"]
    c = RACK
    lines = [(c["ridge"], 0.0, 0.05)] + [(y, s * (rack_z(y) + 0.115), 0.045) for y in c["rails"] for s in (-1, 1)]  # (height, z, radius) of each pole the fish hang on
    if far:
        for x in c["xs"]:
            for s in (-1, 1):
                a, b = V(x, -FOOT, s * rack_z(-FOOT)), V(x, 3.25, s * rack_z(3.25))
                card(m, pl, a - V(0.07, 0, 0), a + V(0.07, 0, 0), b + V(0.07, 0, 0), b - V(0.07, 0, 0), (0.1, 0.0, 0.7, 1.0))
        fr = R["fishrow"]
        for y, z, r in lines:
            card(m, fr, V(-2.4, y + 0.06 - 0.78, z), V(2.4, y + 0.06 - 0.78, z), V(2.4, y + 0.06, z), V(-2.4, y + 0.06, z))
        return m
    for x in c["xs"]:  # three pairs of legs, crossed and lashed under the ridge pole, a tie across each
        for s in (-1, 1):
            pole(m, pl, V(x + s * 0.06, -FOOT, s * rack_z(-FOOT)), V(x + s * 0.06, 3.3, s * rack_z(3.3)), 0.068, 5, caps=(False, True), end=endg, r1=0.05)
        pole(m, pl, V(x - 0.17, 1.5, -rack_z(1.5) - 0.2), V(x - 0.17, 1.53, rack_z(1.5) + 0.2), 0.045, 5, caps=(True, True), end=endg)
    for y, z, r in lines:
        dy = rng.uniform(-0.02, 0.02)
        pole(m, pl, V(-c["l"] - rng.uniform(0, 0.15), y + dy, z), V(c["l"] + rng.uniform(0, 0.15), y - dy, z), r, 5, caps=(True, True), end=endg, r1=r * 0.85)
    pole(m, pl, V(-2.3, 0.25, -rack_z(0.25) - 0.13), V(-0.1, 2.25, -rack_z(2.25) - 0.13), 0.04, 5)  # a brace against the wind
    for y, z, r in lines:
        for xa in c["xs"][:-1]:
            for k in range(7):
                if rng.uniform() < 0.07:
                    continue
                x = xa + 0.3 + 0.3 * k + rng.uniform(-0.02, 0.02)
                for s in (-1, 1):  # a pair tied tail to tail over the pole: one hangs each side of it
                    u0 = 0.5 * rng.integers(0, 2)
                    fr = (u0, 0.0, u0 + 0.5, 1.0) if rng.uniform() < 0.5 else (u0 + 0.5, 0.0, u0, 1.0)
                    yaw, top = rng.normal(0, 0.22), y + r + 0.04 + rng.uniform(-0.01, 0.01)
                    e = V(math.cos(yaw), 0, math.sin(yaw)) * 0.15
                    o = V(x, top, z + s * (r + 0.012))
                    sway = V(0, 0, s * rng.uniform(0.0, 0.05))
                    card(m, fish, o - e - UP * 0.78 + sway, o + e - UP * 0.78 + sway, o + e, o - e, fr)
    return m


# ----------------------------------------------------------------------------------------------
# the boats
# ----------------------------------------------------------------------------------------------
BOATS = {
    0: dict(xs=[-1.92, -1.66, -1.2, -0.62, 0.0, 0.62, 1.2, 1.68, 1.96], hb=[0.0, 0.30, 0.55, 0.68, 0.72, 0.68, 0.54, 0.28, 0.0],
            yk=[0.24, 0.03, -0.03, -0.045, -0.05, -0.045, -0.03, 0.04, 0.26], ys=[0.80, 0.66, 0.57, 0.52, 0.50, 0.52, 0.58, 0.68, 0.84], rake=(-0.16, 0.20),
            thwarts=(-0.95, 0.0, 0.95), tholes=(-0.62, 0.33)),
    1: dict(xs=[-1.80, -1.4, -0.85, -0.25, 0.35, 0.95, 1.45, 1.82, 2.0], hb=[0.50, 0.62, 0.70, 0.72, 0.69, 0.57, 0.37, 0.15, 0.0],
            yk=[0.07, -0.02, -0.05, -0.05, -0.04, -0.02, 0.04, 0.13, 0.30], ys=[0.56, 0.52, 0.50, 0.50, 0.52, 0.56, 0.62, 0.69, 0.76], rake=(-0.07, 0.16),
            thwarts=(-1.3, -0.3, 0.7), tholes=(0.05, 1.0)),
}
STRAKES = [0.0, 0.24, 0.45, 0.64, 0.82, 1.0]


class Hull:
    def __init__(self, kind, k=2, every=1):
        b = BOATS[kind]
        st = catmull(list(zip(b["xs"], b["hb"], b["yk"], b["ys"])), k)[::every]
        self.st, self.n, self.b, self.kind = st, len(st), b, kind
        self.x0, self.x1 = b["xs"][0] + min(b["rake"][0], 0), b["xs"][-1] + b["rake"][1]

    def fine(self, i):
        return min(1.0, max(self.st[i][1], 0.0) / 0.5)

    def P(self, i, t, s):
        x, hb, yk, ys = self.st[i]
        hb = max(hb, 0.0)
        f = self.fine(i)
        p, q = 1.25 + 1.05 * f, 1.15 + 0.65 * f
        e = i / (self.n - 1)
        x += self.b["rake"][0] * t * max(0.0, 1 - e * 8) + self.b["rake"][1] * t * max(0.0, 1 - (1 - e) * 8)
        return V(x, yk + (ys - yk) * t ** q, s * hb * (1 - (1 - t) ** p))

    def u(self, p):
        return (p[0] - self.x0) / (self.x1 - self.x0)

    def half(self, x, y):
        """Half the boat's width inside at the height y, x along it."""
        i = int(np.argmin([abs(r[0] - x) for r in self.st]))
        _, hb, yk, ys = self.st[i]
        f = self.fine(i)
        p, q = 1.25 + 1.05 * f, 1.15 + 0.65 * f
        t = min(1.0, max(0.0, (y - yk) / (ys - yk))) ** (1 / q)
        return hb * (1 - (1 - t) ** p)

    def sheer(self, x):
        i = int(np.argmin([abs(r[0] - x) for r in self.st]))
        return self.st[i][3], self.st[i][1]


def boat_build(R, kind, lod=0):
    """lod 0: the boat afloat; 1: a lighter one, to lie in the boathouse; 2: the far twin."""
    m = Mesh(5700 + kind)
    H = Hull(kind, (2, 1, 1)[lod], (1, 1, 2)[lod])
    n = H.n
    hull, sheer, ins, beam = R["hull%d" % kind], R["sheer%d" % kind], R["inside"], R["beam"]
    ts = (STRAKES, [0.0, 0.3, 0.64, 0.82, 1.0], [0.15, 0.6, 1.0] if kind == 0 else [0.15, 1.0])[lod]
    uvh = lambda p: hull.uv(H.u(p) * hull.wm, p[1] - HULL["base"])  # noqa: E731
    for s in (-1, 1):
        for k in range(len(ts) - 1):
            lapv = unit(V(0, -0.35, s)) * (0.014 if (k > 0 and lod < 2) else 0.0)
            lower = [H.P(i, ts[k], s) + lapv * H.fine(i) for i in range(n)]
            upper = [H.P(i, ts[k + 1], s) for i in range(n)]
            if k == len(ts) - 2 and lod < 2:
                strake(m, lower, upper, [sheer.uv(H.u(p) * sheer.wm, 0.0) for p in lower], [sheer.uv(H.u(p) * sheer.wm, sheer.hm) for p in upper], V(0, -0.2, s))
            else:
                strake(m, lower, upper, [uvh(p) for p in lower], [uvh(p) for p in upper], V(0, -0.25, s))
    if kind == 1:  # the transom
        tl = (1.0, 0.7, 0.4) if lod < 2 else (1.0, 0.15)
        loop = [H.P(0, t, -1) for t in tl] + ([H.P(0, 0.0, 1)] if lod < 2 else []) + [H.P(0, t, 1) for t in tl[::-1]]
        m.poly(loop, [hull.uv(0.4 + p[2] * 0.5, p[1] - HULL["base"]) for p in loop], V(-1, 0, 0))
    if lod == 2:
        dn = V(0, -0.09, 0)
        A, B = [H.P(i, 1.0, -1) + dn for i in range(n)], [H.P(i, 1.0, 1) + dn for i in range(n)]
        strake(m, A, B, [ins.uv(H.u(p) * ins.wm, 0.3) for p in A], [ins.uv(H.u(p) * ins.wm, 0.75) for p in B], UP)
        return m
    ti = (0.18, 0.6, 1.0)
    inn = lambda i, t, s: H.P(i, t, s) * V(1, 1, 0.97) + V(0, 0.012 * (1 - t), 0)  # noqa: E731
    for s in (-1, 1):
        for k in range(len(ti) - 1):
            lower, upper = [inn(i, ti[k], s) for i in range(n)], [inn(i, ti[k + 1], s) for i in range(n)]
            strake(m, lower, upper, [ins.uv(H.u(p) * ins.wm, ti[k] * ins.hm) for p in lower], [ins.uv(H.u(p) * ins.wm, ti[k + 1] * ins.hm) for p in upper], V(0, 0.3, -s))
    A, B = [inn(i, ti[0], -1) for i in range(n)], [inn(i, ti[0], 1) for i in range(n)]
    strake(m, A, B, [ins.uv(H.u(p) * ins.wm, 0.02) for p in A], [ins.uv(H.u(p) * ins.wm, 0.12) for p in B], UP)
    for s in (-1, 1):  # the gunwale
        f = [H.fine(i) for i in range(n)]
        A = [H.P(i, 1.0, s) + V(0, -0.04, s * 0.026 * f[i]) for i in range(n)]
        B = [H.P(i, 1.0, s) + V(0, 0.014, s * 0.026 * f[i]) for i in range(n)]
        C = [H.P(i, 1.0, s) + V(0, 0.014, -s * 0.032 * f[i]) for i in range(n)]
        T = lambda row, v: [beam.uv(H.u(p) * beam.wm, v) for p in row]  # noqa: E731
        strake(m, A, B, T(A, 0.02), T(B, 0.075), V(0, 0, s))
        strake(m, B, C, T(B, 0.09), T(C, 0.15), UP)
    ends = ((n - 1, 1),) if kind == 1 else ((0, -1), (n - 1, 1))
    for i, sx in ends:  # the stem (and the sternpost), standing proud of the planking
        pts = [H.P(i, t, 0) + V(sx * 0.02, 0, 0) for t in (0.0, 0.55, 1.0)]
        pts[-1] = pts[-1] + (pts[-1] - pts[-2]) * 0.22
        for a, b in zip(pts, pts[1:]):
            bar(m, beam, a, b, 0.05, 0.08, up=V(sx, 0, 0), bev=0, caps=(False, b is pts[-1]), end=R["endg"])
    yt = BOATS[kind]["ys"][4] - 0.17
    for x in BOATS[kind]["thwarts"]:
        z = H.half(x, yt - 0.015) * 0.97
        m.box(beam, (x - 0.11, yt - 0.03, -z), (x + 0.11, yt, z), grain="z", skip="-z+z")
    if lod == 1:
        return m
    for x in BOATS[kind]["tholes"]:
        ys_, hb_ = H.sheer(x)
        for s in (-1, 1):
            bar(m, beam, V(x, ys_ + 0.01, s * hb_), V(x + 0.02, ys_ + 0.13, s * hb_), 0.03, 0.05, up=V(1, 0, 0), bev=0, caps=(False, True))
    for s in (-1, 1):  # the oars shipped: looms aft, blades in the bow
        z0, z1 = s * 0.2, s * 0.13
        xa, xb, xc = BOATS[kind]["thwarts"][0] - 0.25, BOATS[kind]["thwarts"][2] - 0.25, BOATS[kind]["thwarts"][2] + 0.55
        a, b, cc = V(xa, yt + 0.024, z0), V(xb, yt + 0.024, z1), V(xc, yt + 0.06, z1 * 0.8)
        pole(m, R["pole"], a, b, 0.021, 4, caps=(True, False))
        card(m, beam, b + V(0, 0, -0.022), b + V(0, 0, 0.022), cc + V(0, 0, 0.065), cc + V(0, 0, -0.065), (0.1, 0.1, 0.4, 0.6))
    a = H.P(n - 1, 1.0, 0) + V(0.0, 0.1, 0.03)  # the painter, going down to its mooring
    tube(m, R["rope"], [a + V(0.75, -1.02, 0.1), a + V(0.3, -0.42, 0.04), a], 0.009, 3, fit=True)
    return m


# ----------------------------------------------------------------------------------------------
# the boathouse
# ----------------------------------------------------------------------------------------------
NAUST = dict(hx=3.0, hz=2.1, y0=0.2, yw=2.1, tanp=math.tan(math.radians(38)), eave=0.4, verge=0.46, th=0.30, dw=1.2, yd=2.05, open=(105, 76))


def naust_roof(z, top=True):
    c = NAUST
    return c["yw"] + (c["hz"] - abs(z)) * c["tanp"] + 0.06 + (c["th"] if top else 0.0)


def naust_build(R, far=False):
    m = Mesh(5900)
    rng = np.random.default_rng(5901)
    c = NAUST
    hx, hz, y0, yw, dw, yd = c["hx"], c["hz"], c["y0"], c["yw"], c["dw"], c["yd"]
    yr = yw + hz * c["tanp"]
    bd, beam, dark, turf, field, endg = R["boards"], R["beam"], R["dark"], R["turf"], R["field"], R["endg"]
    ze, xv = hz + c["eave"], hx + c["verge"]
    vb = y0 - 0.1  # the boards' region starts a hand below the wall's foot
    # the walls: the long sides, the back gable, the front gable about its doorway
    for s in (-1, 1):
        o, eu = V(0, vb, s * hz), V(0, 0, -s)
        if far:  # (no footing: the boards go down into the ground)
            m.quad(bd, V(-s * hx, -FOOT, s * hz), V(s * hx, -FOOT, s * hz), V(s * hx, yw, s * hz), V(-s * hx, yw, s * hz), V(0, 0, s), u0=0.0, v0=0.0)
            for sx in (-1, 1):
                flat(m, bd, [V(sx * hx, -FOOT, s * hz), V(sx * hx, -FOOT, 0), V(sx * hx, yr, 0), V(sx * hx, yw, s * hz)], V(sx, 0, 0), o, eu, UP)
            continue
        band(m, bd, V(-s * hx, y0, s * hz), V(s * hx, y0, s * hz), V(-s * hx, yw, s * hz), V(s * hx, yw, s * hz), V(0, 0, s), v0=0.1)
        flat(m, bd, [V(-hx, y0, s * hz), V(-hx, y0, 0), V(-hx, yr, 0), V(-hx, yw, s * hz)], V(-1, 0, 0), o, eu, UP)
        if True:
            flat(m, bd, [V(hx, y0, s * hz), V(hx, y0, s * dw), V(hx, yd, s * dw), V(hx, yd, s * hz)], V(1, 0, 0), o, eu, UP)
            flat(m, bd, [V(hx, yd, s * hz), V(hx, yd, 0), V(hx, yr, 0), V(hx, yw, s * hz)], V(1, 0, 0), o, eu, UP)
    # the roof: turf on boards
    if far:
        for s in (-1, 1):
            m.quad(turf, V(s * xv, naust_roof(ze) - 0.08, s * ze), V(-s * xv, naust_roof(ze) - 0.08, s * ze), V(-s * xv, naust_roof(0), 0), V(s * xv, naust_roof(0), 0), V(0, 1, s * c["tanp"]), fit=True)
            m.quad(beam, V(-s * xv, naust_roof(ze, False) - 0.05, s * ze), V(s * xv, naust_roof(ze, False) - 0.05, s * ze), V(s * xv, naust_roof(ze) - 0.08, s * ze), V(-s * xv, naust_roof(ze) - 0.08, s * ze), V(0, 0, s))
    else:
        nx = 6
        U = [0.0, 1.15, 2.3, 1.15, 0.0, 1.15, 2.3]
        for s in (-1, 1):
            G = []
            for r, zz in enumerate((ze, ze * 0.66, ze * 0.33, 0.0)):
                G.append([V(-xv + 2 * xv * j / nx, naust_roof(zz) + (-0.10 if r == 0 else (-0.035 if r == 3 else 0.0)) + 0.03 * rng.normal() * (0 < j < nx), s * zz) for j in range(nx + 1)])
            if s == -1:
                ridge = [p.copy() for p in G[3]]
            else:
                G[3] = [p.copy() for p in ridge]
            sheet(m, turf, G, U, [0.0, 0.8, 1.6, 0.8], V(0, 1, s * c["tanp"]))
            ya, yb = naust_roof(ze, False) - 0.05, naust_roof(ze) - 0.10
            band(m, beam, V(-s * xv, ya, s * ze), V(s * xv, ya, s * ze), V(-s * xv, yb, s * ze), V(s * xv, yb, s * ze), V(0, 0, s))  # the eave board
            pole(m, R["pole"], V(-xv - 0.03, yb + 0.02, s * (ze + 0.03)), V(xv + 0.03, yb + 0.03, s * (ze + 0.03)), 0.075, 5, caps=(True, True), end=endg)  # the turf log
            band(m, beam, V(s * xv, naust_roof(ze, False) - 0.05, s * ze), V(-s * xv, naust_roof(ze, False) - 0.05, s * ze), V(s * xv, naust_roof(0, False) - 0.05, 0), V(-s * xv, naust_roof(0, False) - 0.05, 0),
                 V(0, -1, -s * c["tanp"]))  # the boards from below
            for sx in (-1, 1):  # the barge boards, holding the turf's edge
                a, b = V(sx * (xv + 0.02), (ya + yb) / 2 + 0.02, s * (ze + 0.03)), V(sx * (xv + 0.02), naust_roof(0) - 0.16, 0)
                bar(m, beam, a, b + (b - a) * 0.03, 0.04, 0.36, up=UP, bev=0, end=endg, caps=(True, False))
        gr = R["grass"]
        for j in range(nx):  # the long grass on the ridge and along the logs
            xa, xb = -xv + 2 * xv * j / nx, -xv + 2 * xv * (j + 1) / nx
            for k in range(2):
                x0_, x1_ = xa + (xb - xa) * k / 2, xa + (xb - xa) * (k + 1) / 2
                yy = naust_roof(0) - 0.07
                zz = rng.uniform(-0.08, 0.08)
                card(m, gr, V(x0_, yy, zz), V(x1_, yy, zz + rng.uniform(-0.1, 0.1)), V(x1_, yy + 0.3, zz), V(x0_, yy + 0.3, zz))
            for s in (-1, 1):
                if rng.uniform() < 0.75:
                    zz = s * (ze - rng.uniform(0.1, 0.5))
                    yy = naust_roof(zz) - 0.09
                    card(m, gr, V(xa, yy, zz), V(xb, yy, zz), V(xb, yy + 0.28, zz - s * 0.06), V(xa, yy + 0.28, zz - s * 0.06))
    # the footing
    fx, fz = hx + 0.1, hz + 0.1
    cs = [V(-fx, 0, fz), V(fx, 0, fz), V(fx, 0, -fz), V(-fx, 0, -fz)]
    for a, b in zip(cs, cs[1:] + cs[:1]):
        if far:
            break
        nrm = np.cross(b - a, UP)
        band(m, field, a - UP * FOOT, b - UP * FOOT, a + UP * y0, b + UP * y0, nrm)
        if not far:
            inn = unit(-nrm) * 0.1
            m.quad(field, a + UP * y0, b + UP * y0, b + UP * y0 + inn + unit(a - b) * 0.1, a + UP * y0 + inn + unit(b - a) * 0.1, UP)
    # the doors, open, and the dark inside
    if far:
        m.quad(dark, V(hx + 0.02, y0, dw), V(hx + 0.02, y0, -dw), V(hx + 0.02, yd, -dw), V(hx + 0.02, yd, dw), V(1, 0, 0))
    else:
        xi, zi, yc = hx - 0.06, hz - 0.06, yw - 0.01
        m.quad(dark, V(-xi, y0, zi), V(-xi, y0, -zi), V(-xi, yc, -zi), V(-xi, yc, zi), V(1, 0, 0))
        for s in (-1, 1):
            m.quad(dark, V(-xi, y0, s * zi), V(hx, y0, s * zi), V(hx, yc, s * zi), V(-xi, yc, s * zi), V(0, 0, -s))
            m.quad(dark, V(hx - 0.001, y0, s * dw), V(hx - 0.001, y0, s * zi), V(hx - 0.001, yc, s * zi), V(hx - 0.001, yc, s * dw), V(-1, 0, 0))
        m.quad(dark, V(-xi, yc, -zi), V(hx, yc, -zi), V(hx, yc, zi), V(-xi, yc, zi), -UP)
        m.quad(field, V(-xi, y0 - 0.02, zi), V(hx, y0 - 0.02, zi), V(hx, y0 - 0.02, -zi), V(-xi, y0 - 0.02, -zi), UP)
        for s in (-1, 1):  # the door posts and the head over them
            bar(m, beam, V(hx + 0.03, y0, s * (dw + 0.05)), V(hx + 0.03, yd + 0.1, s * (dw + 0.05)), 0.1, 0.06, up=V(1, 0, 0), bev=0, caps=(False, False))
        bar(m, beam, V(hx + 0.03, yd + 0.05, -dw - 0.1), V(hx + 0.03, yd + 0.05, dw + 0.1), 0.06, 0.1, up=UP, bev=0, end=endg)
        into(m, boat_build(R, 1, 1), rot_x(math.radians(9)), (0.35, y0 + 0.07, 0.2))  # the boat hauled up inside
    for s, ang in zip((1, -1), c["open"]):
        th = math.radians(ang)
        d = V(math.sin(th), 0, -s * math.cos(th))
        nn = np.cross(d, UP)
        M = np.stack([d, UP, nn], 1)
        t = Mesh(5910 + s)
        hd = yd - y0 - 0.03
        if far:
            card(t, bd, V(0, 0.03, 0), V(dw, 0.03, 0), V(dw, hd, 0), V(0, hd, 0), (0.0, 0.03, 0.57, 0.52))
        else:
            for zf, sg in ((0.02, 1), (-0.02, -1)):
                t.poly([V(0, 0.03, zf), V(dw, 0.03, zf), V(dw, hd, zf), V(0, hd, zf)], [bd.uv(0.3 + 0, 0.13), bd.uv(0.3 + dw, 0.13), bd.uv(0.3 + dw, 0.1 + hd), bd.uv(0.3, 0.1 + hd)], V(0, 0, sg))
            t.quad(beam, V(dw, 0.03, -0.02), V(dw, hd, -0.02), V(dw, hd, 0.02), V(dw, 0.03, 0.02), V(1, 0, 0))
            t.quad(beam, V(0, hd, -0.02), V(dw, hd, -0.02), V(dw, hd, 0.02), V(0, hd, 0.02), UP)
            zl = -s * 0.04  # the ledges and the brace are on the inside
            for y in (0.32, hd - 0.3):
                bar(t, beam, V(0.03, y, zl), V(dw - 0.03, y, zl), 0.11, 0.04, up=V(0, 0, 1), bev=0, caps=(False, False))
            bar(t, beam, V(0.08, 0.38, zl), V(dw - 0.08, hd - 0.36, zl), 0.1, 0.035, up=V(0, 0, 1), bev=0, caps=(False, False))
        into(m, t, M, (hx + 0.07, y0, s * dw))
    # the slip: two runners and the logs the keel rides over
    slip = lambda x: 0.13 + (-0.2 - 0.13) * (x - hx) / (7.2 - hx)  # noqa: E731
    for s in (-1, 1):
        if far:
            a, b = V(hx, slip(hx) + 0.06, s * 0.8), V(7.2, slip(7.2) + 0.06, s * 0.8)
            m.quad(R["pole"], a - V(0, 0, 0.08), a + V(0, 0, 0.08), b + V(0, 0, 0.08), b - V(0, 0, 0.08), UP)
        else:
            pole(m, R["pole"], V(hx + 0.08, slip(hx), s * 0.8), V(7.2, slip(7.2), s * 0.8 + 0.05 * s), 0.08, 5, caps=(False, True), end=endg, r1=0.065)
    if not far:
        for x in (3.8, 4.7, 5.6, 6.5):
            pole(m, R["pole"], V(x, slip(x) + 0.12, -1.05 - rng.uniform(0, 0.1)), V(x + rng.uniform(-0.06, 0.06), slip(x) + 0.12, 1.05 + rng.uniform(0, 0.1)), 0.06, 5, caps=(True, True), end=endg)
        m.quad(R["win"], V(-0.85, 1.0, hz + 0.02), V(-1.55, 1.0, hz + 0.02), V(-1.55, 1.7, hz + 0.02), V(-0.85, 1.7, hz + 0.02), V(0, 0, 1), fit=True)  # a window in the +Z side
    return m


# ----------------------------------------------------------------------------------------------
# the windpump
# ----------------------------------------------------------------------------------------------
WP = dict(top=7.0, foot=0.8, head=0.14, levels=[0.0, 1.9, 3.7, 5.3, 6.5], wheel=(-0.42, 7.22), wr=1.19, tank=(2.6, -1.5, 1.3, 0.92), blades=18)


def wp_corner(sx, sz, y):
    f = WP["foot"] + (WP["head"] - WP["foot"]) * y / WP["top"]
    return V(sx * f, y, sz * f)


def windpump_build(R, far=False):
    m = Mesh(6000)
    rng = np.random.default_rng(6001)
    c = WP
    gv, corr = R["galv"], R["corr"]
    cx, cy = c["wheel"]
    tx, tz, tr, th = c["tank"]
    corners = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    vane = [V(1.0, 6.94, 0), V(1.95, 6.78, 0), V(2.15, 7.22, 0), V(1.95, 7.72, 0), V(1.0, 7.56, 0)]
    if far:
        tf = R["towerfar"]
        for k in range(4):
            a, b = corners[k], corners[(k + 1) % 4]
            card(m, tf, wp_corner(*a, -FOOT), wp_corner(*b, -FOOT), wp_corner(*b, c["top"]), wp_corner(*a, c["top"]))
        card(m, R["wheelfar"], V(cx, cy - 1.2, -1.2), V(cx, cy - 1.2, 1.2), V(cx, cy + 1.2, 1.2), V(cx, cy + 1.2, -1.2))
        flat(m, R["vane"], vane, V(0, 0, 1), V(1.0, 6.74, 0), V(1, 0, 0), UP, two=True)
        drum(m, corr, [(tr, -FOOT), (tr, th)], 8, 8, at=(tx, tz))
        cap(m, R["water"], ring(tr, th - 0.1, 8, at=(tx, tz)), UP, fit=True)
        return m
    for sx, sz in corners:  # four legs of angle, on pads of concrete
        bar(m, gv, wp_corner(sx, sz, -FOOT), wp_corner(sx, sz, c["top"]), 0.065, 0.065, up=V(sx, 0, sz), bev=0, caps=(False, False), vert=True, l0=0.0)
        p = wp_corner(sx, sz, 0)
        m.box(R["block"], (p[0] - 0.17, -FOOT, p[2] - 0.17), (p[0] + 0.17, 0.07, p[2] + 0.17), grain=None, end=R["block"], skip="-y")
    lv = c["levels"]
    for j in range(1, len(lv)):  # girts round it at each level, and rods crossed in every bay
        for k in range(4):
            a, b = corners[k], corners[(k + 1) % 4]
            outw = V(a[0] + b[0], 0, a[1] + b[1])
            bar(m, gv, wp_corner(*a, lv[j]), wp_corner(*b, lv[j]), 0.045, 0.045, up=outw, bev=0, caps=(False, False), vert=True, l0=rng.uniform(0.35, 0.5))
            pole(m, gv, wp_corner(*a, lv[j - 1]), wp_corner(*b, lv[j]), 0.011, 3)
            pole(m, gv, wp_corner(*b, lv[j - 1]), wp_corner(*a, lv[j]), 0.011, 3)
    for y in np.arange(0.45, 5.6, 0.42):  # a ladder up the +Z face
        a, b = wp_corner(-0.32, 1.0, y), wp_corner(0.02, 1.0, y)
        pole(m, gv, a, b, 0.011, 3)
    for sxx in (-0.32, 0.02):
        pole(m, gv, wp_corner(sxx, 1.0, 0.2), wp_corner(sxx, 1.0, 5.75), 0.014, 3)
    m.box(R["beam"], (-0.62, 5.74, -0.62), (0.62, 5.78, 0.62), grain="x")  # the platform
    # the head: the gear case and its hood, the mast pipe
    m.cyl(gv, V(0, 6.85, 0), V(0, cy - 0.05, 0), 0.07, 0.07, 6, caps=(False, False))
    m.cyl(gv, V(-0.26, cy, 0), V(0.3, cy, 0), 0.16, 0.14, 8, caps=(True, True))
    m.cyl(gv, V(cx - 0.12, cy, 0), V(-0.26, cy, 0), 0.06, 0.06, 6, caps=(True, False))
    # the wheel: blades of curved sheet between two rims, on six arms
    nb = c["blades"]
    xr = cx - 0.01
    for k in range(nb):
        a0, a1 = 2 * math.pi * k / nb, 2 * math.pi * (k + 0.74) / nb
        ri, ro = 0.40, c["wr"]
        P = lambda r, a, dx: V(cx + dx, cy + r * math.cos(a), r * math.sin(a))  # noqa: E731
        u0 = rng.uniform(0.0, 0.6)
        card(m, gv, P(ri, a0, -0.035), P(ri, a1, 0.035), P(ro, a1, 0.075), P(ro, a0, -0.075), (u0, 0.42, u0 + 0.38, 1.0))
        for r in (0.46, 1.08):  # the rims, a flat hoop each
            b0, b1 = a0, 2 * math.pi * (k + 1) / nb
            card(m, gv, P(r - 0.02, b0, 0), P(r - 0.02, b1, 0), P(r + 0.02, b1, 0), P(r + 0.02, b0, 0), (0.1, 0.5, 0.3, 0.6))
    for k in range(6):
        a = 2 * math.pi * (k + 0.37) / 6
        pole(m, gv, V(cx - 0.1, cy, 0), V(xr, cy + 1.08 * math.cos(a), 1.08 * math.sin(a)), 0.014, 3)
    # the tail: the vane on its boom and stay
    flat(m, R["vane"], vane, V(0, 0, 1), V(1.0, 6.74, 0), V(1, 0, 0), UP, two=True)
    pole(m, gv, V(0.28, cy, 0), V(1.9, cy, 0), 0.02, 4)
    pole(m, gv, V(0.1, cy + 0.14, 0), V(1.05, 7.5, 0), 0.012, 3)
    pole(m, gv, V(0.1, cy - 0.14, 0), V(1.05, 6.98, 0), 0.012, 3)
    # the pump rod down the middle, the pump, the pipe over to the tank
    pole(m, gv, V(0, 0.95, 0), V(0, 6.85, 0), 0.012, 3)
    m.cyl(gv, V(0, -FOOT, 0), V(0, 1.0, 0), 0.06, 0.06, 6, caps=(False, True))
    d = unit(V(tx, 0, tz))
    tube(m, gv, [V(0, 0.82, 0) + d * 0.04, V(0, 0.9, 0) + d * 0.6, V(0, th + 0.1, 0) + d * (3.0 - tr - 0.05), V(0, th + 0.1, 0) + d * (3.0 - tr + 0.2), V(0, th - 0.02, 0) + d * (3.0 - tr + 0.24)], 0.03, 5, caps=(False, True))
    # the tank: corrugated sheet, a rolled rim, water to a hand below it
    n = 24
    drum(m, corr, [(tr, -FOOT), (tr, th)], n, 8, at=(tx, tz))
    drum(m, gv, [(tr, th), (tr + 0.03, th + 0.035), (tr - 0.035, th + 0.035)], n, 8, at=(tx, tz), v0=0.5, vcrease=(0, 1, 2))
    drum(m, corr, [(tr - 0.035, th + 0.035), (tr - 0.035, th - 0.14)], n, 8, at=(tx, tz), inside=True, v0=0.85)
    cap(m, R["water"], ring(tr - 0.035, th - 0.14, n, at=(tx, tz)), UP, fit=True)
    return m


# ----------------------------------------------------------------------------------------------
# the standing stones
# ----------------------------------------------------------------------------------------------
def stone_build(R, i, far=False):
    m = Mesh(6100 + i)
    rng = np.random.default_rng(6110 + i)
    h = (2.5, 3.3)[i]
    n = 5 if far else 10
    ts = (0.0, 0.5, 1.0) if far else (0.0, 0.1, 0.24, 0.42, 0.6, 0.76, 0.88, 0.96, 1.0)
    wx0, wz0, pw = 0.50, 0.27, 3.2
    ang = [2 * math.pi * (j + 0.3) / n + rng.uniform(-0.13, 0.13) for j in range(n)]
    col = rng.uniform(0.9, 1.1, n)
    lean = (rng.uniform(0.02, 0.05) * (1 if i else -1), rng.uniform(-0.035, 0.035))
    tilt, drift = rng.uniform(0.25, 0.5) * (-1 if i else 1), rng.uniform(-0.12, 0.12)
    mr = R["menhir"]
    secs = []
    for t in ts:
        y = -FOOT + (h + FOOT) * t
        tt = max(0.0, y / h)
        wx, wz = wx0 * (1 - 0.30 * tt ** 1.6) * (1.05 if i == 0 else 0.97), wz0 * (1 - 0.25 * tt)
        if t == 1.0:
            wx, wz = wx * (0.62 if far else 0.5), wz * 0.55
        elif t > 0.9:
            wx, wz = wx * 0.86, wz * 0.84
        rg = []
        for j in range(n):
            ca, sa = math.cos(ang[j]), math.sin(ang[j])
            rr = (abs(ca / wx) ** pw + abs(sa / wz) ** pw) ** (-1 / pw) * col[j] * (1 + (0.0 if far else 0.05 * rng.normal()))
            yy = y + (0.0 if (far or t in (0.0, 1.0)) else 0.07 * rng.normal()) + (tilt * rr * ca if t >= 0.96 else 0.0)
            yy = max(yy, -FOOT)
            rg.append(V(lean[0] * max(y, 0) + drift * tt * tt + rr * ca, yy, lean[1] * max(y, 0) + rr * sa))
        secs.append(rg)
    loft(m, mr, secs, True, crease=() if far else (2, 7), rep=2, fit=True)
    top = secs[-1]
    cen = sum(top) / n
    m.poly(top, [mr.uv(0.45 + (p[0] - cen[0]) * 0.8, mr.hm - 0.35 + (p[2] - cen[2]) * 0.8) for p in top], UP)
    if not far:
        for k in range(5):  # the stones it was packed with, showing through the turf
            a = 2 * math.pi * (k + rng.uniform(0, 0.6)) / 5
            r = rng.uniform(0.13, 0.22)
            lump(m, R["cobble"], V((wx0 * 0.95 + r * 0.5) * math.cos(a), 0.0, (wz0 + r * 0.6) * math.sin(a)), r, rng.uniform(0.08, 0.17), rng, sink=0.12)
    return m


# ----------------------------------------------------------------------------------------------
# export, check, views
# ----------------------------------------------------------------------------------------------
MODELS = {  # name -> (build(R), the most triangles, how far its foot is under the ground: None where it has none)
    "haybale_0": (bale_round, 500, 0.05),
    "haybale_1": (bales_square, 500, 0.03),
    "moulin": (mill_build, 2200, FOOT),
    "moulin_sails": (sails_build, 700, None),
    "borie": (borie_build, 1500, FOOT),
    "hives": (hives_build, 700, FOOT),
    "fishrack": (rack_build, 1200, FOOT),
    "boat_0": ((lambda R: boat_build(R, 0)), 900, None),
    "boat_1": ((lambda R: boat_build(R, 1)), 900, None),
    "naust": (naust_build, 1500, FOOT),
    "windpump": (windpump_build, 1500, FOOT),
    "standing_stone_0": ((lambda R: stone_build(R, 0)), 500, FOOT),
    "standing_stone_1": ((lambda R: stone_build(R, 1)), 500, FOOT),
}
MIDS = {"moulin": ((lambda R: mill_build(R, 1)), 600), "moulin_sails": ((lambda R: sails_build(R, 1)), 250), "borie": ((lambda R: borie_build(R, 1)), 400)}
FARS = {
    "haybale_0": ((lambda R: bale_round(R, True)), 48), "haybale_1": ((lambda R: bales_square(R, True)), 30),
    "moulin": ((lambda R: mill_build(R, 2)), 60), "moulin_sails": ((lambda R: sails_build(R, 2)), 30),
    "borie": ((lambda R: borie_build(R, 2)), 40), "hives": ((lambda R: hives_build(R, True)), 40), "fishrack": ((lambda R: rack_build(R, True)), 50),
    "boat_0": ((lambda R: boat_build(R, 0, 2)), 40), "boat_1": ((lambda R: boat_build(R, 1, 2)), 40),
    "naust": ((lambda R: naust_build(R, True)), 50), "windpump": ((lambda R: windpump_build(R, True)), 50),
    "standing_stone_0": ((lambda R: stone_build(R, 0, True)), 30), "standing_stone_1": ((lambda R: stone_build(R, 1, True)), 30),
}
FAR_FOOT = {"hives": None}  # (the far hives stand on their stand's shadow)
# The flat-coloured models these replace: their bounds (min, max). The new ones are printed beside them.
OLD = {"haybale_0": ((-0.75, 0.0, -0.67), (0.75, 1.5, 0.67)), "haybale_1": ((-1.05, 0.0, -0.3), (1.06, 1.0, 0.29)), "moulin": ((-4.84, 0.0, -2.51), (4.84, 11.34, 3.0)),
       "borie": ((-2.0, 0.0, -2.1), (2.0, 3.25, 2.13)), "hives": ((-1.7, 0.0, -0.3), (1.7, 1.08, 0.3)), "fishrack": ((-2.7, -0.02, -1.55), (2.7, 3.02, 1.55)),
       "boat_0": ((-1.75, -0.42, -0.62), (2.15, 5.0, 0.62)), "boat_1": ((-1.75, -0.42, -0.62), (2.15, 5.0, 0.62)), "naust": ((-3.46, 0.0, -2.5), (7.2, 4.04, 3.8)),
       "windpump": ((-0.82, -0.01, -2.8), (3.9, 8.31, 1.12)), "standing_stone_0": ((-0.53, -0.28, -0.3), (0.51, 2.61, 0.3)), "standing_stone_1": ((-0.52, -0.28, -0.29), (0.52, 3.41, 0.28))}


def twins(base):
    build, limit, foot_ = MODELS[base]
    out = [("", build, limit, foot_)]
    if base in MIDS:
        out.append(("_mid", MIDS[base][0], MIDS[base][1], foot_))
    if base in FARS:
        out.append(("_far", FARS[base][0], FARS[base][1], FAR_FOOT.get(base, foot_)))
    return out


def check(names=None):
    bad = []
    mean = np.array(bp.atlas_mean_linear(ATLAS))
    for base in names or MODELS:
        for twin, _, lim, foot_ in twins(base):
            name = base + twin
            j, acc = read_glb(os.path.join(MODEL_DIR, name + ".glb"))

            def ok(cond, what):
                if not cond:
                    bad.append(name + ": " + what)
                    print("   FAIL:", name, what)
            ok(len(j["meshes"]) == 1 and len(j["meshes"][0]["primitives"]) == 1, "one mesh, one primitive")
            ok(len(j["nodes"]) == 1 and not any(k in j["nodes"][0] for k in ("translation", "rotation", "scale", "matrix")), "node transform")
            for k in ("images", "textures", "skins", "animations"):
                ok(not j.get(k), "no " + k)
            pr = j["meshes"][0]["primitives"][0]
            ok(sorted(pr["attributes"]) == ["NORMAL", "POSITION", "TEXCOORD_0"], "attributes")
            pos, nrm, uv = (acc(pr["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
            idx = acc(pr["indices"]).ravel()
            tris = len(idx) // 3
            ok(tris <= lim, "triangles %d <= %d" % (tris, lim))
            ok(j["materials"][0]["name"] == "plant:" + ATLAS, "material name")
            bcf = np.array(j["materials"][0]["pbrMetallicRoughness"].get("baseColorFactor", [1, 1, 1, 1]))
            ok(np.abs(bcf[:3] - mean).max() < 2e-3, "baseColorFactor")
            if foot_ is not None:
                ok(abs(pos[:, 1].min() + foot_) < 1e-4, "foot at y = %g (%g)" % (-foot_, pos[:, 1].min()))
            ok(pos[:, 1].min() > -FOOT - 1e-4 or base == "moulin_sails", "nothing more than 0.3 m under the ground (%g)" % pos[:, 1].min())
            ok(uv.min() >= 0 and uv.max() <= 1, "uv range %g..%g" % (uv.min(), uv.max()))
            ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
            t = pos[idx.reshape(-1, 3)]
            gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ok((np.linalg.norm(gn, axis=1) > 1e-11).all(), "no degenerate triangles")
            ok(((gn * nrm[idx.reshape(-1, 3)].sum(1)).sum(1) > 0).all(), "normals agree with winding")
            lo, hi = pos.min(0), pos.max(0)
            if base == "moulin_sails":
                ok(abs(lo[0] + hi[0]) < 0.3 and abs(lo[1] + hi[1]) < 0.3, "the sails turn about the origin")
            print("%-22s tris %4d  verts %5d  min %s  max %s" % (name, tris, len(pos), [round(float(v), 2) for v in lo], [round(float(v), 2) for v in hi]))
            if twin == "" and base in OLD:
                print("%-22s %s  min %s  max %s" % ("", "the old one:    ", list(OLD[base][0]), list(OLD[base][1])))
    for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
        p = os.path.join(TEX, ATLAS + suf)
        if not (os.path.exists(p) and Image.open(p).size == (S, S)):
            bad.append("texture " + suf)
    srgb = np.where(mean <= 0.0031308, mean * 12.92, 1.055 * mean ** (1 / 2.4) - 0.055) * 255
    print("atlas mean: linear %s, sRGB #%02x%02x%02x" % (mean.round(4).tolist(), *[int(round(v)) for v in srgb]))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


# --- views
def load(name, x=0.0, y=0.0, rot=0.0, z=0.0, tilt=0.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.location.x += x
        ob.location.y += y
        ob.location.z += z
        ob.rotation_mode = "XYZ"
        ob.rotation_euler.z += rot
        for mt in ob.data.materials:
            bb.atlas_material(mt, ATLAS)
    bpy.context.view_layer.update()
    return obs


GRASS, WATER = (0.09, 0.10, 0.045), (0.03, 0.06, 0.08)


def view(path, items, target, az, dist, lens=35, poles=((0.0, 0.0),), ground=GRASS, res=(800, 560), sun=(50, -30), samples=None):
    """Daylight, the camera at eye height (1.6 m) `dist` from the target. items: (name, x, y, rot[, z]) in Blender's
    axes (the model's +Z is Blender's -Y, its height Blender's z)."""
    import bpy
    bp.reset_scene()
    for it in items:
        load(*it)
    for px, py in poles:
        ref_post(px, py)
    sc = bb.stage(res, ground, samples=samples or (16 if os.environ.get("QUICK") else 40), sun=sun)
    try:
        sc.cycles.use_adaptive_sampling = True
        sc.render.threads_mode = "FIXED"
        sc.render.threads = 2
    except Exception:
        pass
    el = math.degrees(math.asin(max(-1.0, min(1.0, (1.6 - target[2]) / dist))))
    bb.camera(sc, target, az, el, dist, lens)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("rendered", path)


def hub_at(rot, x=0.0, y=0.0):
    """Where the sails go (Blender's x, y, turn, height) beside a mill set at (x, y) and turned by rot."""
    return (x + HUB[2] * math.sin(rot), y - HUB[2] * math.cos(rot), rot, HUB[1])


MROT = math.radians(-38)
VIEWS = {  # key -> (label, items, target, the camera's bearing, its distance, lens, poles, ground)
    "bales": ("haybale_0 (side on, end on), haybale_1, 5 m away", [("haybale_0", -2.3, 0, 0.0), ("haybale_0", -0.4, 0, math.radians(65)), ("haybale_1", 2.0, 0, math.radians(15))], (0.1, 0, 0.6), -90, 5.0, 28, ((0.75, -0.3),), (0.42, 0.33, 0.16)),
    "hives": ("hives, 5 m away", [("hives", 0, 0, math.radians(-18))], (0, 0, 0.6), -90, 5.0, 40, ((2.1, 0.3),), GRASS),
    "borie": ("borie, 7 m away", [("borie", 0, 0, math.radians(-25))], (0, 0, 1.5), -90, 7.0, 30, ((2.3, -1.6),), (0.30, 0.27, 0.17)),
    "moulin": ("moulin + moulin_sails at HUB, 17 m away", [("moulin", 0, 0, MROT), ("moulin_sails",) + hub_at(MROT)],
               (0, 0, 5.4), -90, 17.0, 24, ((3.2, -2.2),), (0.30, 0.27, 0.17)),
    "moulindoor": ("moulin: the door, 5 m away", [("moulin", 0, 0, math.radians(-73.1 - 15))], (0.2, -2.6, 1.6), -90, 5.0, 24, ((1.3, -3.0),), (0.30, 0.27, 0.17)),
    "fishrack": ("fishrack, 7 m away", [("fishrack", 0, 0, math.radians(-35))], (0, 0, 1.7), -90, 7.0, 28, ((3.0, -1.2),), (0.16, 0.16, 0.12)),
    "boats": ("boat_0, boat_1 afloat, 5 m away", [("boat_0", -2.2, 0.6, math.radians(25), -WL), ("boat_1", 2.2, 0, math.radians(-30), -WL)], (0, 0, 0.2), -90, 5.5, 24, (), WATER),
    "naust": ("naust, 10 m away", [("naust", -1.0, 0, math.radians(-52))], (0, 0, 1.7), -90, 10.0, 26, ((2.2, -3.6),), (0.16, 0.16, 0.12)),
    "windpump": ("windpump, 12 m away", [("windpump", 0, 0, math.radians(48))], (0.6, 0, 3.9), -90, 12.0, 26, ((-1.9, -0.6),), (0.36, 0.30, 0.17)),
    "pumpfoot": ("windpump: the tank and the tower's foot, 5 m away", [("windpump", 0, 0, math.radians(-25))], (1.4, 0, 0.9), -90, 5.0, 24, ((-1.2, -0.9),), (0.36, 0.30, 0.17)),
    "stones": ("standing_stone_0, _1, 5 m away", [("standing_stone_0", -1.3, 0, math.radians(20)), ("standing_stone_1", 1.0, 0.3, math.radians(-50))], (0, 0, 1.6), -90, 5.5, 24, ((-0.2, -0.5),), GRASS),
    "mid": ("the _mid twins, 30 m away", [("moulin_mid", 0, 0, MROT), ("moulin_sails_mid",) + hub_at(MROT), ("borie_mid", 7.5, -2, math.radians(-25))],
            (2.5, 0, 5.0), -90, 30.0, 45, ((4.0, -2.2),), (0.30, 0.27, 0.17)),
    "far": ("the _far twins, 45 m away", [("moulin_far", -9, 4, MROT), ("moulin_sails_far",) + hub_at(MROT, -9, 4),
                                          ("borie_far", -2.5, 0, math.radians(-25)), ("naust_far", 4.5, 2, math.radians(-52)), ("windpump_far", 11, 2, math.radians(-25)), ("fishrack_far", 3.5, -5, math.radians(-35)),
                                          ("hives_far", -3.5, -5, math.radians(-18)), ("haybale_0_far", -7, -5, math.radians(65)), ("haybale_1_far", -9.5, -5, 0.2), ("standing_stone_0_far", 9, -5, 0.3),
                                          ("standing_stone_1_far", 10.5, -5, -0.8), ("boat_0_far", 14, -5, 0.4, -WL), ("boat_1_far", 15, -1, -0.5, -WL)], (1.5, 0, 3.5), -90, 45.0, 60, ((0.0, -6.0),), GRASS),
}


def lineup(out, only=None):
    os.makedirs("/tmp/prev-farmprops", exist_ok=True)
    tiles_ = []
    for key, (label, items, target, az, dist, lens, poles, ground) in VIEWS.items():
        p = "/tmp/prev-farmprops/%s.png" % key
        if only is None or key in only:
            view(p, items, target, az, dist, lens=lens, poles=poles, ground=ground)
        if os.path.exists(p):
            im = Image.open(p).convert("RGB")
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, im.width, 28], fill=(20, 22, 20))
            d.text((10, 14), label + "   (pole: 1.75 m)", fill=(240, 240, 230), font=font(18), anchor="lm")
            tiles_.append(im)
    if not tiles_:
        return
    w, h = tiles_[0].size
    cols = 3
    sheet_ = Image.new("RGB", (cols * w, ((len(tiles_) + cols - 1) // cols) * h), (20, 22, 20))
    for i, im in enumerate(tiles_):
        sheet_.paste(im, ((i % cols) * w, (i // cols) * h))
    if os.path.dirname(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet_.save(out, quality=88)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "check", "lineup")] or ["textures", "models", "check"]
    names = [a for a in args if a in MODELS] or list(MODELS)
    only = [a for a in args if a in VIEWS] or None
    out = next((a for a in args if a.endswith(".jpg")), "/tmp/prev-farmprops/farmprops-lineup.jpg")
    os.makedirs(TEX, exist_ok=True)
    if "textures" in steps or "models" in steps:
        atl = paint()
        regs = atl.pack()
        if "textures" in steps:
            atl.write()
    if "models" in steps:
        for name in names:
            for twin, fn, lim, foot_ in twins(name):
                m = fn(regs)
                if foot_ is not None:  # (a leaning pole's foot is cut off level)
                    m.verts = [(x, max(y, -foot_), z) for x, y, z in m.verts]
                lo = min(v[1] for v in m.verts)
                assert foot_ is None or abs(lo + foot_) < 1e-6, "%s%s: lowest point %g" % (name, twin, lo)
                assert len(m.tris) <= lim, "%s%s: %d triangles" % (name, twin, len(m.tris))
                bp.export_model(name + twin, ATLAS, m)
    if "check" in steps and not check(names):
        sys.exit(1)
    if "lineup" in steps:
        lineup(out, only)


if __name__ == "__main__":
    main()
