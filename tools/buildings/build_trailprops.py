# build_trailprops.py - the trail's and the shrine road's furniture, textured (they were the first game's flat-coloured
# models, game/blender/biomes.py and lands.py; the game sets them down by name, so each keeps its name, origin,
# facing and size):
#
#     trailpost_0..3  a waymark post of sawn softwood, 12 cm square and 1.3 m out of the ground, gone grey and checked,
#                     green with algae at the foot, its top weathered four ways, standing a little out of true. The top
#                     hand's breadth was dipped in the trail's grade colour (0 green, 1 blue, 2 red, 3 black) and the
#                     paint has mostly weathered back to the grain; under it, on the two faces that look along the
#                     trail (+X and -X), a screwed-on disc (0, 2) or plate (1, 3) with a white arrow pointing up.
#     trailhead       the board at the start: two oak posts, a little roof of cedar shingles on two trussed frames
#                     with knee braces, a routed name board, and a framed map under glazing: contours, a stream and a
#                     tarn, four loops in the grade colours, a key, the word TRAILHEAD (no body's name or badge). It
#                     faces +X and -X, the ridge along Z; beside it (+X) three hoops of galvanised tube to lean bikes
#                     on.
#     boardwalk_0..2  2.0 m of boardwalk along X (sections butt end to end), 0.86 m wide: cross planks of uneven width,
#                     gap and length, cupped a millimetre or two, on two stringers, with short posts going 0.8 m down.
#                     0 has chicken wire stapled over it, 1 has grit strips let into most boards, 2 is older and bare
#                     and greener. The deck's top is at y = 0.063 (the old model's 0.06 under the 1.05 it was set down
#                     at), flat to a few millimetres along the wheels' line (Z = 0 +/- 0.15).
#     lantern         a kasuga-doro of granite, 1.98 m: a stepped six-sided base with a lotus moulding, a round shaft
#                     with three bands, a six-sided platform, the fire box with real openings (two square, two round,
#                     dark inside), a six-sided roof whose corners turn up, the jewel on top.
#     lantern_1       a yukimi-doro (snow-viewing lantern), 1.04 m: three splayed legs, a platform, a low fire box, a
#                     broad shallow roof, a low jewel.
#     lantern_2       an older kasuga-doro, 1.7 m, squatter, mossed over, one corner of its roof broken off, leaning
#                     two and a half degrees.
#     torii           a myojin torii of the old one's size (6.15 m across, 5.45 m high), the way through along Z: round
#                     pillars that taper and lean inwards, on stone footings (kamebara) with black foot bands
#                     (nemaki), a tie beam (nuki) through them with wedges (kusabi), the centre strut (gakuzuka), the
#                     lintel (shimaki) and its cap (kasagi) curving up to their ends, which are cut on the slant; the
#                     cap black with a weathered copper top. Vermilion gone chalky, flaked to the wood at the foot.
#
# One atlas, "trailprops", every surface painted here (nothing from a photograph: the reference photographs in the
# project's leftovers/refs/props were looked at for how these things weather, no more). Each of the lanterns, the
# torii and the trailhead has a "_mid" twin (<= 400 triangles) and a "_far" twin (<= 30), both on the same atlas.
# Built with build_buildings.py's kit (its Layer, Atlas and Mesh), with the same conventions: Y up, metres, origin at
# the base centre on the ground; one mesh / one primitive per .glb with POSITION, NORMAL, TEXCOORD_0, material
# "plant:trailprops", no images embedded; DirectX normal maps; baseColorFactor = the mean linear colour of the atlas.
# Everything's foot runs on 0.3 m below y = 0 (the boardwalk's posts 0.8 m).
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_trailprops.py              # textures + models + check
#     python3 -I tools/buildings/build_trailprops.py textures     # only the atlas
#     python3 -I tools/buildings/build_trailprops.py models       # only the .glb files
#     python3 -I tools/buildings/build_trailprops.py check        # verify the written files
#     python3 -I tools/buildings/build_trailprops.py lineup [out.jpg]   # daylight views at eye height, labelled
#     python3 -I tools/buildings/build_trailprops.py torii ...    # any step, only for those models
#
# Output (relative to the repo root):
#     game/assets/models/{trailpost_0..3,trailhead,boardwalk_0..2,lantern,lantern_1,lantern_2,torii}.glb,
#         {lantern,lantern_1,lantern_2,torii,trailhead}_{mid,far}.glb
#     game/assets/plants/textures/trailprops_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#
# Everything is procedural with fixed seeds, so the build is deterministic.
import json
import math
import os
import struct
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
import build_buildings as bb  # noqa: E402
from build_buildings import Atlas, Layer, Mesh, V, mix, tiles  # noqa: E402
from build_plants import blur, fbm, rgb, smoothstep, unit  # noqa: E402

TEX, MODEL_DIR, S = bp.TEX, bp.MODEL_DIR, bb.S
ATLAS = "trailprops"
FOOT = 0.3
UP = V(0, 1, 0)
FONT = os.path.normpath(os.path.join(HERE, "..", "..", "game", "assets", "fonts", "Fredoka.ttf"))
ONE = lambda L: np.ones_like(L.hgt)  # noqa: E731

# The trail's other timber (ramps, bridges) is about 0x5e4f40 going to 0x58553f where it is green: this wood sits there.
WOOD_D, WOOD_L, WOOD_G = rgb(56, 45, 35), rgb(116, 96, 74), rgb(104, 100, 86)
OAK_D, OAK_L = rgb(52, 41, 31), rgb(112, 90, 66)
KNOT = rgb(44, 32, 24)
ALGAE, ALGAE2, SOIL = rgb(74, 92, 46), rgb(98, 112, 52), rgb(52, 44, 34)
MOSS, MOSS2 = rgb(50, 66, 30), rgb(88, 102, 46)
LICHEN, LICHEN_Y, LICHEN_W = rgb(168, 174, 150), rgb(176, 150, 66), rgb(206, 206, 194)
VERM_D, VERM_L, VERM_CHALK = rgb(138, 40, 24), rgb(192, 70, 38), rgb(196, 122, 96)
GRADES = [rgb(60, 148, 76), rgb(48, 108, 190), rgb(204, 58, 48), rgb(36, 36, 40)]  # green, blue, red, black
GALV = rgb(150, 154, 156)
RUST = rgb(128, 72, 38)


# ----------------------------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------------------------
def loft(m, reg, secs, closed=True, crease=(), vcrease=(), u0=0.0, uw=None, rep=1, v0=0.0, swap=False, cen=None, flip=False, fit=False):
    """A skin over a row of sections (each the same number of points; `closed`: each is a ring). The region's
    x goes round the sections and its y along them (`swap`: the other way), `rep` times round. Smooth-shaded,
    but for the columns in `crease` and the sections in `vcrease` ("all": every one). It faces away from each
    section's middle (`cen`: a middle for each, or one point), `flip` the other way."""
    P = np.array(secs, float)
    M, N = P.shape[:2]
    cr = set(range(N + 1)) if crease == "all" else set(crease)
    vc = set(range(M)) if vcrease == "all" else set(vcrease)
    C = P.mean(1) if cen is None else np.broadcast_to(np.asarray(cen, float), (M, 3))
    vs = [0.0]
    for i in range(M - 1):
        vs.append(vs[-1] + float(np.linalg.norm(P[i + 1] - P[i], axis=1).mean()))
    along, around = (reg.wm, reg.hm) if swap else (reg.hm, reg.wm)
    uw = around if uw is None else uw
    k = (along - v0) / max(vs[-1], 1e-9) if (fit or vs[-1] > along - v0) else 1.0
    ncol = N if closed else N - 1
    per = max(1, ncol // rep)
    uv = (lambda a, b: reg.uv(b, a)) if swap else (lambda a, b: reg.uv(a, b))

    def du(i, j, j0, i0):
        for ii in (i, i0 + (1 if i == i0 else 0)):  # (at a point where the ring closes to nothing, its neighbour's)
            jj = j % N
            lo, hi = j - 1, j + 1
            if jj in cr or (not closed and j in (0, N - 1)):
                lo, hi = j0, j0 + 1
            if not closed:
                lo, hi = max(lo, 0), min(hi, N - 1)
            d = P[ii, hi % N] - P[ii, lo % N]
            if np.linalg.norm(d) > 1e-9:
                return d
        return P[i0, (j0 + 1) % N] - P[i0, j0 % N]

    def dv(i, j, i0):
        lo, hi = max(i - 1, 0), min(i + 1, M - 1)
        if i in vc:
            lo, hi = i0, i0 + 1
        d = P[hi, j % N] - P[lo, j % N]
        return d if np.linalg.norm(d) > 1e-9 else P[i0 + 1, j % N] - P[i0, j % N]
    quads, s = [], 0.0
    for i0 in range(M - 1):
        for j0 in range(ncol):
            pts, nn, tt = [], [], []
            for (i, j) in ((i0, j0), (i0, j0 + 1), (i0 + 1, j0 + 1), (i0 + 1, j0)):
                n = np.cross(du(i, j, j0, i0), dv(i, j, i0))
                ln = np.linalg.norm(n)
                pts.append(P[i, j % N])
                nn.append(n / ln if ln > 1e-12 else None)
                tt.append(uv(u0 + uw * ((j0 % per) + (j - j0)) / per, v0 + vs[i] * k))
            mid = sum(pts) / 4
            fn = np.cross(pts[2] - pts[0], pts[3] - pts[1])
            if np.linalg.norm(fn) < 1e-12:
                continue
            fn = unit(fn)
            nn = [fn if n is None else n for n in nn]
            s += float(np.dot(fn, mid - (C[i0] + C[i0 + 1]) / 2)) * float(np.linalg.norm(np.cross(pts[2] - pts[0], pts[3] - pts[1])))
            quads.append((pts, tt, nn))
    sg = (1.0 if s >= 0 else -1.0) * (-1.0 if flip else 1.0)
    for pts, tt, nn in quads:
        nn = [n * sg for n in nn]
        m.poly(pts, tt, nn[0] + nn[1] + nn[2] + nn[3], nn)


def ring(r, y, n, phase=0.0, at=(0.0, 0.0), jit=None, lift=None):
    """n points round the upright through `at` (x, z), from +Z towards +X; jit / lift: a factor on r / a height for each."""
    out = []
    for j in range(n):
        a = phase + 2 * math.pi * j / n
        rr = r * (jit[j] if jit is not None else 1.0)
        out.append(V(at[0] + rr * math.sin(a), y + (lift[j] if lift is not None else 0.0), at[1] + rr * math.cos(a)))
    return out


def turn(m, reg, prof, n, at=(0.0, 0.0), phase=0.0, crease=(), vcrease=(), rep=1, v0=0.0, jit=None, **kw):
    """The profile [(r, y), ...] turned about the upright through `at` in n sides."""
    loft(m, reg, [ring(r, y, n, phase, at, jit) for r, y in prof], True, crease, vcrease, rep=rep, v0=v0, **kw)


def cap(m, reg, pts, out, e1=None, fit=False):
    """A flat polygon laid on the middle of a region (shrunk to it where it is bigger; `fit`: filling it)."""
    pts = [np.asarray(p, float) for p in pts]
    out = unit(out)
    e1 = np.asarray(e1 if e1 is not None else ((1, 0, 0) if abs(out[0]) < 0.9 else (0, 0, -1)), float)
    e1 = unit(e1 - out * np.dot(e1, out))
    e2 = np.cross(out, e1)
    c = (np.max(pts, 0) + np.min(pts, 0)) / 2
    a, b = [float(np.dot(p - c, e1)) for p in pts], [float(np.dot(p - c, e2)) for p in pts]
    ea, eb = max(abs(v) for v in a) + 1e-9, max(abs(v) for v in b) + 1e-9
    s = min(0.5 * reg.wm / ea, 0.5 * reg.hm / eb) * 0.98
    s = s if fit else min(1.0, s)
    ou = m.rng.uniform(-1, 1) * max(0.0, reg.wm / 2 - ea * s) * 0.9
    ov = m.rng.uniform(-1, 1) * max(0.0, reg.hm / 2 - eb * s) * 0.9
    m.poly(pts, [reg.uv(reg.wm / 2 + ou + x * s, reg.hm / 2 + ov + y * s) for x, y in zip(a, b)], out)


def bar(m, reg, a, b, w, h, up=UP, bev=0.006, end=None, caps=(True, True), vert=False, l0=None):
    """A w x h timber from a to b, its four arrises chamfered and shaded round. The grain runs along the
    region's x (`vert`: its y, from l0 at a). `up`: the way h is measured. Its sides go round the region
    if it is big enough, else each takes its own strip."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = unit(b - a)
    u = np.asarray(up, float)
    u = unit(u - t * np.dot(u, t)) if abs(np.dot(unit(u), t)) < 0.99 else unit(np.cross(t, (1, 0, 0)))
    s = np.cross(t, u)
    hw, hh = w / 2, h / 2
    if bev > 0:
        prof = [(hw, -hh + bev), (hw, hh - bev), (hw - bev, hh), (-hw + bev, hh), (-hw, hh - bev), (-hw, -hh + bev), (-hw + bev, -hh), (hw - bev, -hh)]
        fn = [s, s, u, u, -s, -s, -u, -u]
    else:
        prof = [(hw, -hh), (hw, hh), (hw, hh), (-hw, hh), (-hw, hh), (-hw, -hh), (-hw, -hh), (hw, -hh)]
        fn = [s, s, u, u, -s, -s, -u, -u]
    off = [s * x + u * y for x, y in prof]
    ln = float(np.linalg.norm(b - a))
    along, across = (reg.hm, reg.wm) if vert else (reg.wm, reg.hm)
    ka = min(1.0, along / ln)
    la = (m.rng.uniform(0, max(0.0, along - ln * ka)) if l0 is None else l0)
    bl = bev * math.sqrt(2)
    per = 2 * (w + h) - 8 * bev + 4 * bl
    tex = (lambda p, q: reg.uv(q, p)) if vert else (lambda p, q: reg.uv(p, q))
    c0 = m.rng.uniform(0, across - per) if per <= across else None
    c = 0.0
    for k in range(8):
        p0, p1 = off[k], off[(k + 1) % 8]
        d = float(np.linalg.norm(p1 - p0))
        if d < 1e-9:
            continue
        if c0 is None and k % 2 == 0:  # its own strip for each side (and the chamfer after it)
            c = m.rng.uniform(0, max(0.0, across - d - bl))
            kc = min(1.0, across / (d + bl))
            c0_, d_ = c, d * kc
        elif c0 is None:
            c0_, d_ = c0_ + d_, min(d, max(0.0, across - c0_ - d_))
        else:
            c0_, d_ = c0 + c, d
            c += d
        m.poly([a + p0, b + p0, b + p1, a + p1], [tex(la, c0_), tex(la + ln * ka, c0_), tex(la + ln * ka, c0_ + d_), tex(la, c0_ + d_)],
               p0 + p1, [fn[k], fn[k], fn[(k + 1) % 8], fn[(k + 1) % 8]])
    e = end or reg
    pr = [o for i, o in enumerate(off) if bev > 0 or i % 2 == 0]
    if caps[0]:
        cap(m, e, [a + o for o in pr], -t, e1=s, fit=end is not None)
    if caps[1]:
        cap(m, e, [b + o for o in pr], t, e1=s, fit=end is not None)


def tube(m, reg, path, r, n=8, caps=(False, False), **kw):
    """A round tube along a path (the region's y along it), smooth."""
    path = [np.asarray(p, float) for p in path]
    tg = [unit(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]) for i in range(len(path))]
    e1 = np.cross(tg[0], (0, 0, 1))
    e1 = unit(e1 if np.linalg.norm(e1) > 0.1 else np.cross(tg[0], (1, 0, 0)))
    secs = []
    for p, t in zip(path, tg):
        e1 = unit(e1 - t * np.dot(e1, t))
        e2 = np.cross(t, e1)
        secs.append([p + r * (e1 * math.cos(2 * math.pi * j / n) + e2 * math.sin(2 * math.pi * j / n)) for j in range(n)])
    loft(m, reg, secs, True, **kw)
    for on, i, sg in ((caps[0], 0, -1), (caps[1], -1, 1)):
        if on:
            cap(m, reg, secs[i], tg[i] * sg)


def holed(m, reg, o, eu, ev, W, H, hole, out, depth, rev, u0=0.0, v0=0.0):
    """An upright W x H slab face (o its lower left corner, eu along it, ev up it) with a hole through it: the
    hole a convex loop of (u, v), its reveal `depth` deep on `rev`."""
    outer = [(0.0, 0.0), (W, 0.0), (W, H), (0.0, H)]
    hc = (sum(q[0] for q in hole) / len(hole), sum(q[1] for q in hole) / len(hole))
    ang = lambda q: math.atan2(q[1] - hc[1], q[0] - hc[0])  # noqa: E731
    A, B = sorted(outer, key=ang), sorted(hole, key=ang)
    P = lambda q: o + eu * q[0] + ev * q[1]  # noqa: E731
    T = lambda q: reg.uv(u0 + q[0], v0 + q[1])  # noqa: E731
    i = j = 0
    while i < len(A) or j < len(B):
        an = ang(A[(i + 1) % len(A)]) + (2 * math.pi if i + 1 >= len(A) else 0) if i < len(A) else 1e9
        bn = ang(B[(j + 1) % len(B)]) + (2 * math.pi if j + 1 >= len(B) else 0) if j < len(B) else 1e9
        if an <= bn:
            q = [A[i % len(A)], A[(i + 1) % len(A)], B[j % len(B)]]
            i += 1
        else:
            q = [A[i % len(A)], B[(j + 1) % len(B)], B[j % len(B)]]
            j += 1
        m.poly([P(x) for x in q], [T(x) for x in q], out)
    back = -unit(out) * depth
    for q0, q1 in zip(B, B[1:] + B[:1]):
        mid = P(((q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2))
        m.quad(rev, P(q0), P(q1), P(q1) + back, P(q0) + back, P(hc) - mid)


def band(m, reg, a0, a1, b0, b1, out, v0=None):
    """A four-sided sheet, a0 -> a1 its lower edge and b0 -> b1 its upper, laid along the region in lengths of the
    region's width and height, each the mirror of the last, so no seam shows and nothing is squeezed."""
    a0, a1, b0, b1 = (np.asarray(p, float) for p in (a0, a1, b0, b1))
    ln = max(np.linalg.norm(a1 - a0), np.linalg.norm(b1 - b0))
    ht = np.linalg.norm((b0 + b1) / 2 - (a0 + a1) / 2)
    nu, nv = max(1, int(math.ceil(ln / reg.wm - 1e-6))), max(1, int(math.ceil(ht / reg.hm - 1e-6)))
    lu, lv = ln / nu, ht / nv
    vb = (m.rng.uniform(0, reg.hm - lv) if v0 is None else v0) if nv == 1 else 0.0
    ub = m.rng.uniform(0, reg.wm - lu) if nu == 1 else 0.0
    P = lambda s, t: (a0 + (a1 - a0) * s) * (1 - t) + (b0 + (b1 - b0) * s) * t  # noqa: E731
    for i in range(nu):
        ua, uc = (ub, ub + lu) if i % 2 == 0 else (lu, 0.0)
        for j in range(nv):
            va, vc = (vb, vb + lv) if j % 2 == 0 else (lv, 0.0)
            m.poly([P(i / nu, j / nv), P((i + 1) / nu, j / nv), P((i + 1) / nu, (j + 1) / nv), P(i / nu, (j + 1) / nv)],
                   [reg.uv(ua, va), reg.uv(uc, va), reg.uv(uc, vc), reg.uv(ua, vc)], out)


def shear(m, kx, kz, y0=0.0):
    """Stand it out of true: x and z go with the height (the heights stay)."""
    m.verts = [(x + kx * (y - y0), y, z + kz * (y - y0)) for x, y, z in m.verts]


def move(m, fn):
    m.verts = [tuple(float(c) for c in fn(np.array(v))) for v in m.verts]


# ----------------------------------------------------------------------------------------------
# painting
# ----------------------------------------------------------------------------------------------
def poly_mask(L, pts, soft=0.0):
    f = 4
    im = Image.new("L", (L.w * f, L.h * f), 0)
    ImageDraw.Draw(im).polygon([(x * L.ppm * f, (L.hm - y) * L.ppm * f) for x, y in pts], fill=255)
    msk = np.asarray(im.resize((L.w, L.h), Image.BOX), np.float32) / 255.0
    return blur(msk, soft) if soft > 0 else msk


def font(px):
    try:
        f = ImageFont.truetype(FONT, max(4, int(px)))
        try:
            f.set_variation_by_axes([600, 100])  # (the game's own face, semi-bold)
        except Exception:
            pass
        return f
    except OSError:
        return ImageFont.load_default()


def text_mask(L, s, x, y, h, f=4):
    """A mask of the words, their left end at x and their middle at height y, capitals h metres tall."""
    im = Image.new("L", (L.w * f, L.h * f), 0)
    ImageDraw.Draw(im).text((x * L.ppm * f, (L.hm - y) * L.ppm * f), s, fill=255, font=font(h * L.ppm * f / 0.7), anchor="lm")
    return np.asarray(im.resize((L.w, L.h), Image.BOX), np.float32) / 255.0


def checks(L, n, horiz, lmax=0.45, width=0.0038, k=0.72):
    """Drying checks: dark splits along the grain, wandering a little, and hairlines beside them."""
    la, lt = (L.wm, L.hm) if horiz else (L.hm, L.wm)
    out = np.zeros_like(L.hgt)
    for wd, kk, cnt, lm in ((width, k, n, lmax), (width * 0.5, k * 0.6, n * 2, lmax * 0.5)):
        segs = []
        for _ in range(cnt):
            a, t = L.rng.uniform(-0.05, la * 0.95), L.rng.uniform(0.06, 0.94) * lt
            ln = L.rng.uniform(0.3, 1.0) * min(lm, la)
            for _ in range(6):
                a2, t2 = a + ln / 6, t + L.rng.normal(0, 0.0015)
                segs.append(((a, t), (a2, t2)) if horiz else ((t, a), (t2, a2)))
                a, t = a2, t2
        if segs:
            ck = L.lines(segs, wd, 0.45)
            L.shade(ck, kk, 0.45)
            L.hgt = L.hgt - 0.003 * ck
            out = np.maximum(out, ck)
    return out


def softwood(L, horiz=False, dark=WOOD_D, light=WOOD_L, grey=0.45, nchecks=6, knots=2, green=None, tone=0.0, rib=1.0):
    """Sawn softwood left out for years: grey over brown in streaks along the grain, the late wood standing in
    ribs, checks, a knot or two; `green` = (the ground's height in the region, how high the algae climbs)."""
    T = L.Y if horiz else L.X
    N = (lambda a, t, beta=1.5: L.noise(a, t, beta)) if horiz else (lambda a, t, beta=1.5: L.noise(t, a, beta))
    g1, g, f, big = N(1.6, 0.022, 1.6), N(0.9, 0.007, 1.3), N(0.3, 0.004, 1.0), L.noise(0.5, beta=2.0)
    late = 0.5 + 0.5 * np.sin((T + 0.010 * N(1.2, 0.08, 2.2)) * 2 * math.pi / 0.0085 + 2.5 * N(0.8, 0.05, 2.0))
    t = np.clip(0.5 + tone + 0.17 * g1 + 0.09 * g + 0.04 * f + 0.05 * big + 0.08 * (late - 0.5), 0, 1)
    col = mix(dark, light, t)
    col = mix(col, np.asarray(WOOD_G, np.float32) * (0.72 + 0.56 * t)[..., None], np.clip(grey + 0.22 * g1 + 0.07 * big, 0, 1) * (grey > 0))
    L.put(ONE(L), col, 0.0010 * g + 0.0005 * f + 0.0008 * rib * (late - 0.5), 0.84 + 0.08 * g.clip(-1, 1), 1.0)
    for _ in range(knots):
        x, y, r = L.rng.uniform(0.1, 0.9) * L.wm, L.rng.uniform(0.15, 0.9) * L.hm, L.rng.uniform(0.006, 0.013)
        d = np.hypot((L.X - x) / (1.0 if horiz else 0.8), (L.Y - y) / (0.8 if horiz else 1.0))
        km = smoothstep(r, r * 0.7, d)
        L.shade(smoothstep(r * 2.2, r, d) * (1 - km), 0.22, 0.1)
        L.put(km, np.asarray(KNOT, np.float32) * (0.8 + 0.35 * np.sin(d / r * 9.0) ** 2)[..., None], -0.0006, 0.7)
        L.shade(L.lines([((x - r * 0.7, y), (x + r * 0.7, y + r * 0.2))], 0.0016, 0.4) * km, 0.5)
    checks(L, nchecks, horiz)
    if green is not None:
        y0, h = green
        n = 0.5 * L.noise(0.25, beta=2.0) + 0.3 * L.noise(0.04, beta=1.6)
        gm = smoothstep(h * (1 + 0.5 * n), 0.0, L.Y - y0) * (0.5 + 0.5 * smoothstep(-0.6, 0.9, L.noise(0.03, 0.14, 1.5)))
        L.tint(gm, mix(ALGAE, ALGAE2, smoothstep(-1, 1, L.noise(0.06, beta=1.8))), 0.62)
        L.tint(smoothstep(0.09 * (1 + 0.6 * n), -0.03, L.Y - y0), SOIL, 0.7)  # the earth splashed up it, and in the ground
        L.rough = np.clip(L.rough + 0.08 * gm, 0, 1)
        L.ao = L.ao * (1 - 0.3 * smoothstep(0.12, -0.02, L.Y - y0))


def colonies(L, n, r0, r1):
    """Round crusts of lichen: (the crusts, their middles). They wrap across the region."""
    pts = []
    for _ in range(n):
        x, y, r = L.rng.uniform(0, L.wm), L.rng.uniform(0, L.hm), L.rng.uniform(r0, r1) * L.rng.uniform(0.5, 1.0)
        for k in range(L.rng.integers(1, 4)):  # each a few lobes run together
            a, d = L.rng.uniform(0, 6.3), r * 0.7 * (k > 0)
            for dx in (-L.wm, 0.0, L.wm):
                pts.append((x + dx + d * math.cos(a), y + d * math.sin(a), r * (1.0 if k == 0 else L.rng.uniform(0.5, 0.8))))
    if not pts:
        z = np.zeros_like(L.hgt)
        return z, z
    wob = 0.3 * L.noise(0.012, beta=1.2)
    m = smoothstep(0.35, 0.6, blur(L.discs(pts, 1.0), 0.8) + wob * 0.5)
    mid = smoothstep(0.35, 0.6, blur(L.discs([(x, y, r * 0.55) for x, y, r in pts], 1.0), 0.8) + wob * 0.5)
    return m, mid


def granite(L, moss=0.3, lichen=0.5, streak=0.5, low=0.0, wet=0.3):
    """Dressed granite out of doors for a century: salt-and-pepper grain, grime, the rain's dark runs, round
    crusts of lichen, cushions of moss (`low`: more of it towards the region's foot). It tiles across."""
    big, mid, fine, sp = L.noise(0.6, beta=2.2), L.noise(0.08, beta=1.6), L.noise(0.004, beta=0.2), L.noise(0.007, beta=0.5)
    col = mix(rgb(128, 126, 119), rgb(158, 154, 144), np.clip(0.5 + 0.2 * big + 0.12 * mid, 0, 1)) * (1 + 0.045 * fine)[..., None]
    col = mix(col, rgb(60, 58, 58), smoothstep(1.5, 2.1, sp) * 0.5)  # biotite
    col = mix(col, rgb(190, 186, 176), smoothstep(1.4, 2.0, -sp) * 0.4)  # feldspar
    tool = L.noise(0.02, beta=0.8)
    L.put(ONE(L), col, 0.0012 * mid + 0.0005 * fine + 0.0009 * tool, 0.86 + 0.05 * tool.clip(-1, 1), 1.0)
    L.tint(smoothstep(-0.3, 1.6, L.noise(0.35, beta=2.2)), rgb(88, 86, 78), 0.4 * (0.5 + wet))  # grime in the weather
    if streak:
        sk = L.noise(0.04, 0.9, 1.8) + 0.3 * L.noise(0.015, 0.4, 1.4)
        L.tint(smoothstep(0.4, 1.8, sk) * (0.35 + 0.65 * smoothstep(0.0, L.hm, L.Y)), rgb(50, 50, 46), 0.55 * streak)
        L.tint(smoothstep(1.0, 2.0, -sk) * smoothstep(L.hm * 0.2, L.hm, L.Y), rgb(178, 176, 164), 0.2 * streak)  # washed pale beside them
    pit = smoothstep(1.8, 2.4, L.noise(0.012, beta=1.0))  # pits and spalls
    L.shade(pit, 0.3, 0.3)
    L.hgt = L.hgt - 0.002 * pit
    area = L.wm * L.hm
    li, lm = colonies(L, int(lichen * area * 90), 0.014, 0.05)
    L.tint(li, mix(rgb(142, 148, 128), LICHEN, lm), 0.78)
    L.tint(lm * smoothstep(-0.5, 1.0, L.noise(0.01, beta=1.0)), LICHEN_W, 0.35)
    ly, _ = colonies(L, int(lichen * area * 24), 0.006, 0.016)
    L.tint(ly, LICHEN_Y, 0.7)
    L.hgt = L.hgt + 0.0007 * li + 0.0008 * ly
    mn = L.noise(0.35, beta=2.6) + 0.22 * L.noise(0.04, beta=1.5) + low * 1.3 * smoothstep(L.hm * 0.5, 0.0, L.Y)
    th = 2.3 - 3.0 * moss
    ms = smoothstep(th, th + 0.3, mn)
    fuzz = L.noise(0.012, beta=1.0)
    L.tint(smoothstep(th - 0.5, th, mn) * (1 - ms), rgb(70, 78, 52), 0.45)  # the damp green film round a cushion
    L.shade(np.clip(blur(ms, 1.5) - ms, 0, 1) * 1.5, 0.35, 0.2)
    L.put(ms, mix(MOSS, MOSS2, np.clip(0.4 + 0.3 * fuzz + 0.3 * (mn - th - 0.3), 0, 1)), L.hgt + 0.004 + 0.003 * fuzz, 0.97, 0.9)


def lacquer(L, horiz, wear=0.3, fade=0.5, foot=None, nchecks=5):
    """Vermilion over timber, long out of doors: chalked and faded, checked along the grain, flaked back to
    the grey wood in strips (`foot` = (ground height, how high): all but gone there), grimed by the rain."""
    softwood(L, horiz, rgb(70, 57, 45), rgb(132, 114, 92), 0.55, 0, 0)
    wc, wh = L.col.copy(), L.hgt.copy()
    N = (lambda a, t, beta=1.5: L.noise(a, t, beta)) if horiz else (lambda a, t, beta=1.5: L.noise(t, a, beta))
    g, big, mid = N(0.9, 0.012), L.noise(0.5, beta=2.2), L.noise(0.08, beta=1.8)
    red = mix(VERM_D, VERM_L, np.clip(0.52 + 0.2 * big + 0.12 * mid + 0.07 * g, 0, 1))
    chalk = smoothstep(-0.4, 1.5, L.noise(0.4, beta=2.0) + 0.4 * mid) * fade
    red = mix(red, VERM_CHALK, 0.5 * chalk)
    fl = N(0.30, 0.022, 1.8) + 0.18 * L.noise(0.03, beta=1.6)
    bias = 1.6 * wear - 1.75
    if foot is not None:
        y0, h = foot
        bias = bias + 2.2 * smoothstep(h * (1 + 0.3 * L.noise(0.3, beta=2.0)), 0.0, L.Y - y0)
    gone = smoothstep(0.0, 0.22, fl + bias)
    L.put(1 - gone, red, wh * 0.5 + 0.0007, 0.52 + 0.25 * chalk, 1.0)
    L.put(gone, wc, wh, 0.86)
    L.shade(np.clip(gone - blur(gone, 1.0), 0, 1) * 1.5, 0.3, 0.1)  # under the paint's lifted edge
    checks(L, nchecks, horiz, 0.5, 0.002, 0.55)
    sk = L.noise(0.04, 0.6, 1.6)
    L.tint(smoothstep(0.4, 1.8, sk), rgb(64, 34, 26), 0.34)
    if foot is not None:
        y0, h = foot
        n = L.noise(0.2, beta=2.0)
        L.tint(smoothstep(h * 0.8 * (1 + 0.4 * n), 0.0, L.Y - y0) * (0.4 + 0.6 * smoothstep(-0.5, 1.0, L.noise(0.04, 0.2, 1.5))), ALGAE, 0.5)
        L.tint(smoothstep(0.08, 0.0, L.Y - y0), SOIL, 0.6)


def black_paint(L, horiz, wear=0.3):
    softwood(L, horiz, rgb(70, 57, 45), rgb(132, 114, 92), 0.55, 0, 0)
    wc, wh = L.col.copy(), L.hgt.copy()
    N = (lambda a, t, beta=1.5: L.noise(a, t, beta)) if horiz else (lambda a, t, beta=1.5: L.noise(t, a, beta))
    big = L.noise(0.3, beta=2.0)
    blk = mix(rgb(26, 25, 26), rgb(46, 44, 43), np.clip(0.5 + 0.3 * big + 0.15 * L.noise(0.06, beta=1.8), 0, 1))
    edge = np.minimum(L.Y, L.hm - L.Y)
    gone = smoothstep(0.0, 0.25, N(0.3, 0.02, 1.8) + 0.18 * L.noise(0.03, beta=1.6) + 1.6 * wear - 1.9 + 1.3 * smoothstep(0.05, 0.0, edge))
    L.put(1 - gone, blk, wh * 0.4 + 0.0006, 0.42 + 0.2 * smoothstep(0, 1.5, big), 1.0)
    L.put(gone, wc, wh, 0.86)
    L.tint(smoothstep(0.3, 1.6, L.noise(0.05, 0.5, 1.6)), rgb(96, 92, 84), 0.22)  # dust in the runs
    L.tint(smoothstep(0.16 * (1 + 0.4 * big), 0.0, L.Y), rgb(104, 94, 76), 0.55)  # mud splashed on its foot


def copper(L):
    """A sheet copper capping gone brown and then green, the green in runs down it; a welt every 0.4 m."""
    big, mid = L.noise(0.4, beta=2.2), L.noise(0.05, beta=1.6)
    col = mix(rgb(56, 42, 34), rgb(98, 70, 50), np.clip(0.5 + 0.25 * big + 0.2 * mid, 0, 1))
    L.put(ONE(L), col, 0.0004 * mid, 0.58, 1.0)
    v = smoothstep(0.1, 1.5, L.noise(0.05, 0.3, 1.6) + 0.5 * big + 0.4 * mid)
    L.tint(v, mix(rgb(84, 128, 112), rgb(128, 164, 146), smoothstep(-1, 1, mid)), 0.72)
    L.rough = np.clip(L.rough + 0.3 * v, 0, 1)
    fx = np.abs(((L.X + 0.2) % 0.4) - 0.2)
    welt = smoothstep(0.012, 0.004, fx)
    L.hgt = L.hgt + 0.006 * welt
    L.shade(smoothstep(0.03, 0.012, fx) * (1 - welt), 0.3, 0.3)
    L.tint(welt, rgb(70, 60, 52), 0.5)


def galvanised(L):
    """Hot-dip galvanised tube some years out: dull grey spangle, white bloom, rust starting low down (y = 0)."""
    sp = L.noise(0.02, beta=0.6)
    big = L.noise(0.3, beta=2.0)
    col = np.asarray(GALV, np.float32) * (0.9 + 0.07 * np.sign(sp) * np.minimum(np.abs(sp), 1.5) + 0.06 * big)[..., None]
    L.put(ONE(L), col, 0.0003 * sp, 0.42 + 0.1 * smoothstep(-1, 1, big), 1.0)
    L.tint(smoothstep(0.9, 1.9, L.noise(0.08, beta=2.0)), rgb(196, 198, 196), 0.45)
    L.tint(smoothstep(0.5, 1.8, L.noise(0.015, 0.25, 1.5)), rgb(96, 98, 98), 0.3)
    r = smoothstep(1.0, 1.7, L.noise(0.05, beta=1.8) + 1.4 * smoothstep(0.5, 0.25, L.Y))
    L.tint(r, RUST, 0.7)
    L.rough = np.clip(L.rough + 0.4 * r, 0, 1)
    L.tint(smoothstep(0.42, 0.28, L.Y), SOIL, 0.5)


def hexnet(x, y, s):
    """How far (x, y) is from the nearest wire of a net of hexagons s across."""
    px, py = x / s, y / (s * 1.7320508)
    ax, ay = px - np.round(px), (py - np.round(py)) * 1.7320508
    bx, by = px - 0.5 - np.round(px - 0.5), (py - 0.5 - np.round(py - 0.5)) * 1.7320508
    near = (ax * ax + ay * ay) < (bx * bx + by * by)
    qx, qy = np.abs(np.where(near, ax, bx)), np.abs(np.where(near, ay, by))
    return (0.5 - np.maximum(qx, 0.5 * qx + 0.8660254 * qy)) * s


DECK = dict(bw=0.16, n=7, hm=0.90, ppm=224)  # a deck as laid: seven boards side by side, their length up the region


def paint_deck(kind, seed):
    """A boardwalk's deck from above. kind: "wire" (chicken wire stapled over it), "grit" (two grit strips let
    into each board), "bare" (older, greener)."""
    bw, n, hm, ppm = DECK["bw"], DECK["n"], DECK["hm"], DECK["ppm"]
    L = Layer(bw * n, hm, ppm, seed)
    old = kind == "bare"
    softwood(L, False, WOOD_D, WOOD_L, 0.6 if old else 0.5, 14 if old else 9, 6, None, rib=1.6 if old else 1.2)
    k = np.clip(np.floor(L.X / bw).astype(int), 0, n - 1)
    f = L.X / bw - k
    tn = L.rng.normal(0, 1, n).astype(np.float32)[k]
    L.col = L.col * (1 + 0.10 * tn)[..., None]
    side = np.minimum(f, 1 - f) * bw  # from the board's edge
    end = np.minimum(L.Y, hm - L.Y)  # from its end
    L.hgt = L.hgt + 0.0018 * np.sign(L.rng.normal(0, 1, n))[k].astype(np.float32) * (1 - (2 * f - 1) ** 2)  # cupped, one way or the other
    mid = np.abs(L.Y - hm / 2)
    # the wheels' line: scoured paler, then a film of mud drawn along the way of travel
    track = smoothstep(0.26, 0.08, mid)
    L.tint(track * (0.5 + 0.5 * smoothstep(-1, 1, L.noise(0.6, 0.05, 1.6))), rgb(134, 122, 100), 0.26)
    mud = smoothstep(0.3, 1.5, L.noise(0.5, 0.025, 1.7) + 0.4 * L.noise(0.03, beta=1.4)) * smoothstep(0.22, 0.05, mid)
    L.tint(mud, rgb(82, 68, 50), 0.5)
    # damp, algae and moss where nothing treads: the ends, and along the gaps there
    n1 = 0.5 * L.noise(0.3, beta=2.0) + 0.35 * L.noise(0.04, beta=1.5)
    reach = (0.24 if old else 0.15) * (1 + 0.5 * n1)
    damp = smoothstep(reach * 1.5, 0.0, end)
    L.tint(damp, rgb(58, 54, 42), 0.35)
    alg = smoothstep(reach, 0.0, end) * (0.45 + 0.55 * smoothstep(-0.8, 0.8, L.noise(0.14, 0.02, 1.5)))
    L.tint(alg, mix(ALGAE, ALGAE2, smoothstep(-1, 1, L.noise(0.05, beta=1.8))), 0.7)
    mn = L.noise(0.2, beta=2.5) + 0.25 * L.noise(0.03, beta=1.4) + 1.5 * smoothstep(reach * 0.9, 0.0, end) + 1.1 * smoothstep(0.02, 0.0, side) * smoothstep(0.34, 0.10, end)
    ms = smoothstep(1.75 if old else 2.1, 2.1 if old else 2.45, mn)
    fuzz = L.noise(0.012, beta=1.0)
    L.shade(np.clip(blur(ms, 1.3) - ms, 0, 1) * 1.5, 0.3, 0.2)
    L.put(ms, mix(MOSS, MOSS2, np.clip(0.45 + 0.35 * fuzz, 0, 1)), L.hgt + 0.004 + 0.003 * fuzz, 0.97, 0.9)
    if old:  # leaf mould caught in the grain
        L.tint(smoothstep(1.0, 1.9, L.noise(0.08, beta=2.0) + 0.4 * fuzz), rgb(64, 50, 36), 0.45)
    # nails over the two stringers, a little rust round each
    pts = [((i + fx) * bw, y + L.rng.normal(0, 0.006)) for i in range(n) for fx in (0.22, 0.78) for y in (hm / 2 - 0.29, hm / 2 + 0.29)]
    L.tint(L.discs([(x, y, 0.011) for x, y in pts], 3.0), RUST, 0.45)
    nl = L.discs([(x, y, 0.0045) for x, y in pts], 0.8)
    L.put(nl, rgb(50, 44, 40), L.hgt - 0.001, 0.6)
    if kind == "grit":  # resin-bonded grit let into two grooves in the board
        for i in range(n):
            if i == 4:
                continue  # (one board replaced with a plain one)
            for fx in (0.28, 0.72):
                xc = (i + fx) * bw
                sm = smoothstep(0.0135, 0.0105, np.abs(L.X - xc)) * smoothstep(0.0, 0.012, end - 0.02)
                gr = L.noise(0.004, beta=0.3)
                worn = smoothstep(0.2, 0.0, mid) * smoothstep(-0.5, 1.2, L.noise(0.05, beta=1.6))
                c = mix(rgb(42, 41, 40), rgb(88, 84, 76), np.clip(0.3 + 0.25 * gr + 0.5 * worn, 0, 1))
                L.put(sm * (1 - 0.8 * ms), c, L.hgt + 0.0012 + 0.0009 * gr, 0.96, 1.0)
    if kind == "wire":  # chicken wire, the selvedge wires along the boards' ends, staples
        d = hexnet(L.Y + 0.004 * L.noise(0.3, beta=2.0), L.X * 0.8, 0.026)
        inside = smoothstep(0.022, 0.03, end)
        w = np.clip(1.0 - d * ppm / 1.1, 0, 1) * inside
        sel = np.clip(1.0 - np.abs(end - 0.03) * ppm / 1.0, 0, 1)
        w = np.maximum(w, sel)
        zinc = mix(rgb(150, 152, 150), rgb(110, 88, 66), smoothstep(0.2, 1.4, L.noise(0.15, beta=2.0)))  # zinc, or rust where it has gone
        L.shade(np.clip(blur(w, 0.9) - w * 0.6, 0, 1) * inside, 0.28, 0.1)
        L.put(w * (1 - 0.85 * ms) * 0.8, zinc, L.hgt + 0.0012, 0.5, 1.0)
        st = [(L.rng.uniform(0.2, 0.8) * bw + i * bw, y + L.rng.normal(0, 0.01)) for i in range(n) for y in (0.05, hm / 2 - 0.15, hm / 2 + 0.16, hm - 0.05)]
        L.put(L.lines([((x - 0.007, y), (x + 0.007, y + 0.002)) for x, y in st], 0.003, 0.5), rgb(170, 172, 170), L.hgt + 0.002, 0.4)
    L.shade(smoothstep(0.004, 0.0, side), 0.5, 0.4)  # down the board's arris into the gap
    return L


def paint_map(L):
    """The trailhead's map, as printed: a header with the word TRAILHEAD, a contoured map with a stream, a tarn
    and woods, four loops in the grade colours from a "you are here", a north point and scale bar, a key."""
    ss = 3
    W, H, k = L.w * ss, L.h * ss, L.ppm * ss
    rng = np.random.default_rng(4311)
    X = lambda x: x * k  # noqa: E731
    Y = lambda y: (L.hm - y) * k  # noqa: E731
    im = Image.new("RGB", (W, H), (232, 226, 206))
    mx0, my0, mx1, my1 = 0.045, 0.05, 1.10, 0.87
    w, h = int(X(mx1) - X(mx0)), int(Y(my0) - Y(my1))
    yy, xx = np.mgrid[0:h, 0:w]
    fld = fbm(rng, h, w, 4.6, 1.0, 1.0, 1.0) * 1.0 + 0.9 * np.exp(-(((xx / w - 0.62) / 0.3) ** 2 + ((yy / h - 0.38) / 0.34) ** 2)) - 0.5 * (xx / w < 0.25) * (0.25 - xx / w) * 4
    wood = fbm(rng, h, w, 3.6, 1.0, 1.0, 1.0)
    col = np.empty((h, w, 3), np.float32)
    col[:] = (222, 226, 196)
    col = mix(col, np.array((190, 210, 168), np.float32), smoothstep(-0.1, 0.1, wood)[..., None] * np.ones(3, np.float32))
    col = mix(col, np.array((236, 232, 212), np.float32), smoothstep(1.0, 1.5, fld)[..., None] * np.ones(3, np.float32))  # the open tops
    lev = fld * 5.0
    gy, gx = np.gradient(lev)
    gm = np.hypot(gx, gy) + 1e-6
    fr = np.abs(lev - np.round(lev)) / gm
    line = np.clip(1.6 * ss * 0.5 - fr, 0, 1)
    idx = np.clip(2.6 * ss * 0.5 - np.abs(lev / 4 - np.round(lev / 4)) * 4 / gm, 0, 1)
    col = mix(col, np.array((178, 148, 106), np.float32), (np.maximum(line * 0.6, idx * 0.9))[..., None] * np.ones(3, np.float32))
    tarn = smoothstep(-1.55, -1.62, fld)
    col = mix(col, np.array((150, 190, 214), np.float32), tarn[..., None] * np.ones(3, np.float32))
    col = mix(col, np.array((84, 130, 170), np.float32), (np.clip(1 - np.abs(fld + 1.58) / gm * 5 / (ss * 0.9), 0, 1))[..., None] * np.ones(3, np.float32))
    im.paste(Image.fromarray(np.clip(col, 0, 255).astype(np.uint8)), (int(X(mx0)), int(Y(my1))))
    d = ImageDraw.Draw(im)
    M = lambda u, v: (X(mx0 + u * (mx1 - mx0)), Y(my0 + v * (my1 - my0)))  # noqa: E731
    # a stream down to the map's edge
    pts = [(0.98, 0.05)]
    for i in range(14):
        pts.append((pts[-1][0] - 0.05 + rng.normal(0, 0.012), pts[-1][1] + 0.05 + rng.normal(0, 0.02)))
    d.line([M(*p) for p in pts], fill=(84, 130, 170), width=int(1.4 * ss), joint="curve")
    # a forest road, cased
    road = [(0.0, 0.16), (0.12, 0.17), (0.2, 0.2), (0.34, 0.12), (0.5, 0.1), (0.7, 0.16), (1.0, 0.12)]
    d.line([M(*p) for p in road], fill=(120, 110, 96), width=int(3.4 * ss), joint="curve")
    d.line([M(*p) for p in road], fill=(246, 240, 220), width=int(2.0 * ss), joint="curve")
    T = np.array((0.2, 0.2))
    cols = [(52, 140, 70), (40, 100, 186), (204, 52, 44), (30, 30, 34)]
    loops = [(20, 0.34, 0.10, 0), (48, 0.74, 0.17, 1), (72, 0.66, 0.11, 2), (97, 0.5, 0.06, 3)]
    for ang, ln, wd, gi in loops:
        a = math.radians(ang)
        dr, nr = np.array((math.cos(a), math.sin(a) * 1.25)), np.array((-math.sin(a), math.cos(a) * 1.25))
        ph = rng.uniform(0, 6, 3)
        pp = []
        for s in np.linspace(0, 2 * math.pi, 90):
            e = (1 - math.cos(s)) / 2
            wob = 0.035 * math.sin(3 * s + ph[0]) + 0.025 * math.sin(5 * s + ph[1]) + 0.012 * math.sin(9 * s + ph[2])
            p = T + dr * ln * (e + wob * e) + nr * (wd * math.sin(s) + wob * e * 0.6)
            pp.append(M(float(np.clip(p[0], 0.02, 0.98)), float(np.clip(p[1], 0.03, 0.97))))
        d.line(pp, fill=(250, 248, 240), width=int(4.2 * ss), joint="curve")
        if gi == 3:
            for i in range(0, len(pp) - 3, 5):
                d.line(pp[i:i + 4], fill=cols[gi], width=int(2.4 * ss), joint="curve")
        else:
            d.line(pp, fill=cols[gi], width=int(2.4 * ss), joint="curve")
    x, y = M(*T)
    r = 5.0 * ss
    d.ellipse([x - r, y - r, x + r, y + r], fill=(250, 248, 240), outline=(204, 40, 34), width=int(1.6 * ss))
    d.ellipse([x - r * 0.4, y - r * 0.4, x + r * 0.4, y + r * 0.4], fill=(204, 40, 34))
    d.text((x + r * 1.5, y + r * 0.2), "You are here", fill=(150, 30, 26), font=font(0.03 * k), anchor="lm")
    d.rectangle([M(0.03, 0.07)[0], M(0.03, 0.07)[1] - 0.05 * k, M(0.03, 0.07)[0] + 0.05 * k, M(0.03, 0.07)[1]], fill=(40, 84, 150))
    d.text((M(0.03, 0.07)[0] + 0.025 * k, M(0.03, 0.07)[1] - 0.025 * k), "P", fill=(255, 255, 255), font=font(0.055 * k), anchor="mm")
    d.rectangle([X(mx0), Y(my1), X(mx1), Y(my0)], outline=(70, 80, 70), width=int(1.2 * ss))
    # north point and scale bar
    nx, ny = M(0.93, 0.86)
    d.polygon([(nx, ny - 0.045 * k), (nx - 0.018 * k, ny + 0.02 * k), (nx, ny + 0.006 * k), (nx + 0.018 * k, ny + 0.02 * k)], fill=(50, 56, 50))
    d.text((nx, ny + 0.045 * k), "N", fill=(50, 56, 50), font=font(0.04 * k), anchor="mm")
    sx, sy = M(0.66, 0.045)
    for i in range(4):
        d.rectangle([sx + i * 0.06 * k, sy - 0.008 * k, sx + (i + 1) * 0.06 * k, sy + 0.004 * k], fill=(50, 56, 50) if i % 2 == 0 else (240, 238, 226), outline=(50, 56, 50))
    d.text((sx + 0.25 * k, sy - 0.002 * k), "500 m", fill=(50, 56, 50), font=font(0.03 * k), anchor="lm")
    # the header
    d.rectangle([0, 0, W, Y(0.92)], fill=(36, 76, 58))
    d.text((X(0.05), Y(0.99)), "TRAILHEAD", fill=(244, 240, 226), font=font(0.105 * k), anchor="lm")
    d.text((X(1.57), Y(0.985)), "Trail map", fill=(190, 214, 190), font=font(0.055 * k), anchor="rm")
    d.rectangle([0, Y(0.92), W, Y(0.905)], fill=(206, 170, 70))
    # the key
    kx = 1.15
    d.text((X(kx), Y(0.835)), "Trail grades", fill=(36, 60, 48), font=font(0.062 * k), anchor="lm")
    for i, (nm, ds) in enumerate((("Green", "easy   4 km"), ("Blue", "moderate   9 km"), ("Red", "difficult   14 km"), ("Black", "severe   6 km"))):
        y0 = 0.74 - i * 0.105
        d.rounded_rectangle([X(kx), Y(y0 + 0.036), X(kx + 0.072), Y(y0 - 0.036)], radius=0.008 * k, fill=cols[i])
        ax, ay = X(kx + 0.036), Y(y0)
        d.polygon([(ax, ay - 0.026 * k), (ax - 0.022 * k, ay), (ax - 0.009 * k, ay), (ax - 0.009 * k, ay + 0.024 * k), (ax + 0.009 * k, ay + 0.024 * k), (ax + 0.009 * k, ay), (ax + 0.022 * k, ay)], fill=(250, 250, 244))
        d.text((X(kx + 0.092), Y(y0 + 0.014)), nm, fill=(40, 44, 40), font=font(0.048 * k), anchor="lm")
        d.text((X(kx + 0.092), Y(y0 - 0.022)), ds, fill=(90, 94, 88), font=font(0.03 * k), anchor="lm")
    d.line([X(kx), Y(0.375), X(1.575), Y(0.375)], fill=(150, 150, 136), width=int(0.8 * ss))
    d.text((X(kx), Y(0.335)), "Ride within your limits", fill=(36, 60, 48), font=font(0.04 * k), anchor="lm")
    for i in range(9):  # small print
        y0 = 0.29 - i * 0.024
        if i in (4,):
            continue
        d.line([X(kx), Y(y0), X(kx + rng.uniform(0.27, 0.42)), Y(y0)], fill=(128, 130, 120), width=int(1.3 * ss))
    for i, c in enumerate(((204, 52, 44), (40, 100, 186), (206, 170, 70))):  # a row of roundels: helmet, give way, in an emergency
        cx, cy = X(kx + 0.04 + i * 0.1), Y(0.075)
        d.ellipse([cx - 0.034 * k, cy - 0.034 * k, cx + 0.034 * k, cy + 0.034 * k], fill=(250, 250, 244), outline=c, width=int(2.2 * ss))
        d.ellipse([cx - 0.012 * k, cy - 0.012 * k, cx + 0.012 * k, cy + 0.012 * k], fill=c)
    a = np.asarray(im.resize((L.w, L.h), Image.LANCZOS), np.float32) / 255.0
    # printed, then ten summers behind glazing: faded (the reds most), stained from the foot, dusty, a sheen
    grey = a.mean(-1, keepdims=True)
    fade = (0.32 + 0.1 * L.noise(0.6, beta=2.0))[..., None]
    a = mix(a, grey * np.array((1.0, 1.02, 1.03), np.float32) * 0.5 + 0.47, fade)
    a[..., 0] = mix(a[..., 0], a[..., 1:].mean(-1), 0.18 * (a[..., 0] > a[..., 1] + 0.1))
    L.put(ONE(L), a, 0.0, 0.14, 1.0)
    n = 0.5 * L.noise(0.4, beta=2.0) + 0.3 * L.noise(0.05, beta=1.6)
    tide = smoothstep(0.09 * (1 + 0.9 * n), 0.0, L.Y) + 0.8 * smoothstep(0.2 * (1 + n), 0.0, np.hypot(L.X - L.wm, L.Y - 0.0))
    L.tint(tide, rgb(150, 132, 94), 0.4)
    L.tint(smoothstep(0.035 * (1 + n), 0.0, L.Y) * smoothstep(-0.5, 0.8, L.noise(0.05, beta=1.6)), ALGAE, 0.55)
    edge = np.minimum(np.minimum(L.X, L.wm - L.X), np.minimum(L.Y, L.hm - L.Y))
    L.shade(smoothstep(0.02, 0.0, edge), 0.3, 0.3)  # under the frame's rebate
    dust = smoothstep(-0.2, 1.6, L.noise(0.25, beta=2.0) + 0.3 * L.noise(0.02, beta=1.2))
    L.tint(dust, rgb(170, 166, 150), 0.14)
    L.tint(smoothstep(2.6, 2.9, L.noise(0.02, beta=1.4)), rgb(70, 64, 52), 0.5)  # fly specks, bird lime
    L.rough = np.clip(0.12 + 0.3 * dust + 0.4 * np.clip(tide, 0, 1), 0, 1)
    sheen = smoothstep(0.25, 0.0, np.abs((L.X * 0.6 + L.Y) - 0.95)) * 0.05
    L.col = np.clip(L.col + sheen[..., None], 0, 1)


def paint_plate(L, g, disc):
    """A waymark: the grade colour with a white ring and a white arrow pointing up, sun-faded, scuffed, two screws."""
    c, wm = L.wm / 2, L.wm
    base = mix(GRADES[g], rgb(176, 180, 170), 0.26 if g < 3 else 0.14)
    L.put(ONE(L), base * (1 + 0.07 * L.noise(0.04, beta=2.0))[..., None], 0.0, 0.5, 1.0)
    d = np.hypot(L.X - c, L.Y - c) if disc else np.maximum(np.abs(L.X - c), np.abs(L.Y - c))
    white = rgb(226, 226, 214)
    L.put(smoothstep(0.003, 0.0015, np.abs(d - wm * 0.415)), white, 0.0002, 0.5)
    s = wm * 0.26
    arrow = poly_mask(L, [(c, c + s * 1.15), (c - s, c + s * 0.05), (c - s * 0.4, c + s * 0.05), (c - s * 0.4, c - s * 1.05), (c + s * 0.4, c - s * 1.05), (c + s * 0.4, c + s * 0.05), (c + s, c + s * 0.05)])
    L.put(arrow, white, 0.0003, 0.5)
    L.tint(smoothstep(0.2, 1.6, L.noise(0.03, beta=1.8)), rgb(200, 200, 190), 0.25)  # chalked in the sun
    sc = L.lines([((L.rng.uniform(0, wm), L.rng.uniform(0, wm)), (L.rng.uniform(0, wm), L.rng.uniform(0, wm))) for _ in range(5)], 0.0012, 0.4)
    L.tint(sc, rgb(190, 190, 182), 0.5)
    n = L.noise(0.03, beta=1.8)
    L.tint(smoothstep(wm * 0.45 * (1 + 0.5 * n), 0.0, L.Y) * 0.8 + smoothstep(0.8, 1.8, L.noise(0.01, 0.06, 1.5)) * 0.6, rgb(86, 84, 66), 0.4)  # green-grey dirt from below, runs
    scr = [(c, c + wm * 0.345), (c, c - wm * 0.345)]
    L.tint(L.discs([(x, y - 0.004, 0.008) for x, y in scr], 4.0), RUST, 0.5)
    L.put(L.discs([(x, y, 0.0048) for x, y in scr], 0.8), rgb(120, 118, 112), 0.0008, 0.4)
    L.shade(L.lines([((x - 0.003, y - 0.003), (x + 0.003, y + 0.003)) for x, y in scr], 0.0012, 0.3), 0.6)
    L.shade(smoothstep(wm * 0.47, wm * 0.5, d), 0.35)


POST = dict(w=0.12, bev=0.007, h=1.30, ch=0.022, cap=0.20, paint=0.115, ppm=256)
POST_PER = 4 * (POST["w"] - 2 * POST["bev"]) + 4 * POST["bev"] * math.sqrt(2)
PILLAR = dict(x0=1.75, x1=1.58, r0=0.20, r1=0.165, top=4.72, stone=0.18, band=0.56, split=2.24)
MAPW, MAPH = 1.62, 1.06


def crop(L, y0, y1, seed):
    """A copy of the layer's rows between the heights y0 and y1, as a layer of its own."""
    r0, r1 = int(round((L.hm - y1) * L.ppm)), int(round((L.hm - y0) * L.ppm))
    C = Layer(L.wm, (r1 - r0) / L.ppm, L.ppm, seed)
    C.col, C.hgt, C.rough, C.ao = (a[r0:r1].copy() for a in (L.col, L.hgt, L.rough, L.ao))
    return C


def paint():
    atl = Atlas(ATLAS)
    # --- the waymark posts: all four sides round the region, the ground 0.3 m up it
    L = Layer(0.50, POST["h"] + FOOT + 0.02, POST["ppm"], 4101)
    softwood(L, False, grey=0.5, nchecks=9, knots=5, green=(FOOT, 0.42), rib=1.4)
    top = smoothstep(0.5, 0.0, L.hm - L.Y)
    L.tint(top * smoothstep(-0.5, 1.2, L.noise(0.02, 0.3, 1.5)), rgb(132, 128, 114), 0.3)  # silvered towards the top
    L.tint(smoothstep(0.9, 1.8, L.noise(0.03, 0.5, 1.6)) * top, rgb(54, 50, 42), 0.35)  # the rain's runs from the end grain
    atl.add("post", L)
    for g in range(4):  # the top of it, dipped in the grade colour and weathered back to the grain
        C = crop(L, L.hm - 0.02 - POST["cap"], L.hm - 0.02, 4110 + g)
        y0 = C.hm - POST["paint"] + 0.006 * C.noise(0.05, beta=1.8)
        on = smoothstep(-0.003, 0.003, C.Y - y0)
        gone = smoothstep(0.1, 0.5, C.noise(0.012, 0.18, 1.5) + 0.5 * C.noise(0.02, beta=1.3) - 0.35 + 0.9 * smoothstep(0.03, 0.0, C.hm - C.Y))
        for kk in range(5):  # worn through on the arrises first
            gone = np.maximum(gone, smoothstep(0.014, 0.004, np.abs(C.X - (0.02 + kk * POST_PER / 4))) * smoothstep(-0.8, 0.6, C.noise(0.01, 0.1, 1.4)))
        pc = mix(GRADES[g], rgb(168, 172, 160), 0.22 if g < 3 else 0.10) * (0.9 + 0.12 * C.noise(0.01, 0.2, 1.5))[..., None]
        cov = on * (1 - gone)
        C.col = mix(C.col, pc * (0.82 + 0.18 * (C.col.mean(-1) / max(float(C.col.mean()), 1e-6)).clip(0.5, 1.5))[..., None], cov * 0.93)
        C.rough = C.rough * (1 - cov) + 0.62 * cov
        C.tint(smoothstep(0.03, 0.0, np.abs(C.Y - y0 + 0.02)) * (1 - on) * smoothstep(0.3, 1.5, C.noise(0.008, 0.08, 1.5)), pc, 0.35)  # a few runs below the line
        atl.add("cap%d" % g, C)
        P = Layer(0.10, 0.10, 640, 4120 + g)
        paint_plate(P, g, g % 2 == 0)
        atl.add("plate%d" % g, P)
    for key, seed in (("endp", 4130), ("endo", 4131)):
        L = Layer(0.14, 0.14, 256, seed)
        bb.end_grain(L, WOOD_D * 0.9, WOOD_L * 1.02, 11)
        L.tint(smoothstep(-0.5, 1.2, L.noise(0.05, beta=2.0)), WOOD_G, 0.45)
        checks(L, 3, True, 0.08, 0.002, 0.6)
        L.tint(smoothstep(0.6, 1.6, L.noise(0.04, beta=2.0)), ALGAE, 0.3)
        atl.add(key, L)
    # --- the trailhead: oak posts, sawn rails and boards, cedar shingles, the map, the name board, the hoops
    L = Layer(0.58, 2.26 + FOOT + 0.02, 128, 4201)
    softwood(L, False, OAK_D, OAK_L, 0.4, 12, 3, (FOOT, 0.5), rib=0.8)
    L.tint(smoothstep(0.5, 1.7, L.noise(0.04, 0.6, 1.6)), rgb(44, 38, 32), 0.3)  # the tannin's black runs
    atl.add("oak", L)
    L = Layer(2.05, 0.34, 144, 4202)
    softwood(L, True, WOOD_D, WOOD_L, 0.42, 9, 6, None)
    L.tint(smoothstep(0.6, 1.7, L.noise(0.3, 0.05, 1.8)), ALGAE, 0.22)
    atl.add("beam", L)
    L = Layer(1.25, 0.76, 160, 4203)
    L.mat(ONE(L), tiles(L, 0.125, 0.11, [rgb(132, 126, 114), rgb(114, 108, 96), rgb(146, 140, 128), rgb(104, 94, 80), rgb(124, 120, 112)], thick=0.011, gapw=0.004, jw=0.45, tone=0.14, ragged=0.007))
    gr = L.noise(0.004, 0.2, 1.2)
    L.col = L.col * (1 + 0.10 * gr)[..., None]
    L.hgt = L.hgt + 0.0006 * gr
    L.tint(smoothstep(0.3, 1.6, L.noise(0.03, 0.5, 1.6)), rgb(52, 48, 42), 0.3)
    li, _ = colonies(L, 40, 0.01, 0.03)
    L.tint(li, LICHEN, 0.6)
    mn = L.noise(0.3, beta=2.5) + 0.25 * L.noise(0.03, beta=1.4) + 0.9 * smoothstep(0.25, 0.0, np.abs(L.Y - 0.62)) + 0.5 * smoothstep(0.76, 0.3, L.Y) - 0.3
    ms = smoothstep(1.55, 1.95, mn)
    fz = L.noise(0.012, beta=1.0)
    L.shade(np.clip(blur(ms, 1.3) - ms, 0, 1) * 1.5, 0.3, 0.2)
    L.put(ms, mix(MOSS, MOSS2, np.clip(0.45 + 0.35 * fz, 0, 1)), L.hgt + 0.005 + 0.004 * fz, 0.97, 0.9)
    atl.add("shingle", L)
    L = Layer(MAPW, MAPH, 240, 4310)
    paint_map(L)
    atl.add("map", L)
    L = Layer(1.76, 0.13, 200, 4204)  # the name board: routed, the letters picked out in cream
    softwood(L, True, rgb(46, 36, 28), rgb(92, 72, 52), 0.25, 4, 2, None)
    tm = text_mask(L, "TRAILHEAD", 0.0, 0.062, 0.086)
    tw = float(np.argwhere(tm.max(0) > 0.3).max()) / L.ppm if tm.max() > 0.3 else 1.0
    tm = np.roll(tm, int((L.wm - tw) / 2 * L.ppm), axis=1)
    L.shade(np.clip(blur(tm, 1.2) - tm * 0.5, 0, 1), 0.35, 0.3)
    L.put(tm * (0.8 + 0.2 * smoothstep(-1.2, 0.3, L.noise(0.03, beta=1.5))), rgb(226, 218, 192), L.hgt - 0.003, 0.6)
    for x in (0.06, L.wm - 0.06):
        L.put(L.discs([(x, 0.065, 0.008)], 0.8), rgb(58, 52, 48), 0.001, 0.5)
        L.tint(L.discs([(x, 0.055, 0.014)], 4.0), RUST, 0.3)
    L.tint(smoothstep(0.5, 1.6, L.noise(0.3, 0.03, 1.6)), ALGAE, 0.25)
    atl.add("name", L)
    L = Layer(0.16, 1.1, 160, 4205)
    galvanised(L)
    atl.add("galv", L)
    # --- the boardwalks
    for key, seed in (("wire", 4401), ("grit", 4402), ("bare", 4403)):
        atl.add("deck_" + key, paint_deck(key, seed))
    L = Layer(0.9, 0.18, 160, 4404)  # a board's edge, a stringer's side: damp, green
    softwood(L, True, WOOD_D * 0.9, WOOD_L * 0.92, 0.4, 5, 2, None)
    L.tint(smoothstep(-0.6, 1.0, L.noise(0.2, 0.04, 1.6)), ALGAE, 0.42)
    L.tint(smoothstep(0.08, 0.0, L.Y), SOIL, 0.5)
    atl.add("edge", L)
    # --- granite: an upright face (runs from the top), a top, a roof slope, the shaft; then the same mossed over
    for sfx, ms, li, seed in (("", 0.13, 0.6, 4501), ("m", 0.42, 0.8, 4511)):
        L = Layer(1.0, 0.45, 200, seed)
        granite(L, ms * 0.8, li, 0.7, low=0.5)
        atl.add("gside" + sfx, L)
        L = Layer(0.56, 0.56, 200, seed + 1)
        granite(L, ms * 1.25, li * 1.1, 0.0)
        L.tint(smoothstep(0.2, 1.4, L.noise(0.12, beta=2.2)), rgb(74, 68, 56), 0.3)  # dirt lying on it
        atl.add("gtop" + sfx, L)
        L = Layer(1.04, 0.60, 200, seed + 2)
        granite(L, ms * 1.2, li * 1.1, 0.45, low=0.9)
        atl.add("groof" + sfx, L)
        L = Layer(0.74, 0.80, 200, seed + 3)
        granite(L, ms * 0.9, li * 0.9, 0.8, low=1.0)
        L.tint(smoothstep(0.1, 0.0, L.Y), SOIL, 0.45)
        atl.add("gshaft" + sfx, L)
    L = Layer(0.08, 0.08, 200, 4520)  # inside the fire box
    L.put(ONE(L), np.asarray(rgb(14, 13, 12), np.float32) * (1 + 0.3 * L.noise(0.03, beta=1.5))[..., None], 0.0, 0.95, 0.5)
    atl.add("dark", L)
    # --- the torii: the pillar's foot above the black band (flaked to the wood), the pillar, the beams, the black, the copper
    half = math.pi * PILLAR["r0"]
    L = Layer(half, PILLAR["split"] - PILLAR["band"] + 0.02, 192, 4601)
    lacquer(L, False, 0.42, 0.5, (0.0, 0.55), 6)
    atl.add("vfoot", L)
    L = Layer(half, 1.30, 192, 4602)
    lacquer(L, False, 0.26, 0.6, None, 6)
    atl.add("verm", L)
    L = Layer(2.4, 0.42, 128, 4603)
    lacquer(L, True, 0.3, 0.6, None, 8)
    atl.add("vbeam", L)
    L = Layer(0.3, 0.3, 128, 4604)  # a beam's cut end: the paint all but gone from the end grain
    bb.end_grain(L, rgb(70, 57, 45), rgb(128, 110, 90), 9)
    L.tint(smoothstep(-0.3, 0.9, L.noise(0.06, beta=1.8)), VERM_D * 1.1, 0.6)
    checks(L, 3, False, 0.2, 0.003, 0.6)
    atl.add("vend", L)
    L = Layer(half, 0.42, 160, 4605)
    black_paint(L, False, 0.35)
    atl.add("black", L)
    L = Layer(2.4, 0.17, 128, 4606)
    black_paint(L, True, 0.3)
    atl.add("blackbeam", L)
    L = Layer(2.4, 0.26, 128, 4607)
    copper(L)
    atl.add("copper", L)
    return atl


# ----------------------------------------------------------------------------------------------
# the waymark posts
# ----------------------------------------------------------------------------------------------
def post_build(R, g):
    m = Mesh(4100 + g)
    w, b, h, ch = POST["w"], POST["bev"], POST["h"], POST["ch"]
    hw = w / 2
    # round the post from the +X face's near corner: (x, z) and the side each point belongs to
    prof = [(hw, hw - b), (hw, -hw + b), (hw - b, -hw), (-hw + b, -hw), (-hw, -hw + b), (-hw, hw - b), (-hw + b, hw), (hw - b, hw)]
    fn = [V(1, 0, 0), V(1, 0, 0), V(0, 0, -1), V(0, 0, -1), V(-1, 0, 0), V(-1, 0, 0), V(0, 0, 1), V(0, 0, 1)]
    cs = [0.02]
    for k in range(8):
        cs.append(cs[-1] + math.hypot(prof[(k + 1) % 8][0] - prof[k][0], prof[(k + 1) % 8][1] - prof[k][1]))

    def sides(reg, y0, y1, v0, v1, inset=0.0, tilt=0.0):
        for k in range(8):
            k1 = (k + 1) % 8
            sc = (hw - inset) / hw
            p = [V(prof[k][0], y0, prof[k][1]), V(prof[k1][0], y0, prof[k1][1]), V(prof[k1][0] * sc, y1, prof[k1][1] * sc), V(prof[k][0] * sc, y1, prof[k][1] * sc)]
            n0, n1 = unit(fn[k] + UP * tilt), unit(fn[k1] + UP * tilt)
            m.poly(p, [reg.uv(cs[k], v0), reg.uv(cs[k + 1], v0), reg.uv(cs[k + 1], v1), reg.uv(cs[k], v1)], n0 + n1, [n0, n1, n1, n0])
    capy = h - POST["cap"]
    sides(R["post"], -FOOT, capy, 0.0, capy + FOOT)
    cr = R["cap%d" % g]
    sides(cr, capy, h - ch, 0.0, POST["cap"] - ch)
    sides(cr, h - ch, h, POST["cap"] - ch, POST["cap"], inset=ch, tilt=1.0)  # the top weathered four ways
    sc = (hw - ch) / hw
    cap(m, R["endp"], [V(x * sc, h, z * sc) for x, z in prof], UP, fit=True)
    pl, pr, py, pt = R["plate%d" % g], 0.046, h - POST["cap"] - 0.075, 0.003
    for s in (1, -1):  # the waymark on the two faces that look along the trail
        x = s * (hw + pt)
        if g % 2 == 0:
            n = 14
            loop = [V(x, py + pr * math.cos(2 * math.pi * j / n), pr * math.sin(2 * math.pi * j / n)) for j in range(n)]
        else:
            loop = [V(x, py + a * pr, c * pr) for a, c in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        cap(m, pl, loop, V(s, 0, 0), e1=V(0, 0, -s), fit=True)
        loft(m, R["galv"], [[p - V(s * pt, 0, 0) for p in loop], loop], True, crease="all" if g % 2 else (), uw=0.02, v0=0.6)
    rng = np.random.default_rng(4140 + g)
    shear(m, rng.uniform(-0.03, 0.03), rng.uniform(0.012, 0.03) * (1 if g % 2 else -1))  # (a degree or two)
    return m


# ----------------------------------------------------------------------------------------------
# the trailhead
# ----------------------------------------------------------------------------------------------
TH = dict(pz=0.95, pw=0.14, ptop=2.26, half=0.62, ridge=2.78, rise=0.42, thick=0.07, l=1.25, f0=0.90, f1=2.10, fw=0.07, fd=0.06)


def roof_under(x):
    return TH["ridge"] - TH["thick"] - TH["rise"] / TH["half"] * abs(x)


def trailhead_build(R, lod=0):
    m = Mesh(4200)
    c = TH
    oak, beam, endo = R["oak"], R["beam"], R["endo"]
    pz, pw = c["pz"], c["pw"]
    bv = 0.012 if lod == 0 else 0.0
    for s in (-1, 1):
        bar(m, oak, V(0, -FOOT, s * pz), V(0, c["ptop"], s * pz), pw, pw, up=V(1, 0, 0), bev=bv, caps=(False, False), vert=True, l0=0.0)
        # the frame on each post: a tie, two rafters and a king post, knee braces up to the tie
        bar(m, beam, V(-0.53, c["ptop"] + 0.045, s * pz), V(0.53, c["ptop"] + 0.045, s * pz), 0.08, 0.09, bev=0.005 if lod == 0 else 0, end=endo)
        if lod == 0:
            for sx in (-1, 1):
                bar(m, beam, V(sx * 0.56, roof_under(0.56) - 0.035, s * pz), V(sx * 0.02, roof_under(0.02) - 0.035, s * pz), 0.06, 0.07, bev=0, caps=(True, False), end=endo)
                bar(m, beam, V(sx * 0.07, 1.96, s * pz), V(sx * 0.34, c["ptop"] + 0.01, s * pz), 0.06, 0.05, up=V(0, 0, 1), bev=0, caps=(False, False))
            bar(m, beam, V(0, c["ptop"] + 0.09, s * pz), V(0, roof_under(0) - 0.06, s * pz), 0.07, 0.07, up=V(1, 0, 0), bev=0, caps=(False, False))
    if lod == 0:  # the ridge piece and two purlins
        bar(m, beam, V(0, roof_under(0) - 0.045, -c["l"] + 0.06), V(0, roof_under(0) - 0.045, c["l"] - 0.06), 0.06, 0.09, bev=0, end=endo)
        for sx in (-1, 1):
            bar(m, beam, V(sx * 0.42, roof_under(0.42) - 0.03, -c["l"] + 0.06), V(sx * 0.42, roof_under(0.42) - 0.03, c["l"] - 0.06), 0.06, 0.06, bev=0, end=endo)
    # the roof: shingles on boards, barge boards, a ridge capping
    sh = R["shingle"]
    hf, rd, th, ln = c["half"], c["ridge"], c["thick"], c["l"]
    ey = rd - c["rise"]
    for sx in (-1, 1):
        e0, e1, r0, r1 = V(sx * hf, ey, -ln), V(sx * hf, ey, ln), V(0, rd, -ln), V(0, rd, ln)
        nrm = V(sx * c["rise"], hf, 0)
        if sx > 0:
            e0, e1, r0, r1 = e1, e0, r1, r0
        band(m, sh, e0, e1, r0, r1, nrm, v0=0.0)
        dn = V(0, th, 0)
        band(m, beam, e0 - dn, e1 - dn, r0 - dn, r1 - dn, -nrm)
        m.quad(R["edge"], e0 - dn, e1 - dn, e1, e0, V(sx, 0, 0))  # the eave
        for sz in (-1, 1):  # barge boards
            a, b = V(sx * (hf + 0.01), ey - 0.02, sz * (ln + 0.012)), V(0, rd - 0.02, sz * (ln + 0.012))
            bar(m, beam, a, b + V(0, 0.0, 0), 0.024, 0.11, up=V(0, 1, 0), bev=0, caps=(True, False), end=endo)
    if lod == 0:
        for sx in (-1, 1):
            a, b = V(sx * 0.055, rd - 0.03 + 0.012, -ln - 0.02), V(sx * 0.055, rd - 0.03 + 0.012, ln + 0.02)
            bar(m, beam, a, b, 0.115, 0.02, up=V(sx * c["rise"], hf, 0), bev=0, end=endo)
    # the board: a frame, the map behind glazing on both faces
    f0, f1, fw, fd = c["f0"], c["f1"], c["fw"], c["fd"]
    zi = pz - pw / 2
    fb = 0.006 if lod == 0 else 0.0
    for y in (f0 + fw / 2, f1 - fw / 2):
        bar(m, beam, V(0, y, -zi), V(0, y, zi), fd, fw, bev=fb, caps=(False, False))
    for s in (-1, 1):
        bar(m, beam, V(0, f0 + fw, s * (zi - fw / 2)), V(0, f1 - fw, s * (zi - fw / 2)), fw, fd, up=V(0, 0, 1), bev=fb, caps=(False, False))
    mp = R["map"]
    za, y0, y1 = zi - fw, f0 + fw, f1 - fw
    for s in (-1, 1):
        x = s * 0.012
        m.quad(mp, V(x, y0, s * za), V(x, y0, -s * za), V(x, y1, -s * za), V(x, y1, s * za), V(s, 0, 0), fit=True)
    # the name board over it, a rail under it
    nm = R["name"]
    ya, yb = f1, f1 + 0.13
    for s in (-1, 1):
        x = s * 0.016
        m.quad(nm, V(x, ya, s * zi), V(x, ya, -s * zi), V(x, yb, -s * zi), V(x, yb, s * zi), V(s, 0, 0), fit=True)
    m.quad(beam, V(-0.016, yb, -zi), V(-0.016, yb, zi), V(0.016, yb, zi), V(0.016, yb, -zi), UP)
    m.quad(beam, V(-0.016, ya, -zi), V(-0.016, ya, zi), V(0.016, ya, zi), V(0.016, ya, -zi), -UP)
    bar(m, beam, V(0, 0.52, -zi), V(0, 0.52, zi), 0.05, 0.09, bev=fb, caps=(False, False))
    # three hoops of galvanised tube to lean a bike on
    gv = R["galv"]
    rng = np.random.default_rng(4290)
    for i, z in enumerate((0.8, 0.0, -0.8)):
        x0, x1, top, rc, rt = 1.0, 1.6, 0.75 - 0.024, 0.11, 0.024
        path = [V(x0, -FOOT, z), V(x0, 0.25, z)] if lod == 0 else [V(x0, -FOOT, z)]
        na = 4 if lod == 0 else 1
        for j in range(na + 1):
            a = math.pi / 2 * j / na
            path.append(V(x0 + rc - rc * math.cos(a), top - rc + rc * math.sin(a), z))
        for j in range(na + 1):
            a = math.pi / 2 * j / na
            path.append(V(x1 - rc + rc * math.sin(a), top - rc + rc * math.cos(a), z))
        path += [V(x1, 0.25, z), V(x1, -FOOT, z)] if lod == 0 else [V(x1, -FOOT, z)]
        k = rng.uniform(-0.03, 0.03)
        path = [p + V(0, 0, k * max(p[1], 0.0)) for p in path]
        ln_ = sum(np.linalg.norm(b - a) for a, b in zip(path, path[1:]))
        t = Mesh(4291 + i)
        tube(t, gv, path, rt, 8 if lod == 0 else 4, v0=0.0, fit=True)
        # the rust is at the region's foot: both legs stand in it (the second half runs back down the region)
        t.verts = [(x, max(y, -FOOT), z_) for x, y, z_ in t.verts]
        m.merge(t)
        del ln_
    return m


def trailhead_far(R):
    m = Mesh(4298)
    c = TH
    pz, pw = c["pz"], c["pw"]
    for s in (-1, 1):
        for sx in (-1, 1):
            x = sx * pw / 2
            m.quad(R["oak"], V(x, -FOOT, s * pz - sx * pw / 2), V(x, -FOOT, s * pz + sx * pw / 2), V(x, c["ptop"], s * pz + sx * pw / 2), V(x, c["ptop"], s * pz - sx * pw / 2), V(sx, 0, 0), u0=0.0, v0=0.0)
    zi = pz - pw / 2
    for s in (-1, 1):
        m.quad(R["map"], V(s * 0.03, c["f0"], s * zi), V(s * 0.03, c["f0"], -s * zi), V(s * 0.03, c["f1"], -s * zi), V(s * 0.03, c["f1"], s * zi), V(s, 0, 0), fit=True)
    hf, rd, ln = c["half"], c["ridge"], c["l"]
    ey = rd - c["rise"]
    for sx in (-1, 1):
        m.quad(R["shingle"], V(sx * hf, ey, -sx * -ln), V(sx * hf, ey, sx * -ln), V(0, rd, sx * -ln), V(0, rd, -sx * -ln), V(sx * c["rise"], hf, 0), fit=True)
    for sz in (-1, 1):
        m.poly([V(-hf, ey, sz * ln), V(hf, ey, sz * ln), V(0, rd, sz * ln)], [R["beam"].uv(0.1, 0.02), R["beam"].uv(1.3, 0.02), R["beam"].uv(0.7, 0.3)], V(0, 0, sz))
    # (the hoops are too thin to see from where this is drawn: left out)
    return m


# ----------------------------------------------------------------------------------------------
# the boardwalks
# ----------------------------------------------------------------------------------------------
BW = dict(top=0.063, thick=0.038, half=0.43, sz=0.29, sw=0.05, sh=0.145, post=0.075, down=0.8)
BW_KIND = ["wire", "grit", "bare"]


def boardwalk_build(R, i):
    m = Mesh(4400 + i)
    rng = np.random.default_rng(4410 + i)
    c = BW
    deck, edge, endp = R["deck_" + BW_KIND[i]], R["edge"], R["endp"]
    old = i == 2
    # the boards' widths and the gaps between them, to exactly two metres
    n = (13, 14, 12)[i]
    ws = rng.uniform(0.85, 1.15, n) * (1.0 if not old else rng.choice([0.85, 1.0, 1.25], n))
    gs = rng.uniform(0.004, 0.011 if not old else 0.018, n)
    ws = ws * (2.0 - gs.sum()) / ws.sum()
    bw, ncell, dh = DECK["bw"], DECK["n"], DECK["hm"]
    x = -1.0 + gs[0] / 2
    bev = 0.004
    for kx in range(n):
        x0, x1 = x, x + ws[kx]
        x = x1 + (gs[kx] / 2 + gs[(kx + 1) % n] / 2)
        cup = rng.choice([-1, 1]) * rng.uniform(0.0008, 0.0022)
        y1 = c["top"] - max(cup, 0.0) - rng.uniform(0.0, 0.0025 if not old else 0.004)
        y0 = y1 - c["thick"]
        za, zb = -c["half"] + rng.uniform(0.0, 0.016 if not old else 0.03), c["half"] - rng.uniform(0.0, 0.016 if not old else 0.03)
        if kx == n // 2:
            za, zb = -c["half"], c["half"]  # (one board the full width, so every section is)
        if old and kx == 3:
            zb -= 0.07  # one split off short
        ska, skb = rng.normal(0, 0.012), rng.normal(0, 0.012)  # ends not sawn quite square
        if kx == n // 2:
            ska, skb, y1 = 0.0, 0.0, c["top"] - max(cup, 0.0)
            y0 = y1 - c["thick"]
        xm = (x0 + x1) / 2
        cell = kx % ncell
        rev = (kx // ncell) % 2 == 1  # (the second run of cells the other way about)
        sec = [(x0, y0), (x0, y1 - bev), (x0 + bev, y1), (xm, y1 + cup), (x1 - bev, y1), (x1, y1 - bev), (x1, y0)]
        nr = [V(-1, 0, 0), V(-1, 0, 0), unit(V(-0.25, 1, 0)), UP, unit(V(0.25, 1, 0)), V(1, 0, 0), V(1, 0, 0)]
        nr2 = [V(-1, 0, 0), unit(V(-0.25, 1, 0)), unit(V(-0.25, 1, 0)), UP, unit(V(0.25, 1, 0)), unit(V(0.25, 1, 0)), V(1, 0, 0)]
        Z = lambda px, zz, sk: zz + sk * (px - xm)  # noqa: E731

        def tuv(px, z):
            f = (px - x0) / (x1 - x0)
            u = (cell + 0.04 + 0.92 * (1 - f if rev else f)) * bw
            v = dh / 2 + (-z if rev else z)
            return deck.uv(u, v)
        ev0 = rng.uniform(0.0, edge.hm - c["thick"])
        for a in range(6):
            (xa, ya), (xb, yb) = sec[a], sec[a + 1]
            pts = [V(xa, ya, Z(xa, za, ska)), V(xa, ya, Z(xa, zb, skb)), V(xb, yb, Z(xb, zb, skb)), V(xb, yb, Z(xb, za, ska))]
            if a in (0, 5):  # the board's edges
                na = nr[0] if a == 0 else nr[6]
                va, vb = (ev0, ev0 + c["thick"] - bev) if a == 0 else (ev0 + c["thick"] - bev, ev0)
                uu = [edge.uv(0.01, va), edge.uv(0.01 + (zb - za), va), edge.uv(0.01 + (zb - za), vb), edge.uv(0.01, vb)]
                m.poly(pts, uu, na, [na] * 4)
            else:
                na, nb = (nr[a], nr2[a + 1]) if a in (1, 4) else (nr2[a], nr2[a + 1])
                uu = [tuv(xa, pts[0][2]), tuv(xa, pts[1][2]), tuv(xb, pts[2][2]), tuv(xb, pts[3][2])]
                m.poly(pts, uu, na + nb, [na, na, nb, nb])
        m.quad(edge, V(x0, y0, za), V(x0, y0, zb), V(x1, y0, zb), V(x1, y0, za), -UP)
        for zz, sk, sg in ((za, ska, -1), (zb, skb, 1)):
            cap(m, endp, [V(px, py, Z(px, zz, sk)) for px, py in sec], V(0, 0, sg), e1=V(1, 0, 0))
    # two stringers the section's whole length, short posts beside them going well down
    ytop = c["top"] - c["thick"] - 0.004
    for s in (-1, 1):
        z = s * c["sz"]
        bar(m, R["beam"], V(-1.0, ytop - c["sh"] / 2, z), V(1.0, ytop - c["sh"] / 2, z), c["sw"], c["sh"], bev=0, end=R["endo"])
        for px in (-0.62, 0.58):
            pz = z + s * (c["sw"] / 2 + c["post"] / 2)
            bar(m, R["post"], V(px, -c["down"], pz), V(px, ytop - 0.012, pz), c["post"], c["post"], up=V(1, 0, 0), bev=0.005, end=endp, caps=(False, True), vert=True, l0=0.0)
    return m


# ----------------------------------------------------------------------------------------------
# the stone lanterns
# ----------------------------------------------------------------------------------------------
HEX = math.pi / 6  # the six-sided parts have a flat towards +Z (the fire box's front opening) and corners on +X and -X


def chip(rng, n, k=0.05, p=0.4):
    """A factor for each corner of a ring: some knocked in a little."""
    return [1.0 - (rng.uniform(0.3, 1.0) * k if rng.random() < p else 0.0) for _ in range(n)]


def hex_step(m, R, sfx, r, y0, y1, rng, bev=0.012, top_to=None, chips=0.035, lod=0):
    """A six-sided course from y0 up to y1: its faces, a worn arris, its top (in to the radius `top_to`)."""
    j = chip(rng, 6, chips)
    if lod:
        loft(m, R["gside" + sfx], [ring(r, y0, 6, HEX), ring(r, y1, 6, HEX, jit=j)], crease="all", rep=2, v0=max(0.0, 0.42 - (y1 - y0)))
        loft(m, R["gtop" + sfx], [ring(r, y1, 6, HEX, jit=j), ring(top_to, y1, 6, HEX)], crease="all", rep=6, uw=0.5, cen=V(0, y1 - 1.0, 0))
        return
    loft(m, R["gside" + sfx], [ring(r, y0, 6, HEX), ring(r, y1 - bev, 6, HEX, jit=[0.5 + 0.5 * v for v in j])], crease="all", rep=2, v0=max(0.0, 0.42 - (y1 - y0)))
    loft(m, R["gside" + sfx], [ring(r, y1 - bev, 6, HEX, jit=[0.5 + 0.5 * v for v in j]), ring(r - bev, y1, 6, HEX, jit=j)], crease="all", rep=2, v0=0.4, uw=0.3)
    if top_to is not None:
        loft(m, R["gtop" + sfx], [ring(r - bev, y1, 6, HEX, jit=j), ring(top_to, y1, 6, HEX)], crease="all", rep=6, uw=0.5, cen=V(0, y1 - 1.0, 0))


def fire_box(m, R, sfx, r, y0, y1, kinds, lod=0, wall=0.035):
    """A six-sided fire box: each face solid, or with a square ("sq") or round ("o") opening through it; dark inside."""
    gs, dk = R["gside" + sfx], R["dark"]
    side, ap, H = r, r * math.cos(math.pi / 6), y1 - y0
    for k, kind in enumerate(kinds):
        a = 2 * math.pi * k / 6
        out = V(math.sin(a), 0, math.cos(a))
        eu = V(math.cos(a), 0, -math.sin(a))
        o = out * ap - eu * side / 2 + V(0, y0, 0)
        u0 = m.rng.uniform(0.0, gs.wm - side)
        v0 = gs.hm - H - 0.01
        if kind == "sq":
            w, h = side * 0.52, H * 0.6
            hole = [(side / 2 - w / 2, H * 0.2), (side / 2 + w / 2, H * 0.2), (side / 2 + w / 2, H * 0.2 + h), (side / 2 - w / 2, H * 0.2 + h)]
        elif kind == "o":
            n, rr = (8 if lod == 0 else 4), side * 0.24
            hole = [(side / 2 + rr * math.cos(2 * math.pi * (j + 0.5) / n), H * 0.5 + rr * math.sin(2 * math.pi * (j + 0.5) / n)) for j in range(n)]
        else:
            m.quad(gs, o, o + eu * side, o + eu * side + UP * H, o + UP * H, out, u0=u0, v0=v0)
            continue
        holed(m, gs, o, eu, UP, side, H, hole, out, wall, gs, u0, v0)
    ri = r - wall / math.cos(math.pi / 6)
    loft(m, dk, [ring(ri, y0, 6, HEX), ring(ri, y1, 6, HEX)], crease="all", flip=True)
    cap(m, dk, ring(ri, y0 + 0.004, 6, HEX), UP)
    cap(m, dk, ring(ri, y1 - 0.004, 6, HEX), -UP)


def hex_roof(m, R, sfx, y0, R0, rbox, H, te, lift, rtop, rng, lod=0, power=1.7, broken=None):
    """A six-sided roof with its corners turned up: from the fire box's top at y0 out to the eave (R0 at the
    corners), up to a flat of radius rtop for the jewel to stand on. `broken`: a corner knocked off."""
    ts = [1.0, 0.8, 0.55, 0.3, rtop / R0] if lod == 0 else [1.0, 0.6, rtop / R0]
    cosh = math.cos(math.pi / 6)

    def rg(t, y, top):
        out = []
        for j in range(12):
            corner = j % 2 == 0
            a = HEX + math.pi * j / 6
            r = R0 * t * (1.0 if corner else cosh * 0.985)
            up = lift * (t ** 3) * (1.0 if corner else 0.06)
            if broken is not None and j == broken * 2:
                r, up = r * (1 - 0.2 * t ** 4), up * 0.2
            yy = y + up + (H * (1 - (t - ts[-1]) / (1 - ts[-1])) ** power if top else 0.0)
            out.append(V(r * math.sin(a), yy, r * math.cos(a)))
        return out
    ye = y0 + 0.02
    top = [rg(t, ye + te, True) for t in ts]
    loft(m, R["groof" + sfx], top, crease=range(0, 12, 2), rep=3, v0=0.0, fit=True)
    edge = [rg(1.0, ye, False), rg(1.0, ye + te, False)]
    loft(m, R["gside" + sfx], edge, crease=range(0, 12, 2), rep=3, v0=0.36, uw=0.9)
    under = [[V(rbox * 0.98 * math.sin(HEX + math.pi * j / 6) * (1.0 if j % 2 == 0 else cosh), y0, rbox * 0.98 * math.cos(HEX + math.pi * j / 6) * (1.0 if j % 2 == 0 else cosh)) for j in range(12)], rg(1.0, ye, False)]
    loft(m, R["gside" + sfx], under, crease=range(0, 12, 2), rep=3, v0=0.02, cen=V(0, y0 + 1.0, 0))
    return top[-1][0][1]


def jewel(m, R, sfx, y, r, h, n=8):
    """The jewel (hoju) on its little dish."""
    prof = [(r * 0.85, y - 0.01), (r * 1.25, y + h * 0.14), (r * 0.8, y + h * 0.2), (r * 1.05, y + h * 0.38), (r * 1.1, y + h * 0.55), (r * 0.7, y + h * 0.8), (r * 0.1, y + h)]
    if n < 8:
        prof = [prof[0], prof[1], prof[2], prof[4], prof[6]]
    turn(m, R["gshaft" + sfx], prof, n, vcrease=(1, 2), rep=1, v0=0.3, uw=0.36)


KASUGA = {
    "lantern": dict(seed=4500, sfx="", h=1.98, b1=(0.42, 0.075), b2=(0.345, 0.15), lotus=(0.30, 0.16, 0.27), shaft=(0.108, 1.02), plat=(0.30, 1.17), box=(0.215, 1.48),
                    roof=(0.52, 0.25, 0.062, 0.105), jr=0.068, lean=(0.0, 0.0), broken=None, kinds=("sq", "o", "", "sq", "o", "")),
    "lantern_2": dict(seed=4550, sfx="m", h=1.70, b1=(0.46, 0.06), b2=(0.38, 0.13), lotus=(0.33, 0.19, 0.25), shaft=(0.125, 0.80), plat=(0.33, 0.95), box=(0.235, 1.24),
                      roof=(0.52, 0.24, 0.07, 0.07), jr=0.07, lean=(0.036, -0.026), broken=1, kinds=("sq", "", "o", "sq", "", "o")),
}


def kasuga_build(R, name, lod=0):
    c = KASUGA[name]
    m = Mesh(c["seed"] + lod)
    rng = np.random.default_rng(c["seed"] + 7)
    sfx = c["sfx"]
    nr = 10 if lod == 0 else 6
    (r1, y1), (r2, y2) = c["b1"], c["b2"]
    # the base: two six-sided steps, then the lotus moulding down from the shaft
    hex_step(m, R, sfx, r1, -FOOT, y1, rng, top_to=r2 - 0.02, chips=0.05, lod=lod)
    hex_step(m, R, sfx, r2, y1, y2, rng, top_to=c["lotus"][0] - 0.02, lod=lod)
    lr, lr1, ly = c["lotus"]
    rs, st = c["shaft"]
    prof = [(lr, y2), (lr * 0.97, y2 + (ly - y2) * 0.35), (lr * 0.78, y2 + (ly - y2) * 0.75), (lr1, ly), (rs + 0.01, ly)] if lod == 0 else [(lr, y2), (lr * 0.9, y2 + (ly - y2) * 0.6), (rs + 0.02, ly)]
    turn(m, R["gside" + sfx], prof, 12 if lod == 0 else 6, phase=HEX, rep=2 if lod == 0 else 1, v0=0.2, vcrease=(3,) if lod == 0 else ())
    # the shaft and its three bands
    bw, bo = 0.045, 0.02
    ym = (ly + st) / 2
    if lod == 0:
        prof, vc = [(rs + bo, ly), (rs + bo, ly + bw), (rs, ly + bw + 0.012), (rs * 0.97, ym - bw / 2 - 0.012), (rs + bo, ym - bw / 2), (rs + bo, ym + bw / 2), (rs * 0.97, ym + bw / 2 + 0.012),
                    (rs * 0.96, st - bw - 0.012), (rs + bo, st - bw), (rs + bo, st)], (1, 2, 3, 4, 5, 6, 7, 8)
    else:
        prof, vc = [(rs + bo, ly), (rs, ly + bw), (rs + bo * 0.6, ym), (rs, st - bw), (rs + bo, st)], "all"
    turn(m, R["gshaft" + sfx], prof, nr, vcrease=vc, v0=0.02)
    # the platform: a cove out from the shaft, a six-sided fascia, its top
    pr, pt = c["plat"]
    br, bt = c["box"]
    j = chip(rng, 6, 0.03)
    ph = pt - st
    secs = [ring(rs + bo + 0.005, st, 6, HEX), ring(pr * 0.72, st + ph * 0.3, 6, HEX), ring(pr, st + ph * 0.55, 6, HEX, jit=j)] if lod == 0 else [ring(rs + bo, st, 6, HEX), ring(pr, st + ph * 0.55, 6, HEX, jit=j)]
    loft(m, R["gside" + sfx], secs, crease="all", rep=2, v0=0.05, cen=V(0, st + 1.0, 0))
    loft(m, R["gside" + sfx], [ring(pr, st + ph * 0.55, 6, HEX, jit=j), ring(pr, pt - 0.01, 6, HEX, jit=j), ring(pr - 0.012, pt, 6, HEX, jit=j)], crease="all", vcrease="all", rep=2, v0=0.30)
    loft(m, R["gtop" + sfx], [ring(pr - 0.012, pt, 6, HEX, jit=j), ring(br * 0.9, pt, 6, HEX)], crease="all", rep=6, uw=0.5, cen=V(0, pt - 1.0, 0))
    fire_box(m, R, sfx, br, pt, bt, c["kinds"] if lod == 0 else [k if k == "sq" else "" for k in c["kinds"]], lod)
    R0, H, te, lf = c["roof"]
    ytop = hex_roof(m, R, sfx, bt, R0, br, H, te, lf, c["jr"] * 1.5, rng, lod, broken=c["broken"])
    jewel(m, R, sfx, ytop, c["jr"], c["h"] - ytop, 8 if lod == 0 else 5)
    cap(m, R["gtop" + sfx], [V(c["jr"] * 1.5 * math.sin(HEX + math.pi * j / 6), ytop, c["jr"] * 1.5 * math.cos(HEX + math.pi * j / 6)) for j in range(0, 12, 2)], UP)
    shear(m, *c["lean"])
    return m


def kasuga_far(R, name):
    c = KASUGA[name]
    m = Mesh(c["seed"] + 9)
    sfx = c["sfx"]
    gs, gh = R["gside" + sfx], R["gshaft" + sfx]
    sq = math.pi / 4
    k = 0.93  # (a square of about the same cover as the hexagon)
    loft(m, gs, [ring(c["b1"][0] * 1.1, -FOOT, 3, 0), ring(c["b2"][0] * 1.1, c["b2"][1], 3, 0)], crease="all", fit=True)
    loft(m, gh, [ring(c["shaft"][0] * 1.3, c["b2"][1], 3, 0), ring(c["shaft"][0] * 1.3, c["plat"][1] - 0.1, 3, 0)], crease="all")
    loft(m, gs, [ring(c["box"][0] * 1.15, c["plat"][1] - 0.1, 3, math.pi / 3), ring(c["box"][0] * 1.15, c["box"][1] + 0.03, 3, math.pi / 3)], crease="all", uw=0.6, v0=0.05)
    R0, H, te, lf = c["roof"]
    ye = c["box"][1] + 0.02
    loft(m, R["groof" + sfx], [ring(R0 * 0.93, ye + te, 4, sq), ring(0.0, c["h"] - 0.06, 4, sq)], crease="all", rep=2, fit=True)
    loft(m, gs, [ring(0.0, ye, 4, sq), ring(R0 * 0.93, ye + te, 4, sq)], crease="all", cen=V(0, ye + 1.0, 0), v0=0.05)
    shear(m, *c["lean"])
    return m


YUKIMI = dict(seed=4530, h=1.04, leg=(0.36, 0.215, 0.43), plat=(0.335, 0.51), box=(0.205, 0.73), roof=(0.52, 0.17, 0.04, 0.045), jr=0.062)


def yukimi_build(R, lod=0):
    c = YUKIMI
    m = Mesh(c["seed"] + lod)
    rng = np.random.default_rng(c["seed"] + 7)
    rf, rt, lt = c["leg"]
    pr, pt = c["plat"]
    # three legs splayed out to the ground (and on into it)
    for k in range(3):
        a = HEX + math.pi / 3 + 2 * math.pi * k / 3 + math.pi / 6
        out, sd = V(math.sin(a), 0, math.cos(a)), V(math.cos(a), 0, -math.sin(a))
        path = [(rf + 0.03, -FOOT, 0.14, 0.14), (rf + 0.01, 0.0, 0.14, 0.14), (rf - 0.01, 0.10, 0.125, 0.125), (rf - 0.075, 0.24, 0.115, 0.12), (rt + 0.02, 0.35, 0.12, 0.15), (rt + 0.035, lt, 0.14, 0.22)]
        if lod:
            path = [path[0], path[1], path[3], path[5]]
        secs = [[out * (r - d / 2) + UP * y - sd * w / 2, out * (r + d / 2) + UP * y - sd * w / 2, out * (r + d / 2) + UP * y + sd * w / 2, out * (r - d / 2) + UP * y + sd * w / 2] for r, y, w, d in path]
        loft(m, R["gshaft"], secs, crease="all", uw=0.42, u0=rng.uniform(0, 0.3), v0=0.0)
    j = chip(rng, 6, 0.03)
    ph = pt - lt
    loft(m, R["gside"], [ring(pr * 0.86, lt, 6, HEX), ring(pr, lt + ph * 0.4, 6, HEX, jit=j), ring(pr, pt - 0.01, 6, HEX, jit=j), ring(pr - 0.012, pt, 6, HEX, jit=j)], crease="all", vcrease="all", rep=2, v0=0.28)
    cap(m, R["gtop"], ring(pr * 0.86, lt, 6, HEX), -UP)
    br, bt = c["box"]
    loft(m, R["gtop"], [ring(pr - 0.012, pt, 6, HEX, jit=j), ring(br * 0.9, pt, 6, HEX)], crease="all", rep=6, uw=0.5, cen=V(0, pt - 1.0, 0))
    fire_box(m, R, "", br, pt, bt, ("sq", "o", "sq", "sq", "o", "sq") if lod == 0 else ("sq", "", "sq", "sq", "", "sq"), lod, wall=0.03)
    R0, H, te, lf = c["roof"]
    ytop = hex_roof(m, R, "", bt, R0, br, H, te, lf, c["jr"] * 1.5, rng, lod, power=1.25)
    jewel(m, R, "", ytop, c["jr"], c["h"] - ytop, 8 if lod == 0 else 5)
    cap(m, R["gtop"], [V(c["jr"] * 1.5 * math.sin(HEX + math.pi * j / 6), ytop, c["jr"] * 1.5 * math.cos(HEX + math.pi * j / 6)) for j in range(0, 12, 2)], UP)
    return m


def yukimi_far(R):
    c = YUKIMI
    m = Mesh(c["seed"] + 9)
    rf, rt, lt = c["leg"]
    sq = math.pi / 4
    loft(m, R["gshaft"], [ring(rf + 0.05, -FOOT, 3, math.pi / 3), ring(rt + 0.07, lt, 3, math.pi / 3)], crease="all", v0=0.0)
    loft(m, R["gside"], [ring(c["plat"][0] * 0.93, lt, 4, sq), ring(c["plat"][0] * 0.93, c["plat"][1], 4, sq)], crease="all", v0=0.3)
    loft(m, R["gside"], [ring(c["box"][0] * 1.15, c["plat"][1], 3, math.pi / 3), ring(c["box"][0] * 1.15, c["box"][1] + 0.03, 3, math.pi / 3)], crease="all", uw=0.6, v0=0.1)
    R0, H, te, lf = c["roof"]
    ye = c["box"][1] + 0.02
    loft(m, R["groof"], [ring(R0 * 0.93, ye + te, 4, sq), ring(0.0, c["h"] - 0.04, 4, sq)], crease="all", rep=2, fit=True)
    loft(m, R["gside"], [ring(0.0, ye, 4, sq), ring(R0 * 0.93, ye + te, 4, sq)], crease="all", cen=V(0, ye + 1.0, 0), v0=0.05)
    return m


# ----------------------------------------------------------------------------------------------
# the torii
# ----------------------------------------------------------------------------------------------
TORII = dict(nuki=(3.90, 0.27, 0.13, 2.12), shimaki=(4.70, 0.27, 0.29, 2.84, 2.93), kasagi=(0.20, 0.36, 0.42, 2.98, 3.076), sori=0.285, top=5.448)


def sori(x, L):
    """How much the lintel has risen by x from its middle: level over the middle third, then up to its ends."""
    return TORII["sori"] * max(0.0, (abs(x) / L - 0.3) / 0.7) ** 1.8


def pillar_x(y):
    return lerp_(PILLAR["x0"], PILLAR["x1"], y / PILLAR["top"])


def lerp_(a, b, t):
    return a + (b - a) * t


def beam_strips(m, secs, regs, flip_u=False):
    """A curved beam as strips: secs[i] = the section's corners at station i (going round it), regs[k] = the
    region of the face between corners k and k + 1 (None: left out). The grain runs along the region's x."""
    S_ = np.array(secs, float)
    cen = S_.mean(1)
    K = S_.shape[1]
    for k in range(K):
        reg = regs[k]
        if reg is None:
            continue
        a, b = S_[:, k], S_[:, (k + 1) % K]
        wd = float(np.linalg.norm(b - a, axis=1).max())
        u0 = m.rng.uniform(0, max(0.0, reg.hm - wd))
        loft(m, reg, [[p, q] for p, q in zip(a, b)], closed=False, u0=u0, uw=min(wd, reg.hm - u0), swap=True, cen=cen, fit=True)


def torii_build(R, lod=0):
    m = Mesh(4600 + lod)
    c, p = TORII, PILLAR
    n = 12 if lod == 0 else 6
    rr = lambda y: lerp_(p["r0"], p["r1"], max(y, 0.0) / p["top"])  # noqa: E731
    for s in (-1, 1):
        at = lambda y: (s * pillar_x(y), 0.0)  # noqa: E731
        # the stone footing (kamebara), rounded over
        prof = [(0.41, -FOOT), (0.41, 0.03), (0.385, 0.11), (0.32, 0.165), (p["r0"] - 0.01, p["stone"])] if lod == 0 else [(0.41, -FOOT), (0.40, 0.08), (p["r0"] - 0.01, p["stone"])]
        loft(m, R["gshaft"], [ring(r, y, n, 0, (s * p["x0"], 0.0)) for r, y in prof], rep=3, v0=0.0, vcrease=() if lod == 0 else "all")
        # the black foot band (nemaki), a finger proud of the pillar
        bo = 0.012
        ys = [p["stone"] - 0.03, p["band"] - 0.012, p["band"]]
        loft(m, R["black"], [ring(rr(ys[0]) + bo, ys[0], n, 0, at(ys[0])), ring(rr(ys[1]) + bo, ys[1], n, 0, at(ys[1])), ring(rr(ys[2]) + 0.001, ys[2], n, 0, at(ys[2]))], rep=2, v0=0.0, vcrease=(1,), fit=True)
        # the pillar: flaked at the foot, then the same length of paint twice (the second upside down, so they meet)
        ys = [p["band"], p["split"]]
        loft(m, R["vfoot"], [ring(rr(y), y, n, 0, at(y)) for y in ys], rep=2, v0=0.0, fit=True)
        y2 = (p["split"] + p["top"]) / 2
        loft(m, R["verm"], [ring(rr(y), y, n, 0, at(y)) for y in (p["split"], y2)], rep=2, v0=0.0, fit=True)
        loft(m, R["verm"], [ring(rr(y), y, n, 0, at(y)) for y in (p["top"] + 0.03, y2)], rep=2, v0=0.0, fit=True, flip=True)
    # the tie beam through the pillars, its wedges, the strut
    ny, nh, nt, nl = c["nuki"]
    vb, ve = R["vbeam"], R["vend"]
    for s in (-1, 1):
        bar(m, vb, V(0, ny, 0), V(s * nl, ny, 0), nt, nh, bev=0.012 if lod == 0 else 0.0, end=ve, caps=(False, True))
        px = pillar_x(ny)
        for so in (-1, 1) if lod == 0 else ():
            xa = s * px + so * (rr(ny) - 0.02)
            xb = xa + so * 0.2
            y0 = ny + nh / 2
            # a wedge driven in over the beam: thick at its head, thin where it goes into the pillar
            wz = nt / 2 + 0.012
            secs = [[V(xa, y0, -wz), V(xa, y0 + 0.035, -wz), V(xa, y0 + 0.035, wz), V(xa, y0, wz)], [V(xb, y0, -wz), V(xb, y0 + 0.075, -wz), V(xb, y0 + 0.075, wz), V(xb, y0, wz)]]
            loft(m, vb, secs, crease="all", swap=True, uw=0.2, u0=m.rng.uniform(0, 0.2), v0=m.rng.uniform(0, 2.0))
            cap(m, ve, secs[1], V(so, 0, 0))
    sy, sh, sw, slb, slt = c["shimaki"]
    bar(m, vb, V(0, ny + nh / 2, 0), V(0, sy + 0.01, 0), 0.16, 0.11, up=V(0, 0, 1), bev=0.008 if lod == 0 else 0.0, caps=(False, False))
    # the lintel and its cap, in two halves from the middle (each a length of the region), curving up to slanted ends
    kh, kw0, kw1, klb, klt = c["kasagi"]
    fr = [0.0, 0.3, 0.48, 0.64, 0.78, 0.9, 1.0] if lod == 0 else [0.0, 0.3, 0.65, 1.0]
    for s in (-1, 1):
        sm, ks = [], []
        for f in fr:
            xb, xt = s * f * slb, s * f * slt
            yb, yt = sy + sori(xb, slb), sy + sh + sori(xt, slt)
            sm.append([V(xb, yb, sw / 2), V(xt, yt, sw / 2), V(xt, yt, -sw / 2), V(xb, yb, -sw / 2)])
            xb, xt = s * f * klb, s * f * klt
            yb, yt = sy + sh + sori(xb * slt / klb, slt), sy + sh + kh * 0.72 + sori(xt, klt) * (c["top"] - sy - sh - kh) / c["sori"]
            yr = yt + kh * 0.28
            ks.append([V(xb, yb, kw0 / 2), V(xt, yt, kw1 / 2), V((xb + 2 * xt) / 3, yr, 0.0), V(xt, yt, -kw1 / 2), V(xb, yb, -kw0 / 2)])
        beam_strips(m, sm, [vb, None, vb, vb])
        beam_strips(m, ks, [R["blackbeam"], R["copper"], R["copper"], R["blackbeam"], R["blackbeam"]])
        cap(m, ve, sm[-1], V(s, -0.3, 0), e1=V(0, 0, 1))
        cap(m, R["black"], ks[-1], V(s, -0.3, 0), e1=V(0, 0, 1))
    return m


def torii_far(R):
    m = Mesh(4690)
    c, p = TORII, PILLAR
    for s in (-1, 1):
        secs = [ring(p["r0"] * 1.25, -FOOT, 3, 0 if s > 0 else math.pi, (s * p["x0"], 0.0)), ring(p["r1"] * 1.25, p["top"], 3, 0 if s > 0 else math.pi, (s * p["x1"], 0.0))]
        loft(m, R["verm"], secs, crease="all", fit=True)
    ny, nh, nt, nl = c["nuki"]
    sy, sh, sw, slb, slt = c["shimaki"]
    kh, kw0, kw1, klb, klt = c["kasagi"]
    for sz in (-1, 1):
        m.quad(R["vbeam"], V(-sz * nl, ny - nh / 2, sz * nt / 2), V(sz * nl, ny - nh / 2, sz * nt / 2), V(sz * nl, ny + nh / 2, sz * nt / 2), V(-sz * nl, ny + nh / 2, sz * nt / 2), V(0, 0, sz), fit=True)
        e = c["top"] - sy - sh - kh  # the lintel and its cap as one face: level over the middle, up to each end
        hh = sh + kh
        xs = [(-klt, e), (-0.3 * klt, 0.0), (0.3 * klt, 0.0), (klt, e)]
        for (xa, ea), (xb, eb) in zip(xs, xs[1:]):
            a, b = V(xa * sz, sy + ea, sz * sw / 2), V(xb * sz, sy + eb, sz * sw / 2)
            if sz < 0:
                a, b = V(xb * sz, sy + eb, sz * sw / 2), V(xa * sz, sy + ea, sz * sw / 2)
            m.quad(R["vbeam"], a, b, b + V(0, hh, 0), a + V(0, hh, 0), V(0, 0, sz), fit=True)
    dz = V(0, 0, sw / 2)
    a, b = V(-0.3 * klt, sy + sh + kh, 0), V(0.3 * klt, sy + sh + kh, 0)
    m.quad(R["copper"], a - dz, b - dz, b + dz, a + dz, UP, fit=True)
    return m


# ----------------------------------------------------------------------------------------------
# export, check, views
# ----------------------------------------------------------------------------------------------
MODELS = {}  # name -> (build(R), the most triangles, its foot)
for _g in range(4):
    MODELS["trailpost_%d" % _g] = ((lambda R, g=_g: post_build(R, g)), 400, FOOT)
MODELS["trailhead"] = (trailhead_build, 2500, FOOT)
for _i in range(3):
    MODELS["boardwalk_%d" % _i] = ((lambda R, i=_i: boardwalk_build(R, i)), 900, BW["down"])
MODELS["lantern"] = ((lambda R: kasuga_build(R, "lantern")), 1500, FOOT)
MODELS["lantern_1"] = (yukimi_build, 1500, FOOT)
MODELS["lantern_2"] = ((lambda R: kasuga_build(R, "lantern_2")), 1500, FOOT)
MODELS["torii"] = (torii_build, 1500, FOOT)
MIDS = {"trailhead": lambda R: trailhead_build(R, 1), "lantern": lambda R: kasuga_build(R, "lantern", 1), "lantern_1": lambda R: yukimi_build(R, 1),
        "lantern_2": lambda R: kasuga_build(R, "lantern_2", 1), "torii": lambda R: torii_build(R, 1)}
FARS = {"trailhead": trailhead_far, "lantern": lambda R: kasuga_far(R, "lantern"), "lantern_1": yukimi_far, "lantern_2": lambda R: kasuga_far(R, "lantern_2"), "torii": torii_far}
MID_BUDGET, FAR_BUDGET = 400, 30
# The flat-coloured models these replace: their bounds above the ground (min, max), which the new ones keep to.
OLD = {"trailpost": ((-0.083, 0.0, -0.083), (0.083, 1.41, 0.083)), "trailhead": ((-0.62, 0.0, -1.25), (1.628, 2.78, 1.25)),
       "lantern": ((-0.52, 0.0, -0.45), (0.52, 1.98, 0.45)), "torii": ((-3.076, 0.0, -0.21), (3.076, 5.448, 0.21))}


def read_glb(path):
    d = open(path, "rb").read()
    n = struct.unpack_from("<I", d, 12)[0]
    j = json.loads(d[20:20 + n])
    b = d[20 + n + 8:]

    def acc(i):
        a = j["accessors"][i]
        bv = j["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC2": 2, "VEC3": 3}[a["type"]]
        ty = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[a["componentType"]]
        return np.frombuffer(b, ty, a["count"] * k, bv.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(a["count"], k)
    return j, acc


def check(names=None):
    bad = []
    mean = np.array(bp.atlas_mean_linear(ATLAS))
    for base in names or MODELS:
        _, limit, foot_ = MODELS[base]
        for twin, lim in (("", limit), ("_mid", MID_BUDGET), ("_far", FAR_BUDGET)):
            if (twin == "_mid" and base not in MIDS) or (twin == "_far" and base not in FARS):
                continue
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
            ok(abs(pos[:, 1].min() + foot_) < 1e-4, "foot at y = %g (%g)" % (-foot_, pos[:, 1].min()))
            ok(uv.min() >= 0 and uv.max() <= 1, "uv range %g..%g" % (uv.min(), uv.max()))
            ok(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
            t = pos[idx.reshape(-1, 3)]
            gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            ok((np.linalg.norm(gn, axis=1) > 1e-11).all(), "no degenerate triangles")
            ok(((gn * nrm[idx.reshape(-1, 3)].sum(1)).sum(1) > 0).all(), "normals agree with winding")
            lo, hi = pos.min(0), pos.max(0)
            key = "lantern" if base == "lantern" else base.split("_")[0]
            if key in OLD and base != "lantern_1" and base != "lantern_2" and twin != "_far":
                olo, ohi = (np.array(v) for v in OLD[key])
                tol = np.array([0.12, 0.13, 0.25 if key == "torii" else 0.12])  # (the torii's stone footings are new, and wider than its beams)
                ok((np.abs(np.maximum(lo, [-9, 0, -9]) - olo) < tol).all() and (np.abs(hi - ohi) < tol).all(), "the old model's bounds: %s %s" % (lo.round(3).tolist(), hi.round(3).tolist()))
            if base.startswith("boardwalk"):
                ok(abs(lo[0] + 1.0) < 1e-5 and abs(hi[0] - 1.0) < 1e-5, "2.0 m long: %g..%g" % (lo[0], hi[0]))
                ok(abs(lo[2] + BW["half"]) < 1e-5 and abs(hi[2] - BW["half"]) < 1e-5, "0.86 m wide: %g..%g" % (lo[2], hi[2]))
                ok(abs(hi[1] - BW["top"]) < 1e-5, "deck top at %g (%g)" % (BW["top"], hi[1]))
                up = (gn[:, 1] / np.maximum(np.linalg.norm(gn, axis=1), 1e-12) > 0.7) & (t[:, :, 2].min(1) < 0.15) & (t[:, :, 2].max(1) > -0.15) & (t[:, :, 1].min(1) > 0.03)
                ys = t[up][:, :, 1]
                ok(ys.max() - ys.min() < 0.01, "the wheels' line flat to 1 cm (%.1f mm)" % ((ys.max() - ys.min()) * 1000))
                print("%-16s deck %.4f .. %.4f along the wheels' line" % ("", ys.min(), ys.max()))
            print("%-16s tris %4d  verts %5d  min %s  max %s" % (name, tris, len(pos), [round(float(v), 3) for v in lo], [round(float(v), 3) for v in hi]))
    for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png", "_ao.png"):
        p = os.path.join(TEX, ATLAS + suf)
        if not (os.path.exists(p) and Image.open(p).size == (S, S)):
            bad.append("texture " + suf)
    srgb = np.where(mean <= 0.0031308, mean * 12.92, 1.055 * mean ** (1 / 2.4) - 0.055) * 255
    print("atlas mean: linear %s, sRGB #%02x%02x%02x" % (mean.round(4).tolist(), *[int(round(v)) for v in srgb]))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    return not bad


def wood_mean(atl):
    """The mean colour of the bare timber's regions (sRGB), to set beside the ramps' and bridges'."""
    keys = ("post", "oak", "beam", "edge", "deck_wire", "deck_grit", "deck_bare")
    px = np.concatenate([L.col.reshape(-1, 3) for k, L in atl.layers if k in keys])
    lin = np.where(px <= 0.04045, px / 12.92, ((px + 0.055) / 1.055) ** 2.4).mean(0)
    s = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055) * 255
    print("bare timber's mean: sRGB #%02x%02x%02x" % tuple(int(round(v)) for v in s))


# --- views
def load(name, x=0.0, y=0.0, rot=0.0):
    import bpy
    before = set(bpy.context.scene.objects)
    bpy.ops.import_scene.gltf(filepath=os.path.join(MODEL_DIR, name + ".glb"))
    obs = [o for o in bpy.context.scene.objects if o not in before and o.type == "MESH"]
    for ob in obs:
        ob.location.x += x
        ob.location.y += y
        ob.rotation_mode = "XYZ"
        ob.rotation_euler.z += rot
        for mt in ob.data.materials:
            bb.atlas_material(mt, ATLAS)
    bpy.context.view_layer.update()
    return obs


def ref_post(x, y, h=1.75):
    """A surveyor's pole, 1.75 m, banded red and white every quarter metre."""
    import bpy
    for i in range(int(h / 0.25)):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.02, depth=0.25, location=(x, y, 0.125 + 0.25 * i), vertices=12)
        mt = bpy.data.materials.new("pole%d" % (i % 2))
        mt.use_nodes = True
        mt.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.7, 0.03, 0.03, 1) if i % 2 == 0 else (0.85, 0.85, 0.85, 1)
        bpy.context.object.data.materials.append(mt)


def view(path, items, target, az, dist, el=None, res=(900, 640), lens=35, poles=((0.0, 0.0),), sun=(50, -30), samples=None):
    """Daylight, the camera at eye height (1.6 m) `dist` from the target. items: (name, x, y, rot) in Blender's
    axes (the model's +Z is Blender's -Y)."""
    import bpy
    bp.reset_scene()
    for name, x, y, rot in items:
        load(name, x, y, rot)
    for px, py in poles:
        ref_post(px, py)
    sc = bb.stage(res, (0.09, 0.10, 0.045), samples=samples or (20 if os.environ.get("QUICK") else 48), sun=sun)
    try:
        sc.cycles.use_adaptive_sampling = True
        sc.render.threads_mode = "FIXED"
        sc.render.threads = 3
    except Exception:
        pass
    el = math.degrees(math.asin((1.6 - target[2]) / dist)) if el is None else el
    bb.camera(sc, target, az, el, dist, lens)
    sc.render.filepath = path
    bpy.ops.render.render(write_still=True)
    print("rendered", path)


VIEWS = {
    "posts": ("trailpost_0..3, 3 m away", [("trailpost_%d" % g, -0.75 + 0.5 * g, 0.0, math.radians(90)) for g in range(4)], (0.1, 0, 0.75), -90, 3.0, 40, ((1.3, 0.0),)),
    "trailhead": ("trailhead, 5 m away", [("trailhead", 0.0, 0.0, math.radians(-90 - 25))], (0.2, 0, 1.3), -90, 5.0, 35, ((-1.6, -0.3),)),
    "map": ("trailhead: the map, 2 m away", [("trailhead", 0.0, 0.0, math.radians(-90))], (0.0, 0, 1.55), -90, 2.0, 35, ()),
    "boardwalk": ("boardwalk_0, _1, _2 butted, 3 m away", [("boardwalk_%d" % i, -2.0 + 2.0 * i, 0.0, 0.0) for i in range(3)], (0.0, 0.0, 0.05), -62, 3.0, 24, ((-0.3, 0.8),)),
    "lanterns": ("lantern, lantern_1, lantern_2, 3.5 m away", [("lantern", -1.25, 0, 0), ("lantern_1", 0.0, 0, 0), ("lantern_2", 1.25, 0, 0)], (0.2, 0, 0.95), -78, 3.5, 35, ((2.0, 0.0),)),
    "torii": ("torii, 9 m away", [("torii", 0.0, 0.0, 0.0)], (0, 0, 2.7), -70, 9.0, 28, ((0.9, -0.4),)),
    "toriifoot": ("torii: a pillar's foot, 3 m away", [("torii", 0.0, 0.0, 0.0)], (1.7, 0, 1.0), -60, 3.0, 35, ((2.5, -0.2),)),
    "mid": ("the _mid twins, 12 m away", [("torii_mid", -1.5, 2.0, 0.0), ("lantern_mid", -4.4, 0, 0), ("lantern_1_mid", -3.2, 0, 0), ("lantern_2_mid", 2.0, 0, 0), ("trailhead_mid", 4.6, 0.5, math.radians(-110))], (0, 0, 2.2), -85, 12.0, 35, ((0.5, 0.0),)),
    "far": ("the _far twins, 30 m away", [("torii_far", -1.5, 2.0, 0.0), ("lantern_far", -4.4, 0, 0), ("lantern_1_far", -3.2, 0, 0), ("lantern_2_far", 2.0, 0, 0), ("trailhead_far", 4.6, 0.5, math.radians(-110))], (0, 0, 2.2), -85, 30.0, 85, ((0.5, 0.0),)),
}


def lineup(out, only=None):
    os.makedirs("/tmp/prev-trailprops", exist_ok=True)
    tiles_ = []
    for key, (label, items, target, az, dist, lens, poles) in VIEWS.items():
        p = "/tmp/prev-trailprops/%s.png" % key
        if only is None or key in only:
            view(p, items, target, az, dist, lens=lens, poles=poles)
        if os.path.exists(p):
            im = Image.open(p).convert("RGB")
            d = ImageDraw.Draw(im)
            d.rectangle([0, 0, im.width, 30], fill=(20, 22, 20))
            d.text((10, 15), label + "   (pole: 1.75 m, bands 0.25 m)", fill=(240, 240, 230), font=font(20), anchor="lm")
            tiles_.append(im)
    if not tiles_:
        return
    w, h = tiles_[0].size
    cols = 3
    sheet = Image.new("RGB", (cols * w, ((len(tiles_) + cols - 1) // cols) * h), (20, 22, 20))
    for i, im in enumerate(tiles_):
        sheet.paste(im, ((i % cols) * w, (i // cols) * h))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    sheet.save(out, quality=88)
    print("wrote", out)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "check", "lineup")] or ["textures", "models", "check"]
    names = [a for a in args if a in MODELS] or list(MODELS)
    only = [a for a in args if a in VIEWS] or None
    out = next((a for a in args if a.endswith(".jpg")), "/tmp/prev-trailprops/trailprops-lineup.jpg")
    os.makedirs(TEX, exist_ok=True)
    if "textures" in steps or "models" in steps:
        atl = paint()
        regs = atl.pack()
        if "textures" in steps:
            atl.write()
            wood_mean(atl)
    if "models" in steps:
        for name in names:
            build, limit, foot_ = MODELS[name]
            for twin, fn, lim in (("", build, limit), ("_mid", MIDS.get(name), MID_BUDGET), ("_far", FARS.get(name), FAR_BUDGET)):
                if fn is None:
                    continue
                m = fn(regs)
                lo = min(v[1] for v in m.verts)
                assert abs(lo + foot_) < 1e-6, "%s%s: lowest point %g" % (name, twin, lo)
                assert len(m.tris) <= lim, "%s%s: %d triangles" % (name, twin, len(m.tris))
                bp.export_model(name + twin, ATLAS, m)
    if "check" in steps and not check(names):
        sys.exit(1)
    if "lineup" in steps:
        lineup(out, only)


if __name__ == "__main__":
    main()
