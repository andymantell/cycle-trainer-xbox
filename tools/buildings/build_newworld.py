# build_newworld.py - the houses of the volcano stage (Rotorua, New Zealand) and of the dunes stage (Schoorl,
# Noord-Holland), modelled in full and textured (each stands 10 m from the trail), with build_buildings.py's kit:
#
#     villa          a New Zealand bay villa of about 1905: a timber frame on short piles, clad in rusticated
#                    weatherboards painted white, a hipped roof of corrugated iron painted red; one room brought
#                    forward under its own gable with a canted bay window, the veranda returning round the
#                    other corner on turned posts with fretwork brackets and a slatted frieze; double-hung
#                    sashes with facings, sills and heads, a panelled front door with side lights and a fanlight;
#                    a brick chimney with two pots, a lean-to scullery at the back, the rainwater tank on its stand.
#     villa_1        the plain cottage villa: four rooms under one hipped roof of bare galvanised iron going to
#                    rust, a straight veranda across the whole front, the door in the middle and a sash either side;
#                    blue-grey boards, a lean-to all along the back, a tank.
#     villa_2        the Californian bungalow of the 1920s: low gables with wide eaves on exposed rafters, the
#                    gable ends shingled above a belt board, bevel-back weatherboards below, casements in threes
#                    with leadlight fanlights; the porch under the main roof behind boarded piers; a green roof.
#     dunehouse      a Noord-Holland village house: dark red-brown brick in cross bond, a tall front gable standing
#                    above the roof with its shoulder stones and capped top (tuitgevel), white-painted windows under
#                    brick flat arches, green shutters, a green door under its fanlight; red pantiles, a white boxed
#                    gutter on blocks along each eaves, a lean-to scullery at the back.
#     dunehouse_1    a low dune cottage: its eaves at the windows' heads, a steep roof of black glazed pantiles with
#                    a white-cheeked dormer over the door, a chimney on each gable, white shutters; a black tarred
#                    board shed under red tiles against one gable.
#     dunehouse_2    a small stolpboerderij: the square Noord-Holland farm under one great pyramid of a roof, reed
#                    thatch above a band of red pantiles at the eaves, tiles along its short ridge; the house front
#                    in brick with its door in the middle, the barn (dars) doors at the side lifting the eaves.
#
# Two atlases: `villa` (the three villas; each has its own paint in its own regions) and `dunehouse`. Walls are
# laid as a tiling of plain boards or brickwork (the bond and the boards kept in step) with painted "patches" let
# into it: each patch is the picture of one window or door with the wall about it, and the geometry cuts its
# opening, sets the pane back and stands the facings, sills, bars and shutters proud.
#
# Conventions as build_buildings.py: Y up, metres, origin at the base centre on the ground (y = 0 is the ground
# at the door), the front towards +Z; every wall, skirting and foundation runs on 0.8 m below y = 0; one mesh /
# one primitive per .glb with POSITION, NORMAL, TEXCOORD_0, material "plant:<atlas>"; each has a lighter "_mid"
# twin on the same atlas and a flat-coloured "_far" twin.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_newworld.py              # textures + models + previews + check
#     python3 -I tools/buildings/build_newworld.py textures|models|previews|close|street|check [names...]
#
# Output (relative to the repo root):
#     game/assets/models/<name>.glb, <name>_mid.glb, <name>_far.glb
#     game/assets/plants/textures/{villa,dunehouse}_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/<name>.png; close views in /tmp/prev-newworld, streets in /tmp/prev-variants
#
# Everything is procedural with fixed seeds, so the build is deterministic.
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "plants"))
import build_plants as bp  # noqa: E402
import build_buildings as bb  # noqa: E402
from build_buildings import (Atlas, Far, Layer, Mesh, V, Wall, boards, clip_convex, ct_flat, ct_gutter, ct_leaf, ct_pipe,  # noqa: E402
                             end_grain, foot, mix, palette, plank_door, plaster, streaks, tiles, window)
from build_plants import blur, rgb, smoothstep, unit  # noqa: E402

TEX, PREV, MODEL_DIR = bp.TEX, bp.PREV, bp.MODEL_DIR
FOOT = 0.8
UP = V(0, 1, 0)


def hsh(a, b=0.0, c=0.0):
    x = np.sin(np.asarray(a, np.float64) * 12.9898 + np.asarray(b, np.float64) * 78.233 + c * 37.719) * 43758.5453
    return (x - np.floor(x)).astype(np.float32)


# ----------------------------------------------------------------------------------------------
# painting shared by both families
# ----------------------------------------------------------------------------------------------
def trim_put(L, m, c, hgt=0.03, rough=0.6):
    L.put(m, np.asarray(c, np.float32) * (1 + 0.025 * L.noise(0.4) + 0.02 * L.noise(0.02, 0.3, 1.2))[..., None], hgt, rough, 1.0)
    L.shade(np.clip(blur(m, 1.5) - m, 0, 1) * 2, 0.3)


def painted(L, c, bw=0.14, horiz=True, tone=0.1, dirt=0.4):
    """Painted boards filling a layer (trim, fascias, posts)."""
    c = np.asarray(c, np.float32)
    L.mat(np.ones_like(L.hgt), boards(L, horiz, bw, c * 0.9, np.minimum(c * 1.04, 1.0), 0.004, tone=tone, depth=0.003)[0])
    L.tint(smoothstep(1.0, 1.9, L.noise(0.3, 0.03, 1.4) if horiz else L.noise(0.03, 0.3, 1.4)), rgb(150, 146, 136), dirt)
    L.tint(smoothstep(0.6, 1.6, L.noise(0.5, beta=2.0)), rgb(176, 184, 160), 0.14)
    L.rough = L.rough * 0 + 0.62


def metal(L, dark, light, rust=None, bloom=None):
    n = L.noise(0.3, beta=1.6)
    L.put(np.ones_like(L.hgt), mix(dark, light, np.clip(0.5 + 0.4 * n, 0, 1)), 0.001 * n, 0.5)
    if rust is not None:
        L.tint(smoothstep(1.0, 1.8, L.noise(0.1, beta=1.2)), rust, 0.6)
    if bloom is not None:
        L.tint(smoothstep(0.6, 1.5, streaks(L, 0.03, 0.4)), bloom, 0.35)


def panel_door(L, x0, y0, x1, y1, c, seed, glazed=True):
    """A framed and panelled door, painted: two lights (or panels) at the top, four panels below, a brass knob."""
    c = np.asarray(c, np.float32)
    m = L.rect(x0, y0, x1, y1, 0.6)
    L.put(m, c * (1 + 0.07 * L.noise(0.02, 0.5, 1.3) + 0.04 * L.noise(0.4))[..., None], 0.0, 0.45, 0.95)
    w, h = x1 - x0, y1 - y0
    st, mu = 0.12, 0.09
    rows = [(y0 + 0.2, y0 + 0.2 + 0.36 * (h - 0.5)), (y0 + 0.2 + 0.36 * (h - 0.5) + mu, y0 + 0.2 + 0.68 * (h - 0.5) + mu), (y0 + 0.2 + 0.68 * (h - 0.5) + 2 * mu, y1 - st)]
    for r, (ya, yb) in enumerate(rows):
        for xa, xb in ((x0 + st, x0 + w / 2 - mu / 2), (x0 + w / 2 + mu / 2, x1 - st)):
            p = L.rect(xa, ya, xb, yb, 0.6)
            if r == 2 and glazed:
                window(L, xa, ya, xb, yb, c * 0.9, 0.012, 1, 1, 0.01, curtain=rgb(230, 226, 214), sky=0.8)
            else:
                L.put(p, c * 0.86, -0.01, 0.45)
                L.put(L.rect(xa + 0.035, ya + 0.035, xb - 0.035, yb - 0.035, 0.6), c * 0.97, -0.003, 0.45)
            L.shade(p * (1 - L.rect(xa + 0.012, ya - 1, xb + 1, yb - 0.012, 0.8)), 0.4)
    L.tint(L.rect(x0, y0, x1, y0 + 0.3, 5.0) * smoothstep(0.0, 1.2, L.noise(0.15, beta=1.5)), rgb(120, 114, 100), 0.35)
    L.put(L.discs([(x1 - 0.075, y0 + 1.02, 0.03)]), rgb(176, 146, 72), 0.02, 0.3)
    L.shade(m * (1 - L.rect(x0 + 0.012, y0 + 0.01, x1 - 0.012, y1 - 0.012, 0.8)), 0.55)


def grass_card(g0, g1, seed, flowers=None):
    """What grows along the foot of the walls, on a cut-out card: grass in clumps, perhaps a few flowers."""
    L = Layer(2.8, 0.36, 72, seed)
    rng = L.rng
    L.a[:] = 0
    L.col[:] = g0
    clump = [rng.uniform(0, 2.8) for _ in range(16)]
    segs = []
    for _ in range(330):
        x = clump[rng.integers(len(clump))] + rng.normal(0, 0.09) if rng.random() < 0.8 else rng.uniform(0, 2.8)
        h = rng.uniform(0.05, 0.2) * (1.4 if rng.random() < 0.15 else 1.0)
        segs.append(((x, 0.0), (x + rng.normal(0, 0.035), h * 0.55)))
        segs.append((segs[-1][1], (x + rng.normal(0, 0.07), h)))
    bl = L.lines(segs, 0.011, 0.25)
    L.put(bl, mix(g0, g1, np.clip(0.5 + 0.5 * L.noise(0.05, beta=1.0), 0, 1)) * (0.6 + 0.5 * smoothstep(0.0, 0.2, L.Y))[..., None], 0.004, 0.7)
    L.a = np.maximum(L.a, np.clip(bl * 1.7, 0, 1))
    for col in flowers or ():
        for cx in [rng.uniform(0.1, 2.7) for _ in range(7)]:
            for _ in range(rng.integers(3, 7)):
                ct_leaf(L, cx + rng.normal(0, 0.05), rng.uniform(0.06, 0.2), rng.uniform(0.01, 0.016), np.asarray(col, np.float32) * rng.uniform(0.9, 1.08), 2.5, 0.006, 0.6)
    return L


def weeds(m, wd, runs):
    """The grass card stood along the foot of walls: runs of ((x, z), (x, z)), the wall on the left going a -> b."""
    for a, b in runs:
        a, b = V(a[0], 0, a[1]), V(b[0], 0, b[1])
        ln = np.linalg.norm(b - a)
        nd = unit(np.cross(b - a, UP))
        k = 0
        while k * 2.8 < ln - 0.3:
            p, q = a + (b - a) * (k * 2.8 / ln), a + (b - a) * min(1.0, (k + 1) * 2.8 / ln)
            d = np.linalg.norm(q - p)
            tp = UP * 0.34 + nd * 0.07
            m.poly([p + nd * 0.02, q + nd * 0.02, q + nd * 0.02 + tp, p + nd * 0.02 + tp], [wd.uv(0, 0), wd.uv(d, 0), wd.uv(d, 0.36), wd.uv(0, 0.36)], nd, [unit(nd + UP * 0.6)] * 4)
            k += 1


def frame(w, u0, v0, u1, v1, d, nx, ny, fw, mw, rail=None):
    """A sash's frame and glazing bars, standing off the glass (which is painted with them, `d` back in the wall)."""
    b = -d
    w.ebox(u0, v0, u0 + fw, v1, b + 0.045, b, "r")
    w.ebox(u1 - fw, v0, u1, v1, b + 0.045, b, "l")
    w.ebox(u0 + fw, v0, u1 - fw, v0 + fw, b + 0.045, b, "t")
    w.ebox(u0 + fw, v1 - fw, u1 - fw, v1, b + 0.045, b, "b")
    for i in range(1, nx):
        xm = u0 + (u1 - u0) * i / nx
        w.ebox(xm - mw / 2, v0 + fw, xm + mw / 2, v1 - fw, b + 0.026, b, "lr")
    for i in range(1, ny):
        ym = v0 + (v1 - v0) * i / ny
        hw = (rail if rail and i * 2 == ny else mw) / 2
        w.ebox(u0 + fw, ym - hw, u1 - fw, ym + hw, b + (0.04 if rail and i * 2 == ny else 0.022), b, "tb")


def corrugated(L, kind, horiz=False):
    """Corrugated iron, the corrugations running up the layer (or along it): painted red or green, or bare zinc."""
    p = 0.0762
    A, B = (L.Y, L.X) if horiz else (L.X, L.Y)
    wave = np.cos(2 * math.pi * A / p)
    sheet = np.floor(A / 0.762)
    fs = A / 0.762 - sheet
    tn = hsh(sheet, 3.0) - 0.5
    big, fine = L.noise(1.2), L.noise(0.03, beta=1.0)
    st = L.noise(1.6, 0.05, 1.6) if horiz else L.noise(0.05, 1.6, 1.6)
    if kind == "galv":
        col = mix(rgb(128, 134, 138), rgb(176, 181, 184), np.clip(0.5 + 0.3 * tn + 0.25 * L.noise(0.06, beta=1.0) + 0.15 * big, 0, 1))
        rough, rust_k = 0.42, 1.0
    else:
        base = {"red": rgb(146, 50, 40), "green": rgb(60, 92, 68)}[kind]
        col = np.asarray(base, np.float32) * (1 + 0.12 * tn + 0.06 * big + 0.05 * st)[..., None]
        chalk = smoothstep(0.2, 1.4, L.noise(0.7) + 0.5 * st)
        col = mix(col, np.minimum(np.asarray(base, np.float32) * 1.25 + 0.12, 1.0), chalk * 0.35)  # the paint chalks and fades
        rough, rust_k = 0.55, 0.55
    col = col * (1 + 0.13 * wave)[..., None]
    L.put(np.ones_like(L.hgt), col, 0.0085 * wave + 0.0003 * fine, rough + 0.05 * fine.clip(-1, 1))
    L.shade(1 - smoothstep(0.0, 0.012, np.minimum(fs, 1 - fs) * 0.762), 0.35)  # where one sheet laps the next
    if not horiz:
        # lead-headed nails along the purlins, on every third crest; each bleeds a little rust down the sheet
        crest = np.abs(A / p - np.round(A / p)) * p
        on = (np.round(A / p) % 3 == 0)
        for yy in np.arange(0.12, L.hm, 0.86):
            d = np.hypot(crest, B - yy)
            L.put(smoothstep(0.016, 0.008, d) * on, rgb(150, 150, 146), 0.012, 0.5)
            run = on * smoothstep(0.02, 0.0, crest) * smoothstep(yy - 0.5, yy - 0.02, B) * (B < yy) * smoothstep(0.2, 1.2, hsh(np.round(A / p), yy) * 2)
            L.tint(run, rgb(120, 62, 34), 0.5 * rust_k)
        low = smoothstep(0.22, 0.0, B + 0.08 * L.noise(0.2))  # the sheets' feet rust first
        L.tint(low * smoothstep(-0.5, 1.0, L.noise(0.15, beta=1.4)), rgb(118, 60, 34), 0.75 * rust_k)
    patch = smoothstep(1.1, 1.9, L.noise(0.5, beta=1.8) + 0.4 * L.noise(0.06, beta=1.2))
    L.tint(patch, rgb(124, 64, 36), 0.8 * rust_k)
    L.rough = L.rough + 0.3 * patch * rust_k
    L.tint(smoothstep(1.2, 2.0, L.noise(0.09, beta=1.2)), rgb(170, 176, 150), 0.35)  # lichen


def pantiles(L, kind, cs=0.3, tw=0.235):
    """Dutch pantiles (S-rolled, lapped), the eave at the bottom: red clay or black glazed."""
    one = np.ones_like(L.hgt)
    f = (L.X / tw) % 1.0
    k = np.floor(L.X / tw)
    r_ = np.floor(L.Y / cs + 1e-4)
    fy = L.Y / cs - r_
    roll = np.sin((f - 0.15) * 2 * math.pi)
    tn_ = hsh(k, r_)
    fine = L.noise(0.02, beta=1.0)
    if kind == "black":
        col = mix(rgb(22, 23, 26), rgb(54, 56, 62), np.clip(0.45 + 0.3 * roll + 0.25 * (tn_ - 0.5) + 0.06 * fine, 0, 1))
        col = mix(col, rgb(92, 58, 44), smoothstep(0.88, 1.0, tn_) * 0.5)
        rough = 0.22 + 0.3 * (tn_ > 0.88) + 0.04 * fine.clip(-1, 1)
    else:
        col = mix(rgb(132, 58, 38), rgb(196, 102, 62), np.clip(0.45 + 0.22 * roll + 0.5 * (tn_ - 0.5) + 0.08 * fine, 0, 1))
        col = mix(col, rgb(96, 60, 50), smoothstep(0.85, 1.0, hsh(k, r_, 2.0)) * 0.6)  # a few burnt dark
        rough = 0.82 + 0.05 * fine.clip(-1, 1)
    col = col * (1 - 0.6 * smoothstep(0.86, 1.0, fy))[..., None] * (1 - 0.5 * smoothstep(0.04, 0.0, np.abs(f - 0.92)))[..., None]
    L.put(one, col, 0.022 * roll + 0.012 * (1 - fy), rough)
    L.col = L.col * (1 + 0.07 * L.noise(1.5) + 0.05 * streaks(L, 0.08, 1.6))[..., None]
    kk = 0.35 if kind == "black" else 1.0
    L.tint(smoothstep(1.0, 1.8, L.noise(0.08, beta=1.2)), rgb(190, 186, 150), 0.45 * kk)  # lichen
    moss = smoothstep(0.9, 1.6, L.noise(0.5) + 0.5 * L.noise(0.06, beta=1.3))
    L.tint(moss, rgb(84, 104, 46), 0.5 * kk)
    L.tint(smoothstep(0.5, 1.5, L.noise(0.8)), rgb(60, 50, 44), 0.25 * kk)


def ridge_paint(L, c0, c1, joint, rough=0.8):
    """Half-round ridge tiles side by side along the layer, the ridge's line along its middle."""
    cell = np.floor(L.X / 0.4)
    fx = L.X / 0.4 - cell
    L.mat(np.ones_like(L.hgt), plaster(L, c0, c1, 0.25, 0.002, 0.002))
    L.col = L.col * (1 + 0.16 * (hsh(cell, 5.0) - 0.5))[..., None]
    jt = 1 - smoothstep(0.0, 0.014, np.minimum(fx, 1 - fx) * 0.4)
    L.put(jt, joint, -0.004, 0.9, 0.7)
    L.tint(smoothstep(0.6, 1.5, L.noise(0.15, beta=1.3)), rgb(180, 176, 140), 0.35)
    L.rough = L.rough * 0 + rough


# ----------------------------------------------------------------------------------------------
# geometry shared by both families
# ----------------------------------------------------------------------------------------------
def new_mesh(seed):
    m = Mesh(seed)
    m.far, m.farbox = [], []  # what the far twin is made of: (key, points, outward), (key, lo, hi, skip)
    return m


def _ccw(poly):
    a = sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))
    return poly if a > 0 else poly[::-1]


def wall_run(m, R, kit, o, ud, nd, ln, items=(), top=None, outline=None, full=True, far="wall", base=None):
    """A length of wall from o (the foot of its plain picture) along ud, facing nd: the kit's plain picture tiled
    along it (and its upper picture above that), with the patches [(key, u of its left edge or ("c", centre), v
    of its foot)] let in; outline: the wall's shape [(u, v)], convex. The kit dresses each patch's openings."""
    o, ud, nd = V(*o), unit(ud), unit(nd)
    H, g = kit["H"], kit.get("grid", 0.0)
    outline = _ccw(outline or [(0, 0), (ln, 0), (ln, top), (0, top)])
    vmax = max(p[1] for p in outline)
    holes = []
    for key, u, vb in items:
        pt = kit["patch"][key]
        ua = u[1] - pt["w"] / 2 if isinstance(u, tuple) else u
        if g:
            ua = round(ua / g) * g
        holes.append((key, ua, vb, pt))
    rects = [(ua, vb, ua + pt["w"], vb + pt["h"]) for key, ua, vb, pt in holes]
    zones, v = [(kit["plain"], 0.0, min(H, vmax))], H
    while v < vmax - 1e-6:
        zones.append((kit["upper"], v, min(v + R[kit["upper"]].hm, vmax)))
        v += R[kit["upper"]].hm
    for key, va, vb in zones:
        reg, u = R[key], 0.0
        while u < ln - 1e-6:
            ph = (u - math.floor(u / g + 1e-6) * g) if g else 0.0
            seg = min(ln - u, reg.wm - ph - 0.01)
            if g:
                t0 = ph + g * int(m.rng.integers(0, int((reg.wm - seg - ph) / g + 1e-6) + 1))
            else:
                t0 = m.rng.uniform(0, reg.wm - seg)
            w = Wall(m, reg, o, ud, nd, uoff=t0 - u, voff=-va)
            poly = clip_convex([(u, va), (u + seg, va), (u + seg, vb), (u, vb)], outline)
            if len(poly) >= 3:
                w.fill(poly, [r for r in rects if r[0] < u + seg and r[2] > u and r[1] < vb and r[3] > va and r[0] < ln and r[2] > 0])
            u += seg
    for (key, ua, vb, pt), r in zip(holes, rects):
        w = Wall(m, R[pt.get("reg", key)], o, ud, nd, uoff=-ua, voff=-vb)
        poly = clip_convex([(r[0], r[1]), (r[2], r[1]), (r[2], r[3]), (r[0], r[3])], outline)
        opens = [(k, u0 + ua, v0 + vb, u1 + ua, v1 + vb) for k, u0, v0, u1, v1 in pt["opens"]]
        if len(poly) >= 3:
            w.fill(poly, [q[1:] for q in opens] if full else [])  # (the mid twin's windows stay in the wall's face, as painted)
            kit["dress"](m, R, w, key, opens, full)
    if far:
        lo = -FOOT - o[1] if base is None else base
        m.far.append((far, [o + ud * p[0] + UP * (lo if abs(p[1]) < 1e-6 else p[1]) for p in outline], nd))


def skirt(m, reg, o, ud, nd, ln, top, back=0.0, g=0.0):
    """What the wall stands on, from 0.8 m under the ground up to `top`: the region tiled along it."""
    o, ud, nd = V(o[0], 0, o[2]) - unit(nd) * back, unit(ud), unit(nd)
    u = 0.0
    while u < ln - 1e-6:
        ph = (u - math.floor(u / g + 1e-6) * g) if g else 0.0
        seg = min(ln - u, reg.wm - ph - 0.01)
        t0 = ph if g else m.rng.uniform(0, reg.wm - seg)
        a, b = o + ud * u, o + ud * (u + seg)
        m.poly([a - UP * FOOT, b - UP * FOOT, b + UP * top, a + UP * top], [reg.uv(t0, 0), reg.uv(t0 + seg, 0), reg.uv(t0 + seg, FOOT + top), reg.uv(t0, FOOT + top)], nd)
        u += seg


class Roof:
    """Roof slopes laid on a region that repeats along the eaves (and, with `cs`, in courses up the slope, each
    course's tails standing `lap` off the one below). slope(): A -> B is the eaves line (the bed at the tails),
    left to right as seen from outside."""

    def __init__(self, m, top, edge, under=None, cs=None, lap=0.0, t0=0.012, lo=-0.02, step=1, plumb=False):
        self.m, self.top, self.edge, self.under, self.cs, self.lap, self.t0, self.lo, self.step = m, top, edge, under, cs, lap, t0, lo, step
        self.plumb = plumb  # the eaves' edge cut upright (thatch), not square to the slope

    def slope(self, A, B, pitch, S, e0=0.0, e1=0.0, polys=None, smin=0.0, far="roof", u0=0.0, under=True):
        m, top = self.m, self.top
        A, B = V(*A), V(*B)
        ln = np.linalg.norm(B - A)
        ud = unit(B - A)
        out = unit(np.cross(ud, UP))
        cp, sp = math.cos(pitch), math.sin(pitch)
        sd, n = UP * sp - out * cp, UP * cp + out * sp
        P = lambda u, s, l=0.0: A + ud * u + sd * s + n * l  # noqa: E731
        polys = [_ccw(p) for p in (polys or [[(0, 0), (ln, 0), (ln + e1, S), (-e0, S)]])]
        tw, vp = top.wm - 0.02, top.hm
        band = self.cs * self.step if self.cs else vp - 0.02
        for poly in polys:
            poly = clip_convex(poly, [(-99, smin), (99, smin), (99, 99), (-99, 99)])
            if len(poly) < 3:
                continue
            s_lo, s_hi = min(p[1] for p in poly), max(p[1] for p in poly)
            umin, umax = min(p[0] for p in poly), max(p[0] for p in poly)
            i0 = int(math.floor(s_lo / band + 1e-6))
            for i in range(i0, int(math.ceil(s_hi / band - 1e-6))):
                s0, s1 = i * band, (i + 1) * band
                v0 = s0 - math.floor(s0 / vp + 1e-6) * vp
                if v0 + band > vp + 1e-6:
                    v0 = 0.0
                lift = lambda s: self.t0 + self.lap * (s1 - s) / band  # noqa: E731
                for k in range(int(math.floor((umin + u0) / tw)), int(math.ceil((umax + u0) / tw))):
                    ua = k * tw - u0
                    c = clip_convex([(ua, s0), (ua + tw, s0), (ua + tw, s1), (ua, s1)], poly)
                    if len(c) < 3:
                        continue
                    m.poly([P(u, s, lift(s)) for u, s in c], [top.uv(u - ua + 0.01, v0 + s - s0) for u, s in c], n)
                    sb = max(s0, s_lo)
                    us = [u for u, s in c if abs(s - sb) < 1e-6]
                    lo = self.lo if sb <= s_lo + 1e-6 else self.t0
                    if len(us) >= 2 and max(us) - min(us) > 1e-4 and lift(sb) - lo > 0.004:
                        a_, b_ = P(min(us), sb, lift(sb)), P(max(us), sb, lift(sb))
                        dn = UP * ((lo - lift(sb)) / cp) if self.plumb else n * (lo - lift(sb))
                        m.quad(self.edge, a_ + dn, b_ + dn, b_, a_, out if self.plumb else -sd)
            if under and self.under is not None:
                ct_flat(m, self.under, [P(u, s, self.lo - 0.005) for u, s in poly], -n)
            if far:
                m.far.append((far, [P(u, s, self.t0) for u, s in poly], n))
        return P


def cap(m, reg, a, b, w=0.11, h=0.05, fall=0.5, ends=True):
    """A capping along a ridge or a hip from a to b (points on the roof's surface): two faces, the roof falling
    away either side at `fall`."""
    a, b = V(*a), V(*b)
    t = unit(b - a)
    s = unit(np.cross(t, UP))
    ta, tb = a + UP * h, b + UP * h
    for g in (1, -1):
        d = s * g * w - UP * (w * fall - 0.022)
        m.quad(reg, a + d, b + d, tb, ta, s * g + UP)
        if ends:
            ct_flat(m, reg, [a + d, ta, a - UP * 0.01], -t)
            ct_flat(m, reg, [b + d, tb, b - UP * 0.01], t)


def hip_roof(rf, x0, x1, z0, z1, yb, pitch, capreg=None, far="roof", nocap=(), skip=(), under=False, capw=0.11):
    """A hipped roof over the eaves rectangle x0..x1, z0..z1 (the bed `yb` high there). Returns its ridge's ends."""
    W, D = x1 - x0, z1 - z0
    r = min(W, D) / 2
    S, tn = r / math.cos(pitch), math.tan(pitch)
    for tag, A, B in (("f", (x0, yb, z1), (x1, yb, z1)), ("r", (x1, yb, z1), (x1, yb, z0)), ("b", (x1, yb, z0), (x0, yb, z0)), ("l", (x0, yb, z0), (x0, yb, z1))):
        if tag not in skip:
            rf.slope(A, B, pitch, S, -r, -r, far=far, under=under)
    yr = yb + r * tn + (rf.t0 + rf.lap / 2) / math.cos(pitch)
    r0, r1 = (V(x0 + r, yr, (z0 + z1) / 2), V(x1 - r, yr, (z0 + z1) / 2)) if W >= D else (V((x0 + x1) / 2, yr, z0 + r), V((x0 + x1) / 2, yr, z1 - r))
    if capreg is not None:
        if np.linalg.norm(r1 - r0) > 0.05:
            cap(rf.m, capreg, r0, r1, capw, 0.05, tn)
        yc = yb + rf.t0 / math.cos(pitch)
        for tag, c in (("bl", (x0, yc, z0)), ("br", (x1, yc, z0)), ("fl", (x0, yc, z1)), ("fr", (x1, yc, z1))):
            if tag not in nocap:
                e = r0 if np.linalg.norm(V(*c) - r0) < np.linalg.norm(V(*c) - r1) else r1
                cap(rf.m, capreg, c, e, capw, 0.045, tn / math.sqrt(2), ends=False)
    return r0, r1


def eave(m, tr, a, b, ov, y, d=0.16, wall_y=None, ends=""):
    """A boxed eaves from a to b (at the fascia's face, left to right from outside): the fascia `d` deep under y,
    the boarded soffit `ov` back to the wall."""
    a, b = V(a[0], y, a[1]), V(b[0], y, b[1])
    out = unit(np.cross(unit(b - a), UP))
    dn, bk = UP * -d, out * -ov
    m.quad(tr, a + dn, b + dn, b + UP * 0.012, a + UP * 0.012, out)
    m.quad(tr, a + dn + bk, b + dn + bk, b + dn, a + dn, -UP)
    for p, g, on in ((a, -1, "l" in ends), (b, 1, "r" in ends)):
        if on:
            m.quad(tr, p + dn + bk, p + dn, p + UP * 0.012, p + bk + UP * 0.012, unit(b - a) * g)


def stack(m, R, x, z, sw, y0, y1, full, key="stack", pots=2, far="stack", yf=None):
    """A brick chimney: its shaft, two oversailing courses, a flaunching and its pots."""
    st, cp = R[key], R["cap"]
    m.box(st, (x - sw, y0, z - sw), (x + sw, y1, z + sw), None, end=cp, skip="-y", rnd=False)
    m.box(st, (x - sw - 0.04, y1 - 0.2, z - sw - 0.04), (x + sw + 0.04, y1 - 0.06, z + sw + 0.04), None, end=cp)
    if full:
        m.box(st, (x - sw - 0.02, y1 - 0.27, z - sw - 0.02), (x + sw + 0.02, y1 - 0.2, z + sw + 0.02), None, skip="+y")
        m.box(R["zinc"], (x - sw - 0.012, y0, z - sw - 0.012), (x + sw + 0.012, yf if yf else y0 + 0.75, z + sw + 0.012), "x", skip="-y+y")  # the flashing (it runs on down into the roof)
    for i in range(pots):
        px = x + (0.0 if pots == 1 else (i - 0.5) * sw * 0.95)
        m.cyl(R["pot"], (px, y1, z), (px, y1 + 0.34, z), 0.095, 0.075, 8 if full else 5, end=R["trough"], caps=(False, True), ref=(1, 0, 0))
    m.farbox.append((far, (x - sw, y0, z - sw), (x + sw, y1 + 0.2, z + sw), "-y"))


def far_build(f, m):
    """The far twin from what the builder noted: each key a flat colour, the mean of the full model's there."""
    keys = []
    for k in [q[0] for q in m.far] + [q[0] for q in m.farbox]:
        if k not in keys:
            keys.append(k)
    for key in keys:
        pts = [p for q in m.far if q[0] == key for p in q[1]] + [V(*p) for q in m.farbox if q[0] == key for p in (q[1], q[2])]
        lo, hi = np.min(pts, 0) - 0.08, np.max(pts, 0) + 0.08
        lo[1] = max(lo[1], 0.05)
        ny = (0.25, 1) if key.startswith("roof") else ((-0.3, 0.3) if key.startswith("wall") else (-1, 1))
        g = f.group(key, f.colour(lo, hi, ny))
        for k, p, out in m.far:
            if k == key:
                f.poly(g, p, out)
        for k, a, b, skip in m.farbox:
            if k == key:
                f.box(g, a, b, skip)


def brick(L, cols, mortar, vb=0.0, tone=0.16):
    """Brickwork in cross bond (a course of stretchers, a course of headers), a brick 0.22 by 0.0625 with its
    joint; it repeats every 0.22 m along and every 0.25 m up, so pieces of it can be laid side by side."""
    cs = 0.0625
    yg = L.Y + vb
    r = np.floor(yg / cs + 1e-4)
    fy = yg / cs - r
    header = (r % 2 == 1)
    cw = np.where(header, 0.11, 0.22).astype(np.float32)
    off = np.where(header, 0.055, np.where((r // 2) % 2 == 0, 0.0, 0.11)).astype(np.float32)
    xs = (L.X + off) / cw
    k = np.floor(xs + 1e-4)
    fx = xs - k
    d = np.minimum(np.minimum(fx, 1 - fx) * cw, np.minimum(fy, 1 - fy) * cs)
    stone = smoothstep(0.002, 0.009, d)
    h1, h2 = hsh(r, k), hsh(r, k, 3.0)
    big, fine = L.noise(0.6, beta=1.8), L.noise(0.02, beta=1.0)
    col = palette(cols, h1) * (1 + tone * (h2 - 0.5) * 2 + 0.06 * big + 0.06 * fine)[..., None] * np.where(header, 0.93, 1.0)[..., None]
    mc = np.asarray(mortar, np.float32) * (1 + 0.06 * big + 0.05 * fine)[..., None]
    L.put(np.ones_like(L.hgt), mix(mc, col, stone), 0.004 * stone + 0.0015 * (h2 - 0.5) * stone + 0.0006 * fine, 0.86)
    L.ao = 0.8 + 0.2 * stone
    return stone


# ----------------------------------------------------------------------------------------------
# the villas (Rotorua)
# ----------------------------------------------------------------------------------------------
P = math.radians
VB = 0.45  # the floor above the ground: the boards start here, the base boards run from here down
BW = 0.15  # a weatherboard's cover
VPPM = 92
CW, CWN = 0.11, 0.08  # the facings' width, a narrow window's
WHITE = rgb(240, 237, 226)
VSPEC = {
    "A": dict(paint=rgb(232, 226, 208), sash=rgb(120, 38, 34), door=rgb(104, 32, 30), kind="rust", wear=0.45, H=3.3, roof="red", seed=700),
    "B": dict(paint=rgb(164, 180, 186), sash=WHITE, door=rgb(48, 70, 86), kind="rust", wear=1.0, H=3.3, roof="galv", seed=730),
    "C": dict(paint=rgb(214, 198, 152), sash=rgb(62, 86, 64), door=rgb(112, 68, 38), kind="bevel", wear=0.6, H=2.7, roof="green", seed=760),
}
VPATCH = {  # the patches: their size, the openings the geometry cuts (kind, u0, v0, u1, v1), the foot's height they are painted for
    "sash": dict(w=1.35, h=2.55, opens=[("sash", 0.2, 0.42, 1.15, 2.27)]),
    "nsash": dict(w=0.7, h=2.55, opens=[("nsash", 0.15, 0.42, 0.55, 2.27)]),
    "small": dict(w=0.9, h=1.35, opens=[("small", 0.2, 0.3, 0.7, 1.05)]),
    "bdoor": dict(w=1.05, h=2.25, opens=[("bdoor", 0.14, 0.05, 0.91, 2.0)]),
    "case3": dict(w=2.1, h=1.95, opens=[("case3", 0.15, 0.33, 1.95, 1.63)]),
    "case2": dict(w=1.5, h=1.95, opens=[("case2", 0.15, 0.33, 1.35, 1.63)]),
    "doorA": dict(w=1.7, h=2.85, opens=[("doorA", 0.12, 0.05, 1.58, 2.55)]),
    "doorB": dict(w=1.3, h=2.7, opens=[("doorB", 0.2, 0.05, 1.1, 2.45)]),
    "doorC": dict(w=1.3, h=2.4, opens=[("doorC", 0.2, 0.05, 1.1, 2.1)]),
}
VUSE = {"A": ("sash", "nsash", "small", "bdoor", "doorA"), "B": ("sash", "small", "bdoor", "doorB"), "C": ("case3", "case2", "small", "bdoor", "doorC")}
CASE_T = 0.92  # a casement's lower light, to the transom under its fanlight


def vcw(kind):
    return CWN if kind == "nsash" else (CW if kind in ("sash", "doorA", "doorB") else 0.09)


def weatherboard(L, sp, vb=0.0, dirt=True):
    """Painted weatherboards: rusticated (a flat face under a cove, the villa's) or bevel-back (the bungalow's)."""
    paint = np.asarray(sp["paint"], np.float32)
    k = np.floor(L.Y / BW + 1e-4)
    f = L.Y / BW - k
    tn = hsh(k + round(vb / BW), 9.0) - 0.5
    col = paint * (1 + 0.05 * tn + 0.03 * L.noise(1.2) + 0.025 * L.noise(0.6, 0.02, 1.3))[..., None]
    if sp["kind"] == "rust":
        c = smoothstep(0.76, 0.99, f)
        hgt = -0.014 * np.sin(c * math.pi / 2)
        col = col * (1 - 0.42 * smoothstep(0.80, 0.97, f))[..., None] * (1 + 0.05 * smoothstep(0.10, 0.0, f))[..., None]
    else:
        hgt = 0.017 * (1 - f)
        col = col * (1 - 0.48 * smoothstep(0.88, 1.0, f))[..., None] * (1 + 0.05 * smoothstep(0.12, 0.0, f))[..., None]
    L.put(np.ones_like(L.hgt), col, hgt + 0.0005 * L.noise(0.5, 0.01, 1.2), 0.55)
    jx = hsh(k + round(vb / BW), 4.0) * L.wm * 4.5  # a butt joint in a board here and there
    L.shade(smoothstep(0.006, 0.002, np.abs(L.X - jx)) * (f < 0.8), 0.4)
    yg = L.Y + vb
    wear = smoothstep(1.7, 2.3, L.noise(0.05, 0.25, 1.3) + 0.7 * L.noise(0.8) + 1.0 * smoothstep(0.7, 0.0, yg) + 0.5 * smoothstep(0.25, 0.0, f))
    L.tint(wear, rgb(140, 132, 118), 0.75 * sp["wear"])  # bare grey wood where the paint has flaked
    L.rough = L.rough + 0.3 * wear * sp["wear"]
    L.tint(smoothstep(0.2, 1.3, streaks(L, 0.07, 1.4)) * 0.5, rgb(120, 118, 104), 0.12 * (0.5 + sp["wear"]))
    if dirt:
        foot(L, rgb(96, 86, 62), 0.55, 0.4, rgb(92, 108, 64), y0=-vb - 0.2)


def vl_sash(L, sp, kind, u0, v0, u1, v1, seed):
    cw = vcw(kind)
    run = L.rect(u0 - cw, v0 - 1.0, u1 + cw, v0 - cw, 4.0) * smoothstep(-0.2, 0.9, streaks(L, 0.05, 0.9)) * smoothstep(v0 - 1.0, v0 - 0.1, L.Y)
    L.tint(run, rgb(96, 94, 80), 0.2)
    trim_put(L, L.rect(u0 - cw, v0 - cw, u1 + cw, v1 + cw, 0.6), WHITE, 0.028)
    trim_put(L, L.rect(u0 - cw - 0.04, v1 + cw, u1 + cw + 0.04, v1 + cw + 0.05, 0.6), WHITE, 0.06)
    trim_put(L, L.rect(u0 - cw - 0.05, v0 - cw - 0.05, u1 + cw + 0.05, v0 - cw, 0.6), WHITE, 0.07)
    if kind in ("case3", "case2"):
        n = 3 if kind == "case3" else 2
        L.put(L.rect(u0, v0, u1, v1, 0.6), sp["sash"], 0.0, 0.5)
        for i in range(n):
            xa, xb = u0 + (u1 - u0) * i / n, u0 + (u1 - u0) * (i + 1) / n
            window(L, xa + 0.012, v0 + 0.01, xb - 0.012, v0 + CASE_T, sp["sash"], 0.05, 1, 1, 0.02, curtain=rgb(236, 230, 212), sky=0.9, warm=0.4 if i == 1 else 0.0)
            ya, yb = v0 + CASE_T + 0.035, v1 - 0.012
            window(L, xa + 0.012, ya, xb - 0.012, yb, sp["sash"], 0.04, 4, 2, 0.011, sky=0.7)
            g = L.rect(xa + 0.055, ya + 0.04, xb - 0.055, yb - 0.04, 0.6)  # leadlight: amber and green glass
            L.tint(g * (hsh(np.floor(L.X / 0.07), np.floor(L.Y / 0.07)) > 0.45), rgb(196, 150, 60), 0.5)
            L.tint(g * (hsh(np.floor(L.X / 0.07), np.floor(L.Y / 0.07), 2.0) > 0.75), rgb(70, 120, 84), 0.5)
        return
    nx, ny = {"sash": (2, 2), "nsash": (1, 2), "small": (2, 2)}[kind]
    window(L, u0, v0, u1, v1, sp["sash"], 0.05, nx, ny, 0.022, curtain=rgb(240, 238, 230) if kind != "small" else None, sky=0.9, warm=0.45 if seed % 3 == 0 else 0.0)
    if kind != "small":  # the meeting rail, the upper sash's shadow on the lower
        vm = (v0 + v1) / 2
        L.put(L.rect(u0 + 0.03, vm - 0.024, u1 - 0.03, vm + 0.024, 0.6), sp["sash"], 0.02, 0.5)
        L.shade(L.rect(u0 + 0.05, vm - 0.06, u1 - 0.05, vm - 0.024, 1.5), 0.35)


def vl_door(L, sp, kind, u0, v0, u1, v1, seed):
    cw = vcw(kind)
    trim_put(L, L.rect(u0 - cw, -1, u1 + cw, v1 + cw, 0.6), WHITE, 0.028)
    trim_put(L, L.rect(u0 - cw - 0.04, v1 + cw, u1 + cw + 0.04, v1 + cw + 0.05, 0.6), WHITE, 0.06)
    L.put(L.rect(u0, v0, u1, v1, 0.6), np.asarray(WHITE, np.float32) * 0.93, 0.0, 0.55, 0.9)
    dk = np.asarray(sp["door"], np.float32)
    if kind == "doorA":  # the door between side lights, a fanlight over all three, coloured glass in its corners
        panel_door(L, u0 + 0.28, v0 + 0.01, u1 - 0.28, 2.08, dk, seed)
        for xa, xb in ((u0 + 0.045, u0 + 0.225), (u1 - 0.225, u1 - 0.045)):
            window(L, xa, 0.95, xb, 2.08, WHITE, 0.022, 1, 3, 0.014, sky=0.8)
            L.tint(L.rect(xa + 0.02, 0.95, xb - 0.02, 1.3, 0.6) + L.rect(xa + 0.02, 1.74, xb - 0.02, 2.08, 0.6), rgb(150, 44, 40), 0.45)
            L.put(L.rect(xa, v0 + 0.06, xb, 0.86, 0.6), np.asarray(WHITE, np.float32) * 0.9, -0.008, 0.55)
        window(L, u0 + 0.045, 2.17, u1 - 0.045, v1 - 0.04, WHITE, 0.025, 5, 1, 0.016, sky=0.85, warm=0.5)
        L.tint(L.rect(u0 + 0.06, 2.19, u0 + 0.3, v1 - 0.06, 0.6) + L.rect(u1 - 0.3, 2.19, u1 - 0.06, v1 - 0.06, 0.6), rgb(60, 80, 150), 0.45)
    elif kind == "doorB":
        panel_door(L, u0 + 0.04, v0 + 0.01, u1 - 0.04, 2.06, dk, seed, glazed=False)
        window(L, u0 + 0.04, 2.13, u1 - 0.04, v1 - 0.035, WHITE, 0.025, 2, 1, 0.016, sky=0.85)
    elif kind == "doorC":
        panel_door(L, u0 + 0.03, v0 + 0.01, u1 - 0.03, v1 - 0.03, dk, seed)
    else:  # the back door: ledged boards, painted
        plank_door(L, u0 + 0.02, v0 + 0.01, u1 - 0.02, v1 - 0.02, dk * 0.8, dk * 1.1, 0.11, iron=False)
        L.put(L.discs([(u1 - 0.1, v0 + 1.0, 0.028)]), rgb(40, 38, 36), 0.02, 0.4)


def vl_dress(m, R, w, key, opens, full):
    tr = R["trim"]
    for kind, u0, v0, u1, v1 in opens if full else ():
        cw, door = vcw(kind), "door" in kind
        d = 0.09 if door else 0.07
        w.opening(u0, v0, u1, v1, d, tr, casing=(cw, 0.028))
        w.ebox(u0 - cw - 0.04, v1 + cw, u1 + cw + 0.04, v1 + cw + 0.05, 0.065)
        if door:
            continue
        w.ebox(u0 - cw - 0.05, v0 - cw - 0.05, u1 + cw + 0.05, v0 - cw, 0.075)
        if kind in ("sash", "nsash"):  # the little blocks under the sill
            for u in (u0 - cw + 0.01, u1 + cw - 0.07):
                wbox(m, tr, w, u, v0 - cw - 0.17, u + 0.06, v0 - cw - 0.05, 0.05)
        if kind in ("case3", "case2"):
            n = 3 if kind == "case3" else 2
            frame(w, u0, v0, u1, v1, d, n, 1, 0.04, 0.05)
            w.ebox(u0 + 0.04, v0 + CASE_T - 0.01, u1 - 0.04, v0 + CASE_T + 0.045, -d + 0.04, -d, "tb")
        else:
            nx, ny = {"sash": (2, 2), "nsash": (1, 2), "small": (2, 2)}[kind]
            frame(w, u0, v0, u1, v1, d, nx, ny, 0.05, 0.022, rail=0.048 if kind != "small" else None)


def wbox(m, reg, w, u0, v0, u1, v1, d, d0=0.0):
    """A block on a wall, of a strip of the atlas (not of the wall's picture)."""
    P_ = w.P
    m.quad(reg, P_(u0, v0, d), P_(u1, v0, d), P_(u1, v1, d), P_(u0, v1, d), w.nd)
    m.quad(reg, P_(u0, v0, d0), P_(u0, v1, d0), P_(u0, v1, d), P_(u0, v0, d), -w.ud)
    m.quad(reg, P_(u1, v0, d0), P_(u1, v1, d0), P_(u1, v1, d), P_(u1, v0, d), w.ud)
    m.quad(reg, P_(u0, v0, d0), P_(u1, v0, d0), P_(u1, v0, d), P_(u0, v0, d), -w.vd)
    m.quad(reg, P_(u0, v1, d0), P_(u1, v1, d0), P_(u1, v1, d), P_(u0, v1, d), w.vd)


def eave_brackets(m, tr, a, b, y, n):
    """Paired brackets under a boxed eaves, on the wall from a to b (x, z), the soffit at y."""
    w = Wall(m, tr, (a[0], y, a[1]), (b[0] - a[0], 0, b[1] - a[1]), np.cross(V(b[0] - a[0], 0, b[1] - a[1]), UP))
    ln = math.hypot(b[0] - a[0], b[1] - a[1])
    for i in range(n):
        uc = 0.35 + (ln - 0.7) * i / max(1, n - 1)
        for du in (-0.09, 0.09):
            u = uc + du
            m.quad(tr, w.P(u - 0.025, -0.26, 0.024), w.P(u + 0.025, -0.26, 0.024), w.P(u + 0.025, -0.05, 0.3), w.P(u - 0.025, -0.05, 0.3), w.nd - UP)
            for g in (-1, 1):
                ct_flat(m, tr, [w.P(u + g * 0.025, -0.26, 0.024), w.P(u + g * 0.025, -0.05, 0.3), w.P(u + g * 0.025, 0.0, 0.3), w.P(u + g * 0.025, 0.0, 0.024)], w.ud * g)
            m.quad(tr, w.P(u - 0.025, -0.05, 0.3), w.P(u + 0.025, -0.05, 0.3), w.P(u + 0.025, 0.0, 0.3), w.P(u - 0.025, 0.0, 0.3), w.nd)


def hood(m, R, key, o, ud, nd, u0, u1, v):
    """A sun hood over a window: a little roof of iron on two brackets."""
    tr = R["trim"]
    w = Wall(m, tr, o, ud, nd)
    a, b = u0 - 0.2, u1 + 0.2
    q = [w.P(a, v + 0.1, 0.5), w.P(b, v + 0.1, 0.5), w.P(b, v + 0.42, 0.0), w.P(a, v + 0.42, 0.0)]
    ct_flat(m, R[key], q, w.nd + UP)
    ct_flat(m, tr, [p - UP * 0.02 for p in q], -UP - w.nd * 0.3)
    m.quad(tr, w.P(a, v + 0.02, 0.5), w.P(b, v + 0.02, 0.5), w.P(b, v + 0.11, 0.5), w.P(a, v + 0.11, 0.5), w.nd)
    for u in (a + 0.03, b - 0.03):
        for g in (-1, 1):
            ct_flat(m, tr, [w.P(u + g * 0.015, v - 0.2, 0.0), w.P(u + g * 0.015, v + 0.06, 0.46), w.P(u + g * 0.015, v + 0.4, 0.0)], w.ud * g)
        m.quad(tr, w.P(u - 0.015, v - 0.2, 0.0), w.P(u + 0.015, v - 0.2, 0.0), w.P(u + 0.015, v + 0.06, 0.46), w.P(u - 0.015, v + 0.06, 0.46), w.nd - UP)


def vkit(tag):
    return dict(H=VSPEC[tag]["H"], plain="plain" + tag, upper="shingle" if tag == "C" else "upper" + tag,
                patch={(k if not k.startswith("door") else "door"): dict(VPATCH[k], reg=k + tag if not k.startswith("door") else k) for k in VUSE[tag]}, dress=vl_dress)


def fret(L, segs, width, discs=()):
    """Fretwork sawn out of a board, on a cut-out card: the lines and discs are the wood."""
    L.a[:] = 0
    L.col[:] = WHITE
    msk = np.maximum(L.lines(segs, width, 0.3), L.discs(discs) if discs else 0)
    L.put(np.ones_like(L.hgt), np.asarray(WHITE, np.float32) * (1 + 0.04 * L.noise(0.3))[..., None], 0.0, 0.6)
    L.col = L.col * (0.82 + 0.18 * smoothstep(0.3, 0.9, blur(msk, 1.2)))[..., None]
    L.a = np.clip(msk * 1.6, 0, 1)


def villa_paint(atl):
    one = lambda L: np.ones_like(L.hgt)  # noqa: E731
    for tag, sp in VSPEC.items():
        sd = sp["seed"]
        L = Layer(2.4, sp["H"], VPPM, sd + 1)
        weatherboard(L, sp)
        atl.add("plain" + tag, L)
        if tag == "A":
            L = Layer(2.4, 1.2, VPPM, sd + 2)
            weatherboard(L, sp, sp["H"], dirt=False)
            atl.add("upper" + tag, L)
        for i, key in enumerate(VUSE[tag]):
            pt = VPATCH[key]
            L = Layer(pt["w"], pt["h"], VPPM, sd + 10 + i)
            vbn = 0.0 if "door" in key else (0.45 if key in ("sash", "nsash") else 0.75)
            weatherboard(L, sp, vbn)
            for kind, u0, v0, u1, v1 in pt["opens"]:
                (vl_door if "door" in kind else vl_sash)(L, sp, kind, u0, v0, u1, v1, sd + i)
            atl.add(key if key.startswith("door") else key + tag, L)
        L = Layer(3.048 + 0.02, 2.6, 72, sd + 3)
        corrugated(L, sp["roof"])
        atl.add("roof" + tag, L)
        L = Layer(1.8, 0.26, 64, sd + 4)  # the ridging: plain sheet of the roof's colour, rolled
        c = {"red": rgb(146, 50, 40), "green": rgb(60, 92, 68), "galv": rgb(150, 156, 160)}[sp["roof"]]
        metal(L, np.asarray(c, np.float32) * 0.85, np.minimum(np.asarray(c, np.float32) * 1.15, 1.0), rust=rgb(124, 64, 36) if sp["roof"] == "galv" else None)
        L.rough = L.rough * 0 + 0.5
        atl.add("cap" + tag, L)
    sd = 790
    L = Layer(2.4, 1.2, VPPM, sd + 1)  # the bungalow's gables: sawn shingles, stained dark
    L.mat(one(L), tiles(L, 0.13, 0.115, [rgb(96, 66, 44), rgb(82, 56, 40), rgb(110, 76, 50), rgb(74, 52, 38), rgb(100, 72, 52)], 0.012, 0.005, 0.25, 0.14, 0.008))
    L.tint(smoothstep(0.4, 1.5, L.noise(0.5)), rgb(120, 112, 98), 0.3)
    atl.add("shingle", L)
    L = Layer(2.4, 1.3, 64, sd + 2)  # the base boards between the piles: spaced boards, the dark under the house between them
    c = rgb(214, 208, 190)
    mt, gap = boards(L, True, 0.16, np.asarray(c, np.float32) * 0.86, c, 0.012, tone=0.15, depth=0.02)
    L.mat(one(L), mt)
    L.put(gap, rgb(14, 12, 10), -0.02, 0.9, 0.3)
    L.tint(smoothstep(0.9, 1.6, L.noise(0.3, 0.05, 1.3) + 0.5 * smoothstep(1.0, 0.75, L.Y)), rgb(130, 124, 110), 0.6)
    L.tint(smoothstep(1.15, 0.7, L.Y + 0.12 * L.noise(0.4)), rgb(84, 74, 52), 0.6)
    L.tint(smoothstep(1.25, 0.8, L.Y) * smoothstep(0.0, 1.0, L.noise(0.5)), rgb(86, 104, 58), 0.4)
    L.shade(smoothstep(0.12, 0.0, 1.25 - L.Y), 0.35, 0.3)
    atl.add("skirt", L)
    L = Layer(2.2, 0.42, 64, sd + 3)
    painted(L, WHITE)
    atl.add("trim", L)
    L = Layer(2.0, 0.5, 64, sd + 4)  # the veranda's floor: bare tongue-and-groove gone grey, worn pale down the middle
    L.mat(one(L), boards(L, True, 0.1, rgb(96, 84, 70), rgb(160, 148, 128), 0.004, 0.6, rgb(150, 148, 142), 0.2)[0])
    atl.add("deck", L)
    L = Layer(1.5, 0.6, 64, sd + 5)  # concrete: the steps
    L.mat(one(L), plaster(L, rgb(168, 164, 154), rgb(136, 134, 128), 0.4, 0.004, 0.004))
    L.col = L.col * (1 - 0.1 * (L.noise(0.008, beta=0.2) > 1.4))[..., None]
    L.tint(smoothstep(0.4, 1.3, L.noise(0.3, beta=1.8)), rgb(98, 108, 72), 0.3)
    L.tint(smoothstep(0.3, 0.0, L.Y), rgb(84, 74, 52), 0.4)
    atl.add("step", L)
    L = Layer(2.0, 0.3, 64, sd + 6)  # sawn timber gone grey: the tank stand
    L.mat(one(L), boards(L, True, 0.15, rgb(84, 74, 62), rgb(150, 138, 120), 0.004, 0.75, rgb(150, 148, 142), 0.2)[0])
    atl.add("wood", L)
    L = Layer(2.0, 0.24, 60, sd + 7)  # painted iron: gutters, downpipes, flashings
    metal(L, rgb(150, 152, 150), rgb(196, 198, 194), rust=rgb(124, 64, 36))
    L.rough = L.rough * 0 + 0.5
    atl.add("zinc", L)
    L = Layer(1.0, 0.13, 60, sd + 8)
    L.put(one(L), mix(rgb(16, 16, 15), rgb(44, 40, 32), np.clip(0.4 + 0.4 * L.noise(0.1, beta=1.3), 0, 1)), 0.0, 0.5, 0.5)
    atl.add("trough", L)
    L = Layer(0.88 + 0.02, 1.5, 88, sd + 9)  # the chimney: soft orange-red brick, sooted at the top
    brick(L, [rgb(170, 88, 58), rgb(150, 72, 50), rgb(184, 104, 70), rgb(132, 66, 52), rgb(160, 96, 72)], rgb(186, 178, 160))
    L.col = L.col * (1 + 0.05 * streaks(L, 0.05, 1.0))[..., None]
    L.tint(smoothstep(0.9, 1.5, L.Y + 0.15 * L.noise(0.3)), rgb(40, 36, 34), 0.5)
    L.tint(smoothstep(0.5, 1.5, L.noise(0.2, beta=1.5)), rgb(206, 198, 180), 0.25)
    atl.add("stack", L)
    L = Layer(0.5, 0.5, 64, sd + 10)
    L.mat(one(L), plaster(L, rgb(160, 156, 146), rgb(120, 116, 110), 0.2, 0.003, 0.003))
    L.tint(smoothstep(0.4, 1.4, L.noise(0.15, beta=1.3)), rgb(60, 56, 52), 0.4)
    atl.add("cap", L)
    L = Layer(0.4, 0.5, 64, sd + 11)
    L.mat(one(L), plaster(L, rgb(178, 96, 62), rgb(146, 74, 50), 0.2, 0.002, 0.002))
    L.tint(smoothstep(0.1, 0.4, L.X + 0.05 * L.noise(0.1)), rgb(40, 36, 34), 0.5)
    atl.add("pot", L)
    L = Layer(1.6, 0.9, 64, sd + 12)  # the tank: corrugated galvanised iron, rolled (its rings across the layer's length)
    corrugated(L, "galv", horiz=False)
    L.tint(smoothstep(0.5, 1.4, L.noise(0.6)), rgb(190, 196, 178), 0.2)
    atl.add("tank", L)
    # Fretwork, on cut-out cards: a veranda bracket (the post at its left, the beam along its top), the slatted
    # frieze under the beam, the gable's screen (under 30 degree barge boards).
    L = Layer(0.46, 0.46, 110, sd + 13)
    a = [(0.46 - 0.40 * math.cos(t), 0.46 - 0.40 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 14)]
    b = [(0.46 - 0.24 * math.cos(t), 0.46 - 0.24 * math.sin(t)) for t in np.linspace(0, math.pi / 2, 10)]
    segs = list(zip(a, a[1:])) + list(zip(b, b[1:])) + [((0.02, 0.0), (0.02, 0.46)), ((0.0, 0.44), (0.46, 0.44))]
    segs += [((0.02, 0.44), (0.19, 0.27)), ((0.1, 0.44), (0.23, 0.31)), ((0.02, 0.36), (0.15, 0.23))]
    fret(L, segs, 0.03, [(0.115, 0.345, 0.05), (0.3, 0.14, 0.03), (0.32, 0.37, 0.028), (0.09, 0.16, 0.028)])
    atl.add("bracket", L)
    L = Layer(1.0, 0.26, 110, sd + 14)
    segs = [((0, 0.24), (1, 0.24)), ((0, 0.03), (1, 0.03))] + [((x, 0.03), (x, 0.24)) for x in np.arange(0.05, 1.0, 0.1)]
    fret(L, segs, 0.034, [(x, 0.135, 0.03) for x in np.arange(0.05, 1.0, 0.1)])
    atl.add("frieze", L)
    L = Layer(1.5, 0.8, 90, sd + 15)
    tn = math.tan(P(30))
    segs = [((0.75, 0.0), (0.75, 0.8)), ((0.1, 0.36), (1.4, 0.36))]
    segs += [((0.75, 0.36), (0.75 + g * dx, 0.78 - dx * tn)) for g in (-1, 1) for dx in (0.2, 0.4, 0.6)]
    segs += [((0.75 + g * 0.05, 0.36), (0.75 + g * 0.62, 0.36 + 0.05)) for g in (-1, 1)]
    fret(L, segs, 0.04, [(0.75, 0.36, 0.09)])
    L.a = L.a * (L.Y < 0.80 - np.abs(L.X - 0.75) * tn)
    atl.add("gfret", L)
    atl.add("weeds", grass_card(rgb(70, 112, 44), rgb(128, 160, 66), sd + 16, flowers=[rgb(236, 232, 220), rgb(214, 96, 150)]))


def vwall(m, R, K, xz, ud, nd, ln, items=(), top=None, outline=None, full=True, far="wall", sk=True):
    wall_run(m, R, K, (xz[0], VB, xz[1]), ud, nd, ln, items, top, outline, full, far)
    if sk:
        skirt(m, R["skirt"], (xz[0], 0, xz[1]), ud, nd, ln, VB + 0.005, back=0.02)


def corner(m, tr, x, z, sx, sz, y1, y0=VB):
    """A corner board: 0.1 along each wall, a board's thickness proud of the weatherboards."""
    lo, hi = V(x - sx * 0.1, y0, z - sz * 0.1), V(x + sx * 0.024, y1, z + sz * 0.024)
    m.box(tr, np.minimum(lo, hi), np.maximum(lo, hi), "y", skip="-y+y")


def post(m, R, x, z, y0, y1, full):
    """A veranda post: square at its foot and head, turned between."""
    tr = R["trim"]
    if not full:
        m.beam(tr, (x, y0, z), (x, y1, z), 0.1, 0.1, up=(0, 0, 1), caps=(False, False))
        return
    ya, yb = y0 + 0.85, y1 - 0.5
    m.beam(tr, (x, y0, z), (x, ya, z), 0.11, 0.11, up=(0, 0, 1), caps=(False, True))
    m.beam(tr, (x, yb, z), (x, y1, z), 0.11, 0.11, up=(0, 0, 1), caps=(True, False))
    ym = ya + (yb - ya) * 0.4
    for a, b, ra, rb in ((ya, ya + 0.06, 0.056, 0.04), (ya + 0.06, ym, 0.04, 0.052), (ym, yb - 0.06, 0.052, 0.036), (yb - 0.06, yb, 0.036, 0.056)):
        m.cyl(tr, (x, a, z), (x, b, z), ra, rb, 7, caps=(False, False), ref=(1, 0, 0))
    m.box(tr, (x - 0.07, y1 - 0.5, z - 0.07), (x + 0.07, y1 - 0.46, z + 0.07), "x")


def card(m, reg, p0, du, dv, flip=False):
    """A cut-out card seen from both sides: the region over p0, p0 + du, p0 + du + dv, p0 + dv."""
    p0, du, dv = V(*p0), V(*du), V(*dv)
    ua, ub = (reg.wm, 0.0) if flip else (0.0, reg.wm)
    pts, uv = [p0, p0 + du, p0 + du + dv, p0 + dv], [reg.uv(ua, 0), reg.uv(ub, 0), reg.uv(ub, reg.hm), reg.uv(ua, reg.hm)]
    n = unit(np.cross(du, dv))
    m.poly([p + n * 0.003 for p in pts], uv, n)
    m.poly([p - n * 0.003 for p in pts], uv, -n)


def veranda_run(m, R, a, b, yb, posts, full, ends=(True, True)):
    """Under a veranda beam from a to b (x, z), its underside yb: the posts' brackets and the frieze between them."""
    if not full:
        return
    a, b = V(a[0], yb, a[1]), V(b[0], yb, b[1])
    t = unit(b - a)
    ln = np.linalg.norm(b - a)
    ps = sorted(posts)
    for i, s in enumerate(ps):
        for g in (1, -1):
            if (g > 0 and s > ln - 0.3) or (g < 0 and s < 0.3):
                continue
            card(m, R["bracket"], a + t * (s + g * 0.05) - UP * 0.64, t * g * 0.38, UP * 0.38)
    for s0, s1 in zip(ps, ps[1:]):
        n = max(1, int(round((s1 - s0 - 0.1) / 1.0)))
        for k in range(n):
            p = a + t * (s0 + 0.05 + (s1 - s0 - 0.1) * k / n)
            card(m, R["frieze"], p - UP * 0.26, t * (s1 - s0 - 0.1) / n, UP * 0.26)


def steps(m, st, x0, x1, z, top, n, out=1):
    """Concrete steps up to `top` from the ground, standing out from z towards `out` (+z or -z)."""
    for i in range(n):
        h = top * (n - i) / (n + 1)
        za, zb = z + out * 0.3 * i, z + out * 0.3 * (i + 1)
        m.box(st, (x0, -FOOT, min(za, zb)), (x1, h, max(za, zb)), None, end=st, skip="-y" + ("-z" if out > 0 else "+z") * (i == 0), rnd=False)


def tank(m, R, x, z, full, r=0.72, stand=1.25, h=1.55):
    """The rainwater tank: corrugated iron on a timber stand, its lid a low cone, the pipe from the gutter above."""
    wd = R["wood"]
    for sx in (-1, 1):
        for sz in (-1, 1):
            m.beam(wd, (x + sx * 0.55, -FOOT, z + sz * 0.55), (x + sx * 0.55, stand, z + sz * 0.55), 0.12, 0.12, up=(0, 0, 1), caps=(False, False))
        m.beam(wd, (x + sx * 0.55, stand - 0.07, z - 0.75), (x + sx * 0.55, stand - 0.07, z + 0.75), 0.07, 0.15, caps=(True, True))
        if full:
            m.beam(wd, (x + sx * 0.6, 0.05, z - 0.55), (x + sx * 0.6, stand - 0.2, z + 0.55), 0.03, 0.1, up=(0, 1, 0), caps=(False, False))
    m.box(wd, (x - 0.78, stand, z - 0.78), (x + 0.78, stand + 0.05, z + 0.78), "x")
    n = 12 if full else 7
    y0 = stand + 0.05
    m.cyl(R["tank"], (x, y0, z), (x, y0 + h, z), r, r, n, caps=(False, False), ref=(1, 0, 0))
    m.cyl(R["zinc"], (x, y0 + h, z), (x, y0 + h + 0.16, z), r + 0.02, 0.05, n, caps=(False, True), ref=(1, 0, 0))
    if full:
        m.cyl(R["zinc"], (x + r - 0.02, y0 + 0.12, z), (x + r + 0.14, y0 + 0.12, z), 0.025, 0.025, 5, caps=(False, True))  # the tap
    m.farbox.append(("tank", (x - r * 0.9, y0, z - r * 0.9), (x + r * 0.9, y0 + h + 0.1, z + r * 0.9), "-y"))


def lean_to(m, R, K, rf, x0, x1, zw, depth, yw, vback, full, items=(), key="roofl"):
    """A lean-to against the back wall (at z = zw): its three walls, its roof falling away from the house from yw."""
    zb = zw - depth
    fall = yw - (VB + vback + 0.03)
    pl = math.atan(fall / depth)
    vwall(m, R, K, (x1, zb), (-1, 0, 0), (0, 0, -1), x1 - x0, items, top=vback, full=full)
    vwall(m, R, K, (x1, zw), (0, 0, -1), (1, 0, 0), depth, outline=[(0, 0), (depth, 0), (depth, vback), (0, vback + fall)], full=full)
    vwall(m, R, K, (x0, zb), (0, 0, 1), (-1, 0, 0), depth, outline=[(0, 0), (depth, 0), (depth, vback + fall), (0, vback)], full=full)
    for x, sx in ((x0, -1), (x1, 1)):
        corner(m, R["trim"], x, zb, sx, -1, VB + vback)
    ov = 0.15
    ye = yw - (depth + ov) * math.tan(pl)
    rf.slope((x1 + ov, ye, zb - ov), (x0 - ov, ye, zb - ov), pl, (depth + ov) / math.cos(pl), far=key)
    eave(m, R["trim"], (x1 + ov, zb - ov), (x0 - ov, zb - ov), ov, ye, d=0.12)
    m.quad(R["zinc"], (x0 - ov, yw - 0.02, zw - 0.03), (x1 + ov, yw - 0.02, zw - 0.03), (x1 + ov, yw + 0.1, zw - 0.03), (x0 - ov, yw + 0.1, zw - 0.03), (0, 0, -1))
    return ye


def villa0(R, mid=False):
    """The bay villa."""
    m = new_mesh(700)
    full, K, tr, sp = not mid, vkit("A"), R["trim"], VSPEC["A"]
    H, pit = sp["H"], P(30)
    yt, tn, cs = VB + H, math.tan(pit), math.cos(pit)
    X0, X1, Z0, Z1, XB, ZB = -4.4, 3.6, -3.2, 1.6, -1.1, 3.4
    xc, wb = (X0 + XB) / 2, (XB - X0) / 2
    vwall(m, R, K, (X0, ZB), (1, 0, 0), (0, 0, 1), 2 * wb, outline=[(0, 0), (2 * wb, 0), (2 * wb, H), (wb, H + wb * tn), (0, H)], full=full)
    vwall(m, R, K, (XB, ZB), (0, 0, -1), (1, 0, 0), ZB - Z1, top=H, full=full, far=None)
    vwall(m, R, K, (XB, Z1), (1, 0, 0), (0, 0, 1), X1 - XB, [("door", ("c", 1.1), 0), ("sash", ("c", 3.4), 0.45)], top=H, full=full, sk=False)
    vwall(m, R, K, (X1, Z1), (0, 0, -1), (1, 0, 0), Z1 - Z0, [("sash", ("c", 1.3), 0.45), ("sash", ("c", 3.5), 0.45)], top=H, full=full)
    vwall(m, R, K, (X1, Z0), (-1, 0, 0), (0, 0, -1), X1 - X0, [("sash", ("c", 6.9), 0.45)], top=H, full=full)
    vwall(m, R, K, (X0, Z0), (0, 0, 1), (-1, 0, 0), ZB - Z0, [("sash", ("c", 1.5), 0.45), ("sash", ("c", 5.0), 0.45)], top=H, full=full)
    for x, z, sx, sz in ((X0, ZB, -1, 1), (XB, ZB, 1, 1), (X1, Z1, 1, 1), (X1, Z0, 1, -1), (X0, Z0, -1, -1)):
        corner(m, tr, x, z, sx, sz, yt)
    # The roof: hipped over the house, a gable over the front room dying into it.
    ov = 0.4
    yb = yt + 0.04 - ov * tn
    rf = Roof(m, R["roofA"], R["zinc"], under=tr, lo=-0.012, t0=0.014)
    cpr = R["capA"]
    hip_roof(rf, X0 - ov, X1 + ov, Z0 - ov, Z1 + ov, yb, pit, cpr, nocap=("fl",))
    hb, zv, ze = wb + ov, ZB + 0.3, Z1 + ov
    rf.slope((xc + hb, yb, zv), (xc + hb, yb, ze), pit, hb / cs, 0, hb)
    rf.slope((xc - hb, yb, ze), (xc - hb, yb, zv), pit, hb / cs, hb, 0)
    yrb = yb + hb * tn + 0.014 / cs
    cap(m, cpr, (xc, yrb, zv + 0.02), (xc, yrb, ze - hb), 0.11, 0.05, tn)
    for g in (1, -1):  # the barge boards, a finial where they meet, the fretted screen under them
        a, b = V(xc + g * hb, yb, zv), V(xc, yb + hb * tn, zv)
        m.quad(tr, a - UP * 0.2, b - UP * 0.2, b + UP * 0.02, a + UP * 0.02, (0, 0, 1))
        m.quad(tr, a - UP * 0.2 - V(0, 0, 0.035), b - UP * 0.2 - V(0, 0, 0.035), b + UP * 0.02 - V(0, 0, 0.035), a + UP * 0.02 - V(0, 0, 0.035), (0, 0, -1))
        m.quad(tr, a - UP * 0.2 - V(0, 0, 0.035), b - UP * 0.2 - V(0, 0, 0.035), b - UP * 0.2, a - UP * 0.2, (0, -1, 0))
    for g in (1, -1):  # the eaves' boxing closed at the verge
        xe_, xw_ = xc + g * hb, xc + g * wb
        ct_flat(m, tr, [V(xe_, yb - 0.16, zv - 0.04), V(xw_, yb - 0.16, zv - 0.04), V(xw_, yb + ov * tn, zv - 0.04), V(xe_, yb, zv - 0.04)], (0, 0, 1))
    m.beam(tr, (xc, yrb - 0.45, zv - 0.02), (xc, yrb + 0.28, zv - 0.02), 0.07, 0.07, up=(0, 0, 1), caps=(True, True))
    if full:
        g = R["gfret"]
        card(m, g, (xc - 0.75, yb + hb * tn - 0.2 - 0.8, zv - 0.06), (1.5, 0, 0), (0, 0.8, 0))
        m.box(tr, (X0 + 0.1, yt - 0.02, ZB), (XB - 0.1, yt + 0.1, ZB + 0.035), "x", skip="-z")  # the belt board across the gable
    eave(m, tr, (X1 + ov, ze), (X1 + ov, Z0 - ov), ov, yb)
    eave(m, tr, (X1 + ov, Z0 - ov), (X0 - ov, Z0 - ov), ov, yb)
    eave(m, tr, (X0 - ov, Z0 - ov), (X0 - ov, zv - 0.04), ov, yb)
    eave(m, tr, (XB + ov, ze), (X1 + ov, ze), ov, yb)
    eave(m, tr, (XB + ov, zv - 0.04), (XB + ov, ze), ov, yb)
    if full:
        eave_brackets(m, tr, (X0, Z0), (X0, ZB), yb - 0.16, 6)
        eave_brackets(m, tr, (X1, Z1), (X1, Z0), yb - 0.16, 4)
        eave_brackets(m, tr, (X1, Z0), (X0, Z0), yb - 0.16, 7)
        eave_brackets(m, tr, (XB, ZB), (XB, Z1 + 0.2), yb - 0.16, 2)
    # The bay window: three sashes under their own little roof.
    bz, bh, ytb = ZB + 0.5, 0.65, VB + 2.85
    pts = [(xc - bh - 0.5, ZB), (xc - bh, bz), (xc + bh, bz), (xc + bh + 0.5, ZB)]
    for (a, b), key in zip(zip(pts, pts[1:]), ("nsash", "sash", "nsash")):
        d = V(b[0] - a[0], 0, b[1] - a[1])
        ln = np.linalg.norm(d)
        vwall(m, R, K, a, d, np.cross(d, UP), ln, [(key, ("c", ln / 2), 0.45)], top=2.85, full=full, far="wall" if key == "sash" else None)
    for x in (xc - bh, xc + bh):
        m.beam(tr, (x, VB, bz), (x, ytb, bz), 0.1, 0.1, up=(0.38 * (1 if x > xc else -1), 0, 0.92), caps=(False, False))
    ro = [(xc - bh - 0.62, ZB), (xc - bh - 0.06, bz + 0.14), (xc + bh + 0.06, bz + 0.14), (xc + bh + 0.62, ZB)]
    for (a, b), (c, d) in zip(zip(ro, ro[1:]), zip(pts, pts[1:])):
        e = 0.1 if a[1] == b[1] else 0.0
        ct_flat(m, R["roofA"], [V(a[0], ytb, a[1]), V(b[0], ytb, b[1]), V(d[0] - e, ytb + 0.42, ZB), V(c[0] + e, ytb + 0.42, ZB)], (a[1] - b[1], 1.5, b[0] - a[0]) if a[1] != b[1] else (0, 1.5, 1))
        m.quad(tr, V(a[0], ytb - 0.1, a[1]), V(b[0], ytb - 0.1, b[1]), V(b[0], ytb + 0.005, b[1]), V(a[0], ytb + 0.005, a[1]), (a[1] - b[1], 0, b[0] - a[0]) if a[1] != b[1] else (0, 0, 1))
        m.quad(tr, V(c[0], ytb - 0.1, c[1]), V(d[0], ytb - 0.1, d[1]), V(b[0], ytb - 0.1, b[1]), V(a[0], ytb - 0.1, a[1]), (0, -1, 0))
    # The veranda, returning round the corner.
    vd, ye, yw = 1.6, 2.85, 3.3
    pv = math.atan((yw - ye) / vd)
    xe, zf, zs = X1 + vd, Z1 + vd, -1.0
    rf.slope((XB, ye, zf), (xe, ye, zf), pv, vd / math.cos(pv), 0, -vd, far="roofv")
    rf.slope((xe, ye, zf), (xe, ye, zs), pv, vd / math.cos(pv), -vd, 0, far="roofv")
    cap(m, cpr, (xe, ye + 0.014, zf), (X1, yw + 0.014, Z1), 0.1, 0.045, math.tan(pv) / math.sqrt(2), ends=False)
    m.quad(R["zinc"], (XB, yw - 0.02, Z1 + 0.03), (X1 + 0.03, yw - 0.02, Z1 + 0.03), (X1 + 0.03, yw + 0.1, Z1 + 0.03), (XB, yw + 0.1, Z1 + 0.03), (0, 0, 1))
    m.quad(R["zinc"], (X1 + 0.03, yw - 0.02, Z1 + 0.03), (X1 + 0.03, yw - 0.02, zs), (X1 + 0.03, yw + 0.1, zs), (X1 + 0.03, yw + 0.1, Z1 + 0.03), (1, 0, 0))
    eave(m, tr, (XB, zf), (xe, zf), 0.24, ye, d=0.1)
    eave(m, tr, (xe, zf), (xe, zs), 0.24, ye, d=0.1, ends="r")
    m.poly([V(X1, ye, zs), V(xe, ye, zs), V(X1, yw, zs)], [tr.uv(0, 0), tr.uv(vd, 0), tr.uv(0, 0.4)], (0, 0, -1))  # the roof's end, boarded
    px, pz, y1 = xe - 0.3, zf - 0.3, ye - 0.1
    yd = VB - 0.03
    m.box(tr, (XB, y1, pz - 0.05), (px + 0.05, ye + 0.07, pz + 0.05), "x", skip="-x")
    m.box(tr, (px - 0.05, y1, zs), (px + 0.05, ye + 0.07, pz - 0.05), "z", skip="+z")
    fx = [XB + 0.07, 1.0, 3.0, px]
    sz = [pz, 0.95, zs + 0.06]
    for x in fx:
        post(m, R, x, pz, yd, y1, full)
    for z in sz[1:]:
        post(m, R, px, z, yd, y1, full)
    veranda_run(m, R, (XB, pz), (px, pz), y1, [x - XB for x in fx], full)
    veranda_run(m, R, (px, pz), (px, zs), y1, [pz - z for z in sz], full)
    dk = R["deck"]
    m.box(dk, (XB, yd - 0.07, Z1), (xe - 0.2, yd, zf - 0.2), "z", skip="-z-y")
    m.box(dk, (X1, yd - 0.07, zs), (xe - 0.2, yd, Z1), "x", skip="-x-y+z")
    for o, ud, nd, ln in (((XB, 0, zf - 0.2), (1, 0, 0), (0, 0, 1), xe - 0.2 - XB), ((xe - 0.2, 0, zf - 0.2), (0, 0, -1), (1, 0, 0), zf - 0.2 - zs), ((xe - 0.2, 0, zs), (-1, 0, 0), (0, 0, -1), vd - 0.2)):
        skirt(m, R["skirt"], o, ud, nd, ln, yd - 0.07, back=0.03)
    steps(m, R["step"], -0.75, 0.75, zf - 0.2, yd, 2)
    # The chimney, the lean-to scullery at the back with the tank beside it.
    zr = (Z0 + Z1) / 2
    stack(m, R, 0.3, zr - 0.75, 0.3, yb + (zr - 1.1 - Z0 + ov) * tn - 0.2, yb + (zr - Z0 + ov) * tn + 1.0, full, yf=yb + (zr - 0.45 - Z0 + ov) * tn + 0.16)
    lean_to(m, R, K, rf, -2.0, 2.0, Z0, 1.3, yb - 0.3, 2.2, full, [("bdoor", ("c", 1.0), 0), ("small", ("c", 2.9), 1.05)])
    steps(m, R["step"], 0.45, 1.55, Z0 - 1.3, VB - 0.02, 2, out=-1)
    tank(m, R, 2.95, Z0 - 0.85, full)
    R = dict(R, iron=R["zinc"])
    for a, b, o in (((X1 + ov + 0.06, yb - 0.03, ze), (X1 + ov + 0.06, yb - 0.06, Z0 - ov), (1, 0, 0)), ((X1 + ov, yb - 0.06, Z0 - ov - 0.06), (X0 - ov, yb - 0.03, Z0 - ov - 0.06), (0, 0, -1)),
                    ((XB, ye - 0.03, zf + 0.06), (xe, ye - 0.06, zf + 0.06), (0, 0, 1))):
        ct_gutter(m, R, a, b, o, r=0.055, n=5 if full else 3, brackets=5 if full else 0)
    if full:
        zc, xg = Z0 - ov - 0.06, 2.95
        ct_pipe(m, R["zinc"], [(xg, yb - 0.1, zc), (xg, yb - 0.3, zc), (xg, 3.2, Z0 - 0.5), (xg, 3.0, Z0 - 0.5)], 0.035, 6)
        xq, zq = xe - 0.2, zf + 0.06
        ct_pipe(m, R["zinc"], [(xq, ye - 0.1, zq), (xq, ye - 0.25, zq), (px + 0.09, ye - 0.45, pz + 0.09), (px + 0.09, 0.1, pz + 0.09)], 0.032, 6)
        weeds(m, R["weeds"], [((X0, ZB + 0.03), (xc - bh - 0.5, ZB + 0.03)), ((X0 - 0.03, Z0), (X0 - 0.03, ZB)), ((X1 + 0.03, zs), (X1 + 0.03, Z0)), ((X1, Z0 - 0.03), (2.0, Z0 - 0.03)), ((-2.0, Z0 - 0.03), (X0, Z0 - 0.03)),
                              ((0.8, zf - 0.16), (xe - 0.2, zf - 0.16))])
    return m


def villa1(R, mid=False):
    """The cottage villa: a hipped roof, a straight veranda across the front."""
    m = new_mesh(730)
    full, K, tr, sp = not mid, vkit("B"), R["trim"], VSPEC["B"]
    H, pit = 2.85, P(32)
    yt, tn = VB + H, math.tan(pit)
    X0, X1, Z0, Z1 = -4.0, 4.0, -3.0, 1.4
    vwall(m, R, K, (X0, Z1), (1, 0, 0), (0, 0, 1), 8.0, [("door", ("c", 4.0), 0), ("sash", ("c", 1.65), 0.3), ("sash", ("c", 6.35), 0.3)], top=H, full=full, sk=False)
    vwall(m, R, K, (X1, Z1), (0, 0, -1), (1, 0, 0), Z1 - Z0, [("sash", ("c", 2.2), 0.3)], top=H, full=full)
    vwall(m, R, K, (X1, Z0), (-1, 0, 0), (0, 0, -1), 8.0, top=H, full=full)
    vwall(m, R, K, (X0, Z0), (0, 0, 1), (-1, 0, 0), Z1 - Z0, [("sash", ("c", 2.2), 0.3)], top=H, full=full)
    for x, z, sx, sz in ((X0, Z1, -1, 1), (X1, Z1, 1, 1), (X1, Z0, 1, -1), (X0, Z0, -1, -1)):
        corner(m, tr, x, z, sx, sz, yt)
    ov = 0.4
    yb = yt + 0.04 - ov * tn
    rf = Roof(m, R["roofB"], R["zinc"], under=tr, lo=-0.012, t0=0.014)
    cpr = R["capB"]
    hip_roof(rf, X0 - ov, X1 + ov, Z0 - ov, Z1 + ov, yb, pit, cpr)
    for a, b in (((X0 - ov, Z1 + ov), (X1 + ov, Z1 + ov)), ((X1 + ov, Z1 + ov), (X1 + ov, Z0 - ov)), ((X1 + ov, Z0 - ov), (X0 - ov, Z0 - ov)), ((X0 - ov, Z0 - ov), (X0 - ov, Z1 + ov))):
        eave(m, tr, a, b, ov, yb)
    if full:  # sun hoods over the side windows
        hood(m, R, "roofB", (X1, VB, Z1), (0, 0, -1), (1, 0, 0), 2.2 - 0.475, 2.2 + 0.475, 0.3 + 2.27 + CW + 0.05)
        hood(m, R, "roofB", (X0, VB, Z0), (0, 0, 1), (-1, 0, 0), 2.2 - 0.475, 2.2 + 0.475, 0.3 + 2.27 + CW + 0.05)
    # The veranda.
    vd, ye, yw = 1.7, 2.6, 2.94
    pv = math.atan((yw - ye) / vd)
    zf = Z1 + vd
    Pv = rf.slope((X0 - 0.12, ye, zf), (X1 + 0.12, ye, zf), pv, vd / math.cos(pv), far="roofv")
    m.quad(R["zinc"], (X0 - 0.12, yw - 0.02, Z1 + 0.03), (X1 + 0.12, yw - 0.02, Z1 + 0.03), (X1 + 0.12, yw + 0.1, Z1 + 0.03), (X0 - 0.12, yw + 0.1, Z1 + 0.03), (0, 0, 1))
    eave(m, tr, (X0 - 0.12, zf), (X1 + 0.12, zf), 0.24, ye, d=0.1)
    for u, g in ((0, -1), (8.24, 1)):  # its ends: a barge board on the rafter
        a, b = Pv(u, 0), Pv(u, vd / math.cos(pv))
        m.quad(tr, a - UP * 0.12, b - UP * 0.12, b + UP * 0.03, a + UP * 0.03, (g, 0, 0))
        m.quad(tr, a - UP * 0.12 - V(g * 0.03, 0, 0), b - UP * 0.12 - V(g * 0.03, 0, 0), b + UP * 0.03 - V(g * 0.03, 0, 0), a + UP * 0.03 - V(g * 0.03, 0, 0), (-g, 0, 0))
    pz, y1, yd = zf - 0.3, ye - 0.1, VB - 0.03
    m.box(tr, (X0 - 0.05, y1, pz - 0.05), (X1 + 0.05, ye + 0.07, pz + 0.05), "x")
    fx = [X0 + 0.06, -1.3, 1.3, X1 - 0.06]
    for x in fx:
        post(m, R, x, pz, yd, y1, full)
    veranda_run(m, R, (X0, pz), (X1, pz), y1, [x - X0 for x in fx], full)
    m.box(R["deck"], (X0, yd - 0.07, Z1), (X1, yd, zf - 0.2), "z", skip="-z-y")
    for o, ud, nd, ln in (((X0, 0, zf - 0.2), (1, 0, 0), (0, 0, 1), 8.0), ((X1, 0, zf - 0.2), (0, 0, -1), (1, 0, 0), vd - 0.2), ((X0, 0, Z1), (0, 0, 1), (-1, 0, 0), vd - 0.2)):
        skirt(m, R["skirt"], o, ud, nd, ln, yd - 0.07, back=0.03)
    steps(m, R["step"], -0.75, 0.75, zf - 0.2, yd, 2)
    zr = (Z0 + Z1) / 2
    stack(m, R, -1.6, zr, 0.3, yb + 2.0 * tn, yb + (zr - Z0 + ov) * tn + 0.95, full, pots=1, yf=yb + (zr - Z0 + ov) * tn + 0.16)
    # The lean-to along the back (kitchen and washhouse), the tank at its end.
    lean_to(m, R, K, rf, X0, 2.1, Z0, 1.4, yb - 0.3, 2.0, full, [("bdoor", ("c", 1.2), 0), ("small", ("c", 3.1), 0.9), ("small", ("c", 5.0), 0.9)])
    steps(m, R["step"], 0.35, 1.45, Z0 - 1.4, VB - 0.02, 2, out=-1)
    tank(m, R, 3.1, Z0 - 0.85, full)
    R = dict(R, iron=R["zinc"])
    for a, b, o in (((X1 + ov, yb - 0.06, Z0 - ov - 0.06), (X0 - ov, yb - 0.03, Z0 - ov - 0.06), (0, 0, -1)), ((X0 - 0.12, ye - 0.03, zf + 0.06), (X1 + 0.12, ye - 0.06, zf + 0.06), (0, 0, 1))):
        ct_gutter(m, R, a, b, o, r=0.055, n=5 if full else 3, brackets=5 if full else 0)
    if full:
        zc, xg = Z0 - ov - 0.06, 3.1
        ct_pipe(m, R["zinc"], [(xg, yb - 0.1, zc), (xg, yb - 0.3, zc), (xg, 3.05, Z0 - 0.5), (xg, 2.95, Z0 - 0.5)], 0.035, 6)
        xq, zq = X1 - 0.05, zf + 0.06
        ct_pipe(m, R["zinc"], [(xq, ye - 0.1, zq), (xq, ye - 0.25, zq), (xq + 0.05, ye - 0.45, pz + 0.1), (xq + 0.05, 0.1, pz + 0.1)], 0.032, 6)
        weeds(m, R["weeds"], [((X0 - 0.03, Z0 - 1.4), (X0 - 0.03, Z1)), ((X1 + 0.03, Z1), (X1 + 0.03, Z0)), ((X1, Z0 - 0.03), (2.1, Z0 - 0.03)), ((X0, zf - 0.16), (-0.8, zf - 0.16)), ((0.8, zf - 0.16), (X1, zf - 0.16))])
    return m


def villa2(R, mid=False):
    """The bungalow."""
    m = new_mesh(760)
    full, K, tr, sp = not mid, vkit("C"), R["trim"], VSPEC["C"]
    H, pit = sp["H"], P(22)
    yt, tn, cs = VB + H, math.tan(pit), math.cos(pit)
    X0, X1, Z0, Z1, XW, ZW, ZP = -4.3, 4.3, -3.4, 1.2, 0.6, 2.8, 2.7
    zr, hd, hw = (Z0 + Z1) / 2, (Z1 - Z0) / 2, (X1 - XW) / 2
    ov, vg = 0.5, 0.45
    gm, gw = hd * tn, hw * tn
    vwall(m, R, K, (X1, Z0), (-1, 0, 0), (0, 0, -1), X1 - X0, [("bdoor", ("c", 2.0), 0), ("small", ("c", 3.6), 1.05), ("case2", ("c", 6.5), 0.75)], top=H, full=full)
    vwall(m, R, K, (X0, Z0), (0, 0, 1), (-1, 0, 0), 2 * hd, [("case2", ("c", hd), 0.75)], outline=[(0, 0), (2 * hd, 0), (2 * hd, H), (hd, H + gm), (0, H)], full=full)
    lr = ZW - Z0
    vwall(m, R, K, (X1, ZW), (0, 0, -1), (1, 0, 0), lr, [("case2", ("c", lr - hd), 0.75), ("small", ("c", 0.8), 1.05)], outline=[(0, 0), (lr, 0), (lr, H), (lr - hd, H + gm), (lr - 2 * hd, H), (0, H)], full=full)
    vwall(m, R, K, (X0, Z1), (1, 0, 0), (0, 0, 1), XW - X0, [("door", ("c", 4.0), 0), ("case2", ("c", 1.75), 0.75)], top=H, full=full, sk=False)
    vwall(m, R, K, (XW, Z1), (0, 0, 1), (-1, 0, 0), ZW - Z1, top=H, full=full, far=None, sk=False)
    vwall(m, R, K, (XW, ZW), (1, 0, 0), (0, 0, 1), 2 * hw, [("case3", ("c", hw), 0.75)], outline=[(0, 0), (2 * hw, 0), (2 * hw, H), (hw, H + gw), (0, H)], full=full)
    for x, z, sx, sz in ((X0, Z1, -1, 1), (XW, ZW, -1, 1), (X1, ZW, 1, 1), (X1, Z0, 1, -1), (X0, Z0, -1, -1)):
        corner(m, tr, x, z, sx, sz, yt)
    if full:  # the belt boards under the shingles
        m.box(tr, (X0 - 0.035, yt - 0.02, Z0 + 0.1), (X0, yt + 0.1, Z1 - 0.1), "z", skip="+x")
        m.box(tr, (X1, yt - 0.02, Z0 + 0.1), (X1 + 0.035, yt + 0.1, Z1 - 0.1), "z", skip="-x")
        m.box(tr, (XW + 0.1, yt - 0.02, ZW), (X1 - 0.1, yt + 0.1, ZW + 0.035), "x", skip="-z")
        for x, z, ud, nd, vv in (((XW + X1) / 2 - 0.25, ZW, (1, 0, 0), (0, 0, 1), gw), (X0, zr - 0.25, (0, 0, 1), (-1, 0, 0), gm), (X1, zr + 0.25, (0, 0, -1), (1, 0, 0), gm)):  # a louvred vent in each gable
            w = Wall(m, tr, (x, yt + vv - 0.62, z), ud, nd)
            wbox(m, tr, w, 0, 0, 0.5, 0.3, 0.03)
            for k in range(4):
                m.quad(R["trough"], w.P(0.05, 0.04 + 0.06 * k, 0.032), w.P(0.45, 0.04 + 0.06 * k, 0.032), w.P(0.45, 0.07 + 0.06 * k, 0.032), w.P(0.05, 0.07 + 0.06 * k, 0.032), w.nd)
    # The roof: one low gable over the house, running on down over the porch; the front room under its own.
    ybm = yt + 0.04 - ov * tn
    yr = ybm + (hd + ov) * tn
    ze = ZP + ov
    ybf = yr - (ze - zr) * tn
    hwo = hw + vg
    xcw = (XW + X1) / 2
    ybw = yt + 0.04 - vg * tn
    zc = zr + (yr - ybw) / tn  # where the front room's eaves meet the main slope
    zv = ZW + vg
    rf = Roof(m, R["roofC"], R["zinc"], under=tr, lo=-0.012, t0=0.014)
    cpr = R["capC"]
    Sb, Sf, ln = (hd + ov) / cs, (ze - zr) / cs, X1 - X0 + 2 * vg
    Pb = rf.slope((X1 + vg, ybm, Z0 - ov), (X0 - vg, ybm, Z0 - ov), pit, Sb)
    u1, s1 = xcw - hwo - (X0 - vg), (ze - zc) / cs
    Pf = rf.slope((X0 - vg, ybf, ze), (X1 + vg, ybf, ze), pit, Sf, polys=[[(0, 0), (u1, 0), (u1, Sf), (0, Sf)], [(u1, s1), (ln, s1), (ln, Sf), (u1, Sf)]])
    cap(m, cpr, (X0 - vg, yr + 0.016, zr), (X1 + vg, yr + 0.016, zr), 0.11, 0.05, tn)
    Pr = rf.slope((xcw + hwo, ybw, zv), (xcw + hwo, ybw, zc), pit, hwo / cs, 0, hwo)
    Pl = rf.slope((xcw - hwo, ybw, zc), (xcw - hwo, ybw, zv), pit, hwo / cs, hwo, 0)
    yrw = ybw + hwo * tn + 0.016
    cap(m, cpr, (xcw, yrw, zv), (xcw, yrw, zc - hwo), 0.11, 0.05, tn)
    # barge boards on every verge, the rafters' feet showing under the eaves, a strut under each verge
    for a, b, o in ((Pb(0, 0), Pb(0, Sb), (1, 0, 0)), (Pb(ln, 0), Pb(ln, Sb), (-1, 0, 0)), (Pf(0, 0), Pf(0, Sf), (-1, 0, 0)), (Pf(ln, s1), Pf(ln, Sf), (1, 0, 0)),
                    (Pr(0, 0), Pr(0, hwo / cs), (0, 0, 1)), (Pl(zv - zc, 0), Pl(zv - zc, hwo / cs), (0, 0, 1))):
        o = V(*o)
        m.quad(tr, a - UP * 0.2, b - UP * 0.2, b + UP * 0.03, a + UP * 0.03, o)
        m.quad(tr, a - UP * 0.2 - o * 0.035, b - UP * 0.2 - o * 0.035, b + UP * 0.03 - o * 0.035, a + UP * 0.03 - o * 0.035, -o)
        m.quad(tr, a - UP * 0.2 - o * 0.035, b - UP * 0.2 - o * 0.035, b - UP * 0.2, a - UP * 0.2, (0, -1, 0))
    if full:
        for Pq, n, u0, du in ((Pb, 16, 0.3, (ln - 0.6) / 15), (Pf, 9, 0.3, (u1 - 0.5) / 8), (Pr, 3, 0.35, 0.6), (Pl, 3, 0.05, 0.6)):
            for i in range(n):
                m.beam(tr, Pq(u0 + du * i, 0.0, -0.075), Pq(u0 + du * i, 0.62, -0.075), 0.05, 0.11, up=(0, 1, 0), caps=(True, False))
        for x, g in ((X0, -1), (X1, 1)):
            for z in (zr, Z0 + 0.25, Z1 - 0.25):
                y = ybm + (hd + ov - abs(z - zr)) * tn - 0.2
                m.beam(tr, (x + g * 0.03, y - 0.42, z), (x + g * (vg - 0.03), y - 0.05, z), 0.07, 0.07, up=(0, 0, 1), caps=(False, False))
                m.beam(tr, (x + g * 0.03, y - 0.03, z), (x + g * (vg - 0.03), y - 0.03, z), 0.07, 0.09, caps=(False, True))
        y = ybw + hwo * tn - 0.2
        m.beam(tr, (xcw, y - 0.42, ZW + 0.03), (xcw, y - 0.05, zv - 0.03), 0.07, 0.07, up=(1, 0, 0), caps=(False, False))
        m.beam(tr, (xcw, y - 0.03, ZW + 0.03), (xcw, y - 0.03, zv - 0.03), 0.07, 0.09, caps=(False, True))
    # The porch under the main roof: boarded piers carrying paired posts, a boarded balustrade between them.
    yd, zb = VB - 0.03, ZP - 0.25
    ybeam = ybf + (ze - zb) * tn
    pl = R["plainC"]
    m.box(tr, (X0, ybeam - 0.2, zb - 0.06), (XW, ybeam - 0.02, zb + 0.06), "x", skip="-x+x")
    m.box(tr, (X0 - 0.0, ybeam - 0.2, Z1), (X0 + 0.12, ybeam - 0.02, zb - 0.06), "z", skip="-z+z")
    piers = (X0 + 0.24, -1.4)
    for x in piers:
        m.box(pl, (x - 0.24, -FOOT, zb - 0.24), (x + 0.24, 1.45, zb + 0.24), None, skip="-y+y", rnd=False)
        m.box(tr, (x - 0.29, 1.45, zb - 0.29), (x + 0.29, 1.52, zb + 0.29), "x")
        for dx in (-0.12, 0.12) if full else (0.0,):
            m.beam(tr, (x + dx, 1.52, zb), (x + dx, ybeam - 0.2, zb), 0.1 if full else 0.3, 0.1, up=(0, 0, 1), caps=(False, False))
    m.box(pl, (piers[0] + 0.24, -FOOT, zb - 0.06), (piers[1] - 0.24, 1.3, zb + 0.06), None, end=tr, skip="-y-x+x", rnd=False)
    m.box(pl, (X0, -FOOT, Z1), (X0 + 0.12, 1.3, zb - 0.24), None, end=tr, skip="-y-z+z", rnd=False)
    w = Wall(m, R["shingle"], (X0, ybeam - 0.02, Z1), (0, 0, 1), (-1, 0, 0))  # the gable's shingles carried on over the porch's end
    yq = ybf + (ze - Z1) * tn
    w.face([(0, 0, 0), (zb - Z1, 0, 0), (0, yq - ybeam + 0.02, 0)])
    m.far.append(("wall", [V(X0, ybeam, Z1), V(X0, ybeam, zb), V(X0, yq, Z1)], V(-1, 0, 0)))
    m.box(R["deck"], (X0 + 0.12, yd - 0.07, Z1), (XW, yd, ZP), "z", skip="-z-y-x+x")
    skirt(m, R["skirt"], (piers[1] + 0.24, 0, ZP), (1, 0, 0), (0, 0, 1), XW - piers[1] - 0.24, yd - 0.07, back=0.03)
    steps(m, R["step"], -1.0, 0.45, ZP, yd, 2)
    # Fascias and gutters, the chimney, the tank.
    for a, b, y in (((X0 - vg, ze), (xcw - hwo, ze), ybf), ((X1 + vg, Z0 - ov), (X0 - vg, Z0 - ov), ybm)):
        aa, bb_ = V(a[0], y, a[1]), V(b[0], y, b[1])
        m.quad(tr, aa - UP * 0.13, bb_ - UP * 0.13, bb_ + UP * 0.012, aa + UP * 0.012, (0, 0, 1 if a[1] > 0 else -1))
    R = dict(R, iron=R["zinc"])
    for a, b, o in (((X1 + vg, ybm - 0.06, Z0 - ov - 0.06), (X0 - vg, ybm - 0.03, Z0 - ov - 0.06), (0, 0, -1)), ((X0 - vg, ybf - 0.03, ze + 0.06), (xcw - hwo, ybf - 0.06, ze + 0.06), (0, 0, 1))):
        ct_gutter(m, R, a, b, o, r=0.055, n=5 if full else 3, brackets=5 if full else 0)
    stack(m, R, -2.2, zr - 0.9, 0.32, yr - 1.4 * tn - 0.3, yr + 0.85, full, pots=1, yf=yr - 0.58 * tn + 0.16)
    tank(m, R, 3.3, Z0 - 0.85, full)
    steps(m, R["step"], X1 - 2.0 - 0.55, X1 - 2.0 + 0.55, Z0, VB - 0.02, 2, out=-1)
    if full:
        zg, xg = Z0 - ov - 0.06, 3.3
        ct_pipe(m, R["zinc"], [(xg, ybm - 0.1, zg), (xg, ybm - 0.3, zg), (xg, 3.0, Z0 - 0.5), (xg, 2.95, Z0 - 0.5)], 0.035, 6)
        xq = piers[0] - 0.3
        ct_pipe(m, R["zinc"], [(xq, ybf - 0.1, ze + 0.06), (xq, ybf - 0.3, ze + 0.06), (xq, ybf - 0.6, zb + 0.3), (xq, 0.1, zb + 0.3)], 0.032, 6)
        weeds(m, R["weeds"], [((X0 - 0.03, Z0), (X0 - 0.03, Z1)), ((X1 + 0.03, ZW), (X1 + 0.03, Z0)), ((XW, ZW + 0.03), (X1, ZW + 0.03)), ((X1, Z0 - 0.03), (X1 - 1.4, Z0 - 0.03)), ((0.6, Z0 - 0.03), (X0, Z0 - 0.03)),
                              ((piers[0] - 0.2, zb + 0.27), (piers[1] + 0.2, zb + 0.27))])
    return m


# ----------------------------------------------------------------------------------------------
# the dune houses (Schoorl, Noord-Holland)
# ----------------------------------------------------------------------------------------------
DG = 0.22  # a brick and its joint: every wall's length, every patch's place and width is so many of these
DPPM = 128
DBRICK = [rgb(122, 60, 46), rgb(104, 50, 42), rgb(136, 70, 50), rgb(90, 48, 44), rgb(126, 74, 58), rgb(112, 58, 48), rgb(96, 56, 54)]
DMORTAR = rgb(158, 152, 140)
DGREEN = rgb(36, 72, 52)
DWHITE = rgb(240, 238, 228)
HARD = rgb(118, 124, 128)  # Belgian blue limestone: sills, steps
DPATCH = {
    "win": dict(w=1.32, h=2.25, opens=[("win", 0.21, 0.25, 1.11, 1.85)]),
    "door": dict(w=1.32, h=2.75, opens=[("door", 0.22, 0.04, 1.10, 2.40)]),
    "small": dict(w=0.88, h=1.0, opens=[("small", 0.19, 0.2, 0.69, 0.78)]),
    "sdoor": dict(w=0.88, h=2.0, opens=[("sdoor", 0.09, 0.03, 0.79, 1.85)]),
    "barn": dict(w=2.64, h=3.0, opens=[("barn", 0.22, 0.0, 2.42, 2.78)]),
}
DPATCH["wing"] = dict(DPATCH["win"], reg="win")  # the same window with green shutters, with white ones
DPATCH["winw"] = dict(DPATCH["win"], reg="win")


def dn_brick(L, vb=0.0, plinth=True, soot=0.0):
    brick(L, DBRICK, DMORTAR, vb)
    yg = L.Y + vb
    L.col = L.col * (1 + 0.05 * L.noise(1.6) + 0.04 * streaks(L, 0.06, 1.6))[..., None]
    L.tint(smoothstep(0.7, 1.7, L.noise(0.35, beta=1.6) + 0.3 * L.noise(0.04, beta=1.0)), rgb(196, 188, 172), 0.22)  # salts
    L.tint(smoothstep(0.9, 1.8, L.noise(0.9) + 0.4 * streaks(L, 0.08, 1.2)), rgb(52, 40, 38), 0.3)
    if plinth:  # a cement plinth, tarred; the damp and the green above it
        pm = smoothstep(0.34, 0.325, yg)
        L.put(pm, mix(rgb(50, 50, 52), rgb(82, 82, 84), np.clip(0.5 + 0.4 * L.noise(0.3), 0, 1)), 0.012, 0.8, 1.0)
        L.shade(smoothstep(0.02, 0.0, np.abs(yg - 0.345)), 0.35)
        L.tint(smoothstep(0.95, 0.3, yg + 0.25 * L.noise(0.5)) * (1 - pm), rgb(70, 56, 50), 0.35)
        L.tint(smoothstep(0.8, 0.1, yg) * smoothstep(0.1, 1.1, L.noise(0.6)), rgb(84, 104, 58), 0.4)
        L.tint(smoothstep(0.3, 0.0, yg + 0.1 * L.noise(0.3)), rgb(150, 138, 108), 0.5)  # sand splashed up
    if soot:
        L.tint(smoothstep(soot - 0.6, soot, L.Y + 0.15 * L.noise(0.3)), rgb(36, 32, 30), 0.55)


def rollaag(L, x0, y0, x1, y1):
    """A flat arch: bricks on end over an opening."""
    m = L.rect(x0, y0, x1, y1, 0.5)
    k = np.floor(L.X / 0.0625)
    fx = L.X / 0.0625 - k
    d = np.minimum(np.minimum(fx, 1 - fx) * 0.0625, np.minimum(L.Y - y0, y1 - L.Y))
    st = smoothstep(0.002, 0.009, d)
    col = palette(DBRICK, hsh(k, y0 * 7.0)) * (1 + 0.2 * (hsh(k, 2.0, y0) - 0.5))[..., None]
    L.put(m, mix(np.asarray(DMORTAR, np.float32), col * 0.96, st), 0.005 * st, 0.86)


def dn_window(L, kind, u0, v0, u1, v1, seed):
    if kind == "win":
        rollaag(L, u0 - 0.055, v1, u1 + 0.055, v1 + 0.22)
        run = L.rect(u0, v0 - 0.9, u1, v0 - 0.07, 4.0) * smoothstep(-0.2, 0.9, streaks(L, 0.05, 0.9)) * smoothstep(v0 - 0.9, v0 - 0.1, L.Y)
        L.tint(run, rgb(60, 52, 48), 0.3)
        L.put(L.rect(u0 - 0.045, v0 - 0.075, u1 + 0.045, v0, 0.6), np.asarray(HARD, np.float32) * (1 + 0.06 * L.noise(0.2))[..., None], 0.03, 0.7)
        window(L, u0, v0, u1, v1, DWHITE, 0.06, 2, 3, 0.028, curtain=rgb(244, 242, 236), sky=0.9, warm=0.45 if seed % 2 else 0.0)
        g = L.rect(u0 + 0.06, v0 + 0.06, u1 - 0.06, v0 + 0.52, 0.6)  # half curtains of lace, a geranium on the sill
        L.tint(g, np.asarray(rgb(244, 242, 236), np.float32) * (0.86 + 0.14 * np.sin(L.X * 90.0) * np.sin(L.Y * 70.0 + 1.0))[..., None], 0.72)
        L.shade(g * smoothstep(0.03, 0.0, np.abs(L.Y - v0 - 0.5)), 0.2)
        px = (u0 + u1) / 2 + 0.2
        L.put(L.discs([(px + a, v0 + 0.2 + b, r) for a, b, r in ((0, 0, 0.07), (-0.06, 0.03, 0.05), (0.06, 0.05, 0.05))]) * g, rgb(58, 100, 50), -0.006, 0.6)
        L.put(L.discs([(px - 0.04, v0 + 0.25, 0.02), (px + 0.05, v0 + 0.28, 0.02), (px + 0.01, v0 + 0.2, 0.018)]) * g, rgb(200, 44, 50), -0.005, 0.6)
    else:  # a small window: an iron stable light, or the attic's
        rollaag(L, u0 - 0.03, v1, u1 + 0.03, v1 + 0.11)
        L.put(L.rect(u0 - 0.03, v0 - 0.06, u1 + 0.03, v0, 0.6), np.asarray(HARD, np.float32), 0.025, 0.7)
        window(L, u0, v0, u1, v1, DWHITE, 0.045, 2, 2, 0.022, sky=0.8)


def dn_door(L, kind, u0, v0, u1, v1, seed):
    if kind == "barn":  # the barn's doors: two leaves of boards, green, in a white frame under a timber lintel
        L.put(L.rect(u0 - 0.1, v0 - 1, u1 + 0.1, v1 + 0.16, 0.6), np.asarray(DWHITE, np.float32) * (1 + 0.04 * L.noise(0.3))[..., None], 0.02, 0.6)
        xm = (u0 + u1) / 2
        for xa, xb in ((u0, xm - 0.012), (xm + 0.012, u1)):
            plank_door(L, xa, v0 - 0.02, xb, v1, np.asarray(DGREEN, np.float32) * 0.8, np.asarray(DGREEN, np.float32) * 1.25, 0.14, iron=False, seed=seed)
            for yy in (v0 + 0.35, v0 + 1.4, v1 - 0.3):
                L.put(L.rect(xa + 0.05, yy - 0.02, xb - 0.05, yy + 0.02, 0.6), rgb(22, 22, 22), 0.008, 0.5)
        L.tint(L.rect(u0, v0, u1, v0 + 0.5, 6.0) * smoothstep(-0.2, 1.0, L.noise(0.2, beta=1.5)), rgb(140, 132, 112), 0.5)
        return
    rollaag(L, u0 - 0.055, v1, u1 + 0.055, v1 + 0.22)
    L.put(L.rect(u0, v0 - 0.2, u1, v1, 0.6), DWHITE, 0.0, 0.6)
    if kind == "door":  # a panelled door, green; over it a fanlight with its tree of life
        panel_door(L, u0 + 0.06, v0, u1 - 0.06, 2.0, DGREEN, seed, glazed=False)
        ya, yb = 2.07, v1 - 0.05
        window(L, u0 + 0.06, ya, u1 - 0.06, yb, DWHITE, 0.02, 1, 1, 0.01, sky=0.7, warm=0.4)
        xm = (u0 + u1) / 2
        segs = [((xm, ya), (xm, yb))] + [((xm, ya + 0.02), (xm + g * dx, yb - 0.02 - 0.12 * dx)) for g in (-1, 1) for dx in (0.12, 0.26, 0.4)]
        L.put(L.lines(segs, 0.016, 0.3), DWHITE, 0.01, 0.6)
    else:  # the back door: boards, green
        plank_door(L, u0 + 0.05, v0, u1 - 0.05, v1 - 0.05, np.asarray(DGREEN, np.float32) * 0.8, np.asarray(DGREEN, np.float32) * 1.25, 0.12, iron=True, seed=seed)
    L.tint(L.rect(u0, v0, u1, v0 + 0.3, 5.0) * smoothstep(0.0, 1.2, L.noise(0.15, beta=1.5)), rgb(150, 138, 110), 0.4)


def shutter_paint(L, white):
    """A panelled shutter, hung open: green, or white with green panels."""
    f, p = (DWHITE, DGREEN) if white else (np.asarray(DGREEN, np.float32) * 1.05, np.asarray(DGREEN, np.float32) * 0.85)
    L.put(np.ones_like(L.hgt), np.asarray(f, np.float32) * (1 + 0.05 * L.noise(0.03, 0.5, 1.3) + 0.04 * L.noise(0.4))[..., None], 0.0, 0.5)
    for ya, yb in ((0.08, L.hm * 0.44), (L.hm * 0.44 + 0.08, L.hm - 0.08)):
        pm = L.rect(0.07, ya, L.wm - 0.07, yb, 0.6)
        L.put(pm, np.asarray(p, np.float32) * (1 + 0.05 * L.noise(0.2))[..., None], -0.008, 0.5)
        L.shade(pm * (1 - L.rect(0.085, ya - 1, L.wm + 1, yb - 0.015, 0.8)), 0.4)
    L.tint(smoothstep(0.8, 1.6, L.noise(0.1, 0.4, 1.3)), rgb(150, 150, 140), 0.3)
    for yy in (0.2, L.hm - 0.2):
        L.put(L.rect(0, yy - 0.016, 0.3, yy + 0.016, 0.6), rgb(20, 20, 20), 0.006, 0.5)


def reed(L, cw=0.5):
    """Reed thatch, the eave at the bottom: close and smooth, combed down the slope, grey-brown with weather."""
    st, bun, big = L.noise(0.012, 0.5, 1.0), L.noise(0.06, 1.3, 1.6), L.noise(1.4, beta=2.2)
    yy = L.Y
    k = np.floor(yy / cw + 1e-4)
    fy = yy / cw - k
    t = np.clip(0.5 + 0.22 * st + 0.13 * bun + 0.12 * big, 0, 1)
    col = mix(rgb(84, 72, 56), rgb(150, 132, 100), t)
    col = mix(col, np.asarray(rgb(112, 108, 100), np.float32) * (0.7 + 0.5 * t)[..., None], np.clip(0.5 + 0.3 * L.noise(1.0, beta=2.4) + 0.15 * bun, 0, 1) * 0.6)
    sh = smoothstep(0.9, 1.0, fy)
    col = col * (1 - 0.12 * sh)[..., None]
    L.put(np.ones_like(L.hgt), col, 0.004 * (1 - fy) + 0.004 * st + 0.006 * bun + 0.01 * big, 0.92)
    moss = smoothstep(0.8, 1.6, L.noise(0.6) + 0.5 * L.noise(0.08, beta=1.3))
    L.tint(moss, rgb(86, 106, 50), 0.55)
    L.hgt = L.hgt + 0.01 * moss


def dune_paint(atl):
    one = lambda L: np.ones_like(L.hgt)  # noqa: E731
    sd = 800
    L = Layer(2.2 + 0.02, 3.0, DPPM, sd + 1)
    dn_brick(L)
    atl.add("plain", L)
    L = Layer(2.2 + 0.02, 1.5, DPPM, sd + 2)
    dn_brick(L, 3.0, plinth=False)
    atl.add("upper", L)
    for i, key in enumerate(("win", "door", "small", "sdoor", "barn")):
        pt = DPATCH[key]
        L = Layer(pt["w"], pt["h"], DPPM, sd + 10 + i)
        vbn = {"win": 0.5, "small": 1.0}.get(key, 0.0)
        dn_brick(L, vbn, plinth=vbn == 0.0)
        for kind, u0, v0, u1, v1 in pt["opens"]:
            (dn_window if kind in ("win", "small") else dn_door)(L, kind, u0, v0, u1, v1, sd + i)
        atl.add(key, L)
    L = Layer(2.2 + 0.02, 0.82, 72, sd + 3)  # under the ground line: the plinth going down into the sand
    dn_brick(L, 0.0, plinth=False)
    L.put(one(L), mix(rgb(50, 50, 52), rgb(82, 82, 84), np.clip(0.5 + 0.4 * L.noise(0.3), 0, 1)), 0.0, 0.85)
    L.tint(smoothstep(0.85, 0.3, L.Y + 0.15 * L.noise(0.5)), rgb(120, 108, 82), 0.6)
    atl.add("footing", L)
    for key, kind in (("rred", "red"), ("rblack", "black")):
        L = Layer(2.35 + 0.02, 2.7, 84, sd + (4 if kind == "red" else 5))
        pantiles(L, kind)
        atl.add(key, L)
        L = Layer(2.0, 0.4, 64, sd + (6 if kind == "red" else 7))
        if kind == "red":
            ridge_paint(L, rgb(176, 88, 56), rgb(140, 64, 44), rgb(170, 164, 150))
        else:
            ridge_paint(L, rgb(44, 46, 50), rgb(24, 25, 28), rgb(110, 108, 102), rough=0.45)
        atl.add("ridge" + key[1:], L)
    L = Layer(1.0, 0.085, 84, sd + 8)  # a tile's edge
    n1 = L.noise(0.5, 0.006, 1.2)
    L.put(one(L), mix(rgb(70, 36, 28), rgb(140, 70, 48), np.clip(0.45 + 0.35 * n1, 0, 1)), 0.001 * n1, 0.8)
    atl.add("sedge", L)
    L = Layer(2.4, 3.0, 64, sd + 9)
    reed(L)
    atl.add("thatch", L)
    L = Layer(1.6, 0.3, 64, sd + 20)  # the thatch's cut edge at the eaves: the reeds' butts
    n1, n2 = L.noise(0.01, beta=0.6), L.noise(0.3, 0.05, 1.5)
    L.put(one(L), mix(rgb(96, 80, 58), rgb(176, 152, 110), np.clip(0.5 + 0.3 * n1 + 0.2 * n2, 0, 1)), 0.003 * n1, 0.95)
    L.shade(smoothstep(0.08, 0.0, L.Y), 0.3)
    atl.add("thatchend", L)
    L = Layer(2.2, 0.42, 64, sd + 21)
    painted(L, DWHITE)
    atl.add("trim", L)
    L = Layer(1.2, 0.42, 64, sd + 22)
    painted(L, np.asarray(DGREEN, np.float32) * 1.05, dirt=0.25)
    atl.add("green", L)
    for key, wh in (("shutg", False), ("shutw", True)):
        L = Layer(0.45, 1.6, 88, sd + (23 if wh else 24))
        shutter_paint(L, wh)
        atl.add(key, L)
    L = Layer(1.6, 3.4, 52, sd + 25)  # upright boards, tarred black: the shed
    mt, gap = boards(L, False, 0.18, rgb(22, 21, 22), rgb(54, 50, 48), 0.006, tone=0.3, depth=0.008)
    L.mat(one(L), mt)
    L.tint(smoothstep(0.5, 1.6, L.noise(0.03, 0.6, 1.3)), rgb(96, 90, 84), 0.4)  # where the tar has weathered off
    L.tint(smoothstep(1.3, 0.7, L.Y + 0.2 * L.noise(0.4)), rgb(120, 110, 86), 0.4)
    L.tint(smoothstep(1.6, 0.8, L.Y) * smoothstep(0.2, 1.2, L.noise(0.5)), rgb(84, 104, 58), 0.4)
    L.rough = L.rough * 0 + 0.7
    atl.add("tar", L)
    L = Layer(1.6, 1.42, 96, sd + 26)  # the dormer's face: a white-painted frame, two casements
    painted(L, DWHITE, 0.12, True, dirt=0.25)
    window(L, 0.14, 0.2, 1.46, 1.2, DWHITE, 0.06, 4, 2, 0.028, curtain=rgb(244, 242, 236), sky=0.95)
    L.put(L.rect(0.1, 0.13, 1.5, 0.2, 0.6), np.asarray(DWHITE, np.float32) * 0.95, 0.03, 0.6)
    L.shade(L.rect(0.1, 0.09, 1.5, 0.13, 1.5), 0.3)
    atl.add("dormer", L)
    L = Layer(1.5, 0.5, 64, sd + 27)  # hardstone: the stoop, the gable's shoulders and coping
    L.mat(one(L), plaster(L, np.asarray(HARD, np.float32) * 1.15, np.asarray(HARD, np.float32) * 0.85, 0.4, 0.003, 0.003))
    L.col = L.col * (1 - 0.1 * (L.noise(0.008, beta=0.2) > 1.4))[..., None]
    L.tint(smoothstep(0.5, 1.4, L.noise(0.3, beta=1.8)), rgb(150, 140, 112), 0.35)
    atl.add("stone", L)
    L = Layer(1.2, 0.3, 64, sd + 28)  # white-painted render: copings, the gable's cap
    L.mat(one(L), plaster(L, rgb(232, 230, 220), rgb(204, 202, 192), 0.3, 0.003, 0.003))
    L.tint(smoothstep(0.6, 1.5, L.noise(0.2, 0.6, 1.5)), rgb(120, 122, 110), 0.35)
    atl.add("cope", L)
    L = Layer(2.0, 0.24, 60, sd + 29)
    metal(L, rgb(122, 128, 132), rgb(166, 170, 172), bloom=rgb(204, 206, 208))
    L.rough = L.rough * 0 + 0.45
    atl.add("zinc", L)
    L = Layer(1.0, 0.13, 60, sd + 30)
    L.put(one(L), mix(rgb(16, 16, 15), rgb(44, 40, 32), np.clip(0.4 + 0.4 * L.noise(0.1, beta=1.3), 0, 1)), 0.0, 0.5, 0.5)
    atl.add("trough", L)
    L = Layer(0.88 + 0.02, 1.5, 100, sd + 31)
    dn_brick(L, 0.0, plinth=False, soot=1.45)
    atl.add("stack", L)
    L = Layer(0.5, 0.5, 64, sd + 32)
    L.mat(one(L), plaster(L, rgb(150, 148, 142), rgb(112, 110, 106), 0.2, 0.003, 0.003))
    L.tint(smoothstep(0.4, 1.4, L.noise(0.15, beta=1.3)), rgb(60, 56, 52), 0.4)
    atl.add("cap", L)
    L = Layer(0.4, 0.5, 64, sd + 33)
    L.mat(one(L), plaster(L, rgb(170, 90, 60), rgb(140, 70, 48), 0.2, 0.002, 0.002))
    L.tint(smoothstep(0.1, 0.4, L.X + 0.05 * L.noise(0.1)), rgb(40, 36, 34), 0.5)
    atl.add("pot", L)
    L = Layer(0.8, 0.5, 64, sd + 34)  # a milk churn: tinned steel, dull
    metal(L, rgb(128, 132, 134), rgb(176, 180, 180), rust=rgb(120, 70, 44))
    L.rough = L.rough * 0 + 0.4
    atl.add("churn", L)
    atl.add("weeds", grass_card(rgb(96, 118, 62), rgb(170, 176, 104), sd + 35, flowers=[rgb(236, 206, 60)]))


def dn_dress(m, R, w, key, opens, full):
    tr, bk = R["trim"], R["upper"]
    for kind, u0, v0, u1, v1 in opens:
        if kind == "win":
            if full:
                w.opening(u0, v0, u1, v1, 0.07, bk)
                w.ebox(u0 - 0.045, v0 - 0.075, u1 + 0.045, v0, 0.05)
                frame(w, u0, v0, u1, v1, 0.07, 2, 3, 0.06, 0.028)
            if key in ("wing", "winw"):
                sh, ed = R["shutg" if key == "wing" else "shutw"], R["green" if key == "wing" else "trim"]
                for a, b, g in ((u0 - 0.47, u0 - 0.02, -1), (u1 + 0.02, u1 + 0.47, 1)):
                    q = [w.P(a, v0, 0.045), w.P(b, v0, 0.045), w.P(b, v1, 0.045), w.P(a, v1, 0.045)]
                    uv = [sh.uv(0, 0), sh.uv(0.45, 0), sh.uv(0.45, 1.6), sh.uv(0, 1.6)]
                    m.poly(q, uv if g < 0 else [uv[1], uv[0], uv[3], uv[2]], w.nd)
                    if full:
                        uo = a if g < 0 else b
                        m.quad(ed, w.P(uo, v0, 0.0), w.P(uo, v1, 0.0), w.P(uo, v1, 0.045), w.P(uo, v0, 0.045), w.ud * g)
                        m.quad(ed, w.P(a, v0, 0.0), w.P(b, v0, 0.0), w.P(b, v0, 0.045), w.P(a, v0, 0.045), -UP)
                        m.quad(ed, w.P(a, v1, 0.0), w.P(b, v1, 0.0), w.P(b, v1, 0.045), w.P(a, v1, 0.045), UP)
        elif kind == "small":
            if full:
                w.opening(u0, v0, u1, v1, 0.06, bk)
                w.ebox(u0 - 0.03, v0 - 0.06, u1 + 0.03, v0, 0.04)
                frame(w, u0, v0, u1, v1, 0.06, 2, 2, 0.045, 0.022)
        elif full:
            w.opening(u0, v0, u1, v1, 0.07 if kind == "barn" else 0.1, bk)
            if kind == "door":
                w.ebox(u0 + 0.06, 2.0, u1 - 0.06, 2.07, -0.04, -0.1, "tb")  # the transom under the fanlight


DK = dict(H=3.0, plain="plain", upper="upper", grid=DG, patch=DPATCH, dress=dn_dress)


def dwall(m, R, xz, ud, nd, ln, items=(), top=None, outline=None, full=True, far="wall"):
    wall_run(m, R, DK, (xz[0], 0, xz[1]), ud, nd, ln, items, top, outline, full, far)
    skirt(m, R["footing"], (xz[0], 0, xz[1]), ud, nd, ln, 0.0, g=DG)


def box_gutter(m, R, a, b, out, full, pipe=1):
    """A boxed gutter (bakgoot): white-painted boards on blocks along the eaves from a to b (x, y of its top, z at
    the wall's face), lined with zinc, a zinc downpipe at one end."""
    tr = R["trim"]
    a, b, o = V(*a), V(*b), V(*out)
    t = unit(b - a)
    ln = np.linalg.norm(b - a)
    lo, hi = np.minimum(a, b) + np.minimum(o * 0.3, 0) - UP * 0.17, np.maximum(a, b) + np.maximum(o * 0.3, 0)
    m.box(tr, lo, hi, "x" if abs(t[0]) > 0.5 else "z")
    m.quad(R["trough"], a + o * 0.04 + UP * 0.004, b + o * 0.04 + UP * 0.004, b + o * 0.26 + UP * 0.004, a + o * 0.26 + UP * 0.004, UP, fit=True)
    if not full:
        return
    n = max(2, int(round(ln / 0.8)))
    for i in range(n + 1):
        p = a + t * (0.1 + (ln - 0.2) * i / n) - UP * 0.17
        lo, hi = p - t * 0.04 - UP * 0.14, p + t * 0.04 + o * 0.2
        m.box(tr, np.minimum(lo, hi), np.maximum(lo, hi), "y", skip="+y")
    p = (a if pipe < 0 else b) - t * pipe * 0.35 + o * 0.15 - UP * 0.17
    ct_pipe(m, R["zinc"], [p, p - UP * 0.15, p - UP * 0.5 - o * 0.09, V(p[0], 0.25, p[2]) - o * 0.09, V(p[0], 0.12, p[2]) + o * 0.05], 0.038, 7)


def windveer(m, tr, a, b, out, d=0.16):
    """A barge board under a verge from a to b."""
    a, b, o = V(*a), V(*b), V(*out)
    m.quad(tr, a - UP * d, b - UP * d, b + UP * 0.03, a + UP * 0.03, o)
    m.quad(tr, a - UP * d - o * 0.03, b - UP * d - o * 0.03, b - UP * d, a - UP * d, (0, -1, 0))
    m.quad(tr, a - UP * d - o * 0.03, b - UP * d - o * 0.03, b + UP * 0.03 - o * 0.03, a + UP * 0.03 - o * 0.03, -o)


def churn(m, R, x, z, full):
    ch, n = R["churn"], 8 if full else 5
    m.cyl(ch, (x, 0.0, z), (x, 0.42, z), 0.16, 0.16, n, caps=(False, False), ref=(1, 0, 0))
    m.cyl(ch, (x, 0.42, z), (x, 0.52, z), 0.16, 0.1, n, caps=(False, False), ref=(1, 0, 0))
    m.cyl(ch, (x, 0.52, z), (x, 0.6, z), 0.1, 0.12, n, caps=(False, True), ref=(1, 0, 0))


def bench(m, tr, x0, x1, z0, z1):
    m.box(tr, (x0, 0.42, z0), (x1, 0.47, z1), "x")
    for x in (x0 + 0.08, x1 - 0.15):
        m.box(tr, (x, -0.3, z0 + 0.03), (x + 0.07, 0.42, z1 - 0.03), "y", skip="-y+y")


def dune0(R, mid=False):
    """The village house: its tall gable to the street."""
    m = new_mesh(800)
    full, tr = not mid, R["trim"]
    hx, Z0, Z1, ev, pit = 3.08, -3.08, 3.08, 2.875, P(50)
    tn, cs, W = math.tan(pit), math.cos(pit), 6.16
    par, tw, th = 0.32, 0.33, 0.22
    vt = ev + 0.05 + par + (hx - tw) * tn
    dwall(m, R, (-hx, Z1), (1, 0, 0), (0, 0, 1), W, [("door", 0.44, 0), ("wing", 2.2, 0.5), ("wing", 4.4, 0.5), ("win", ("c", hx), 3.25)],
          outline=[(0, 0), (W, 0), (W, ev + par), (hx + tw, vt), (hx - tw, vt), (0, ev + par)], full=full)
    wall_run(m, R, DK, (hx, 0, Z1 - th), (-1, 0, 0), (0, 0, -1), W, outline=[(0, ev), (W, ev), (W, ev + par), (hx + tw, vt), (hx - tw, vt), (0, ev + par)], full=full, far=None)
    m.box(R["upper"], (-tw, vt, Z1 - th), (tw, vt + 0.42, Z1), None, skip="-y", rnd=False)  # the gable's top (tuit) and its cap
    cp = R["cope"]
    m.box(cp, (-tw - 0.06, vt + 0.42, Z1 - th - 0.05), (tw + 0.06, vt + 0.5, Z1 + 0.05), "x")
    m.farbox.append(("wall", (-tw, vt, Z1 - th), (tw, vt + 0.5, Z1), "-y"))
    for g in (1, -1):
        a, b = V(g * (hx + 0.03), ev + par + 0.03, Z1 - th / 2), V(g * tw, vt + 0.03, Z1 - th / 2)
        m.beam(cp, a, b, th + 0.08, 0.07, up=(0, 1, 0), caps=(True, False))
        m.box(R["stone"], (min(g * (hx - 0.34), g * (hx + 0.05)), ev + par - 0.26, Z1 - th - 0.04), (max(g * (hx - 0.34), g * (hx + 0.05)), ev + par + 0.02, Z1 + 0.05), "x")  # the shoulder stone
        m.quad(R["upper"], (g * hx, ev - 0.2, Z1 - th), (g * hx, ev - 0.2, Z1), (g * hx, ev + par, Z1), (g * hx, ev + par, Z1 - th), (g, 0, 0))
        yq, zq = ev + 0.05 - 0.2 * tn, Z1 - th + 0.012
        ct_flat(m, cp, [V(g * hx, yq - 0.17, zq), V(g * (hx + 0.3), yq - 0.17, zq), V(g * (hx + 0.3), yq + 0.07, zq), V(g * hx, yq + 0.2 * tn + 0.3, zq)], (0, 0, 1))
    dwall(m, R, (hx, Z1), (0, 0, -1), (1, 0, 0), W, [("wing", 1.1, 0.5), ("wing", 3.74, 0.5)], top=ev, full=full)
    dwall(m, R, (-hx, Z0), (0, 0, 1), (-1, 0, 0), W, [("wing", 3.52, 0.5)], top=ev, full=full)
    dwall(m, R, (hx, Z0), (-1, 0, 0), (0, 0, -1), W, [("win", ("c", hx), 3.25)], outline=[(0, 0), (W, 0), (W, ev), (hx, ev + hx * tn), (0, ev)], full=full)
    ov = 0.2
    yb = ev + 0.05 - ov * tn
    zf, zb, S = Z1 - th, Z0 - 0.12, (hx + ov) / cs
    rf = Roof(m, R["rred"], R["sedge"], under=tr, cs=0.3, lap=0.03, t0=0.02, lo=-0.02, step=3 if mid else 1)
    rf.slope((hx + ov, yb, zf), (hx + ov, yb, zb), pit, S)
    rf.slope((-hx - ov, yb, zb), (-hx - ov, yb, zf), pit, S)
    yr = yb + (hx + ov) * tn + 0.04 / cs
    cap(m, R["ridgered"], (0, yr, zb - 0.02), (0, yr, zf), 0.17, 0.075, tn)
    for g in (1, -1):
        windveer(m, tr, (g * (hx + ov), yb, zb), (0, yb + (hx + ov) * tn, zb), (0, 0, -1))
        box_gutter(m, R, (g * hx, yb - 0.01, zb), (g * hx, yb - 0.01, Z1), (g, 0, 0), full, pipe=-1)
    stack(m, R, 0.0, -1.3, 0.28, yr - 0.6, yr + 0.95, full, pots=1, yf=yr + 0.1)
    if full:  # the wall anchors of the upper floor's beams
        for x in (-2.3, -1.2, 1.2, 2.3):
            m.box(R["trough"], (x - 0.02, 2.78, Z1), (x + 0.02, 3.2, Z1 + 0.025), "y", skip="-z")
    # The lean-to scullery at the back, the stoop.
    xl0, xl1, dp, vl = -0.44, hx, 1.54, 2.125
    yw = 2.95
    fall = yw - vl - 0.05
    pl = math.atan(fall / dp)
    dwall(m, R, (xl1, Z0 - dp), (-1, 0, 0), (0, 0, -1), xl1 - xl0, [("sdoor", 0.44, 0), ("small", 2.2, 0.75)], top=vl, full=full)
    dwall(m, R, (xl1, Z0), (0, 0, -1), (1, 0, 0), dp, outline=[(0, 0), (dp, 0), (dp, vl), (0, vl + fall)], full=full)
    dwall(m, R, (xl0, Z0 - dp), (0, 0, 1), (-1, 0, 0), dp, outline=[(0, 0), (dp, 0), (dp, vl + fall), (0, vl)], full=full)
    ye = yw - (dp + 0.15) * math.tan(pl)
    Pl_ = rf.slope((xl1 + 0.1, ye, Z0 - dp - 0.15), (xl0 - 0.1, ye, Z0 - dp - 0.15), pl, (dp + 0.15) / math.cos(pl), far="roofl")
    for u, g in ((0, 1), (xl1 - xl0 + 0.2, -1)):
        windveer(m, tr, Pl_(u, 0), Pl_(u, (dp + 0.15) / math.cos(pl)), (g, 0, 0), d=0.12)
    m.quad(R["zinc"], (xl0 - 0.1, yw - 0.03, Z0 - 0.03), (xl1 + 0.1, yw - 0.03, Z0 - 0.03), (xl1 + 0.1, yw + 0.12, Z0 - 0.03), (xl0 - 0.1, yw + 0.12, Z0 - 0.03), (0, 0, -1))
    m.box(tr, (xl0 - 0.1, ye - 0.14, Z0 - dp - 0.17), (xl1 + 0.1, ye + 0.0, Z0 - dp - 0.14), "x")
    m.box(R["stone"], (-hx, -FOOT, Z1), (hx, 0.04, Z1 + 0.5), "x", skip="-y-z", rnd=False)
    if full:
        m.box(R["stone"], (-hx + 0.6, 0.04, Z1), (-hx + 1.6, 0.14, Z1 + 0.32), "x", skip="-y-z")
        weeds(m, R["weeds"], [((hx + 0.03, Z1), (hx + 0.03, Z0 - dp)), ((-hx - 0.03, Z0), (-hx - 0.03, Z1)), ((xl0, Z0 - 0.03), (-hx, Z0 - 0.03))])
    return m


def dune1(R, mid=False):
    """The dune cottage: long and low, a dormer over the door, a tarred shed against one gable."""
    m = new_mesh(830)
    full, tr = not mid, R["trim"]
    xa, xb, hz, ev, pit = -3.36, 4.56, 2.64, 2.625, P(48)
    tn, cs, ln, D = math.tan(pit), math.cos(pit), 7.92, 5.28
    gab = [(0, 0), (D, 0), (D, ev), (hz, ev + hz * tn), (0, ev)]
    dwall(m, R, (xa, hz), (1, 0, 0), (0, 0, 1), ln, [("door", 3.3, 0), ("winw", 0.88, 0.5), ("winw", 5.72, 0.5)], top=ev, full=full)
    dwall(m, R, (xb, -hz), (-1, 0, 0), (0, 0, -1), ln, [("sdoor", 1.76, 0), ("small", 3.52, 1.0), ("win", 5.5, 0.5)], top=ev, full=full)
    dwall(m, R, (xb, hz), (0, 0, -1), (1, 0, 0), D, [("winw", 1.98, 0.5), ("small", 2.2, 3.25)], outline=gab, full=full)
    dwall(m, R, (xa, -hz), (0, 0, 1), (-1, 0, 0), D, [("small", 2.2, 3.25)], outline=gab, full=full)
    ov, vg = 0.2, 0.12
    yb = ev + 0.05 - ov * tn
    S = (hz + ov) / cs
    rf = Roof(m, R["rblack"], R["sedge"], under=tr, cs=0.3, lap=0.03, t0=0.02, lo=-0.02, step=3 if mid else 1)
    Pf = rf.slope((xa - vg, yb, hz + ov), (xb + vg, yb, hz + ov), pit, S)
    Pb = rf.slope((xb + vg, yb, -hz - ov), (xa - vg, yb, -hz - ov), pit, S)
    yr = yb + (hz + ov) * tn + 0.04 / cs
    cap(m, R["ridgeblack"], (xa - vg - 0.02, yr, 0), (xb + vg + 0.02, yr, 0), 0.17, 0.075, tn)
    for Pq, o in ((Pf, 1), (Pb, -1)):
        windveer(m, tr, Pq(0, 0), Pq(0, S), (-o, 0, 0))
        windveer(m, tr, Pq(ln + 2 * vg, 0), Pq(ln + 2 * vg, S), (o, 0, 0))
    box_gutter(m, R, (xa - vg, yb - 0.01, hz), (xb + vg, yb - 0.01, hz), (0, 0, 1), full)
    box_gutter(m, R, (xb + vg, yb - 0.01, -hz), (xa - vg, yb - 0.01, -hz), (0, 0, -1), full)
    for x in (xa + 0.28, xb - 0.28):
        stack(m, R, x, 0.0, 0.28, yr - 0.7, yr + 0.85, full, pots=1, yf=yr + 0.1)
    # The dormer.
    xc, dw, zd = (xa + xb) / 2, 0.8, hz - 0.25
    y0 = ev + 0.05 + (hz - zd) * tn + 0.03
    y1 = y0 + 1.3
    zk = zd - 1.3 / tn
    dr = R["dormer"]
    m.quad(dr, (xc - dw, y0, zd), (xc + dw, y0, zd), (xc + dw, y1, zd), (xc - dw, y1, zd), (0, 0, 1), fit=True)
    for g in (1, -1):
        ct_flat(m, tr, [V(xc + g * dw, y0, zd), V(xc + g * dw, y1, zd), V(xc + g * dw, y1, zk - 0.1)], (g, 0, 0))
    m.quad(R["zinc"], (xc - dw - 0.12, y1 + 0.03, zd + 0.2), (xc + dw + 0.12, y1 + 0.03, zd + 0.2), (xc + dw + 0.12, y1 + 0.2, zk - 0.35), (xc - dw - 0.12, y1 + 0.2, zk - 0.35), (0, 1, 0))
    m.box(tr, (xc - dw - 0.12, y1 - 0.1, zd - 0.05), (xc + dw + 0.12, y1 + 0.03, zd + 0.2), "x", skip="+y")
    for g in (1, -1):
        ct_flat(m, tr, [V(xc + g * (dw + 0.12), y1 - 0.1, zd + 0.2), V(xc + g * (dw + 0.12), y1 + 0.03, zd + 0.2), V(xc + g * (dw + 0.12), y1 + 0.2, zk - 0.35), V(xc + g * (dw + 0.12), y1 + 0.07, zk - 0.35)], (g, 0, 0))
    m.far.append(("walld", [V(xc - dw, y0, zd), V(xc + dw, y0, zd), V(xc + dw, y1, zd), V(xc - dw, y1, zd)], V(0, 0, 1)))
    m.far.append(("roofd", [V(xc - dw, y1, zd), V(xc + dw, y1, zd), V(xc + dw, y1 + 0.15, zk), V(xc - dw, y1 + 0.15, zk)], V(0, 1, 0)))
    # The shed: tarred boards on a brick foot, red pantiles.
    x0, z0, z1, h0, h1 = xa - 1.4, -2.2, 1.0, 1.9, 2.55
    tar = R["tar"]

    def tarwall(o, ud, nd, ln_, ha, hb):
        o, ud = V(*o), V(*ud)
        n = int(math.ceil(ln_ / 1.5))
        for i in range(n):
            ua, ub = ln_ * i / n, ln_ * (i + 1) / n
            w = Wall(m, tar, o + ud * ua - UP * FOOT, ud, nd)
            w.face([(0, 0, 0), (ub - ua, 0, 0), (ub - ua, FOOT + ha + (hb - ha) * ub / ln_, 0), (0, FOOT + ha + (hb - ha) * ua / ln_, 0)])
        m.far.append(("walls", [o - UP * FOOT, o + ud * ln_ - UP * FOOT, o + ud * ln_ + UP * hb, o + UP * ha], V(*nd)))
    tarwall((x0, 0, z1), (1, 0, 0), (0, 0, 1), 1.4, h0, h1)
    tarwall((xa, 0, z0), (-1, 0, 0), (0, 0, -1), 1.4, h1, h0)
    tarwall((x0, 0, z0), (0, 0, 1), (-1, 0, 0), z1 - z0, h0, h0)
    gr = R["green"]
    m.box(gr, (x0 + 0.3, 0.05, z1), (x0 + 1.1, 1.8, z1 + 0.03), "y", skip="-z")
    if full:
        for a, b in (((x0 + 0.22, 0.0), (x0 + 0.3, 1.88)), ((x0 + 1.1, 0.0), (x0 + 1.18, 1.88)), ((x0 + 0.3, 1.8), (x0 + 1.1, 1.88))):
            m.box(tr, (a[0], a[1], z1), (b[0], b[1], z1 + 0.04), "y" if b[1] - a[1] > 0.5 else "x", skip="-z")
        m.box(R["trough"], (x0 + 0.34, 0.5, z1 + 0.03), (x0 + 1.06, 0.55, z1 + 0.04), "x", skip="-z")
        m.box(R["trough"], (x0 + 0.34, 1.35, z1 + 0.03), (x0 + 1.06, 1.4, z1 + 0.04), "x", skip="-z")
    pl = math.atan((h1 - h0) / 1.4)
    rs = Roof(m, R["rred"], R["sedge"], under=tr, cs=0.3, lap=0.03, t0=0.02, lo=-0.02, step=3 if mid else 1)
    ye = h0 + 0.04 - 0.14 * math.tan(pl)
    Ps = rs.slope((x0 - 0.14, ye, z0 - 0.12), (x0 - 0.14, ye, z1 + 0.12), pl, 1.54 / math.cos(pl), far="roofs")
    for u, g in ((0, -1), (z1 - z0 + 0.24, 1)):
        windveer(m, tr, Ps(u, 0), Ps(u, 1.54 / math.cos(pl)), (0, 0, g), d=0.1)
    m.box(R["stone"], (xc - 1.0, -FOOT, hz), (xc + 1.0, 0.04, hz + 0.5), "x", skip="-y-z", rnd=False)
    bench(m, tr, xc + 0.95, xc + 2.1, hz + 0.05, hz + 0.38)
    if full:
        weeds(m, R["weeds"], [((xa, hz + 0.03), (xc - 1.0, hz + 0.03)), ((xb + 0.03, hz), (xb + 0.03, -hz)), ((xb, -hz - 0.03), (xa, -hz - 0.03)), ((x0 - 0.03, z0), (x0 - 0.03, z1))])
    return m


def dune2(R, mid=False):
    """The stolp: a square farm under a pyramid of thatch."""
    m = new_mesh(860)
    full, tr = not mid, R["trim"]
    hx, hz, ev, pit = 5.06, 3.96, 2.625, P(50)
    tn, cs = math.tan(pit), math.cos(pit)
    W, D = 2 * hx, 2 * hz
    dwall(m, R, (-hx, hz), (1, 0, 0), (0, 0, 1), W, [("wing", 0.66, 0.5), ("wing", 2.64, 0.5), ("door", 4.4, 0), ("wing", 6.16, 0.5), ("wing", 8.14, 0.5)], top=ev, full=full)
    dwall(m, R, (hx, hz), (0, 0, -1), (1, 0, 0), 2.64, [("small", 0.88, 1.0)], top=ev, full=full, far=None)
    dwall(m, R, (hx, hz - 2.64), (0, 0, -1), (1, 0, 0), 2.64, [("barn", 0.0, 0)], top=3.0, full=full)
    dwall(m, R, (hx, hz - 5.28), (0, 0, -1), (1, 0, 0), 2.64, [("small", 0.88, 1.0)], top=ev, full=full, far=None)
    m.far.append(("wall", [V(hx, -FOOT, hz), V(hx, -FOOT, -hz), V(hx, ev, -hz), V(hx, ev, hz)], V(1, 0, 0)))
    dwall(m, R, (hx, -hz), (-1, 0, 0), (0, 0, -1), W, [("sdoor", 1.76, 0), ("small", 3.96, 1.0), ("small", 5.72, 1.0), ("small", 7.48, 1.0)], top=ev, full=full)
    dwall(m, R, (-hx, -hz), (0, 0, 1), (-1, 0, 0), D, [("small", 1.1, 1.0), ("small", 3.3, 1.0), ("wing", 5.72, 0.5)], top=ev, full=full)
    # The roof: a band of pantiles at the eaves, reed thatch above it up to a short ridge of tiles.
    ov, tb, tt, tbh = 0.17, 1.2, 0.24, 1.5  # (the tiles run on a course under the thatch)
    yb = ev + 0.05 - ov * tn
    x1, z1 = hx + ov, hz + ov
    r = z1
    S = r / cs
    rt = Roof(m, R["rred"], R["sedge"], under=tr, cs=0.3, lap=0.03, t0=0.02, lo=-0.02, step=5 if mid else 1)
    g = tt / math.sin(pit)
    th = Roof(m, R["thatch"], R["thatchend"], cs=0.5, lap=0.0, t0=0.0, lo=-(tt - 0.04), step=3 if mid else 1, plumb=True)
    bz = 1.32  # the barn doors' half width
    for tag, A, B in (("f", (-x1, z1), (x1, z1)), ("r", (x1, z1), (x1, -z1)), ("b", (x1, -z1), (-x1, -z1)), ("l", (-x1, -z1), (-x1, z1))):
        ln = abs(B[0] - A[0]) + abs(B[1] - A[1])
        band = [(0, 0), (ln, 0), (ln - tbh * cs, tbh), (tbh * cs, tbh)]
        polys = [band]
        if tag == "r":
            polys = [clip_convex(band, [(0, 0), (r - bz - 0.25, 0), (r - bz - 0.25, 9), (0, 9)]), clip_convex(band, [(r + bz + 0.25, 0), (ln, 0), (ln, 9), (r + bz + 0.25, 9)])]
        rt.slope((A[0], yb, A[1]), (B[0], yb, B[1]), pit, S, polys=polys, far="roofe", under=True)
        d = unit(V(B[0] - A[0], 0, B[1] - A[1]))
        o = np.cross(d, UP)
        a2, b2 = V(A[0], yb, A[1]) - d * g + o * g, V(B[0], yb, B[1]) + d * g + o * g
        th.slope(a2, b2, pit, (r + g) / cs, -(r + g), -(r + g), smin=tb - 0.06 + g / cs, far="roof", under=False)
    rg = r + g
    yr = yb + rg * tn
    cap(m, R["ridgered"], (-(x1 + g - rg) - 0.25, yr - 0.02, 0), ((x1 + g - rg) + 0.25, yr - 0.02, 0), 0.24, 0.1, tn * 0.8)
    if full:
        yc = yb + 0.04 / cs
        for sx in (-1, 1):
            for sz in (-1, 1):
                e = V(sx * (x1 - tb * cs * 1.02), yc + tb * cs * 1.02 * tn, sz * (z1 - tb * cs * 1.02))
                cap(m, R["ridgered"], (sx * x1, yc, sz * z1), e, 0.14, 0.06, tn / math.sqrt(2), ends=False)
    # The barn doors lift the eaves: brick cheeks, a tiled pent over them.
    for sz in (-1, 1):
        w = Wall(m, R["upper"], (hx, ev, sz * bz), (-1, 0, 0), (0, 0, sz))
        w.face([(0, 0, 0), (0.95, 0.4, 0), (0, 0.4, 0)])
    pp = P(27)
    ype = 3.07
    Pp = rt.slope((hx + 0.25, ype, bz + 0.2), (hx + 0.25, ype, -bz - 0.2), pp, 1.75 / math.cos(pp), far="roofe")
    m.box(tr, (hx, ype - 0.12, -bz - 0.2), (hx + 0.27, ype - 0.0, bz + 0.2), "z")
    for u, gg in ((0, 1), (2 * bz + 0.4, -1)):
        windveer(m, tr, Pp(u, 0), Pp(u, 1.0), (0, 0, gg), d=0.1)
    stack(m, R, -0.75, 0.0, 0.28, yr - 0.9, yr + 0.9, full, pots=1, yf=yr + 0.14)
    R = dict(R, iron=R["zinc"])
    for a, b, o in (((-x1, yb - 0.02, z1 + 0.06), (x1, yb - 0.05, z1 + 0.06), (0, 0, 1)), ((x1, yb - 0.02, -z1 - 0.06), (-x1, yb - 0.05, -z1 - 0.06), (0, 0, -1))):
        ct_gutter(m, R, a, b, o, r=0.06, n=5 if full else 3, brackets=7 if full else 0)
    if full:
        for a, b, o in (((-x1, z1), (x1, z1), (0, 0, 1)), ((x1, -z1), (-x1, -z1), (0, 0, -1))):
            m.quad(tr, V(a[0], yb - 0.14, a[1] - o[2] * 0.0), V(b[0], yb - 0.14, b[1]), V(b[0], yb + 0.01, b[1]), V(a[0], yb + 0.01, a[1]), o)
        for sx in (-1, 1):
            xp = sx * (hx - 0.3)
            ct_pipe(m, R["zinc"], [(xp, yb - 0.1, z1 + 0.06), (xp, yb - 0.25, z1 + 0.06), (xp, yb - 0.5, hz + 0.06), (xp, 0.25, hz + 0.06), (xp, 0.12, hz + 0.18)], 0.038, 7)
    m.box(R["stone"], (-1.2, -FOOT, hz), (1.2, 0.04, hz + 0.25), "x", skip="-y-z", rnd=False)
    churn(m, R, 1.05, hz + 0.2, full)
    churn(m, R, 1.42, hz + 0.22, full)
    if full:
        weeds(m, R["weeds"], [((-hx, hz + 0.03), (-1.2, hz + 0.03)), ((1.7, hz + 0.03), (hx, hz + 0.03)), ((hx, -hz - 0.03), (-hx, -hz - 0.03)), ((-hx - 0.03, -hz), (-hx - 0.03, hz)), ((hx + 0.03, hz), (hx + 0.03, bz)), ((hx + 0.03, -bz), (hx + 0.03, -hz))])
    return m


DUNE_HOUSES = {"dunehouse": (dune_paint, dune0), "dunehouse_1": (dune_paint, dune1), "dunehouse_2": (dune_paint, dune2)}


# ----------------------------------------------------------------------------------------------
# export, check, previews
# ----------------------------------------------------------------------------------------------
def cleaned(build):
    """The builder, its mesh rid of the slivers the clipping leaves (they would be degenerate in single precision)."""
    def f(R, mid=False):
        m = build(R, mid)
        Pt = np.array(m.verts)[np.array(m.tris)]
        keep = np.linalg.norm(np.cross(Pt[:, 1] - Pt[:, 0], Pt[:, 2] - Pt[:, 0]), axis=1) > 2e-6
        m.tris, m.uvs, m.nrm = ([x for x, k in zip(lst, keep) if k] for lst in (m.tris, m.uvs, m.nrm))
        return m
    return f


HOUSES = {"villa": (villa_paint, villa0), "villa_1": (villa_paint, villa1), "villa_2": (villa_paint, villa2)}
HOUSES.update(DUNE_HOUSES)
HOUSES = {k: (p, cleaned(b)) for k, (p, b) in HOUSES.items()}
ATLAS = {"villa_1": "villa", "villa_2": "villa", "dunehouse_1": "dunehouse", "dunehouse_2": "dunehouse"}
GROUND = {"villa": (0.10, 0.17, 0.05), "dunehouse": (0.26, 0.25, 0.13)}
LIMIT, MID_LIMIT = 8000, 1500
for _n in HOUSES:  # so build_buildings.py's check() and previews know them
    bb.BUILDINGS[_n] = HOUSES[_n]
    bb.MIDS[_n] = lambda R, n=_n: HOUSES[n][1](R, mid=True)
    bb.LIMIT[_n], bb.FOOTING[_n], bb.GROUND[_n] = LIMIT, FOOT, GROUND[ATLAS.get(_n, _n)]
    if _n in ATLAS:
        bb.ATLAS[_n] = ATLAS[_n]
STREETS = {"villa": ["villa_1", "villa", "villa_2"], "dunehouse": ["dunehouse_1", "dunehouse", "dunehouse_2"]}
CLOSE = [("_win", -80, 3, 6.0, (2.0, -2.0, 1.9), 50), ("_door", -100, 4, 6.5, (0.0, -2.5, 1.7), 50), ("_roof", -60, 24, 13.0, (0.0, 0, 4.5), 50),
         ("_back", 122, 8, 21.0, None, 50), ("_left", -150, 6, 21.0, None, 50), ("_foot", -50, 3, 5.0, (3.0, -2.6, 0.5), 50)]


def render_street(base, out):
    """The plans of one house along a lane, as a village has them: each turned a little, 13 m apart."""
    import bpy
    bp.reset_scene()
    names = STREETS[base]
    for i, name in enumerate(names):
        for ob in bb.load_model(name, x=13.0 * i):
            ob.rotation_euler.z += math.radians((6, -9, 4, -5)[i])
            ob.location.y += (0.0, 1.2, -0.8, 0.6)[i]
    sc = bb.stage((2400, 900), GROUND[base], samples=24 if os.environ.get("QUICK") else 64)
    bb.camera(sc, (13.0, 0, 2.6), -90 - 12, 4, 50, lens=40)
    os.makedirs(out, exist_ok=True)
    sc.render.filepath = os.path.join(out, "street-%s.png" % base)
    bpy.ops.render.render(write_still=True)
    print("rendered", sc.render.filepath)


def main():
    args = sys.argv[1:]
    steps = [a for a in args if a in ("textures", "models", "previews", "close", "check", "street")] or ["textures", "models", "previews", "check"]
    names = [a for a in args if a in HOUSES] or list(HOUSES)
    os.makedirs(TEX, exist_ok=True)
    os.makedirs(PREV, exist_ok=True)
    packed = {}
    for name in names:
        paint, build = HOUSES[name]
        if "textures" not in steps and "models" not in steps:
            continue
        atlas = ATLAS.get(name, name)
        if atlas not in packed:
            atl = Atlas(atlas)
            paint(atl)
            packed[atlas] = atl.pack()
            if "textures" in steps:
                atl.write()
        regs = packed[atlas]
        if "models" in steps:
            m = build(regs)
            lo = min(v[1] for v in m.verts)
            assert abs(lo + FOOT) < 1e-6, "%s: lowest point %g" % (name, lo)
            assert len(m.tris) <= LIMIT, "%s: %d triangles" % (name, len(m.tris))
            bp.export_model(name, atlas, m)
            mm = build(regs, mid=True)
            assert abs(min(v[1] for v in mm.verts) - lo) < 1e-6
            assert os.environ.get("DEV") or len(mm.tris) <= MID_LIMIT and len(mm.tris) * 3 <= len(m.tris), "%s: mid twin %d triangles (full %d)" % (name, len(mm.tris), len(m.tris))
            bp.export_model(name + "_mid", atlas, mm)
            f = Far(atlas, m)
            far_build(f, m)
            n = sum(len(t) for _, _, t in f.groups)
            assert n <= bb.FAR_BUDGET, "%s: far twin %d triangles" % (name, n)
            f.write(name)
    if "previews" in steps:
        for name in names:
            bb.render_one(name, dist=22.0)
    if "close" in steps:
        bb.PREV = "/tmp/prev-newworld"
        os.makedirs(bb.PREV, exist_ok=True)
        for name in names:
            for suffix, az, el, dist, target, lens in CLOSE:
                if not args or suffix in args or not any(a.startswith("_") for a in args):
                    bb.render_one(name, suffix, az=az, el=el, dist=dist, target=target, lens=lens)
            if not any(a.startswith("_") for a in args):
                bb.render_one(name, "_midtwin", twin="_mid", dist=22.0)
        bb.PREV = PREV
    if "street" in steps:
        for base in STREETS:
            if any(n in names for n in STREETS[base]):
                render_street(base, "/tmp/prev-variants")
    if "check" in steps and not bb.check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
