# build_north.py - the houses of the moor, the Cornish coast and the fjords, modelled in full and textured
# (each stands 10 m from the trail), with build_buildings.py's kit:
#
#     croft          a Dartmoor / West Country longhouse-cottage: long and low, one storey, thick walls of granite
#                    rubble with big quoins and lintels, the dwelling lime-washed over a tarred foot and the
#                    shippon (the byre, at the lower end, under its own lower roof) left bare; small deep-set
#                    casements on slate sills, a plank door, the shippon's half door standing open above; scantle
#                    slates in small courses, patched with cement slurry and yellow with lichen, clay ridge tiles;
#                    a granite stack at each gable of the dwelling with slate drip courses (a pot on one, two
#                    slates leant together over the other); iron gutters to the dwelling only; a granite trough,
#                    a mounting block, a milk churn, a ladder to the hay loft's hatch.
#     fjordhouse_0   Western Norway farmhouses (Sogn / Hardanger), a storey and a half: timber, clad in upright
#     fjordhouse_1   boards laid board on board (tommermannskledning) and painted - red, ochre yellow, white -
#     fjordhouse_2   with white corner boards and window casings, drip caps over the windows, six-paned casements;
#                    on a dry-laid granite foundation wall; a gable roof with deep eaves and white barge boards,
#                    of slate (0), black glazed pantiles (1) or pointed "lapp" slates (2); a chimney through the
#                    ridge with its cap, a roof ladder to it for the sweep, snow guards over the eaves; zinc gutters
#                    and downpipes; a porch (bislag) under its own small gable on a stone base with granite
#                    steps; firewood stacked against a wall, a bench; a flagpole with a pennant by the white one.
#
# One atlas per house, named as the house. Conventions as build_buildings.py: Y up, metres, origin at the base
# centre on the ground (y = 0 is the ground at the door), the front towards +Z; every wall and foundation runs
# on 0.8 m below y = 0 (the houses stand on slopes); one mesh / one primitive per .glb with POSITION, NORMAL,
# TEXCOORD_0, material "plant:<atlas>"; each has a lighter "_mid" twin on the same atlas and a flat-coloured
# "_far" twin.
#
# Run (Blender 5.x as the Python module `bpy`, plus numpy and Pillow; no GUI needed):
#
#     python3 -I tools/buildings/build_north.py              # textures + models + previews + check
#     python3 -I tools/buildings/build_north.py textures     # only the atlases
#     python3 -I tools/buildings/build_north.py models       # only the .glb files
#     python3 -I tools/buildings/build_north.py previews     # only the preview renders
#     python3 -I tools/buildings/build_north.py close        # close views, into /tmp/prev-north
#     python3 -I tools/buildings/build_north.py croft ...    # any step, only for these houses
#     python3 -I tools/buildings/build_north.py check        # verify the written files
#
# Output (relative to the repo root):
#     game/assets/models/<name>.glb, <name>_mid.glb, <name>_far.glb
#     game/assets/plants/textures/<name>_{albedo.jpg,normal.png,rough.jpg,mask.png,ao.png}   1024x1024
#     game/assets/plants/previews/<name>.png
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
from build_buildings import (Atlas, Far, Layer, Mesh, V, Wall, boards, courses, ct_flat, ct_gutter, ct_leaf, ct_paste, ct_pipe,  # noqa: E402
                             end_grain, foot, lathe, log_ends, mix, palette, per_cell, plank_door, plaster, streaks, tiles, window)
from build_plants import blur, rgb, smoothstep, unit  # noqa: E402

TEX, PREV, MODEL_DIR = bp.TEX, bp.PREV, bp.MODEL_DIR
FOOT = 0.8
UP = V(0, 1, 0)


def stonework(L, *a, **kw):
    """build_buildings.py's, with nothing undefined at the layer's edges."""
    with np.errstate(divide="ignore", invalid="ignore"):
        (col, hgt, rough), stone = bb.stonework(L, *a, **kw)
    return (np.nan_to_num(col), np.nan_to_num(hgt), rough), np.nan_to_num(stone)


# ----------------------------------------------------------------------------------------------
# what the houses share
# ----------------------------------------------------------------------------------------------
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
    """The grass card stood along the foot of walls: runs of ((x, z), (x, z), u0), the wall on the left going a -> b."""
    for a, b, u0 in runs:
        a, b = V(a[0], 0, a[1]), V(b[0], 0, b[1])
        ln = np.linalg.norm(b - a)
        nd = unit(np.cross(b - a, UP))
        tp = UP * 0.34 + nd * 0.07
        m.poly([a, b, b + tp, a + tp], [wd.uv(u0, 0), wd.uv(u0 + ln, 0), wd.uv(u0 + ln, 0.36), wd.uv(u0, 0.36)], nd, [unit(nd + UP * 0.6)] * 4)


def metal(L, dark, light, rust=None, bloom=None):
    n = L.noise(0.3, beta=1.6)
    L.put(np.ones_like(L.hgt), mix(dark, light, np.clip(0.5 + 0.4 * n, 0, 1)), 0.001 * n, 0.5)
    if rust is not None:
        L.tint(smoothstep(1.0, 1.8, L.noise(0.1, beta=1.2)), rust, 0.6)
    if bloom is not None:
        L.tint(smoothstep(0.6, 1.5, streaks(L, 0.03, 0.4)), bloom, 0.35)


def ridge_paint(L, c0, c1, black, joint, lichen, moss=None):
    """Ridge tiles, six side by side along the layer, the ridge's line along its middle."""
    cell = np.floor(L.X / 0.45)
    fx = L.X / 0.45 - cell
    tn = np.sin(cell * 12.9898) * 0.5
    L.mat(np.ones_like(L.hgt), plaster(L, c0, c1, 0.25, 0.002, 0.002))
    L.col = L.col * (1 + 0.12 * tn)[..., None]
    if black is not None:
        L.tint(np.clip(0.55 + 0.9 * tn, 0, 1), black, 0.65)
    jt = 1 - smoothstep(0.0, 0.014, np.minimum(fx, 1 - fx) * 0.45)
    L.put(jt, joint, -0.004, 0.9, 0.7)
    L.put(np.maximum(smoothstep(0.03, 0.012, L.Y), smoothstep(0.41, 0.428, L.Y)) * 0.8, np.asarray(joint, np.float32) * 0.97, -0.002, 0.9)
    if lichen is not None:
        L.tint(smoothstep(0.4, 1.3, L.noise(0.15, beta=1.3)), lichen, 0.5)
    if moss is not None:
        L.tint(smoothstep(0.9, 1.6, L.noise(0.2, beta=1.3)), moss, 0.5)


def frame(w, u0, v0, u1, v1, d, nx, ny, fw, mw):
    """A casement's frame and glazing bars, standing off the glass (which is painted with them, `d` back in the wall)."""
    b = -d
    w.ebox(u0, v0, u0 + fw, v1, b + 0.045, b, "r")
    w.ebox(u1 - fw, v0, u1, v1, b + 0.045, b, "l")
    w.ebox(u0 + fw, v0, u1 - fw, v0 + fw, b + 0.045, b, "t")
    w.ebox(u0 + fw, v1 - fw, u1 - fw, v1, b + 0.045, b, "b")
    for i in range(1, nx):
        xm, hw = u0 + (u1 - u0) * i / nx, mw / 2 * (1.6 if i * 2 == nx else 1)
        w.ebox(xm - hw, v0 + fw, xm + hw, v1 - fw, b + (0.038 if i * 2 == nx else 0.026), b, "lr")
    for i in range(1, ny):
        ym = v0 + (v1 - v0) * i / ny
        w.ebox(u0 + fw, ym - mw / 2, u1 - fw, ym + mw / 2, b + 0.022, b, "tb")


def course_roof(m, rf, sg, l0, l1, zt, ybt, pitch, cs, xs, sag=None, seed=77, step=1, u0=0.0, lap=0.015, t0=0.012, sides=(1, -1), verge=(True, True), uc=0.035):
    """A roof whose ridge runs along X over z = 0: slates (or tiles) in courses `cs` up the slope, each a strip
    with its tails standing off the course below, from the tails at |z| = zt (their bed ybt high there) to the
    ridge; xs: where the strips are cut along it (the tails jitter at each). Returns bed(x, s, side, lift): the
    point s metres up the slope from the tails and `lift` square off the bed; the slope's length; the courses."""
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ls = zt / cp
    nc = int(math.ceil(Ls / cs - 1e-6))
    sag = sag or (lambda x, t: 0.0)
    jit = np.random.default_rng(seed).uniform(-1, 1, (nc + 1, len(xs)))

    def bed(x, s, side, lift=0.0):
        return V(x, ybt + s * sp - sag(x, s / Ls) + lift * cp, side * (zt - s * cp + lift * sp))
    ss = [min(i * cs, Ls) for i in range(0, nc, step)] + [Ls]
    for side in sides:
        nrm, dn = V(0, cp, side * sp), V(0, -sp, side * cp)
        for i, (s0, s1) in enumerate(zip(ss, ss[1:])):
            for j in range(len(xs) - 1):
                xa, xb = xs[j], xs[j + 1]
                la, lb = t0 + lap * (1 + 0.3 * jit[i, j]), t0 + lap * (1 + 0.3 * jit[i, j + 1])
                A, B = bed(xa, s0, side, la), bed(xb, s0, side, lb)
                m.poly([A, B, bed(xb, s1, side, t0), bed(xa, s1, side, t0)],
                       [rf.uv(xa - l0 + u0, s0), rf.uv(xb - l0 + u0, s0), rf.uv(xb - l0 + u0, s1), rf.uv(xa - l0 + u0, s1)], nrm)
                lo = -0.012 if i == 0 else t0
                m.quad(sg, bed(xa, s0, side, lo), bed(xb, s0, side, lo), B, A, dn)
        for x, g, on in ((l0, -1, verge[0]), (l1, 1, verge[1])):
            if on:
                ct_flat(m, sg, [bed(x, 0, side, -uc), bed(x, Ls, side, -uc), bed(x, Ls, side, t0 + lap / 2), bed(x, 0, side, t0 + lap / 2)], (g, 0, 0))
    return bed, Ls, nc


def ridge_run(m, rg, cap, bed, Ls, pitch, xa0, xb0, n, lift, full, seed=78, drop=0.2, rise=0.055):
    """Ridge tiles (or a capping) along the ridge from xa0 to xb0, n of them, no two quite in line."""
    cp, sp = math.cos(pitch), math.sin(pitch)
    rj = np.random.default_rng(seed).uniform(-1, 1, (n, 2)) * (1.0 if full else 0.0)
    for k in range(n):
        xa, xb = xa0 + (xb0 - xa0) * k / n, xa0 + (xb0 - xa0) * (k + 1) / n
        ha, hb = lift / cp + rise + 0.006 * rj[k, 0], lift / cp + rise + 0.006 * rj[k, 1]
        A, B = V(xa, bed(xa, Ls, 1)[1] + ha, 0), V(xb, bed(xb, Ls, 1)[1] + hb, 0)
        ua, ub = (0.45 * (k % 6) + 0.004, 0.45 * (k % 6 + 1) - 0.004) if n > 2 else (0.004, rg.wm - 0.004)
        for side in (1, -1):
            wa, wb = bed(xa, Ls - drop, side, lift + 0.016 + 0.3 * 0.006 * rj[k, 0]), bed(xb, Ls - drop, side, lift + 0.016 + 0.3 * 0.006 * rj[k, 1])
            v0, v1 = (0.0, rg.hm / 2) if side > 0 else (rg.hm, rg.hm / 2)
            m.poly([wa, wb, B, A], [rg.uv(ua, v0), rg.uv(ub, v0), rg.uv(ub, v1), rg.uv(ua, v1)], (0, cp, side * sp))
            dn = V(0, -0.02 * cp, -side * 0.02 * sp)
            m.poly([wa + dn, wb + dn, wb, wa], [rg.uv(ua, v0), rg.uv(ub, v0), rg.uv(ub, abs(v0 - 0.02)), rg.uv(ua, abs(v0 - 0.02))], (0, -sp, side * cp))
    for x, g in ((xa0, -1), (xb0, 1)):
        top, low = V(x, bed(x, Ls, 1)[1] + lift / cp + rise, 0), bed(x, Ls, 1, 0.0)
        for side in (1, -1):
            ct_flat(m, cap, [bed(x, Ls - drop, side, lift + 0.016), top, low], (g, 0, 0))


def flashing(m, ld, ytop, xa, xb, zs, faces):
    """Lead (or zinc) where a roof meets a stack that stands across its ridge, xa..xb by +-zs: a band along each
    cheek, raking up to the ridge on the faces [(x, outward sign)]. ytop(z): the slates' top at z."""
    ya, yb = ytop(zs), ytop(0.0)
    for s in (1, -1):
        z = s * (zs + 0.008)
        m.quad(ld, (xa - 0.008, ya - 0.03, z), (xb + 0.008, ya - 0.03, z), (xb + 0.008, ya + 0.13, z), (xa - 0.008, ya + 0.13, z), (0, 0, s))
        for x, g in faces:
            xf = x + g * 0.008
            ct_flat(m, ld, [(xf, ya - 0.03, z), (xf, yb - 0.03, 0), (xf, yb + 0.15, 0), (xf, ya + 0.13, z)], (g, 0, 0))


def ladder(m, reg, a, b, up, w=0.36, rung=0.3, rail=(0.035, 0.06), n_rungs=None):
    """A ladder from a to b (the middle of its foot and head), its rungs across `up` x (b - a)."""
    a, b = V(*a), V(*b)
    t = unit(b - a)
    s = unit(np.cross(t, V(*up)))
    for g in (-1, 1):
        m.beam(reg, a + s * g * w / 2, b + s * g * w / 2, rail[0], rail[1], up=up, caps=(True, True))
    ln = np.linalg.norm(b - a)
    n = n_rungs or int(ln / rung)
    for k in range(n):
        p = a + t * ln * (k + 0.7) / (n + 0.4)
        m.beam(reg, p - s * w / 2, p + s * w / 2, 0.03, 0.03, up=up, caps=(False, False))


# ----------------------------------------------------------------------------------------------
# croft: a Dartmoor longhouse-cottage. The dwelling x0..xs, the shippon xs..x1 under a lower roof.
# ----------------------------------------------------------------------------------------------
CR = dict(x0=-3.15, x1=4.75, xs=2.0, hz=2.0, y2=2.3, y2s=2.0, pitch=math.radians(42), over=0.19, verge=0.06, rb=0.05, rev=0.32,
          course=0.15, sag=0.08, tar=0.3, qp=0.022, quoin=(0.34, 0.52, 0.3), stack=(0.55, 0.45, 5.0))
CR_W, CR_D, CR_US = CR["x1"] - CR["x0"], 2 * CR["hz"], CR["xs"] - CR["x0"]
CR_FRONT = [("win", 0.95, 0.95, 1.7, 1.85), ("door", 2.7, 0.1, 3.6, 1.95), ("win", 4.0, 1.0, 4.7, 1.85), ("byre", 6.05, 0.05, 7.1, 1.74)]
CR_BACK = [("slit", 1.25, 1.05, 1.47, 1.55), ("win", 3.45, 1.05, 4.15, 1.8), ("win", 6.15, 1.05, 6.85, 1.8)]
CR_GW = [("win", 2.75, 1.1, 3.3, 1.8)]
CR_GE = [("hatch", 1.55, 2.1, 2.45, 3.0)]
CR_PANES = (2, 3)
CR_FW, CR_MW = 0.05, 0.022
CR_STONE = [rgb(150, 146, 136), rgb(130, 126, 120), rgb(166, 160, 146), rgb(118, 114, 108), rgb(148, 136, 118), rgb(158, 154, 144), rgb(138, 130, 116)]
CR_MORTAR = rgb(150, 142, 124)
CR_WASH = dict(wash=rgb(234, 230, 218))
CR_ALGAE = rgb(92, 108, 58)
CR_DOOR = (rgb(38, 70, 108), rgb(84, 122, 160))
CR_BYRE = (rgb(52, 44, 38), rgb(112, 100, 88))
CR_HALF = 0.98  # the half door's height


def cr_wall(L, W, opens, top, washed, seed, gable=None):
    """A croft wall's elevation. top(X): the wall's height there; washed: (u0, u1) of the lime-washed length (or
    None); gable: the height of the eaves, where the wall is a gable (its roofline shadowed)."""
    c = CR
    one = np.ones_like(L.hgt)
    st, sm = stonework(L, 0.2, 0.4, CR_STONE, CR_MORTAR, joint=0.014, r=0.04, bulge=0.02, jh=0.45, jw=0.55, wob=0.014, tone=0.11)
    L.mat(one, st)
    L.ao = 0.6 + 0.4 * sm
    # The grounders: the biggest stones along the foot.
    P = Layer(L.wm, 0.44, L.ppm, seed + 50)
    pt, pm = stonework(P, 0.44, 0.82, [k * 0.9 for k in CR_STONE], CR_MORTAR * 0.8, joint=0.02, r=0.07, bulge=0.03, jh=0.0, jw=0.4, wob=0.02, tone=0.12)
    P.mat(np.ones_like(P.hgt), pt)
    P.ao = 0.6 + 0.4 * pm
    ct_paste(L, P, 0.0, 0.0)
    sm[L.h - P.h:] = pm
    # Granite quoins up the corners, long and short; a lintel over each opening, a slate sill under each window.
    qh, qa, qb = c["quoin"]
    k = np.floor(L.Y / qh)
    f = L.Y / qh - k
    ql = np.where((k + (1 if gable else 0)) % 2 == 0, qa, qb)
    tp = top(L.X)
    qm = np.maximum(smoothstep(0.004, -0.004, L.X - ql), smoothstep(0.004, -0.004, W - ql - L.X)) * (L.Y < (gable or tp) - 0.02)
    bb.ct_dressed(L, qm, 0.93, 0.02)
    L.col = L.col * (1 + qm * 0.06 * np.sin(k * 7.3))[..., None]
    L.shade(qm * (1 - smoothstep(0.0, 0.014, np.minimum(f, 1 - f) * qh)), 0.45)
    dm = qm
    for kind, x0, y0, x1, y1 in opens:
        if kind == "slit":
            dr = L.rect(x0 - 0.12, y1, x1 + 0.12, y1 + 0.16, 0.6)
        else:
            dr = L.rect(x0 - 0.2, y1, x1 + 0.2, y1 + (0.2 if kind in ("door", "byre") else 0.17), 0.6)
        bb.ct_dressed(L, dr, 0.95, 0.022)
        dm = np.maximum(dm, dr)
    L.col = L.col * (1 + 0.08 * L.noise(1.6) + 0.05 * streaks(L, 0.07, 1.4))[..., None]
    L.tint(smoothstep(0.4, 1.4, L.noise(1.2, beta=2.2)), rgb(100, 96, 88), 0.3)
    L.tint(smoothstep(0.9, 1.7, L.noise(0.12, beta=1.3)) * sm, rgb(196, 198, 180), 0.5)  # the moor's grey lichen on bare stone
    L.tint(smoothstep(1.3, 1.9, L.noise(0.06, beta=1.0)) * sm, rgb(200, 168, 70), 0.5)
    L.tint(smoothstep(0.5, 1.5, L.noise(0.5, beta=2.0)) * smoothstep(0.9, 0.1, L.Y), CR_ALGAE, 0.35)
    if washed:
        bare = (L.col.copy(), L.hgt.copy(), L.rough.copy())
        bb.ct_wash(L, sm, CR_WASH, c["tar"], dm)
        bb.ct_tar(L, CR_WASH, c["tar"])
        wm = smoothstep(-0.05, 0.05, L.X - washed[0] + 0.03 * L.noise(0.3)) * smoothstep(-0.05, 0.05, washed[1] - L.X + 0.03 * L.noise(0.3))
        L.col, L.hgt, L.rough = mix(bare[0], L.col, wm), mix(bare[1], L.hgt, wm), mix(bare[2], L.rough, wm)
    else:
        wm = np.zeros_like(L.hgt)
    if gable:
        roofline = gable + (c["hz"] - np.abs(L.X - c["hz"])) * math.tan(c["pitch"])
        L.shade(smoothstep(0.3, 0.0, roofline - L.Y) * (np.abs(L.X - c["hz"]) > 0.5), 0.35, 0.45)
        L.tint(np.exp(-((L.X - c["hz"]) / 0.5) ** 2) * smoothstep(gable + 0.2, gable + 1.6, L.Y) * smoothstep(0.0, 1.0, streaks(L, 0.06, 1.0)), rgb(60, 56, 52), 0.3)  # under the stack
    else:
        L.shade(smoothstep(0.45, 0.0, tp - L.Y), 0.45, 0.5)
    for i, (kind, x0, y0, x1, y1) in enumerate(opens):
        if kind == "door":
            dk, lt = CR_DOOR
            L.put(L.rect(x0, y0, x1, y1, 0.6), np.asarray(dk, np.float32) * 0.8 * (1 + 0.08 * L.noise(0.02, 0.4, 1.2))[..., None], 0.004, 0.6, 0.9)
            plank_door(L, x0 + 0.06, y0, x1 - 0.06, y1 - 0.06, dk, lt, 0.156, seed=seed + i)
            L.tint(L.rect(x0, y0, x1, y0 + 0.5, 6.0) * smoothstep(0.0, 1.2, L.noise(0.2, beta=1.5)), rgb(120, 116, 104), 0.45)  # the paint going at its foot
        elif kind == "byre":  # the half door: the lower leaf shut, the dark of the shippon over it
            dk, lt = CR_BYRE
            L.put(L.rect(x0, y0, x1, y1, 0.6), rgb(13, 11, 10), -0.02, 0.95, 0.4)
            L.tint(L.rect(x0 + 0.1, y0, x1 - 0.1, y0 + CR_HALF + 0.5, 12.0) * smoothstep(0.2, 1.4, L.noise(0.3, beta=1.6)), rgb(120, 100, 60), 0.16)  # straw, somewhere in there
            plank_door(L, x0 + 0.04, y0, x1 - 0.04, y0 + CR_HALF, dk, lt, 0.17, ledges=True, grey=0.5, cgrey=rgb(128, 124, 116), seed=seed + i)
        elif kind == "hatch":
            plank_door(L, x0, y0, x1, y1, CR_BYRE[0], CR_BYRE[1], 0.15, ledges=True, grey=0.6, cgrey=rgb(132, 128, 120), seed=seed + i)
        elif kind == "slit":
            L.put(L.rect(x0, y0, x1, y1, 0.6), rgb(12, 11, 10), -0.02, 0.95, 0.4)
        else:
            sl = L.rect(x0 - 0.09, y0 - 0.105, x1 + 0.09, y0, 0.6)  # the sill: a slab of slate
            L.put(sl, rgb(86, 90, 98) * (1 + 0.08 * L.noise(0.3, 0.02, 1.3))[..., None], 0.018, 0.7, 1.0)
            L.shade(np.clip(blur(sl, 1.5) - sl, 0, 1) * 2, 0.3)
            run = L.rect(x0 - 0.12, y0 - 0.95, x1 + 0.12, y0 - 0.1, 4.0) * smoothstep(-0.2, 0.9, streaks(L, 0.05, 0.9)) * smoothstep(y0 - 1.0, y0 - 0.1, L.Y)
            L.tint(run, CR_ALGAE * 0.9, 0.3)
            for xe in (x0 - 0.09, x1 + 0.09):
                L.tint(L.rect(xe - 0.035, y0 - 0.75, xe + 0.035, y0 - 0.1, 3.0) * smoothstep(y0 - 0.8, y0 - 0.2, L.Y), rgb(70, 72, 56), 0.35)
            window(L, x0, y0, x1, y1, rgb(232, 228, 216), CR_FW, CR_PANES[0], CR_PANES[1], CR_MW, curtain=rgb(214, 204, 184), sky=0.85)
    foot(L, rgb(88, 78, 58), 0.5, 0.45, CR_ALGAE)
    L.tint((1 - wm) * smoothstep(0.1, 1.0, L.noise(0.35, beta=1.8)) * smoothstep(0.7, 0.05, L.Y), CR_ALGAE, 0.35)


def croft_paint(atl):
    c = CR
    tn = math.tan(c["pitch"])
    y2, y2s, us = c["y2"], c["y2s"], CR_US
    L = Layer(CR_W, y2 + 0.03, 94, 401)
    cr_wall(L, CR_W, CR_FRONT, lambda X: np.where(X > us, y2s, y2), (-1.0, us), 410)
    for x, tp, ln, wd in ((0.42, 2.1, 1.9, 0.26),):  # where the downpipe sweats
        L.tint(L.rect(x - wd / 2, tp - ln, x + wd / 2, tp, 7.0) * smoothstep(-0.5, 0.8, streaks(L, 0.035, 0.8)), CR_ALGAE * 0.8, 0.45)
    atl.add("front", L)
    L = Layer(CR_W, y2 + 0.03, 77, 402)
    cr_wall(L, CR_W, CR_BACK, lambda X: np.where(X < CR_W - us, y2s, y2), (CR_W - us, 99.0), 420)
    atl.add("back", L)
    L = Layer(CR_D, y2 + c["hz"] * tn + 0.03, 94, 403)
    cr_wall(L, CR_D, CR_GW, lambda X: y2 + 0 * X, (-1.0, 99.0), 430, gable=y2)
    atl.add("gw", L)
    L = Layer(CR_D, y2s + c["hz"] * tn + 0.03, 94, 404)
    cr_wall(L, CR_D, CR_GE, lambda X: y2s + 0 * X, None, 440, gable=y2s)
    atl.add("ge", L)
    # Below the ground line: the grounders going on down, damp and earthy.
    L = Layer(CR_W + 0.1, FOOT, 64, 405)
    ft, fm = stonework(L, 0.4, 0.8, [k * 0.78 for k in CR_STONE], CR_MORTAR * 0.72, joint=0.02, r=0.06, bulge=0.028, jh=0.0, jw=0.35, wob=0.014, tone=0.12)
    L.mat(np.ones_like(L.hgt), ft)
    L.ao = 0.6 + 0.4 * fm
    L.tint(smoothstep(0.85, 0.2, L.Y + 0.15 * L.noise(0.5)), rgb(72, 60, 42), 0.6)
    L.tint(smoothstep(0.2, 1.1, L.noise(0.4, beta=1.8)) * smoothstep(0.35, 0.8, L.Y), CR_ALGAE, 0.4)
    L.shade(np.ones_like(L.hgt), 0.12)
    atl.add("footing", L)
    # Scantle slate: small slates of random widths in close courses, bedded and patched with cement slurry gone
    # grey, yellow with the lichen of the coast and the moor; moss in the laps low down.
    Ls = (c["hz"] + c["over"]) / math.cos(c["pitch"])
    L = Layer(us + 2 * c["verge"] + 0.04, Ls + 0.02, 90, 406)
    slates = [rgb(92, 97, 102), rgb(82, 88, 94), rgb(102, 106, 108), rgb(88, 90, 98), rgb(76, 82, 86), rgb(110, 108, 104)]
    L.mat(np.ones_like(L.hgt), tiles(L, c["course"], 0.17, slates, 0.009, 0.004, 0.45, 0.09, 0.006))
    L.rough = L.rough * 0.82
    L.col = L.col * (1 + 0.08 * L.noise(1.5) + 0.07 * streaks(L, 0.08, 1.6))[..., None]
    slurry = smoothstep(0.55, 1.1, L.noise(0.9, beta=2.4) + 0.3 * L.noise(0.12, beta=1.4) + 0.5 * smoothstep(L.hm - 0.9, L.hm, L.Y))
    L.col = mix(L.col, rgb(150, 150, 142) * (1 + 0.05 * L.noise(0.05, beta=1.0))[..., None] * (L.col.mean(-1, keepdims=True) / 0.36) ** 0.5, 0.75 * slurry)
    L.hgt = L.hgt * (1 - 0.45 * slurry)
    L.rough = L.rough * (1 - slurry) + 0.9 * slurry
    L.tint(smoothstep(0.9, 1.7, L.noise(0.08, beta=1.2)), rgb(176, 176, 150), 0.5)
    xa = smoothstep(0.85, 1.25, 0.8 * L.noise(0.3, beta=2.0) + 0.5 * L.noise(0.05, beta=1.0) + 0.5 * smoothstep(0.0, L.hm, L.Y) - 0.2)
    L.tint(xa * (0.5 + 0.5 * (L.noise(0.02, beta=0.5) > -0.2)), mix(rgb(210, 150, 40), rgb(228, 186, 60), np.clip(0.5 + 0.5 * L.noise(0.03, beta=0.8), 0, 1)), 0.75)
    moss = smoothstep(0.6, 1.3, L.noise(0.5) + 0.4 * L.noise(0.06, beta=1.3) + 0.9 * smoothstep(1.0, 0.0, L.Y) - 0.4)
    L.tint(moss, rgb(86, 100, 48), 0.6)
    L.hgt = L.hgt + 0.007 * moss
    atl.add("roof", L)
    L = Layer(1.0, 1.55, 90, 407)  # the stacks: smaller granite, sooted at the top
    bk, bm = stonework(L, 0.15, 0.3, CR_STONE, CR_MORTAR, joint=0.012, r=0.025, bulge=0.014, jh=0.3, jw=0.4, wob=0.008, tone=0.1)
    L.mat(np.ones_like(L.hgt), bk)
    L.ao = 0.65 + 0.35 * bm
    L.col = L.col * (1 + 0.06 * L.noise(0.8) + 0.05 * streaks(L, 0.06, 1.2))[..., None]
    L.tint(smoothstep(0.2, 1.2, L.noise(0.25, beta=1.4)) * smoothstep(1.4, 0.4, L.Y), rgb(206, 172, 66), 0.5)
    L.tint(smoothstep(0.6, 1.5, L.noise(0.1, beta=1.3)), rgb(190, 192, 174), 0.4)
    L.tint(smoothstep(0.95, 1.55, L.Y + 0.15 * L.noise(0.3)), rgb(40, 36, 34), 0.55)
    atl.add("stack", L)
    L = Layer(0.5, 0.74, 72, 408)  # a pot: u up it, v round it
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(176, 96, 60), rgb(146, 78, 52), 0.3, 0.002, 0.002))
    L.tint(smoothstep(0.2, 0.5, L.X + 0.05 * L.noise(0.1)), rgb(44, 38, 36), 0.65)
    atl.add("pot", L)
    L = Layer(0.26, 0.26, 72, 409)
    d = np.hypot(L.X - 0.13, L.Y - 0.13)
    L.put(np.ones_like(L.hgt), rgb(124, 70, 50), 0.0, 0.85)
    L.put(smoothstep(0.1, 0.085, d), rgb(10, 9, 9), -0.02, 0.95, 0.3)
    atl.add("pottop", L)
    L = Layer(2.4, 0.5, 60, 411)  # fascia and soffit boards, tarred black, the tar going
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.17, rgb(26, 26, 28), rgb(54, 54, 56), 0.006, tone=0.15)[0])
    L.tint(smoothstep(0.9, 1.7, L.noise(0.3, 0.03, 1.4)), rgb(120, 114, 104), 0.5)
    L.rough = L.rough * 0.8
    atl.add("fascia", L)
    L = Layer(1.6, 0.26, 72, 412)  # weathered ash and oak: the ladder
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.13, rgb(70, 56, 42), rgb(140, 116, 86), 0.002, 0.5, rgb(142, 136, 126), 0.2, depth=0.002)[0])
    atl.add("wood", L)
    L = Layer(2.0, 0.24, 60, 413)  # cast iron, rusting
    metal(L, rgb(30, 32, 34), rgb(54, 56, 58), rust=rgb(120, 66, 40))
    atl.add("iron", L)
    L = Layer(1.2, 0.5, 64, 414)  # galvanised: the churn
    metal(L, rgb(120, 126, 130), rgb(168, 172, 174), rust=rgb(130, 90, 60), bloom=rgb(200, 204, 206))
    L.rough = L.rough * 0 + 0.42
    atl.add("zinc", L)
    L = Layer(2.7, 0.44, 68, 415)
    ridge_paint(L, rgb(134, 82, 64), rgb(102, 68, 58), rgb(78, 72, 76), rgb(170, 162, 146), rgb(214, 176, 60), rgb(86, 100, 48))
    atl.add("ridge", L)
    L = Layer(1.6, 0.56, 72, 416)  # dressed granite: reveals, the trough, the mounting block, the doorstep
    L.mat(np.ones_like(L.hgt), plaster(L, bb.DRESSED * 0.92, bb.DRESSED * 0.74, 0.4, 0.004, 0.005))
    L.col = L.col * (1 - 0.08 * (L.noise(0.008, beta=0.2) > 1.5))[..., None]
    L.tint(smoothstep(0.7, 1.6, L.noise(0.12, beta=1.3)), rgb(196, 198, 180), 0.45)
    L.tint(smoothstep(0.5, 1.4, L.noise(0.3, beta=1.8)) * smoothstep(0.3, 0.0, L.Y), CR_ALGAE, 0.4)
    atl.add("stone", L)
    L = Layer(1.2, 0.5, 72, 417)  # the reveals of a lime-washed opening
    L.mat(np.ones_like(L.hgt), plaster(L, CR_WASH["wash"] * 0.98, CR_WASH["wash"] * 0.86, 0.4, 0.004, 0.006))
    L.tint(smoothstep(0.4, 1.5, L.noise(0.3, beta=1.8)), rgb(150, 146, 130), 0.3)
    atl.add("reveal", L)
    L = Layer(0.8, 0.3, 60, 418)
    metal(L, rgb(96, 100, 108), rgb(140, 144, 150), bloom=rgb(196, 198, 200))
    atl.add("lead", L)
    L = Layer(0.8, 0.22, 60, 419)
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(170, 164, 148), rgb(136, 130, 118), 0.2, 0.004, 0.004))
    L.tint(smoothstep(0.3, 1.3, L.noise(0.1, beta=1.3)), rgb(206, 172, 66), 0.35)
    atl.add("mortar", L)
    L = Layer(1.0, 0.085, 90, 421)  # a slate's edge
    n1 = L.noise(0.5, 0.006, 1.2)
    L.put(np.ones_like(L.hgt), mix(rgb(44, 47, 52), rgb(92, 96, 102), np.clip(0.45 + 0.35 * n1, 0, 1)), 0.001 * n1, 0.7)
    atl.add("sedge", L)
    L = Layer(0.7, 0.5, 64, 422)  # a slate's face: the drip courses, the slates over the flue
    n1 = L.noise(0.4, 0.05, 1.6)
    L.put(np.ones_like(L.hgt), mix(rgb(70, 75, 82), rgb(104, 108, 112), np.clip(0.5 + 0.3 * n1, 0, 1)), 0.0015 * n1, 0.6)
    L.tint(smoothstep(0.6, 1.4, L.noise(0.08, beta=1.2)), rgb(206, 172, 66), 0.5)
    atl.add("slate", L)
    L = Layer(1.0, 0.4, 60, 423)  # in the gutter; the trough's water
    L.put(np.ones_like(L.hgt), mix(rgb(14, 17, 16), rgb(40, 46, 40), np.clip(0.4 + 0.4 * L.noise(0.2, beta=1.6), 0, 1)), 0.0, 0.12, 0.6)
    L.tint(smoothstep(0.9, 1.6, L.noise(0.05, beta=1.0)), rgb(86, 110, 50), 0.6)  # duckweed
    atl.add("trough", L)
    atl.add("weeds", grass_card(rgb(84, 104, 46), rgb(150, 150, 80), 424))


def croft_build(R, mid=False):
    c = CR
    m = Mesh(41)
    full = not mid
    x0, x1, xs, hz, y2, y2s = c["x0"], c["x1"], c["xs"], c["hz"], c["y2"], c["y2s"]
    tn, cp, sp = math.tan(c["pitch"]), math.cos(c["pitch"]), math.sin(c["pitch"])
    W, D, us, rev, qp = CR_W, CR_D, CR_US, c["rev"], c["qp"]
    st, ir, fg, rv = R["stone"], R["iron"], R["footing"], R["reveal"]
    walls = ((R["front"], (x0, 0, hz), (1, 0, 0), (0, 0, 1), W, CR_FRONT, [(0, us, y2), (us, W, y2s)], None, True),
             (R["back"], (x1, 0, -hz), (-1, 0, 0), (0, 0, -1), W, CR_BACK, [(0, W - us, y2s), (W - us, W, y2)], None, True),
             (R["gw"], (x0, 0, -hz), (0, 0, 1), (-1, 0, 0), D, CR_GW, [(0, D, y2)], y2, True),
             (R["ge"], (x1, 0, hz), (0, 0, -1), (1, 0, 0), D, CR_GE, [(0, D, y2s)], y2s, False))
    for reg, o, ud, nd, wd, opens, parts, gable, washed in walls:
        w = Wall(m, reg, o, ud, nd)
        for ua, ub, top in parts:
            poly = [(ua, 0), (ub, 0), (ub, top), (wd / 2, top + hz * tn), (ua, top)] if gable else [(ua, 0), (ub, 0), (ub, top), (ua, top)]
            w.fill(poly, [q[1:] for q in opens if q[1] >= ua - 1e-6 and q[3] <= ub + 1e-6])
        m.quad(fg, w.P(0, -FOOT, 0), w.P(wd, -FOOT, 0), w.P(wd, 0, 0), w.P(0, 0, 0), nd, rnd=False, u0=0.0, v0=0.0)
        if full:  # the quoins, each standing a little proud
            qh, qa, qb = c["quoin"]
            for end in (0, 1):
                top = parts[0][2] if end == 0 else parts[-1][2]
                for k in range(int(math.ceil((top - 0.02) / qh))):
                    v0, v1, long = k * qh, min((k + 1) * qh, top - 0.02), (k + (1 if gable else 0)) % 2 == 0
                    ql, tb = (qa, "tb") if long else (qb, "")
                    if not long and not gable:
                        continue
                    if end == 0:
                        w.ebox(0 if gable else -qp, v0, ql, v1, qp, sides="r" + tb)
                    else:
                        w.ebox(wd - ql, v0, wd if gable else wd + qp, v1, qp, sides="l" + tb)
        for kind, u0, v0, u1, v1 in opens:
            rr = rv if (washed and kind in ("door", "win")) else st
            if kind == "hatch":
                w.opening(u0, v0, u1, v1, 0.12, st)
            elif kind == "byre":
                w.opening(u0, v0, u1, v1, 0.42, st)
                w.ebox(u0 + 0.04, v0, u1 - 0.04, v0 + CR_HALF, -0.14, -0.42, "t")
            elif kind == "slit":
                w.opening(u0, v0, u1, v1, 0.4, st)
            else:
                w.opening(u0, v0, u1, v1, rev, rr)
            if not full:
                continue
            lh = 0.16 if kind == "slit" else (0.2 if kind in ("door", "byre") else 0.17)
            lw = 0.12 if kind == "slit" else 0.2
            w.ebox(u0 - lw, v1, u1 + lw, v1 + lh, qp)
            if kind == "win":
                bb.ct_sill(m, w, R["slate"], u0, v0, u1)
                frame(w, u0, v0, u1, v1, rev, CR_PANES[0], CR_PANES[1], CR_FW, CR_MW)
            elif kind == "door":
                b = -rev
                w.ebox(u0, v0, u0 + 0.06, v1, b + 0.05, b, "r")
                w.ebox(u1 - 0.06, v0, u1, v1, b + 0.05, b, "l")
                w.ebox(u0 + 0.06, v1 - 0.06, u1 - 0.06, v1, b + 0.05, b, "b")
                m.box(ir, w.P(u1 - 0.18, 1.0, b), w.P(u1 - 0.15, 1.12, b + 0.03), "y", skip="-z")
    # The dwelling's gable over the shippon's roof.
    w = Wall(m, R["gw"], (xs, 0, hz), (0, 0, -1), (1, 0, 0))
    w.fill([(0, y2s - 0.25), (D, y2s - 0.25), (D, y2), (D / 2, y2 + hz * tn), (0, y2)])
    # The roofs: the dwelling's sagging between its gables, the shippon's lower.
    over, verge, cs, rb, t0, lap = c["over"], c["verge"], c["course"], c["rb"], 0.012, 0.015
    zt = hz + over
    rf, sg_, fa = R["roof"], R["sedge"], R["fascia"]
    xm, hl = (x0 + xs) / 2, (xs - x0) / 2
    sag = lambda x, t: c["sag"] * max(0.0, 1 - ((x - xm) / hl) ** 2) * t ** 1.3  # noqa: E731
    beds = []
    for (la, lb, yw, sg, cols, u0, sd) in ((x0 - verge, xs + verge, y2, sag, 9, 0.0, 77), (xs, x1 + verge, y2s, None, 4, 1.1, 79)):
        xs_ = [la, lb] if mid else [float(v) for v in np.linspace(la, lb, cols + 1)]
        bed, Ls, nc = course_roof(m, rf, sg_, la, lb, zt, yw + rb - over * tn, c["pitch"], cs, xs_, sg, sd, 3 if mid else 1, u0, lap, t0,
                                  verge=(la < xs, True))
        beds.append((bed, Ls))
        bedz = lambda z, yw=yw: yw + rb + (hz - z) * tn  # noqa: E731
        ga, gb = (x0, xs) if la < xs else (xs, x1)
        for side in (1, -1):
            for x, g in ((la, -1), (lb, 1)):  # the verge's fillet of mortar on the gable
                if x == xs and g < 0:
                    continue
                xw = ga if g < 0 else gb
                dw = V(0, -(rb + 0.03), 0)
                m.quad(R["mortar"], bed(xw, 0, side) + dw, bed(xw, Ls, side) + dw, bed(x - g * 0.008, Ls, side, -0.035), bed(x - g * 0.008, 0, side, -0.035), (g, -1, 0))
            zf = hz + 0.14
            yft = bedz(zf) - 0.004
            yfb = yft - 0.15
            m.quad(fa, (la, yfb, side * zf), (lb, yfb, side * zf), (lb, yft, side * zf), (la, yft, side * zf), (0, 0, side))
            m.quad(fa, (la, yfb, side * hz), (lb, yfb, side * hz), (lb, yfb, side * zf), (la, yfb, side * zf), (0, -1, 0))
            m.quad(sg_, (la, yft, side * zf), (lb, yft, side * zf), bed(lb, 0, side, -0.012), bed(la, 0, side, -0.012), (0, -1, 0))
            for x, g in ((la, -1), (lb, 1)):
                ct_flat(m, fa, [(x, yfb, side * hz), (x, yfb, side * zf), (x, yft - 0.05, side * zf), (x, bedz(hz) - 0.05, side * hz)], (g, 0, 0))
            if la < xs:  # the dwelling's gutter, and its downpipe
                zg, yg, fall = zf + 0.07, yft - 0.08, 0.02
                a, b = ((lb + 0.03, yg, zg), (la - 0.03, yg - fall, zg)) if side > 0 else ((la - 0.03, yg, -zg), (lb + 0.03, yg - fall, -zg))
                ct_gutter(m, R, a, b, (0, 0, side), n=6 if full else 3, brackets=6 if full else 0)
                xp = x0 + 0.42 if side > 0 else xs - 0.4
                zw, yo = hz + 0.06, yg - fall - 0.05
                if full:
                    ct_pipe(m, ir, [(xp, yo, side * zg), (xp, yo - 0.12, side * zg), (xp, yo - 0.34, side * zw), (xp, 0.26, side * zw), (xp, 0.16, side * (zw + 0.03)), (xp, 0.09, side * (zw + 0.13))], 0.036, 8)
                    for y in (1.75, 0.6):
                        m.cyl(ir, (xp, y - 0.025, side * zw), (xp, y + 0.025, side * zw), 0.046, 0.046, 8, caps=(True, True), ref=(1, 0, 0))
                    m.box(st, (xp - 0.2, -0.3, side * (hz + 0.21) - 0.21), (xp + 0.2, 0.035, side * (hz + 0.21) + 0.21), "x", skip="-y")
                else:
                    m.beam(ir, (xp, yo, side * zg), (xp, yo - 0.34, side * zw), 0.07, 0.07, up=(1, 0, 0), caps=(False, False))
                    m.beam(ir, (xp, yo - 0.32, side * zw), (xp, 0.1, side * zw), 0.07, 0.07, up=(0, 0, 1), caps=(False, False))
    sw, sz, ytop = c["stack"]
    (bed, Ls), (bed2, Ls2) = beds
    ridge_run(m, R["ridge"], R["mortar"], bed, Ls, c["pitch"], x0 + sw - 0.02, xs - sw + 0.02, 9 if full else 2, t0 + lap, full, 78)
    ridge_run(m, R["ridge"], R["mortar"], bed2, Ls2, c["pitch"], xs - 0.01, x1 + verge + 0.01, 6 if full else 2, t0 + lap, full, 80)
    # The stacks, one on each gable of the dwelling, standing a little proud of it: granite, two drip courses
    # of slate, a weathered top; a pot on one, two slates leant together over the other's flue.
    sk, sl = R["stack"], R["slate"]
    ysl = lambda z: y2 + rb + (hz - abs(z)) * tn + (t0 + lap) / cp  # noqa: E731
    for xa, xb, face, kind in ((x0 - 0.07, x0 + sw, (x0 + sw, 1), "pot"), (xs - sw, xs + 0.07, (xs - sw, -1), "slates")):
        yb = ysl(sz) - 0.32
        m.box(sk, (xa, yb, -sz), (xb, ytop, sz), None, end=st, skip="+y")
        for y, pr in ((ysl(0) + 0.22, 0.06), (ytop - 0.14, 0.05)) if full else ((ytop - 0.14, 0.05),):
            m.box(sg_, (xa - pr, y, -sz - pr), (xb + pr, y + 0.03, sz + pr), "x", end=sg_)
            m.quad(sl, (xa - pr, y + 0.03, sz + pr), (xb + pr, y + 0.03, sz + pr), (xb + pr, y + 0.03, -sz - pr), (xa - pr, y + 0.03, -sz - pr), UP, fit=True)
        xc = (xa + xb) / 2
        fl = [V(xa, ytop, -sz), V(xb, ytop, -sz), V(xb, ytop, sz), V(xa, ytop, sz)]
        tp = [V(xc - 0.14, ytop + 0.07, -0.2), V(xc + 0.14, ytop + 0.07, -0.2), V(xc + 0.14, ytop + 0.07, 0.2), V(xc - 0.14, ytop + 0.07, 0.2)]
        for i in range(4):
            j = (i + 1) % 4
            ct_flat(m, R["mortar"], [fl[i], fl[j], tp[j], tp[i]], (fl[i] + fl[j]) / 2 - V(xc, ytop - 0.3, 0))
        ct_flat(m, R["mortar"], tp, UP)
        if kind == "pot":
            a = V(xc, ytop + 0.05, 0.0)
            m.cyl(R["pot"], a, a + V(0.02, 0.42, 0.03), 0.115, 0.085, 9 if full else 5, end=R["pottop"], caps=(False, True), ref=(1, 0, 0))
        else:
            for s in (1, -1):
                p = [V(xc - 0.2, ytop + 0.06, s * 0.2), V(xc + 0.2, ytop + 0.06, s * 0.2), V(xc + 0.2, ytop + 0.4, s * 0.012), V(xc - 0.2, ytop + 0.4, s * 0.012)]
                ct_flat(m, sl, p, (0, 0.5, s))
                ct_flat(m, sl, [q - V(0, 0.02, s * 0.02) for q in p], (0, -0.5, -s))
        if full:
            flashing(m, R["lead"], ysl, xa, xb, sz, [face])
    if mid:
        return m
    # A granite doorstep; the trough by the shippon's door; a mounting block against the wall; a churn; the
    # ladder to the loft's hatch, hung along the back wall... no: stood against the shippon's gable.
    m.box(st, (-0.62, -0.4, hz), (0.62, 0.1, hz + 0.44), "x", skip="-y-z")
    tx0, tx1, tz0, tz1, th = 1.72, 2.74, hz + 0.03, hz + 0.5, 0.42
    m.box(st, (tx0, -0.3, tz0), (tx1, th, tz1), None, skip="-y+y")
    k = 0.07
    rim = [V(tx0, th, tz0), V(tx1, th, tz0), V(tx1, th, tz1), V(tx0, th, tz1)]
    inn = [V(tx0 + k, th, tz0 + k), V(tx1 - k, th, tz0 + k), V(tx1 - k, th, tz1 - k), V(tx0 + k, th, tz1 - k)]
    for i in range(4):
        j = (i + 1) % 4
        ct_flat(m, st, [rim[i], rim[j], inn[j], inn[i]], UP)
        ct_flat(m, st, [inn[i], inn[j], inn[j] - UP * 0.07, inn[i] - UP * 0.07], (inn[i] + inn[j]) / 2 * -1 + V(tx0 + tx1, 2 * th, tz0 + tz1) / 2)
    m.quad(R["trough"], inn[3] - UP * 0.07, inn[2] - UP * 0.07, inn[1] - UP * 0.07, inn[0] - UP * 0.07, UP, fit=True)
    for i, (xe, h) in enumerate(((-2.28, 0.26), (-2.56, 0.52), (-2.84, 0.78))):  # the mounting block: three steps of granite
        m.box(st, (x0 + 0.02, -0.3 if i == 0 else h - 0.27, hz + 0.01), (xe, h, hz + 0.62), None, end=st, skip="-y-z")
    cx_, cz_ = 0.95, hz + 0.3
    lathe(m, R["zinc"], [(0.15, 0.0), (0.16, 0.46), (0.1, 0.58), (0.1, 0.64), (0.125, 0.67)], 9, 1, at=(cx_, 0, cz_), fit=True)
    m.cyl(R["zinc"], (cx_, 0.67, cz_), (cx_, 0.7, cz_), 0.13, 0.13, 9, caps=(False, True), ref=(1, 0, 0))
    ladder(m, R["wood"], (x1 + 0.52, 0.0, 0.55), (x1 + 0.05, 2.3, 0.55), (1, 0.2, 0), w=0.38, rung=0.29)
    weeds(m, R["weeds"], [((-1.9, hz + 0.03), (-0.75, hz + 0.03), 0.0), ((2.95, hz + 0.03), (x1, hz + 0.03), 1.2),
                         ((x1 + 0.03, 1.9), (x1 + 0.03, -1.9), 0.0), ((x1 - 0.3, -hz - 0.03), (1.0, -hz - 0.03), 0.3), ((0.6, -hz - 0.03), (-2.1, -hz - 0.03), 0.0),
                         ((x0 - 0.03, -1.9), (x0 - 0.03, 0.6), 0.1), ((tx0 - 0.1, tz1 + 0.02), (tx1 + 0.1, tz1 + 0.02), 1.5)])
    return m


def croft_far(f):
    c = CR
    x0, x1, xs, hz, y2, y2s = c["x0"], c["x1"], c["xs"], c["hz"], c["y2"], c["y2s"]
    wash = f.group("wash", f.colour((x0 - 0.1, 0.4, -hz - 0.1), (xs - 0.1, 9, hz + 0.1)))
    stone = f.group("stone", f.colour((xs + 0.2, 0.2, -hz - 0.1), (x1 + 0.1, 9, hz + 0.1)))
    f.box(wash, (x0, -FOOT, -hz), (xs, y2, hz), "-y+y+x")
    f.box(stone, (xs, -FOOT, -hz), (x1, y2s, hz), "-y+y-x")
    slate = f.group("slate", f.colour(lo=(-9, y2s - 0.4, -9), ny=(0.5, 1)))
    eaves = f.group("eaves", f.colour(lo=(-9, y2s - 0.5, -9), ny=(-1, -0.5)))
    f.roof(slate, eaves, wash, "x", hz, c["over"], y2 + c["rb"], c["pitch"], x0 - c["verge"], xs + c["verge"], 0.07, x0, xs)
    f.roof(slate, eaves, stone, "x", hz, c["over"], y2s + c["rb"], c["pitch"], xs, x1 + c["verge"], 0.07, xs + 0.01, x1)
    sw, sz, ytop = c["stack"]
    stk = f.group("stack", f.colour((-9, 4.4, -0.6), (9, ytop + 0.1, 0.6)))
    f.box(stk, (x0 - 0.07, 3.6, -sz), (x0 + sw, ytop + 0.25, sz))
    f.box(stk, (xs - sw, 3.6, -sz), (xs + 0.07, ytop + 0.25, sz))


# ----------------------------------------------------------------------------------------------
# the croft's other plans, on the croft's own atlas (croft is the first plan, croft_1-3 these):
#     croft_1    a moorland cottage: the lime-washed dwelling alone, one stack, and a bare granite outshut
#                (lean-to) with the half door against one gable; built the other way round
#     croft_2    a farmhouse of two storeys, the upper windows tucked under the eaves, a granite string
#                between the storeys; the shippon stepping down from its gable as the croft's does
#     croft_3    a long house: twice the dwelling's length under one ridge, all lime-washed (the old shippon
#                taken into the house), a stack on one gable and one astride the ridge, a small gabled
#                granite porch over the door
# Their walls are pieces of the croft's own elevations: the washed length of the front and of the back, the
# two gables, the shippon's front; an upper storey is the same wall again, from above its tarred foot.
# ----------------------------------------------------------------------------------------------
CR_LD = 5.08  # the washed length of the front (from its left) and of the back (to its right), short of where the wash stops
CR_UB = CR_W - CR_LD
CR_PL = dict(storey=1.5, joint=2.15,  # croft_2: how much higher its eaves, where the upper wall starts
             lean=(1.48, 2.68, 2.0, math.radians(25)),  # croft_1's outshut: out from the gable, its depth, its eaves, the roof's pitch
             porch=(0.65, 0.85, 1.75))  # croft_3's porch: its half width, how far it stands out, its eaves


class XWall(Wall):
    """A Wall whose picture may be taken mirrored: the texel of (u, v) is then the region's (uoff - u, v + voff)."""

    def __init__(self, *a, flip=False, **kw):
        super().__init__(*a, **kw)
        self.flip = flip

    def T(self, u, v):
        return self.reg.uv(self.uoff - u if self.flip else u + self.uoff, v + self.voff)


def cr_turn(m, P, at, quarter):
    """Take P, built with its ridge along X, turned a quarter about Y and moved to `at`:
    quarter 1: its +X to +Z and its +Z to -X; -1: its +X to -Z and its +Z to +X."""
    at = V(*at)
    if quarter > 0:
        P.verts = [tuple(at + V(-z, y, x)) for x, y, z in P.verts]
        P.nrm = [[(-n[2], n[1], n[0]) for n in t] for t in P.nrm]
    else:
        P.verts = [tuple(at + V(z, y, -x)) for x, y, z in P.verts]
        P.nrm = [[(n[2], n[1], -n[0]) for n in t] for t in P.nrm]
    m.merge(P)


def cr_piece(m, R, full, key, o, ud, nd, poly, opens=(), uoff=0.0, voff=0.0, flip=False, washed=True, quoins=(), gable=False, fu0=None):
    """A piece of a croft wall: the convex polygon `poly` (in the wall's u, v) painted from the elevation `key`
    moved by (uoff, voff), or mirrored about uoff; opens: the elevation's openings that are in it (as painted);
    quoins: [(which end "l" / "r", the height in the elevation they stop at)]. Its footing, where it stands on the ground."""
    c = CR
    w = XWall(m, R[key], o, ud, nd, uoff=uoff, voff=voff, flip=flip)
    st, rv, rev, qp = R["stone"], R["reveal"], c["rev"], c["qp"]
    ow = [(k, uoff - u1, v0 - voff, uoff - u0, v1 - voff) if flip else (k, u0 - uoff, v0 - voff, u1 - uoff, v1 - voff) for k, u0, v0, u1, v1 in opens]
    w.fill(poly, [q[1:] for q in ow])
    ulo, uhi, vlo = min(p[0] for p in poly), max(p[0] for p in poly), min(p[1] for p in poly)
    if vlo == 0:
        m.quad(R["footing"], w.P(ulo, -FOOT, 0), w.P(uhi, -FOOT, 0), w.P(uhi, 0, 0), w.P(ulo, 0, 0), nd, rnd=False, u0=ulo if fu0 is None else fu0, v0=0.0)
    if full:
        qh, qa, qb = c["quoin"]
        for end, ttop in quoins:
            ue = ulo if end == "l" else uhi
            vhi = max(p[1] for p in poly if abs(p[0] - ue) < 1e-6)
            for k in range(int(math.ceil((ttop - 0.02) / qh))):
                v0, v1, long = max(k * qh - voff, vlo), min(min((k + 1) * qh, ttop - 0.02) - voff, vhi), (k + (1 if gable else 0)) % 2 == 0
                ql, tb = (qa, "tb") if long else (qb, "")
                if v1 - v0 < 0.05 or (not long and not gable):
                    continue
                if end == "l":
                    w.ebox(ulo if gable else ulo - qp, v0, ulo + ql, v1, qp, sides="r" + tb)
                else:
                    w.ebox(uhi - ql, v0, uhi if gable else uhi + qp, v1, qp, sides="l" + tb)
    for kind, u0, v0, u1, v1 in ow:
        rr = rv if (washed and kind in ("door", "win")) else st
        if kind == "hatch":
            w.opening(u0, v0, u1, v1, 0.12, st)
        elif kind == "byre":
            w.opening(u0, v0, u1, v1, 0.42, st)
            w.ebox(u0 + 0.04, v0, u1 - 0.04, v0 + CR_HALF, -0.14, -0.42, "t")
        elif kind == "slit":
            w.opening(u0, v0, u1, v1, 0.4, st)
        else:
            w.opening(u0, v0, u1, v1, rev, rr)
        if not full:
            continue
        lh = 0.16 if kind == "slit" else (0.2 if kind in ("door", "byre") else 0.17)
        lw = 0.12 if kind == "slit" else 0.2
        w.ebox(u0 - lw, v1, u1 + lw, v1 + lh, qp)
        if kind == "win":
            bb.ct_sill(m, w, R["slate"], u0, v0, u1)
            frame(w, u0, v0, u1, v1, rev, CR_PANES[0], CR_PANES[1], CR_FW, CR_MW)
        elif kind == "door":
            b = -rev
            w.ebox(u0, v0, u0 + 0.06, v1, b + 0.05, b, "r")
            w.ebox(u1 - 0.06, v0, u1, v1, b + 0.05, b, "l")
            w.ebox(u0 + 0.06, v1 - 0.06, u1 - 0.06, v1, b + 0.05, b, "b")
            m.box(R["iron"], w.P(u1 - 0.18, 1.0, b), w.P(u1 - 0.15, 1.12, b + 0.03), "y", skip="-z")
    return w


def cr_roof(m, R, mid, la, lb, ga, gb, yw, sag=None, cols=9, u0=0.0, seed=77, verge=(True, True), gutter=None):
    """A range's roof as croft_build lays it: its slates from la to lb over the walls ga..gb, `yw` high;
    verge: which ends are verges (bedded on the gable); gutter: {side: (from, to, which end is the low one
    (-1 / 1), the downpipe's x or None)}. Returns bed(x, s, side, lift) and the slope's length."""
    c = CR
    full = not mid
    hz, tn = c["hz"], math.tan(c["pitch"])
    over, cs, rb, t0, lap = c["over"], c["course"], c["rb"], 0.012, 0.015
    zt = hz + over
    rf, sg_, fa, ir, st = R["roof"], R["sedge"], R["fascia"], R["iron"], R["stone"]
    xs_ = [la, lb] if mid else [float(v) for v in np.linspace(la, lb, cols + 1)]
    bed, Ls, nc = course_roof(m, rf, sg_, la, lb, zt, yw + rb - over * tn, c["pitch"], cs, xs_, sag, seed, 3 if mid else 1, u0, lap, t0, verge=verge)
    bedz = lambda z: yw + rb + (hz - z) * tn  # noqa: E731
    for side in (1, -1):
        for x, g, xw, on in ((la, -1, ga, verge[0]), (lb, 1, gb, verge[1])):  # the verge's fillet of mortar on the gable
            if on:
                dw = V(0, -(rb + 0.03), 0)
                m.quad(R["mortar"], bed(xw, 0, side) + dw, bed(xw, Ls, side) + dw, bed(x - g * 0.008, Ls, side, -0.035), bed(x - g * 0.008, 0, side, -0.035), (g, -1, 0))
        zf = hz + 0.14
        yft = bedz(zf) - 0.004
        yfb = yft - 0.15
        m.quad(fa, (la, yfb, side * zf), (lb, yfb, side * zf), (lb, yft, side * zf), (la, yft, side * zf), (0, 0, side))
        m.quad(fa, (la, yfb, side * hz), (lb, yfb, side * hz), (lb, yfb, side * zf), (la, yfb, side * zf), (0, -1, 0))
        m.quad(sg_, (la, yft, side * zf), (lb, yft, side * zf), bed(lb, 0, side, -0.012), bed(la, 0, side, -0.012), (0, -1, 0))
        for x, g in ((la, -1), (lb, 1)):
            ct_flat(m, fa, [(x, yfb, side * hz), (x, yfb, side * zf), (x, yft - 0.05, side * zf), (x, bedz(hz) - 0.05, side * hz)], (g, 0, 0))
        if gutter and side in gutter:
            xl, xr, low, xp = gutter[side]
            zg, yg, fall = zf + 0.07, yft - 0.08, 0.02
            yl, yr = yg - (fall if low < 0 else 0.0), yg - (fall if low > 0 else 0.0)
            a, b = ((xr, yr, zg), (xl, yl, zg)) if side > 0 else ((xl, yl, -zg), (xr, yr, -zg))
            n = max(2, int(round((xr - xl) / 0.9)))
            ct_gutter(m, R, a, b, (0, 0, side), n=n if full else 3, brackets=n if full else 0)
            if xp is None:
                continue
            zw, yo = hz + 0.06, yg - fall - 0.05
            if full:
                ct_pipe(m, ir, [(xp, yo, side * zg), (xp, yo - 0.12, side * zg), (xp, yo - 0.34, side * zw), (xp, 0.26, side * zw), (xp, 0.16, side * (zw + 0.03)), (xp, 0.09, side * (zw + 0.13))], 0.036, 8)
                for y in (yw - 0.55, 0.6) + ((yw / 2 + 0.3,) if yw > 3 else ()):
                    m.cyl(ir, (xp, y - 0.025, side * zw), (xp, y + 0.025, side * zw), 0.046, 0.046, 8, caps=(True, True), ref=(1, 0, 0))
                m.box(st, (xp - 0.2, -0.3, side * (hz + 0.21) - 0.21), (xp + 0.2, 0.035, side * (hz + 0.21) + 0.21), "x", skip="-y")
            else:
                m.beam(ir, (xp, yo, side * zg), (xp, yo - 0.34, side * zw), 0.07, 0.07, up=(1, 0, 0), caps=(False, False))
                m.beam(ir, (xp, yo - 0.32, side * zw), (xp, 0.1, side * zw), 0.07, 0.07, up=(0, 0, 1), caps=(False, False))
    return bed, Ls


def cr_stack(m, R, full, xa, xb, yw, faces, kind):
    """A granite stack across the ridge of a roof `yw` high at its eaves, as croft_build's: two drip courses of
    slate, a weathered top; kind: a "pot" on it, or two "slates" leant together over its flue."""
    c = CR
    hz, tn, cp, rb, t0, lap = c["hz"], math.tan(c["pitch"]), math.cos(c["pitch"]), c["rb"], 0.012, 0.015
    sw, sz, ytop = c["stack"]
    ytop += yw - c["y2"]
    sk, sl, sg_, st = R["stack"], R["slate"], R["sedge"], R["stone"]
    ysl = lambda z: yw + rb + (hz - abs(z)) * tn + (t0 + lap) / cp  # noqa: E731
    yb = ysl(sz) - 0.32
    m.box(sk, (xa, yb, -sz), (xb, ytop, sz), None, end=st, skip="+y")
    for y, pr in ((ysl(0) + 0.22, 0.06), (ytop - 0.14, 0.05)) if full else ((ytop - 0.14, 0.05),):
        m.box(sg_, (xa - pr, y, -sz - pr), (xb + pr, y + 0.03, sz + pr), "x", end=sg_)
        m.quad(sl, (xa - pr, y + 0.03, sz + pr), (xb + pr, y + 0.03, sz + pr), (xb + pr, y + 0.03, -sz - pr), (xa - pr, y + 0.03, -sz - pr), UP, fit=True)
    xc = (xa + xb) / 2
    fl = [V(xa, ytop, -sz), V(xb, ytop, -sz), V(xb, ytop, sz), V(xa, ytop, sz)]
    tp = [V(xc - 0.14, ytop + 0.07, -0.2), V(xc + 0.14, ytop + 0.07, -0.2), V(xc + 0.14, ytop + 0.07, 0.2), V(xc - 0.14, ytop + 0.07, 0.2)]
    for i in range(4):
        j = (i + 1) % 4
        ct_flat(m, R["mortar"], [fl[i], fl[j], tp[j], tp[i]], (fl[i] + fl[j]) / 2 - V(xc, ytop - 0.3, 0))
    ct_flat(m, R["mortar"], tp, UP)
    if kind == "pot":
        a = V(xc, ytop + 0.05, 0.0)
        m.cyl(R["pot"], a, a + V(0.02, 0.42, 0.03), 0.115, 0.085, 9 if full else 5, end=R["pottop"], caps=(False, True), ref=(1, 0, 0))
    else:
        for s in (1, -1):
            p = [V(xc - 0.2, ytop + 0.06, s * 0.2), V(xc + 0.2, ytop + 0.06, s * 0.2), V(xc + 0.2, ytop + 0.4, s * 0.012), V(xc - 0.2, ytop + 0.4, s * 0.012)]
            ct_flat(m, sl, p, (0, 0.5, s))
            ct_flat(m, sl, [q - V(0, 0.02, s * 0.02) for q in p], (0, -0.5, -s))
    if full:
        flashing(m, R["lead"], ysl, xa, xb, sz, faces)


def cr_trough(m, R, tx0, tx1, tz0):
    """A granite trough, water standing in it."""
    st = R["stone"]
    tz1, th, k = tz0 + 0.47, 0.42, 0.07
    m.box(st, (tx0, -0.3, tz0), (tx1, th, tz1), None, skip="-y+y")
    rim = [V(tx0, th, tz0), V(tx1, th, tz0), V(tx1, th, tz1), V(tx0, th, tz1)]
    inn = [V(tx0 + k, th, tz0 + k), V(tx1 - k, th, tz0 + k), V(tx1 - k, th, tz1 - k), V(tx0 + k, th, tz1 - k)]
    for i in range(4):
        j = (i + 1) % 4
        ct_flat(m, st, [rim[i], rim[j], inn[j], inn[i]], UP)
        ct_flat(m, st, [inn[i], inn[j], inn[j] - UP * 0.07, inn[i] - UP * 0.07], (inn[i] + inn[j]) / 2 * -1 + V(tx0 + tx1, 2 * th, tz0 + tz1) / 2)
    m.quad(R["trough"], inn[3] - UP * 0.07, inn[2] - UP * 0.07, inn[1] - UP * 0.07, inn[0] - UP * 0.07, UP, fit=True)


def cr_churn(m, R, x, z):
    lathe(m, R["zinc"], [(0.15, 0.0), (0.16, 0.46), (0.1, 0.58), (0.1, 0.64), (0.125, 0.67)], 9, 1, at=(x, 0, z), fit=True)
    m.cyl(R["zinc"], (x, 0.67, z), (x, 0.7, z), 0.13, 0.13, 9, caps=(False, True), ref=(1, 0, 0))


def cr_string(m, R, full, a, b, out):
    """A string course of dressed granite along a wall from a to b (level; `out` the wall's normal), in lengths."""
    a, b, out = V(*a), V(*b), V(*out)
    ln = np.linalg.norm(b - a)
    n = max(1, int(round(ln / 1.3))) if full else 1
    for k in range(n):
        p, q = a + (b - a) * k / n, a + (b - a) * (k + 1) / n + out * 0.03
        lo, hi = np.minimum(p, q) - UP * 0.06, np.maximum(p, q) + UP * 0.06
        m.box(R["stone"], lo, hi, "x" if abs(out[2]) > 0.5 else "z", skip=("-z" if out[2] > 0 else "+z") if abs(out[2]) > 0.5 else ("-x" if out[0] > 0 else "+x"))


def cr_lean(m, R, mid, xe, zf):
    """croft_1's outshut against the gable at x = xe, its back wall in line with the house's (z = -hz), its front
    at zf: bare granite, the half door in its end; a slated roof falling away from the gable."""
    c = CR
    full = not mid
    hz, rb, cs, t0, lap = c["hz"], c["rb"], c["course"], 0.012, 0.015
    lw, ld, ye, pl = CR_PL["lean"]
    xo, yi = xe + lw, ye + lw * math.tan(pl)
    cr_piece(m, R, full, "front", (xo, 0, zf), (0, 0, -1), (1, 0, 0), [(0, 0), (ld, 0), (ld, ye), (0, ye)], CR_FRONT[3:], uoff=CR_W - ld, washed=False, quoins=[("r", ye)], fu0=0.0)
    cr_piece(m, R, full, "ge", (xe, 0, zf), (1, 0, 0), (0, 0, 1), [(0, 0), (lw, 0), (lw, ye), (0, yi)], uoff=CR_D - lw, washed=False, quoins=[("r", ye)], gable=True, fu0=0.0)
    cr_piece(m, R, full, "ge", (xo, 0, -hz), (-1, 0, 0), (0, 0, -1), [(0, 0), (lw, 0), (lw, yi), (0, ye)], washed=False, quoins=[("l", ye)], gable=True, fu0=2.0)
    over, vg = 0.15, 0.06
    P = Mesh(83)
    l0, l1, zt = -ld / 2 - vg, ld / 2 + vg, lw + over
    xs_ = [l0, l1] if mid else [float(v) for v in np.linspace(l0, l1, 5)]
    bed, Ls, nc = course_roof(P, R["roof"], R["sedge"], l0, l1, zt, yi + rb - zt * math.tan(pl), pl, cs, xs_, None, 83, 3 if mid else 1, 1.3, lap, t0, sides=(1,))
    fa = R["fascia"]
    for x, g in ((l0, -1), (l1, 1)):  # the verges' mortar on the walls under them
        xw, dw = x - g * vg, V(0, -(rb + 0.03), 0)
        P.quad(R["mortar"], bed(xw, 0, 1) + dw, bed(xw, Ls, 1) + dw, bed(x - g * 0.008, Ls, 1, -0.035), bed(x - g * 0.008, 0, 1, -0.035), (g, -1, 0))
    yt = bed(0, 0, 1)[1]
    zb = zt - 0.05
    P.quad(fa, (l0, yt - 0.16, zb), (l1, yt - 0.16, zb), (l1, yt - 0.012, zb), (l0, yt - 0.012, zb), (0, 0, 1))
    P.quad(fa, (l0, yt - 0.16, lw), (l1, yt - 0.16, lw), (l1, yt - 0.16, zb), (l0, yt - 0.16, zb), (0, -1, 0))
    P.quad(R["sedge"], (l0, yt - 0.012, zb), (l1, yt - 0.012, zb), bed(l1, 0, 1, -0.012), bed(l0, 0, 1, -0.012), (0, -1, 0))
    for x, g in ((l0, -1), (l1, 1)):
        ct_flat(P, fa, [(x, yt - 0.16, lw), (x, yt - 0.16, zb), (x, yt - 0.03, zb), (x, bed(x, 0, 1)[1] + (zt - lw) * math.tan(pl) - 0.05, lw)], (g, 0, 0))
    top = bed(0, Ls, 1, t0 + lap)[1]  # lead where the slates meet the gable
    P.quad(R["lead"], (l0 + vg, top - 0.03, 0.012), (l1 - vg, top - 0.03, 0.012), (l1 - vg, top + 0.13, 0.012), (l0 + vg, top + 0.13, 0.012), (0, 0, 1))
    P.quad(R["lead"], bed(l0 + vg, Ls - 0.1, 1, t0 + lap + 0.006), bed(l1 - vg, Ls - 0.1, 1, t0 + lap + 0.006), (l1 - vg, top - 0.02, 0.012), (l0 + vg, top - 0.02, 0.012), (0, 1, 0.3))
    cr_turn(m, P, (xe, 0, (zf - hz) / 2), -1)


def cr_porch(m, R, mid, xd):
    """croft_3's porch over the door at x = xd: lime-washed granite, an open doorway, its own small slated gable
    running back into the roof."""
    c = CR
    full = not mid
    hz, rb, cs, t0, lap, tn = c["hz"], c["rb"], c["course"], 0.012, 0.015, math.tan(c["pitch"])
    cp, sp = math.cos(c["pitch"]), math.sin(c["pitch"])
    hw, pd, ye = CR_PL["porch"]
    ya, zp, th, dw_, dh = ye + hw * tn, hz + pd, 0.26, 0.4, 1.85  # (its walls' thickness; the doorway's half width and height)
    fg, rv, st = R["footing"], R["reveal"], R["stone"]
    w = XWall(m, R["gw"], (xd - hw, 0, zp), (1, 0, 0), (0, 0, 1), uoff=0.58)
    w.fill([(0, 0), (2 * hw, 0), (2 * hw, ye), (hw, ya), (0, ye)], [(hw - dw_, 0, hw + dw_, dh)])
    m.quad(fg, w.P(0, -FOOT, 0), w.P(2 * hw, -FOOT, 0), w.P(2 * hw, 0, 0), w.P(0, 0, 0), (0, 0, 1), rnd=False, u0=0.0, v0=0.0)
    for s in (-1, 1):  # the doorway's jambs, its head
        u = hw + s * dw_
        m.quad(rv, w.P(u, 0, 0), w.P(u, dh, 0), w.P(u, dh, -th), w.P(u, 0, -th), (-s, 0, 0), rnd=False)
    m.quad(rv, w.P(hw - dw_, dh, 0), w.P(hw + dw_, dh, 0), w.P(hw + dw_, dh, -th), w.P(hw - dw_, dh, -th), (0, -1, 0), rnd=False)
    for s, key, o, ud, uoff in ((-1, "back", (xd - hw, 0, hz), (0, 0, 1), CR_W - pd), (1, "gw", (xd + hw, 0, zp), (0, 0, -1), 0.0)):  # its cheeks
        ws = XWall(m, R[key], o, ud, (s, 0, 0), uoff=uoff)
        ws.fill([(0, 0), (pd, 0), (pd, ye), (0, ye)])
        m.quad(fg, ws.P(0, -FOOT, 0), ws.P(pd, -FOOT, 0), ws.P(pd, 0, 0), ws.P(0, 0, 0), (s, 0, 0), rnd=False, u0=1.0, v0=0.0)
        xi = xd + s * dw_  # and what is seen of them through the doorway
        m.quad(rv, (xi, 0, hz), (xi, ye + 0.3, hz), (xi, ye + 0.3, zp - th), (xi, 0, zp - th), (-s, 0, 0), rnd=False)
    m.box(st, (xd - dw_, -0.4, hz), (xd + dw_, 0.1, zp), "x", skip="-y-z-x+x")  # its floor: the doorstep, run out
    m.box(st, (xd - 0.6, -0.4, zp), (xd + 0.6, 0.1, zp + 0.36), "x", skip="-y-z")
    P = Mesh(91)
    over, vg = 0.12, 0.06
    l0, l1, zt = -0.3, pd + vg, hw + over
    bed, Ls, nc = course_roof(P, R["roof"], R["sedge"], l0, l1, zt, ye + rb - over * tn, c["pitch"], cs, [l0, l1], None, 91, 3 if mid else 1, 2.0, lap, t0, verge=(False, True))
    ridge_run(P, R["ridge"], R["mortar"], bed, Ls, c["pitch"], l0, l1 + 0.01, 3 if full else 2, t0 + lap, full, 92)
    for side in (1, -1):
        P.quad(R["fascia"], bed(0, 0, side, -0.036), bed(l1, 0, side, -0.036), bed(l1, Ls, side, -0.036), bed(0, Ls, side, -0.036), (0, -cp, -side * sp))
        dw = V(0, -(rb + 0.03), 0)
        P.quad(R["mortar"], bed(pd, 0, side) + dw, bed(pd, Ls, side) + dw, bed(l1 - 0.008, Ls, side, -0.035), bed(l1 - 0.008, 0, side, -0.035), (1, -1, 0))
    cr_turn(m, P, (xd, 0, hz), 1)


def croft_plan(R, k, mid=False):
    c = CR
    m = Mesh(41 + k)
    full = not mid
    hz, y2, y2s = c["hz"], c["y2"], c["y2s"]
    tn = math.tan(c["pitch"])
    W, D, us, LD = CR_W, CR_D, CR_US, CR_LD
    verge, t0, lap = c["verge"], 0.012, 0.015
    sw = c["stack"][0]
    st = R["stone"]
    F_DW, F_BY, B_SL, B_DW = CR_FRONT[:3], CR_FRONT[3:], CR_BACK[:1], CR_BACK[1:]
    rect = lambda ua, va, ub, vb: [(ua, va), (ub, va), (ub, vb), (ua, vb)]  # noqa: E731
    gab = lambda va, yw: [(0, va), (D, va), (D, yw), (D / 2, yw + hz * tn), (0, yw)]  # noqa: E731
    sagf = lambda xm, hl: (lambda x, t: c["sag"] * max(0.0, 1 - ((x - xm) / hl) ** 2) * t ** 1.3)  # noqa: E731
    PX, PZ, NX, NZ = (1, 0, 0), (0, 0, 1), (-1, 0, 0), (0, 0, -1)
    if k == 1:
        xa = -3.3
        xe = xa + LD
        lw, ld = CR_PL["lean"][:2]
        zf = -hz + ld
        cr_piece(m, R, full, "front", (xa, 0, hz), PX, PZ, rect(0, 0, LD, y2), F_DW, quoins=[("l", y2)])
        cr_piece(m, R, full, "back", (xe, 0, -hz), NX, NZ, rect(0, 0, LD, y2), B_DW, uoff=CR_UB, quoins=[("r", y2)], fu0=0.0)
        cr_piece(m, R, full, "gw", (xa, 0, -hz), PZ, NX, gab(0, y2), CR_GW, quoins=[("l", y2), ("r", y2)], gable=True)
        cr_piece(m, R, full, "gw", (xe, 0, hz), NZ, PX, gab(0, y2), quoins=[("l", y2)], gable=True)  # (its window is in the outshut)
        cr_lean(m, R, mid, xe, zf)
        la, lb = xa - verge, xe + verge
        bed, Ls = cr_roof(m, R, mid, la, lb, xa, xe, y2, sagf((xa + xe) / 2, LD / 2), 9, 0.0, 77,
                          gutter={1: (la - 0.03, lb + 0.03, -1, xa + 0.42), -1: (la - 0.03, lb + 0.03, 1, xe - 0.4)})
        ridge_run(m, R["ridge"], R["mortar"], bed, Ls, c["pitch"], xa + sw - 0.02, lb + 0.01, 9 if full else 2, t0 + lap, full, 78)
        cr_stack(m, R, full, xa - 0.07, xa + sw, y2, [(xa + sw, 1)], "pot")
        if full:
            xd = xa + 3.15
            m.box(st, (xd - 0.62, -0.4, hz), (xd + 0.62, 0.1, hz + 0.44), "x", skip="-y-z")
            cr_churn(m, R, xd - 0.95, hz + 0.3)
            cr_trough(m, R, xe + 0.2, xe + 1.2, zf + 0.03)
            weeds(m, R["weeds"], [((xa + 1.9, hz + 0.03), (xa + 2.45, hz + 0.03), 0.0), ((xa + 3.9, hz + 0.03), (xe, hz + 0.03), 1.2),
                                 ((xe + 0.03, hz - 0.1), (xe + 0.03, zf + 0.55), 0.4), ((xe + lw + 0.03, zf - 0.1), (xe + lw + 0.03, zf - 0.8), 0.0),
                                 ((xe + lw, -hz - 0.03), (xe - 0.3, -hz - 0.03), 0.3), ((xe - 0.7, -hz - 0.03), (xa + 2.5, -hz - 0.03), 0.0),
                                 ((xa + 2.1, -hz - 0.03), (xa + 0.1, -hz - 0.03), 0.6), ((xa - 0.03, -1.9), (xa - 0.03, 0.6), 0.1)])
        return bb.ct_mirror(m)
    if k == 2:
        x0, x1, xs = c["x0"], c["x1"], c["xs"]
        H, yj = CR_PL["storey"], CR_PL["joint"]
        yu = y2 + H
        cr_piece(m, R, full, "front", (x0, 0, hz), PX, PZ, rect(0, 0, us, yj), F_DW, quoins=[("l", y2)])
        cr_piece(m, R, full, "back", (x0, 0, hz), PX, PZ, rect(0, yj, us, yu), B_DW, uoff=W, voff=-H, flip=True, quoins=[("l", y2)])
        cr_piece(m, R, full, "front", (x0, 0, hz), PX, PZ, rect(us, 0, W, y2s), F_BY, washed=False, quoins=[("r", y2s)])
        cr_piece(m, R, full, "back", (x1, 0, -hz), NX, NZ, rect(0, 0, W - us, y2s), B_SL, washed=False, quoins=[("l", y2s)])
        cr_piece(m, R, full, "back", (x1, 0, -hz), NX, NZ, rect(W - us, 0, W, yj), B_DW, quoins=[("r", y2)])
        cr_piece(m, R, full, "back", (x1, 0, -hz), NX, NZ, rect(W - us, yj, W, yu), B_DW, voff=-H, quoins=[("r", y2)])
        cr_piece(m, R, full, "gw", (x0, 0, -hz), PZ, NX, rect(0, 0, D, yj), CR_GW, quoins=[("l", y2), ("r", y2)], gable=True)
        cr_piece(m, R, full, "gw", (x0, 0, -hz), PZ, NX, gab(yj, yu), CR_GW, voff=-H, quoins=[("l", y2), ("r", y2)], gable=True)
        cr_piece(m, R, full, "ge", (x1, 0, hz), NZ, PX, gab(0, y2s), CR_GE, washed=False, quoins=[("l", y2s), ("r", y2s)], gable=True)
        # The dwelling's gable over the shippon's roof (its window left out: the half with none, and that half again in a mirror).
        cr_piece(m, R, full, "gw", (xs, 0, hz), NZ, PX, rect(0, y2s - 0.25, D, yj), gable=True)
        cr_piece(m, R, full, "gw", (xs, 0, hz), NZ, PX, [(0, yj), (D / 2, yj), (D / 2, yu + hz * tn), (0, yu)], voff=-H, quoins=[("l", y2)], gable=True)
        cr_piece(m, R, full, "gw", (xs, 0, hz), NZ, PX, [(D / 2, yj), (D, yj), (D, yu), (D / 2, yu + hz * tn)], uoff=D, voff=-H, flip=True, quoins=[("r", y2)], gable=True)
        cr_string(m, R, full, (x0 - 0.03, yj, hz), (xs, yj, hz), PZ)
        cr_string(m, R, full, (xs, yj, -hz), (x0 - 0.03, yj, -hz), NZ)
        cr_string(m, R, full, (x0, yj, -hz), (x0, yj, hz), NX)
        la, lb = x0 - verge, xs + verge
        bed, Ls = cr_roof(m, R, mid, la, lb, x0, xs, yu, sagf((x0 + xs) / 2, us / 2), 9, 0.0, 77,
                          gutter={1: (la - 0.03, lb + 0.03, -1, x0 + 0.42), -1: (la - 0.03, lb + 0.03, 1, xs - 0.4)})
        bed2, Ls2 = cr_roof(m, R, mid, xs, x1 + verge, xs, x1, y2s, None, 4, 1.1, 79, verge=(False, True))
        ridge_run(m, R["ridge"], R["mortar"], bed, Ls, c["pitch"], x0 + sw - 0.02, xs - sw + 0.02, 9 if full else 2, t0 + lap, full, 78)
        ridge_run(m, R["ridge"], R["mortar"], bed2, Ls2, c["pitch"], xs - 0.01, x1 + verge + 0.01, 6 if full else 2, t0 + lap, full, 80)
        cr_stack(m, R, full, x0 - 0.07, x0 + sw, yu, [(x0 + sw, 1)], "slates")
        cr_stack(m, R, full, xs - sw, xs + 0.07, yu, [(xs - sw, -1)], "pot")
        if full:
            m.box(st, (-0.62, -0.4, hz), (0.62, 0.1, hz + 0.44), "x", skip="-y-z")
            cr_trough(m, R, 1.72, 2.74, hz + 0.03)
            ladder(m, R["wood"], (x1 + 0.52, 0.0, 0.55), (x1 + 0.05, 2.3, 0.55), (1, 0.2, 0), w=0.38, rung=0.29)
            weeds(m, R["weeds"], [((-2.6, hz + 0.03), (-0.75, hz + 0.03), 0.0), ((2.95, hz + 0.03), (x1, hz + 0.03), 1.2), ((x1 + 0.03, 1.9), (x1 + 0.03, -1.9), 0.0),
                                 ((x1 - 0.3, -hz - 0.03), (1.9, -hz - 0.03), 0.3), ((0.6, -hz - 0.03), (-2.1, -hz - 0.03), 0.0), ((x0 - 0.03, -1.9), (x0 - 0.03, 0.8), 0.1),
                                 ((1.62, hz + 0.52), (2.84, hz + 0.52), 1.5)])
        return m
    # croft_3
    xa, xb = -LD, LD
    for o, ud, nd in (((xa, 0, hz), PX, PZ), ((xb, 0, -hz), NX, NZ)):
        cr_piece(m, R, full, "front", o, ud, nd, rect(0, 0, LD, y2), F_DW, quoins=[("l", y2)])
        cr_piece(m, R, full, "back", o, ud, nd, rect(LD, 0, 2 * LD, y2), B_DW, uoff=CR_UB - LD, quoins=[("r", y2)], fu0=0.0)
    cr_piece(m, R, full, "gw", (xa, 0, -hz), PZ, NX, gab(0, y2), CR_GW, quoins=[("l", y2), ("r", y2)], gable=True)
    cr_piece(m, R, full, "gw", (xb, 0, hz), NZ, PX, gab(0, y2), CR_GW, quoins=[("l", y2), ("r", y2)], gable=True)
    xd, sc = xa + 3.15, sw / 2
    cr_porch(m, R, mid, xd)
    la, lb = xa - verge, xb + verge
    bed, Ls = cr_roof(m, R, mid, la, 0.0, xa, 0.0, y2, sagf(xa / 2, LD / 2), 8, 0.0, 77, verge=(True, False),
                      gutter={1: (la - 0.03, 0.0, 1, 0.0), -1: (la - 0.03, 0.0, 1, 0.0)})
    bed2, Ls2 = cr_roof(m, R, mid, 0.0, lb, 0.0, xb, y2, sagf(xb / 2, LD / 2), 8, 0.12, 79, verge=(False, True),
                        gutter={1: (0.0, lb + 0.03, -1, None), -1: (0.0, lb + 0.03, -1, None)})
    ridge_run(m, R["ridge"], R["mortar"], bed, Ls, c["pitch"], xa + sw - 0.02, -sc + 0.02, 9 if full else 2, t0 + lap, full, 78)
    ridge_run(m, R["ridge"], R["mortar"], bed2, Ls2, c["pitch"], sc - 0.02, lb + 0.01, 10 if full else 2, t0 + lap, full, 80)
    cr_stack(m, R, full, xa - 0.07, xa + sw, y2, [(xa + sw, 1)], "pot")
    cr_stack(m, R, full, -sc, sc, y2, [(-sc, -1), (sc, 1)], "slates")
    if full:
        for i, (xe_, h) in enumerate(((0.87, 0.26), (0.59, 0.52), (0.31, 0.78))):  # the mounting block
            m.box(st, (xa + 0.02, -0.3 if i == 0 else h - 0.27, hz + 0.01), (xa + xe_, h, hz + 0.62), None, end=st, skip="-y-z")
        cr_churn(m, R, xd + 1.0, hz + 0.3)
        cr_trough(m, R, 1.6, 2.6, hz + 0.03)
        m.box(st, (xb - 3.15 - 0.62, -0.4, -hz - 0.44), (xb - 3.15 + 0.62, 0.1, -hz), "x", skip="-y+z")
        weeds(m, R["weeds"], [((xa + 1.9, hz + 0.03), (xd - 0.7, hz + 0.03), 0.0), ((0.2, hz + 0.03), (1.4, hz + 0.03), 0.3), ((2.8, hz + 0.03), (xb, hz + 0.03), 0.0),
                             ((xb + 0.03, 1.9), (xb + 0.03, -0.4), 0.2), ((xb - 0.2, -hz - 0.03), (xb - 1.6, -hz - 0.03), 0.3), ((xb - 4.2, -hz - 0.03), (0.2, -hz - 0.03), 1.0),
                             ((-0.3, -hz - 0.03), (-2.9, -hz - 0.03), 0.0), ((xa - 0.03, -1.9), (xa - 0.03, 0.6), 0.1), ((1.5, hz + 0.52), (2.7, hz + 0.52), 1.5)])
    return m


def croft_plan_far(f, k):
    c = CR
    hz, y2, y2s, tn = c["hz"], c["y2"], c["y2s"], math.tan(c["pitch"])
    sw, sz, ytop = c["stack"]
    mr = -1 if k == 1 else 1
    bx = lambda lo, hi: ((min(mr * lo[0], mr * hi[0]),) + tuple(lo[1:]), (max(mr * lo[0], mr * hi[0]),) + tuple(hi[1:]))  # noqa: E731
    slate = lambda ylo: f.group("slate", f.colour(lo=(-9, ylo, -9), ny=(0.5, 1)))  # noqa: E731
    eaves = lambda ylo: f.group("eaves", f.colour(lo=(-9, ylo, -9), ny=(-1, -0.5)))  # noqa: E731
    if k == 1:
        xa = -3.3
        xe = xa + CR_LD
        lw, ld, ye, pl = CR_PL["lean"]
        xo, zf, yi = xe + lw, -hz + ld, ye + lw * math.tan(pl)
        wash = f.group("wash", f.colour(*bx((xa - 0.1, 0.4, -hz - 0.1), (xe - 0.05, 9, hz + 0.1))))
        stone = f.group("stone", f.colour(*bx((xe + 0.1, 0.2, -hz - 0.1), (xo + 0.1, ye, zf + 0.1))))
        f.box(wash, (xa, -FOOT, -hz), (xe, y2, hz), "-y+y")
        sl = slate(y2 - 0.4)
        f.roof(sl, eaves(y2 - 0.5), wash, "x", hz, c["over"], y2 + c["rb"], c["pitch"], xa - c["verge"], xe + c["verge"], 0.07, xa, xe)
        stk = f.group("stack", f.colour(*bx((xa - 0.2, 4.4, -0.6), (xa + sw + 0.2, ytop + 0.1, 0.6))))
        f.box(stk, (xa - 0.07, 3.6, -sz), (xa + sw, ytop + 0.25, sz))
        f.box(stone, (xe, -FOOT, -hz), (xo, ye, zf), "-y+y-x")
        f.poly(sl, [(xe, yi + 0.1, -hz - 0.06), (xe, yi + 0.1, zf + 0.06), (xo + 0.15, ye - 0.02, zf + 0.06), (xo + 0.15, ye - 0.02, -hz - 0.06)], (0.4, 1, 0))
        f.poly(stone, [(xe, ye, zf), (xo, ye, zf), (xe, yi, zf)], (0, 0, 1))
        f.poly(stone, [(xe, ye, -hz), (xo, ye, -hz), (xe, yi, -hz)], (0, 0, -1))
        for _, _, tris in f.groups:
            tris[:] = [tuple(np.array((-p[0], p[1], p[2])) for p in (a, b, d)) for a, d, b in tris]
        return
    if k == 2:
        x0, x1, xs, yu = c["x0"], c["x1"], c["xs"], y2 + CR_PL["storey"]
        wash = f.group("wash", f.colour((x0 - 0.1, 0.4, -hz - 0.1), (xs - 0.1, 9, hz + 0.1)))
        stone = f.group("stone", f.colour((xs + 0.2, 0.2, -hz - 0.1), (x1 + 0.1, 9, hz + 0.1)))
        f.box(wash, (x0, -FOOT, -hz), (xs, yu, hz), "-y+y")
        f.box(stone, (xs, -FOOT, -hz), (x1, y2s, hz), "-y+y-x")
        sl, ev = slate(y2s - 0.4), eaves(y2s - 0.5)
        f.roof(sl, ev, wash, "x", hz, c["over"], yu + c["rb"], c["pitch"], x0 - c["verge"], xs + c["verge"], 0.07, x0, xs)
        f.roof(sl, ev, stone, "x", hz, c["over"], y2s + c["rb"], c["pitch"], xs, x1 + c["verge"], 0.07, xs + 0.01, x1)
        dy = yu - y2
        stk = f.group("stack", f.colour((-9, 4.4 + dy, -0.6), (9, ytop + dy + 0.1, 0.6)))
        f.box(stk, (x0 - 0.07, 3.6 + dy, -sz), (x0 + sw, ytop + dy + 0.25, sz))
        f.box(stk, (xs - sw, 3.6 + dy, -sz), (xs + 0.07, ytop + dy + 0.25, sz))
        return
    xa, xb = -CR_LD, CR_LD
    hw, pd, ye = CR_PL["porch"]
    xd = xa + 3.15
    wash = f.group("wash", f.colour((xa - 0.1, 0.4, -hz - 0.1), (xb + 0.1, 9, hz + 0.1)))
    f.box(wash, (xa, -FOOT, -hz), (xb, y2, hz), "-y+y")
    sl = slate(y2 - 0.4)
    f.roof(sl, eaves(y2 - 0.5), wash, "x", hz, c["over"], y2 + c["rb"], c["pitch"], xa - c["verge"], xb + c["verge"], 0.07, xa, xb)
    stk = f.group("stack", f.colour((-9, 4.4, -0.6), (9, ytop + 0.1, 0.6)))
    f.box(stk, (xa - 0.07, 3.6, -sz), (xa + sw, ytop + 0.25, sz))
    f.box(stk, (-sw / 2, 3.6, -sz), (sw / 2, ytop + 0.25, sz))
    f.box(wash, (xd - hw, -FOOT, hz), (xd + hw, ye, hz + pd), "-y+y-z")
    f.poly(wash, [(xd - hw, ye, hz + pd), (xd + hw, ye, hz + pd), (xd, ye + hw * tn, hz + pd)], (0, 0, 1))
    for s in (1, -1):
        f.poly(sl, [(xd + s * (hw + 0.12), ye - 0.06, hz), (xd + s * (hw + 0.12), ye - 0.06, hz + pd + 0.06), (xd, ye + hw * tn + 0.1, hz + pd + 0.06), (xd, ye + hw * tn + 0.1, hz)], (s, 1, 0))


# ----------------------------------------------------------------------------------------------
# the fjord houses
# ----------------------------------------------------------------------------------------------
TRIM = rgb(238, 236, 228)
GRAN = [rgb(142, 140, 136), rgb(124, 124, 124), rgb(156, 152, 144), rgb(112, 112, 114), rgb(150, 140, 130), rgb(134, 132, 126)]
BRICK = [rgb(150, 76, 56), rgb(128, 62, 48), rgb(164, 90, 64), rgb(112, 60, 52), rgb(142, 84, 66)]
FJ_COMMON = dict(fnd=0.5, floor=0.55, over=0.38, verge=0.38, rb=0.10, bw=0.13, pw=0.95, pd=0.8, py=2.72, ppitch=math.radians(32))
WIN_V = (1.45, 2.7)


def _wins(us, v=WIN_V, kind="win", w=1.0):
    return [(kind, u, v[0], u + w, v[1]) for u in us]


FJ = {
    "fjordhouse_0": dict(FJ_COMMON, hx=3.5, hz=2.35, y2=3.8, pitch=math.radians(40), paint=rgb(142, 42, 34), sash=TRIM, door=rgb(44, 78, 62), wear=1.0,
                         roof="slate", course=0.2, dx=0.0, cx=0.9, stack="render", ladder=1, pile=1, seed=500, ppm=(88, 75, 88, 73),
                         front=_wins([0.95, 5.05]) + [("door", 3.0, 0.55, 4.0, 2.55)],
                         back=_wins([1.0, 5.0]) + [("small", 3.2, 1.95, 3.8, 2.7)],
                         gable=_wins([0.65, 3.05]) + [("win", 1.85, 3.75, 2.85, 4.9)]),
    "fjordhouse_1": dict(FJ_COMMON, hx=3.1, hz=2.2, y2=4.0, pitch=math.radians(45), paint=rgb(212, 160, 62), sash=TRIM, door=rgb(112, 40, 34), wear=0.7,
                         roof="pantile", course=0.3, dx=-1.3, cx=0.3, stack="brick", ladder=-1, pile=-1, seed=520, ppm=(93, 79, 88, 77),
                         front=[("door", 1.3, 0.55, 2.3, 2.55)] + _wins([3.2, 4.75], w=0.9),
                         back=_wins([0.8, 4.4], w=0.9) + [("small", 2.8, 1.95, 3.4, 2.7)],
                         # the loft's light: an "ark", the front wall carried up through the eaves into a gable of its own
                         # (u0, w: where along the front; ye: its eaves; v0: its picture's foot; its two windows)
                         ark=dict(u0=2.86, w=2.34, ye=4.6, v0=3.0, over=0.22, verge=0.3, rb=0.08, wins=_wins([3.22, 4.18], (3.5, 4.45), "ark", 0.66)),
                         gable=_wins([0.6, 2.9], w=0.9) + [("win", 1.75, 3.9, 2.65, 5.05)]),
    "fjordhouse_2": dict(FJ_COMMON, hx=3.8, hz=2.45, y2=3.8, pitch=math.radians(38), paint=rgb(234, 232, 222), sash=rgb(78, 106, 122), door=rgb(60, 98, 122), wear=0.3, tone=0.07,
                         roof="lapp", course=0.2, dx=0.0, cx=-0.8, stack="brick", ladder=1, pile=1, seed=540, ppm=(86, 68, 84, 68), pole=True,
                         front=_wins([0.6, 1.9, 4.8, 6.1], w=0.9) + [("door", 3.3, 0.55, 4.3, 2.55)],
                         back=_wins([0.9, 5.8], w=0.9) + [("small", 3.5, 1.95, 4.1, 2.7)],
                         gable=_wins([0.7, 3.2]) + _wins([1.5, 2.6], (3.7, 4.75), w=0.8)),
}
# fjordhouse_3: a cotter's house (husmannsstue) on fjordhouse_0's boards and slates: one low storey, its eaves at the
# windows' heads (all of the walls above them is the picture's top, brought down by `low`), a loft window in each
# gable; no porch but the steps' landing with a boarded rail (stoop); a lean-to shed (skut) against one gable.
FJ["fjordhouse_3"] = dict(FJ["fjordhouse_0"], atlas="fjordhouse_0", low=0.75, stoop=True, skut=-1, cx=-1.5, ladder=-1, seed=560)
FJ_SPLIT = 3.6  # where the picture's top starts: under the gable's belt board and its window's sill
FJ_SKUT = dict(u=2.21, tile=0.78, wx=2, wz=3, z0=0.1, ye=2.1, yi=2.6, over=0.28, verge=0.2, rb=0.06)  # its boards: a plain length of the back's
FJ_PANES = {"win": (2, 3), "knee": (2, 1), "small": (1, 2), "ark": (2, 2)}
FJ_FW, FJ_MW, FJ_CW, FJ_CP = 0.05, 0.024, 0.1, 0.026  # a sash's frame, its bars; the casing's width, how proud it stands
FJ_VC = 0.06  # an ark's valleys: how far the tiles stop short of the valley's line, either side (the zinc shows between)


def cladding(L, sp, y0):
    """Upright boards laid board on board, painted: every other board stands a board's thickness proud.
    y0: where their feet are (the paint goes there first)."""
    one = np.ones_like(L.hgt)
    paint, bw = np.asarray(sp["paint"], np.float32), sp["bw"]
    mt, _ = boards(L, False, bw, paint * 0.86, np.minimum(paint * 1.07, 1.0), 0.004, tone=sp.get("tone", 0.16), depth=0.004)
    L.mat(one, mt)
    k = np.floor(L.X / bw)
    f = L.X / bw - k
    upb = (k % 2 == 0)
    e = np.minimum(f, 1 - f) * bw
    L.hgt = L.hgt + 0.016 * upb * smoothstep(0.0, 0.006, e)
    L.col = L.col * (1 - 0.09 * (1 - upb))[..., None]
    L.shade((1 - upb) * smoothstep(0.026, 0.004, e), 0.42, 0.35)  # the over boards' shadow on the under boards
    L.rough = L.rough * 0.8
    L.col = L.col * (1 + 0.05 * L.noise(1.8) + 0.04 * streaks(L, 0.05, 1.6))[..., None]
    wear = smoothstep(0.5, 1.0, L.noise(0.09, 0.5, 1.6) * 0.5 + 1.3 * smoothstep(y0 + 0.6, y0 + 0.05, L.Y) - 0.45) * (L.Y > y0)
    wear = np.maximum(wear, smoothstep(2.0, 2.5, L.noise(0.08, 0.5, 1.8)) * 0.8)
    L.tint(wear, rgb(126, 118, 106), 0.6 * sp["wear"])  # bare grey wood where the paint has gone
    L.tint(smoothstep(y0 + 0.55, y0 + 0.05, L.Y) * smoothstep(-0.2, 1.0, L.noise(0.5)) * (L.Y > y0), rgb(86, 100, 60), 0.28)


def trim_put(L, m, c=TRIM, hgt=0.03):
    L.put(m, np.asarray(c, np.float32) * (1 + 0.025 * L.noise(0.4) + 0.02 * L.noise(0.02, 0.3, 1.2))[..., None], hgt, 0.72, 1.0)
    L.shade(np.clip(blur(m, 1.5) - m, 0, 1) * 2, 0.32)


def panel_door(L, x0, y0, x1, y1, c, seed):
    """A framed and panelled door, painted: two lights at the top, four panels below, a brass handle."""
    c = np.asarray(c, np.float32)
    m = L.rect(x0, y0, x1, y1, 0.6)
    L.put(m, c * (1 + 0.07 * L.noise(0.02, 0.5, 1.3) + 0.04 * L.noise(0.4))[..., None], 0.0, 0.5, 0.95)
    w, h = x1 - x0, y1 - y0
    st, mu = 0.12, 0.09
    rows = [(y0 + 0.2, y0 + 0.2 + 0.36 * (h - 0.5)), (y0 + 0.2 + 0.36 * (h - 0.5) + mu, y0 + 0.2 + 0.68 * (h - 0.5) + mu), (y0 + 0.2 + 0.68 * (h - 0.5) + 2 * mu, y1 - st)]
    for r, (ya, yb) in enumerate(rows):
        for xa, xb in ((x0 + st, x0 + w / 2 - mu / 2), (x0 + w / 2 + mu / 2, x1 - st)):
            p = L.rect(xa, ya, xb, yb, 0.6)
            if r == 2:
                window(L, xa, ya, xb, yb, c * 0.9, 0.012, 1, 1, 0.01, curtain=rgb(230, 226, 214), sky=0.8)
            else:
                L.put(p, c * 0.9, -0.01, 0.5)
                L.put(L.rect(xa + 0.035, ya + 0.035, xb - 0.035, yb - 0.035, 0.6), c * 0.97, -0.003, 0.5)
            L.shade(p * (1 - L.rect(xa + 0.012, ya - 1, xb + 1, yb - 0.012, 0.8)), 0.4)
    L.tint(L.rect(x0, y0, x1, y0 + 0.3, 5.0) * smoothstep(0.0, 1.2, L.noise(0.15, beta=1.5)), rgb(120, 114, 100), 0.35)
    L.put(L.discs([(x1 - 0.075, y0 + 1.02, 0.028)]), rgb(170, 140, 70), 0.02, 0.3)
    L.put(L.rect(x1 - 0.1, y0 + 0.92, x1 - 0.05, y0 + 1.12, 0.6) * 0.8, rgb(150, 124, 62), 0.008, 0.3)
    L.shade(m * (1 - L.rect(x0 + 0.012, y0 + 0.01, x1 - 0.012, y1 - 0.012, 0.8)), 0.55)


def dry_granite(L, rh=0.26, sw=0.6, seed_tint=True):
    """A dry-laid foundation wall of split granite: big blocks, dark open joints, moss in them."""
    ft, fm = stonework(L, rh, sw, GRAN, rgb(40, 38, 36), joint=0.016, r=0.03, bulge=0.03, jh=0.25, jw=0.5, wob=0.012, tone=0.13)
    L.mat(np.ones_like(L.hgt), ft)
    L.ao = 0.5 + 0.5 * fm
    L.tint(smoothstep(0.6, 1.5, L.noise(0.12, beta=1.3)) * fm, rgb(186, 188, 172), 0.4)
    L.tint(smoothstep(0.3, 1.2, L.noise(0.3, beta=1.8)) * (1 - 0.6 * fm), rgb(80, 100, 48), 0.55)
    return fm


def fj_wall(L, W, sp, opens, gable, seed, lamp=(), ark=None):
    fnd, y2, cw = sp["fnd"], sp["y2"], FJ_CW
    cladding(L, sp, fnd)
    if gable:
        hz, tnp = sp["hz"], math.tan(sp["pitch"])
        roofline = y2 + (hz - np.abs(L.X - hz)) * tnp
        L.shade(smoothstep(0.5, 0.0, roofline - L.Y), 0.4, 0.45)
        belt = L.rect(-1, y2 - 0.01, W + 1, y2 + 0.085, 0.6)  # the drip board where the gable's boards lap the wall's
        trim_put(L, belt, np.minimum(np.asarray(sp["paint"], np.float32) * 1.05, 1.0), 0.03)
        L.shade(L.rect(-1, y2 - 0.07, W + 1, y2 - 0.01, 2.5), 0.3, 0.3)
    elif ark:  # the eaves' shadow stops either side of the ark, which has its own verge's
        bay = L.rect(ark["u0"], -1, ark["u0"] + ark["w"], 99, 0.6)
        L.shade(smoothstep(0.6, 0.0, y2 - L.Y) * (1 - bay), 0.42, 0.45)
        rl = ark["ye"] + (ark["w"] / 2 - np.abs(L.X - ark["u0"] - ark["w"] / 2)) * math.tan(sp["pitch"])
        L.shade(smoothstep(0.4, 0.0, rl - L.Y) * bay, 0.4, 0.45)
        for ue, g in ((ark["u0"], 1), (ark["u0"] + ark["w"], -1)):  # (and the eaves' ends shade the boards beside them)
            L.shade(smoothstep(0.16, 0.0, (L.X - ue) * g) * bay * smoothstep(0.75, 0.3, np.abs(L.Y - y2 + 0.2)), 0.2, 0.25)
    else:
        L.shade(smoothstep(0.6, 0.0, y2 - L.Y), 0.42, 0.45)
    trim_put(L, np.maximum(L.rect(-1, fnd, 0.115, y2 - 0.01, 0.6), L.rect(W - 0.115, fnd, W + 1, y2 - 0.01, 0.6)))
    trim_put(L, L.rect(-1, fnd, W + 1, fnd + 0.075, 0.6))
    for i, (kind, x0, y0, x1, y1) in enumerate(opens):
        if kind == "door":
            trim_put(L, L.rect(x0 - cw, y0, x1 + cw, y1 + cw, 0.6))
            trim_put(L, L.rect(x0 - cw - 0.03, y1 + cw, x1 + cw + 0.03, y1 + cw + 0.035, 0.6))
            panel_door(L, x0, y0, x1, y1, sp["door"], seed + i)
            continue
        run = L.rect(x0 - 0.1, y0 - 0.9, x1 + 0.1, y0 - 0.12, 4.0) * smoothstep(-0.2, 0.9, streaks(L, 0.05, 0.9)) * smoothstep(y0 - 1.0, y0 - 0.1, L.Y)
        L.tint(run, rgb(90, 88, 76), 0.22)
        trim_put(L, L.rect(x0 - cw, y0 - cw, x1 + cw, y1 + cw, 0.6))
        trim_put(L, L.rect(x0 - cw - 0.03, y1 + cw, x1 + cw + 0.03, y1 + cw + 0.035, 0.6))
        trim_put(L, L.rect(x0 - cw - 0.03, y0 - cw - 0.035, x1 + cw + 0.03, y0 - cw, 0.6))
        nx, ny = FJ_PANES[kind]
        window(L, x0, y0, x1, y1, sp["sash"], FJ_FW, nx, ny, FJ_MW, curtain=rgb(238, 236, 228) if kind != "small" else None, sky=0.9, warm=0.5 if i in lamp else 0.0)
        if kind == "win" and i % 2 == 0:  # a plant in the window
            px, py = (x0 + x1) / 2 + 0.22, y0 + 0.06
            g = L.rect(x0 + FJ_FW, y0 + FJ_FW, x1 - FJ_FW, y1, 0.6)
            L.put(L.rect(px - 0.06, py, px + 0.06, py + 0.1, 0.6) * g, rgb(150, 84, 56), -0.006, 0.6)
            L.put(L.discs([(px + dx_, py + 0.17 + dy_, r_) for dx_, dy_, r_ in ((0, 0, 0.07), (-0.06, 0.03, 0.05), (0.06, 0.05, 0.05), (0.0, 0.09, 0.05))]) * g,
                  rgb(60, 104, 50), -0.006, 0.6)
            L.put(L.discs([(px - 0.04, py + 0.22, 0.018), (px + 0.05, py + 0.25, 0.018), (px + 0.01, py + 0.17, 0.016)]) * g, rgb(196, 50, 60), -0.005, 0.6)
    P = Layer(L.wm, fnd, L.ppm, seed + 30)
    dry_granite(P)
    P.shade(smoothstep(0.1, 0.0, fnd - P.Y), 0.45, 0.4)  # under the water board
    foot(P, rgb(78, 70, 52), 0.3, 0.45, rgb(80, 100, 48))
    ct_paste(L, P, 0.0, 0.0)


def roof_paint(L, sp):
    kind, cs = sp["roof"], sp["course"]
    one = np.ones_like(L.hgt)
    if kind == "slate":  # Alta / Voss slate: thick grey-green rectangles
        cols = [rgb(92, 98, 100), rgb(82, 90, 90), rgb(102, 106, 104), rgb(88, 94, 100), rgb(76, 84, 86), rgb(98, 102, 96)]
        L.mat(one, tiles(L, cs, 0.3, cols, 0.012, 0.005, 0.12, 0.08, 0.004))
        L.rough = L.rough * 0.8
    elif kind == "lapp":  # "lappskifer": slates with pointed tails, each course's points between the last's
        cols = [rgb(84, 90, 98), rgb(74, 80, 90), rgb(94, 98, 104), rgb(80, 82, 94), rgb(70, 76, 84), rgb(98, 100, 100)]
        tw = 0.3
        cid, X0, X1, Y0, Y1 = courses(L, cs, tw, 0.0, 0.0, True)
        fx = (L.X - X0) / (X1 - X0)
        edge = Y0 + 0.5 * cs * np.abs(2 * fx - 1)  # the tail: lowest in the slate's middle
        own = L.Y >= edge
        sh = int(round(cs * L.ppm))
        cid_b = np.roll(cid, -sh, axis=0)  # the slate of the course below, seen between the points
        rnd, rnd_b = per_cell(L, cid, 2), None
        tab = L.rng.random((int(max(cid.max(), cid_b.max())) + 1, 2)).astype(np.float32)
        rnd, rnd_b = tab[cid], tab[cid_b]
        r = np.where(own[..., None], rnd, rnd_b)
        big, fine = L.noise(0.25, beta=1.8), L.noise(0.015, beta=1.0)
        col = palette(cols, r[..., 0]) * (1 + 0.08 * (r[..., 1] - 0.5) * 2 + 0.06 * big + 0.05 * fine)[..., None]
        d = np.abs(L.Y - edge)
        above = smoothstep(0.0, 0.03, L.Y - edge)  # just over a tail's edge: lit; just under it: its shadow
        col = col * (1 - 0.5 * (1 - own) * smoothstep(0.035, 0.0, d))[..., None] * (1 + 0.08 * own * smoothstep(0.03, 0.0, d))[..., None]
        fy = np.where(own, (L.Y - edge) / cs, (L.Y - edge) / cs + 1.0).clip(0, 1.5)
        L.put(one, col, 0.012 * (1 - fy / 1.5) + 0.006 * own * (1 - above) + 0.0008 * fine, 0.62 + 0.08 * fine.clip(-1, 1))
    else:  # black glazed pantiles: S-rolled, lapped, shining
        tw = 0.235
        f = (L.X / tw) % 1.0
        k = np.floor(L.X / tw)
        r_ = np.floor(L.Y / cs)
        fy = L.Y / cs - r_
        roll = np.sin((f - 0.15) * 2 * math.pi)  # the roll and the pan
        tn_ = np.sin(k * 12.9898 + r_ * 78.233) * 43758.5453 % 1.0
        fine = L.noise(0.02, beta=1.0)
        col = mix(rgb(22, 23, 26), rgb(52, 54, 60), np.clip(0.45 + 0.3 * roll + 0.25 * (tn_ - 0.5) + 0.06 * fine, 0, 1))
        col = mix(col, rgb(86, 56, 44), smoothstep(0.86, 1.0, tn_) * 0.5)  # a few where the glaze has gone to the red clay
        col = col * (1 - 0.6 * smoothstep(0.86, 1.0, fy))[..., None] * (1 - 0.5 * smoothstep(0.04, 0.0, np.abs(f - 0.92)))[..., None]
        L.put(one, col, 0.022 * roll + 0.012 * (1 - fy), 0.22 + 0.1 * (tn_ > 0.86) * 3 + 0.04 * fine.clip(-1, 1))
    L.col = L.col * (1 + 0.07 * L.noise(1.5) + 0.05 * streaks(L, 0.08, 1.6))[..., None]
    k = 0.4 if kind == "pantile" else 1.0
    L.tint(smoothstep(1.0, 1.8, L.noise(0.08, beta=1.2)), rgb(170, 172, 150), 0.5 * k)  # lichen
    moss = smoothstep(0.7, 1.4, L.noise(0.5) + 0.4 * L.noise(0.06, beta=1.3) + 0.8 * smoothstep(0.9, 0.0, L.Y) - 0.45)
    L.tint(moss, rgb(84, 104, 46), 0.55 * k)
    L.hgt = L.hgt + 0.005 * moss * k


def fjord_paint(atl, sp):
    hx, hz, y2, fnd = sp["hx"], sp["hz"], sp["y2"], sp["fnd"]
    W, D, tn, cp = 2 * hx, 2 * hz, math.tan(sp["pitch"]), math.cos(sp["pitch"])
    sd, pf, pb, pg, pr = sp["seed"], *sp["ppm"]
    paint = np.asarray(sp["paint"], np.float32)
    ak = sp.get("ark")
    if ak:  # the front and its ark are one picture, cut in two: the wall to its eaves, the ark's bay from ak["v0"] to its peak
        top = math.ceil((ak["ye"] + ak["w"] / 2 * tn + 0.03) * pf) / pf
        L = Layer(W, top, pf, sd + 1)
        fj_wall(L, W, sp, sp["front"] + ak["wins"], False, sd + 60, lamp=(0,), ark=ak)
        atl.add("front", bb.ct_crop(L, 0.0, 0.0, W, y2 + 0.03, sd + 1))
        atl.add("ark", bb.ct_crop(L, ak["u0"], ak["v0"], ak["u0"] + ak["w"], top, sd + 1))
    else:
        L = Layer(W, y2 + 0.03, pf, sd + 1)
        fj_wall(L, W, sp, sp["front"], False, sd + 60, lamp=(0,))
        atl.add("front", L)
    L = Layer(W, y2 + 0.03, pb, sd + 2)
    fj_wall(L, W, sp, sp["back"], False, sd + 70)
    atl.add("back", L)
    L = Layer(D, y2 + hz * tn + 0.03, pg, sd + 3)
    fj_wall(L, D, sp, sp["gable"], True, sd + 80, lamp=(2,))
    atl.add("gable", L)
    L = Layer(W + 0.1, FOOT, 56, sd + 4)  # the foundation wall below the ground line
    dry_granite(L, 0.27, 0.62)
    L.tint(smoothstep(0.85, 0.2, L.Y + 0.15 * L.noise(0.5)), rgb(70, 60, 44), 0.6)
    L.shade(np.ones_like(L.hgt), 0.15)
    atl.add("footing", L)
    L = Layer(2.0, 1.3, 56, sd + 5)  # the porch's base and the steps, from 0.8 m under the ground
    dry_granite(L, 0.26, 0.5)
    L.tint(smoothstep(0.85, 0.2, L.Y + 0.15 * L.noise(0.5)), rgb(70, 60, 44), 0.6)
    L.tint(smoothstep(1.1, 0.8, L.Y) * smoothstep(0.2, 1.0, L.noise(0.4)), rgb(80, 100, 48), 0.35)
    atl.add("found", L)
    Ls = (hz + sp["over"] + 0.03) / cp
    L = Layer(W + 2 * sp["verge"] + 0.06, Ls + 0.02, pr, sd + 6)
    roof_paint(L, sp)
    atl.add("roof", L)
    L = Layer(2.2, 0.42, 64, sd + 7)  # white-painted boards: barge boards, fascias, soffits, posts, casings' edges
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.14, TRIM * 0.9, np.minimum(TRIM * 1.03, 1.0), 0.004, tone=0.12, depth=0.003)[0])
    L.tint(smoothstep(1.0, 1.9, L.noise(0.3, 0.03, 1.4)), rgb(150, 146, 136), 0.5)
    L.tint(smoothstep(0.6, 1.6, L.noise(0.5, beta=2.0)), rgb(190, 196, 176), 0.15)
    L.rough = L.rough * 0 + 0.75
    atl.add("trim", L)
    L = Layer(1.95, 1.0, 64, sd + 8)  # the wall's own boards, for the porch
    cladding(L, sp, -0.3)
    atl.add("clad", L)
    L = Layer(2.0, 0.42, 64, sd + 9)  # the porch's floor, the bench: bare boards gone grey
    L.mat(np.ones_like(L.hgt), boards(L, True, 0.105, rgb(84, 74, 62), rgb(150, 138, 120), 0.005, 0.7, rgb(150, 148, 142), 0.2)[0])
    atl.add("deck", L)
    L = Layer(1.5, 0.5, 64, sd + 10)  # granite slabs: the steps
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(158, 156, 150), rgb(126, 126, 124), 0.4, 0.004, 0.005))
    L.col = L.col * (1 - 0.1 * (L.noise(0.008, beta=0.2) > 1.4))[..., None]
    L.tint(smoothstep(0.5, 1.4, L.noise(0.3, beta=1.8)), rgb(96, 104, 70), 0.3)
    atl.add("stone", L)
    L = Layer(2.0, 0.24, 60, sd + 11)  # zinc: gutters, downpipes, the snow guards, flashings
    metal(L, rgb(122, 128, 132), rgb(166, 170, 172), bloom=rgb(204, 206, 208))
    L.rough = L.rough * 0 + 0.45
    atl.add("iron", L)
    L = Layer(1.0, 0.13, 60, sd + 12)
    L.put(np.ones_like(L.hgt), mix(rgb(16, 16, 15), rgb(44, 40, 32), np.clip(0.4 + 0.4 * L.noise(0.1, beta=1.3), 0, 1)), 0.0, 0.5, 0.5)
    atl.add("trough", L)
    L = Layer(0.9, 1.5, 84, sd + 13)  # the chimney
    if sp["stack"] == "brick":
        bk, bm = stonework(L, 0.075, 0.24, BRICK, rgb(170, 164, 150), joint=0.009, r=0.004, bulge=0.003, jh=0.0, jw=0.04, wob=0.002, tone=0.12)
        L.mat(np.ones_like(L.hgt), bk)
        L.ao = 0.75 + 0.25 * bm
        L.tint(smoothstep(0.5, 1.5, L.noise(0.2, beta=1.5)), rgb(196, 190, 176), 0.25)  # salts
    else:
        L.mat(np.ones_like(L.hgt), plaster(L, rgb(206, 202, 190), rgb(176, 172, 160), 0.4, 0.003, 0.004))
        L.shade(bb.cracks(L, 5, 0.5), 0.4)
    L.col = L.col * (1 + 0.05 * streaks(L, 0.05, 1.0))[..., None]
    L.tint(smoothstep(0.9, 1.5, L.Y + 0.15 * L.noise(0.3)), rgb(40, 36, 34), 0.55)
    L.tint(smoothstep(0.5, 0.0, L.Y) * smoothstep(0.0, 1.0, L.noise(0.3)), rgb(84, 104, 46), 0.3)
    atl.add("stack", L)
    L = Layer(0.5, 0.5, 64, sd + 14)  # its cap: a cast slab
    L.mat(np.ones_like(L.hgt), plaster(L, rgb(150, 148, 142), rgb(112, 110, 106), 0.2, 0.003, 0.003))
    L.tint(smoothstep(0.4, 1.4, L.noise(0.15, beta=1.3)), rgb(60, 56, 52), 0.4)
    atl.add("cap", L)
    L = Layer(2.7, 0.44, 64, sd + 15)
    if sp["roof"] == "pantile":
        ridge_paint(L, rgb(40, 42, 46), rgb(24, 25, 28), None, rgb(150, 146, 136), None)
        L.rough = L.rough * 0 + 0.3
    else:  # a zinc capping, in lengths, with its roll along the top
        metal(L, rgb(116, 122, 126), rgb(160, 164, 166), bloom=rgb(204, 206, 208))
        fx = (L.X / 0.45) % 1.0
        L.shade(1 - smoothstep(0.0, 0.012, np.minimum(fx, 1 - fx) * 0.45), 0.4)
        L.hgt = L.hgt + 0.01 * np.exp(-((L.Y - 0.22) / 0.04) ** 2)
        L.rough = L.rough * 0 + 0.45
    atl.add("ridge", L)
    L = Layer(1.0, 0.085, 84, sd + 16)  # the roof's edge: a slate's or a tile's
    n1 = L.noise(0.5, 0.006, 1.2)
    ec = (rgb(20, 20, 22), rgb(50, 50, 54)) if sp["roof"] == "pantile" else (rgb(44, 47, 52), rgb(92, 96, 102))
    L.put(np.ones_like(L.hgt), mix(ec[0], ec[1], np.clip(0.45 + 0.35 * n1, 0, 1)), 0.001 * n1, 0.7)
    atl.add("sedge", L)
    L = Layer(1.9, 1.05, 64, sd + 17)  # the woodpile: birch, split and stacked
    log_ends(L, 0.06, rgb(150, 112, 70), rgb(228, 200, 150), rgb(214, 208, 196), split=0.7)
    L.shade(smoothstep(0.3, 0.0, L.Y), 0.3)
    atl.add("logs", L)
    L = Layer(0.7, 0.3, 60, sd + 18)  # birch bark
    n1, n2 = L.noise(0.4, 0.02, 1.5), L.noise(0.03, 0.2, 1.0)
    L.put(np.ones_like(L.hgt), mix(rgb(150, 144, 132), rgb(226, 222, 212), np.clip(0.55 + 0.25 * n1 + 0.2 * n2, 0, 1)), 0.003 * n1, 0.8)
    L.tint(smoothstep(1.0, 1.6, L.noise(0.02, 0.1, 0.8)), rgb(40, 36, 34), 0.8)
    atl.add("bark", L)
    L = Layer(0.22, 0.22, 60, sd + 19)
    end_grain(L, rgb(150, 112, 70), rgb(228, 200, 150), 8)
    atl.add("logend", L)
    if sp.get("pole"):
        L = Layer(1.5, 0.34, 64, sd + 20)  # the pennant: red, a blue stripe edged with white along it
        L.put(np.ones_like(L.hgt), rgb(186, 32, 44) * (1 + 0.05 * L.noise(0.3))[..., None], 0.001 * L.noise(0.2), 0.75)
        L.put(L.rect(-1, 0.10, 9, 0.24, 0.6), rgb(238, 236, 230), None, 0.75)
        L.put(L.rect(-1, 0.135, 9, 0.205, 0.6), rgb(28, 50, 110), None, 0.75)
        atl.add("flag", L)
    atl.add("weeds", grass_card(rgb(70, 112, 44), rgb(128, 160, 66), sd + 21, flowers=[rgb(244, 214, 50)]))


def fj_skut(m, R, sp, mid):
    """A lean-to shed (skut) against the gable sp["skut"] (-1 / 1): boarded as the house, on the same foundation
    wall; a slated roof falling away from the gable under its loft window; a door of bare planks in its front."""
    full = not mid
    q, g = FJ_SKUT, sp["skut"]
    hx, hz, fnd = sp["hx"], sp["hz"], sp["fnd"]
    tr, ir, dk = R["trim"], R["iron"], R["deck"]
    tw, wx, dz, ye, yi = q["tile"], q["wx"] * q["tile"], q["wz"] * q["tile"], q["ye"], q["yi"]
    xi, xo, za = g * hx, g * (hx + wx), -hz + q["z0"]
    zb = za + dz

    def face(o, ud, nd, n, h0, h1):  # its boards come round every `tw`
        for k in range(n):
            w = Wall(m, R["back"], o, ud, nd, uoff=q["u"] - k * tw)
            ha, hb = h0 + (h1 - h0) * k / n, h0 + (h1 - h0) * (k + 1) / n
            w.fill([(k * tw, 0), ((k + 1) * tw, 0), ((k + 1) * tw, hb), (k * tw, ha)])
        w = Wall(m, R["back"], o, ud, nd)
        m.quad(R["footing"], w.P(0, -FOOT, 0), w.P(n * tw, -FOOT, 0), w.P(n * tw, 0, 0), w.P(0, 0, 0), nd, rnd=False, u0=0.0, v0=0.0)
        return w
    face((xo, 0, za if g < 0 else zb), (0, 0, -g), (g, 0, 0), q["wz"], ye, ye)
    wf = face((min(xi, xo), 0, zb), (1, 0, 0), (0, 0, 1), q["wx"], *((ye, yi) if g < 0 else (yi, ye)))
    face((max(xi, xo), 0, za), (-1, 0, 0), (0, 0, -1), q["wx"], *((yi, ye) if g < 0 else (ye, yi)))
    for zc, s in ((za, -1), (zb, 1)):  # the corner boards
        lo, hi = V(xo - g * 0.115, fnd, zc - s * 0.115), V(xo + g * 0.024, ye + 0.02, zc + s * 0.024)
        m.box(tr, np.minimum(lo, hi), np.maximum(lo, hi), "y", skip="-y+y")
    # The door: bare planks gone grey, a white casing, a stone before it.
    ua = wx / 2 - 0.4 + (0.12 if g < 0 else -0.12)
    ub, va, vb = ua + 0.8, 0.3, 2.0
    m.poly([wf.P(ua, va, 0.03), wf.P(ub, va, 0.03), wf.P(ub, vb, 0.03), wf.P(ua, vb, 0.03)], [dk.uv(0.05, 0.01), dk.uv(0.05, 0.41), dk.uv(0.05 + vb - va, 0.41), dk.uv(0.05 + vb - va, 0.01)], (0, 0, 1))
    for a, b in (((ua - 0.08, va), (ua, vb + 0.08)), ((ub, va), (ub + 0.08, vb + 0.08)), ((ua, vb), (ub, vb + 0.08))):
        m.box(tr, wf.P(*a, 0.0), wf.P(*b, 0.045), "y" if b[1] - a[1] > 0.5 else "x", skip="-z")
    if full:
        for v in (va + 0.25, vb - 0.25):  # its ledges, its latch
            m.box(dk, wf.P(ua + 0.02, v - 0.05, 0.03), wf.P(ub - 0.02, v + 0.05, 0.05), "x", skip="-z")
        m.box(ir, wf.P(ub - 0.12, 1.2, 0.03), wf.P(ub - 0.07, 1.3, 0.065), "y", skip="-z")
    m.box(R["stone"], wf.P(ua - 0.1, -0.3, 0.0), wf.P(ub + 0.1, va - 0.02, 0.4), "x", skip="-y-z")
    # The roof.
    P = Mesh(sp["seed"] + 5)
    over, vg, rb, t0, lap = q["over"], q["verge"], q["rb"], 0.012, 0.016
    pl = math.atan((yi - ye) / wx)
    l0, l1, zt = -dz / 2 - vg, dz / 2 + vg, wx + over
    bed, Ls, nc = course_roof(P, R["roof"], R["sedge"], l0, l1, zt, yi + rb - zt * math.tan(pl), pl, sp["course"], [l0, l1], None, sp["seed"] + 5, 3 if mid else 1, 0.5, lap, t0, sides=(1,), verge=(False, False))
    dd = V(0, -0.15, 0)
    P.quad(tr, bed(l0, 0, 1, -0.02), bed(l1, 0, 1, -0.02), bed(l1, Ls, 1, -0.02), bed(l0, Ls, 1, -0.02), (0, -1, 0))  # its boarded underside
    for x, gg in ((l0, -1), (l1, 1)):  # the barge boards
        a, b = bed(x, 0, 1, 0.0), bed(x, Ls, 1, 0.0)
        P.quad(tr, a + dd, b + dd, b + V(0, 0.03, 0), a + V(0, 0.03, 0), (gg, 0, 0))
        if full:
            ti = V(-gg * 0.03, 0, 0)
            P.quad(tr, a + dd + ti, b + dd + ti, b + ti, a + ti, (-gg, 0, 0))
            P.quad(tr, a + dd, b + dd, b + dd + ti, a + dd + ti, (0, -1, 0))
    a, b = bed(l0, 0, 1, 0.0), bed(l1, 0, 1, 0.0)
    P.quad(tr, a + dd, b + dd, b + V(0, 0.012, 0), a + V(0, 0.012, 0), (0, 0, 1))  # the fascia
    if full:
        ti = V(0, 0, -0.03)
        P.quad(tr, a + dd + ti, b + dd + ti, b + ti, a + ti, (0, 0, -1))
        P.quad(tr, a + dd, b + dd, b + dd + ti, a + dd + ti, (0, -1, 0))
    top = bed(0, Ls, 1, t0 + lap)[1]  # zinc where the slates meet the gable
    P.quad(ir, (-dz / 2, top - 0.03, 0.03), (dz / 2, top - 0.03, 0.03), (dz / 2, top + 0.1, 0.03), (-dz / 2, top + 0.1, 0.03), (0, 0, 1))
    P.quad(ir, bed(-dz / 2, Ls - 0.12, 1, t0 + lap + 0.006), bed(dz / 2, Ls - 0.12, 1, t0 + lap + 0.006), (dz / 2, top - 0.02, 0.03), (-dz / 2, top - 0.02, 0.03), (0, 1, 0.3))
    cr_turn(m, P, (xi, 0, (za + zb) / 2), -g)


def fj_ark_dims(sp):
    """An ark's middle (x), half its width, its eaves' and its tiles' reach from the middle, its bed at the ridge,
    and z where that ridge runs into the main roof's bed (the valleys' head)."""
    ak, tn = sp["ark"], math.tan(sp["pitch"])
    hw = ak["w"] / 2
    ya = ak["ye"] + ak["rb"] + hw * tn
    return ak["u0"] + hw - sp["hx"], hw, hw + ak["over"], hw + ak["over"] + 0.03, ya, sp["hz"] - (ya - sp["y2"] - sp["rb"]) / tn


def fj_cut_slope(m, rf, sg, bed, Ls, pitch, cs, step, xa, xb, seed, lap, t0, gap, breaks, uc=0.035):
    """The front slope of a course_roof() (its bed(), from xa to xb, the same tails) with a gap in it for an ark:
    gap(s) -> the gap's two sides (x) s metres up the slope; breaks: where they turn."""
    cp, sn = math.cos(pitch), math.sin(pitch)
    nc = int(math.ceil(Ls / cs - 1e-6))
    jit = np.random.default_rng(seed).uniform(-1, 1, (nc + 1, 2))
    ss = [min(i * cs, Ls) for i in range(0, nc, step)] + [Ls]
    nrm, dn = V(0, cp, sn), V(0, -sn, cp)
    for i, (s0, s1) in enumerate(zip(ss, ss[1:])):
        la, lb = t0 + lap * (1 + 0.3 * jit[i, 0]), t0 + lap * (1 + 0.3 * jit[i, 1])

        def pt(x, s):
            return bed(x, s, 1, (la + (lb - la) * (x - xa) / (xb - xa)) * (s1 - s) / (s1 - s0) + t0 * (s - s0) / (s1 - s0))
        cuts = [s0] + [b for b in breaks if s0 + 1e-6 < b < s1 - 1e-6] + [s1]
        for sa, sb in zip(cuts, cuts[1:]):
            ga, gb = gap(sa + 1e-6), gap(sb - 1e-6)
            if ga[1] - ga[0] < 1e-6 and gb[1] - gb[0] < 1e-6:
                runs = [((xa, xb), (xa, xb))]
            else:
                runs = [((xa, ga[0]), (xa, gb[0])), ((ga[1], xb), (gb[1], xb))]
            for (a0, a1), (b0, b1) in runs:
                m.poly([pt(a0, sa), pt(a1, sa), pt(b1, sb), pt(b0, sb)], [rf.uv(a0 - xa, sa), rf.uv(a1 - xa, sa), rf.uv(b1 - xa, sb), rf.uv(b0 - xa, sb)], nrm)
        g0 = gap(s0 + 1e-6)
        lo = -0.012 if i == 0 else t0
        for a0, a1 in [(xa, xb)] if g0[1] - g0[0] < 1e-6 else [(xa, g0[0]), (g0[1], xb)]:
            m.quad(sg, bed(a0, s0, 1, lo), bed(a1, s0, 1, lo), pt(a1, s0), pt(a0, s0), dn)
    for x, g in ((xa, -1), (xb, 1)):
        ct_flat(m, sg, [bed(x, 0, 1, -uc), bed(x, Ls, 1, -uc), bed(x, Ls, 1, t0 + lap / 2), bed(x, 0, 1, t0 + lap / 2)], (g, 0, 0))


def fj_ark(m, R, sp, mid, mbed, sd_):
    """An ark's roof, at the main roof's pitch, its ridge square to the main one and under it: tiles in courses to
    the two valleys (zinc, the tiles stopping short of their lines), ridge tiles running into the main slope, boxed
    eaves scribed to it, barge boards and a boarded verge over its gable; its cheeks over the main roof and their
    flashings; where the main eaves stop against it. mbed(x, s, side, lift): the main roof's bed."""
    full = not mid
    ak, hz, y2 = sp["ark"], sp["hz"], sp["y2"]
    tn, cp, sn = math.tan(sp["pitch"]), math.cos(sp["pitch"]), math.sin(sp["pitch"])
    xc, hw, da, dt, ya, zend = fj_ark_dims(sp)
    tr, ir, rf, sg, rg, cl = R["trim"], R["iron"], R["roof"], R["sedge"], R["ridge"], R["clad"]
    cs, t0, lap, c = sp["course"], 0.012, (0.03 if sp["roof"] == "pantile" else 0.016), FJ_VC
    zf, ze = hz + ak["verge"], hz + sp["over"]
    Ls, yt = dt / cp, ya - dt * tn
    bedm = lambda z: y2 + sp["rb"] + (hz - z) * tn  # noqa: E731  (the main roof's bed)
    zat = lambda y, lift=0.03: hz - (y - lift / cp - y2 - sp["rb"]) / tn  # noqa: E731  (where the main roof's tiles come up to y)

    def bed(g, z, s, lift=0.0):
        return V(xc + g * (dt - s * cp + lift * sn), yt + s * sn + lift * cp, z)
    nc = int(math.ceil(Ls / cs - 1e-6))
    ss = [min(i * cs, Ls) for i in range(0, nc, 3 if mid else 1)] + [Ls]
    jit = np.random.default_rng(sp["seed"] + 7).uniform(-1, 1, (nc + 1, 2))
    zt_ = zf + 0.02
    for g in (1, -1):
        nrm, dn = V(g * sn, cp, 0), V(g * cp, -sn, 0)
        for i, (s0, s1) in enumerate(zip(ss, ss[1:])):
            la, lb = t0 + lap * (1 + 0.3 * jit[i, 0]), t0 + lap * (1 + 0.3 * jit[i, 1])
            z0, z1 = zend + dt - s0 * cp + c, zend + dt - s1 * cp + c  # short of the valley
            A, B = bed(g, zt_, s0, la), bed(g, z0, s0, lb)
            m.poly([A, B, bed(g, z1, s1, t0), bed(g, zt_, s1, t0)],
                   [rf.uv(0.3, s0), rf.uv(0.3 + zt_ - z0, s0), rf.uv(0.3 + zt_ - z1, s1), rf.uv(0.3, s1)], nrm)
            lo = -0.012 if i == 0 else t0
            m.quad(sg, bed(g, zt_, s0, lo), bed(g, z0, s0, lo), B, A, dn)
        ct_flat(m, sg, [bed(g, zt_, 0, -0.035), bed(g, zt_, Ls, -0.035), bed(g, zt_, Ls, t0 + lap / 2), bed(g, zt_, 0, t0 + lap / 2)], (0, 0, 1))
        # the valley: zinc on the two beds, under the tiles' cut ends; at its foot an apron out over the main roof's tiles
        lz = 0.006 / cp
        pv = lambda z: V(xc + g * (z - zend), bedm(z) + lz, z)  # noqa: E731
        zh, zv = zend - 0.03, zend + dt
        m.quad(ir, pv(zh), pv(zv), pv(zv) + V(g * 0.2, 0, 0), pv(zh) + V(g * 0.2, 0, 0), (0, cp, sn))
        m.quad(ir, pv(zh), pv(zv), pv(zv) + V(0, 0, 0.2), pv(zh) + V(0, 0, 0.2), (g * sn, cp, 0))
        if full:
            xi, xo = xc + g * (hw + 0.01), xc + g * (dt + c + 0.01)
            m.quad(ir, V(xi, bedm(zv) + lz, zv), V(xo, bedm(zv) + lz, zv), V(xo, bedm(zv + 0.15) + 0.058 / cp, zv + 0.15), V(xi, bedm(zv + 0.15) + 0.058 / cp, zv + 0.15), (0, cp, sn))
        # the eaves: a fascia and a boarded soffit, both scribed to the main roof
        xf, xw = xc + g * da, xc + g * hw
        yf = ya - da * tn
        yb = yf - sd_ - 0.02
        ct_flat(m, tr, [(xf, yb, zf), (xf, yb, zat(yb) - 0.02), (xf, yf, zat(yf) - 0.02), (xf, yf, zf)], (g, 0, 0))
        y1, y2s = yf - sd_, ya - hw * tn - sd_
        ct_flat(m, tr, [(xf, y1, zf), (xf, y1, zat(y1) - 0.02), (xw, y2s, zat(y2s) - 0.02), (xw, y2s, zf)], (0, -1, 0))
        # the verge over the gable: its boarded soffit, the barge board
        ct_flat(m, tr, [(xw, y2s, hz), (xc, ya - sd_, hz), (xc, ya - sd_, zf - 0.03), (xw, y2s, zf - 0.03)], (0, -1, 0))
        a, b, dd = V(xf, yf, zf), V(xc, ya, zf), V(0, -(sd_ + 0.05), 0)
        m.quad(tr, a + dd, b + dd, b + V(0, 0.012, 0), a + V(0, 0.012, 0), (0, 0, 1))
        if full:
            ti = V(0, 0, -0.03)
            m.quad(tr, a + dd + ti, b + dd + ti, b + ti, a + ti, (0, 0, -1))
            m.quad(tr, a + dd, b + dd, b + dd + ti, a + dd + ti, (0, -1, 0))
            m.quad(tr, a + dd + ti, a + dd, a, a + ti, (g, 0, 0))
        # the cheek: the ark's side over the main roof, boarded, zinc turned up it from under the tiles
        ys = bedm(hz) + 0.02
        zc = zat(y2s, 0.0) - 0.03
        m.poly([V(xw, ys, hz), V(xw, y2s, hz), V(xw, y2s, zc)], [cl.uv(0.05, 0.1), cl.uv(0.05, 0.1 + y2s - ys), cl.uv(0.05 + hz - zc, 0.1 + y2s - ys)], (g, 0, 0))
        if full:
            xz, zb_ = xw + g * 0.008, zat(y2s - 0.11, 0.0)
            m.quad(ir, V(xz, bedm(hz), hz), V(xz, bedm(zb_), zb_), V(xz, bedm(zb_) + 0.13, zb_), V(xz, bedm(hz) + 0.13, hz), (g, 0, 0))
        # the main roof stops against it: the eaves' boxed end, the tiles' edge over it
        yfm = bedm(ze)
        ct_flat(m, tr, [(xw, yfm - sd_ - 0.02, ze), (xw, yfm, ze), (xw, bedm(hz), hz), (xw, y2 - 0.07, hz)], (-g, 0, 0))
        sw = (ze + 0.03 - hz) / cp
        ct_flat(m, sg, [mbed(xw, 0, 1, -0.035), mbed(xw, sw, 1, -0.035), mbed(xw, sw, 1, t0 + lap / 2), mbed(xw, 0, 1, t0 + lap / 2)], (-g, 0, 0))
    # The ridge: tiles from over the barge boards back into the main slope.
    lift, rise, drop = t0 + lap, 0.05, 0.17
    ytop = ya + lift / cp + rise
    top = lambda z: V(xc, ytop, z)  # noqa: E731
    wing = lambda g, z: bed(g, z, Ls - drop, lift + 0.016)  # noqa: E731
    za, zb, zw = zf + 0.05, zat(ytop, lift) - 0.04, zat(wing(1, 0)[1], lift) - 0.04
    n = max(1, int(round((za - zb) / 0.45))) if full else 1
    for k in range(n):
        z0, z1 = za + (zb - za) * k / n, za + (zb - za) * (k + 1) / n
        ua, ub = (0.45 * (k % 6) + 0.004, 0.45 * (k % 6 + 1) - 0.004) if n > 2 else (0.004, rg.wm - 0.004)
        for g in (1, -1):
            wa, wb = wing(g, z0), wing(g, zw if k == n - 1 else z1)
            v0, v1 = (0.0, rg.hm / 2) if g > 0 else (rg.hm, rg.hm / 2)
            m.poly([wa, wb, top(z1), top(z0)], [rg.uv(ua, v0), rg.uv(ub, v0), rg.uv(ub, v1), rg.uv(ua, v1)], (g * sn, cp, 0))
            if full:
                dn = V(-g * 0.02 * sn, -0.02 * cp, 0)
                m.poly([wa + dn, wb + dn, wb, wa], [rg.uv(ua, v0), rg.uv(ub, v0), rg.uv(ub, abs(v0 - 0.02)), rg.uv(ua, abs(v0 - 0.02))], (g * cp, -sn, 0))
    for g in (1, -1):
        ct_flat(m, rg, [wing(g, za), top(za), V(xc, ya, za)], (0, 0, 1))


def fjord_build(R, sp, mid=False):
    m = Mesh(sp["seed"])
    full = not mid
    low = sp.get("low", 0.0)
    hx, hz, y2, fnd, fl = sp["hx"], sp["hz"], sp["y2"] - low, sp["fnd"], sp["floor"]
    W, D = 2 * hx, 2 * hz
    tn, cp, sn = math.tan(sp["pitch"]), math.cos(sp["pitch"]), math.sin(sp["pitch"])
    over, verge, rb = sp["over"], sp["verge"], sp["rb"]
    tr, ir, fg, fd, stn, dk, cl = R["trim"], R["iron"], R["footing"], R["found"], R["stone"], R["deck"], R["clad"]
    cw, cpd, sb = FJ_CW, FJ_CP, 0.04  # (the foundation stands `sb` back from the boards)
    ak = sp.get("ark")
    for reg, o, ud, nd, wd, opens, gable in ((R["front"], (-hx, 0, hz), (1, 0, 0), (0, 0, 1), W, sp["front"], False),
                                             (R["back"], (hx, 0, -hz), (-1, 0, 0), (0, 0, -1), W, sp["back"], False),
                                             (R["gable"], (hx, 0, hz), (0, 0, -1), (1, 0, 0), D, sp["gable"], True),
                                             (R["gable"], (-hx, 0, -hz), (0, 0, 1), (-1, 0, 0), D, sp["gable"], True)):
        w = Wall(m, reg, o, ud, nd)
        poly = [(0, fnd), (wd, fnd), (wd, y2), (wd / 2, y2 + hz * tn), (0, y2)] if gable else [(0, fnd), (wd, fnd), (wd, y2), (0, y2)]
        if low:
            wu, ys = Wall(m, reg, o, ud, nd, voff=low), FJ_SPLIT - low
            up = [(q[0], q[1], q[2] - low, q[3], q[4] - low) for q in opens if q[4] > ys]
            w.fill([(0, fnd), (wd, fnd), (wd, ys), (0, ys)], [q[1:] for q in opens if q[4] <= ys])
            wu.fill([(0, ys), (wd, ys)] + poly[2:], [q[1:] for q in up])
            ow = [(w, q) for q in opens if q[4] <= ys] + [(wu, q) for q in up]
        elif reg is R["front"] and ak:  # the wall to under the ark's bay, the eaves' height either side; the bay itself
            wu, u0a, u1a, v0a = w, ak["u0"], ak["u0"] + ak["w"], ak["v0"]
            w.fill([(0, fnd), (wd, fnd), (wd, v0a), (0, v0a)], [q[1:] for q in opens])
            w.fill([(0, v0a), (u0a, v0a), (u0a, y2), (0, y2)])
            w.fill([(u1a, v0a), (wd, v0a), (wd, y2), (u1a, y2)])
            wa = Wall(m, R["ark"], o, ud, nd, uoff=-u0a, voff=-v0a)
            wa.fill([(u0a, v0a), (u1a, v0a), (u1a, ak["ye"]), ((u0a + u1a) / 2, ak["ye"] + ak["w"] / 2 * tn), (u0a, ak["ye"])], [q[1:] for q in ak["wins"]])
            ow = [(w, q) for q in opens] + [(wa, q) for q in ak["wins"]]
        else:
            wu = w
            w.fill(poly, [q[1:] for q in opens])
            ow = [(w, q) for q in opens]
        w.face([(sb, 0, -sb), (wd - sb, 0, -sb), (wd - sb, fnd, -sb), (sb, fnd, -sb)])
        m.quad(fg, w.P(sb, -FOOT, -sb), w.P(wd - sb, -FOOT, -sb), w.P(wd - sb, 0, -sb), w.P(sb, 0, -sb), nd, rnd=False, u0=0.0, v0=0.0)
        m.quad(tr, w.P(0, fnd, -sb), w.P(wd, fnd, -sb), w.P(wd, fnd, 0), w.P(0, fnd, 0), (0, -1, 0))  # under the boards' feet
        # The corner boards and the water board along the foot, standing proud; the belt board across a gable.
        ca, cb = (0.0, wd) if gable else (-0.024, wd + 0.024)
        w.ebox(ca, fnd, 0.115, y2 - 0.01, 0.024, sides="rb" if gable else "rbl")
        w.ebox(wd - 0.115, fnd, cb, y2 - 0.01, 0.024, sides="lb" if gable else "lbr")
        if full:
            w.ebox(0.115, fnd, wd - 0.115, fnd + 0.075, 0.03, sides="tb")
            if gable:
                wu.ebox(0, y2 - 0.01, wd, y2 + 0.085, 0.03, sides="tb")
        for w, (kind, u0, v0, u1, v1) in ow:
            if kind == "door":
                w.opening(u0, v0, u1, v1, 0.09, tr, casing=(cw, cpd) if full else None)
                if full:
                    w.ebox(u0 - cw - 0.03, v1 + cw, u1 + cw + 0.03, v1 + cw + 0.035, 0.07)
                    m.box(ir, w.P(u1 - 0.1, v0 + 0.98, -0.09), w.P(u1 - 0.05, v0 + 1.06, -0.03), "x", skip="-z")
                continue
            w.opening(u0, v0, u1, v1, 0.07, tr, casing=(cw, cpd) if full else None)
            if full:
                w.ebox(u0 - cw - 0.03, v1 + cw, u1 + cw + 0.03, v1 + cw + 0.035, 0.075)  # the drip cap
                w.ebox(u0 - cw - 0.03, v0 - cw - 0.035, u1 + cw + 0.03, v0 - cw, 0.065)  # the sill's nose
                frame(w, u0, v0, u1, v1, 0.07, *FJ_PANES[kind], FJ_FW, FJ_MW)
    # The roof.
    cs, t0, lap = sp["course"], 0.012, (0.03 if sp["roof"] == "pantile" else 0.016)
    zt = hz + over + 0.03
    ybt = y2 + rb - (over + 0.03) * tn
    l0, l1 = -hx - verge, hx + verge
    xs_ = [l0 - 0.02, l1 + 0.02] if mid or sp["roof"] != "slate" else [float(v) for v in np.linspace(l0 - 0.02, l1 + 0.02, 6)]
    bed, Ls, nc = course_roof(m, R["roof"], R["sedge"], l0 - 0.02, l1 + 0.02, zt, ybt, sp["pitch"], cs, xs_, None, sp["seed"] + 1, 3 if mid else 1, 0.0, lap, t0,
                              sides=(-1,) if ak else (1, -1))
    spans = [(l0, l1)]  # the front eaves' lengths
    if ak:  # the front slope stops at the ark's cheeks and its valleys
        axc, ahw, _, adt, _, azend = fj_ark_dims(sp)
        zv_ = azend + adt

        def gap(s):
            z = zt - s * cp
            h = ahw if z > zv_ else max(0.0, z - azend + FJ_VC)
            return axc - h, axc + h
        fj_cut_slope(m, R["roof"], R["sedge"], bed, Ls, sp["pitch"], cs, 3 if mid else 1, l0 - 0.02, l1 + 0.02, sp["seed"] + 1, lap, t0, gap,
                     [(zt - zv_) / cp, (zt - azend + FJ_VC) / cp])
        spans = [(l0, axc - ahw), (axc + ahw, l1)]
    bedz = lambda z: y2 + rb + (hz - abs(z)) * tn  # noqa: E731
    ysl = lambda z: bedz(z) + (t0 + lap) / cp  # noqa: E731
    ridge_run(m, R["ridge"], R["ridge"], bed, Ls, sp["pitch"], l0 - 0.03, l1 + 0.03, int(round((l1 - l0) / 0.45)) if full and sp["roof"] == "pantile" else 2, t0 + lap, False,
              drop=0.17, rise=0.05 if sp["roof"] == "pantile" else 0.03)
    sd_ = 0.16  # the roof's depth: rafters boxed in with a boarded soffit
    for side in (1, -1):
        # the eaves: a fascia on the rafters' feet, the soffit back to the wall
        ze = hz + over
        yf = bedz(ze)
        for e0, e1 in spans if side > 0 else [(l0, l1)]:
            m.quad(tr, (e0, yf - sd_ - 0.02, side * ze), (e1, yf - sd_ - 0.02, side * ze), (e1, yf, side * ze), (e0, yf, side * ze), (0, 0, side))
            m.quad(tr, (e0, y2 - 0.07, side * hz), (e1, y2 - 0.07, side * hz), (e1, yf - sd_, side * ze), (e0, yf - sd_, side * ze), (0, -1, 0))
        # the verges: a barge board each end, the boarded soffit over the gable
        for x, g in ((l0, -1), (l1, 1)):
            a, b = bed(x, 0, side, 0.0), bed(x, Ls, side, 0.0)
            dd = V(0, -(sd_ + 0.05), 0)
            m.quad(tr, a + dd, b + dd, b + V(0, 0.012, 0), a + V(0, 0.012, 0), (g, 0, 0))
            xi = x - g * 0.03
            if full:
                m.quad(tr, V(xi, *(a + dd)[1:]), V(xi, *(b + dd)[1:]), V(xi, *b[1:]), V(xi, *a[1:]), (-g, 0, 0))
                m.quad(tr, a + dd, b + dd, V(xi, *(b + dd)[1:]), V(xi, *(a + dd)[1:]), (0, -1, 0))
                m.quad(tr, a + dd, V(xi, *(a + dd)[1:]), V(xi, *a[1:]), a, (0, 0, side))
            sa, sb_ = V(g * hx, bedz(hz) - sd_, side * hz), V(g * hx, bedz(0) - sd_, 0)
            m.quad(tr, sa, sb_, V(xi, sb_[1], 0), V(xi, sa[1], side * hz), (0, -1, 0))
            m.quad(tr, V(g * hx, bedz(ze) - sd_, side * ze), sa, V(xi, sa[1], side * hz), V(xi, bedz(ze) - sd_, side * ze), (0, -1, 0))
        # the gutter and its downpipe (each side of an ark, a length of its own falling to its own corner)
        zg, yg, fall = ze + 0.065, yf - 0.035, 0.025
        xp = side * (hx - 0.2)
        ge = hx + verge - 0.02
        gut = [(-xp / abs(xp) * ge, xp / abs(xp) * ge, xp, fall, 6)]  # from, to (its outlet's end), the downpipe, the fall, brackets
        if ak and side > 0:
            gut = [(spans[0][1] - 0.04, -ge, -(hx - 0.2), fall * 0.6, 4), (spans[1][0] + 0.04, ge, hx - 0.2, fall * 0.4, 2)]
        for ga, gb, xp, fall, nb in gut:
            a, b = (ga, yg, side * zg), (gb, yg - fall, side * zg)
            ct_gutter(m, R, a, b, (0, 0, side), r=0.06, n=6 if full else 3, brackets=nb if full else 0)
            zw, yo = hz + 0.024 + 0.045, yg - fall - 0.05
            if full:
                ct_pipe(m, ir, [(xp, yo, side * zg), (xp, yo - 0.1, side * zg), (xp, yo - 0.5, side * zw), (xp, 0.32, side * zw), (xp, 0.22, side * (zw + 0.03)), (xp, 0.15, side * (zw + 0.13))], 0.038, 8)
                for y in (y2 - 0.9, 0.9):
                    m.cyl(ir, (xp, y - 0.02, side * zw), (xp, y + 0.02, side * zw), 0.048, 0.048, 8, caps=(True, True), ref=(1, 0, 0))
                m.box(stn, (xp - 0.22, -0.3, side * (hz + 0.28) - 0.22), (xp + 0.22, 0.04, side * (hz + 0.28) + 0.22), "x", skip="-y")  # the splash stone
            else:
                m.beam(ir, (xp, yo, side * zg), (xp, yo - 0.5, side * zw), 0.075, 0.075, up=(1, 0, 0), caps=(False, False))
                m.beam(ir, (xp, yo - 0.48, side * zw), (xp, 0.2, side * zw), 0.075, 0.075, up=(0, 0, 1), caps=(False, False))
    if ak:
        fj_ark(m, R, sp, mid, bed, sd_)
    # The chimney through the ridge: its flashing, its cap on four feet.
    cx, sw = sp["cx"], 0.29
    yr = bedz(0)
    ytop = yr + 0.95
    m.box(R["stack"], (cx - sw, bedz(sw) - 0.1, -sw), (cx + sw, ytop, sw), None, end=R["cap"], skip="-y")
    if sp["stack"] == "brick":  # two oversailing courses
        m.box(R["stack"], (cx - sw - 0.035, ytop - 0.16, -sw - 0.035), (cx + sw + 0.035, ytop, sw + 0.035), None, end=R["cap"])
    if full:
        flashing(m, ir, ysl, cx - sw, cx + sw, sw, [(cx - sw, -1), (cx + sw, 1)])
        for ax, az in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            px, pz = cx + ax * (sw - 0.07), az * (sw - 0.07)
            m.box(R["cap"], (px - 0.045, ytop, pz - 0.045), (px + 0.045, ytop + 0.13, pz + 0.045), None, skip="-y+y")
    m.box(R["cap"], (cx - sw - 0.07, ytop + (0.13 if full else 0.0), -sw - 0.07), (cx + sw + 0.07, ytop + 0.19, sw + 0.07), "x", end=R["cap"])
    # The porch: a boarded stone base, granite steps, posts, a small gable roof with its own barge boards.
    dx, pw, pd, py, pp = sp["dx"], sp["pw"], sp["pd"], sp["py"], sp["ppitch"]
    zp = hz + pd
    m.box(fd, (dx - pw, -FOOT, hz - sb), (dx + pw, fl - 0.13, zp), None, skip="-y+y-z", rnd=False)
    m.box(dk, (dx - pw - 0.03, fl - 0.13, hz), (dx + pw + 0.03, fl - 0.05, zp + 0.04), "x", skip="-z")
    for i, (h, za, zb) in enumerate(((fl - 0.05 - 0.165, zp, zp + 0.27), (fl - 0.05 - 0.33, zp + 0.27, zp + 0.54))):
        m.box(fd, (dx - 0.7, -FOOT, za), (dx + 0.7, h - 0.05, zb), None, skip="-y+y-z", rnd=False)
        m.box(stn, (dx - 0.74, h - 0.05, za - 0.02), (dx + 0.74, h, zb + 0.02), "x", skip="-z")
    if sp.get("stoop"):  # no porch: a newel at each corner of the landing, a boarded rail back to the wall
        for s in (1, -1):
            xq = dx + s * (pw - 0.06)
            m.beam(tr, (xq, fl - 0.05, zp - 0.07), (xq, fl + 0.95, zp - 0.07), 0.1, 0.1, up=(0, 0, 1), caps=(False, True))
            a, b = V(xq, fl - 0.05, hz), V(xq, fl - 0.05, zp - 0.12)
            for out in (s, -s):
                a_, b_ = a + V(out * 0.012, 0, 0), b + V(out * 0.012, 0, 0)
                m.poly([a_, b_, b_ + UP * 0.9, a_ + UP * 0.9], [cl.uv(0.02, 0.05), cl.uv(0.02 + pd - 0.12, 0.05), cl.uv(0.02 + pd - 0.12, 0.95), cl.uv(0.02, 0.95)], (out, 0, 0))
            m.beam(tr, a + UP * 0.93, b + UP * 0.93, 0.09, 0.06, caps=(False, False))
    else:
        P = Mesh(sp["seed"] + 2)
        bb.gable_roof(P, "z", pw, 0.16, py, pp, hz, zp + 0.2, 0.06, R["roof"], tr, tr)
        m.merge(P, lambda p: p + V(dx, 0, 0))
        pt = math.tan(pp)
        for s in (1, -1):
            xq = dx + s * (pw - 0.06)
            m.beam(tr, (xq, fl - 0.05, zp - 0.07), (xq, py - 0.1, zp - 0.07), 0.1, 0.1, up=(0, 0, 1), caps=(False, False))
            m.beam(tr, (xq, py - 0.05, hz), (xq, py - 0.05, zp + 0.02), 0.1, 0.12, caps=(False, True))
            # the side: boarded below a rail
            a, b = V(xq, fl - 0.05, hz), V(xq, fl - 0.05, zp - 0.12)
            for out in (s, -s):
                a_, b_ = a + V(out * 0.012, 0, 0), b + V(out * 0.012, 0, 0)
                m.poly([a_, b_, b_ + UP * 0.9, a_ + UP * 0.9], [cl.uv(0.02, 0.05), cl.uv(0.02 + pd - 0.12, 0.05), cl.uv(0.02 + pd - 0.12, 0.95), cl.uv(0.02, 0.95)], (out, 0, 0))
            if full:
                m.beam(tr, a + UP * 0.93, b + UP * 0.93, 0.09, 0.06, caps=(False, False))
                m.beam(tr, (xq, fl - 0.05, hz + 0.045), (xq, py - 0.1, hz + 0.045), 0.1, 0.05, up=(0, 0, 1), caps=(False, False))
                # the porch's barge board
                ea, eb = V(dx + s * (pw + 0.16), py - 0.16 * pt + 0.07, zp + 0.215), V(dx, py + pw * pt + 0.07, zp + 0.215)
                m.quad(tr, ea - UP * 0.15, eb - UP * 0.15, eb + UP * 0.012, ea + UP * 0.012, (0, 0, 1))
        m.beam(tr, (dx - pw + 0.06, py - 0.05, zp - 0.07), (dx + pw - 0.06, py - 0.05, zp - 0.07), 0.1, 0.12, up=(0, 1, 0), caps=(False, False))
        g0, g1, g2 = V(dx - pw + 0.02, py, zp - 0.06), V(dx + pw - 0.02, py, zp - 0.06), V(dx, py + (pw - 0.02) * pt, zp - 0.06)
        m.poly([g0, g1, g2], [cl.uv(0.02, 0.05), cl.uv(2 * pw - 0.02, 0.05), cl.uv(pw, 0.05 + (pw - 0.02) * pt)], (0, 0, 1))
    if sp.get("skut"):
        fj_skut(m, R, sp, mid)
    if sp.get("pole"):  # the flagpole, its pennant hanging out on the wind
        fx_, fz_ = -hx - 1.6, 1.2
        m.cyl(tr, (fx_, -FOOT, fz_), (fx_, 5.7, fz_), 0.05, 0.03, 7 if full else 4, caps=(False, True), ref=(1, 0, 0))
        m.cyl(ir, (fx_, 5.7, fz_), (fx_, 5.78, fz_), 0.045, 0.02, 6, caps=(False, True), ref=(1, 0, 0))
        fgr = R["flag"]
        pts = [V(fx_ + 0.03, 5.55, fz_), V(fx_ + 0.03, 5.22, fz_), V(fx_ + 0.75, 5.2, fz_ - 0.1), V(fx_ + 1.4, 5.02, fz_ - 0.04)]
        uv = [fgr.uv(0, 0.34), fgr.uv(0, 0), fgr.uv(0.75, 0.1), fgr.uv(1.5, 0.17)]
        for out in (1, -1):
            m.poly(pts[:3], uv[:3], (0, 0, out))
            m.poly([pts[0], pts[2], pts[3]], [uv[0], uv[2], uv[3]], (0, 0, out))
    if mid:
        return m
    # Over the eaves at the front, snow guards: two rails on brackets. A ladder up the roof to the chimney.
    rails = [(-hx + 0.1, hx - 0.1)] if not ak else [(-hx + 0.1, spans[0][1] - 0.06), (spans[1][0] + 0.06, hx - 0.1)]
    for k_, (s_, lf) in enumerate(((0.42, 0.16), (0.42, 0.09))):
        for r0, r1 in rails:
            m.cyl(ir, bed(r0, s_, 1, lf), bed(r1, s_, 1, lf), 0.014, 0.014, 4, caps=(False, False), ref=(0, 1, 0))
    nb = int(W / 1.1)
    bx_ = [-hx + 0.25 + (W - 0.5) * k_ / nb for k_ in range(nb + 1)]
    if ak:
        bx_ = [r0 + 0.15 + (r1 - r0 - 0.3) * k_ / max(1, int((r1 - r0) / 1.1)) for r0, r1 in rails for k_ in range(max(1, int((r1 - r0) / 1.1)) + 1)]
    for x in bx_:
        m.beam(ir, bed(x, 0.42, 1, 0.02), bed(x, 0.42, 1, 0.19), 0.03, 0.006, up=(0, 0, 1), caps=(False, False))
        m.beam(ir, bed(x, 0.42, 1, 0.17), bed(x, 0.64, 1, 0.03), 0.03, 0.006, up=(0, 1, 0), caps=(False, False))
    ls = sp["ladder"]
    lx = cx + (0.75 if cx < 0 else -0.75)
    a, b = bed(lx, 0.75 if ls > 0 else 0.15, ls, 0.07), bed(lx, Ls - 0.12, ls, 0.07)
    ladder(m, ir, a, b, (0, cp, ls * sn), w=0.34, rung=0.3, rail=(0.03, 0.035))
    # Firewood stacked against the gable under the eaves, between two stakes; a bench by the door.
    ps = sp["pile"]
    px0, pz0, pz1, ph, pdp = ps * (hx + 0.024), -hz + 0.5, -hz + 2.35, 1.02, 0.36
    xa_, xb_ = sorted((px0, px0 + ps * pdp))
    lg = R["logs"]
    m.poly([V(px0 + ps * pdp, 0, pz0), V(px0 + ps * pdp, 0, pz1), V(px0 + ps * pdp, ph, pz1), V(px0 + ps * pdp, ph, pz0)],
           [lg.uv(0.02, 0.02), lg.uv(pz1 - pz0, 0.02), lg.uv(pz1 - pz0, ph), lg.uv(0.02, ph)], (ps, 0, 0))
    m.box(R["bark"], (xa_, 0, pz0), (xb_, ph, pz1), "x", skip="-y" + ("+x" if ps > 0 else "-x") + ("-x" if ps > 0 else "+x"))
    lr = np.random.default_rng(sp["seed"] + 3)
    for _ in range(9):
        z, y, r = lr.uniform(pz0 + 0.1, pz1 - 0.1), lr.uniform(0.12, ph - 0.08), lr.uniform(0.04, 0.062)
        xe = px0 + ps * (pdp + lr.uniform(0.02, 0.09))
        m.cyl(R["bark"], (px0 + ps * (pdp - 0.02), y, z), (xe, y, z), r, r, 6, end=R["logend"], caps=(False, True), ref=(0, 1, 0))
    for z in (pz0 - 0.04, pz1 + 0.04):
        m.beam(dk, (px0 + ps * pdp * 0.6, -0.3, z), (px0 + ps * pdp * 0.6, ph + 0.15, z), 0.06, 0.06, up=(0, 0, 1), caps=(False, True))
    bx = dx + (pw + 0.35 if dx <= 0 else -pw - 1.65)
    m.box(dk, (bx, 0.42, hz + 0.06), (bx + 1.3, 0.47, hz + 0.4), "x")
    for x in (bx + 0.1, bx + 1.12):
        m.box(dk, (x, 0, hz + 0.08), (x + 0.07, 0.42, hz + 0.38), "y", skip="-y+y")
    runs = [((-hx + 0.2, hz + 0.02), (dx - pw - 0.1, hz + 0.02), 0.0), ((dx + pw + 0.1, hz + 0.02), (hx - 0.5, hz + 0.02), 0.6),
            ((hx - 0.2, -hz - 0.02), (0.3, -hz - 0.02), 0.2), ((-0.3, -hz - 0.02), (-hx + 0.5, -hz - 0.02), 0.0),
            ((-ps * (hx + 0.02), -ps * (hz - 0.3)), (-ps * (hx + 0.02), ps * (hz - 0.3)), 0.1), ((dx - 0.76, zp + 0.56), (dx - 0.76, zp + 0.02), 2.0)]
    weeds(m, R["weeds"], [r_ for r_ in runs if abs(r_[1][0] - r_[0][0]) + abs(r_[1][1] - r_[0][1]) > 0.5 and abs(r_[1][0] - r_[0][0]) + abs(r_[1][1] - r_[0][1]) <= 2.8])
    return m


def fjord_far(f, sp):
    hx, hz, y2, fnd = sp["hx"], sp["hz"], sp["y2"] - sp.get("low", 0.0), sp["fnd"]
    tn = math.tan(sp["pitch"])
    wall = f.group("wall", f.colour((-hx - 0.1, fnd + 0.2, -hz - 0.1), (hx + 0.1, 9, hz + 0.1)))
    f.box(wall, (-hx, fnd, -hz), (hx, y2, hz), "-y+y")
    f.box(f.group("stone", f.colour((-hx - 0.1, 0.0, -hz - 0.1), (hx + 0.1, fnd - 0.05, hz + 0.1))), (-hx, -FOOT, -hz), (hx, fnd, hz), "-y+y")
    roof = f.group("roof", f.colour(lo=(-9, y2 - 0.6, -hz - 1), hi=(9, 99, hz + 0.6), ny=(0.5, 1)))
    f.roof(roof, f.group("eaves", f.colour(lo=(-9, y2 - 0.8, -9), ny=(-1, -0.5))), wall, "x", hz, sp["over"], y2 + sp["rb"], sp["pitch"],
           -hx - sp["verge"], hx + sp["verge"], 0.1, -hx, hx)
    cx, yr = sp["cx"], y2 + sp["rb"] + hz * tn
    f.box(f.group("stack", f.colour((cx - 0.4, yr + 0.2, -0.4), (cx + 0.4, yr + 0.9, 0.4))), (cx - 0.29, yr - 0.2, -0.29), (cx + 0.29, yr + 1.14, 0.29))
    dx, pw, pd, py, pt = sp["dx"], sp["pw"], sp["pd"], sp["py"], math.tan(sp["ppitch"])
    zp = hz + pd
    f.box(f.group("porch", f.colour((dx - pw - 0.1, -0.5, hz + 0.1), (dx + pw + 0.1, 0.5, zp + 0.7), (-1, 1))), (dx - pw, -FOOT, hz), (dx + pw, 0.5, zp + 0.3), "-y-z")
    for s in () if sp.get("stoop") else (1, -1):
        f.poly(roof, [(dx + s * (pw + 0.16), py - 0.16 * pt, hz), (dx + s * (pw + 0.16), py - 0.16 * pt, zp + 0.2), (dx, py + pw * pt, zp + 0.2), (dx, py + pw * pt, hz)], (s, 1, 0))
    if sp.get("ark"):
        ak = sp["ark"]
        xc, hw, da, _, ya, zend = fj_ark_dims(sp)
        f.poly(wall, [(xc - hw, y2, hz), (xc + hw, y2, hz), (xc + hw, ak["ye"], hz), (xc, ak["ye"] + hw * tn, hz), (xc - hw, ak["ye"], hz)], (0, 0, 1))
        for s in (1, -1):
            f.poly(roof, [(xc + s * da, ya - da * tn + 0.1, hz + ak["verge"]), (xc + s * da, ya - da * tn + 0.1, zend + da), (xc, ya + 0.1, zend), (xc, ya + 0.1, hz + ak["verge"])], (s, 1, 0))
    if sp.get("skut"):
        q, g = FJ_SKUT, sp["skut"]
        wx, za = q["wx"] * q["tile"], -hz + q["z0"]
        zb, xi, xo = za + q["wz"] * q["tile"], g * hx, g * (hx + wx)
        f.box(wall, (min(xi, xo), -FOOT, za), (max(xi, xo), q["ye"], zb), "-y+y" + ("+x" if g < 0 else "-x"))
        f.poly(roof, [(xi, q["yi"] + 0.1, za - 0.2), (xi, q["yi"] + 0.1, zb + 0.2), (xo + g * 0.28, q["ye"], zb + 0.2), (xo + g * 0.28, q["ye"], za - 0.2)], (0.3 * g, 1, 0))
        for z, s in ((za, -1), (zb, 1)):
            f.poly(wall, [(xi, q["ye"], z), (xo, q["ye"], z), (xi, q["yi"], z)], (0, 0, s))


# ----------------------------------------------------------------------------------------------
# export, check, previews
# ----------------------------------------------------------------------------------------------
HOUSES = {"croft": (croft_paint, croft_build, croft_far)}
ATLAS = {}  # name -> the atlas it is painted on, where that is not its own
for _k in (1, 2, 3):
    HOUSES["croft_%d" % _k] = (croft_paint, lambda R, mid=False, k=_k: croft_plan(R, k, mid), lambda f, k=_k: croft_plan_far(f, k))
    ATLAS["croft_%d" % _k] = "croft"
for _n, _sp in FJ.items():
    _a = FJ[_sp["atlas"]] if "atlas" in _sp else _sp
    HOUSES[_n] = (lambda atl, sp=_a: fjord_paint(atl, sp), lambda R, mid=False, sp=_sp: fjord_build(R, sp, mid), lambda f, sp=_sp: fjord_far(f, sp))
    if "atlas" in _sp:
        ATLAS[_n] = _sp["atlas"]
GROUND = {"croft": (0.13, 0.15, 0.06), "fjordhouse_0": (0.10, 0.18, 0.05), "fjordhouse_1": (0.10, 0.18, 0.05), "fjordhouse_2": (0.10, 0.18, 0.05)}
LIMIT, MID_LIMIT = 8000, 1500
for _n in HOUSES:  # so build_buildings.py's check() and previews know them
    bb.BUILDINGS[_n] = HOUSES[_n][:2]
    bb.MIDS[_n] = lambda R, n=_n: HOUSES[n][1](R, mid=True)
    bb.LIMIT[_n], bb.FOOTING[_n], bb.GROUND[_n] = LIMIT, FOOT, GROUND[ATLAS.get(_n, _n)]
    if _n in ATLAS:
        bb.ATLAS[_n] = ATLAS[_n]
STREETS = {"croft": ["croft_1", "croft", "croft_3", "croft_2"], "fjordhouse": ["fjordhouse_1", "fjordhouse_3", "fjordhouse_0", "fjordhouse_2"]}

CLOSE = {  # close views: (suffix, az, el, dist, target (Blender: x, -z, y), lens)
    "croft": [("_win", -80, 4, 5.5, (-1.8, -2.0, 1.3), 50), ("_byre", -70, 6, 7.0, (3.0, -2.0, 1.2), 50), ("_roof", -60, 22, 11.0, (-1.5, 0, 3.6), 50),
              ("_back", 118, 8, 17.0, None, 50), ("_end", -15, 8, 13.0, (3.5, 0, 1.6), 50)],
    "fjord": [("_win", -75, 3, 5.5, (2.0, -2.4, 1.9), 50), ("_porch", -105, 5, 4.5, (0.0, -3.2, 2.4), 50), ("_roof", -60, 24, 12.0, (0.5, 0, 5.0), 50),
              ("_back", 122, 8, 19.0, None, 50), ("_foot", -50, 3, 4.5, (3.0, -2.4, 0.5), 50)],
}


def render_street(base, out):
    """The plans of one house along a lane, as a village has them: each turned a little, 13 m apart."""
    import bpy
    bp.reset_scene()
    names = STREETS[base]
    for i, name in enumerate(names):
        for ob in bb.load_model(name, x=13.0 * i):
            ob.rotation_euler.z += math.radians((6, -9, 4, -5)[i])
            ob.location.y += (0.0, 1.2, -0.8, 0.6)[i]
    sc = bb.stage((2400, 800), GROUND[ATLAS.get(names[0], names[0])], samples=24 if os.environ.get("QUICK") else 64)
    bb.camera(sc, (19.5, 0, 2.2), -90 - 10, 4, 62, lens=40)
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
        paint, build, far = HOUSES[name]
        if "textures" not in steps and "models" not in steps:
            continue
        atlas = ATLAS.get(name, name)
        if atlas not in packed:
            atl = Atlas(atlas)
            paint(atl)
            packed[atlas] = atl.pack()
            if "textures" in steps and atlas in names:  # (a plan alone leaves its house's atlas as it is)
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
            assert len(mm.tris) <= MID_LIMIT and len(mm.tris) * 3 <= len(m.tris), "%s: mid twin %d triangles" % (name, len(mm.tris))
            bp.export_model(name + "_mid", atlas, mm)
            f = Far(atlas, m)
            far(f)
            assert sum(len(t) for _, _, t in f.groups) <= bb.FAR_BUDGET, name
            f.write(name)
    if "previews" in steps:
        for name in names:
            bb.render_one(name, dist=(19.0 if name == "croft" else 21.0) if name.startswith("croft") else 20.0)
    if "close" in steps:
        bb.PREV = "/tmp/prev-north"
        os.makedirs(bb.PREV, exist_ok=True)
        for name in names:
            for suffix, az, el, dist, target, lens in CLOSE["croft" if name.startswith("croft") else "fjord"]:
                bb.render_one(name, suffix, az=az, el=el, dist=dist, target=target, lens=lens)
            bb.render_one(name, "_midtwin", twin="_mid", dist=20.0)
        bb.PREV = PREV
    if "street" in steps:
        for base in STREETS:
            if any(n in names for n in STREETS[base]):
                render_street(base, "/tmp/prev-variants")
    if "check" in steps and not bb.check(names):
        sys.exit(1)


if __name__ == "__main__":
    main()
